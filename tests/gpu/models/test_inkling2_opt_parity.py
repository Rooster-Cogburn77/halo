#!/usr/bin/env python
"""GPU parity and peak-memory checks for Inkling-2 / Inkling-2-Mini optimizations: fused Triton block/message
attention residuals, fused message gate, native unweighted RMSNorm, softcap+vocab-cut Liger FLCE, batched
``inkling2_relative_flex``, and packed Triton ``softcapped_silu``."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest import mock

import torch
import torch.utils.checkpoint as ckpt_mod
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.nn.attention.flex_attention import AuxRequest, flex_attention
from transformers import AutoModelForCausalLM

import halo.models.attention.inkling2_relative_flex as flex_mod
from halo.kernels.fused_glu import GluCombine
from halo.kernels.inkling2_residual import block_attention_residual_eager, l2_clip_norm, sigmoid_gate_mul
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
    warm_inkling2_relative_flex_kernels,
)
from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    _block_attention_residual_forward,
    _message_attention_residual_forward,
    _message_gate_forward,
    apply_inkling2_patches,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.liger_appliers import liger_applier
from tests.common.numerics import cos_sim, max_abs_rel_err
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"


def _check_block_residual(blocks: int, num_queries: int, train_query: bool) -> None:
    torch.manual_seed(10 + blocks + num_queries)
    hidden, tokens = 2304, 1024
    config = SimpleNamespace(hidden_size=hidden, _attn_implementation="eager")
    module = inkling2_modeling.Inkling2BlockAttentionResidual(config, num_queries=num_queries).to(DEV)
    torch.nn.init.normal_(module.query, std=1.0)
    module.query.requires_grad_(train_query)

    base_b = torch.randn(1, tokens, blocks, hidden, device=DEV, dtype=torch.bfloat16)
    base_p = torch.randn(1, tokens, hidden, device=DEV, dtype=torch.float32)
    probe = torch.randn(num_queries, 1, tokens, hidden, device=DEV, dtype=torch.float32)

    def run_fn(fn):
        module.zero_grad(set_to_none=True)
        b = base_b.clone().requires_grad_(True)
        p = base_p.clone().requires_grad_(True)
        out = torch.stack(fn(module, b, p))
        (out * probe).sum().backward()
        qgrad = module.query.grad.clone() if module.query.grad is not None else None
        return out.detach(), b.grad.clone(), p.grad.clone(), qgrad

    ref = run_fn(UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD)
    got = run_fn(_block_attention_residual_forward)
    torch.testing.assert_close(got[0], ref[0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(got[1].float(), ref[1].float(), rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(got[2], ref[2], rtol=1e-4, atol=1e-4)
    if train_query:
        assert got[3] is not None and ref[3] is not None
        torch.testing.assert_close(got[3], ref[3], rtol=2e-3, atol=2e-3)
    else:
        assert got[3] is None and ref[3] is None


def _check_message_residual_and_memory() -> None:
    torch.manual_seed(20)
    hidden, blocks, tokens = 2304, 4, 4096
    config = inkling2_loop_modeling.Inkling2LoopTextConfig(
        **{**TINY_INKLING2_LOOP_TEXT, "hidden_size": hidden, "loop_layer_index_start": 2, "loop_layer_index_end": 4}
    )
    config._attn_implementation = "eager"
    module = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual(config).to(DEV)
    torch.nn.init.normal_(module.query, std=1.0)
    module.query.requires_grad_(True)

    base_b = torch.randn(1, tokens, blocks, hidden, device=DEV, dtype=torch.bfloat16)
    base_p = torch.randn(1, tokens, hidden, device=DEV, dtype=torch.float32)
    probe = torch.randn(1, tokens, 4, hidden, device=DEV, dtype=torch.float32)

    def bench(fn):
        module.zero_grad(set_to_none=True)
        b = base_b.clone().requires_grad_(True)
        p = base_p.clone().requires_grad_(True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        out = fn(b, p)
        (out * probe).sum().backward()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3
        peak_gib = (torch.cuda.max_memory_allocated() - base_mem) / 2**30
        return out.detach(), b.grad.clone(), p.grad.clone(), module.query.grad.clone(), ms, peak_gib

    def eager_fn(b, p):
        return block_attention_residual_eager(b, p, module.query[1], module.norm.eps)

    def fused_fn(b, p):
        return _message_attention_residual_forward(module, b, p, 1)

    bench(eager_fn)
    ref = bench(eager_fn)
    bench(fused_fn)
    got = bench(fused_fn)
    log(
        f"  message_res (T={tokens}, K={blocks}, H={hidden}): eager {ref[4]:.2f} ms / {ref[5]:.2f} GiB, "
        f"fused {got[4]:.2f} ms / {got[5]:.2f} GiB"
    )
    torch.testing.assert_close(got[0], ref[0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(got[1].float(), ref[1].float(), rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(got[2], ref[2], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(got[3], ref[3], rtol=2e-3, atol=2e-3)
    assert got[5] < ref[5], f"fused peak {got[5]:.2f} GiB did not beat eager {ref[5]:.2f} GiB"


def _check_message_gate() -> None:
    torch.manual_seed(30)
    hidden, tokens = 2304, 2048
    config = inkling2_loop_modeling.Inkling2LoopTextConfig(
        **{**TINY_INKLING2_LOOP_TEXT, "hidden_size": hidden, "loop_gate_rank": 64}
    )
    gate_bf16 = inkling2_loop_modeling.Inkling2LoopMessageGate(config).to(device=DEV, dtype=torch.bfloat16)
    torch.nn.init.normal_(gate_bf16.forget_gate_proj.weight, std=0.1)
    torch.nn.init.normal_(gate_bf16.message_gate_proj.weight, std=0.1)

    base_h = torch.randn(1, tokens, hidden, device=DEV, dtype=torch.float32)
    base_m = torch.randn(1, tokens, hidden, device=DEV, dtype=torch.float32)
    probe = torch.randn(1, tokens, hidden, device=DEV, dtype=torch.float32)

    def run_eager():
        gate_bf16.zero_grad(set_to_none=True)
        h = base_h.clone().requires_grad_(True)
        m = base_m.clone().requires_grad_(True)
        gh = torch.cat([gate_bf16.norm(h.float()), gate_bf16.norm(m.float())], dim=-1)
        gh = gate_bf16.down_proj(gh.to(gate_bf16.down_proj.weight.dtype)).float()
        fg = torch.tanh(gate_bf16.forget_gate_proj(gh.to(gate_bf16.forget_gate_proj.weight.dtype)).float())
        mg = torch.tanh(gate_bf16.message_gate_proj(gh.to(gate_bf16.message_gate_proj.weight.dtype)).float())
        out = (1 - fg) * h.float() + mg * m.float()
        (out * probe).sum().backward()
        return out.detach(), h.grad.clone(), m.grad.clone(), [p.grad.clone() for p in gate_bf16.parameters()]

    def run_fused():
        gate_bf16.zero_grad(set_to_none=True)
        h = base_h.clone().requires_grad_(True)
        m = base_m.clone().requires_grad_(True)
        out = _message_gate_forward(gate_bf16, h, m)
        (out * probe).sum().backward()
        return out.detach(), h.grad.clone(), m.grad.clone(), [p.grad.clone() for p in gate_bf16.parameters()]

    ref = run_eager()
    got = run_fused()
    log(
        f"  message_gate rel err: out={max_abs_rel_err(got[0], ref[0]):.2e} "
        f"dh={max_abs_rel_err(got[1], ref[1]):.2e} dm={max_abs_rel_err(got[2], ref[2]):.2e}"
    )
    assert max_abs_rel_err(got[0], ref[0]) < 1e-2
    assert max_abs_rel_err(got[1], ref[1]) < 1e-2
    assert max_abs_rel_err(got[2], ref[2]) < 1e-2
    for idx, (g_w, r_w) in enumerate(zip(got[3], ref[3], strict=True)):
        assert cos_sim(g_w, r_w, label=f"gate_param_{idx}") > 0.999


def _check_flce_inkling2_loop() -> None:
    torch.manual_seed(40)
    config = inkling2_loop_modeling.Inkling2LoopTextConfig(
        **{**TINY_INKLING2_LOOP_TEXT, "final_logit_softcapping": 0.2, "attn_implementation": "eager"}
    )
    ref_model = AutoModelForCausalLM.from_config(config).to(device=DEV, dtype=torch.bfloat16)
    excite_messages(ref_model)
    ref_model.train()

    input_ids = torch.randint(0, config.unpadded_vocab_size, (2, 64), device=DEV)
    labels = input_ids.clone()
    ref_out = ref_model(input_ids=input_ids, labels=labels)
    ref_out.loss.backward()
    ref_grads = {n: p.grad.detach().clone() for n, p in ref_model.named_parameters() if p.grad is not None}

    applier = liger_applier("inkling2_loop_text")
    applier(fused_linear_cross_entropy=True, cross_entropy=False, rms_norm=False, rope=False)

    fused_model = AutoModelForCausalLM.from_config(config).to(device=DEV, dtype=torch.bfloat16)
    fused_model.load_state_dict(ref_model.state_dict())
    fused_model.train()
    fused_out = fused_model(input_ids=input_ids, labels=labels)
    assert fused_out.logits is None, "FLCE materialized logits"
    fused_out.loss.backward()
    fused_grads = {n: p.grad.detach() for n, p in fused_model.named_parameters() if p.grad is not None}

    delta = abs(fused_out.loss.item() - ref_out.loss.item())
    assert fused_grads.keys() == ref_grads.keys()
    worst_cos = min(cos_sim(fused_grads[n], ref_grads[n], label=n) for n in fused_grads)
    log(
        f"  inkling2_loop FLCE (softcap=0.2, V={config.unpadded_vocab_size}/{config.vocab_size}): "
        f"loss {ref_out.loss.item():.5f} vs {fused_out.loss.item():.5f} "
        f"(d={delta:.2e}), worst grad cos={worst_cos:.5f}"
    )
    assert delta < 2e-2
    assert worst_cos > 0.99


def _check_batched_relative_flex() -> None:
    torch.manual_seed(50)
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(device=DEV, dtype=torch.float32).train()
    excite_messages(model)
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    warm_inkling2_relative_flex_kernels(model, dtype=torch.float32, device=torch.device(DEV), warm_batched=True)

    for batch_size in (2, 3, 4):
        input_ids = torch.randint(3, model.config.unpadded_vocab_size, (batch_size, 256), device=DEV)
        attn_mask = torch.ones_like(input_ids)
        attn_mask[-1, :19] = 0
        model.config._attn_implementation = "eager"
        with torch.no_grad():
            eager = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
        model.config._attn_implementation = INKLING2_RELATIVE_FLEX
        with mock.patch.object(torch._dynamo.config, "error_on_recompile", True):
            out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
            out.float().square().mean().backward()
        model.zero_grad(set_to_none=True)
        real = attn_mask.bool()
        rel = max_abs_rel_err(out.detach()[real], eager[real])
        log(f"  batched_relative_flex B={batch_size} rel={rel:.2e}")
        assert rel < 5e-4


def _check_softcapped_silu() -> None:
    torch.manual_seed(60)
    config = SimpleNamespace(mlp_gate_softcap=4.0, mlp_up_softcap=25.0)
    ref_mod = inkling2_loop_modeling.Inkling2LoopSoftcappedSwiGLU(config).to(DEV)
    combine = GluCombine.softcapped_silu(4.0, 25.0)
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        base = torch.randn(4099, 2 * 1024, device=DEV, dtype=dtype) * 5.0
        grad = torch.randn(4099, 1024, device=DEV, dtype=dtype)
        ref_in = base.clone().requires_grad_(True)
        ref_out = ref_mod(*ref_in.chunk(2, dim=-1))
        ref_out.backward(grad)

        got_in = base.clone().requires_grad_(True)
        got_out = combine.packed(got_in)
        got_out.backward(grad)

        r_out = max_abs_rel_err(got_out, ref_out)
        r_grad = max_abs_rel_err(got_in.grad, ref_in.grad)
        log(f"  softcapped_silu.packed [{dtype}] out={r_out:.2e} grad={r_grad:.2e}")
        assert r_out < tol and r_grad < tol


def _check_split_fa3_attention() -> None:
    """Split local-Flex + far-FA3 parity (single-doc B=1/B=2, packed multi-doc, frozen KV) + 16k speed check."""
    torch.manual_seed(70)
    heads, kv_heads, head_dim, extent = 24, 8, 128, 1024
    scaling = head_dim**-0.5

    def run_pair(batch: int, length: int, pos_ids: torch.Tensor | None, freeze_kv: bool = False):
        q0 = torch.randn(batch, heads, length, head_dim, device=DEV, dtype=torch.bfloat16)
        k0 = torch.randn(batch, kv_heads, length, head_dim, device=DEV, dtype=torch.bfloat16)
        v0 = torch.randn(batch, kv_heads, length, head_dim, device=DEV, dtype=torch.bfloat16)
        pb0 = torch.randn(batch, heads, length, extent, device=DEV, dtype=torch.bfloat16)
        s0 = torch.randn(batch, heads, length, 1, device=DEV, dtype=torch.bfloat16)
        grad = torch.randn(batch, length, heads, head_dim, device=DEV, dtype=torch.bfloat16)

        def call(split: bool):
            q = q0.clone().requires_grad_(True)
            k = k0.clone().requires_grad_(not freeze_kv)
            v = v0.clone().requires_grad_(not freeze_kv)
            pb = pb0.clone().requires_grad_(True)
            s = s0.clone().requires_grad_(True)
            with mock.patch.object(flex_mod, "_SPLIT_FA3_ENABLED", split):
                out, _ = inkling2_relative_flex_attention(
                    None, q, k, v, None, scaling, position_bias=pb, sinks=s, position_ids=pos_ids
                )
                out.backward(grad)
            return out.detach(), q.grad, k.grad, v.grad, pb.grad, s.grad

        ref = call(False)
        got = call(True)
        names = ("out", "dq", "dk", "dv", "dpb", "dsinks")
        errs = {}
        for name, g, r in zip(names, got, ref, strict=True):
            if r is None:
                assert g is None, f"{name} expected None"
                continue
            errs[name] = ((g.float() - r.float()).norm() / r.float().norm().clamp(min=1e-6)).item()
            assert errs[name] < 2e-2, f"split FA3 {name} rel L2 err {errs[name]:.2e}"
        return errs

    e_b1 = run_pair(1, 2048, None)
    e_b2 = run_pair(2, 2048, None)
    e_b4 = run_pair(4, 2048, None)
    packed_pos = torch.cat([torch.arange(1400), torch.arange(700), torch.arange(1996)]).to(DEV).unsqueeze(0)
    e_pk = run_pair(1, 4096, packed_pos)
    e_frz = run_pair(1, 2048, None, freeze_kv=True)
    log(
        f"  split_fa3 rel L2: B1={max(e_b1.values()):.2e}, B2={max(e_b2.values()):.2e}, "
        f"B4={max(e_b4.values()):.2e}, packed={max(e_pk.values()):.2e}, freeze_kv={max(e_frz.values()):.2e}"
    )

    length = 16384
    q = torch.randn(1, heads, length, head_dim, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, kv_heads, length, head_dim, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, kv_heads, length, head_dim, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    pb = torch.randn(1, heads, length, extent, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    s = torch.randn(1, heads, length, 1, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(1, length, heads, head_dim, device=DEV, dtype=torch.bfloat16)

    def bench_split(split: bool) -> float:
        with mock.patch.object(flex_mod, "_SPLIT_FA3_ENABLED", split):
            for _ in range(2):
                q.grad = k.grad = v.grad = pb.grad = s.grad = None
                out, _ = inkling2_relative_flex_attention(None, q, k, v, None, scaling, position_bias=pb, sinks=s)
                out.backward(g)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(5):
                q.grad = k.grad = v.grad = pb.grad = s.grad = None
                out, _ = inkling2_relative_flex_attention(None, q, k, v, None, scaling, position_bias=pb, sinks=s)
                out.backward(g)
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) / 5 * 1e3

    ms_base = bench_split(False)
    ms_split = bench_split(True)
    log(f"  split_fa3 16k fwd+bwd: unsplit {ms_base:.2f} ms -> split {ms_split:.2f} ms ({ms_base / ms_split:.2f}x)")
    assert ms_split < ms_base * 0.4, f"split FA3 {ms_split:.2f} ms not >2.5x faster than {ms_base:.2f} ms"


def _check_l2_clip_and_gated_oproj() -> None:
    torch.manual_seed(80)
    for heads, dim in ((24, 128), (24, 16)):
        for train_scale in (False, True):
            x0 = torch.randn(2, 512, heads, dim, device=DEV, dtype=torch.bfloat16) * 5.0
            sc0 = torch.randn(heads, dim, device=DEV, dtype=torch.bfloat16)
            pos = torch.arange(512, device=DEV).unsqueeze(0).expand(2, -1) + 9000
            g = torch.randn_like(x0)

            xe = x0.clone().requires_grad_(True)
            se = sc0.clone().requires_grad_(train_scale)
            ye = xe.float() * se.float()
            ne = torch.linalg.vector_norm(ye, dim=-1, keepdim=True)
            ce = (ye * (8.0 / (ne + 1e-6)).clamp(max=1.0)).to(x0.dtype)
            tau = 1.0 + 0.1 * torch.log(((pos + 1).float() / 8192.0).clamp(min=1.0))
            oe = (ce.float() * tau[..., None, None]).to(x0.dtype)
            oe.backward(g)

            xf = x0.clone().requires_grad_(True)
            sf = sc0.clone().requires_grad_(train_scale)
            of = l2_clip_norm(
                xf,
                8.0,
                scale=sf,
                position_ids=pos,
                log_scaling_alpha=0.1,
                log_scaling_n_floor=8192.0,
                round_before_log_scale=True,
            )
            of.backward(g)
            assert max_abs_rel_err(of, oe) < 2e-2
            assert max_abs_rel_err(xf.grad, xe.grad) < 3e-2
            if train_scale:
                assert cos_sim(sf.grad, se.grad, label=f"l2_dscale_{dim}") > 0.999
            else:
                assert sf.grad is None

    x1 = torch.randn(1, 64, 4, 16, device=DEV, dtype=torch.bfloat16) * 5.0
    sc1 = torch.randn(16, device=DEV, dtype=torch.bfloat16)
    y1 = x1.float() * sc1.float()
    ref1 = (y1 * (4.0 / (torch.linalg.vector_norm(y1, dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)).to(x1.dtype)
    assert max_abs_rel_err(l2_clip_norm(x1, 4.0, scale=sc1), ref1) < 1e-3

    a0 = torch.randn(1, 2048, 3072, device=DEV, dtype=torch.bfloat16)
    g0 = torch.randn(1, 2048, 3072, device=DEV, dtype=torch.bfloat16)
    dout = torch.randn_like(a0)
    ae, ge = a0.clone().requires_grad_(True), g0.clone().requires_grad_(True)
    oe = (ae.float() * torch.sigmoid(ge.float())).to(a0.dtype)
    oe.backward(dout)
    af, gf = a0.clone().requires_grad_(True), g0.clone().requires_grad_(True)
    of = sigmoid_gate_mul(af, gf)
    of.backward(dout)
    assert max_abs_rel_err(of, oe) < 1e-2
    assert max_abs_rel_err(af.grad, ae.grad) < 1e-2
    assert max_abs_rel_err(gf.grad, ge.grad) < 1e-2
    log("  l2_clip_norm + sigmoid_gate_mul parity OK")


def _check_split_fa3_lse_log_base() -> None:
    """Assert FA3 softmax_lse, compiled Flex, math Flex, and fp64 natural-log logsumexp share base e."""
    torch.manual_seed(71)
    heads, kv_heads, head_dim, length = 24, 8, 128, 512
    scaling = head_dim**-0.5
    q = torch.randn(1, heads, length, head_dim, device=DEV, dtype=torch.bfloat16)
    k = torch.randn(1, kv_heads, length, head_dim, device=DEV, dtype=torch.bfloat16)
    v = torch.randn(1, kv_heads, length, head_dim, device=DEV, dtype=torch.bfloat16)

    _, lse_fa3 = flex_mod._fa3_fwd_call(
        q.transpose(1, 2).contiguous(),
        k.transpose(1, 2).contiguous(),
        v.transpose(1, 2).contiguous(),
        None,
        None,
        None,
        None,
        scaling,
    )
    pos = torch.arange(length, device=DEV).unsqueeze(0)
    (bm,) = flex_mod._row_block_masks(pos, None, None, 1, length)
    pb_zero = torch.zeros(1, heads, length, 1024, device=DEV, dtype=torch.bfloat16)
    _, aux_c = flex_mod._compiled_flex(
        q,
        k,
        v,
        score_mod=flex_mod._relative_score_mod(pb_zero),
        block_mask=bm,
        scale=scaling,
        enable_gqa=True,
        return_aux=AuxRequest(lse=True),
        kernel_options=flex_mod._KERNEL_OPTIONS,
    )
    _, aux_m = flex_attention(
        q,
        k,
        v,
        score_mod=flex_mod._relative_score_mod(pb_zero),
        block_mask=bm,
        scale=scaling,
        enable_gqa=True,
        return_aux=AuxRequest(lse=True),
    )
    lse_flex, lse_math = aux_c.lse, aux_m.lse

    k_rep = k.double().repeat_interleave(heads // kv_heads, dim=1)
    scores = torch.matmul(q.double(), k_rep.transpose(-1, -2)) * scaling
    causal = torch.triu(torch.full((length, length), float("-inf"), device=DEV, dtype=torch.float64), diagonal=1)
    lse_fp64 = torch.logsumexp(scores + causal, dim=-1).float()

    d_fa3 = (lse_fa3 - lse_fp64).abs().max().item()
    d_flex = (lse_flex - lse_fp64).abs().max().item()
    d_math = (lse_math - lse_fp64).abs().max().item()
    d_pair = (lse_fa3 - lse_flex).abs().max().item()
    log(
        f"  lse_log_base max abs err: fa3={d_fa3:.2e}, compiled_flex={d_flex:.2e}, "
        f"math_flex={d_math:.2e}, fa3_vs_flex={d_pair:.2e}"
    )
    assert max(d_fa3, d_flex, d_math, d_pair) < 5e-2


def _check_split_fa3_d_correction_and_neg_ctrl() -> None:
    """Verify split-softmax D-correction algebra in fp32 vs fp64, plus negative control flipping d_lse_loc sign."""
    torch.manual_seed(72)
    heads, kv_heads, head_dim, length, extent = 4, 2, 32, 256, 64
    scaling = head_dim**-0.5
    q0 = torch.randn(1, heads, length, head_dim, device=DEV, dtype=torch.float64)
    k0 = torch.randn(1, kv_heads, length, head_dim, device=DEV, dtype=torch.float64)
    v0 = torch.randn(1, kv_heads, length, head_dim, device=DEV, dtype=torch.float64)
    pb0 = torch.randn(1, heads, length, extent, device=DEV, dtype=torch.float64)
    s0 = torch.randn(1, heads, length, 1, device=DEV, dtype=torch.float64)
    g0 = torch.randn(1, heads, length, head_dim, device=DEV, dtype=torch.float64)

    pos = torch.arange(length, device=DEV)
    dist = pos[:, None] - pos[None, :]
    loc_mask = (dist >= 0) & (dist < extent)
    far_mask = dist >= extent
    full_mask = dist >= 0
    bias = pb0.gather(-1, dist.clamp(0, extent - 1)[None, None].expand(1, heads, -1, -1))
    bias = bias.masked_fill(~loc_mask, 0.0)

    def full_ref(q, k, v, s):
        kr = k.repeat_interleave(heads // kv_heads, dim=1)
        vr = v.repeat_interleave(heads // kv_heads, dim=1)
        sc = (q @ kr.transpose(-1, -2)) * scaling + bias
        sc = sc.masked_fill(~full_mask, float("-inf"))
        lse = torch.logsumexp(sc, dim=-1)
        ltot = torch.logaddexp(lse, s.squeeze(-1))
        p = torch.exp(sc - ltot.unsqueeze(-1))
        return p @ vr

    qr, kr, vr, sr = (t.clone().requires_grad_(True) for t in (q0, k0, v0, s0))
    out_ref = full_ref(qr, kr, vr, sr)
    (out_ref * g0).sum().backward()

    qf, kf, vf, sf = (t.float().clone().requires_grad_(True) for t in (q0, k0, v0, s0))
    gf = g0.float()
    k_rep = kf.repeat_interleave(heads // kv_heads, dim=1)
    v_rep = vf.repeat_interleave(heads // kv_heads, dim=1)
    sc_loc = ((qf @ k_rep.transpose(-1, -2)) * scaling + bias.float()).masked_fill(~loc_mask, float("-inf"))
    lse_loc = torch.logsumexp(sc_loc, dim=-1)
    out_loc = torch.softmax(sc_loc, dim=-1) @ v_rep
    sc_far = ((qf @ k_rep.transpose(-1, -2)) * scaling).masked_fill(~far_mask, float("-inf"))
    lse_far = torch.logsumexp(sc_far, dim=-1)
    has_far = far_mask.any(-1)
    safe_sc_far = sc_far.masked_fill(~has_far[:, None], 0.0)
    out_far = torch.where(has_far[None, None, :, None], torch.softmax(safe_sc_far, dim=-1) @ v_rep, 0.0)
    ltot = torch.logaddexp(torch.logaddexp(lse_loc, lse_far), sf.squeeze(-1))
    w_loc, w_far, w_sink = torch.exp(lse_loc - ltot), torch.exp(lse_far - ltot), torch.exp(sf.squeeze(-1) - ltot)
    out_tot = w_loc.unsqueeze(-1) * out_loc + w_far.unsqueeze(-1) * out_far
    d_tot = (gf * out_tot).sum(-1)
    d_out_loc = w_loc.unsqueeze(-1) * gf
    d_lse_loc = w_loc * ((gf * out_loc).sum(-1) - d_tot)
    d_sinks = (-w_sink * d_tot).unsqueeze(-1)
    p_far_tot = torch.exp(sc_far - ltot.unsqueeze(-1))
    ds_far = p_far_tot * ((gf @ v_rep.transpose(-1, -2)) - d_tot.unsqueeze(-1))
    dv_far = p_far_tot.transpose(-1, -2) @ gf
    dq_far = (ds_far @ k_rep) * scaling
    dk_far = (ds_far.transpose(-1, -2) @ qf) * scaling
    dq_loc, dk_loc, dv_loc = torch.autograd.grad((out_loc, lse_loc), (qf, kf, vf), (d_out_loc, d_lse_loc))
    dk_far_kv = dk_far.view(1, kv_heads, heads // kv_heads, length, head_dim).sum(2)
    dv_far_kv = dv_far.view(1, kv_heads, heads // kv_heads, length, head_dim).sum(2)
    for name, got, ref in (
        ("out", out_tot, out_ref),
        ("dq", dq_loc + dq_far, qr.grad),
        ("dk", dk_loc + dk_far_kv, kr.grad),
        ("dv", dv_loc + dv_far_kv, vr.grad),
        ("dsinks", d_sinks, sr.grad),
    ):
        err = ((got.double() - ref).norm() / ref.norm().clamp(min=1e-6)).item()
        assert err < 1e-4, f"fp32 split oracle {name} err {err:.2e}"

    # Negative control on real bf16 H200 _SplitDenseFA3Merge: flip d_lse_loc sign and assert failure.
    orig_bwd = flex_mod._SplitDenseFA3Merge.backward

    def bad_bwd(ctx, grad_out):
        res = list(orig_bwd(ctx, grad_out))
        if res[1] is not None:
            res[1] = -res[1]
        return tuple(res)

    q_b = torch.randn(1, 24, 2048, 128, device=DEV, dtype=torch.bfloat16)
    k_b = torch.randn(1, 8, 2048, 128, device=DEV, dtype=torch.bfloat16)
    v_b = torch.randn(1, 8, 2048, 128, device=DEV, dtype=torch.bfloat16)
    pb_b = torch.randn(1, 24, 2048, 1024, device=DEV, dtype=torch.bfloat16)
    s_b = torch.randn(1, 24, 2048, 1, device=DEV, dtype=torch.bfloat16)
    g_b = torch.randn(1, 2048, 24, 128, device=DEV, dtype=torch.bfloat16)

    def run_real(split: bool):
        q, k, v, pb, s = (t.clone().requires_grad_(True) for t in (q_b, k_b, v_b, pb_b, s_b))
        with mock.patch.object(flex_mod, "_SPLIT_FA3_ENABLED", split):
            out, _ = inkling2_relative_flex_attention(None, q, k, v, None, 128**-0.5, position_bias=pb, sinks=s)
            out.backward(g_b)
        return pb.grad

    ref_pb = run_real(False)
    with mock.patch.object(flex_mod._SplitDenseFA3Merge, "backward", staticmethod(bad_bwd)):
        bad_pb = run_real(True)
    neg_err = ((bad_pb.float() - ref_pb.float()).norm() / ref_pb.float().norm()).item()
    log(f"  d_correction fp32<1e-4 OK; flipped-sign negative control dpb err={neg_err:.2e} (>0.10 required)")
    assert neg_err > 0.10, f"negative control failed to detect flipped d_lse_loc sign ({neg_err:.2e})"


def _check_split_fa3_sinks_16k_and_ckpt() -> None:
    """Verify real [B, H, T, 1] per-position d_sinks at 16k and gradient checkpointing (reentrant & non-reentrant)."""
    torch.manual_seed(73)
    heads, kv_heads, head_dim, extent = 24, 8, 128, 1024
    scaling = head_dim**-0.5

    # 16k real per-position sinks parity where far keys carry >93% of attention mass.
    length = 16384
    q0 = torch.randn(1, heads, length, head_dim, device=DEV, dtype=torch.bfloat16)
    k0 = torch.randn(1, kv_heads, length, head_dim, device=DEV, dtype=torch.bfloat16)
    v0 = torch.randn(1, kv_heads, length, head_dim, device=DEV, dtype=torch.bfloat16)
    pb0 = torch.randn(1, heads, length, extent, device=DEV, dtype=torch.bfloat16)
    s0 = torch.randn(1, heads, length, 1, device=DEV, dtype=torch.bfloat16) * 2.0
    grad = torch.randn(1, length, heads, head_dim, device=DEV, dtype=torch.bfloat16)

    def run_16k(split: bool):
        q, k, v, pb, s = (t.clone().requires_grad_(True) for t in (q0, k0, v0, pb0, s0))
        with mock.patch.object(flex_mod, "_SPLIT_FA3_ENABLED", split):
            out, _ = inkling2_relative_flex_attention(None, q, k, v, None, scaling, position_bias=pb, sinks=s)
            out.backward(grad)
        return out.detach(), q.grad, k.grad, v.grad, pb.grad, s.grad

    ref = run_16k(False)
    got = run_16k(True)
    errs = {
        n: ((g.float() - r.float()).norm() / r.float().norm().clamp(min=1e-6)).item()
        for n, g, r in zip(("out", "dq", "dk", "dv", "dpb", "dsinks"), got, ref, strict=True)
    }
    log("  split_fa3 16k sinks: " + ", ".join(f"{k}={v:.2e}" for k, v in errs.items()))
    for k_name, val in errs.items():
        assert val < 2e-2, f"16k split_fa3 {k_name} err {val:.2e}"

    # Gradient checkpointing parity (both use_reentrant=True and False) at 2048 tokens.
    c_len = 2048
    qc, kc, vc, pbc, sc = (t[:, :, :c_len].clone() for t in (q0, k0, v0, pb0, s0))
    gc = grad[:, :c_len].clone()

    def run_ckpt(use_ckpt: bool, reentrant: bool = True):
        q, k, v, pb, s = (t.clone().requires_grad_(True) for t in (qc, kc, vc, pbc, sc))
        with mock.patch.object(flex_mod, "_SPLIT_FA3_ENABLED", True):
            if use_ckpt:

                def fn(qi, ki, vi, pbi, si):
                    res, _ = inkling2_relative_flex_attention(
                        None, qi, ki, vi, None, scaling, position_bias=pbi, sinks=si
                    )
                    return res

                out = ckpt_mod.checkpoint(fn, q, k, v, pb, s, use_reentrant=reentrant)
            else:
                out, _ = inkling2_relative_flex_attention(None, q, k, v, None, scaling, position_bias=pb, sinks=s)
            out.backward(gc)
        return q.grad, k.grad, v.grad, pb.grad, s.grad

    plain = run_ckpt(False)
    for reentrant in (True, False):
        ck = run_ckpt(True, reentrant=reentrant)
        for idx, (g, r) in enumerate(zip(ck, plain, strict=True)):
            err = ((g.float() - r.float()).norm() / r.float().norm().clamp(min=1e-6)).item()
            assert err < 1e-4, f"ckpt(reentrant={reentrant}) grad[{idx}] err {err:.2e}"
    log("  split_fa3 grad_checkpointing (reentrant=True & False) parity OK")


@gpu_test_main(exact_world_size=1, prefix="inkling2_opt_parity", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    for blocks in (0, 1, 8):
        for nq in (1, 3):
            for train_q in (False, True):
                record_check(
                    checks,
                    f"block_residual[K={blocks}-Q={nq}-trainQ={train_q}]",
                    lambda b=blocks, q=nq, tq=train_q: _check_block_residual(b, q, tq),
                )
    record_check(checks, "message_residual_and_memory", _check_message_residual_and_memory)
    record_check(checks, "message_gate", _check_message_gate)
    record_check(checks, "batched_relative_flex", _check_batched_relative_flex)
    record_check(checks, "split_fa3_lse_log_base", _check_split_fa3_lse_log_base)
    record_check(checks, "split_fa3_d_correction_and_neg_ctrl", _check_split_fa3_d_correction_and_neg_ctrl)
    record_check(checks, "split_fa3_attention", _check_split_fa3_attention)
    record_check(checks, "split_fa3_sinks_16k_and_ckpt", _check_split_fa3_sinks_16k_and_ckpt)
    record_check(checks, "l2_clip_and_gated_oproj", _check_l2_clip_and_gated_oproj)
    record_check(checks, "softcapped_silu", _check_softcapped_silu)
    # Run FLCE last because Liger class-patches Inkling2LoopForCausalLM process-wide.
    record_check(checks, "flce_inkling2_loop", _check_flce_inkling2_loop)
    return {"checks": checks}


if __name__ == "__main__":
    run()
