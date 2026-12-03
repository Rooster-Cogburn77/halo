#!/usr/bin/env python
"""GPU parity and peak-memory checks for Inkling-2 / Inkling-2-Mini optimizations: fused Triton block/message
attention residuals, fused message gate, native unweighted RMSNorm, softcap+vocab-cut Liger FLCE, batched
``inkling2_relative_flex``, and (when enabled) packed Triton ``softcapped_silu``."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers import AutoModelForCausalLM

from halo.kernels.fused_glu import GluCombine
from halo.kernels.inkling2_residual import block_attention_residual_eager
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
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
    warm_inkling2_relative_flex_kernels(model, dtype=torch.float32, device=torch.device(DEV))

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


def _check_softcapped_silu_if_present() -> None:
    if not hasattr(GluCombine, "softcapped_silu"):
        log("  softcapped_silu not installed (sensitive path not applied); skipped")
        return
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
    record_check(checks, "softcapped_silu", _check_softcapped_silu_if_present)
    # Run FLCE last because Liger class-patches Inkling2LoopForCausalLM process-wide.
    record_check(checks, "flce_inkling2_loop", _check_flce_inkling2_loop)
    return {"checks": checks}


if __name__ == "__main__":
    run()
