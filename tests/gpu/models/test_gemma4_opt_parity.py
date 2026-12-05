#!/usr/bin/env python
"""GPU parity, negative controls, Triton compiler metadata, and H200 roofline benchmarks for Gemma 4 levers."""

from __future__ import annotations

import inspect
from unittest.mock import patch

import torch
import torch.nn.functional as F
import triton
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import Gemma4Config, Gemma4ForConditionalGeneration
from transformers.models.gemma4 import modeling_gemma4
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextDecoderLayer

from halo.distributed.expert_parallel.families import gemma4 as gemma4_ep
from halo.kernels.gemma4_rope import apply_gemma4_rope
from halo.kernels.grad_norm import fused_div_and_l2_norm_sq_, fused_l2_norm_sq
from halo.kernels.wide_head_attention import (
    _wide_fa_bwd_dk_kernel,
    _wide_fa_bwd_dq_kernel,
    _wide_fa_bwd_dv_kernel,
    _wide_fa_fwd_kernel,
    wide_head_flash_attention,
)
from halo.model_loading.liger.cross_entropy import _ChunkedSoftcapFusedCE, _flce_chunk_rows
from halo.model_loading.liger.dispatch import apply_liger_kernel
from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.backend_setup import patch_sdpa_for_wide_heads
from halo.models.attention.sdpa_flex_sliding import register_flex_sliding_attention
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import cos_sim, fro_rel_err

H200_BF16_PEAK_TFLOPS = 989.0


def _rms_normed(*shape, generator):
    x = torch.randn(*shape, device="cuda", generator=generator)
    return (x * x.pow(2).mean(-1, keepdim=True).rsqrt()).bfloat16().requires_grad_()


def _dump_triton_meta(autotuner, label: str) -> None:
    best = getattr(autotuner, "best_config", None)
    fn = getattr(autotuner, "fn", autotuner)
    stack, seen, hits = [getattr(fn, "device_caches", None), getattr(fn, "cache", None)], set(), []
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        if hasattr(cur, "n_regs") or hasattr(cur, "n_spills"):
            hits.append(cur)
        elif isinstance(cur, dict):
            stack.extend(cur.values())
        elif isinstance(cur, (list, tuple)):
            stack.extend(cur)
    bnw, bns = getattr(best, "num_warps", None), getattr(best, "num_stages", None)
    tags = []
    for k in hits:
        md = getattr(k, "metadata", None)
        nw, ns = getattr(md, "num_warps", None), getattr(md, "num_stages", None)
        sh = getattr(md, "shared", None) if md is not None else getattr(k, "shared", None)
        asm = getattr(k, "asm", None) or {}
        ptx = asm.get("ptx", "") if isinstance(asm, dict) else ""
        wg, ms = ptx.count("wgmma.mma_async"), ptx.count("mma.sync")
        t = (
            f"n_regs={getattr(k, 'n_regs', None)} n_spills={getattr(k, 'n_spills', None)} "
            f"shared={sh} w={nw} st={ns} wgmma={wg} mma_sync={ms}"
        )
        if (nw, ns) == (bnw, bns) and t not in tags:
            tags.append(t)
    meta_str = " ; ".join(tags) if tags else (f"n_regs={getattr(hits[-1], 'n_regs', None)} n_spills={getattr(hits[-1], 'n_spills', None)}" if hits else "no-cache-entry")
    print(f"  [TRITON-META {label}] best={best} | {meta_str}", flush=True)


def test_wide_fa_parity_and_negative_controls():
    for batch, seq, scale in [(1, 1024, 1.0), (1, 1537, 1.0), (2, 1024, 512**-0.5), (1, 4096, 1.0)]:
        gen = torch.Generator(device="cuda").manual_seed(seq + batch)
        q = _rms_normed(batch, 16, seq, 512, generator=gen)
        k = _rms_normed(batch, 2, seq, 512, generator=gen)
        v = _rms_normed(batch, 2, seq, 512, generator=gen)
        grad = torch.randn(batch, seq, 16, 512, device="cuda", generator=gen).bfloat16()
        out = wide_head_flash_attention(q, k, v, scaling=scale)
        out.backward(grad)
        got = (out.detach(), q.grad.detach().clone(), k.grad.detach().clone(), v.grad.detach().clone())

        q64, k64, v64 = (t.detach().double().requires_grad_() for t in (q, k, v))
        causal = torch.ones(seq, seq, dtype=torch.bool, device="cuda").tril()
        scores = (q64 @ k64.repeat_interleave(8, 1).transpose(-1, -2)) * scale
        exp = (torch.softmax(scores.masked_fill(~causal, float("-inf")), -1) @ v64.repeat_interleave(8, 1)).transpose(
            1, 2
        )
        exp.backward(grad.double())
        ref = (exp.detach(), q64.grad, k64.grad, v64.grad)

        q2, k2, v2 = (t.detach().clone().requires_grad_() for t in (q, k, v))
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            sdpa_out = F.scaled_dot_product_attention(
                q2, k2.repeat_interleave(8, 1), v2.repeat_interleave(8, 1), is_causal=True, scale=scale
            ).transpose(1, 2)
        sdpa_out.backward(grad)
        sdpa_ref = (sdpa_out.detach(), q2.grad, k2.grad, v2.grad)

        et = [fro_rel_err(g, r) for g, r in zip(got, ref, strict=True)]
        es = [fro_rel_err(s, r) for s, r in zip(sdpa_ref, ref, strict=True)]
        print(
            f"  [wide_fa B={batch} S={seq} scale={scale:.3g}] "
            f"triton={[f'{x:.2e}' for x in et]} vs sdpa={[f'{x:.2e}' for x in es]}",
            flush=True,
        )
        for nm, a, b in zip(("out", "dq", "dk", "dv"), et, es, strict=True):
            assert a <= 2.0 * b + 2e-3, f"B={batch} S={seq} {nm}: {a:.3e} vs {b:.3e}"

    # Adversarial negative controls: bitwise causal isolation + non-vacuous scale perturbation
    gen = torch.Generator(device="cuda").manual_seed(77)
    q = _rms_normed(1, 16, 256, 512, generator=gen).detach()
    k = _rms_normed(1, 2, 256, 512, generator=gen).detach()
    v = _rms_normed(1, 2, 256, 512, generator=gen).detach()
    with torch.no_grad():
        base = wide_head_flash_attention(q, k, v, scaling=1.0)
        k_fut, v_fut = k.clone(), v.clone()
        k_fut[:, :, 128:] += 5.0
        v_fut[:, :, 128:] -= 5.0
        fut = wide_head_flash_attention(q, k_fut, v_fut, scaling=1.0)
        assert torch.equal(base[:, :128], fut[:, :128]), "causal leak from future tokens >=128 into <128"
        assert not torch.equal(base[:, 128:], fut[:, 128:]), "perturbing tokens >=128 had no effect"
        wrong_scale = wide_head_flash_attention(q, k, v, scaling=1.15)
        err_wrong = fro_rel_err(wrong_scale, base)
        print(f"  [NEG-CTRL wide_fa] causal_isolation=BITWISE_OK wrong_scale_err={err_wrong:.3e}", flush=True)
        assert err_wrong > 2e-2, f"parity bound vacuous: wrong scale err only {err_wrong:.3e}"


def test_wide_fa_roofline_and_compiler_meta():
    patch_sdpa_for_wide_heads()
    for b, s in [(1, 4096), (2, 4096), (1, 8192), (1, 16384)]:
        q = torch.randn(b, 16, s, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(b, 2, s, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(b, 2, s, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        gt = torch.randn(b, s, 16, 512, device="cuda", dtype=torch.bfloat16)

        def run_fwd():
            with torch.no_grad():
                wide_head_flash_attention(q, k, v, scaling=1.0)

        def run_tri():
            q.grad = k.grad = v.grad = None
            wide_head_flash_attention(q, k, v, scaling=1.0).backward(gt)

        def run_sdpa():
            q.grad = k.grad = v.grad = None
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                F.scaled_dot_product_attention(
                    q, k.repeat_interleave(8, 1), v.repeat_interleave(8, 1), is_causal=True, scale=1.0
                ).transpose(1, 2).backward(gt)

        ms_fwd = triton.testing.do_bench(run_fwd, warmup=5, rep=20)
        ms_tri = triton.testing.do_bench(run_tri, warmup=5, rep=20)
        ms_bwd = max(ms_tri - ms_fwd, 1e-6)
        ms_sdpa = triton.testing.do_bench(run_sdpa, warmup=3, rep=15)

        fwd_flops = 2.0 * b * 16 * s * s * 512
        bwd_flops = 5.0 * b * 16 * s * s * 512
        tf_fwd = fwd_flops / (ms_fwd * 1e9)
        tf_bwd = bwd_flops / (ms_bwd * 1e9)
        tf_tot = (fwd_flops + bwd_flops) / (ms_tri * 1e9)
        print(
            f"  [ROOFLINE GLOBAL B={b} S={s:5d}] SDPA={ms_sdpa:7.2f} ms -> WideFA={ms_tri:6.2f} ms "
            f"(fwd={ms_fwd:5.2f} [{tf_fwd:5.1f} TF, {100 * tf_fwd / H200_BF16_PEAK_TFLOPS:4.1f}%], "
            f"bwd={ms_bwd:6.2f} [{tf_bwd:5.1f} TF, {100 * tf_bwd / H200_BF16_PEAK_TFLOPS:4.1f}%], "
            f"tot={tf_tot:5.1f} TF) | {ms_sdpa / ms_tri:.2f}x",
            flush=True,
        )
        assert ms_tri < ms_sdpa, f"WideFA {ms_tri:.2f} >= SDPA {ms_sdpa:.2f}"
    _dump_triton_meta(_wide_fa_fwd_kernel, "wide_fa_fwd")
    q16 = torch.randn(1, 16, 16384, 512, device="cuda", dtype=torch.bfloat16)
    k16 = torch.randn(1, 2, 16384, 512, device="cuda", dtype=torch.bfloat16)
    v16 = torch.randn(1, 2, 16384, 512, device="cuda", dtype=torch.bfloat16)
    g16 = torch.randn(1, 16384, 16, 512, device="cuda", dtype=torch.bfloat16)
    sub = {}
    for nm, fl in (("dv", (False, False, True)), ("dk", (False, True, False)), ("dq", (True, False, False))):
        qt, kt, vt = (t.detach().requires_grad_(f) for t, f in zip((q16, k16, v16), fl, strict=True))
        o16 = wide_head_flash_attention(qt, kt, vt, scaling=1.0)
        def _run(o=o16, a=qt, b=kt, c=vt):
            a.grad = b.grad = c.grad = None
            o.backward(g16, retain_graph=True)
        sub[nm] = triton.testing.do_bench(_run, warmup=3, rep=10)
    print(f"  [SUBKERNEL BWD S=16384] dv={sub['dv']:.2f} ms dk={sub['dk']:.2f} ms dq={sub['dq']:.2f} ms", flush=True)
    _dump_triton_meta(_wide_fa_bwd_dv_kernel, "wide_fa_bwd_dv")
    _dump_triton_meta(_wide_fa_bwd_dk_kernel, "wide_fa_bwd_dk")
    _dump_triton_meta(_wide_fa_bwd_dq_kernel, "wide_fa_bwd_dq")


def _bench_flce_eager(xt, wt, tt, softcap):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    xe, we = xt.clone().requires_grad_(), wt.clone().requires_grad_()

    def run_e():
        xe.grad = we.grad = None
        logits = F.linear(xe, we)
        logits = torch.tanh(logits / softcap) * softcap
        F.cross_entropy(logits.float(), tt, ignore_index=-100).backward()

    run_e()
    mem = torch.cuda.max_memory_allocated() / 2**30
    ms = triton.testing.do_bench(run_e, warmup=3, rep=15)
    return ms, mem


def _bench_flce_chunked(xt, wt, tt, softcap, crows):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    xf, wf = xt.clone().requires_grad_(), wt.clone().requires_grad_()
    norm = float(xt.shape[0])

    def run_f():
        xf.grad = wf.grad = None
        _ChunkedSoftcapFusedCE.apply(xf, wf, tt, softcap, -100, norm, crows)[0].backward()

    run_f()
    mem = torch.cuda.max_memory_allocated() / 2**30
    ms = triton.testing.do_bench(run_f, warmup=3, rep=15)
    return ms, mem


def test_chunked_softcap_flce_parity_and_bench():
    V, H, softcap = 262144, 2816, 30.0
    for tag, T, xs, ws in (("linear_4k", 4096, 0.2, 0.05), ("saturated_2k", 2048, 3.0, 0.4)):
        torch.manual_seed(0 if tag == "linear_4k" else 1)
        x0 = torch.randn(T, H, device="cuda", dtype=torch.bfloat16) * xs
        w0 = torch.randn(V, H, device="cuda", dtype=torch.bfloat16) * ws
        tgt = torch.randint(0, V, (T,), device="cuda", dtype=torch.long)
        tgt[:128] = -100
        norm = float((tgt != -100).sum().item())
        crows = _flce_chunk_rows(T, V, 2)
        x1, w1 = x0.clone().requires_grad_(), w0.clone().requires_grad_()
        loss_f, acc_f = _ChunkedSoftcapFusedCE.apply(x1, w1, tgt, softcap, -100, norm, crows)
        loss_f.backward()
        x2, w2 = x0.clone().requires_grad_(), w0.clone().requires_grad_()
        logits = F.linear(x2, w2).float()
        max_raw = logits.detach().abs().max().item()
        loss_e = F.cross_entropy(torch.tanh(logits / softcap) * softcap, tgt, ignore_index=-100)
        loss_e.backward()
        exp_acc = (logits.detach().argmax(-1)[tgt != -100] == tgt[tgt != -100]).float().mean().item()
        ld, ad = abs(loss_f.item() - loss_e.item()), abs(acc_f.item() - exp_acc)
        dx, dw = fro_rel_err(x1.grad, x2.grad), fro_rel_err(w1.grad, w2.grad)
        print(
            f"  [ChunkFLCE {tag} T={T} chunk={crows} max|raw|={max_raw:.1f}] "
            f"loss_diff={ld:.2e} acc_diff={ad:.2e} dX={dx:.2e} dW={dw:.2e}",
            flush=True,
        )
        if tag == "saturated_2k":
            assert max_raw > 60.0, f"saturated test not saturated: {max_raw}"
        assert ld < 5e-3 and ad < 1e-2 and dx < 1.5e-2 and dw < 1.5e-2
        del x0, w0, x1, w1, x2, w2, logits
        torch.cuda.empty_cache()

    for T in (4096, 8192, 16384):
        xt = torch.randn(T, H, device="cuda", dtype=torch.bfloat16) * 0.2
        wt = torch.randn(V, H, device="cuda", dtype=torch.bfloat16) * 0.05
        tt = torch.randint(0, V, (T,), device="cuda", dtype=torch.long)
        crows = _flce_chunk_rows(T, V, 2)
        ms_e, mem_e = _bench_flce_eager(xt, wt, tt, softcap)
        ms_f, mem_f = _bench_flce_chunked(xt, wt, tt, softcap, crows)
        print(
            f"  [BENCH FLCE T={T:5d} chunk={crows}] Eager={ms_e:6.2f} ms ({mem_e:5.2f} GiB) -> "
            f"ChunkFLCE={ms_f:6.2f} ms ({mem_f:5.2f} GiB) | {ms_e / ms_f:.2f}x, -{mem_e - mem_f:.2f} GiB",
            flush=True,
        )
        assert mem_f < mem_e * 0.65


def test_gemma4_end_to_end_tiny_parity():
    patch_sdpa_for_wide_heads()
    name = register_flex_sliding_attention()
    text_cfg = {
        "vocab_size": 1024,
        "hidden_size": 256,
        "intermediate_size": 256,
        "moe_intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "num_global_key_value_heads": 2,
        "head_dim": 256,
        "global_head_dim": 512,
        "sliding_window": 64,
        "attention_k_eq_v": True,
        "layer_types": ["sliding_attention", "full_attention"],
        "enable_moe_block": False,
        "final_logit_softcapping": 30.0,
        "hidden_size_per_layer_input": 0,
        "num_kv_shared_layers": 0,
    }
    cfg_ref = Gemma4Config(text_config=dict(text_cfg))
    cfg_ref.text_config._attn_implementation = cfg_ref._attn_implementation = "sdpa"
    torch.manual_seed(0)
    ref32 = Gemma4ForConditionalGeneration(cfg_ref).cuda().float().train()
    ref_state = {k: v.detach().clone() for k, v in ref32.state_dict().items()}
    ids = torch.randint(3, 1024, (2, 128), device="cuda")
    labels = ids.clone()
    labels[:, :16] = -100
    attn_mask = torch.ones_like(ids)
    o32 = ref32(input_ids=ids, attention_mask=attn_mask, labels=labels, use_cache=False)
    o32.loss.backward()
    loss32 = o32.loss.item()
    grads32 = {n: p.grad.detach().clone() for n, p in ref32.named_parameters() if p.grad is not None}
    del ref32, o32

    ref16 = Gemma4ForConditionalGeneration(cfg_ref).cuda().train()
    ref16.load_state_dict(ref_state)
    ref16.to(torch.bfloat16)
    o16 = ref16(input_ids=ids, attention_mask=attn_mask, labels=labels, use_cache=False)
    o16.loss.backward()
    loss16 = o16.loss.item()
    grads16 = {n: p.grad.detach().clone() for n, p in ref16.named_parameters() if p.grad is not None}
    del ref16, o16

    cfg_opt = Gemma4Config(text_config=dict(text_cfg))
    cfg_opt.text_config._attn_implementation = cfg_opt._attn_implementation = name
    applied = apply_liger_kernel(cfg_opt, needs_ep_layers=False)
    assert applied and applied.get("fused_linear_cross_entropy") is True, applied
    opt_m = Gemma4ForConditionalGeneration(cfg_opt).cuda().train()
    opt_m.load_state_dict(ref_state)
    opt_m.to(torch.bfloat16)

    fa3_calls, mask_info = [], []
    real_fa3 = sdpa_flex_sliding._fa3_sliding_attention
    real_mask = sdpa_flex_sliding._flex_sliding_mask

    def spy_fa3(*a, **kw):
        fa3_calls.append(1)
        return real_fa3(*a, **kw)

    def spy_mask(*a, **kw):
        res = real_mask(*a, **kw)
        mask_info.append((sorted(kw.keys()), None if res is None else tuple(res.shape)))
        return res

    default_fa3 = []
    with (
        torch.no_grad(),
        patch.object(sdpa_flex_sliding, "_fa3_sliding_attention", lambda *a, **kw: default_fa3.append(1) or real_fa3(*a, **kw)),
    ):
        opt_m(input_ids=ids, attention_mask=attn_mask, use_cache=False)
    assert len(default_fa3) == 0
    wf_off, wf_on = [], []
    real_wf = sdpa_flex_sliding.wide_head_flash_attention
    with (
        torch.no_grad(),
        patch.object(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", 0),
        patch.object(sdpa_flex_sliding, "wide_head_flash_attention", lambda *a, **kw: wf_off.append(1) or real_wf(*a, **kw)),
    ):
        opt_m(input_ids=ids, attention_mask=attn_mask, use_cache=False)
    with (
        torch.no_grad(),
        patch.object(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", 0),
        patch.object(sdpa_flex_sliding, "_FA3_SLIDING_MIN_SEQ", 64),
        patch.object(sdpa_flex_sliding, "wide_head_flash_attention", lambda *a, **kw: wf_on.append(1) or real_wf(*a, **kw)),
    ):
        opt_m(input_ids=ids, attention_mask=attn_mask, use_cache=False)
    assert len(wf_off) == 0 and len(wf_on) == 1, f"wide_fa guard off={len(wf_off)} on={len(wf_on)}"
    with (
        patch.object(sdpa_flex_sliding, "_FA3_SLIDING_MIN_SEQ", 0),
        patch.object(sdpa_flex_sliding, "_fa3_sliding_attention", spy_fa3),
        patch.dict(sdpa_flex_sliding.ALL_MASK_ATTENTION_FUNCTIONS._global_mapping, {name: spy_mask}),
    ):
        opt_out = opt_m(input_ids=ids, attention_mask=attn_mask, labels=labels, use_cache=False)
    assert opt_out.logits is None
    opt_out.loss.backward()
    opt_grads = {n: p.grad.detach() for n, p in opt_m.named_parameters() if p.grad is not None}
    assert opt_m.lm_head.weight is opt_m.model.language_model.embed_tokens.weight, "expected tied head"
    assert opt_grads.keys() == grads32.keys(), sorted(opt_grads.keys() ^ grads32.keys())
    opt_lerr, sdpa_lerr = abs(opt_out.loss.item() - loss32), abs(loss16 - loss32)
    rows = [
        (n, fro_rel_err(opt_grads[n], grads32[n]), fro_rel_err(grads16[n], grads32[n]), cos_sim(opt_grads[n], grads16[n], label=n))
        for n in grads32
    ]
    rows.sort(key=lambda r: r[1], reverse=True)
    worst_cos = min(r[3] for r in rows)
    print(f"  [E2E tiny Gemma4 vs fp32] opt_lerr={opt_lerr:.2e} sdpa_lerr={sdpa_lerr:.2e} worst_cos={worst_cos:.5f} fa3_calls={len(fa3_calls)} masks={mask_info}", flush=True)
    for n, oe, se, cs in rows[:5]:
        print(f"    param {n}: opt_err={oe:.2e} sdpa_err={se:.2e} cos={cs:.5f}", flush=True)
    assert opt_lerr <= 2.0 * sdpa_lerr + 2e-2
    assert worst_cos > 0.99, f"worst_cos={worst_cos:.5f} ({rows[0]})"
    for n, oe, se, _ in rows:
        assert oe <= 2.0 * se + 1e-2, f"{n}: opt_err={oe:.2e} vs sdpa_err={se:.2e}"
    assert len(fa3_calls) == 1, f"expected 1 FA3 sliding call on single-doc batch, got {len(fa3_calls)}"
    assert mask_info and all(shape is None for _, shape in mask_info), f"expected zero dense masks, got {mask_info}"

    # Negative control: packed 2-doc position_ids must NOT bypass dense mask or hit single-doc FA3
    packed_fa3, packed_masks = [], []
    pos_packed = torch.cat([torch.arange(64), torch.arange(64)]).unsqueeze(0).expand(2, -1).cuda()
    with (
        torch.no_grad(),
        patch.object(sdpa_flex_sliding, "_FA3_SLIDING_MIN_SEQ", 0),
        patch.object(sdpa_flex_sliding, "_fa3_sliding_attention", lambda *a, **kw: packed_fa3.append(1) or real_fa3(*a, **kw)),
        patch.dict(sdpa_flex_sliding.ALL_MASK_ATTENTION_FUNCTIONS._global_mapping, {name: lambda *a, **kw: (r := real_mask(*a, **kw), packed_masks.append(None if r is None else tuple(r.shape)))[0]}),
    ):
        opt_m(input_ids=ids, position_ids=pos_packed, use_cache=False)
    print(f"  [NEG-CTRL packed_mask] packed_fa3={len(packed_fa3)} packed_masks={packed_masks}", flush=True)
    assert len(packed_fa3) == 0 and any(s is not None for s in packed_masks), "packed batch bypassed dense mask"


def test_gemma4_mlp_overlap_bit_exact():
    cfg = Gemma4Config(text_config={
        "vocab_size": 256, "hidden_size": 256, "intermediate_size": 256, "moe_intermediate_size": 128,
        "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2, "num_global_key_value_heads": 2, "head_dim": 64, "global_head_dim": 64,
        "sliding_window": 64, "layer_types": ["sliding_attention"], "enable_moe_block": True,
        "num_experts": 4, "top_k_experts": 2, "hidden_size_per_layer_input": 0, "num_kv_shared_layers": 0,
    }).text_config
    cfg._attn_implementation = "sdpa"
    gemma4_ep.patch_gemma4_decoder_mlp_overlap()

    class _MockEP(gemma4_ep.EPGemma4MoELayer):
        def __init__(self, orig):
            torch.nn.Module.__init__(self)
            self.ep_size, self.orig = 2, orig
        def forward(self, h, idx, w):
            return self.orig(h, idx, w)

    torch.manual_seed(11)
    layer = Gemma4TextDecoderLayer(cfg, layer_idx=0).cuda().bfloat16().train()
    layer.experts = _MockEP(layer.experts)
    x0 = torch.randn(2, 64, 256, device="cuda", dtype=torch.bfloat16)
    th = torch.linspace(0.0, 1.5, 64, device="cuda")[:, None] * torch.linspace(0.1, 1.0, 64, device="cuda")[None, :]
    pos_emb = (th.cos()[None].expand(2, -1, -1).bfloat16(), th.sin()[None].expand(2, -1, -1).bfloat16())
    g0 = torch.randn_like(x0)

    def run_once(ov: bool):
        layer.zero_grad(set_to_none=True)
        x = x0.clone().requires_grad_()
        with patch.object(gemma4_ep, "_GEMMA4_MLP_OVERLAP_ENABLED", ov):
            out = layer(x, position_embeddings=pos_emb, shared_kv_states={})
        out.backward(g0)
        torch.cuda.synchronize()
        return out.detach().clone(), x.grad.detach().clone(), {n: p.grad.detach().clone() for n, p in layer.named_parameters() if p.grad is not None}

    o0, dx0, g_0 = run_once(False)
    o1, dx1, g_1 = run_once(True)
    assert torch.equal(o0, o1) and torch.equal(dx0, dx1) and g_0.keys() == g_1.keys()
    for nm in g_0:
        assert torch.equal(g_0[nm], g_1[nm]), f"overlap grad {nm} diverged"
    print(f"  [MLP-OVERLAP BIT-EXACT] fwd=EXACT dx=EXACT params={len(g_0)}/EXACT", flush=True)
    ckpt_off, ckpt_hits, real_ckpt = [], [], gemma4_ep._SCOPED_AUTO_CKPT
    with patch.object(gemma4_ep, "_GEMMA4_AUTO_GC_MIN_TOKENS", 64), patch.object(gemma4_ep, "_SCOPED_AUTO_CKPT", lambda fn, *a, **kw: (ckpt_off.append(1), real_ckpt(fn, *a, **kw))[1]):
        run_once(True)
    assert len(ckpt_off) == 0, f"B*S>64 at S=64 unexpectedly triggered auto-gc: {len(ckpt_off)}"
    with patch.object(gemma4_ep, "_GEMMA4_AUTO_GC_MIN_TOKENS", 32), patch.object(gemma4_ep, "_SCOPED_AUTO_CKPT", lambda fn, *a, **kw: (ckpt_hits.append(1), real_ckpt(fn, *a, **kw))[1]):
        o_gc, dx_gc, g_gc = run_once(True)
    assert len(ckpt_hits) == 1 and torch.equal(o0, o_gc) and torch.equal(dx0, dx_gc)
    for nm in g_0:
        assert torch.equal(g_0[nm], g_gc[nm]), f"auto-gc grad {nm} diverged"
    print(f"  [AUTO-GC BIT-EXACT] calls={len(ckpt_hits)} fwd=EXACT dx=EXACT params={len(g_gc)}/EXACT", flush=True)


def test_fused_grad_norm_parity_and_bench():
    torch.manual_seed(3)
    exp0 = [torch.randn(sh, device="cuda", dtype=torch.bfloat16) * 0.1 for sh in [(16, 1024, 512)] * 16 + [(16, 512, 1024)] * 16]
    fsdp0 = [torch.randn(sh, device="cuda", dtype=torch.bfloat16) * 0.1 for sh in [(1024, 512)] * 64 + [(2816,)] * 256]
    er, eg = [t.clone() for t in exp0], [t.clone() for t in exp0]
    for t in er:
        t.div_(2)
    re = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(er, dtype=torch.float32))).pow(2)
    ge = fused_div_and_l2_norm_sq_(eg, 2, device=eg[0].device)
    for a, b in zip(eg, er, strict=True):
        assert torch.equal(a, b)
    rel_e = abs(ge.item() - re.item()) / max(re.item(), 1e-12)
    rf = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(fsdp0, dtype=torch.float32))).pow(2)
    gf = fused_l2_norm_sq(fsdp0, device=fsdp0[0].device)
    rel_f = abs(gf.item() - rf.item()) / max(rf.item(), 1e-12)
    assert rel_e < 1e-5 and rel_f < 1e-5
    mr = triton.testing.do_bench(lambda: ([t.div_(1.0) for t in er], torch.linalg.vector_norm(torch.stack(torch._foreach_norm(er, dtype=torch.float32))).pow(2), torch.linalg.vector_norm(torch.stack(torch._foreach_norm(fsdp0, dtype=torch.float32))).pow(2)), warmup=5, rep=20)
    mo = triton.testing.do_bench(lambda: (fused_div_and_l2_norm_sq_(eg, 1.0, device=eg[0].device), fused_l2_norm_sq(fsdp0, device=fsdp0[0].device)), warmup=5, rep=20)
    print(f"  [GRAD-NORM 352t] div_=BIT_EXACT rel_e={rel_e:.2e} rel_f={rel_f:.2e} | ATen={mr:.2f}ms -> Fused={mo:.2f}ms ({mr / mo:.2f}x)", flush=True)



def test_gemma4_rope_bit_exact():
    orig_rope = modeling_gemma4.apply_rotary_pos_emb
    print(f"  [ROPE ORIG SIG] {inspect.signature(orig_rope)}", flush=True)
    for unsqueeze_dim in (1, 2):
        for B, H, S, D, bc in ((1, 16, 4096, 256, 1), (2, 16, 2048, 512, 2), (2, 8, 1024, 256, 1)):
            torch.manual_seed(D + B + unsqueeze_dim)
            x_base = torch.randn(B, S, H, D, device="cuda", dtype=torch.bfloat16)
            th = torch.randn(bc, S, D, device="cuda", dtype=torch.float32)
            cos, sin = th.cos().bfloat16(), th.sin().bfloat16()
            if unsqueeze_dim == 1:
                xr = x_base.clone().transpose(1, 2).requires_grad_()
                xf = x_base.clone().transpose(1, 2).requires_grad_()
                dy = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
            else:
                xr = x_base.clone().requires_grad_()
                xf = x_base.clone().requires_grad_()
                dy = torch.randn(B, S, H, D, device="cuda", dtype=torch.bfloat16)
            yr = orig_rope(xr, cos, sin, unsqueeze_dim=unsqueeze_dim)
            yf = apply_gemma4_rope(xf, cos, sin, unsqueeze_dim=unsqueeze_dim)
            yr.backward(dy)
            yf.backward(dy)
            assert torch.equal(yf, yr), f"RoPE fwd diff u={unsqueeze_dim} {(B, H, S, D)}"
            assert torch.equal(xf.grad, xr.grad), f"RoPE bwd diff u={unsqueeze_dim} {(B, H, S, D)}"
    for D in (256, 512):
        xb = torch.randn(1, 8192, 16, D, device="cuda", dtype=torch.bfloat16).transpose(1, 2).requires_grad_()
        th = torch.randn(1, 8192, D, device="cuda", dtype=torch.float32)
        c, s = th.cos().bfloat16(), th.sin().bfloat16()
        g = torch.randn(1, 16, 8192, D, device="cuda", dtype=torch.bfloat16)
        me = triton.testing.do_bench(lambda: (y := orig_rope(xb, c, s), y.backward(g), setattr(xb, "grad", None)), warmup=5, rep=20)
        mf = triton.testing.do_bench(lambda: (y := apply_gemma4_rope(xb, c, s), y.backward(g), setattr(xb, "grad", None)), warmup=5, rep=20)
        print(f"  [ROPE BIT-EXACT D={D} S=8192 H=16] fwd=EXACT bwd=EXACT | Eager={me:.2f}ms -> Fused={mf:.2f}ms ({me / mf:.2f}x)", flush=True)
    # Real Gemma4 sliding+global model: prove fused RoPE actually fires (0 fallbacks) and is bit-exact vs unpatched
    cfg = Gemma4Config(text_config={
        "vocab_size": 256, "hidden_size": 256, "intermediate_size": 256, "moe_intermediate_size": 128,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "num_global_key_value_heads": 2,
        "head_dim": 256, "global_head_dim": 512, "sliding_window": 64, "attention_k_eq_v": True,
        "layer_types": ["sliding_attention", "full_attention"], "enable_moe_block": False,
        "hidden_size_per_layer_input": 0, "num_kv_shared_layers": 0,
    })
    cfg.text_config._attn_implementation = cfg._attn_implementation = "sdpa"
    torch.manual_seed(9)
    m = Gemma4ForConditionalGeneration(cfg).cuda().bfloat16().train()
    ids = torch.randint(3, 256, (1, 64), device="cuda")
    m.zero_grad(set_to_none=True)
    y_ref = m(input_ids=ids, use_cache=False).logits
    y_ref.sum().backward()
    g_ref = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
    gemma4_ep.patch_gemma4_fused_rope()
    assert getattr(modeling_gemma4.apply_rotary_pos_emb, "_halo_gemma4_fused_rope", False)
    hits, misses = [], []
    real_can = gemma4_ep.can_use_gemma4_rope
    def spy_can(x, cos, sin, unsqueeze_dim=1):
        ok = real_can(x, cos, sin, unsqueeze_dim)
        if ok:
            hits.append((tuple(x.shape), unsqueeze_dim))
        else:
            misses.append((tuple(x.shape), str(x.dtype), x.stride(), tuple(cos.shape), str(cos.dtype), cos.stride(), unsqueeze_dim))
        return ok
    m.zero_grad(set_to_none=True)
    with patch.object(gemma4_ep, "can_use_gemma4_rope", spy_can):
        y_opt = m(input_ids=ids, use_cache=False).logits
        y_opt.sum().backward()
    print(f"  [ROPE REAL-GEMMA4] hits={len(hits)} misses={len(misses)} sample_hits={hits[:4]} sample_misses={misses[:2]}", flush=True)
    if misses:
        print(f"  [ROPE ORIG SRC]\n{inspect.getsource(orig_rope)}", flush=True)
    assert len(hits) >= 4 and len(misses) == 0, f"RoPE fallback in real Gemma4: hits={len(hits)} misses={misses[:2]}"
    assert torch.equal(y_opt, y_ref), "real Gemma4 logits diverged under fused RoPE"
    for n, gr in g_ref.items():
        assert torch.equal(m.get_parameter(n).grad, gr), f"real Gemma4 grad {n} diverged under fused RoPE"
    print(f"  [ROPE REAL-GEMMA4 BIT-EXACT] hits={len(hits)} logits=EXACT params={len(g_ref)}/EXACT", flush=True)


@gpu_test_main(exact_world_size=1, prefix="gemma4_opt_parity")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "wide_fa_parity_and_negative_controls", test_wide_fa_parity_and_negative_controls)
    record_check(checks, "wide_fa_roofline_and_compiler_meta", test_wide_fa_roofline_and_compiler_meta)
    record_check(checks, "chunked_softcap_flce_parity_and_bench", test_chunked_softcap_flce_parity_and_bench)
    record_check(checks, "gemma4_end_to_end_tiny_parity", test_gemma4_end_to_end_tiny_parity)
    record_check(checks, "gemma4_mlp_overlap_bit_exact", test_gemma4_mlp_overlap_bit_exact)
    record_check(checks, "fused_grad_norm_parity_and_bench", test_fused_grad_norm_parity_and_bench)
    record_check(checks, "gemma4_rope_bit_exact", test_gemma4_rope_bit_exact)
    return {"checks": checks}


if __name__ == "__main__":
    run()
