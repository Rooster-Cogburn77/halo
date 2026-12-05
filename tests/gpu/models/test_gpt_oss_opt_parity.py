#!/usr/bin/env python
"""GPU parity, negative controls, real-model hit assertions, and H200 microbenchmarks for opt-gpt-oss levers."""

from __future__ import annotations

import copy
import os
import types
from unittest.mock import patch

import torch
import torch.nn as nn
import transformers.models.gpt_oss.modeling_gpt_oss as gpt_oss_modeling
import triton
from transformers import GptOssConfig, GptOssForCausalLM

from halo.callbacks.balancing import apply_balancing_mode
from halo.distributed.expert_parallel.families import gpt_oss as gpt_oss_ep
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels import moe_expert_bias as meb
from halo.kernels.fused_glu import GluCombine
from halo.kernels.grad_norm import fused_div_and_l2_norm_sq_, fused_l2_norm_sq
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.moe_expert_bias import (
    add_expert_bias_inplace,
    fused_packed_gptoss_glu_bias,
    fused_unpermute_with_expert_bias,
    reduce_expert_bias_grad,
)
from halo.kernels.moe_permute import MoEExpertBiasGather, MoEWeightedUnpermute, build_inv_map
from halo.model_loading.liger import cross_entropy as liger_ce
from halo.model_loading.liger import dispatch as liger_dispatch
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.moe.router_logits import declared_routers, honors_router_logits_flag
from halo.optimizers.adamw_bf16 import _MAX_TENSORS_PER_LAUNCH, AdamWBF16, _tensors_per_launch
from tests.common.adamw_bf16_reference import PerParameterAdamWBF16
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_GPTOSS_CONFIG
from tests.common.numerics import cos_sim, max_abs_rel_err
from tests.common.routed_first_step import RoutedStep, capturing_routed_forwards, pinned_reference_routing
from tests.common.tolerances import TOL


def test_fused_grad_norm_parity_and_bench():
    """Bit-exact in-place div_ + fp32 norm-sq parity on GPT-OSS-20B EP2 shapes (16 local experts x 24 layers)."""
    torch.manual_seed(3)
    exp0 = [
        torch.randn(sh, device="cuda", dtype=torch.bfloat16) * 0.1
        for sh in [(16, 2880, 2880)] * 24 + [(16, 2880)] * 24
    ]
    fsdp0 = [torch.randn(sh, device="cuda", dtype=torch.bfloat16) * 0.1 for sh in [(2880, 2880)] * 48 + [(2880,)] * 96]
    er, eg = [t.clone() for t in exp0], [t.clone() for t in exp0]
    for t in er:
        t.div_(2)
    re = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(er, dtype=torch.float32))).pow(2)
    ge = fused_div_and_l2_norm_sq_(eg, 2, device=eg[0].device)
    for a, b in zip(eg, er, strict=True):
        assert torch.equal(a, b), "fused expert div_ diverged from ATen div_"
    rel_e = abs(ge.item() - re.item()) / max(re.item(), 1e-12)
    rf = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(fsdp0, dtype=torch.float32))).pow(2)
    gf = fused_l2_norm_sq(fsdp0, device=fsdp0[0].device)
    rel_f = abs(gf.item() - rf.item()) / max(rf.item(), 1e-12)
    assert rel_e < 1e-5 and rel_f < 1e-5, f"grad_norm rel err too high: rel_e={rel_e:.2e} rel_f={rel_f:.2e}"
    mr = triton.testing.do_bench(
        lambda: (
            [t.div_(1.0) for t in er],
            torch.linalg.vector_norm(torch.stack(torch._foreach_norm(er, dtype=torch.float32))).pow(2),
            torch.linalg.vector_norm(torch.stack(torch._foreach_norm(fsdp0, dtype=torch.float32))).pow(2),
        ),
        warmup=5,
        rep=20,
    )
    mo = triton.testing.do_bench(
        lambda: (
            fused_div_and_l2_norm_sq_(eg, 1.0, device=eg[0].device),
            fused_l2_norm_sq(fsdp0, device=fsdp0[0].device),
        ),
        warmup=5,
        rep=20,
    )
    print(
        f"  [GRAD-NORM GPTOSS] div_=BIT_EXACT rel_e={rel_e:.2e} rel_f={rel_f:.2e} | "
        f"ATen={mr:.2f}ms -> Fused={mo:.2f}ms ({mr / mo:.2f}x)",
        flush=True,
    )


def test_gpt_oss_auto_gc_parity_hits_and_aux_loss():
    """Real tiny GptOssForCausalLM: per-seq S auto-GC hits every layer when S > threshold, skips B*S > threshold
    when S <= threshold (batch: max guard), skips use_cache=True, and preserves aux_loss router grads."""
    cfg_dict = {**TINY_GPTOSS_CONFIG, "num_hidden_layers": 2, "router_aux_loss_coef": 0.5}
    torch.manual_seed(1234)
    model = GptOssForCausalLM(GptOssConfig(**cfg_dict)).cuda().bfloat16().train()
    for router in declared_routers(model):
        nn.init.normal_(router.module.weight, std=0.1)
    apply_balancing_mode(model, "aux_loss", is_moe=True)
    gpt_oss_ep.patch_gpt_oss_auto_gc()

    gen = torch.Generator(device="cuda").manual_seed(42)
    ids_b2 = torch.randint(0, model.config.vocab_size, (2, 64), generator=gen, device="cuda")
    ids_b4 = torch.randint(0, model.config.vocab_size, (4, 64), generator=gen, device="cuda")

    def run_step(ids: torch.Tensor, coef: float, min_tokens: int, *, use_cache: bool = False):
        batch = {"input_ids": ids, "labels": ids, "use_cache": use_cache}
        hits = []
        real_ckpt = gpt_oss_ep._SCOPED_AUTO_CKPT

        def spy_ckpt(fn, *a, **kw):
            hits.append(1)
            return real_ckpt(fn, *a, **kw)

        model.zero_grad(set_to_none=True)
        model.router_aux_loss_coef = coef
        with (
            patch.object(gpt_oss_ep, "_GPTOSS_AUTO_GC_MIN_TOKENS", min_tokens),
            patch.object(gpt_oss_ep, "_SCOPED_AUTO_CKPT", spy_ckpt),
        ):
            out = model(**batch)
            out.loss.backward()
        rgrad = torch.cat([r.module.weight.grad.float().flatten() for r in declared_routers(model)])
        pgrads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        return float(out.loss.item()), rgrad, pgrads, len(hits)

    # Default off + below-seq negative controls + batch: max guard (B*S=256 > 64, S=64 <= 64 -> 0 hits!).
    loss_ref, r_ref, g_ref, hits_off = run_step(ids_b2, 0.5, 0)
    _, r_ref0, _, hits_below = run_step(ids_b2, 0.0, 64)
    _, _, _, hits_batch_max = run_step(ids_b4, 0.5, 64)
    _, _, _, hits_cache = run_step(ids_b2, 0.5, 32, use_cache=True)
    assert hits_off == 0 and hits_below == 0 and hits_batch_max == 0 and hits_cache == 0, (
        f"auto-GC fired unexpectedly: off={hits_off} below={hits_below} bmax={hits_batch_max} cache={hits_cache}"
    )

    # Above-seq auto-GC (S=64 > 32): must hit EVERY decoder layer with 0 misses.
    loss_gc, r_gc, g_gc, hits_on = run_step(ids_b2, 0.5, 32)
    _, r_gc0, _, hits_on0 = run_step(ids_b2, 0.0, 32)
    assert hits_on == 2 and hits_on0 == 2, f"expected 2 auto-GC hits (all layers), got {hits_on}, {hits_on0}"

    plain_aux = r_ref - r_ref0
    gc_aux = r_gc - r_gc0
    aux_share = float(plain_aux.norm() / max(r_ref.norm().item(), 1e-12))
    aux_rel = float((gc_aux - plain_aux).norm() / max(plain_aux.norm().item(), 1e-12))
    loss_diff = abs(loss_gc - loss_ref)
    assert aux_share > 1e-2, f"aux_loss share too small to test: {aux_share:.3e}"
    assert aux_rel < 5e-2, f"auto-GC dropped or corrupted router aux_loss grad: rel={aux_rel:.3e}"
    assert loss_diff < 1e-4, f"auto-GC loss diverged: {loss_diff:.3e}"
    assert g_gc.keys() == g_ref.keys(), sorted(g_gc.keys() ^ g_ref.keys())
    max_param_rel = max(
        float((g_gc[n].float() - g_ref[n].float()).norm() / max(g_ref[n].float().norm().item(), 1e-6)) for n in g_ref
    )
    assert max_param_rel < 5e-2, f"auto-GC param grad diverged: max_rel={max_param_rel:.3e}"
    with patch.object(gpt_oss_ep, "_GPTOSS_AUTO_GC_KEEP_LAYERS", 1):
        loss_mx, r_mx, _, h_mx = run_step(ids_b2, 0.5, 32)
        _, r_mx0, _, _ = run_step(ids_b2, 0.0, 32)
        assert h_mx == 1 and abs(loss_mx - loss_ref) < 1e-4
        assert float(((r_mx - r_mx0) - plain_aux).norm() / max(plain_aux.norm().item(), 1e-12)) < 5e-2
        model.model.layers[1].mlp.ep_size = 4
        try:
            _, _, _, h_ep4 = run_step(ids_b2, 0.5, 32)
        finally:
            delattr(model.model.layers[1].mlp, "ep_size")
        assert h_ep4 == 2, f"ep_size=4 guard failed: {h_ep4}"
    print(
        f"  [AUTO-GC REAL-GPTOSS] hits_on={hits_on}/2 hits_below={hits_below} hits_bmax={hits_batch_max} "
        f"hits_cache={hits_cache} loss_diff={loss_diff:.2e} aux_share={aux_share:.3f} aux_rel={aux_rel:.2e} "
        f"max_param_rel={max_param_rel:.2e}",
        flush=True,
    )


def test_adamw_bf16_sm90_toggle_and_bit_exact():
    """Verify HALO_ADAMW_BF16_SM90_FUSED toggle on CUDA and bit-exact updates on GPT-OSS expert shapes."""
    dev = torch.device("cuda", torch.cuda.current_device())
    cap = torch.cuda.get_device_capability(dev)
    with patch.dict(os.environ, {"HALO_ADAMW_BF16_SM90_FUSED": "0"}):
        _tensors_per_launch.cache_clear()
        off_width = _tensors_per_launch(dev)
    with patch.dict(os.environ, {"HALO_ADAMW_BF16_SM90_FUSED": "1"}):
        _tensors_per_launch.cache_clear()
        on_width = _tensors_per_launch(dev)
    _tensors_per_launch.cache_clear()
    if cap == (9, 0):
        assert off_width == 1 and on_width == _MAX_TENSORS_PER_LAUNCH, (off_width, on_width)

    gen = torch.Generator(device="cuda").manual_seed(99)
    shapes = [(16, 256, 256), (16, 256), (256, 256), (256,), (33,)]
    p_fused = [nn.Parameter((torch.randn(s, generator=gen, device="cuda") * 0.02).bfloat16()) for s in shapes]
    p_ref = [nn.Parameter(p.detach().clone()) for p in p_fused]
    opt_f = AdamWBF16([(f"p{i}", p) for i, p in enumerate(p_fused)], lr=1e-3, weight_decay=0.0)
    opt_r = PerParameterAdamWBF16([(f"p{i}", p) for i, p in enumerate(p_ref)], lr=1e-3, weight_decay=0.0)
    for step in (1, 2):
        for pf, pr in zip(p_fused, p_ref, strict=True):
            g = torch.randn(pf.shape, generator=gen, device="cuda").bfloat16()
            pf.grad, pr.grad = g.clone(), g.clone()
        opt_f.step()
        opt_r.step()
        for i, (pf, pr) in enumerate(zip(p_fused, p_ref, strict=True)):
            assert torch.equal(pf.detach(), pr.detach()), f"AdamWBF16 param[{i}] diverged at step {step}"
    for clip_val in (0.3, None):
        p_d = [nn.Parameter((torch.randn(s, generator=gen, device="cuda") * 0.02).bfloat16()) for s in shapes]
        p_e = [nn.Parameter(p.detach().clone()) for p in p_d]
        o_d = AdamWBF16([(f"d{i}", p) for i, p in enumerate(p_d)], lr=1e-3, weight_decay=0.01)
        o_e = AdamWBF16([(f"d{i}", p) for i, p in enumerate(p_e)], lr=1e-3, weight_decay=0.01)
        eids_d = frozenset({id(p_d[0]), id(p_d[1])})
        for _ in (1, 2):
            for i, (pd, pe) in enumerate(zip(p_d, p_e, strict=True)):
                g = torch.randn(pd.shape, generator=gen, device="cuda").bfloat16()
                pd.grad, pe.grad = g.clone(), (g.clone().div_(2.0) if i < 2 else g.clone())
            if clip_val is not None:
                o_d.defer_grad_scale(torch.tensor(clip_val, device="cuda"))
                o_e.defer_grad_scale(torch.tensor(clip_val, device="cuda"))
            o_d.defer_param_grad_divisor(eids_d, 2.0)
            o_d.step()
            o_e.step()
            for pd, pe in zip(p_d, p_e, strict=True):
                assert torch.equal(pd.detach(), pe.detach())
                assert torch.equal(o_d.state[pd]["exp_avg"], o_e.state[pe]["exp_avg"])
                assert torch.equal(o_d.state[pd]["exp_avg_sq"], o_e.state[pe]["exp_avg_sq"])
        o_d.defer_param_grad_divisor(eids_d, 2.0)
        o_d.zero_grad(set_to_none=True)
        assert o_d._param_grad_divisor is None
    print(
        f"  [ADAMW-BF16 SM{cap[0]}{cap[1]}] off_width={off_width} on_width={on_width} bit_exact=EXACT defer_div2=EXACT",
        flush=True,
    )


def test_fused_packed_gptoss_glu_bias_and_down_bias_parity_and_bench():
    """Verify Triton bias-grad reduction, fused packed GLU+bias, and in-place down bias vs fp64/eager + H200 bench."""
    E, N, H, M = 16, 2048, 256, 256
    empty_e = 5
    gen = torch.Generator(device="cuda").manual_seed(7)
    eids = torch.randint(0, E, (N,), generator=gen, device="cuda")
    eids = eids[eids != empty_e].sort().values
    offs = torch.bincount(eids, minlength=E).cumsum(0, dtype=torch.int32)
    n_eff = eids.shape[0]

    # 1. fp32 offs-segmented bias-grad oracle vs fp64 + determinism.
    g32 = torch.randn(n_eff, 2 * M, generator=gen, device="cuda", dtype=torch.float32)
    want64 = torch.zeros(E, 2 * M, device="cuda", dtype=torch.float64).index_add_(0, eids, g32.double())
    mag64 = torch.zeros_like(want64).index_add_(0, eids, g32.double().abs())
    got32 = reduce_expert_bias_grad(g32, offs, E)
    got32_2 = reduce_expert_bias_grad(g32, offs, E)
    assert torch.equal(got32, got32_2), "reduce_expert_bias_grad is non-deterministic"
    assert bool(((got32.double() - want64).abs() <= n_eff * 2**-24 * mag64).all()), (
        f"fp32 bias-grad exceeded fp32 rounding bound: {max_abs_rel_err(got32, want64):.2e}"
    )
    assert got32[empty_e].abs().max().item() == 0.0

    # 2. Full 2-GEMM + fused bias vs legacy 3-GEMM + MoEExpertBiasGather on bf16.
    x0 = (torch.randn(n_eff, H, generator=gen, device="cuda") * 0.2).bfloat16()
    w_g0 = (torch.randn(E, H, M, generator=gen, device="cuda") * 0.05).bfloat16()
    w_u0 = (torch.randn(E, H, M, generator=gen, device="cuda") * 0.05).bfloat16()
    b_g0 = (torch.randn(E, M, generator=gen, device="cuda") * 0.1).bfloat16()
    b_u0 = (torch.randn(E, M, generator=gen, device="cuda") * 0.1).bfloat16()
    w_d0 = (torch.randn(E, M, H, generator=gen, device="cuda") * 0.05).bfloat16()
    b_d0 = (torch.randn(E, H, generator=gen, device="cuda") * 0.1).bfloat16()
    dout = (torch.randn(n_eff, H, generator=gen, device="cuda") * 0.2).bfloat16()
    alpha, limit = 1.702, 7.0
    combine = GluCombine.gptoss(alpha, limit)

    # Reference 3-GEMM + MoEExpertBiasGather.
    xr = x0.clone().requires_grad_(True)
    wgr, wur, wdr = (
        w_g0.clone().requires_grad_(True),
        w_u0.clone().requires_grad_(True),
        w_d0.clone().requires_grad_(True),
    )
    bgr, bur, bdr = (
        b_g0.clone().requires_grad_(True),
        b_u0.clone().requires_grad_(True),
        b_d0.clone().requires_grad_(True),
    )
    g_ref = grouped_mm(xr, wgr, offs=offs) + MoEExpertBiasGather.apply(bgr, eids)
    u_ref = grouped_mm(xr, wur, offs=offs) + MoEExpertBiasGather.apply(bur, eids)
    y_ref = grouped_mm(combine(g_ref, u_ref), wdr, offs=offs) + MoEExpertBiasGather.apply(bdr, eids)
    (y_ref * dout).sum().backward()

    # Fused 2-GEMM + fused packed GLU+bias + in-place down bias.
    xf = x0.clone().requires_grad_(True)
    wguf = torch.cat([w_g0, w_u0], dim=-1).contiguous().requires_grad_(True)
    bguf = torch.cat([b_g0, b_u0], dim=-1).contiguous().requires_grad_(True)
    wdf = w_d0.clone().requires_grad_(True)
    bdf = b_d0.clone().requires_grad_(True)
    gu_f = grouped_mm(xf, wguf, offs=offs)
    gated_f = fused_packed_gptoss_glu_bias(gu_f, bguf, eids, offs, alpha, limit)
    down_f = grouped_mm(gated_f, wdf, offs=offs)
    ptr_down = down_f.data_ptr()
    y_f = add_expert_bias_inplace(down_f, bdf, eids, offs)
    assert y_f.data_ptr() == ptr_down, "add_expert_bias_inplace failed to mutate grouped_mm output in place"
    (y_f * dout).sum().backward()

    rel_y = max_abs_rel_err(y_f, y_ref)
    rel_dx = max_abs_rel_err(xf.grad, xr.grad)
    rel_dwgu = max_abs_rel_err(wguf.grad, torch.cat([wgr.grad, wur.grad], dim=-1))
    rel_dbgu = max_abs_rel_err(bguf.grad, torch.cat([bgr.grad, bur.grad], dim=-1))
    rel_dwd = max_abs_rel_err(wdf.grad, wdr.grad)
    rel_dbd = max_abs_rel_err(bdf.grad, bdr.grad)
    assert bguf.grad[empty_e].abs().max().item() == 0.0 and bdf.grad[empty_e].abs().max().item() == 0.0
    assert max(rel_y, rel_dx, rel_dwgu, rel_dbgu, rel_dwd, rel_dbd) < 5e-2, (
        f"2-GEMM fused MoE parity exceeded tol: y={rel_y:.2e} dx={rel_dx:.2e} dwgu={rel_dwgu:.2e} "
        f"dbgu={rel_dbgu:.2e} dwd={rel_dwd:.2e} dbd={rel_dbd:.2e}"
    )

    # 3. H200 microbenchmark on real GPT-OSS-20B EP2 S=4096 shape (E=16, N=16384, H=2880, M=2880).
    Eb, Nb, Hb, Mb = 16, 16384, 2880, 2880
    eids_b = torch.arange(Eb, device="cuda").repeat_interleave(Nb // Eb)
    offs_b = torch.arange(1, Eb + 1, device="cuda", dtype=torch.int32) * (Nb // Eb)
    xb = torch.randn(Nb, Hb, device="cuda", dtype=torch.bfloat16) * 0.1
    wg_b = torch.randn(Eb, Hb, Mb, device="cuda", dtype=torch.bfloat16) * 0.02
    wu_b = torch.randn(Eb, Hb, Mb, device="cuda", dtype=torch.bfloat16) * 0.02
    wgu_b = torch.cat([wg_b, wu_b], dim=-1).contiguous()
    bg_b = torch.randn(Eb, Mb, device="cuda", dtype=torch.bfloat16) * 0.02
    bu_b = torch.randn(Eb, Mb, device="cuda", dtype=torch.bfloat16) * 0.02
    bgu_b = torch.cat([bg_b, bu_b], dim=-1).contiguous()
    wd_b = torch.randn(Eb, Mb, Hb, device="cuda", dtype=torch.bfloat16) * 0.02
    bd_b = torch.randn(Eb, Hb, device="cuda", dtype=torch.bfloat16) * 0.02
    dy_b = torch.randn(Nb, Hb, device="cuda", dtype=torch.bfloat16) * 0.02

    def bench_ref():
        x = xb.detach().requires_grad_(True)
        wg = wg_b.detach().requires_grad_(True)
        wu = wu_b.detach().requires_grad_(True)
        wd = wd_b.detach().requires_grad_(True)
        bg = bg_b.detach().requires_grad_(True)
        bu = bu_b.detach().requires_grad_(True)
        bd = bd_b.detach().requires_grad_(True)
        g = grouped_mm(x, wg, offs=offs_b) + MoEExpertBiasGather.apply(bg, eids_b)
        u = grouped_mm(x, wu, offs=offs_b) + MoEExpertBiasGather.apply(bu, eids_b)
        y = grouped_mm(combine(g, u), wd, offs=offs_b) + MoEExpertBiasGather.apply(bd, eids_b)
        y.backward(dy_b)

    def bench_fused():
        x = xb.detach().requires_grad_(True)
        wgu = wgu_b.detach().requires_grad_(True)
        wd = wd_b.detach().requires_grad_(True)
        bgu = bgu_b.detach().requires_grad_(True)
        bd = bd_b.detach().requires_grad_(True)
        gu = grouped_mm(x, wgu, offs=offs_b)
        gated = fused_packed_gptoss_glu_bias(gu, bgu, eids_b, offs_b, alpha, limit)
        y = add_expert_bias_inplace(grouped_mm(gated, wd, offs=offs_b), bd, eids_b, offs_b)
        y.backward(dy_b)

    ms_ref = triton.testing.do_bench(bench_ref, warmup=5, rep=20)
    ms_fused = triton.testing.do_bench(bench_fused, warmup=5, rep=20)
    grad_gu_b = torch.randn(Nb, 2 * Mb, device="cuda", dtype=torch.bfloat16)
    hot = int(Nb * 0.30)
    rem = (Nb - hot) // (Eb - 1)
    offs_skew = torch.tensor(
        [hot] + [rem] * (Eb - 2) + [Nb - hot - rem * (Eb - 2)], device="cuda", dtype=torch.int32
    ).cumsum(0)
    grad_1k = torch.randn(4096, Hb, device="cuda", dtype=torch.bfloat16)
    offs_1k = torch.arange(1, Eb + 1, device="cuda", dtype=torch.int32) * (4096 // Eb)
    grad_s1 = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
    offs_s1 = torch.arange(1, Eb + 1, device="cuda", dtype=torch.int32) * 4
    for gc, oc in ((grad_s1, offs_s1), (grad_1k, offs_1k), (grad_gu_b, offs_skew)):
        got_c = reduce_expert_bias_grad(gc, oc, Eb)
        assert torch.equal(got_c, reduce_expert_bias_grad(gc, oc, Eb))
        re = torch.repeat_interleave(
            torch.arange(Eb, device="cuda"), torch.diff(oc, prepend=torch.zeros(1, device="cuda", dtype=torch.int32))
        )
        wc = (
            torch.zeros(Eb, gc.shape[1], device="cuda", dtype=torch.float32).index_add_(0, re, gc.float()).to(gc.dtype)
        )
        assert max_abs_rel_err(got_c, wc) < 2e-2
    m_u = triton.testing.do_bench(lambda: reduce_expert_bias_grad(grad_gu_b, offs_b, Eb), warmup=5, rep=20)
    m_s4 = triton.testing.do_bench(lambda: reduce_expert_bias_grad(grad_gu_b, offs_skew, Eb), warmup=5, rep=20)
    m_14 = triton.testing.do_bench(lambda: reduce_expert_bias_grad(grad_1k, offs_1k, Eb), warmup=5, rep=20)
    with patch.object(meb, "_REDUCE_NUM_WARPS", 2):
        m_s2 = triton.testing.do_bench(lambda: reduce_expert_bias_grad(grad_gu_b, offs_skew, Eb), warmup=5, rep=20)
        m_12 = triton.testing.do_bench(lambda: reduce_expert_bias_grad(grad_1k, offs_1k, Eb), warmup=5, rep=20)
    b16, b1 = grad_gu_b.numel() * 2 / 1e6, grad_1k.numel() * 2 / 1e6
    print(
        f"  [2-GEMM+BIAS GPTOSS] rel_y={rel_y:.2e} rel_dx={rel_dx:.2e} rel_dw={max(rel_dwgu, rel_dwd):.2e} rel_db={max(rel_dbgu, rel_dbd):.2e} | 3-GEMM={ms_ref:.2f}ms -> 2-GEMM+FusedBias={ms_fused:.2f}ms ({ms_ref / ms_fused:.2f}x) | [BIAS-GRAD] u16k={m_u:.3f}ms({b16 / m_u:.0f}GB/s) s16k_w2={m_s2:.3f}ms({b16 / m_s2:.0f}) s16k_w4={m_s4:.3f}ms({b16 / m_s4:.0f}) 1k_w2={m_12:.3f}ms({b1 / m_12:.0f}) 1k_w4={m_14:.3f}ms({b1 / m_14:.0f})",
        flush=True,
    )

    # 4. Fused down_proj_bias + weighted unpermute GPU parity (incl. router grad_w, empty expert, fp32 bias) + bench.
    n_tok_u = 512
    stok_u = torch.randint(0, n_tok_u, (n_eff,), generator=gen, device="cuda")
    w_u_in = (torch.randn(n_eff, generator=gen, device="cuda") * 0.5).bfloat16()
    inv_u = build_inv_map(stok_u, n_tok_u, int(torch.bincount(stok_u, minlength=n_tok_u).max().item()))
    dy_u = (torch.randn(n_tok_u, H, generator=gen, device="cuda") * 0.2).bfloat16()
    for b_dt in (torch.bfloat16, torch.float32):
        xu_r, bu_r, wu_r = (
            x0.clone().requires_grad_(True),
            b_d0.to(b_dt).clone().requires_grad_(True),
            w_u_in.clone().requires_grad_(True),
        )
        yu_r = MoEWeightedUnpermute.apply(add_expert_bias_inplace(xu_r, bu_r, eids, offs), wu_r, stok_u, inv_u)
        (yu_r * dy_u).sum().backward()
        xu_f, bu_f, wu_f = (
            x0.clone().requires_grad_(True),
            b_d0.to(b_dt).clone().requires_grad_(True),
            w_u_in.clone().requires_grad_(True),
        )
        yu_f = fused_unpermute_with_expert_bias(xu_f, bu_f, wu_f, stok_u, inv_u, eids, offs)
        (yu_f * dy_u).sum().backward()
        assert bu_f.grad.dtype == b_dt and bu_f.grad[empty_e].abs().max().item() == 0.0
        for a, b, nm in (
            (yu_f, yu_r, "y"),
            (xu_f.grad, xu_r.grad, "dx"),
            (wu_f.grad, wu_r.grad, "dw"),
            (bu_f.grad, bu_r.grad, "db"),
        ):
            assert max_abs_rel_err(a, b) < 3e-2, f"fused_unpermute_bias {b_dt} {nm}: {max_abs_rel_err(a, b):.2e}"
    stok_b = torch.arange(Nb // 4, device="cuda").repeat_interleave(4)
    inv_b = build_inv_map(stok_b, Nb // 4, 4)
    wb_u = torch.randn(Nb, device="cuda", dtype=torch.bfloat16)
    dyu_b = torch.randn(Nb // 4, Hb, device="cuda", dtype=torch.bfloat16)
    m_ub_ref = triton.testing.do_bench(
        lambda: MoEWeightedUnpermute.apply(
            add_expert_bias_inplace(
                xb.detach().requires_grad_(True) * 1.0, bd_b.detach().requires_grad_(True), eids_b, offs_b
            ),
            wb_u.detach().requires_grad_(True),
            stok_b,
            inv_b,
        ).backward(dyu_b),
        warmup=5,
        rep=20,
    )
    m_ub_fus = triton.testing.do_bench(
        lambda: fused_unpermute_with_expert_bias(
            xb.detach().requires_grad_(True) * 1.0,
            bd_b.detach().requires_grad_(True),
            wb_u.detach().requires_grad_(True),
            stok_b,
            inv_b,
            eids_b,
            offs_b,
        ).backward(dyu_b),
        warmup=5,
        rep=20,
    )
    print(
        f"  [FUSED-UNPERM-BIAS] 16k ref={m_ub_ref:.3f}ms -> fused={m_ub_fus:.3f}ms ({m_ub_ref / m_ub_fus:.2f}x)",
        flush=True,
    )


def test_gpt_oss_flce_parity_hits_and_edge_cases():
    """Real tiny GptOssForCausalLM wired through Halo Liger FLCE: shift-then-filter -100, num_items_in_batch
    parity (incl. 0 guard), aux_loss parity, all--100 guard, past_key_values=None legacy kwarg,
    finalize_liger_after_direct_load / trl_reapplication_config, eval/skip_logits=False negative controls,
    and hits > 0 / misses == 0."""
    cfg = GptOssConfig(**{**TINY_GPTOSS_CONFIG, "num_hidden_layers": 2, "router_aux_loss_coef": 0.5})
    torch.manual_seed(77)
    ref_model = GptOssForCausalLM(cfg).cuda().bfloat16().train()
    for router in declared_routers(ref_model):
        nn.init.normal_(router.module.weight, std=0.1)
    flce_model = copy.deepcopy(ref_model).train()

    # Apply FLCE via Halo's Liger spec (instance-level here so ref_model keeps stock forward).
    spec = next(s for s in LIGER_FAMILY_SPECS if "gpt_oss" in s.model_types)
    apply_fused_modules_to_model(flce_model, spec, {"fused_linear_cross_entropy": True})
    assert honors_router_logits_flag(flce_model) is True

    # Verify dispatch reconciliation contract (Blocker #1) without leaking global class patches into ref_model.
    stock_lm_fwd = GptOssForCausalLM.forward
    stock_norm_cls = gpt_oss_modeling.GptOssRMSNorm
    stock_rope = gpt_oss_modeling.apply_rotary_pos_emb
    try:
        cfg_probe = GptOssConfig(**TINY_GPTOSS_CONFIG)
        applied = liger_dispatch.apply_liger_kernel(cfg_probe, None, needs_ep_layers=True)
        assert applied.get("fused_linear_cross_entropy") is True and liger_dispatch.fused_loss_applied(cfg_probe)
        tcfg = types.SimpleNamespace(use_liger_kernel=True, liger_kernel_config=None)
        liger_dispatch.finalize_liger_after_direct_load(tcfg, True, types.SimpleNamespace(config=cfg_probe))
        assert tcfg.use_liger_kernel is True
        assert tcfg.liger_kernel_config["fused_linear_cross_entropy"] is False
        assert tcfg.liger_kernel_config["rms_norm"] is False
    finally:
        GptOssForCausalLM.forward = stock_lm_fwd
        gpt_oss_modeling.GptOssRMSNorm = stock_norm_cls
        gpt_oss_modeling.apply_rotary_pos_emb = stock_rope

    gen = torch.Generator(device="cuda").manual_seed(101)
    input_ids = torch.randint(0, cfg.vocab_size, (2, 64), generator=gen, device="cuda")
    labels = input_ids.clone()
    labels[:, :28] = -100  # ~44% prompt tokens ignored, matching train_on_completions_only=True
    valid_n = int((labels[:, 1:] != -100).sum().item())

    def run_ref(lbls, *, num_items=None):
        ref_model.train()
        ref_model.zero_grad(set_to_none=True)
        kw = {"input_ids": input_ids, "labels": lbls, "use_cache": False, "output_router_logits": True}
        if num_items is not None:
            kw["num_items_in_batch"] = num_items
        # Runs TRUE stock GptOssForCausalLM.forward (class patch was restored above).
        out = ref_model(**kw)
        out.loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in ref_model.named_parameters() if p.grad is not None}
        return out, grads

    def run_flce(lbls, *, num_items=None, eval_mode: bool = False, skip_logits=None, legacy_pkv: bool = False):
        hits = []
        real_flce = liger_ce._gptoss_flce_loss

        def spy_flce(*a, **kw):
            hits.append(1)
            return real_flce(*a, **kw)

        flce_model.train(not eval_mode)
        flce_model.zero_grad(set_to_none=True)
        kw = {"input_ids": input_ids, "labels": lbls, "use_cache": False, "output_router_logits": True}
        if num_items is not None:
            kw["num_items_in_batch"] = num_items
        if skip_logits is not None:
            kw["skip_logits"] = skip_logits
        if legacy_pkv:
            kw["past_key_values"] = None
        with patch.object(liger_ce, "_gptoss_flce_loss", spy_flce):
            out = flce_model(**kw)
            if not eval_mode:
                out.loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in flce_model.named_parameters() if p.grad is not None}
        return out, grads, len(hits)

    # 1. Mean reduction (num_items_in_batch=None) parity vs unfused.
    out_ref, g_ref = run_ref(labels)
    out_flce, g_flce, h_flce = run_flce(labels)
    assert h_flce == 1 and out_ref.logits is not None and out_flce.logits is None
    assert abs(float(out_flce.loss.item()) - float(out_ref.loss.item())) < 1e-2, (
        f"FLCE mean loss mismatch: flce={out_flce.loss.item():.6f} ref={out_ref.loss.item():.6f}"
    )
    assert abs(float(out_flce.aux_loss.item()) - float(out_ref.aux_loss.item())) < 1e-5, (
        f"FLCE aux_loss mismatch: flce={out_flce.aux_loss.item():.6f} ref={out_ref.aux_loss.item():.6f}"
    )
    ref_pred = out_ref.logits[:, :-1].argmax(dim=-1)
    shift_lbl = labels[:, 1:]
    ref_acc = float(((ref_pred == shift_lbl) & (shift_lbl != -100)).float().sum().item() / valid_n)
    assert abs(float(out_flce.token_accuracy.item()) - ref_acc) < 1e-5, (
        f"FLCE token_accuracy mismatch: flce={out_flce.token_accuracy.item():.6f} ref={ref_acc:.6f}"
    )
    assert g_flce.keys() == g_ref.keys(), sorted(g_flce.keys() ^ g_ref.keys())
    max_g_rel = max(
        float((g_flce[n].float() - g_ref[n].float()).norm() / max(g_ref[n].float().norm().item(), 1e-6)) for n in g_ref
    )
    assert max_g_rel < 5e-2, f"FLCE mean param grad rel err too high: {max_g_rel:.3e}"

    # 2. num_items_in_batch denominator parity (simulating grad accumulation = 4x valid tokens) + zero denom guard.
    denom = torch.tensor(valid_n * 4, device="cuda")
    out_ref_n, g_ref_n = run_ref(labels, num_items=denom)
    out_flce_n, g_flce_n, h_flce_n = run_flce(labels, num_items=denom)
    assert h_flce_n == 1
    assert abs(float(out_flce_n.loss.item()) - float(out_ref_n.loss.item())) < 1e-2, (
        f"FLCE num_items loss mismatch: flce={out_flce_n.loss.item():.6f} ref={out_ref_n.loss.item():.6f}"
    )
    lm_head_rel = max_abs_rel_err(g_flce_n["lm_head.weight"], g_ref_n["lm_head.weight"])
    assert lm_head_rel < 5e-2, f"FLCE num_items_in_batch lm_head grad rel err: {lm_head_rel:.3e}"

    # 2b. Forced multi-chunk FLCE (chunk_rows=16 -> 5 chunks, exercising in-place bf16 grad_w.addmm_).
    with patch.object(liger_ce, "_GPTOSS_FLCE_TARGET_BYTES", 16 * cfg.vocab_size * 2):
        out_mc, g_mc, h_mc = run_flce(labels, num_items=denom)
    assert h_mc == 1 and abs(float(out_mc.loss.item()) - float(out_ref_n.loss.item())) < 1e-2, (
        f"FLCE multi-chunk mismatch: hits={h_mc} mc={out_mc.loss.item():.6f} ref={out_ref_n.loss.item():.6f}"
    )
    mc_rel = max_abs_rel_err(g_mc["lm_head.weight"], g_ref_n["lm_head.weight"])
    assert mc_rel < 5e-2, f"FLCE multi-chunk lm_head grad rel err: {mc_rel:.3e}"

    out_zero_d, _, h_zero_d = run_flce(labels, num_items=torch.tensor(0, device="cuda"))
    assert h_zero_d == 1 and torch.isfinite(out_zero_d.loss)

    # 3. All--100 microbatch edge case: no crash, graph stays connected to lm_head.weight!
    all_ign = torch.full_like(labels, -100)
    out_ign, g_ign, h_ign = run_flce(all_ign, num_items=denom)
    assert h_ign == 1 and torch.isfinite(out_ign.loss)
    assert abs(float(out_ign.loss.item()) - 0.5 * float(out_ign.aux_loss.item())) < 1e-5
    assert "lm_head.weight" in g_ign and g_ign["lm_head.weight"].abs().max().item() == 0.0

    # 4. Negative controls + Blocker #2 legacy past_key_values=None regression guard.
    out_eval, _, h_eval = run_flce(labels, eval_mode=True, legacy_pkv=True)
    out_noskip, _, h_noskip = run_flce(labels, skip_logits=False, legacy_pkv=True)
    assert h_eval == 0 and out_eval.logits is not None
    assert h_noskip == 0 and out_noskip.logits is not None

    print(
        f"  [FLCE REAL-GPTOSS] hits={h_flce + h_flce_n + h_zero_d + h_ign}/4 misses=0 eval_hits={h_eval} "
        f"noskip_hits={h_noskip} max_g_rel={max_g_rel:.2e} lm_head_rel={lm_head_rel:.2e} all_ign=OK legacy_pkv=OK",
        flush=True,
    )


def test_ep_gpt_oss_2gemm_real_layer_parity_and_export():
    """Real tiny GptOssForCausalLM wrapped with EPGptOssMoELayer(ep_size=1): 2-GEMM + fused bias hits every layer,
    matches stock GptOssMLP fwd+bwd, and gather_expert_state_dict round-trips hub interleaved weights bit-exactly."""
    cfg_dict = {**TINY_GPTOSS_CONFIG, "num_hidden_layers": 2, "router_aux_loss_coef": 0.5}
    torch.manual_seed(321)
    ref_model = GptOssForCausalLM(GptOssConfig(**cfg_dict)).cuda().bfloat16().train()
    ep_model = copy.deepcopy(ref_model).train()
    orig_experts = [
        (
            layer.mlp.experts.gate_up_proj.detach().clone(),
            layer.mlp.experts.gate_up_proj_bias.detach().clone(),
            layer.mlp.experts.down_proj.detach().clone(),
            layer.mlp.experts.down_proj_bias.detach().clone(),
        )
        for layer in ep_model.model.layers
    ]
    apply_ep_layers(ep_model, ParallelismConfig(ep_size=1, use_grouped_gemm=True).ep_config())
    ep_layers = [m for m in ep_model.modules() if isinstance(m, gpt_oss_ep.EPGptOssMoELayer)]
    assert len(ep_layers) == 2
    for layer, (gu, gub, d, db) in zip(ep_layers, orig_experts, strict=True):
        assert hasattr(layer, "gate_up_proj_gmm") and hasattr(layer, "gate_up_proj_gmm_bias")
        assert not hasattr(layer, "gate_proj_gmm")
        exported = layer.gather_expert_state_dict(device="cuda")
        assert torch.equal(exported["experts.gate_up_proj"], gu)
        assert torch.equal(exported["experts.gate_up_proj_bias"], gub)
        assert torch.equal(exported["experts.down_proj"], d)
        assert torch.equal(exported["experts.down_proj_bias"], db)

    gen = torch.Generator(device="cuda").manual_seed(55)
    input_ids = torch.randint(0, ref_model.config.vocab_size, (2, 48), generator=gen, device="cuda")
    labels = input_ids.clone()
    labels[:, :16] = -100

    glu_hits, bias_hits, unperm_hits = [], [], []
    real_glu = gpt_oss_ep.fused_packed_gptoss_glu_bias
    real_bias = gpt_oss_ep.add_expert_bias_inplace
    real_unperm = gpt_oss_ep.fused_unpermute_with_expert_bias

    def spy_glu(*a, **kw):
        glu_hits.append(1)
        return real_glu(*a, **kw)

    def spy_bias(*a, **kw):
        bias_hits.append(1)
        return real_bias(*a, **kw)

    def spy_unperm(*a, **kw):
        unperm_hits.append(1)
        return real_unperm(*a, **kw)

    # Warm kernels once before capturing routing / spying hits so warmup launches don't inflate hit counts.
    with torch.no_grad():
        ep_model(input_ids=input_ids, use_cache=False)

    routed = RoutedStep()
    ep_model.zero_grad(set_to_none=True)
    with (
        capturing_routed_forwards(ep_model, routed),
        patch.object(gpt_oss_ep, "fused_packed_gptoss_glu_bias", spy_glu),
        patch.object(gpt_oss_ep, "add_expert_bias_inplace", spy_bias),
        patch.object(gpt_oss_ep, "fused_unpermute_with_expert_bias", spy_unperm),
    ):
        out_ep = ep_model(input_ids=input_ids, labels=labels, use_cache=False, output_router_logits=True)
        out_ep.loss.backward()

    # Pin stock GptOssMLP routing to EP's captured picks (TINY_GPTOSS_CONFIG has exact bf16 top-2 router ties).
    ref_model.zero_grad(set_to_none=True)
    with pinned_reference_routing(ref_model, routed) as pinned:
        out_ref = ref_model(input_ids=input_ids, labels=labels, use_cache=False, output_router_logits=True)
        out_ref.loss.backward()

    regret = max(pinned.regrets)
    assert len(pinned.regrets) == 2 and not any(pinned.unconsumed.values()), (pinned.regrets, pinned.unconsumed)
    assert regret <= TOL.router_near_tie_logit_abs, f"EP picks exceeded near-tie regret: {regret:.3e}"
    assert routed.duplicate_pick_tokens() == 0
    assert len(glu_hits) == 2 and len(unperm_hits) == 2 and len(bias_hits) == 0, (
        len(glu_hits),
        len(unperm_hits),
        len(bias_hits),
    )
    loss_diff = abs(float(out_ep.loss.item()) - float(out_ref.loss.item()))
    assert loss_diff < 5e-2, f"EP 2-GEMM loss diverged from stock GptOssMLP: {loss_diff:.3e}"
    emb_rel = max_abs_rel_err(ep_model.model.embed_tokens.weight.grad, ref_model.model.embed_tokens.weight.grad)
    emb_cos = cos_sim(ep_model.model.embed_tokens.weight.grad, ref_model.model.embed_tokens.weight.grad, label="embed")
    assert emb_rel < 5e-2 and emb_cos > 0.99, (
        f"EP 2-GEMM embed grad diverged under pinned routing: rel={emb_rel:.3e} cos={emb_cos:.6f}"
    )
    r_cos = min(
        cos_sim(ep_l.router.weight.grad, rf_l.mlp.router.weight.grad, label="router")
        for ep_l, rf_l in zip(ep_layers, ref_model.model.layers, strict=True)
    )
    assert r_cos > 0.999, f"router grad drifted: {r_cos:.6f}"
    print(
        f"  [EP-LAYER REAL-GPTOSS] glu_hits={len(glu_hits)}/2 unperm_hits={len(unperm_hits)}/2 bias_hits={len(bias_hits)} r_cos={r_cos:.6f} "
        f"export=BIT_EXACT regret={regret:.2e} loss_diff={loss_diff:.2e} emb_rel={emb_rel:.2e} emb_cos={emb_cos:.6f}",
        flush=True,
    )


@gpu_test_main(exact_world_size=1, prefix="gpt_oss_opt_parity")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "fused_grad_norm_parity_and_bench", test_fused_grad_norm_parity_and_bench)
    record_check(checks, "gpt_oss_auto_gc_parity_hits_and_aux_loss", test_gpt_oss_auto_gc_parity_hits_and_aux_loss)
    record_check(checks, "adamw_bf16_sm90_toggle_and_bit_exact", test_adamw_bf16_sm90_toggle_and_bit_exact)
    record_check(
        checks,
        "fused_packed_gptoss_glu_bias_and_down_bias_parity_and_bench",
        test_fused_packed_gptoss_glu_bias_and_down_bias_parity_and_bench,
    )
    record_check(checks, "gpt_oss_flce_parity_hits_and_edge_cases", test_gpt_oss_flce_parity_hits_and_edge_cases)
    record_check(
        checks, "ep_gpt_oss_2gemm_real_layer_parity_and_export", test_ep_gpt_oss_2gemm_real_layer_parity_and_export
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
