#!/usr/bin/env python
"""Verify all opt-gpt-oss levers compose cleanly on live 2-GPU EP2 + DeepEP with gradient_checkpointing=False:
Halo Liger FLCE (apply_liger_kernel -> aux_loss_lce_forward with -100 mask & aux_loss), 2-GEMM packed
gate_up_proj_gmm + zero-alloc fused bias, and per-seq S auto-GC replaying DeepEP dispatch/combine while
preserving _RouterAuxGradient.

Run with 2 GPUs:
    torchrun --nproc_per_node=2 tests/gpu/parallelism/ep/test_gpt_oss_ep2_opt_auto_gc.py
"""

from __future__ import annotations

from unittest.mock import patch

import torch
from transformers import GptOssConfig, GptOssForCausalLM

from halo.callbacks.balancing import apply_balancing_mode
from halo.distributed.expert_parallel.families import gpt_oss as gpt_oss_ep
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.liger import cross_entropy as liger_ce
from halo.model_loading.liger.dispatch import apply_liger_kernel, fused_loss_applied
from halo.models.moe.router_logits import declared_routers, honors_router_logits_flag
from tests.common.harness import gpu_test_main
from tests.common.models import TINY_GPTOSS_CONFIG
from tests.common.rank_log import log

EP_SIZE = 2
COEF = 0.5
SEED = 1234
AUX_REL_TOL = 5e-2


def build_model(device):
    cfg = GptOssConfig(**{**TINY_GPTOSS_CONFIG, "router_aux_loss_coef": COEF})
    apply_liger_kernel(cfg, None, needs_ep_layers=True)
    torch.manual_seed(SEED)
    model = GptOssForCausalLM(cfg)
    for router in declared_routers(model):
        torch.nn.init.normal_(router.module.weight, std=0.1)
    return model.to(torch.bfloat16).to(device)


def run(ctx):
    checks, metrics = {}, {}
    model = build_model(ctx.device)
    checks["liger_flce_applied_and_honors_router_logits"] = fused_loss_applied(
        model.config
    ) and honors_router_logits_flag(model)
    apply_ep_layers(model, ParallelismConfig(ep_size=EP_SIZE, use_grouped_gemm=True).ep_config())
    apply_balancing_mode(model, "aux_loss", is_moe=True)
    model.train()

    ep_layers = [m for m in model.modules() if isinstance(m, gpt_oss_ep.EPGptOssMoELayer)]
    checks["ep2_2gemm_layers_patched"] = len(ep_layers) == len(declared_routers(model)) > 0 and all(
        hasattr(layer, "gate_up_proj_gmm") for layer in ep_layers
    )

    fwd_counts = [0] * len(ep_layers)
    for idx, layer in enumerate(ep_layers):
        layer.register_forward_pre_hook(lambda _m, _a, i=idx: fwd_counts.__setitem__(i, fwd_counts[i] + 1))

    gen = torch.Generator().manual_seed(SEED + ctx.rank)
    ids_long = torch.randint(0, model.config.vocab_size, (2, 64), generator=gen).to(ctx.device)
    lbl_long = ids_long.clone()
    lbl_long[:, :20] = -100
    batch_long = {"input_ids": ids_long, "labels": lbl_long, "use_cache": False}

    ids_bmax = torch.randint(0, model.config.vocab_size, (4, 32), generator=gen).to(ctx.device)
    batch_bmax = {"input_ids": ids_bmax, "labels": ids_bmax, "use_cache": False}

    def step_router_grad(batch, coef: float, auto_gc_min: int, keep_layers: int = 0):
        flce_hits = []
        real_flce = liger_ce._gptoss_flce_loss

        def spy_flce(*a, **kw):
            flce_hits.append(1)
            return real_flce(*a, **kw)

        fwd_counts[:] = [0] * len(ep_layers)
        model.zero_grad(set_to_none=True)
        model.router_aux_loss_coef = coef
        with (
            patch.object(gpt_oss_ep, "_GPTOSS_AUTO_GC_MIN_TOKENS", auto_gc_min),
            patch.object(gpt_oss_ep, "_GPTOSS_AUTO_GC_KEEP_LAYERS", keep_layers),
            patch.object(liger_ce, "_gptoss_flce_loss", spy_flce),
        ):
            out = model(**batch)
            out.loss.backward()
        rgrad = torch.cat([r.module.weight.grad.float().flatten() for r in declared_routers(model)])
        return rgrad, out, list(fwd_counts), len(flce_hits)

    # 1. Uncheckpointed EP2 + 2-GEMM + Liger FLCE reference.
    plain, out_plain, fwd_plain, flce_plain = step_router_grad(batch_long, COEF, 0)
    plain0, _, _, _ = step_router_grad(batch_long, 0.0, 0)
    plain_aux = plain - plain0
    checks["flce_hit_on_ep2"] = flce_plain == 1 and out_plain.logits is None
    checks["unchecked_single_forward"] = all(c == 1 for c in fwd_plain)

    # 2. batch: max guard on EP2: B=4, S=32 -> B*S=128 > 32, but S=32 <= 32 -> must NOT checkpoint!
    _, _, fwd_bmax, flce_bmax = step_router_grad(batch_bmax, COEF, 32)
    checks["ep2_batch_max_skips_auto_gc"] = all(c == 1 for c in fwd_bmax) and flce_bmax == 1

    # 3. Auto-GC on EP2 with gradient_checkpointing=False and S=64 > 32: recompute MUST run & aux grad MUST match!
    ckpt, out_ckpt, fwd_ckpt, flce_ckpt = step_router_grad(batch_long, COEF, 32)
    ckpt0, _, _, _ = step_router_grad(batch_long, 0.0, 32)
    ckpt_aux = ckpt - ckpt0
    checks["ep2_auto_gc_recompute_ran"] = all(c == 2 for c in fwd_ckpt) and flce_ckpt == 1 and out_ckpt.logits is None

    rel = float((ckpt_aux - plain_aux).norm() / max(plain_aux.norm().item(), 1e-12))
    metrics["aux_share_of_router_grad"] = float(plain_aux.norm() / max(plain.norm().item(), 1e-12))
    metrics["auto_gc_aux_rel_err"] = rel
    metrics["loss_diff"] = abs(float(out_ckpt.loss.item()) - float(out_plain.loss.item()))
    checks["aux_term_moves_routers"] = metrics["aux_share_of_router_grad"] > 1e-2
    checks["ep2_auto_gc_aux_matches_unchecked"] = rel < AUX_REL_TOL
    checks["ep2_auto_gc_loss_matches_unchecked"] = metrics["loss_diff"] < 5e-3
    log(
        f"[rank {ctx.rank}] ep2_opt_auto_gc: aux_share={metrics['aux_share_of_router_grad']:.3f} "
        f"rel={rel:.2e} loss_diff={metrics['loss_diff']:.2e} fwd_bmax={fwd_bmax} fwd_ckpt={fwd_ckpt}"
    )
    # 4. Mixed-layer selective Auto-GC (keep_layers=3 on 8-layer EP2: 5 ckpt + 3 latest full_attention kept).
    mx, out_mx, fwd_mx, flce_mx = step_router_grad(batch_long, COEF, 32, keep_layers=3)
    mx0, _, _, _ = step_router_grad(batch_long, 0.0, 32, keep_layers=3)
    mx_rel = float(((mx - mx0) - plain_aux).norm() / max(plain_aux.norm().item(), 1e-12))
    mx_ld = abs(float(out_mx.loss.item()) - float(out_plain.loss.item()))
    metrics["mixed_auto_gc_aux_rel_err"] = mx_rel
    metrics["mixed_auto_gc_loss_diff"] = mx_ld
    checks["ep2_mixed_auto_gc_split_exact"] = fwd_mx == [2, 2, 2, 1, 2, 1, 2, 1] and flce_mx == 1
    checks["ep2_mixed_auto_gc_aux_zero_err"] = mx_rel == 0.0 and mx_ld == 0.0
    log(f"[rank {ctx.rank}] ep2_mixed_auto_gc: fwd={fwd_mx} rel={mx_rel:.2e} loss_diff={mx_ld:.2e}")
    return {"checks": checks, "metrics": metrics}


main = gpu_test_main(exact_world_size=2, prefix="gpt_oss_ep2_opt_auto_gc")(run)

if __name__ == "__main__":
    main()
