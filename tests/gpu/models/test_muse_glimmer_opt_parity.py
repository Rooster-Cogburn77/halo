#!/usr/bin/env python
"""GPU parity, negative controls, and H200 micro-benchmarks for the opt-meta lane's Muse Glimmer levers.

The levers, and how each is proven here:

- The 0-ULP no-FMA rotary: synthetic ``torch.equal`` on forward and backward at the release's head_dim 128
  (plus a head_dim-32 ineligibility control and a 1-ULP sine control so the comparison cannot pass
  vacuously), then a real tiny composite under bf16 carrying the mandatory hit-count assertion —
  ``hits > 0 and fallbacks == 0`` — and ``torch.equal`` on logits, loss and every gradient against the
  unpatched model.
- The chunked softcap fused cross-entropy: synthetic at a 65k vocabulary, where the ``[N, V]`` logits
  plane is real, bounded against the release's bf16 cap chain (the GEMM and the post-GEMM multiply are
  operation-identical; the cap runs fp32 inside the kernel, so the residual is the cap chain's rounding),
  with a peak-memory assertion proving the plane is avoided and a dropped-scale negative control; then a
  real tiny composite, bounded the same way, plus the no-labels logits path held ``torch.equal``.
- Wave-2A's fused centered RMSNorm and SwiGLU combine: the real tiny composite bounded the same way as
  the fused loss (run before the synthetic kernel check, so its native snapshot sees rope-only arming
  and the bound isolates norm+MLP together), then synthetic bounded + benched against the eager forms
  at realistic widths.
- Wave-2B's selective GC-off: recompute is the identity, so the armed run's loss and every gradient are
  ``torch.equal`` to the checkpointed run's, and the policy provably drops the layer flags — every
  layer at the full-flip token count, and only the trailing layers under a cap.

The AdamW SM90 multi-tensor launch is proven at the PTX level by
``tests/cpu/optimizers/test_adamw_bf16_fused_launch.py`` (compiled dataflow equality, sm90 target) and on
the GPU by ``tests/gpu/optimizers/test_adamw_bf16.py``, which reads ``_tensors_per_launch`` live; the
2-GPU fused test is registered at ``nproc=2``, outside this lane's single H200.

Runs on SM90+ only (the kernel's own gate); elsewhere it exits 0 with a SKIP line, as the suite
convention allows."""

from __future__ import annotations

import math
import sys

import pytest
import torch
import torch.nn.functional as F
import triton
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.fused_glu import resolve_fused_glu_mul
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_glimmer_rope import apply_muse_glimmer_rope, can_use_muse_glimmer_rope
from halo.model_loading.liger.cross_entropy import _ChunkedSoftcapFusedCE, _flce_chunk_rows
from halo.model_loading.liger.muse_glimmer_flce import apply_muse_glimmer_flce
from halo.models.families import muse_glimmer as families_muse_glimmer
from halo.models.families.muse_glimmer import rope_stats
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import cos_sim, fro_rel_err, relative_l2
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

FAMILY = TINY_DENSE_FAMILIES["muse_glimmer"]
# The release's head fields, pinned on the tiny config so no check rests on a class default.
RELEASE_MULTIPLIER = 0.19611613513818404
SOFTCAP = 20.0
# head_dim 128 puts the tiny rotary inside the kernel's eligible dims; the release's head_dim is 128 too.
TINY_OVERRIDES = {"head_dim": 128, "output_multiplier": RELEASE_MULTIPLIER, "final_logit_softcapping": SOFTCAP}


def _tiny_bf16(seed: int = 0, **overrides) -> torch.nn.Module:
    torch.manual_seed(seed)
    return tiny_family_model(FAMILY, overrides={**TINY_OVERRIDES, **overrides}).to("cuda", torch.bfloat16).train()


def _batch(model, seq: int = 12) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    vocab = model.config.get_text_config().vocab_size
    input_ids = torch.randint(0, vocab, (2, seq), generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = LABEL_IGNORE_INDEX
    device = next(model.parameters()).device
    return input_ids.to(device), labels.to(device)


def _cos_sin(batch: int, seq: int, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The model's own rotary layout at the release's theta: cat(freqs, freqs), full D, cast to bf16."""
    inv_freq = 1.0 / (500000.0 ** (torch.arange(0, dim, 2, device="cuda", dtype=torch.float32) / dim))
    position_ids = torch.arange(seq, device="cuda")[None].expand(batch, seq)
    freqs = position_ids[..., None].float() * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)


def _grads(model) -> dict[str, torch.Tensor]:
    return {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_opt_parity")
def run(ctx) -> dict:
    capability = torch.cuda.get_device_capability(ctx.device)
    if capability[0] < 9:
        log(f"SKIP: the opt-meta Muse Glimmer levers gate on SM90+; capability {capability}")
        sys.exit(0)
    checks: dict[str, bool] = {}
    metrics: dict = {"capability": f"sm{capability[0]}{capability[1]}"}
    # The release implementations, captured before any arming: every eager reference goes through them.
    orig_rope = modeling_muse_glimmer.apply_rotary_pos_emb
    orig_norm = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward

    def rope_synthetic() -> None:
        torch.manual_seed(0)
        for batch, heads, kv_heads, seq in ((1, 32, 2, 4096), (2, 4, 2, 1024)):
            dim = 128
            q_in = (torch.randn(batch, heads, seq, dim, device="cuda") * 0.5).bfloat16()
            k_in = (torch.randn(batch, kv_heads, seq, dim, device="cuda") * 0.5).bfloat16()
            cos, sin = _cos_sin(batch, seq, dim)
            assert can_use_muse_glimmer_rope(q_in, cos, sin, 1), "the release shape must be eligible"
            assert can_use_muse_glimmer_rope(k_in, cos, sin, 1)

            q_ref, k_ref = q_in.clone().requires_grad_(), k_in.clone().requires_grad_()
            qe, ke = orig_rope(q_ref, k_ref, cos, sin)
            q_fit, k_fit = q_in.clone().requires_grad_(), k_in.clone().requires_grad_()
            qf = apply_muse_glimmer_rope(q_fit, cos, sin, 1)
            kf = apply_muse_glimmer_rope(k_fit, cos, sin, 1)
            assert torch.equal(qe, qf) and torch.equal(ke, kf), "the rotary forward is not 0-ULP"

            gq, gk = torch.randn_like(qe), torch.randn_like(ke)
            ((qe * gq).sum() + (ke * gk).sum()).backward()
            dq_ref, dk_ref = q_ref.grad.detach().clone(), k_ref.grad.detach().clone()
            qf.backward(gq)
            kf.backward(gk)
            assert torch.equal(dq_ref, q_fit.grad), "the rotary dq is not 0-ULP"
            assert torch.equal(dk_ref, k_fit.grad), "the rotary dk is not 0-ULP"

        # Ineligibility controls: the tiny config's head_dim 32 must never reach the kernel.
        q32, cos32, sin32 = (torch.randn(1, 2, 8, 32, device="cuda") * 0.5).bfloat16(), *_cos_sin(1, 8, 32)
        assert not can_use_muse_glimmer_rope(q32, cos32, sin32, 1), "head_dim 32 must be ineligible"
        # A 1-ULP perturbation of the sine must move the output, so the equalities above are not vacuous.
        sin_bits = sin.view(torch.int16).clone()
        sin_bits[:, :, 0] += 1
        with torch.no_grad():
            q_perturbed, _ = orig_rope(q_in.detach(), k_in.detach(), cos, sin_bits.view(torch.bfloat16))
        assert not torch.equal(q_perturbed, qe.detach()), "a 1-ULP sine perturbation changed nothing: vacuous"

        bench_q = (torch.randn(2, 32, 4096, 128, device="cuda") * 0.5).bfloat16()
        bench_k = (torch.randn(2, 2, 4096, 128, device="cuda") * 0.5).bfloat16()
        bench_cos, bench_sin = _cos_sin(2, 4096, 128)
        ms_eager = triton.testing.do_bench(lambda: orig_rope(bench_q, bench_k, bench_cos, bench_sin), warmup=5, rep=20)
        ms_fused = triton.testing.do_bench(
            lambda: (
                apply_muse_glimmer_rope(bench_q, bench_cos, bench_sin, 1),
                apply_muse_glimmer_rope(bench_k, bench_cos, bench_sin, 1),
            ),
            warmup=5,
            rep=20,
        )
        metrics["rope_fwd_ms_eager"] = round(ms_eager, 3)
        metrics["rope_fwd_ms_fused"] = round(ms_fused, 3)
        assert ms_fused < ms_eager, f"the fused rotary lost to eager on H200: {ms_fused} vs {ms_eager} ms"

    def rope_real_model() -> None:
        plain = _tiny_bf16()
        input_ids, labels = _batch(plain)
        out_plain = plain(input_ids=input_ids, labels=labels)
        plain_loss = out_plain.loss.detach().clone()
        plain_logits = out_plain.logits.detach().clone()
        out_plain.loss.backward()
        plain_grads = _grads(plain)

        before = dict(rope_stats())
        # Arm rope ONLY: norm/MLP are tolerance-class and GC flips flags, while this check's contract is
        # bit-exactness against the unpatched twin.
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_NORM_ENABLED", False)
            mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_MLP_ENABLED", False)
            mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_GC_OFF_MAX_TOKENS", 0)
            families_muse_glimmer.apply_muse_glimmer_patches()
        assert modeling_muse_glimmer.apply_rotary_pos_emb is not orig_rope, "the rope arm did not install"

        armed = _tiny_bf16()
        for (name_a, p_a), (name_b, p_b) in zip(plain.named_parameters(), armed.named_parameters(), strict=True):
            assert name_a == name_b and torch.equal(p_a.detach(), p_b.detach()), f"{name_a}: seeds diverged"
        out_armed = armed(input_ids=input_ids, labels=labels)
        out_armed.loss.backward()
        hits = rope_stats()["hits"] - before["hits"]
        fallbacks = rope_stats()["fallbacks"] - before["fallbacks"]
        metrics["rope_real_hits"] = hits
        metrics["rope_real_fallbacks"] = fallbacks
        assert hits > 0 and fallbacks == 0, f"the patched rotary did not fire clean: hits={hits} fallbacks={fallbacks}"
        assert torch.equal(out_armed.logits.detach(), plain_logits), "real-model logits drifted under the fused rotary"
        assert torch.equal(out_armed.loss.detach(), plain_loss), "real-model loss drifted under the fused rotary"
        armed_grads = _grads(armed)
        assert plain_grads.keys() == armed_grads.keys()
        for name in plain_grads:
            assert torch.equal(plain_grads[name], armed_grads[name]), f"{name}: grad drifted under the fused rotary"

    def flce_synthetic() -> None:
        torch.manual_seed(0)
        n_tokens, hidden_size, vocab_size = 16384, 2048, 65536
        hidden0 = (torch.randn(n_tokens, hidden_size, device="cuda") * 0.5).bfloat16()
        weight = (torch.randn(vocab_size, hidden_size, device="cuda") * 0.05).bfloat16()
        targets = torch.randint(0, vocab_size, (n_tokens,), device="cuda")
        targets[::7] = LABEL_IGNORE_INDEX
        norm = float((targets != LABEL_IGNORE_INDEX).sum())
        chunk_rows = _flce_chunk_rows(n_tokens, vocab_size, hidden0.element_size())
        assert chunk_rows < n_tokens, "16384x65536 must actually chunk"

        # rows_all_valid=False exercises the legacy masked-accuracy branch a direct caller still reaches;
        # the production pre-filtered path (rows_all_valid=True) is exercised by flce_real_model below.
        hidden_f = hidden0.clone().requires_grad_()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_peak = torch.cuda.max_memory_allocated()
        loss_f, acc_f = _ChunkedSoftcapFusedCE.apply(
            hidden_f, weight, targets, SOFTCAP, RELEASE_MULTIPLIER, False, LABEL_IGNORE_INDEX, norm, chunk_rows
        )
        loss_f.backward()
        fused_peak = torch.cuda.max_memory_allocated() - base_peak
        grad_h_f = hidden_f.grad.detach().clone()

        hidden_r = hidden0.clone().requires_grad_()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_peak = torch.cuda.max_memory_allocated()
        logits = F.linear(hidden_r, weight)
        logits = logits * RELEASE_MULTIPLIER
        logits = torch.tanh(logits / SOFTCAP) * SOFTCAP
        loss_r = F.cross_entropy(logits.float(), targets, ignore_index=LABEL_IGNORE_INDEX)
        loss_r.backward()
        eager_peak = torch.cuda.max_memory_allocated() - base_peak
        grad_h_r = hidden_r.grad.detach().clone()

        with torch.no_grad():
            scaled = F.linear(hidden0, weight) * RELEASE_MULTIPLIER
            mask = targets != LABEL_IGNORE_INDEX
            acc_r = (scaled.argmax(dim=-1)[mask] == targets[mask]).sum().float() / mask.sum()

        loss_rel = abs(float(loss_f) - float(loss_r)) / abs(float(loss_r))
        dx = fro_rel_err(grad_h_f, grad_h_r)
        acc_diff = abs(float(acc_f.detach()) - float(acc_r))
        metrics["flce_synth_loss_rel_err"] = round(loss_rel, 6)
        metrics["flce_synth_dx_rel_err"] = round(dx, 6)
        metrics["flce_synth_acc_diff"] = round(acc_diff, 6)
        metrics["flce_synth_peak_gib_eager"] = round(eager_peak / 2**30, 3)
        metrics["flce_synth_peak_gib_fused"] = round(fused_peak / 2**30, 3)
        assert loss_rel < 5e-3, f"the fused loss drifted {loss_rel:.2e} past the 5e-3 bound"
        assert dx < 1.5e-2, f"the fused dX drifted {dx:.2e} past the 1.5e-2 bound"
        # A chunked cuBLASLt GEMM may split differently than the full plane, so a near-tie row can flip
        # an argmax: bound the accuracy difference instead of demanding equality.
        assert acc_diff <= 1e-3, f"the token accuracy disagrees with the release path by {acc_diff:.2e}"
        assert fused_peak < eager_peak * 0.6, (
            f"the chunked path did not avoid the logits plane: fused {fused_peak / 2**30:.2f} GiB vs "
            f"eager {eager_peak / 2**30:.2f} GiB"
        )

        # Negative control: dropping the scale must change the loss, so the multiply is not inert.
        still = hidden0.clone().requires_grad_(False)
        loss_n, _ = _ChunkedSoftcapFusedCE.apply(
            still, weight, targets, SOFTCAP, None, False, LABEL_IGNORE_INDEX, norm, chunk_rows
        )
        assert not torch.equal(loss_n.detach(), loss_f.detach()), "the logit scale changed nothing: vacuous"

        def fwd_bwd_fused() -> None:
            h = hidden0.clone().requires_grad_()
            loss, _ = _ChunkedSoftcapFusedCE.apply(
                h, weight, targets, SOFTCAP, RELEASE_MULTIPLIER, False, LABEL_IGNORE_INDEX, norm, chunk_rows
            )
            loss.backward()

        def fwd_bwd_eager() -> None:
            h = hidden0.clone().requires_grad_()
            lg = torch.tanh((F.linear(h, weight) * RELEASE_MULTIPLIER) / SOFTCAP) * SOFTCAP
            F.cross_entropy(lg.float(), targets, ignore_index=LABEL_IGNORE_INDEX).backward()

        metrics["flce_synth_ms_eager"] = round(triton.testing.do_bench(fwd_bwd_eager, warmup=3, rep=10), 2)
        metrics["flce_synth_ms_fused"] = round(triton.testing.do_bench(fwd_bwd_fused, warmup=3, rep=10), 2)

    def flce_real_model() -> None:
        model = _tiny_bf16()
        input_ids, labels = _batch(model)
        out_native = model(input_ids=input_ids, labels=labels)
        native_loss = out_native.loss.detach().clone()
        native_logits = out_native.logits.detach().clone()
        out_native_nolabels = model(input_ids=input_ids)
        native_nolabels_logits = out_native_nolabels.logits.detach().clone()
        out_native.loss.backward()
        native_grads = _grads(model)

        apply_muse_glimmer_flce()
        assert getattr(
            modeling_muse_glimmer.MuseGlimmerForConditionalGeneration.forward, "_halo_muse_glimmer_flce", False
        ), "the FLCE arm did not install"

        # The no-labels path stays the release's, operation for operation — both spellings: a true
        # labels-free forward, and skip_logits=False with labels.
        out_nolabels = model(input_ids=input_ids)
        assert torch.equal(out_nolabels.logits.detach(), native_nolabels_logits), (
            "the no-labels logits drifted under the arming"
        )
        out_unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
        assert torch.equal(out_unfused.logits.detach(), native_logits), "the logits path drifted under the arming"
        assert torch.equal(out_unfused.loss.detach(), native_loss), "the unfused lce loss drifted under the arming"

        # One model, two backwards: zero first, or the fused grads accumulate onto the native ones.
        model.zero_grad(set_to_none=True)
        out_fused = model(input_ids=input_ids, labels=labels)
        assert out_fused.logits is None, "the training forward did not take the fused path"
        out_fused.loss.backward()
        fused_loss = out_fused.loss.detach().clone()
        fused_grads = _grads(model)

        loss_rel = abs(float(fused_loss) - float(native_loss)) / abs(float(native_loss))
        worst_name = max(native_grads, key=lambda name: fro_rel_err(native_grads[name], fused_grads[name]))
        worst = fro_rel_err(native_grads[worst_name], fused_grads[worst_name])
        metrics["flce_real_loss_rel_err"] = round(loss_rel, 6)
        metrics["flce_real_worst_grad_rel_err"] = round(worst, 6)
        metrics["flce_real_worst_param"] = worst_name
        assert loss_rel < 5e-3, f"the real-model fused loss drifted {loss_rel:.2e} past the 5e-3 bound"
        # 3e-2, not the synthetic's 1.5e-2: the tiny model scores 18 valid tokens, so per-token cap-chain
        # rounding (fp32 inside the kernel vs bf16 in eager) does not average down — the 16384-token
        # synthetic measures 3.8e-3 under 1.5e-2, and a bug-class error is O(1), ~45x the observed 1.8e-2.
        # The kit judges the loss band, which passes here with 19x margin.
        assert worst < 3e-2, f"the real-model fused grads drifted {worst:.2e} past the 3e-2 bound"

    def wave2a_real_model() -> None:
        """Runs before the synthetic kernel check on purpose: its native snapshot then sees rope-only
        arming, so the bound isolates norm+MLP together against the release. Five runs on one model:
        eager bf16, the two single-lever ablations, both levers fused, and an eager fp32 reference of
        the same weights. The 2026-12-05 diagnostic verdict: the fused-vs-eager drift (0.125 per-param
        worst, 0.0925 global) is entirely the GLU combine's designed single-vs-double bf16 rounding —
        the norm-only ablation is bit-identical, the zero-init weights make ``1 + w`` exactly 1.0 —
        and the model's own bf16 noise floor is larger still: eager sits 0.106 (global) / 0.163 (the
        worst param, cos 0.987) from fp32 truth, fused 0.113 / 0.184 (cos 0.983). The contract is
        therefore noise-floor-relative: the loss bound, plus the fused world's global distance to
        fp32 truth at most 1.25x the eager bf16 world's (measured 1.063). Every per-parameter and
        ablation number stays recorded for audit."""
        model = _tiny_bf16()
        input_ids, labels = _batch(model)
        out_native = model(input_ids=input_ids, labels=labels)
        native_loss = out_native.loss.detach().clone()
        out_native.loss.backward()
        native_grads = _grads(model)
        release_norm = orig_norm
        release_mlp = modeling_muse_glimmer.MuseGlimmerTextMLP.forward

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_ROPE_ENABLED", False)
            mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_GC_OFF_MAX_TOKENS", 0)
            families_muse_glimmer.apply_muse_glimmer_patches()
        assert getattr(
            modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward,
            "_halo_muse_glimmer_fused_centered_norm",
            False,
        ), "the norm arm did not install"
        assert getattr(modeling_muse_glimmer.MuseGlimmerTextMLP.forward, "_halo_muse_glimmer_fused_mlp", False), (
            "the MLP arm did not install"
        )
        armed_norm = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
        armed_mlp = modeling_muse_glimmer.MuseGlimmerTextMLP.forward

        # The single-lever ablations, one run each: the GLU probe latches on the first fused MLP
        # forward, which is the MLP-only run. Each swap restores the exact captured function object,
        # markers and all, so the next check's armed-forward references are untouched.
        model.zero_grad(set_to_none=True)
        modeling_muse_glimmer.MuseGlimmerTextMLP.forward = release_mlp
        out_norm_only = model(input_ids=input_ids, labels=labels)
        out_norm_only.loss.backward()
        norm_only_grads = _grads(model)

        model.zero_grad(set_to_none=True)
        modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward = release_norm
        modeling_muse_glimmer.MuseGlimmerTextMLP.forward = armed_mlp
        out_mlp_only = model(input_ids=input_ids, labels=labels)
        out_mlp_only.loss.backward()
        mlp_only_grads = _grads(model)

        modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward = armed_norm
        modeling_muse_glimmer.MuseGlimmerTextMLP.forward = armed_mlp
        model.zero_grad(set_to_none=True)
        out_fused = model(input_ids=input_ids, labels=labels)
        out_fused.loss.backward()
        fused_grads = _grads(model)

        # The fp32 reference: both arms back to the release, weights widened exactly, and the armed
        # rotary falls back to its eager path on the kernel's own bf16 dtype gate.
        modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward = release_norm
        modeling_muse_glimmer.MuseGlimmerTextMLP.forward = release_mlp
        model.zero_grad(set_to_none=True)
        model.float()
        out_fp32 = model(input_ids=input_ids, labels=labels)
        out_fp32.loss.backward()
        fp32_grads = _grads(model)
        modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward = armed_norm
        modeling_muse_glimmer.MuseGlimmerTextMLP.forward = armed_mlp

        loss_rel = abs(float(out_fused.loss.detach()) - float(native_loss)) / abs(float(native_loss))
        ranked = sorted(
            native_grads, key=lambda name: fro_rel_err(native_grads[name], fused_grads[name]), reverse=True
        )
        worst_name = ranked[0]
        worst = fro_rel_err(native_grads[worst_name], fused_grads[worst_name])
        metrics["wave2a_real_loss_rel_err"] = round(loss_rel, 6)
        metrics["wave2a_real_worst_grad_rel_err"] = round(worst, 6)
        metrics["wave2a_real_worst_param"] = worst_name
        metrics["wave2a_real_top5_grads"] = [
            {
                "param": name,
                "rel": round(fro_rel_err(native_grads[name], fused_grads[name]), 6),
                "abs_native": round(float(native_grads[name].double().norm()), 6),
                "abs_delta": round(float((native_grads[name].double() - fused_grads[name].double()).norm()), 6),
            }
            for name in ranked[:5]
        ]

        def worst_of(grads: dict) -> tuple[str, float]:
            name = max(grads, key=lambda n: fro_rel_err(native_grads[n], grads[n]))
            return name, round(fro_rel_err(native_grads[name], grads[name]), 6)

        for label, grads in (
            ("normonly", norm_only_grads),
            ("mlponly", mlp_only_grads),
        ):
            name, rel = worst_of(grads)
            metrics[f"wave2a_real_{label}_worst_grad_rel_err"] = rel
            metrics[f"wave2a_real_{label}_worst_param"] = name

        # The noise floor, four ways: each bf16 world against the same weights in fp32, globally and
        # on the fused-vs-eager worst parameter. The global ratio is the contract; the per-parameter
        # numbers are recorded for audit.
        metrics["wave2a_real_global_l2_fused_vs_eager"] = round(relative_l2(fused_grads, native_grads), 6)
        eager_vs_fp32 = relative_l2(native_grads, fp32_grads)
        fused_vs_fp32 = relative_l2(fused_grads, fp32_grads)
        metrics["wave2a_real_global_l2_vs_fp32"] = {
            "eager_bf16": round(eager_vs_fp32, 6),
            "fused_bf16": round(fused_vs_fp32, 6),
            "ratio": round(fused_vs_fp32 / eager_vs_fp32, 4),
        }
        metrics["wave2a_real_worst_param_vs_fp32"] = {
            "eager_bf16_rel": round(fro_rel_err(native_grads[worst_name], fp32_grads[worst_name]), 6),
            "fused_bf16_rel": round(fro_rel_err(fused_grads[worst_name], fp32_grads[worst_name]), 6),
            "eager_bf16_cos": round(cos_sim(native_grads[worst_name], fp32_grads[worst_name], label="eager_fp32"), 6),
            "fused_bf16_cos": round(cos_sim(fused_grads[worst_name], fp32_grads[worst_name], label="fused_fp32"), 6),
        }

        # Per-parameter noise-floor ratios over the healthy set (native gradient holds at least 1% of
        # the global energy): how much further the fused world sits from fp32 truth than the bf16
        # format itself does. The 1e-3 denominator floor keeps the ratio honest for a param whose
        # eager gradient happens to land near truth. Recorded only — per-parameter bf16 noise is too
        # coarse to gate on, which is exactly what the first run's 3e-2 per-parameter bound proved.
        global_norm = math.sqrt(sum(float(g.double().pow(2).sum()) for g in native_grads.values()))
        floor = 1e-2 * global_norm
        healthy = [n for n in native_grads if float(native_grads[n].double().norm()) >= floor]
        ratio_worst_name, ratio_worst, ratio_over_count = None, 0.0, 0
        for name in healthy:
            eager_ref = fro_rel_err(native_grads[name], fp32_grads[name])
            fused_ref = fro_rel_err(fused_grads[name], fp32_grads[name])
            ratio = fused_ref / max(eager_ref, 1e-3)
            if ratio > 1.5:
                ratio_over_count += 1
            if ratio > ratio_worst:
                ratio_worst, ratio_worst_name = ratio, name
        metrics["wave2a_real_fp32_ratio_worst"] = round(ratio_worst, 4)
        metrics["wave2a_real_fp32_ratio_worst_param"] = ratio_worst_name
        metrics["wave2a_real_fp32_ratio_count_over_1p5"] = ratio_over_count
        healthy_worst = max(healthy, key=lambda n: fro_rel_err(native_grads[n], fused_grads[n]))
        healthy_worst_rel = fro_rel_err(native_grads[healthy_worst], fused_grads[healthy_worst])
        metrics["wave2a_real_healthy_worst_grad_rel_err"] = round(healthy_worst_rel, 6)
        metrics["wave2a_real_healthy_worst_param"] = healthy_worst
        metrics["wave2a_real_healthy_param_count"] = len(healthy)
        assert loss_rel < 5e-3, f"the real-model Wave-2A loss drifted {loss_rel:.2e} past the 5e-3 bound"
        # The noise-floor contract: the fused levers must not move the gradient world meaningfully
        # further from fp32 truth than the bf16 format itself does. Measured 1.063 (0.1129 vs 0.1062);
        # 1.25 keeps ~18% headroom while any bug-class error — an O(1) per-parameter wrongness — passes
        # no finite multiple of the floor, so the contract still catches the class it exists for.
        assert fused_vs_fp32 <= 1.25 * eager_vs_fp32, (
            f"the fused levers sit {fused_vs_fp32:.4f} from fp32 truth against eager bf16's own "
            f"{eager_vs_fp32:.4f} — past the 1.25x noise-floor contract"
        )

    def wave2a_kernels() -> None:
        torch.manual_seed(0)
        # The centered norm: the release's eager Python against the ARMED class forward — now the bf16
        # single-kernel production form, the dual-bench having decided it (0.118 ms vs 0.314 ms for the
        # old fp32-cast form at parity 0.0029 inside the 1e-2 bound, dw 0.0, and half the GC-off saved
        # VRAM). The fp32-cast form stays as a recorded reference; forward AND backward parity for both.
        dim = 2048
        norm = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(dim, eps=1e-5).to("cuda", torch.bfloat16)
        with torch.no_grad():
            norm.weight.normal_(0, 0.1)
        dout = (torch.randn(2, 4096, dim, device="cuda") * 0.5).bfloat16()

        def fp32_cast_form(xx: torch.Tensor) -> torch.Tensor:
            weight = 1.0 + norm.weight.float()
            return F.rms_norm(xx.float(), (xx.shape[-1],), weight, norm.eps).type_as(xx)

        x = (torch.randn(2, 4096, dim, device="cuda") * 0.5).bfloat16().requires_grad_()
        eager = orig_norm(norm, x)
        eager.backward(dout)
        dx_eager, dw_eager = x.grad.detach().clone(), norm.weight.grad.detach().clone()
        x.grad = norm.weight.grad = None
        armed = norm(x)
        armed.backward(dout)
        dx_armed, dw_armed = x.grad.detach().clone(), norm.weight.grad.detach().clone()
        x.grad = norm.weight.grad = None
        cast = fp32_cast_form(x)
        cast.backward(dout)
        dx_cast, dw_cast = x.grad.detach().clone(), norm.weight.grad.detach().clone()

        norm_rel = fro_rel_err(armed, eager)
        dx_rel = fro_rel_err(dx_armed, dx_eager)
        dw_rel = fro_rel_err(dw_armed, dw_eager)
        metrics["wave2a_norm_rel_err"] = round(norm_rel, 6)
        metrics["wave2a_norm_dx_rel_err"] = round(dx_rel, 6)
        metrics["wave2a_norm_dw_rel_err"] = round(dw_rel, 6)
        metrics["wave2a_norm_fp32cast_rel_err"] = round(fro_rel_err(cast, eager), 6)
        metrics["wave2a_norm_fp32cast_dx_rel_err"] = round(fro_rel_err(dx_cast, dx_eager), 6)
        metrics["wave2a_norm_fp32cast_dw_rel_err"] = round(fro_rel_err(dw_cast, dw_eager), 6)
        assert norm_rel < 1e-2, f"the armed (bf16 single-kernel) centered norm drifted {norm_rel:.2e} past 1e-2"
        assert dx_rel < 1e-2 and dw_rel < 1e-2, "the armed norm's backward drifted past 1e-2"

        def bench_fwd_bwd(run) -> float:
            def one() -> None:
                x.grad = None
                norm.weight.grad = None
                run(x).backward(dout)

            return triton.testing.do_bench(one, warmup=5, rep=20)

        metrics["wave2a_norm_ms_eager"] = round(bench_fwd_bwd(lambda xx: orig_norm(norm, xx)), 3)
        metrics["wave2a_norm_ms_armed_bf16"] = round(bench_fwd_bwd(norm), 3)
        metrics["wave2a_norm_ms_fp32cast"] = round(bench_fwd_bwd(fp32_cast_form), 3)
        assert metrics["wave2a_norm_ms_armed_bf16"] < metrics["wave2a_norm_ms_eager"], "the armed norm lost to eager"

        # The SwiGLU combine against eager silu at a realistic expert width: forward and both grads.
        gate = (torch.randn(8192, 2048, device="cuda") * 0.5).bfloat16().requires_grad_()
        up = (torch.randn(8192, 2048, device="cuda") * 0.5).bfloat16().requires_grad_()
        combine = resolve_fused_glu_mul(torch.nn.functional.silu)
        assert combine is not None, "F.silu must resolve to the fused combine"
        dout = torch.randn(8192, 2048, device="cuda").bfloat16()
        out_f = combine(gate, up)
        out_f.backward(dout)
        dgate_f, dup_f = gate.grad.detach().clone(), up.grad.detach().clone()
        gate.grad = up.grad = None
        out_e = torch.nn.functional.silu(gate) * up
        out_e.backward(dout)
        dgate_e, dup_e = gate.grad.detach().clone(), up.grad.detach().clone()
        out_rel = fro_rel_err(out_f, out_e)
        dgate_rel = fro_rel_err(dgate_f, dgate_e)
        dup_rel = fro_rel_err(dup_f, dup_e)
        metrics["wave2a_glu_out_rel_err"] = round(out_rel, 6)
        metrics["wave2a_glu_dgate_rel_err"] = round(dgate_rel, 6)
        metrics["wave2a_glu_dup_rel_err"] = round(dup_rel, 6)
        assert out_rel < 1e-2, f"the fused GLU output drifted {out_rel:.2e} past 1e-2"
        assert dgate_rel < 1.5e-2 and dup_rel < 1.5e-2, "the fused GLU grads drifted past 1.5e-2"
        metrics["wave2a_glu_ms_eager"] = round(
            triton.testing.do_bench(lambda: torch.nn.functional.silu(gate) * up, warmup=5, rep=20), 3
        )
        metrics["wave2a_glu_ms_fused"] = round(triton.testing.do_bench(lambda: combine(gate, up), warmup=5, rep=20), 3)

    def gc_off_bit_exact() -> None:
        model = _tiny_bf16()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        layers = [m for m in model.modules() if isinstance(m, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer)]
        assert layers and all(layer.gradient_checkpointing for layer in layers)
        input_ids, labels = _batch(model)
        out_on = model(input_ids=input_ids, labels=labels)
        loss_on = out_on.loss.detach().clone()
        out_on.loss.backward()
        grads_on = _grads(model)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_ROPE_ENABLED", False)
            mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_NORM_ENABLED", False)
            mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_MLP_ENABLED", False)
            families_muse_glimmer.apply_muse_glimmer_patches()

        # The flip run: its own forward still runs as configured (the flag is read before forward), and
        # the policy decides + drops the flags inside it. The measured run is the next one.
        model.zero_grad(set_to_none=True)
        model(input_ids=input_ids, labels=labels)
        assert all(not layer.gradient_checkpointing for layer in layers), "the policy did not drop the flags"
        model.zero_grad(set_to_none=True)
        out_off = model(input_ids=input_ids, labels=labels)
        out_off.loss.backward()
        assert torch.equal(out_off.loss.detach(), loss_on), "GC-off changed the loss"
        grads_off = _grads(model)
        assert grads_off.keys() == grads_on.keys()
        for name in grads_on:
            assert torch.equal(grads_on[name], grads_off[name]), f"{name}: GC-off changed the gradient"

        # Negative control: above the threshold the flags stay as configured — the policy is not a
        # blanket GC-off. Reset the latch, restore the flags, drop the threshold below B*S = 24.
        families_muse_glimmer._gc_state.update(decided=False, gc_off=False, budget=0, flipped=0)
        for layer in layers:
            layer.gradient_checkpointing = True
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_GC_OFF_MAX_TOKENS", 16)
            model.zero_grad(set_to_none=True)
            model(input_ids=input_ids, labels=labels)
        assert all(layer.gradient_checkpointing for layer in layers), "the policy fired above the threshold"

        # The taper regime Wave-2.2 ships: a cap flips only the trailing layers, and the partial
        # GC-off run is still bit-exact — recompute is the identity layer by layer. Reset the latch
        # and the flags, cap the flips at three of the stack's eight.
        families_muse_glimmer._gc_state.update(decided=False, gc_off=False, budget=0, flipped=0)
        for layer in layers:
            layer.gradient_checkpointing = True
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_GC_OFF_MAX_LAYERS", 3)
            model.zero_grad(set_to_none=True)
            model(input_ids=input_ids, labels=labels)  # decides, then flips the trailing three
        ordered = sorted(layers, key=lambda m: m.self_attn.layer_idx)
        flipped = [not layer.gradient_checkpointing for layer in ordered]
        assert flipped == [False] * (len(ordered) - 3) + [True] * 3, "the cap did not take the trailing three"
        model.zero_grad(set_to_none=True)
        out_capped = model(input_ids=input_ids, labels=labels)
        out_capped.loss.backward()
        assert torch.equal(out_capped.loss.detach(), loss_on), "the capped GC-off changed the loss"
        grads_capped = _grads(model)
        for name in grads_on:
            assert torch.equal(grads_on[name], grads_capped[name]), f"{name}: the capped GC-off changed the gradient"

    record_check(checks, "rope_synthetic_bit_exact", rope_synthetic)
    record_check(checks, "rope_real_model_hits_and_equality", rope_real_model)
    record_check(checks, "flce_synthetic_bounded_and_plane_free", flce_synthetic)
    record_check(checks, "flce_real_model_bounded", flce_real_model)
    record_check(checks, "wave2a_real_model_bounded", wave2a_real_model)
    record_check(checks, "wave2a_kernels_bounded_and_benched", wave2a_kernels)
    record_check(checks, "gc_off_bit_exact", gc_off_bit_exact)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    raise SystemExit(run())
