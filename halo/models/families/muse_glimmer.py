"""Muse Glimmer's load-time levers, each behind its own toggle: the 0-ULP Triton rotary
(``HALO_MUSE_GLIMMER_FUSED_ROPE``), the fused centered RMSNorm + SwiGLU MLP (``..._FUSED_NORM`` /
``..._FUSED_MLP``), and VRAM-budgeted selective GC-off (``..._GC_OFF_*``).
The chunked fused head loss lives in ``halo/model_loading/liger/muse_glimmer_flce.py`` — this package
sits below ``model_loading``; attention and the non-centered norms stay as the release.
"""

import functools
import logging
import math

import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag, env_non_negative_int, env_positive_float
from halo.kernels.fused_glu import resolve_fused_glu_mul
from halo.kernels.muse_glimmer_rope import apply_muse_glimmer_rope, can_use_muse_glimmer_rope
from halo.models.gradient_checkpointing import patch_layer_forward

MUSE_GLIMMER_FUSED_ROPE_ENABLED = env_flag("HALO_MUSE_GLIMMER_FUSED_ROPE", True)
MUSE_GLIMMER_FUSED_NORM_ENABLED = env_flag("HALO_MUSE_GLIMMER_FUSED_NORM", True)
MUSE_GLIMMER_FUSED_MLP_ENABLED = env_flag("HALO_MUSE_GLIMMER_FUSED_MLP", True)
MUSE_GLIMMER_GC_OFF_MAX_TOKENS = env_non_negative_int("HALO_MUSE_GLIMMER_GC_OFF_MAX_TOKENS", 28672)
MUSE_GLIMMER_GC_OFF_FULL_TOKENS = env_non_negative_int("HALO_MUSE_GLIMMER_GC_OFF_FULL_TOKENS", 4096)
MUSE_GLIMMER_GC_OFF_MAX_LAYERS = env_non_negative_int("HALO_MUSE_GLIMMER_GC_OFF_LAYERS", 0)
MUSE_GLIMMER_GC_OFF_RESERVE_GIB = env_positive_float("HALO_MUSE_GLIMMER_GC_OFF_RESERVE_GIB", 20.0)
# Measured on one H200 for the row (bf16 weights, r64 LoRA, AdamWBF16): the head's peak with
# checkpointing on is ``_GC_ON_STATIC_GIB + _GC_ON_SLOPE_GIB_PER_KTOK`` per 1,024 tokens — 66.23,
# 74.79 and 91.91 GiB at 8,192, 16,384 and 32,768 tokens — and one layer without checkpointing adds
# ``_GC_OFF_COST_GIB_PER_KTOK_LAYER`` per 1,024 tokens (128.78 GiB at 4,096 with all 52 off).
_GC_ON_STATIC_GIB = 57.67
_GC_ON_SLOPE_GIB_PER_KTOK = 1.070
_GC_OFF_COST_GIB_PER_KTOK_LAYER = 0.321
# A full GC-off's saved activations do not fit an 80 GiB card even at short sequences (the four norm
# saves alone run ~8 GiB at 4096 tokens in the bf16 form, before attention/MLP/LoRA saves), so the
# decision additionally requires this total memory. CPU runs (the lane's tests) skip the check and
# budget against ``_gc_off_cpu_total_gib`` instead.
_GC_OFF_MIN_TOTAL_BYTES = 120 << 30
_gc_off_cpu_total_gib = 140.0

logger = logging.getLogger(__name__)
_ROPE_ATTR = "_halo_muse_glimmer_fused_rope"
_NORM_ATTR = "_halo_muse_glimmer_fused_centered_norm"
_MLP_ATTR = "_halo_muse_glimmer_fused_mlp"
_GC_ATTR = "_halo_muse_glimmer_selective_gc"
# Per-process kernel-vs-eager counts, for the parity test's "hits > 0 and fallbacks == 0" assertion.
# Lowercase mutable module state per the convention, reached through the public ``rope_stats()``.
_rope_stats: dict[str, int] = {"hits": 0, "fallbacks": 0}
# The MLP's combine, probed once from the first layer's own activation; None (eager) when the probe rejects.
_mlp_combine: dict = {"resolved": False, "combine": None}
# The selective-GC decision, made once from the first training forward's B*S: how many trailing layers
# the VRAM budget allows. Recompute is the identity, so a flag flip mid-run changes no value — step 1
# runs as configured, the policy applies from step 2.
_gc_state: dict = {"decided": False, "gc_off": False, "budget": 0, "flipped": 0}


def rope_stats() -> dict[str, int]:
    """The live per-process rotary kernel-vs-eager counts."""
    return _rope_stats


def gc_off_layer_budget(tokens: int, total_gib: float, layers: int) -> int:
    """How many trailing layers may drop checkpointing at ``tokens`` on a GPU with ``total_gib``:
    none below ``_GC_OFF_MIN_TOTAL_BYTES`` of memory, every layer at or below
    ``HALO_MUSE_GLIMMER_GC_OFF_FULL_TOKENS`` (measured to fit), none above
    ``HALO_MUSE_GLIMMER_GC_OFF_MAX_TOKENS``, and in between as many as the measured head line leaves
    beside ``HALO_MUSE_GLIMMER_GC_OFF_RESERVE_GIB``. The upper bound wins over the full-flip threshold
    if the two are set the wrong way round, and a free budget that is negative or not finite (a
    malformed reserve) fails closed. Recompute is the identity, so this trades VRAM for time and
    changes no value."""
    if tokens <= 0 or tokens > MUSE_GLIMMER_GC_OFF_MAX_TOKENS or total_gib * 2**30 < _GC_OFF_MIN_TOTAL_BYTES:
        return 0
    if tokens <= MUSE_GLIMMER_GC_OFF_FULL_TOKENS:
        return layers
    ktok = tokens / 1024
    head_gib = _GC_ON_STATIC_GIB + _GC_ON_SLOPE_GIB_PER_KTOK * ktok
    cost_gib = _GC_OFF_COST_GIB_PER_KTOK_LAYER * ktok
    free_gib = total_gib - MUSE_GLIMMER_GC_OFF_RESERVE_GIB - head_gib
    if free_gib < 0 or not math.isfinite(free_gib):
        return 0
    return min(layers, int(free_gib // cost_gib))


def _install_fused_rope() -> None:
    """Idempotent. Wraps the module's ``apply_rotary_pos_emb`` so eligible calls run the 0-ULP kernel on
    q and k, and every other call runs the original untouched. The attention module resolves the name
    from the module globals at call time, so the wrap intercepts every rotary the decoder applies."""
    orig = modeling_muse_glimmer.apply_rotary_pos_emb
    if getattr(orig, _ROPE_ATTR, False):
        return

    @functools.wraps(orig)
    def fused_apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
        if can_use_muse_glimmer_rope(q, cos, sin, unsqueeze_dim) and can_use_muse_glimmer_rope(
            k, cos, sin, unsqueeze_dim
        ):
            _rope_stats["hits"] += 1
            return (
                apply_muse_glimmer_rope(q, cos, sin, unsqueeze_dim),
                apply_muse_glimmer_rope(k, cos, sin, unsqueeze_dim),
            )
        _rope_stats["fallbacks"] += 1
        return orig(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)

    setattr(fused_apply_rotary_pos_emb, _ROPE_ATTR, True)
    modeling_muse_glimmer.apply_rotary_pos_emb = fused_apply_rotary_pos_emb


def _install_fused_centered_norm() -> None:
    """Idempotent. The four per-layer centered RMSNorms — the release's ``1 + w`` sandwich over an fp32
    upcast — run through one ATen ``F.rms_norm`` kernel in the model's own dtype: fp32 accumulation
    inside, one bf16 rounding of ``(1 + w)`` at the weight, bf16 saves. That is half the HBM traffic
    and half the GC-off saved VRAM of the fp32-cast form at a measured 0.0029 parity drift, which the
    lane's parity test bounds at 1e-2 forward and backward. The qk, embedding and final norms are
    different classes and stay eager, attention untouched."""
    cls = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    if getattr(cls.forward, _NORM_ATTR, False):
        return
    original = cls.forward

    @functools.wraps(original)
    def fused_centered_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = (1.0 + self.weight.float()).to(x.dtype)
        return torch.nn.functional.rms_norm(x, (x.shape[-1],), weight, self.eps)

    setattr(fused_centered_norm_forward, _NORM_ATTR, True)
    patch_layer_forward(cls, fused_centered_norm_forward)


def _install_fused_mlp() -> None:
    """Idempotent. The dense SwiGLU runs through Halo's fused GLU combine — fp32 silu×up with one
    rounding at the store — resolved against the model's own activation by the kernel module's exact
    probe: an activation the probe rejects resolves to None and the release's eager MLP runs unchanged.
    On CPU, or under ``HALO_FUSED_GLU=0``, the combine falls back to its own eager form."""
    cls = modeling_muse_glimmer.MuseGlimmerTextMLP
    if getattr(cls.forward, _MLP_ATTR, False):
        return
    original = cls.forward

    @functools.wraps(original)
    def fused_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
        if not _mlp_combine["resolved"]:
            _mlp_combine["combine"] = resolve_fused_glu_mul(self.act_fn)
            _mlp_combine["resolved"] = True
        combine = _mlp_combine["combine"]
        if combine is None:
            return original(self, x)
        gate, up = self.gate_proj(x), self.up_proj(x)
        return self.down_proj(combine(gate, up))

    setattr(fused_mlp_forward, _MLP_ATTR, True)
    patch_layer_forward(cls, fused_mlp_forward)


def _install_selective_gc() -> None:
    """Idempotent — the marker lives on the class itself, so the guarantee does not rest on how
    ``patch_layer_forward``'s checkpoint wrapper propagates function attributes. The decoder-layer
    forward carries the policy prologue: the first TRAINING forward's ``B*S`` decides, once per
    process, how many trailing text layers drop their checkpointing flag — ``gc_off_layer_budget``
    against the GPU's total memory, which must be at least ``_GC_OFF_MIN_TOTAL_BYTES``. The decision
    latches only on a training forward — ``self.training``, grad enabled, no KV cache — so an eval or
    generation forward can never decide on a non-training shape. ``HALO_MUSE_GLIMMER_GC_OFF_LAYERS``
    caps the flips further. The flips take the trailing layers (highest ``layer_idx`` first): backward
    frees their saved activations before the first checkpointed layer recomputes, so the recompute
    temporaries never coexist with them — strictly more peak headroom per flipped layer than forward
    order. Recompute is the identity, so the flip changes no value — step 1 runs as configured and the
    policy applies from step 2, which is what the measured steps see. ``patch_layer_forward`` re-wraps
    the replacement in transformers' checkpoint wrapper, as it must for a ``GradientCheckpointingLayer``."""
    cls = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
    if getattr(cls, _GC_ATTR, False):
        return
    original = cls.forward

    @functools.wraps(original)
    def policy_forward(
        self, hidden_states, position_embeddings=None, attention_mask=None, position_ids=None, cache=None, **kwargs
    ):
        # The decision latches only on a training forward: ``self.training``, grad enabled, no KV
        # cache. The ``past_key_values`` spelling is checked too — the release forward's
        # ``deprecate_kwarg`` decorator sits below this prologue, so a generation caller using the old
        # kwarg would otherwise arrive as ``**kwargs`` with ``cache=None`` and could latch the policy.
        training_forward = (
            self.training and torch.is_grad_enabled() and cache is None and kwargs.get("past_key_values") is None
        )
        if not _gc_state["decided"] and training_forward:
            tokens = hidden_states.shape[0] * hidden_states.shape[1] if hidden_states.ndim >= 2 else -1
            if hidden_states.is_cuda:
                total_gib = torch.cuda.get_device_properties(hidden_states.device).total_memory / 2**30
            else:
                total_gib = _gc_off_cpu_total_gib
            budget = gc_off_layer_budget(tokens, total_gib, self.config.num_hidden_layers)
            cap = MUSE_GLIMMER_GC_OFF_MAX_LAYERS
            if cap > 0:
                budget = min(cap, budget)
            # The cap is folded before the count is stored and logged, so the log names the real flips.
            _gc_state.update(budget=budget, gc_off=budget > 0, decided=True)
            logger.info(
                "MuseGlimmerGC-OFF: first training forward B*S=%d on %.1f GiB -> %s",
                tokens,
                total_gib,
                f"{budget} trailing layers drop checkpointing from the next step" if budget else "stays as configured",
            )
        # The layer does not keep its index — its attention does (``MuseGlimmerTextAttention``
        # stores ``layer_idx``; the decoder-layer __init__ passes it through without saving).
        if (
            _gc_state["gc_off"]
            and self.gradient_checkpointing
            and self.self_attn.layer_idx >= self.config.num_hidden_layers - _gc_state["budget"]
        ):
            self.gradient_checkpointing = False
            _gc_state["flipped"] += 1
        return original(
            self,
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )

    setattr(cls, _GC_ATTR, True)
    patch_layer_forward(cls, policy_forward)


def apply_muse_glimmer_patches() -> None:
    """The lane's load-time entry point (``model_preparation.apply_family_patches``), idempotent per lever."""
    if MUSE_GLIMMER_FUSED_ROPE_ENABLED:
        _install_fused_rope()
    if MUSE_GLIMMER_FUSED_NORM_ENABLED:
        _install_fused_centered_norm()
    if MUSE_GLIMMER_FUSED_MLP_ENABLED:
        _install_fused_mlp()
    if MUSE_GLIMMER_GC_OFF_MAX_TOKENS > 0:
        _install_selective_gc()
