"""Muse Glimmer's fused head loss: chunked softcap FLCE on the composite, armed at load behind
``HALO_MUSE_GLIMMER_FLCE`` independent of ``use_liger_kernel`` (the reference row runs it off). A sharded
(FSDP2/TP2) or PEFT-wrapped ``lm_head`` falls back to the release's own forward, logged once — the other
official Muse Glimmer rows shard it. The frozen head skips the weight gradient; the plane never exists.
"""

import functools
import logging

import torch.nn as nn
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.log import warn_once
from halo.model_loading.liger.cross_entropy import build_lce_forward
from halo.models.gradient_checkpointing import patch_layer_forward

MUSE_GLIMMER_FLCE_ENABLED = env_flag("HALO_MUSE_GLIMMER_FLCE", True)

_FLCE_ATTR = "_halo_muse_glimmer_flce"
logger = logging.getLogger(__name__)
# warn_once's seen-set: lowercase mutable module state per the convention, reached through warn_once only.
_fallback_seen: set = set()


def apply_muse_glimmer_flce() -> None:
    """Idempotent. The chunked softcap fused loss on the composite, as the applier installs it for a family
    whose spec declares ``causal_lm`` — except the reference row runs Liger off, so this is the only path
    that arms it. Tolerance class, not bit-exact: the multiplier lands op-for-op via the in-chunk ``mul_``,
    but the softcap runs fp32 inside the kernel against the release's bf16 cap chain — bounded, and
    quantified by the lane's parity test before any official run. A sharded (FSDP2/TP2 — the other official
    Muse Glimmer rows shard ``lm_head``) or PEFT-wrapped head falls back to the release's own forward,
    logged once: the fused loss would otherwise softmax a partial vocabulary or drop an adapter delta. The
    sharding-agnostic layering forbids importing ``torch.distributed``, so the checks read the class
    module, ``.data`` and ``_local_tensor``. The ignored prompt rows never reach the head GEMM: the caller
    pre-filters to the supervised rows, one ``nonzero`` per step instead of one mask sync per chunk.
    """
    if not MUSE_GLIMMER_FLCE_ENABLED:
        return
    cls = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration
    if getattr(cls.forward, _FLCE_ATTR, False):
        return
    inner = build_lce_forward()
    orig_forward = cls.forward

    @functools.wraps(inner)
    def guarded_lce_forward(self, *args, **kwargs):
        # The fused loss reproduces the head only when lm_head is the release's plain, unsharded
        # nn.Linear; anything else runs the release's own forward (see the apply docstring). The checks
        # avoid importing torch.distributed: the DTensor may BE the weight or live under its .data
        # (peft_setup.py checks weight.data the same way), and _local_tensor is DTensor's own marker.
        head = getattr(self, "lm_head", None)
        weight = getattr(head, "weight", None)
        sharded = weight is not None and (
            type(getattr(weight, "data", weight)).__module__.startswith("torch.distributed")
            or hasattr(weight, "_local_tensor")
        )
        wrapped = head is not None and (not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward)
        if sharded or wrapped:
            warn_once(
                logger,
                _fallback_seen,
                "muse_glimmer_flce_fallback",
                "HALO_MUSE_GLIMMER_FLCE=1 with a %s lm_head (%s): the fused loss cannot reproduce it, so "
                "this run uses the release's own head+loss forward. Set HALO_MUSE_GLIMMER_FLCE=0 to keep "
                "the lever off for this run.",
                type(head).__name__,
                "sharded" if sharded else "wrapped",
            )
            return orig_forward(self, *args, **kwargs)
        return inner(self, *args, **kwargs)

    setattr(guarded_lce_forward, _FLCE_ATTR, True)
    patch_layer_forward(cls, guarded_lce_forward)
