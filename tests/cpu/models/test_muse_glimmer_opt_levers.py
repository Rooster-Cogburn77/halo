#!/usr/bin/env python
"""The opt-meta lane's Muse Glimmer arming, on CPU: the toggles gate and idempotence, the fused head loss
reproduces the release's multiplier-then-cap path (bit-for-bit at a power-of-two multiplier, bounded at
the release's), the rotary wrapper falls back to eager wherever the kernel cannot run, counted, the
fused centered norm and SwiGLU stay within fp rounding, and the selective-GC policy is bit-exact and
provably drops the layer flags.

The Triton kernels themselves are CUDA-only; their bit-exactness lives in the lane's GPU parity test.
Here ``LigerForCausalLMLoss`` is replaced by the torch contraction, as
``tests/cpu/model_loading/test_liger_head_transform.py`` does, since the kernel is Triton-only."""

import pytest
import torch
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.muse_glimmer_rope import can_use_muse_glimmer_rope
from halo.model_loading.liger import cross_entropy, muse_glimmer_flce
from halo.models.families import muse_glimmer as families_muse_glimmer
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

COMPOSITE = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration
FAMILY = TINY_DENSE_FAMILIES["muse_glimmer"]
# The release's head fields, pinned on the tiny config so neither test rests on a class default.
RELEASE_MULTIPLIER = 0.19611613513818404
SOFTCAP = 20.0


def _torch_fused_loss(
    hidden_states, lm_head_weight, labels, hidden_size, shift_labels=None, final_logit_softcapping=None, **kwargs
):
    """``LigerForCausalLMLoss``'s contraction on any device (the head_transform test's reference)."""
    logits = hidden_states.reshape(-1, hidden_size) @ lm_head_weight.T
    logits = logits.view(*hidden_states.shape[:-1], -1)
    if final_logit_softcapping is not None:
        logits = torch.tanh(logits.float() / final_logit_softcapping) * final_logit_softcapping
    return ForCausalLMLoss(logits, labels, vocab_size=logits.shape[-1], shift_labels=shift_labels, **kwargs)


# Captured at module import — collection precedes any test run — so this is the true release state even
# if another file's test armed the composite through ``apply_family_patches`` first (the lane's load-time
# dispatch arms on any muse_glimmer config, and an xdist worker shares one process across files).
_RELEASE_COMPOSITE_FORWARD = COMPOSITE.forward
_RELEASE_ROPE = modeling_muse_glimmer.apply_rotary_pos_emb
_RELEASE_CENTERED_NORM = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
_RELEASE_MLP = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
_RELEASE_DECODER = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer.forward


def _force_release_state() -> None:
    COMPOSITE.forward = _RELEASE_COMPOSITE_FORWARD
    modeling_muse_glimmer.apply_rotary_pos_emb = _RELEASE_ROPE
    modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward = _RELEASE_CENTERED_NORM
    modeling_muse_glimmer.MuseGlimmerTextMLP.forward = _RELEASE_MLP
    modeling_muse_glimmer.MuseGlimmerTextDecoderLayer.forward = _RELEASE_DECODER
    # The selective-GC idempotence marker lives on the class; clear it with the state it guards, or the
    # next test's arming short-circuits and its flags never drop. (The class __dict__ is a read-only
    # mappingproxy — no pop; delattr through the guarded membership check.)
    decoder = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
    if "_halo_muse_glimmer_selective_gc" in decoder.__dict__:
        delattr(decoder, "_halo_muse_glimmer_selective_gc")
    families_muse_glimmer._gc_state.update(decided=False, gc_off=False, budget=0, flipped=0)
    families_muse_glimmer._mlp_combine.update(resolved=False, combine=None)


@pytest.fixture(autouse=True)
def restore_arming():
    """Force the release state before AND after every test: these tests arm deliberately, and a sibling
    file's test can arm through the load dispatch without restoring."""
    _force_release_state()
    try:
        yield
    finally:
        _force_release_state()


def _tiny_model(**text_overrides) -> torch.nn.Module:
    torch.manual_seed(0)
    return tiny_family_model(FAMILY, overrides=text_overrides).float().train()


def _batch(model, seq: int = 12) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    vocab = model.config.get_text_config().vocab_size
    input_ids = torch.randint(0, vocab, (2, seq), generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = -100
    return input_ids, labels


def _native_loss(model, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """The release's own head path, captured before any arming."""
    with torch.no_grad():
        return type(model).forward(model, input_ids=input_ids, labels=labels).loss


def _grads(model) -> dict[str, torch.Tensor]:
    return {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}


def test_the_toggles_gate_the_arming_and_it_is_idempotent(restore_arming):
    original_forward = COMPOSITE.forward
    original_rope = modeling_muse_glimmer.apply_rotary_pos_emb
    original_norm = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
    original_mlp = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
    original_decoder = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer.forward

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(muse_glimmer_flce, "MUSE_GLIMMER_FLCE_ENABLED", False)
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_ROPE_ENABLED", False)
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_NORM_ENABLED", False)
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_MLP_ENABLED", False)
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_GC_OFF_MAX_TOKENS", 0)
        muse_glimmer_flce.apply_muse_glimmer_flce()
        families_muse_glimmer.apply_muse_glimmer_patches()
    assert COMPOSITE.forward is original_forward, "the FLCE toggle off still armed the composite"
    assert modeling_muse_glimmer.apply_rotary_pos_emb is original_rope, "the rope toggle off still armed rotary"
    assert modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward is original_norm
    assert modeling_muse_glimmer.MuseGlimmerTextMLP.forward is original_mlp
    assert modeling_muse_glimmer.MuseGlimmerTextDecoderLayer.forward is original_decoder

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(muse_glimmer_flce, "MUSE_GLIMMER_FLCE_ENABLED", True)
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_ROPE_ENABLED", True)
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_NORM_ENABLED", True)
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_MLP_ENABLED", True)
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_GC_OFF_MAX_TOKENS", 16384)
        muse_glimmer_flce.apply_muse_glimmer_flce()
        families_muse_glimmer.apply_muse_glimmer_patches()
        armed_forward = COMPOSITE.forward
        armed_rope = modeling_muse_glimmer.apply_rotary_pos_emb
        armed_norm = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
        armed_mlp = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
        armed_decoder = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer.forward
        assert getattr(armed_forward, "_halo_muse_glimmer_flce", False)
        assert getattr(armed_rope, "_halo_muse_glimmer_fused_rope", False)
        assert getattr(armed_norm, "_halo_muse_glimmer_fused_centered_norm", False)
        assert getattr(armed_mlp, "_halo_muse_glimmer_fused_mlp", False)
        assert modeling_muse_glimmer.MuseGlimmerTextDecoderLayer.forward is not original_decoder
        # A second pass hands back the very same functions: the markers short-circuit the installs.
        # The decoder's marker lives on the class itself, so its forward is identity-stable too —
        # the assertion no longer rests on how the checkpoint wrapper propagates attributes.
        muse_glimmer_flce.apply_muse_glimmer_flce()
        families_muse_glimmer.apply_muse_glimmer_patches()
        assert COMPOSITE.forward is armed_forward
        assert modeling_muse_glimmer.apply_rotary_pos_emb is armed_rope
        assert modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward is armed_norm
        assert modeling_muse_glimmer.MuseGlimmerTextMLP.forward is armed_mlp
        assert modeling_muse_glimmer.MuseGlimmerTextDecoderLayer.forward is armed_decoder


def test_the_fused_head_loss_is_bit_exact_at_a_power_of_two_multiplier(restore_arming, monkeypatch):
    """The lane folds ``output_multiplier`` onto the hidden states; at 0.25 (a power of two) that fold is
    exact in fp32, so the fused loss equals the release's post-GEMM multiply bit for bit."""
    model = _tiny_model(output_multiplier=0.25, final_logit_softcapping=SOFTCAP)
    input_ids, labels = _batch(model)
    native_loss = _native_loss(model, input_ids, labels)
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_fused_loss)
    muse_glimmer_flce.apply_muse_glimmer_flce()
    with torch.no_grad():
        fused = model(input_ids=input_ids, labels=labels)
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    assert fused.logits is None, "the forward did not take the fused path"
    assert torch.equal(fused.loss, native_loss), "the power-of-two fold drifted: the mechanism, not the rounding"
    assert torch.equal(unfused.loss, native_loss)


def test_the_fused_head_loss_stays_bounded_at_the_release_multiplier(restore_arming, monkeypatch):
    """The release's 0.196… is not a power of two, so the fold rounds differently than the eager post-GEMM
    multiply: bounded, tolerance-class — the lane's GPU parity test quantifies it on the row's dtype."""
    model = _tiny_model(output_multiplier=RELEASE_MULTIPLIER, final_logit_softcapping=SOFTCAP)
    input_ids, labels = _batch(model)
    native_loss = _native_loss(model, input_ids, labels)
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_fused_loss)
    muse_glimmer_flce.apply_muse_glimmer_flce()
    with torch.no_grad():
        fused = model(input_ids=input_ids, labels=labels)
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native_loss, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(unfused.loss, native_loss, rtol=1e-4, atol=1e-6)


def test_the_rope_wrapper_falls_back_to_eager_on_cpu_and_counts(restore_arming):
    original = modeling_muse_glimmer.apply_rotary_pos_emb
    assert not can_use_muse_glimmer_rope(torch.randn(2, 4, 6, 32), torch.randn(2, 6, 32), torch.randn(2, 6, 32)), (
        "a CPU tensor is ineligible, and the check must not touch CUDA"
    )
    families_muse_glimmer.apply_muse_glimmer_patches()
    armed = modeling_muse_glimmer.apply_rotary_pos_emb
    assert armed is not original
    stats = families_muse_glimmer.rope_stats()
    fallbacks_before, hits_before = stats["fallbacks"], stats["hits"]
    torch.manual_seed(0)
    # Head-first [B, H, S, D] with the default unsqueeze_dim, as the attention module calls it.
    q, k = torch.randn(2, 4, 6, 32), torch.randn(2, 2, 6, 32)
    cos, sin = torch.randn(2, 6, 32), torch.randn(2, 6, 32)
    q_out, k_out = armed(q, k, cos, sin)
    q_ref, k_ref = original(q, k, cos, sin)
    assert torch.equal(q_out, q_ref) and torch.equal(k_out, k_ref)
    assert stats["fallbacks"] == fallbacks_before + 1
    assert stats["hits"] == hits_before
    # Sequence-first [B, S, H, D] with unsqueeze_dim=2 falls back through the same wrap (Gemma 4's catch).
    q2, k2 = torch.randn(2, 6, 4, 32), torch.randn(2, 6, 2, 32)
    q2_out, k2_out = armed(q2, k2, cos, sin, unsqueeze_dim=2)
    q2_ref, k2_ref = original(q2, k2, cos, sin, unsqueeze_dim=2)
    assert torch.equal(q2_out, q2_ref) and torch.equal(k2_out, k2_ref)
    assert stats["fallbacks"] == fallbacks_before + 2
    assert stats["hits"] == hits_before


def test_the_centered_norm_fusion_stays_bounded_on_cpu(restore_arming):
    """The fused ``F.rms_norm`` chain against eager Python: an fp32 reduction-order difference only."""
    norm = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(128, eps=1e-5)
    with torch.no_grad():
        norm.weight.normal_(0, 0.1)
    torch.manual_seed(0)
    x = torch.randn(2, 6, 128)
    eager = norm(x)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_ROPE_ENABLED", False)
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_MLP_ENABLED", False)
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_GC_OFF_MAX_TOKENS", 0)
        families_muse_glimmer.apply_muse_glimmer_patches()
    assert modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward is not _RELEASE_CENTERED_NORM
    fused = norm(x)
    torch.testing.assert_close(fused, eager, rtol=1e-5, atol=1e-6)


def test_the_mlp_arming_does_not_drift_on_cpu(restore_arming):
    """On CPU the combine runs its eager form (or the probe keeps the release forward): either way the
    armed model must match the release's loss within fp rounding."""
    model = _tiny_model()
    input_ids, labels = _batch(model)
    native_loss = _native_loss(model, input_ids, labels)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_ROPE_ENABLED", False)
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_NORM_ENABLED", False)
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_GC_OFF_MAX_TOKENS", 0)
        families_muse_glimmer.apply_muse_glimmer_patches()
    assert modeling_muse_glimmer.MuseGlimmerTextMLP.forward is not _RELEASE_MLP
    armed_loss = _native_loss(model, input_ids, labels)
    torch.testing.assert_close(armed_loss, native_loss, rtol=1e-6, atol=1e-7)


def test_the_selective_gc_policy_is_bit_exact_and_drops_the_flags(restore_arming):
    """Recompute is the identity: the GC-off run's loss and every gradient must equal the GC-on run's
    bit for bit, and the policy must provably drop the layer flags within the token threshold."""
    model = _tiny_model()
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
    model.zero_grad(set_to_none=True)
    model(input_ids=input_ids, labels=labels)  # the policy decides and flips inside this forward
    assert all(not layer.gradient_checkpointing for layer in layers), "the policy did not drop the flags"
    model.zero_grad(set_to_none=True)
    out_off = model(input_ids=input_ids, labels=labels)
    out_off.loss.backward()
    assert torch.equal(out_off.loss.detach(), loss_on), "GC-off changed the loss"
    grads_off = _grads(model)
    assert grads_off.keys() == grads_on.keys()
    for name in grads_on:
        assert torch.equal(grads_on[name], grads_off[name]), f"{name}: GC-off changed the gradient"


def test_the_gc_cap_flips_the_trailing_layers_first(restore_arming):
    """The taper flips the highest-index layers: backward frees their saved activations before the
    first checkpointed layer recomputes, so the recompute temporaries never coexist with them —
    strictly more peak headroom per flipped layer than forward order."""
    model = _tiny_model()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    layers = sorted(
        (m for m in model.modules() if isinstance(m, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer)),
        key=lambda m: m.self_attn.layer_idx,
    )
    assert len(layers) >= 2, "the taper test needs at least two layers"
    input_ids, labels = _batch(model)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_ROPE_ENABLED", False)
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_NORM_ENABLED", False)
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_MLP_ENABLED", False)
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_GC_OFF_MAX_TOKENS", 16384)
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_GC_OFF_MAX_LAYERS", 1)
        families_muse_glimmer.apply_muse_glimmer_patches()
        model(input_ids=input_ids, labels=labels)  # a training forward: decides, then flips in order
    assert not layers[-1].gradient_checkpointing, "the trailing layer did not drop its flag"
    assert all(layer.gradient_checkpointing for layer in layers[:-1]), "a leading layer dropped its flag"
    assert families_muse_glimmer._gc_state["flipped"] == 1


def test_the_gc_decision_ignores_eval_and_nograd_forwards(restore_arming):
    """The latch guards on a training forward — ``self.training``, grad enabled, no KV cache — so an
    eval or generation forward can never decide the policy on a non-training shape."""
    model = _tiny_model()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    layers = [m for m in model.modules() if isinstance(m, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer)]
    input_ids, labels = _batch(model)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_ROPE_ENABLED", False)
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_NORM_ENABLED", False)
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_MLP_ENABLED", False)
        families_muse_glimmer.apply_muse_glimmer_patches()
        model.eval()
        with torch.no_grad():
            model(input_ids=input_ids, labels=labels)
        assert not families_muse_glimmer._gc_state["decided"], "an eval forward latched the decision"
        assert all(layer.gradient_checkpointing for layer in layers), "an eval forward flipped a flag"
        model.train()
        model(input_ids=input_ids, labels=labels)
    assert families_muse_glimmer._gc_state["decided"], "the training forward did not latch the decision"


def test_the_gc_budget_matches_the_measured_table(restore_arming):
    """The VRAM budget against the H200 numbers it was derived from: every layer at 4,096 tokens
    (128.78 GiB measured), then the trailing count the measured head line leaves beside the 20 GiB
    reserve, and nothing above the upper bound — the 32k unlock stays on checkpointing."""
    budget = families_muse_glimmer.gc_off_layer_budget
    total = 139.81
    assert budget(1024, total, 52) == 52 and budget(4096, total, 52) == 52
    assert budget(8192, total, 52) == 20
    assert budget(16384, total, 52) == 8
    assert budget(20480, total, 52) == 6
    assert budget(24576, total, 52) == 4
    assert budget(28672, total, 52) == 3
    assert budget(28673, total, 52) == 0 and budget(32768, total, 52) == 0
    assert budget(0, total, 52) == 0
    # A total that leaves no room beside the reserve yields no layer, never a negative count, and a
    # smaller stack clamps to its own size.
    assert budget(8192, 80.0, 52) == 0
    assert budget(8192, total, 4) == 4
    # Self-contained on an 80 GiB card: the memory floor holds at the full-flip count too, without the
    # caller's help, and a malformed (NaN) reserve fails closed.
    assert budget(4096, 80.0, 52) == 0 and budget(1024, 80.0, 52) == 0
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_GC_OFF_RESERVE_GIB", float("nan"))
        assert budget(8192, total, 52) == 0


def test_the_gc_budget_flips_exactly_the_budgeted_trailing_layers(restore_arming):
    """End to end on the tiny stack: between the full-flip threshold and the upper bound the policy
    flips exactly the layers the budget allows, trailing first, and nothing else."""
    model = _tiny_model()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    layers = sorted(
        (m for m in model.modules() if isinstance(m, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer)),
        key=lambda m: m.self_attn.layer_idx,
    )
    assert len(layers) >= 4, "the budget test needs at least four layers"
    input_ids, labels = _batch(model)  # B*S = 24
    ktok = 24 / 1024
    head_gib = families_muse_glimmer._GC_ON_STATIC_GIB + families_muse_glimmer._GC_ON_SLOPE_GIB_PER_KTOK * ktok
    cost_gib = families_muse_glimmer._GC_OFF_COST_GIB_PER_KTOK_LAYER * ktok
    # A reserve that leaves room for exactly three layers' saves on the 140 GiB test stand-in.
    reserve_gib = families_muse_glimmer._gc_off_cpu_total_gib - head_gib - 3.5 * cost_gib
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_ROPE_ENABLED", False)
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_NORM_ENABLED", False)
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_FUSED_MLP_ENABLED", False)
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_GC_OFF_FULL_TOKENS", 16)  # 24 tokens take the budget path
        mp.setattr(families_muse_glimmer, "MUSE_GLIMMER_GC_OFF_RESERVE_GIB", reserve_gib)
        families_muse_glimmer.apply_muse_glimmer_patches()
        model(input_ids=input_ids, labels=labels)
    assert families_muse_glimmer._gc_state["budget"] == 3
    flipped = [not layer.gradient_checkpointing for layer in layers]
    assert flipped == [False] * (len(layers) - 3) + [True] * 3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
