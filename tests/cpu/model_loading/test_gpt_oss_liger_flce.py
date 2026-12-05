"""CPU contract tests for GptOss Liger FLCE integration: dispatch, TRL flag reconciliation,
parallelism safety overrides, honors_router_logits_flag, legacy past_key_values, and bit-exact unfused fallback."""

from __future__ import annotations

import pytest
import torch
from transformers import GptOssConfig, GptOssForCausalLM
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.moe.router_logits import honors_router_logits_flag
from tests.common.models import TINY_GPTOSS_CONFIG
from tests.common.repo import probe_findings


def _torch_fused_loss(hidden_states, lm_head_weight, labels, hidden_size, shift_labels=None, **kwargs):
    logits = hidden_states.reshape(-1, hidden_size) @ lm_head_weight.T
    logits = logits.view(*hidden_states.shape[:-1], -1)
    return ForCausalLMLoss(logits, labels, vocab_size=logits.shape[-1], shift_labels=shift_labels, **kwargs)


def test_gpt_oss_liger_dispatch_reconciliation_and_parallelism_safety():
    """Subprocess so class-level Liger patching on GptOssForCausalLM stays isolated."""
    script = """
import types
from transformers import GptOssConfig, GptOssForCausalLM

from halo.model_loading.liger import dispatch
from halo.models.moe.router_logits import honors_router_logits_flag
from tests.common.models import TINY_GPTOSS_CONFIG

failures = []

# 1. Default EP2/single-rank load enables FLCE, keeps use_liger_kernel=True, and withholds FLCE+RMSNorm from TRL.
cfg = GptOssConfig(**{**TINY_GPTOSS_CONFIG, "attn_implementation": "eager"})
applied = dispatch.apply_liger_kernel(cfg, None, needs_ep_layers=True, tp_size=1, cp_size=1, pp_size=1)
if not applied.get("fused_linear_cross_entropy"):
    failures.append(f"expected FLCE enabled by default, got {applied}")
if applied.get("cross_entropy"):
    failures.append(f"expected CE off when FLCE default on, got {applied}")
if not dispatch.fused_loss_applied(cfg):
    failures.append("fused_loss_applied returned False")

model = GptOssForCausalLM(cfg)
if not honors_router_logits_flag(model):
    failures.append("honors_router_logits_flag returned False after Liger FLCE patch")

tcfg = types.SimpleNamespace(use_liger_kernel=True, liger_kernel_config=None)
dispatch.finalize_liger_after_direct_load(tcfg, True, model)
if not tcfg.use_liger_kernel:
    failures.append("finalize_liger_after_direct_load cleared use_liger_kernel under FLCE (would crash TRL)")
if tcfg.liger_kernel_config.get("fused_linear_cross_entropy") is not False:
    failures.append(f"trl_reapplication_config must withhold FLCE from upstream: {tcfg.liger_kernel_config}")
if tcfg.liger_kernel_config.get("rms_norm") is not False:
    failures.append(f"trl_reapplication_config must withhold rms_norm from upstream: {tcfg.liger_kernel_config}")

# 2. TP > 1 and CP > 1 force FLCE off through liger_parallelism_overrides.
for axis, kw in (("tp", {"tp_size": 2}), ("cp", {"cp_size": 2}), ("pp", {"pp_size": 2})):
    c = GptOssConfig(**{**TINY_GPTOSS_CONFIG, "attn_implementation": "eager"})
    a = dispatch.apply_liger_kernel(c, None, needs_ep_layers=True, **kw)
    if a.get("fused_linear_cross_entropy") is not False:
        failures.append(f"{axis}=2 did not force FLCE off: {a}")

print("FAILURES:" + "|".join(failures))
"""
    failures = probe_findings(script, "FAILURES:")
    assert not failures, "\n".join(failures)


def test_gpt_oss_aux_loss_lce_forward_cpu_parity_and_legacy_past_key_values(monkeypatch):
    torch.manual_seed(0)
    cfg = GptOssConfig(**{**TINY_GPTOSS_CONFIG, "router_aux_loss_coef": 0.5, "attn_implementation": "eager"})
    model = GptOssForCausalLM(cfg).float().train()
    spec = next(s for s in LIGER_FAMILY_SPECS if "gpt_oss" in s.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_fused_loss)

    assert honors_router_logits_flag(model) is True

    gen = torch.Generator().manual_seed(11)
    input_ids = torch.randint(0, cfg.vocab_size, (2, 12), generator=gen)
    labels = input_ids.clone()
    labels[:, :4] = -100

    with torch.no_grad():
        native = GptOssForCausalLM.forward(
            model, input_ids=input_ids, labels=labels, use_cache=False, output_router_logits=True
        )
        fused = model(input_ids=input_ids, labels=labels, use_cache=False, output_router_logits=True)
        unfused = model(
            input_ids=input_ids,
            labels=labels,
            use_cache=False,
            output_router_logits=True,
            skip_logits=False,
            use_token_scaling=False,
        )
        # Blocker #2 regression guard: legacy past_key_values=None must NOT raise TypeError on eval or fallback.
        model.eval()
        eval_legacy = model(input_ids=input_ids, past_key_values=None, use_cache=False)

    assert fused.logits is None and fused.aux_loss is not None
    torch.testing.assert_close(fused.loss, native.loss)
    torch.testing.assert_close(fused.aux_loss, native.aux_loss)
    assert torch.equal(unfused.logits, native.logits)
    torch.testing.assert_close(unfused.loss, native.loss)
    assert eval_legacy.logits is not None and eval_legacy.logits.shape == native.logits.shape


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
