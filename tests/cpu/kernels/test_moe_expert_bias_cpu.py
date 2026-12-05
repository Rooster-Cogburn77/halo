"""CPU unit tests for halo.kernels.moe_expert_bias, expert_layout round-trip, and LoRA coverage."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.fused_glu import gptoss_glu_eager
from halo.kernels.moe_expert_bias import (
    add_expert_bias_inplace,
    fused_packed_gptoss_glu_bias,
    reduce_expert_bias_grad,
)
from halo.models.moe.expert_layout import (
    ExpertLayout,
    ExpertLayoutKind,
    interleave_gate_up,
    split_interleaved_gate_up,
    to_hub_expert_tensors,
    to_w13_w2_expert_adapter,
)
from halo.models.moe.expert_lora_spec import LORA_PROJECTION_COVERAGE


def _sorted_routing(num_experts: int, n_rows: int, *, empty_expert: int | None = None, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    eids = torch.randint(0, num_experts, (n_rows,), generator=gen)
    if empty_expert is not None:
        eids = eids[eids != empty_expert]
    eids = eids.sort().values
    counts = torch.bincount(eids, minlength=num_experts)
    offs = counts.cumsum(0, dtype=torch.int32)
    return eids, offs


def test_reduce_expert_bias_grad_cpu_and_empty_expert():
    eids, offs = _sorted_routing(8, 64, empty_expert=3)
    grad = torch.randn(eids.shape[0], 24, dtype=torch.float32)
    got = reduce_expert_bias_grad(grad, offs, 8)
    want = torch.zeros(8, 24, dtype=torch.float32).index_add_(0, eids, grad)
    assert torch.allclose(got, want, atol=1e-6, rtol=1e-6)
    assert got[3].abs().max().item() == 0.0

    # Empty batch returns exact zeros.
    empty_got = reduce_expert_bias_grad(
        torch.empty(0, 24, dtype=torch.bfloat16), torch.zeros(8, dtype=torch.int32), 8, out_dtype=torch.float32
    )
    assert empty_got.shape == (8, 24) and empty_got.dtype == torch.float32 and empty_got.abs().max().item() == 0.0


def test_fused_packed_gptoss_glu_bias_cpu_parity():
    eids, offs = _sorted_routing(4, 32, empty_expert=2)
    n, m = eids.shape[0], 16
    gu0 = torch.randn(n, 2 * m, dtype=torch.float32)
    b0 = torch.randn(4, 2 * m, dtype=torch.float32)
    alpha, limit = 1.702, 7.0

    gu_ref = gu0.clone().requires_grad_(True)
    b_ref = b0.clone().requires_grad_(True)
    y_ref = gptoss_glu_eager(*(gu_ref + b_ref.index_select(0, eids)).chunk(2, dim=-1), alpha, limit)
    y_ref.sum().backward()

    gu_got = gu0.clone().requires_grad_(True)
    b_got = b0.clone().requires_grad_(True)
    y_got = fused_packed_gptoss_glu_bias(gu_got, b_got, eids, offs, alpha, limit)
    y_got.sum().backward()

    assert torch.allclose(y_got, y_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(gu_got.grad, gu_ref.grad, atol=1e-6, rtol=1e-6)
    assert torch.allclose(b_got.grad, b_ref.grad, atol=1e-6, rtol=1e-6)
    assert b_got.grad[2].abs().max().item() == 0.0

    # bias=None delegates cleanly.
    y_none = fused_packed_gptoss_glu_bias(gu0, None, eids, offs, alpha, limit)
    assert torch.allclose(y_none, gptoss_glu_eager(*gu0.chunk(2, dim=-1), alpha, limit), atol=1e-6, rtol=1e-6)


def test_add_expert_bias_inplace_cpu_leaf_view_and_non_leaf():
    eids, offs = _sorted_routing(4, 24, empty_expert=1)
    n, h = eids.shape[0], 12
    x0 = torch.randn(n, h, dtype=torch.float32)
    b0 = torch.randn(4, h, dtype=torch.float32)

    # Non-leaf (real grouped_mm output path): mutates in place and preserves exact grads.
    x_root = x0.clone().requires_grad_(True)
    b_got = b0.clone().requires_grad_(True)
    non_leaf = x_root * 2.0
    ptr_before = non_leaf.data_ptr()
    out = add_expert_bias_inplace(non_leaf, b_got, eids, offs)
    assert out.data_ptr() == ptr_before
    out.sum().backward()

    x_ref = x0.clone().requires_grad_(True)
    b_ref = b0.clone().requires_grad_(True)
    ((x_ref * 2.0) + b_ref.index_select(0, eids)).sum().backward()
    assert torch.allclose(x_root.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
    assert torch.allclose(b_got.grad, b_ref.grad, atol=1e-6, rtol=1e-6)
    assert b_got.grad[1].abs().max().item() == 0.0

    # Leaf input stays safe (no autograd leaf-inplace crash).
    x_leaf = x0.clone().requires_grad_(True)
    b_leaf = b0.clone().requires_grad_(True)
    add_expert_bias_inplace(x_leaf, b_leaf, eids, offs).sum().backward()
    assert torch.allclose(b_leaf.grad, b_ref.grad, atol=1e-6, rtol=1e-6)

    # View of leaf input stays safe (ctx.mark_dirty must not throw on a leaf view).
    x_base = torch.randn(n + 2, h, dtype=torch.float32, requires_grad=True)
    b_view = b0.clone().requires_grad_(True)
    x_view = x_base[:n]
    assert x_view._base is x_base
    add_expert_bias_inplace(x_view, b_view, eids, offs).sum().backward()
    assert torch.allclose(b_view.grad, b_ref.grad, atol=1e-6, rtol=1e-6)


def test_interleaved_glu_packed_gmm_hub_roundtrip_and_lora_coverage():
    e, h, m = 4, 8, 6
    orig_gu = torch.randn(e, h, 2 * m, dtype=torch.bfloat16)
    orig_gub = torch.randn(e, 2 * m, dtype=torch.bfloat16)
    orig_down = torch.randn(e, m, h, dtype=torch.bfloat16)
    orig_downb = torch.randn(e, h, dtype=torch.bfloat16)

    g, u = split_interleaved_gate_up(orig_gu)
    gb, ub = split_interleaved_gate_up(orig_gub)
    packed_gu = torch.cat([g, u], dim=-1).contiguous()
    packed_gub = torch.cat([gb, ub], dim=-1).contiguous()

    hub = to_hub_expert_tensors(
        ExpertLayout(ExpertLayoutKind.INTERLEAVED_GLU),
        {
            "gate_up_proj_gmm": packed_gu,
            "gate_up_proj_gmm_bias": packed_gub,
            "down_proj": orig_down,
            "down_proj_bias": orig_downb,
        },
        device="cpu",
    )
    assert torch.equal(hub["experts.gate_up_proj"], orig_gu)
    assert torch.equal(hub["experts.gate_up_proj_bias"], orig_gub)
    assert torch.equal(hub["experts.down_proj"], orig_down)
    assert torch.equal(hub["experts.down_proj_bias"], orig_downb)
    assert LORA_PROJECTION_COVERAGE["gate_up_proj_gmm"] == frozenset({"gate", "up"})

    # Adapter export helper maps gate_up_proj_gmm to w13_weight and interleaves side B identically to gate_up_proj.
    lora_b = torch.randn(e, 4, 2 * m)
    w_name, exported_b = to_w13_w2_expert_adapter("gate_up_proj_gmm", "B", lora_b)
    assert w_name == "w13_weight"
    expected_b = interleave_gate_up(*lora_b.chunk(2, dim=-1)).transpose(1, 2).contiguous()
    assert torch.equal(exported_b, expected_b)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
