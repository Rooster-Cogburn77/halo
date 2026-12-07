"""CPU unit tests for halo.kernels.moe_expert_bias, expert_layout round-trip, and LoRA coverage."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from halo.distributed.expert_parallel.families import gpt_oss as gpt_oss_ep
from halo.kernels.fused_glu import gptoss_glu_eager
from halo.kernels.moe_expert_bias import (
    _gather_reduce_bias_kernel,
    _packed_gptoss_glu_bias_bwd_kernel,
    _packed_gptoss_glu_bias_fwd_kernel,
    _weighted_unpermute_bias_bwd_kernel,
    add_expert_bias_inplace,
    fused_packed_gptoss_glu_bias,
    fused_unpermute_with_expert_bias,
    reduce_expert_bias_grad,
)
from halo.kernels.moe_permute import MoEWeightedUnpermute, build_inv_map, padded_gather_reduce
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


def test_fused_unpermute_with_expert_bias_cpu_parity():
    e, n_tok, top_k, h, empty_e = 4, 16, 2, 12, 2
    eids, offs = _sorted_routing(e, n_tok * top_k, empty_expert=empty_e, seed=9)
    n_s = eids.shape[0]
    stok = torch.arange(n_s) % n_tok
    inv = build_inv_map(stok, n_tok, int(torch.bincount(stok, minlength=n_tok).max().item()))
    x0, b0, w0, dy = torch.randn(n_s, h), torch.randn(e, h), torch.randn(n_s), torch.randn(n_tok, h)
    xr, br, wr = x0.clone().requires_grad_(True), b0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    yr = MoEWeightedUnpermute.apply(xr + br.index_select(0, eids), wr, stok, inv)
    (yr * dy).sum().backward()
    xf, bf, wf = x0.clone().requires_grad_(True), b0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    yf = fused_unpermute_with_expert_bias(xf, bf, wf, stok, inv, eids, offs)
    (yf * dy).sum().backward()
    for a, b in ((yf, yr), (xf.grad, xr.grad), (wf.grad, wr.grad), (bf.grad, br.grad)):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-5)
    assert bf.grad[empty_e].abs().max().item() == 0.0


def test_gpt_oss_auto_gc_vram_and_token_guards():
    g = gpt_oss_ep
    with patch.object(g, "_GPTOSS_AUTO_GC_MIN_TOKENS", None):
        assert g._resolved_auto_gc_min_tokens(268.0, 8) == 32768
        assert g._resolved_auto_gc_min_tokens(268.0, 2) == 32768
        assert g._resolved_auto_gc_min_tokens(180.0, 8) == 32768
        assert g._resolved_auto_gc_min_tokens(180.0, 4) == 32768
        assert g._resolved_auto_gc_min_tokens(180.0, 2) == 16384
        assert g._resolved_auto_gc_min_tokens(180.0, None) == 16384
        assert g._resolved_auto_gc_min_tokens(140.4, 2) == 16384
        assert g._resolved_auto_gc_min_tokens(79.2, 8) == 16384
    with patch.object(g, "_GPTOSS_AUTO_GC_MIN_TOKENS", 0):
        assert g._resolved_auto_gc_min_tokens(140.4, 2) == 0
    with patch.object(g, "_GPTOSS_AUTO_GC_MIN_TOKENS", 4096):
        assert g._resolved_auto_gc_min_tokens(268.0, 8) == 4096

    cfg24 = SimpleNamespace(num_hidden_layers=24, layer_types=["sliding_attention", "full_attention"] * 12)
    with patch.object(g, "_GPTOSS_AUTO_GC_KEEP_LAYERS", None):
        assert g._resolved_auto_gc_keep_layers(140.4, 2, 32768) == 8
        assert g._resolved_auto_gc_keep_layers(140.4, 1, 32768) == 8
        assert g._resolved_auto_gc_keep_layers(140.4, 2, 65536) == 0
        assert g._resolved_auto_gc_keep_layers(79.2, 2, 32768) == 0
        assert g._resolved_auto_gc_keep_layers(140.4, 4, 32768) == 0
        assert g._resolved_auto_gc_keep_layers(268.0, 8, 32768) == 0
        skipped = {
            i
            for i in range(24)
            if g._should_skip_auto_gc_layer(
                SimpleNamespace(self_attn=SimpleNamespace(layer_idx=i, config=cfg24)), 140.4, 2, 32768
            )
        }
        assert skipped == {23, 21, 19, 17, 15, 13, 11, 9}
        assert not g._should_skip_auto_gc_layer(
            SimpleNamespace(self_attn=SimpleNamespace(layer_idx=23, config=cfg24)), 140.4, 2, 65536
        )
        assert not g._should_skip_auto_gc_layer(
            SimpleNamespace(self_attn=SimpleNamespace(layer_idx=23, config=cfg24)), 79.2, 2, 32768
        )
    with patch.object(g, "_GPTOSS_AUTO_GC_KEEP_LAYERS", 6):
        assert g._resolved_auto_gc_keep_layers(79.2, 2, 65536) == 6
        assert g._resolved_auto_gc_keep_layers(140.4, 4, 32768) == 0


def test_triton_bias_kernels_declare_round_bias_constexpr():
    for kernel in (
        _packed_gptoss_glu_bias_fwd_kernel,
        _packed_gptoss_glu_bias_bwd_kernel,
        _gather_reduce_bias_kernel,
        _weighted_unpermute_bias_bwd_kernel,
    ):
        fn = getattr(kernel, "fn", kernel)
        assert "ROUND_BIAS" in inspect.signature(fn).parameters


@pytest.mark.parametrize("bias_dtype", [torch.bfloat16, torch.float32])
def test_fused_bias_rounding_matches_base_for_matching_and_fp32_bias(bias_dtype):
    torch.manual_seed(0)
    n_tok, top_k, n_exp, width = 8, 2, 4, 16
    n_rows = n_tok * top_k
    eids = torch.arange(n_rows, dtype=torch.long) // (n_rows // n_exp)
    offs = torch.bincount(eids, minlength=n_exp).cumsum(0, dtype=torch.int32)
    sorted_tok = torch.arange(n_tok, dtype=torch.long).repeat_interleave(top_k)
    inv_map = build_inv_map(sorted_tok, n_tok, top_k)

    gu = torch.randn(n_rows, 2 * width, dtype=torch.bfloat16, requires_grad=True)
    b_gu = torch.randn(n_exp, 2 * width, dtype=bias_dtype, requires_grad=True)
    out = fused_packed_gptoss_glu_bias(gu, b_gu, eids, offs, 1.702, 7.0)
    ref_biased = gu.detach() + b_gu.detach().index_select(0, eids)
    ref_out = gptoss_glu_eager(*ref_biased.chunk(2, dim=-1), 1.702, 7.0).to(torch.bfloat16)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, ref_out)

    y = torch.randn(n_rows, width, dtype=torch.bfloat16, requires_grad=True)
    b_d = torch.randn(n_exp, width, dtype=bias_dtype, requires_grad=True)
    w = torch.rand(n_rows, dtype=torch.bfloat16, requires_grad=True)
    u_out = fused_unpermute_with_expert_bias(y, b_d, w, sorted_tok, inv_map, eids, offs)
    u_ref_out = padded_gather_reduce(y.detach() + b_d.detach().index_select(0, eids), inv_map, w.detach()).to(
        torch.bfloat16
    )
    assert u_out.dtype == torch.bfloat16
    assert torch.equal(u_out, u_ref_out)

    g_out = torch.randn_like(u_out)
    gw = torch.autograd.grad(u_out, w, g_out)[0]
    ref_gw = (
        (g_out.index_select(0, sorted_tok).float() * (y.detach() + b_d.detach().index_select(0, eids)).float())
        .sum(-1)
        .to(w.dtype)
    )
    assert torch.equal(gw, ref_gw)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
