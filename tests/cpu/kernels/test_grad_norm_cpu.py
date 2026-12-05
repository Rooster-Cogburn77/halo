#!/usr/bin/env python
"""CPU contract tests for ``halo.kernels.grad_norm`` fallback, empty inputs, and ``HALO_FUSED_GRAD_NORM=0``."""

from __future__ import annotations

import pytest
import torch

from halo.kernels import grad_norm


def _ref_norm_sq(shards: list[torch.Tensor]) -> torch.Tensor:
    return torch.linalg.vector_norm(torch.stack(torch._foreach_norm(shards, dtype=torch.float32))).pow(2)


def test_empty_shards_return_zero_fp32():
    out = grad_norm.fused_l2_norm_sq([], device=torch.device("cpu"))
    assert out.shape == () and out.dtype == torch.float32 and out.item() == 0.0
    out_div = grad_norm.fused_div_and_l2_norm_sq_([], 2.0, device=torch.device("cpu"))
    assert out_div.shape == () and out_div.dtype == torch.float32 and out_div.item() == 0.0


def test_cpu_fallback_and_div_match_reference():
    gen = torch.Generator().manual_seed(17)
    shards = [
        torch.randn(16, 32, generator=gen, dtype=torch.bfloat16),
        torch.randn(33, generator=gen, dtype=torch.float32),
        torch.randn(8, 8, generator=gen, dtype=torch.bfloat16).t(),  # non-contiguous
        torch.empty(0, dtype=torch.bfloat16),
    ]
    ref_shards = [s.clone() for s in shards]
    got = grad_norm.fused_l2_norm_sq(shards, device=torch.device("cpu"))
    want = _ref_norm_sq([s for s in ref_shards if s.numel() > 0])
    assert torch.allclose(got, want, rtol=1e-5, atol=1e-6)

    div_shards = [s.clone() for s in shards]
    ref_div = [s.clone() for s in shards]
    for t in ref_div:
        t.div_(2.0)
    got_div = grad_norm.fused_div_and_l2_norm_sq_(div_shards, 2.0, device=torch.device("cpu"))
    want_div = _ref_norm_sq([s for s in ref_div if s.numel() > 0])
    for a, b in zip(div_shards, ref_div, strict=True):
        assert torch.equal(a, b)
    assert torch.allclose(got_div, want_div, rtol=1e-5, atol=1e-6)


def test_disabled_flag_routes_through_eager_path(monkeypatch):
    monkeypatch.setattr(grad_norm, "FUSED_GRAD_NORM_ENABLED", False)
    gen = torch.Generator().manual_seed(29)
    a = [torch.randn(12, 24, generator=gen, dtype=torch.bfloat16), torch.randn(7, generator=gen)]
    b = [t.clone() for t in a]
    for t in b:
        t.div_(4.0)
    got = grad_norm.fused_div_and_l2_norm_sq_(a, 4.0, device=torch.device("cpu"))
    want = _ref_norm_sq(b)
    for x, y in zip(a, b, strict=True):
        assert torch.equal(x, y)
    assert torch.allclose(got, want, rtol=1e-6, atol=1e-7)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
