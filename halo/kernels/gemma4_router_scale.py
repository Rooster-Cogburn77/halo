"""Deterministic fp32-accumulated Triton backward for Gemma 4 router per_expert_scale[top_k_index]."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

GEMMA4_FAST_ROUTER_SCALE_ENABLED = env_flag("HALO_GEMMA4_FAST_ROUTER_SCALE", True)


@triton.jit
def _router_scale_bwd_kernel(Idx, Grad, Out, N, BLOCK: tl.constexpr):
    e = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK).to(tl.int64)
    acc = tl.zeros((), dtype=tl.float32)
    for st in range(0, N, BLOCK):
        offs = st + lane
        m = offs < N
        idx = tl.load(Idx + offs, mask=m, other=-1)
        g = tl.load(Grad + offs, mask=m, other=0.0).to(tl.float32)
        acc += tl.sum(tl.where(m & (idx == e), g, 0.0), axis=0)
    tl.store(Out + e, acc.to(Out.dtype.element_ty))


class _IndexedExpertScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scale: torch.Tensor, top_k_index: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(top_k_index)
        ctx.num_experts = scale.shape[0]
        ctx.scale_dtype = scale.dtype
        return scale.index_select(0, top_k_index.reshape(-1)).view_as(top_k_index)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (top_k_index,) = ctx.saved_tensors
        idx = top_k_index.reshape(-1).contiguous()
        g = grad_output.reshape(-1).contiguous()
        out = torch.empty((ctx.num_experts,), device=g.device, dtype=ctx.scale_dtype)
        _router_scale_bwd_kernel[(ctx.num_experts,)](idx, g, out, idx.numel(), BLOCK=1024, num_warps=4)
        return out, None


def indexed_expert_scale(scale: torch.Tensor, top_k_index: torch.Tensor) -> torch.Tensor:
    if (
        GEMMA4_FAST_ROUTER_SCALE_ENABLED
        and scale.is_cuda
        and scale.ndim == 1
        and scale.shape[0] <= 1024
        and not hasattr(scale, "_local_tensor")
    ):
        return _IndexedExpertScale.apply(scale, top_k_index)
    return scale[top_k_index]
