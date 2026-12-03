"""Fused Triton kernels for Inkling 2 and Inkling-2-Mini attention residuals and message gates, CUDA only.

The block and message attention residuals normalize and weight-combine the finished blocks and the partial block
without materializing the ``[B, T, K + 1, H]`` fp32 stack, skipping the query-gradient pass whenever the query is
frozen (LoRA). The message-gate helpers fuse the dual RMSNorm+concat and the tanh-gated mix while keeping every linear
projection on its own ``nn.Module`` call for PEFT adapters and FSDP2 hooks."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

from halo.env import env_flag

# ``HALO_INKLING2_FUSED_RESIDUAL=0`` falls back to eager matmuls / ops on CUDA too.
_FUSED_RESIDUAL_ENABLED = env_flag("HALO_INKLING2_FUSED_RESIDUAL", True)

_NORM_H_BLOCK = 256
_MIX_BLOCK = 1024


def fused_inkling2_residual_enabled() -> bool:
    return _FUSED_RESIDUAL_ENABLED


def _as_contiguous_last(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def block_attention_residual_eager(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    query: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """``[B, T, Q, H]`` fp32 attention over ``[block_states, partial_block_states]`` after unweighted RMSNorm."""
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    hidden_size = stacked_states.shape[-1]
    stacked_states = F.rms_norm(stacked_states, (hidden_size,), None, eps)
    weights = (stacked_states @ query.float().T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


class _SingleBlockResidual(torch.autograd.Function):
    """Exact ``K == 0`` fast path: softmax over one state is identically 1, so the output is ``rms_norm(partial)``
    broadcast across all queries while keeping empty ``dblock_states`` and zero ``dquery`` when requested."""

    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        query: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        hidden_size = partial_block_states.shape[-1]
        normed = F.rms_norm(partial_block_states.float(), (hidden_size,), None, eps)
        ctx.save_for_backward(partial_block_states)
        ctx.eps = eps
        ctx.block_shape = block_states.shape
        ctx.block_dtype = block_states.dtype
        ctx.query_shape = query.shape
        ctx.query_dtype = query.dtype
        return normed.unsqueeze(-2).expand(*partial_block_states.shape[:-1], query.shape[0], hidden_size).contiguous()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        (partial,) = ctx.saved_tensors
        need_block, need_partial, need_query, _ = ctx.needs_input_grad
        dblock = torch.empty(ctx.block_shape, device=partial.device, dtype=ctx.block_dtype) if need_block else None
        dpartial = None
        if need_partial:
            x = partial.float()
            summed = grad_out.float().sum(dim=-2)
            inv_rms = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + ctx.eps)
            coeff = (inv_rms * inv_rms * inv_rms / x.shape[-1]) * (summed * x).sum(dim=-1, keepdim=True)
            dpartial = (inv_rms * summed - coeff * x).to(partial.dtype)
        dquery = torch.zeros(ctx.query_shape, device=partial.device, dtype=ctx.query_dtype) if need_query else None
        return dblock, dpartial, dquery, None


@triton.jit(do_not_specialize=["n_tokens"])
def _block_attn_res_fwd_kernel(
    block_ptr,
    partial_ptr,
    query_ptr,
    out_ptr,
    inv_rms_ptr,
    weights_ptr,
    n_tokens,
    width,
    stride_bt,
    stride_bk,
    stride_pt,
    eps,
    inv_sqrt_h,
    K: tl.constexpr,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    H_BLOCK: tl.constexpr,
    SAVE_STATE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= n_tokens:
        return
    n = tl.arange(0, N_PAD)
    q = tl.arange(0, Q_PAD)
    in_n = n < N
    in_q = q < Q
    is_block = n < K
    is_partial = n == K
    b_idx = tl.minimum(n, K - 1)

    sq = tl.zeros((N_PAD,), dtype=tl.float32)
    dot_xq = tl.zeros((N_PAD, Q_PAD), dtype=tl.float32)
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        x_blk = tl.load(
            block_ptr + t * stride_bt + b_idx[:, None] * stride_bk + cols[None, :],
            mask=is_block[:, None] & in_col[None, :],
            other=0.0,
        ).to(tl.float32)
        x_part = tl.load(partial_ptr + t * stride_pt + cols, mask=in_col, other=0.0).to(tl.float32)
        x = tl.where(is_partial[:, None], x_part[None, :], x_blk)
        sq += tl.sum(x * x, axis=1)
        for qi in tl.static_range(Q):
            q_row = tl.load(query_ptr + qi * width + cols, mask=in_col, other=0.0).to(tl.float32)
            d_q = tl.sum(x * q_row[None, :], axis=1)
            dot_xq = tl.where(q[None, :] == qi, dot_xq + d_q[:, None], dot_xq)

    inv_rms = tl.rsqrt(sq / width + eps)
    r = tl.where(in_n, inv_rms, 0.0)
    logits = dot_xq * (r[:, None] * inv_sqrt_h)
    logits = tl.where(in_n[:, None], logits, -float("inf"))
    max_l = tl.max(logits, axis=0)
    exp_l = tl.where(in_n[:, None], tl.exp(logits - max_l[None, :]), 0.0)
    w = exp_l / tl.sum(exp_l, axis=0)[None, :]
    w = tl.where(in_n[:, None] & in_q[None, :], w, 0.0)
    wr = w * r[:, None]

    if SAVE_STATE:
        tl.store(inv_rms_ptr + t * N + n, r, mask=in_n)
        tl.store(
            weights_ptr + t * (N * Q) + n[:, None] * Q + q[None, :],
            w,
            mask=in_n[:, None] & in_q[None, :],
        )

    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        x_blk = tl.load(
            block_ptr + t * stride_bt + b_idx[:, None] * stride_bk + cols[None, :],
            mask=is_block[:, None] & in_col[None, :],
            other=0.0,
        ).to(tl.float32)
        x_part = tl.load(partial_ptr + t * stride_pt + cols, mask=in_col, other=0.0).to(tl.float32)
        x = tl.where(is_partial[:, None], x_part[None, :], x_blk)
        for qi in tl.static_range(Q):
            wr_q = tl.sum(tl.where(q[None, :] == qi, wr, 0.0), axis=1)
            out_q = tl.sum(wr_q[:, None] * x, axis=0)
            tl.store(out_ptr + t * (Q * width) + qi * width + cols, out_q, mask=in_col)


@triton.jit(do_not_specialize=["n_tokens"])
def _block_attn_res_bwd_x_kernel(
    grad_out_ptr,
    block_ptr,
    partial_ptr,
    query_ptr,
    inv_rms_ptr,
    weights_ptr,
    dblock_ptr,
    dpartial_ptr,
    beta_r_ptr,
    n_tokens,
    width,
    stride_bt,
    stride_bk,
    stride_pt,
    inv_sqrt_h,
    K: tl.constexpr,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    H_BLOCK: tl.constexpr,
    NEED_BLOCK: tl.constexpr,
    NEED_PARTIAL: tl.constexpr,
    SAVE_BETA: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= n_tokens:
        return
    n = tl.arange(0, N_PAD)
    q = tl.arange(0, Q_PAD)
    in_n = n < N
    in_q = q < Q
    is_block = n < K
    is_partial = n == K
    b_idx = tl.minimum(n, K - 1)

    r = tl.load(inv_rms_ptr + t * N + n, mask=in_n, other=0.0)
    w = tl.load(
        weights_ptr + t * (N * Q) + n[:, None] * Q + q[None, :],
        mask=in_n[:, None] & in_q[None, :],
        other=0.0,
    )

    dot_gx = tl.zeros((N_PAD, Q_PAD), dtype=tl.float32)
    dot_qx = tl.zeros((N_PAD, Q_PAD), dtype=tl.float32)
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        x_blk = tl.load(
            block_ptr + t * stride_bt + b_idx[:, None] * stride_bk + cols[None, :],
            mask=is_block[:, None] & in_col[None, :],
            other=0.0,
        ).to(tl.float32)
        x_part = tl.load(partial_ptr + t * stride_pt + cols, mask=in_col, other=0.0).to(tl.float32)
        x = tl.where(is_partial[:, None], x_part[None, :], x_blk)
        for qi in tl.static_range(Q):
            g_off = t * (Q * width) + qi * width
            g_row = tl.load(grad_out_ptr + g_off + cols, mask=in_col, other=0.0).to(tl.float32)
            q_row = tl.load(query_ptr + qi * width + cols, mask=in_col, other=0.0).to(tl.float32)
            dg_q = tl.sum(x * g_row[None, :], axis=1)
            dq_q = tl.sum(x * q_row[None, :], axis=1)
            dot_gx = tl.where(q[None, :] == qi, dot_gx + dg_q[:, None], dot_gx)
            dot_qx = tl.where(q[None, :] == qi, dot_qx + dq_q[:, None], dot_qx)

    dw = r[:, None] * dot_gx
    c = tl.sum(w * dw, axis=0)
    beta = tl.where(in_n[:, None] & in_q[None, :], w * (dw - c[None, :]) * inv_sqrt_h, 0.0)

    if SAVE_BETA:
        tl.store(
            beta_r_ptr + t * (N * Q) + n[:, None] * Q + q[None, :],
            beta * r[:, None],
            mask=in_n[:, None] & in_q[None, :],
        )

    if not NEED_BLOCK and not NEED_PARTIAL:
        return

    dot_ds_s = tl.sum(w * dw + beta * (r[:, None] * dot_qx), axis=1)
    norm_coeff = (r * r / width) * dot_ds_s

    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        x_blk = tl.load(
            block_ptr + t * stride_bt + b_idx[:, None] * stride_bk + cols[None, :],
            mask=is_block[:, None] & in_col[None, :],
            other=0.0,
        ).to(tl.float32)
        x_part = tl.load(partial_ptr + t * stride_pt + cols, mask=in_col, other=0.0).to(tl.float32)
        x = tl.where(is_partial[:, None], x_part[None, :], x_blk)
        ds = tl.zeros((N_PAD, H_BLOCK), dtype=tl.float32)
        for qi in tl.static_range(Q):
            g_off = t * (Q * width) + qi * width
            g_row = tl.load(grad_out_ptr + g_off + cols, mask=in_col, other=0.0).to(tl.float32)
            q_row = tl.load(query_ptr + qi * width + cols, mask=in_col, other=0.0).to(tl.float32)
            w_q = tl.sum(tl.where(q[None, :] == qi, w, 0.0), axis=1)
            b_q = tl.sum(tl.where(q[None, :] == qi, beta, 0.0), axis=1)
            ds += w_q[:, None] * g_row[None, :] + b_q[:, None] * q_row[None, :]
        dx = r[:, None] * ds - norm_coeff[:, None] * x
        if NEED_BLOCK:
            tl.store(
                dblock_ptr + t * (K * width) + b_idx[:, None] * width + cols[None, :],
                dx,
                mask=is_block[:, None] & in_col[None, :],
            )
        if NEED_PARTIAL:
            dx_part = tl.sum(tl.where(is_partial[:, None], dx, 0.0), axis=0)
            tl.store(dpartial_ptr + t * width + cols, dx_part, mask=in_col)


def _res_tile(k_blocks: int, n_queries: int) -> dict:
    n_states = k_blocks + 1
    n_pad = triton.next_power_of_2(n_states)
    q_pad = max(triton.next_power_of_2(n_queries), 2)
    h_block = 256 if n_pad <= 8 else (128 if n_pad <= 16 else 64)
    return {
        "K": k_blocks,
        "N": n_states,
        "N_PAD": n_pad,
        "Q": n_queries,
        "Q_PAD": q_pad,
        "H_BLOCK": h_block,
        "num_warps": 8,
    }


class _BlockAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        query: torch.Tensor,
        eps: float,
        save_state: bool,
    ) -> torch.Tensor:
        block_c = _as_contiguous_last(block_states)
        partial_c = _as_contiguous_last(partial_block_states)
        query_c = query.contiguous()
        lead_shape = partial_c.shape[:-1]
        hidden_size = partial_c.shape[-1]
        k_blocks = block_c.shape[-2]
        n_states = k_blocks + 1
        n_queries = query_c.shape[0]
        n_tokens = partial_c.numel() // hidden_size
        block_3d = block_c.reshape(n_tokens, k_blocks, hidden_size)
        partial_2d = partial_c.reshape(n_tokens, hidden_size)
        out = torch.empty((n_tokens, n_queries, hidden_size), device=partial_c.device, dtype=torch.float32)
        inv_rms = (
            torch.empty((n_tokens, n_states), device=partial_c.device, dtype=torch.float32) if save_state else out
        )
        weights = (
            torch.empty((n_tokens, n_states, n_queries), device=partial_c.device, dtype=torch.float32)
            if save_state
            else out
        )
        if n_tokens > 0:
            tile = _res_tile(k_blocks, n_queries)
            _block_attn_res_fwd_kernel[(n_tokens,)](
                block_3d,
                partial_2d,
                query_c,
                out,
                inv_rms,
                weights,
                n_tokens,
                hidden_size,
                block_3d.stride(0),
                block_3d.stride(1),
                partial_2d.stride(0),
                eps,
                1.0 / math.sqrt(hidden_size),
                SAVE_STATE=save_state,
                **tile,
            )
        ctx.save_for_backward(block_3d, partial_2d, query_c, inv_rms, weights)
        ctx.lead_shape = lead_shape
        ctx.block_shape = block_states.shape
        ctx.partial_shape = partial_block_states.shape
        ctx.query_dtype = query.dtype
        return out.view(*lead_shape, n_queries, hidden_size)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        block_3d, partial_2d, query_c, inv_rms, weights = ctx.saved_tensors
        need_block, need_partial, need_query, _, _ = ctx.needs_input_grad
        n_tokens, k_blocks, hidden_size = block_3d.shape
        n_states = k_blocks + 1
        n_queries = query_c.shape[0]
        grad_3d = grad_out.contiguous().reshape(n_tokens, n_queries, hidden_size)
        dblock = (
            torch.empty((n_tokens, k_blocks, hidden_size), device=block_3d.device, dtype=block_3d.dtype)
            if need_block
            else block_3d
        )
        dpartial = (
            torch.empty((n_tokens, hidden_size), device=partial_2d.device, dtype=partial_2d.dtype)
            if need_partial
            else partial_2d
        )
        beta_r = (
            torch.empty((n_tokens, n_states, n_queries), device=partial_2d.device, dtype=torch.float32)
            if need_query
            else inv_rms
        )
        tile = _res_tile(k_blocks, n_queries)
        if n_tokens > 0 and (need_block or need_partial or need_query):
            _block_attn_res_bwd_x_kernel[(n_tokens,)](
                grad_3d,
                block_3d,
                partial_2d,
                query_c,
                inv_rms,
                weights,
                dblock,
                dpartial,
                beta_r,
                n_tokens,
                hidden_size,
                block_3d.stride(0),
                block_3d.stride(1),
                partial_2d.stride(0),
                1.0 / math.sqrt(hidden_size),
                NEED_BLOCK=need_block,
                NEED_PARTIAL=need_partial,
                SAVE_BETA=need_query,
                **tile,
            )
        dquery = None
        if need_query:
            if n_tokens > 0:
                dq_f32 = beta_r[:, k_blocks, :].transpose(0, 1) @ partial_2d.float()
                for k in range(k_blocks):
                    dq_f32.addmm_(beta_r[:, k, :].transpose(0, 1), block_3d[:, k, :].float())
            else:
                dq_f32 = torch.zeros((n_queries, hidden_size), device=query_c.device, dtype=torch.float32)
            dquery = dq_f32.to(ctx.query_dtype)
        return (
            dblock.view(ctx.block_shape) if need_block else None,
            dpartial.view(ctx.partial_shape) if need_partial else None,
            dquery,
            None,
            None,
        )


@torch.compiler.disable
def block_attention_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    query: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """``[..., Q, H]`` fp32 block/message attention residual, fused in Triton on CUDA."""
    if not (partial_block_states.is_cuda and block_states.is_cuda and query.is_cuda and _FUSED_RESIDUAL_ENABLED):
        return block_attention_residual_eager(block_states, partial_block_states, query, eps)
    if block_states.shape[-2] == 0:
        return _SingleBlockResidual.apply(block_states, partial_block_states, query, eps)
    save_state = torch.is_grad_enabled() and any(t.requires_grad for t in (block_states, partial_block_states, query))
    return _BlockAttentionResidual.apply(block_states, partial_block_states, query, eps, save_state)


@triton.jit(do_not_specialize=["n_tokens"])
def _dual_rms_norm_cat_fwd_kernel(
    h_ptr,
    m_ptr,
    out_ptr,
    inv_rms_h_ptr,
    inv_rms_m_ptr,
    n_tokens,
    width,
    eps,
    H_BLOCK: tl.constexpr,
    SAVE_STATE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= n_tokens:
        return
    sq_h = tl.zeros((H_BLOCK,), dtype=tl.float32)
    sq_m = tl.zeros((H_BLOCK,), dtype=tl.float32)
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        h = tl.load(h_ptr + t * width + cols, mask=in_col, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + t * width + cols, mask=in_col, other=0.0).to(tl.float32)
        sq_h += h * h
        sq_m += m * m
    rh = tl.rsqrt(tl.sum(sq_h, axis=0) / width + eps)
    rm = tl.rsqrt(tl.sum(sq_m, axis=0) / width + eps)
    if SAVE_STATE:
        tl.store(inv_rms_h_ptr + t, rh)
        tl.store(inv_rms_m_ptr + t, rm)
    out_row = t * (2 * width)
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        h = tl.load(h_ptr + t * width + cols, mask=in_col, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + t * width + cols, mask=in_col, other=0.0).to(tl.float32)
        tl.store(out_ptr + out_row + cols, h * rh, mask=in_col)
        tl.store(out_ptr + out_row + width + cols, m * rm, mask=in_col)


@triton.jit(do_not_specialize=["n_tokens"])
def _dual_rms_norm_cat_bwd_kernel(
    dout_ptr,
    h_ptr,
    m_ptr,
    inv_rms_h_ptr,
    inv_rms_m_ptr,
    dh_ptr,
    dm_ptr,
    n_tokens,
    width,
    H_BLOCK: tl.constexpr,
    NEED_H: tl.constexpr,
    NEED_M: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= n_tokens:
        return
    rh = tl.load(inv_rms_h_ptr + t)
    rm = tl.load(inv_rms_m_ptr + t)
    out_row = t * (2 * width)
    dot_h = tl.zeros((H_BLOCK,), dtype=tl.float32)
    dot_m = tl.zeros((H_BLOCK,), dtype=tl.float32)
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        if NEED_H:
            dh_out = tl.load(dout_ptr + out_row + cols, mask=in_col, other=0.0).to(tl.float32)
            h = tl.load(h_ptr + t * width + cols, mask=in_col, other=0.0).to(tl.float32)
            dot_h += dh_out * h
        if NEED_M:
            dm_out = tl.load(dout_ptr + out_row + width + cols, mask=in_col, other=0.0).to(tl.float32)
            m = tl.load(m_ptr + t * width + cols, mask=in_col, other=0.0).to(tl.float32)
            dot_m += dm_out * m
    ch = (rh * rh * rh / width) * tl.sum(dot_h, axis=0)
    cm = (rm * rm * rm / width) * tl.sum(dot_m, axis=0)
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        if NEED_H:
            dh_out = tl.load(dout_ptr + out_row + cols, mask=in_col, other=0.0).to(tl.float32)
            h = tl.load(h_ptr + t * width + cols, mask=in_col, other=0.0).to(tl.float32)
            tl.store(dh_ptr + t * width + cols, rh * dh_out - ch * h, mask=in_col)
        if NEED_M:
            dm_out = tl.load(dout_ptr + out_row + width + cols, mask=in_col, other=0.0).to(tl.float32)
            m = tl.load(m_ptr + t * width + cols, mask=in_col, other=0.0).to(tl.float32)
            tl.store(dm_ptr + t * width + cols, rm * dm_out - cm * m, mask=in_col)


class _DualRMSNormCat(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
        save_state: bool,
    ) -> torch.Tensor:
        h = hidden_states.contiguous()
        m = message.contiguous()
        width = h.shape[-1]
        n_tokens = h.numel() // width
        out = torch.empty((*h.shape[:-1], 2 * width), device=h.device, dtype=out_dtype)
        inv_rms_h = torch.empty(n_tokens, device=h.device, dtype=torch.float32) if save_state else out
        inv_rms_m = torch.empty(n_tokens, device=h.device, dtype=torch.float32) if save_state else out
        if n_tokens > 0:
            _dual_rms_norm_cat_fwd_kernel[(n_tokens,)](
                h,
                m,
                out,
                inv_rms_h,
                inv_rms_m,
                n_tokens,
                width,
                eps,
                H_BLOCK=_NORM_H_BLOCK,
                SAVE_STATE=save_state,
            )
        ctx.save_for_backward(h, m, inv_rms_h, inv_rms_m)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        h, m, inv_rms_h, inv_rms_m = ctx.saved_tensors
        need_h, need_m, _, _, _ = ctx.needs_input_grad
        width = h.shape[-1]
        n_tokens = h.numel() // width
        dh = torch.empty_like(h, memory_format=torch.contiguous_format) if need_h else h
        dm = torch.empty_like(m, memory_format=torch.contiguous_format) if need_m else m
        if n_tokens > 0 and (need_h or need_m):
            _dual_rms_norm_cat_bwd_kernel[(n_tokens,)](
                grad_out.contiguous(),
                h,
                m,
                inv_rms_h,
                inv_rms_m,
                dh,
                dm,
                n_tokens,
                width,
                H_BLOCK=_NORM_H_BLOCK,
                NEED_H=need_h,
                NEED_M=need_m,
            )
        return dh if need_h else None, dm if need_m else None, None, None, None


@torch.compiler.disable
def dual_rms_norm_cat(
    hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """``torch.cat([rms_norm(hidden_states), rms_norm(message)], dim=-1).to(out_dtype)`` in one CUDA kernel."""
    save_state = torch.is_grad_enabled() and (hidden_states.requires_grad or message.requires_grad)
    return _DualRMSNormCat.apply(hidden_states, message, eps, out_dtype, save_state)


@triton.jit(do_not_specialize=["n_elements"])
def _tanh_gate_mix_fwd_kernel(
    h_ptr,
    m_ptr,
    f_ptr,
    g_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    fg = tanh(tl.load(f_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    mg = tanh(tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    tl.store(out_ptr + offs, (1.0 - fg) * h + mg * m, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _tanh_gate_mix_bwd_kernel(
    dout_ptr,
    h_ptr,
    m_ptr,
    f_ptr,
    g_ptr,
    dh_ptr,
    dm_ptr,
    df_ptr,
    dg_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    NEED_H: tl.constexpr,
    NEED_M: tl.constexpr,
    NEED_F: tl.constexpr,
    NEED_G: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    fg = tanh(tl.load(f_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    mg = tanh(tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    if NEED_H:
        tl.store(dh_ptr + offs, dout * (1.0 - fg), mask=mask)
    if NEED_M:
        tl.store(dm_ptr + offs, dout * mg, mask=mask)
    if NEED_F:
        h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(df_ptr + offs, -dout * h * (1.0 - fg * fg), mask=mask)
    if NEED_G:
        m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(dg_ptr + offs, dout * m * (1.0 - mg * mg), mask=mask)


class _TanhGateMix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        forget_logits: torch.Tensor,
        message_logits: torch.Tensor,
    ) -> torch.Tensor:
        h = hidden_states.contiguous()
        m = message.contiguous()
        f = forget_logits.contiguous()
        g = message_logits.contiguous()
        out = torch.empty(h.shape, device=h.device, dtype=torch.float32)
        n_elements = h.numel()
        if n_elements > 0:
            _tanh_gate_mix_fwd_kernel[(triton.cdiv(n_elements, _MIX_BLOCK),)](
                h, m, f, g, out, n_elements, BLOCK=_MIX_BLOCK
            )
        ctx.save_for_backward(h, m, f, g)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        h, m, f, g = ctx.saved_tensors
        need_h, need_m, need_f, need_g = ctx.needs_input_grad
        n_elements = h.numel()
        dh = torch.empty_like(h, memory_format=torch.contiguous_format) if need_h else h
        dm = torch.empty_like(m, memory_format=torch.contiguous_format) if need_m else m
        df = torch.empty_like(f, memory_format=torch.contiguous_format) if need_f else f
        dg = torch.empty_like(g, memory_format=torch.contiguous_format) if need_g else g
        if n_elements > 0 and (need_h or need_m or need_f or need_g):
            _tanh_gate_mix_bwd_kernel[(triton.cdiv(n_elements, _MIX_BLOCK),)](
                grad_out.contiguous(),
                h,
                m,
                f,
                g,
                dh,
                dm,
                df,
                dg,
                n_elements,
                BLOCK=_MIX_BLOCK,
                NEED_H=need_h,
                NEED_M=need_m,
                NEED_F=need_f,
                NEED_G=need_g,
            )
        return (
            dh if need_h else None,
            dm if need_m else None,
            df if need_f else None,
            dg if need_g else None,
        )


@torch.compiler.disable
def tanh_gate_mix(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    forget_logits: torch.Tensor,
    message_logits: torch.Tensor,
) -> torch.Tensor:
    """``(1 - tanh(forget_logits)) * hidden_states + tanh(message_logits) * message`` in fp32 in one CUDA kernel."""
    return _TanhGateMix.apply(hidden_states, message, forget_logits, message_logits)
