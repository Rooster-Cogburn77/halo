"""Fused Triton kernels for Inkling 2 / Inkling-2-Mini attention residuals, message gates, L2Clip, and gated o_proj.

CUDA only: avoids materializing the ``[B, T, K + 1, H]`` fp32 residual stack and skips frozen query gradients, while
keeping every linear projection on its own ``nn.Module`` call for PEFT adapters and FSDP2 hooks."""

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
_FUSED_L2_CLIP_ENABLED = env_flag("HALO_INKLING2_FUSED_L2_CLIP", True)
_FUSED_GATED_OPROJ_ENABLED = env_flag("HALO_INKLING2_FUSED_GATED_OPROJ", True)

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
def _block_attn_res_fwd_q1_kernel(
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
    H_BLOCK: tl.constexpr,
    SAVE_STATE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= n_tokens:
        return
    n_idx = tl.arange(0, N_PAD)
    in_n = n_idx < N
    sq = tl.zeros((N_PAD,), dtype=tl.float32)
    dot = tl.zeros((N_PAD,), dtype=tl.float32)
    b_base = block_ptr + t * stride_bt
    p_base = partial_ptr + t * stride_pt
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        q_v = tl.load(query_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
        for k in tl.static_range(K):
            x = tl.load(b_base + k * stride_bk + cols, mask=in_col, other=0.0).to(tl.float32)
            sq = tl.where(n_idx == k, sq + tl.sum(x * x, axis=0), sq)
            dot = tl.where(n_idx == k, dot + tl.sum(x * q_v, axis=0), dot)
        xp = tl.load(p_base + cols, mask=in_col, other=0.0).to(tl.float32)
        sq = tl.where(n_idx == K, sq + tl.sum(xp * xp, axis=0), sq)
        dot = tl.where(n_idx == K, dot + tl.sum(xp * q_v, axis=0), dot)

    r = tl.where(in_n, tl.rsqrt(sq / width + eps), 0.0)
    logits = tl.where(in_n, dot * (r * inv_sqrt_h), -float("inf"))
    max_l = tl.max(logits, axis=0)
    exp_l = tl.where(in_n, tl.exp(logits - max_l), 0.0)
    w = exp_l / tl.sum(exp_l, axis=0)
    wr = w * r
    if SAVE_STATE:
        tl.store(inv_rms_ptr + t * N + n_idx, r, mask=in_n)
        tl.store(weights_ptr + t * N + n_idx, w, mask=in_n)

    out_base = out_ptr + t * width
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        acc = tl.zeros((H_BLOCK,), dtype=tl.float32)
        for k in tl.static_range(K):
            wr_k = tl.sum(tl.where(n_idx == k, wr, 0.0), axis=0)
            x = tl.load(b_base + k * stride_bk + cols, mask=in_col, other=0.0).to(tl.float32)
            acc += wr_k * x
        wr_p = tl.sum(tl.where(n_idx == K, wr, 0.0), axis=0)
        xp = tl.load(p_base + cols, mask=in_col, other=0.0).to(tl.float32)
        acc += wr_p * xp
        tl.store(out_base + cols, acc, mask=in_col)


@triton.jit(do_not_specialize=["n_tokens"])
def _block_attn_res_bwd_q1_kernel(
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
    H_BLOCK: tl.constexpr,
    NEED_BLOCK: tl.constexpr,
    NEED_PARTIAL: tl.constexpr,
    SAVE_BETA: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= n_tokens:
        return
    n_idx = tl.arange(0, N_PAD)
    in_n = n_idx < N
    r = tl.load(inv_rms_ptr + t * N + n_idx, mask=in_n, other=0.0)
    w = tl.load(weights_ptr + t * N + n_idx, mask=in_n, other=0.0)
    dot_gx = tl.zeros((N_PAD,), dtype=tl.float32)
    dot_qx = tl.zeros((N_PAD,), dtype=tl.float32)
    b_base = block_ptr + t * stride_bt
    p_base = partial_ptr + t * stride_pt
    g_base = grad_out_ptr + t * width
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        g_v = tl.load(g_base + cols, mask=in_col, other=0.0).to(tl.float32)
        q_v = tl.load(query_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
        for k in tl.static_range(K):
            x = tl.load(b_base + k * stride_bk + cols, mask=in_col, other=0.0).to(tl.float32)
            dot_gx = tl.where(n_idx == k, dot_gx + tl.sum(x * g_v, axis=0), dot_gx)
            dot_qx = tl.where(n_idx == k, dot_qx + tl.sum(x * q_v, axis=0), dot_qx)
        xp = tl.load(p_base + cols, mask=in_col, other=0.0).to(tl.float32)
        dot_gx = tl.where(n_idx == K, dot_gx + tl.sum(xp * g_v, axis=0), dot_gx)
        dot_qx = tl.where(n_idx == K, dot_qx + tl.sum(xp * q_v, axis=0), dot_qx)

    dw = r * dot_gx
    c = tl.sum(w * dw, axis=0)
    beta = tl.where(in_n, w * (dw - c) * inv_sqrt_h, 0.0)
    if SAVE_BETA:
        tl.store(beta_r_ptr + t * N + n_idx, beta * r, mask=in_n)
    if not NEED_BLOCK and not NEED_PARTIAL:
        return

    norm_coeff = (r * r / width) * (w * dw + beta * (r * dot_qx))
    rw = r * w
    rb = r * beta
    db_base = dblock_ptr + t * (K * width)
    dp_base = dpartial_ptr + t * width
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        g_v = tl.load(g_base + cols, mask=in_col, other=0.0).to(tl.float32)
        q_v = tl.load(query_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
        if NEED_BLOCK:
            for k in tl.static_range(K):
                rw_k = tl.sum(tl.where(n_idx == k, rw, 0.0), axis=0)
                rb_k = tl.sum(tl.where(n_idx == k, rb, 0.0), axis=0)
                nc_k = tl.sum(tl.where(n_idx == k, norm_coeff, 0.0), axis=0)
                x = tl.load(b_base + k * stride_bk + cols, mask=in_col, other=0.0).to(tl.float32)
                tl.store(db_base + k * width + cols, rw_k * g_v + rb_k * q_v - nc_k * x, mask=in_col)
        if NEED_PARTIAL:
            rw_p = tl.sum(tl.where(n_idx == K, rw, 0.0), axis=0)
            rb_p = tl.sum(tl.where(n_idx == K, rb, 0.0), axis=0)
            nc_p = tl.sum(tl.where(n_idx == K, norm_coeff, 0.0), axis=0)
            xp = tl.load(p_base + cols, mask=in_col, other=0.0).to(tl.float32)
            tl.store(dp_base + cols, rw_p * g_v + rb_p * q_v - nc_p * xp, mask=in_col)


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
    sq = tl.zeros((N_PAD,), dtype=tl.float32)
    dot_xq = tl.zeros((N_PAD, Q_PAD), dtype=tl.float32)
    b_base = block_ptr + t * stride_bt
    p_base = partial_ptr + t * stride_pt
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        for k in tl.static_range(K):
            x = tl.load(b_base + k * stride_bk + cols, mask=in_col, other=0.0).to(tl.float32)
            sq = tl.where(n == k, sq + tl.sum(x * x, axis=0), sq)
            for qi in tl.static_range(Q):
                q_row = tl.load(query_ptr + qi * width + cols, mask=in_col, other=0.0).to(tl.float32)
                d_kq = tl.sum(x * q_row, axis=0)
                dot_xq = tl.where((n[:, None] == k) & (q[None, :] == qi), dot_xq + d_kq, dot_xq)
        xp = tl.load(p_base + cols, mask=in_col, other=0.0).to(tl.float32)
        sq = tl.where(n == K, sq + tl.sum(xp * xp, axis=0), sq)
        for qi in tl.static_range(Q):
            q_row = tl.load(query_ptr + qi * width + cols, mask=in_col, other=0.0).to(tl.float32)
            d_pq = tl.sum(xp * q_row, axis=0)
            dot_xq = tl.where((n[:, None] == K) & (q[None, :] == qi), dot_xq + d_pq, dot_xq)

    r = tl.where(in_n, tl.rsqrt(sq / width + eps), 0.0)
    logits = tl.where(in_n[:, None], dot_xq * (r[:, None] * inv_sqrt_h), -float("inf"))
    max_l = tl.max(logits, axis=0)
    exp_l = tl.where(in_n[:, None], tl.exp(logits - max_l[None, :]), 0.0)
    w = tl.where(in_n[:, None] & in_q[None, :], exp_l / tl.sum(exp_l, axis=0)[None, :], 0.0)
    wr = w * r[:, None]

    if SAVE_STATE:
        tl.store(inv_rms_ptr + t * N + n, r, mask=in_n)
        tl.store(weights_ptr + t * (N * Q) + n[:, None] * Q + q[None, :], w, mask=in_n[:, None] & in_q[None, :])

    out_base = out_ptr + t * (Q * width)
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        for qi in tl.static_range(Q):
            wr_q = tl.sum(tl.where(q[None, :] == qi, wr, 0.0), axis=1)
            acc = tl.zeros((H_BLOCK,), dtype=tl.float32)
            for k in tl.static_range(K):
                wr_kq = tl.sum(tl.where(n == k, wr_q, 0.0), axis=0)
                x = tl.load(b_base + k * stride_bk + cols, mask=in_col, other=0.0).to(tl.float32)
                acc += wr_kq * x
            wr_pq = tl.sum(tl.where(n == K, wr_q, 0.0), axis=0)
            xp = tl.load(p_base + cols, mask=in_col, other=0.0).to(tl.float32)
            acc += wr_pq * xp
            tl.store(out_base + qi * width + cols, acc, mask=in_col)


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
    r = tl.load(inv_rms_ptr + t * N + n, mask=in_n, other=0.0)
    w = tl.load(
        weights_ptr + t * (N * Q) + n[:, None] * Q + q[None, :],
        mask=in_n[:, None] & in_q[None, :],
        other=0.0,
    )

    dot_gx = tl.zeros((N_PAD, Q_PAD), dtype=tl.float32)
    dot_qx = tl.zeros((N_PAD, Q_PAD), dtype=tl.float32)
    b_base = block_ptr + t * stride_bt
    p_base = partial_ptr + t * stride_pt
    g_base = grad_out_ptr + t * (Q * width)
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        for k in tl.static_range(K):
            x = tl.load(b_base + k * stride_bk + cols, mask=in_col, other=0.0).to(tl.float32)
            for qi in tl.static_range(Q):
                g_row = tl.load(g_base + qi * width + cols, mask=in_col, other=0.0).to(tl.float32)
                q_row = tl.load(query_ptr + qi * width + cols, mask=in_col, other=0.0).to(tl.float32)
                mask_kq = (n[:, None] == k) & (q[None, :] == qi)
                dot_gx = tl.where(mask_kq, dot_gx + tl.sum(x * g_row, axis=0), dot_gx)
                dot_qx = tl.where(mask_kq, dot_qx + tl.sum(x * q_row, axis=0), dot_qx)
        xp = tl.load(p_base + cols, mask=in_col, other=0.0).to(tl.float32)
        for qi in tl.static_range(Q):
            g_row = tl.load(g_base + qi * width + cols, mask=in_col, other=0.0).to(tl.float32)
            q_row = tl.load(query_ptr + qi * width + cols, mask=in_col, other=0.0).to(tl.float32)
            mask_pq = (n[:, None] == K) & (q[None, :] == qi)
            dot_gx = tl.where(mask_pq, dot_gx + tl.sum(xp * g_row, axis=0), dot_gx)
            dot_qx = tl.where(mask_pq, dot_qx + tl.sum(xp * q_row, axis=0), dot_qx)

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
    db_base = dblock_ptr + t * (K * width)
    dp_base = dpartial_ptr + t * width
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        if NEED_BLOCK:
            for k in tl.static_range(K):
                w_k = tl.sum(tl.where(n[:, None] == k, w, 0.0), axis=0)
                b_k = tl.sum(tl.where(n[:, None] == k, beta, 0.0), axis=0)
                ds_k = tl.zeros((H_BLOCK,), dtype=tl.float32)
                for qi in tl.static_range(Q):
                    w_kq = tl.sum(tl.where(q == qi, w_k, 0.0), axis=0)
                    b_kq = tl.sum(tl.where(q == qi, b_k, 0.0), axis=0)
                    g_row = tl.load(g_base + qi * width + cols, mask=in_col, other=0.0).to(tl.float32)
                    q_row = tl.load(query_ptr + qi * width + cols, mask=in_col, other=0.0).to(tl.float32)
                    ds_k += w_kq * g_row + b_kq * q_row
                r_k = tl.sum(tl.where(n == k, r, 0.0), axis=0)
                nc_k = tl.sum(tl.where(n == k, norm_coeff, 0.0), axis=0)
                x = tl.load(b_base + k * stride_bk + cols, mask=in_col, other=0.0).to(tl.float32)
                tl.store(db_base + k * width + cols, r_k * ds_k - nc_k * x, mask=in_col)
        if NEED_PARTIAL:
            w_p = tl.sum(tl.where(n[:, None] == K, w, 0.0), axis=0)
            b_p = tl.sum(tl.where(n[:, None] == K, beta, 0.0), axis=0)
            ds_p = tl.zeros((H_BLOCK,), dtype=tl.float32)
            for qi in tl.static_range(Q):
                w_pq = tl.sum(tl.where(q == qi, w_p, 0.0), axis=0)
                b_pq = tl.sum(tl.where(q == qi, b_p, 0.0), axis=0)
                g_row = tl.load(g_base + qi * width + cols, mask=in_col, other=0.0).to(tl.float32)
                q_row = tl.load(query_ptr + qi * width + cols, mask=in_col, other=0.0).to(tl.float32)
                ds_p += w_pq * g_row + b_pq * q_row
            r_p = tl.sum(tl.where(n == K, r, 0.0), axis=0)
            nc_p = tl.sum(tl.where(n == K, norm_coeff, 0.0), axis=0)
            xp = tl.load(p_base + cols, mask=in_col, other=0.0).to(tl.float32)
            tl.store(dp_base + cols, r_p * ds_p - nc_p * xp, mask=in_col)


def _res_tile(k_blocks: int, n_queries: int, width: int) -> dict:
    n_states = k_blocks + 1
    n_pad = max(triton.next_power_of_2(n_states), 2)
    if n_queries == 1:
        h_block = 2048 if width > 1024 else max(64, triton.next_power_of_2(width))
        return {"K": k_blocks, "N": n_states, "N_PAD": n_pad, "H_BLOCK": h_block, "num_warps": 8}
    q_pad = max(triton.next_power_of_2(n_queries), 2)
    h_block = 1024 if width > 512 else max(64, triton.next_power_of_2(width))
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
            tile = _res_tile(k_blocks, n_queries, hidden_size)
            kernel = _block_attn_res_fwd_q1_kernel if n_queries == 1 else _block_attn_res_fwd_kernel
            kernel[(n_tokens,)](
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
        tile = _res_tile(k_blocks, n_queries, hidden_size)
        if n_tokens > 0 and (need_block or need_partial or need_query):
            kernel = _block_attn_res_bwd_q1_kernel if n_queries == 1 else _block_attn_res_bwd_x_kernel
            kernel[(n_tokens,)](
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
    if not (
        partial_block_states.is_cuda
        and block_states.is_cuda
        and query.is_cuda
        and _FUSED_RESIDUAL_ENABLED
        and block_states.shape[-2] <= 16
        and query.shape[0] <= 8
    ):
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


@triton.jit(do_not_specialize=["n_bt", "seq_len"])
def _l2_clip_fwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    out_ptr,
    n_bt,
    seq_len,
    n_heads,
    head_dim,
    pos_stride_b,
    pos_stride_t,
    threshold,
    eps,
    alpha,
    inv_n_floor,
    T_BLOCK: tl.constexpr,
    D_PAD: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    ROUND_BF16_BEFORE_LOG: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    ts = pid_t * T_BLOCK + tl.arange(0, T_BLOCK)
    ds = tl.arange(0, D_PAD)
    in_t = ts < n_bt
    in_d = ds < head_dim
    mask = in_t[:, None] & in_d[None, :]
    offs = (ts * n_heads + h)[:, None] * head_dim + ds[None, :]
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        sc = tl.load(scale_ptr + h * head_dim + ds, mask=in_d, other=0.0).to(tl.float32)
        y = x * sc[None, :]
    else:
        y = x
    norm = tl.sqrt(tl.sum(y * y, axis=1))
    clip = tl.minimum(threshold / (norm + eps), 1.0)
    out = y * clip[:, None]
    if HAS_LOG_SCALE:
        if ROUND_BF16_BEFORE_LOG:
            out = out.to(tl.bfloat16).to(tl.float32)
        b_idx = ts // seq_len
        t_idx = ts - b_idx * seq_len
        pos = tl.load(pos_ptr + b_idx * pos_stride_b + t_idx * pos_stride_t, mask=in_t, other=0).to(tl.float32)
        ratio = tl.maximum((pos + 1.0) * inv_n_floor, 1.0)
        tau = 1.0 + alpha * tl.log(ratio)
        out = out * tau[:, None]
    tl.store(out_ptr + offs, out, mask=mask)


@triton.jit(do_not_specialize=["n_bt", "seq_len"])
def _l2_clip_bwd_kernel(
    dout_ptr,
    x_ptr,
    scale_ptr,
    pos_ptr,
    dx_ptr,
    dscale_ptr,
    n_bt,
    seq_len,
    n_heads,
    head_dim,
    pos_stride_b,
    pos_stride_t,
    threshold,
    eps,
    alpha,
    inv_n_floor,
    T_BLOCK: tl.constexpr,
    D_PAD: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    NEED_X: tl.constexpr,
    NEED_SCALE: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    ts = pid_t * T_BLOCK + tl.arange(0, T_BLOCK)
    ds = tl.arange(0, D_PAD)
    in_t = ts < n_bt
    in_d = ds < head_dim
    mask = in_t[:, None] & in_d[None, :]
    offs = (ts * n_heads + h)[:, None] * head_dim + ds[None, :]
    dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        sc = tl.load(scale_ptr + h * head_dim + ds, mask=in_d, other=0.0).to(tl.float32)
        y = x * sc[None, :]
    else:
        y = x
    if HAS_LOG_SCALE:
        b_idx = ts // seq_len
        t_idx = ts - b_idx * seq_len
        pos = tl.load(pos_ptr + b_idx * pos_stride_b + t_idx * pos_stride_t, mask=in_t, other=0).to(tl.float32)
        ratio = tl.maximum((pos + 1.0) * inv_n_floor, 1.0)
        tau = 1.0 + alpha * tl.log(ratio)
        dout = dout * tau[:, None]
    norm = tl.sqrt(tl.sum(y * y, axis=1))
    denom = norm + eps
    clipped = threshold < denom
    s = tl.where(clipped, threshold / denom, 1.0)
    dot = tl.sum(dout * y, axis=1)
    safe_n = tl.where(norm > 0.0, norm, 1.0)
    proj = tl.where(clipped, dot / (safe_n * denom), 0.0)
    dy = s[:, None] * (dout - proj[:, None] * y)
    if NEED_X:
        dx = dy * sc[None, :] if HAS_SCALE else dy
        tl.store(dx_ptr + offs, dx, mask=mask)
    if HAS_SCALE and NEED_SCALE:
        ds_acc = tl.sum(tl.where(mask, dy * x, 0.0), axis=0)
        tl.atomic_add(dscale_ptr + h * head_dim + ds, ds_acc, mask=in_d)


class _L2ClipNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        scale: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        threshold: float,
        eps: float,
        alpha: float,
        n_floor: float,
        round_before_log: bool,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        batch, seq_len, n_heads, head_dim = x_c.shape
        n_bt = batch * seq_len
        has_scale = scale is not None
        has_log = position_ids is not None and alpha != 0.0
        scale_c = scale.contiguous() if has_scale else x_c
        if has_log:
            pos_c = position_ids.contiguous()
            pos_sb = pos_c.stride(0) if pos_c.shape[0] > 1 else 0
            pos_st = pos_c.stride(1)
        else:
            pos_c = x_c
            pos_sb = 0
            pos_st = 0
        out = torch.empty_like(x_c)
        t_block = 8 if head_dim > 32 else 16
        d_pad = max(16, triton.next_power_of_2(head_dim))
        if n_bt > 0:
            _l2_clip_fwd_kernel[(triton.cdiv(n_bt, t_block), n_heads)](
                x_c,
                scale_c,
                pos_c,
                out,
                n_bt,
                seq_len,
                n_heads,
                head_dim,
                pos_sb,
                pos_st,
                threshold,
                eps,
                alpha,
                1.0 / n_floor,
                T_BLOCK=t_block,
                D_PAD=d_pad,
                HAS_SCALE=has_scale,
                HAS_LOG_SCALE=has_log,
                ROUND_BF16_BEFORE_LOG=round_before_log and x_c.dtype == torch.bfloat16,
                num_warps=4,
            )
        ctx.save_for_backward(x_c, scale_c if has_scale else None, pos_c if has_log else None)
        ctx.meta = (seq_len, n_heads, head_dim, pos_sb, pos_st, threshold, eps, alpha, n_floor, has_scale, has_log)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_c, scale_c, pos_c = ctx.saved_tensors
        seq_len, n_heads, head_dim, pos_sb, pos_st, threshold, eps, alpha, n_floor, has_scale, has_log = ctx.meta
        need_x, need_scale = ctx.needs_input_grad[0], ctx.needs_input_grad[1] and has_scale
        n_bt = x_c.shape[0] * seq_len
        dx = torch.empty_like(x_c) if need_x else x_c
        dscale_f32 = torch.zeros((n_heads, head_dim), device=x_c.device, dtype=torch.float32) if need_scale else x_c
        t_block = 8 if head_dim > 32 else 16
        d_pad = max(16, triton.next_power_of_2(head_dim))
        if n_bt > 0 and (need_x or need_scale):
            _l2_clip_bwd_kernel[(triton.cdiv(n_bt, t_block), n_heads)](
                grad_out.contiguous(),
                x_c,
                scale_c if has_scale else x_c,
                pos_c if has_log else x_c,
                dx,
                dscale_f32,
                n_bt,
                seq_len,
                n_heads,
                head_dim,
                pos_sb,
                pos_st,
                threshold,
                eps,
                alpha,
                1.0 / n_floor,
                T_BLOCK=t_block,
                D_PAD=d_pad,
                HAS_SCALE=has_scale,
                HAS_LOG_SCALE=has_log,
                NEED_X=need_x,
                NEED_SCALE=need_scale,
                num_warps=4,
            )
        return (
            dx if need_x else None,
            dscale_f32.to(scale_c.dtype) if need_scale else None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


@torch.compiler.disable
def l2_clip_norm(
    hidden_states: torch.Tensor,
    threshold: float,
    *,
    eps: float = 1e-6,
    scale: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    log_scaling_alpha: float = 0.0,
    log_scaling_n_floor: float = 1.0,
    round_before_log_scale: bool = False,
) -> torch.Tensor:
    """Fused Triton ``L2Clip`` / ``ScaledL2Clip`` / ``LogScaledL2Clip`` on 4D ``[B, T, H, D]`` CUDA tensors."""
    if (
        hidden_states.is_cuda
        and _FUSED_L2_CLIP_ENABLED
        and hidden_states.dim() == 4
        and hidden_states.shape[-1] <= 512
        and (scale is None or (scale.is_cuda and scale.shape == (hidden_states.shape[2], hidden_states.shape[3])))
        and (position_ids is None or (position_ids.is_cuda and position_ids.dim() == 2))
    ):
        return _L2ClipNorm.apply(
            hidden_states,
            scale,
            position_ids,
            float(threshold),
            float(eps),
            float(log_scaling_alpha),
            float(log_scaling_n_floor),
            round_before_log_scale,
        )
    input_dtype = hidden_states.dtype
    y = hidden_states.float()
    if scale is not None:
        y = y * scale.float()
    norm = torch.linalg.vector_norm(y, dim=-1, keepdim=True)
    out = (y * (threshold / (norm + eps)).clamp(max=1.0)).to(input_dtype)
    if position_ids is not None and log_scaling_alpha != 0.0:
        tau = 1.0 + log_scaling_alpha * torch.log(((position_ids + 1).float() / log_scaling_n_floor).clamp(min=1.0))
        out = (out.float() * tau[..., None, None]).to(input_dtype)
    return out


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_gate_mul_fwd_kernel(a_ptr, g_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.sigmoid(tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    tl.store(out_ptr + offs, a * g, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_gate_mul_bwd_kernel(
    dout_ptr,
    a_ptr,
    g_ptr,
    da_ptr,
    dg_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    NEED_A: tl.constexpr,
    NEED_G: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.sigmoid(tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    if NEED_A:
        tl.store(da_ptr + offs, dout * g, mask=mask)
    if NEED_G:
        a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(dg_ptr + offs, dout * a * g * (1.0 - g), mask=mask)


class _SigmoidGateMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
        a = attn_output.contiguous()
        g = gate_logits.contiguous()
        out = torch.empty_like(a)
        n = a.numel()
        if n > 0:
            _sigmoid_gate_mul_fwd_kernel[(triton.cdiv(n, _MIX_BLOCK),)](a, g, out, n, BLOCK=_MIX_BLOCK)
        ctx.save_for_backward(a, g)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        a, g = ctx.saved_tensors
        need_a, need_g = ctx.needs_input_grad
        n = a.numel()
        da = torch.empty_like(a) if need_a else a
        dg = torch.empty_like(g) if need_g else g
        if n > 0 and (need_a or need_g):
            _sigmoid_gate_mul_bwd_kernel[(triton.cdiv(n, _MIX_BLOCK),)](
                grad_out.contiguous(), a, g, da, dg, n, BLOCK=_MIX_BLOCK, NEED_A=need_a, NEED_G=need_g
            )
        return da if need_a else None, dg if need_g else None


@torch.compiler.disable
def sigmoid_gate_mul(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """``(attn_output.float() * torch.sigmoid(gate_logits.float())).to(attn_output.dtype)`` in one CUDA kernel."""
    if attn_output.is_cuda and gate_logits.is_cuda and _FUSED_GATED_OPROJ_ENABLED:
        return _SigmoidGateMul.apply(attn_output, gate_logits)
    return (attn_output.float() * torch.sigmoid(gate_logits.float())).to(attn_output.dtype)
