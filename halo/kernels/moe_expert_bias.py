"""Fused expert-bias kernels for grouped-GEMM GptOss MoE: packed ``[gate | up]`` bias + clamped SwiGLU,
autograd-safe in-place ``down_proj`` bias add, and deterministic ``offs``-segmented fp32 bias-gradient reduction
without materializing ``[N_routed, D]`` bias copies or ``[E, N_routed]`` one-hot matrices."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled, gptoss_glu_eager
from halo.kernels.moe_permute import _BLOCK_H, MoEWeightedUnpermute, build_inv_map, padded_gather_reduce

# ``HALO_GPTOSS_FUSED_MOE=0`` restores the legacy 3-GEMM split + MoEExpertBiasGather path on EPGptOssMoELayer.
_GPTOSS_FUSED_MOE_ENABLED = env_flag("HALO_GPTOSS_FUSED_MOE", True)

_REDUCE_BLOCK_D = 512
_REDUCE_NUM_WARPS = 4


def gptoss_fused_moe_enabled() -> bool:
    return _GPTOSS_FUSED_MOE_ENABLED


def _bias_glu_launch(n_rows: int, width: int) -> tuple[tuple[int, int], dict]:
    """Keyed on width alone so the EP warmup compiles the exact binary every dispatch size runs."""
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {"BLOCK_M": block_m, "ROWS": rows}


def _reduce_split_r(n_rows: int, num_experts: int) -> int:
    avg = n_rows // max(num_experts, 1)
    return 32 if avg >= 512 else (8 if avg >= 128 else 1)


@triton.jit(do_not_specialize=["n_rows", "split_r"])
def _reduce_expert_bias_grad_kernel(
    grad_ptr, offs_ptr, partials_ptr, n_rows, width, stride_row, split_r, BLOCK_D: tl.constexpr
):
    """Deterministic 1D 4-row-unrolled split-R fp32 sum; zero barriers, zero partials memset."""
    e, s = tl.program_id(0), tl.program_id(1)
    cols = tl.program_id(2) * BLOCK_D + tl.arange(0, BLOCK_D)
    col_mask = cols < width
    start = tl.load(offs_ptr + (e - 1), mask=e > 0, other=0)
    end = tl.load(offs_ptr + e)
    n_rows64 = tl.full((), n_rows, tl.int64)
    start64 = tl.minimum(start.to(tl.int64), n_rows64)
    end64 = tl.minimum(end.to(tl.int64), n_rows64)
    n_e = tl.maximum((end64 - start64).to(tl.int32), 0)
    chunk = tl.cdiv(n_e, split_r)
    p_start = start64 + s.to(tl.int64) * chunk.to(tl.int64)
    p_end = tl.minimum(p_start + chunk.to(tl.int64), end64)
    n_slice = tl.maximum((p_end - p_start).to(tl.int32), 0)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    n_full = (n_slice // 4) * 4
    for r in range(0, n_full, 4):
        b = p_start + r
        v0 = tl.load(grad_ptr + b * stride_row + cols, mask=col_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        v1 = tl.load(
            grad_ptr + (b + 1) * stride_row + cols, mask=col_mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        v2 = tl.load(
            grad_ptr + (b + 2) * stride_row + cols, mask=col_mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        v3 = tl.load(
            grad_ptr + (b + 3) * stride_row + cols, mask=col_mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        acc += (v0 + v1) + (v2 + v3)
    for r in range(n_full, n_slice):
        acc += tl.load(
            grad_ptr + (p_start + r) * stride_row + cols, mask=col_mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
    tl.store(partials_ptr + (e.to(tl.int64) * split_r + s.to(tl.int64)) * width + cols, acc, mask=col_mask)


def reduce_expert_bias_grad(
    grad_out: torch.Tensor,
    offs: torch.Tensor,
    num_experts: int,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Sum ``grad_out`` rows per expert using cumulative ``int32`` group-end ``offs`` (length ``num_experts``)."""
    dtype = grad_out.dtype if out_dtype is None else out_dtype
    if grad_out.stride(-1) != 1:
        grad_out = grad_out.contiguous()
    grad2d = grad_out.reshape(-1, grad_out.shape[-1])
    n_rows, width = grad2d.shape
    if n_rows == 0:
        return torch.zeros((num_experts, width), device=grad2d.device, dtype=dtype)
    offs_i32 = offs.to(device=grad2d.device, dtype=torch.int32).contiguous()
    if not grad2d.is_cuda:
        out_fp32 = torch.zeros((num_experts, width), device=grad2d.device, dtype=torch.float32)
        prev = 0
        for e in range(num_experts):
            end = min(int(offs_i32[e].item()), n_rows)
            if end > prev:
                out_fp32[e] = grad2d[prev:end].float().sum(dim=0)
            prev = max(prev, end)
        return out_fp32.to(dtype)

    split_r = _reduce_split_r(n_rows, num_experts)
    partials = torch.empty((num_experts, split_r, width), device=grad2d.device, dtype=torch.float32)
    grid = (num_experts, split_r, triton.cdiv(width, _REDUCE_BLOCK_D))
    _reduce_expert_bias_grad_kernel[grid](
        grad2d,
        offs_i32,
        partials,
        n_rows,
        width,
        grad2d.stride(0),
        split_r,
        BLOCK_D=_REDUCE_BLOCK_D,
        num_warps=_REDUCE_NUM_WARPS,
    )
    return partials.squeeze(1).to(dtype) if split_r == 1 else partials.sum(dim=1).to(dtype)


@triton.jit(do_not_specialize=["n_rows"])
def _packed_gptoss_glu_bias_fwd_kernel(
    gate_up_ptr,
    bias_ptr,
    eids_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gu,
    stride_b,
    alpha,
    limit,
    ROUND_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        row_valid = row < n_rows
        mask = col_mask & row_valid
        e = tl.load(eids_ptr + row, mask=row_valid, other=0).to(tl.int64)
        gate = tl.load(gate_up_ptr + row * stride_gu + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(gate_up_ptr + row * stride_gu + width + cols, mask=mask, other=0.0).to(tl.float32)
        gb = tl.load(bias_ptr + e * stride_b + cols, mask=mask, other=0.0).to(tl.float32)
        ub = tl.load(bias_ptr + e * stride_b + width + cols, mask=mask, other=0.0).to(tl.float32)
        gate = gate + gb
        up = up + ub
        if ROUND_BIAS:
            gate = gate.to(gate_up_ptr.dtype.element_ty).to(tl.float32)
            up = up.to(gate_up_ptr.dtype.element_ty).to(tl.float32)
        up_g = tl.minimum(tl.maximum(up, -limit), limit) + 1.0
        gate_a = tl.minimum(gate, limit)
        s = tl.sigmoid(gate_a * alpha)
        out = (gate_a * s) * up_g
        tl.store(out_ptr + row * width + cols, out, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _packed_gptoss_glu_bias_bwd_kernel(
    gate_up_ptr,
    bias_ptr,
    eids_ptr,
    dout_ptr,
    d_gate_up_ptr,
    n_rows,
    width,
    stride_gu,
    stride_b,
    stride_dgu,
    alpha,
    limit,
    ROUND_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        row_valid = row < n_rows
        mask = col_mask & row_valid
        e = tl.load(eids_ptr + row, mask=row_valid, other=0).to(tl.int64)
        gate = tl.load(gate_up_ptr + row * stride_gu + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(gate_up_ptr + row * stride_gu + width + cols, mask=mask, other=0.0).to(tl.float32)
        gb = tl.load(bias_ptr + e * stride_b + cols, mask=mask, other=0.0).to(tl.float32)
        ub = tl.load(bias_ptr + e * stride_b + width + cols, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        gate = gate + gb
        up = up + ub
        if ROUND_BIAS:
            gate = gate.to(gate_up_ptr.dtype.element_ty).to(tl.float32)
            up = up.to(gate_up_ptr.dtype.element_ty).to(tl.float32)
        up_g = tl.minimum(tl.maximum(up, -limit), limit) + 1.0
        gate_a = tl.minimum(gate, limit)
        s = tl.sigmoid(gate_a * alpha)
        activated = gate_a * s
        dglu = s + gate_a * alpha * s * (1.0 - s)
        # Boundary points stay inside the clamp pass-through interval, matching torch.clamp and fused_glu.py.
        up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
        gate_in = tl.where(gate <= limit, 1.0, 0.0)
        dgate = dout * up_g * dglu * gate_in
        dup = dout * activated * up_in
        tl.store(d_gate_up_ptr + row * stride_dgu + cols, dgate, mask=mask)
        tl.store(d_gate_up_ptr + row * stride_dgu + width + cols, dup, mask=mask)


class _FusedPackedGptOssGLUBias(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        bias: torch.Tensor,
        eids: torch.Tensor,
        offs: torch.Tensor,
        alpha: float,
        limit: float,
    ) -> torch.Tensor:
        if gate_up.stride(-1) != 1:
            gate_up = gate_up.contiguous()
        rows2d = gate_up.reshape(-1, gate_up.shape[-1])
        bias_c = bias.contiguous()
        eids_c = eids.contiguous()
        offs_i32 = offs.to(device=rows2d.device, dtype=torch.int32).contiguous()
        n_rows, two_m = rows2d.shape
        width = two_m // 2
        ctx.save_for_backward(rows2d, bias_c, eids_c, offs_i32)
        ctx.alpha = float(alpha)
        ctx.limit = float(limit)
        ctx.shape = gate_up.shape
        ctx.round_bias = bias_c.dtype == rows2d.dtype
        out = torch.empty((n_rows, width), device=rows2d.device, dtype=rows2d.dtype)
        if n_rows > 0:
            grid, tile = _bias_glu_launch(n_rows, width)
            _packed_gptoss_glu_bias_fwd_kernel[grid](
                rows2d,
                bias_c,
                eids_c,
                out,
                n_rows,
                width,
                rows2d.stride(0),
                bias_c.stride(0),
                ctx.alpha,
                ctx.limit,
                ROUND_BIAS=ctx.round_bias,
                **tile,
            )
        return out.view(*gate_up.shape[:-1], width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        rows2d, bias_c, eids_c, offs_i32 = ctx.saved_tensors
        n_rows, two_m = rows2d.shape
        width = two_m // 2
        need_gu = ctx.needs_input_grad[0]
        need_b = ctx.needs_input_grad[1]
        if not (need_gu or need_b):
            return None, None, None, None, None, None
        d_gate_up = torch.empty((n_rows, two_m), device=rows2d.device, dtype=rows2d.dtype)
        if n_rows > 0:
            dout = grad_out.contiguous().view(n_rows, width)
            grid, tile = _bias_glu_launch(n_rows, width)
            _packed_gptoss_glu_bias_bwd_kernel[grid](
                rows2d,
                bias_c,
                eids_c,
                dout,
                d_gate_up,
                n_rows,
                width,
                rows2d.stride(0),
                bias_c.stride(0),
                d_gate_up.stride(0),
                ctx.alpha,
                ctx.limit,
                ROUND_BIAS=ctx.round_bias,
                **tile,
            )
        d_bias = (
            reduce_expert_bias_grad(d_gate_up, offs_i32, bias_c.shape[0], out_dtype=bias_c.dtype) if need_b else None
        )
        return d_gate_up.view(ctx.shape) if need_gu else None, d_bias, None, None, None, None


def fused_packed_gptoss_glu_bias(
    gate_up: torch.Tensor,
    bias: torch.Tensor | None,
    eids: torch.Tensor,
    offs: torch.Tensor,
    alpha: float,
    limit: float,
) -> torch.Tensor:
    """Packed ``[gate | up]`` + per-expert ``bias[eids]`` + GptOss clamped SwiGLU without intermediate bias copies."""
    if bias is None:
        return GluCombine.gptoss(alpha, limit).packed(gate_up)
    if gate_up.is_cuda and fused_glu_enabled():
        return _FusedPackedGptOssGLUBias.apply(gate_up, bias, eids, offs, float(alpha), float(limit))
    biased = gate_up + bias.index_select(0, eids)
    gate, up = biased.chunk(2, dim=-1)
    return gptoss_glu_eager(gate, up, float(alpha), float(limit)).to(gate_up.dtype)


@triton.jit(do_not_specialize=["n_rows"])
def _add_expert_bias_inplace_kernel(
    x_ptr,
    bias_ptr,
    eids_ptr,
    n_rows,
    width,
    stride_x,
    stride_b,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        row_valid = row < n_rows
        mask = col_mask & row_valid
        e = tl.load(eids_ptr + row, mask=row_valid, other=0).to(tl.int64)
        val = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(bias_ptr + e * stride_b + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(x_ptr + row * stride_x + cols, val + b, mask=mask)


class _InplaceExpertBiasAdd(torch.autograd.Function):
    """In-place ``x += bias[eids]`` with ``ctx.mark_dirty(x)`` and deterministic ``offs``-segmented ``d_bias``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, bias: torch.Tensor, eids: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        offs_i32 = offs.to(device=x.device, dtype=torch.int32).contiguous()
        ctx.save_for_backward(offs_i32)
        ctx.num_experts = bias.shape[0]
        ctx.bias_dtype = bias.dtype
        n_rows, width = x.shape
        if n_rows > 0:
            if x.is_cuda:
                bias_c = bias.contiguous()
                eids_c = eids.contiguous()
                grid, tile = _bias_glu_launch(n_rows, width)
                _add_expert_bias_inplace_kernel[grid](
                    x,
                    bias_c,
                    eids_c,
                    n_rows,
                    width,
                    x.stride(0),
                    bias_c.stride(0),
                    **tile,
                )
            else:
                x.add_(bias.index_select(0, eids).to(x.dtype))
        ctx.mark_dirty(x)
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (offs_i32,) = ctx.saved_tensors
        d_bias = (
            reduce_expert_bias_grad(grad_out, offs_i32, ctx.num_experts, out_dtype=ctx.bias_dtype)
            if ctx.needs_input_grad[1]
            else None
        )
        return grad_out if ctx.needs_input_grad[0] else None, d_bias, None, None


def add_expert_bias_inplace(
    x: torch.Tensor,
    bias: torch.Tensor | None,
    eids: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """Add per-expert ``bias[eids]`` into ``x`` in place (0-byte forward alloc on non-leaf contiguous ``grouped_mm``
    outputs), with a custom autograd Function calling ``ctx.mark_dirty(x)``."""
    if bias is None:
        return x
    if (x.is_leaf and x.requires_grad) or (x._base is not None and x.requires_grad) or not x.is_contiguous():
        x = x.clone().contiguous()
    return _InplaceExpertBiasAdd.apply(x, bias, eids, offs)


@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_bias_kernel(
    src_ptr,
    bias_ptr,
    eids_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    bias_stride,
    ROUND_BIAS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k).to(tl.int64)
        valid = src_row < n_src
        mask = col_mask & valid
        vals = tl.load(src_ptr + src_row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
        e = tl.load(eids_ptr + src_row, mask=valid, other=0).to(tl.int64)
        b = tl.load(bias_ptr + e * bias_stride + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
        biased = vals + b
        if ROUND_BIAS:
            biased = biased.to(src_ptr.dtype.element_ty).to(tl.float32)
        acc += biased * w
    tl.store(out_ptr + row * hidden + cols, acc, mask=col_mask)


@triton.jit(do_not_specialize=["grad_out_stride", "weight_grad"])
def _weighted_unpermute_bias_bwd_kernel(
    grad_out_ptr,
    expert_out_ptr,
    bias_ptr,
    eids_ptr,
    weight_ptr,
    token_idx_ptr,
    grad_expert_ptr,
    grad_weight_ptr,
    hidden,
    grad_out_stride,
    bias_stride,
    weight_grad,
    ROUND_BIAS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(token_idx_ptr + row).to(tl.int64)
    weight = tl.load(weight_ptr + row).to(tl.float32)
    e = tl.load(eids_ptr + row).to(tl.int64)
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask)
        if weight_grad:
            y = tl.load(expert_out_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
            b = tl.load(bias_ptr + e * bias_stride + cols, mask=mask, other=0.0).to(tl.float32)
            biased = y + b
            if ROUND_BIAS:
                biased = biased.to(expert_out_ptr.dtype.element_ty).to(tl.float32)
            dot += grad * biased
    if weight_grad:
        tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


class _MoEWeightedUnpermuteWithBias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, expert_out, bias, weights, sorted_token_idx, inv_map, eids, offs):
        expert_out, bias_c, weights_c = expert_out.contiguous(), bias.contiguous(), weights.contiguous()
        sorted_tok_c, inv_map_c, eids_c = sorted_token_idx.contiguous(), inv_map.contiguous(), eids.contiguous()
        offs_i32 = offs.to(device=expert_out.device, dtype=torch.int32).contiguous()
        ctx.weight_grad = ctx.needs_input_grad[2]
        ctx.num_experts = bias_c.shape[0]
        ctx.bias_dtype = bias_c.dtype
        ctx.round_bias = bias_c.dtype == expert_out.dtype
        ctx.save_for_backward(
            expert_out if ctx.weight_grad else None, bias_c, weights_c, sorted_tok_c, eids_c, offs_i32
        )
        if not expert_out.is_cuda:
            biased = expert_out + bias_c.index_select(0, eids_c)
            return padded_gather_reduce(biased, inv_map_c, weights_c).to(expert_out.dtype)
        n_out, top_k = inv_map_c.shape
        hidden = expert_out.shape[-1]
        out = torch.empty((n_out, hidden), device=expert_out.device, dtype=expert_out.dtype)
        if n_out > 0:
            _gather_reduce_bias_kernel[(n_out, triton.cdiv(hidden, _BLOCK_H))](
                expert_out,
                bias_c,
                eids_c,
                weights_c,
                inv_map_c,
                out,
                expert_out.shape[0],
                hidden,
                bias_c.stride(0),
                ROUND_BIAS=ctx.round_bias,
                TOP_K=top_k,
                BLOCK_H=_BLOCK_H,
            )
        return out

    @staticmethod
    def backward(ctx, grad_out):
        expert_out, bias_c, weights_c, sorted_tok_c, eids_c, offs_i32 = ctx.saved_tensors
        need_x, need_b, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        if not (need_x or need_b or need_w):
            return None, None, None, None, None, None, None
        if not grad_out.is_cuda:
            gathered = grad_out.index_select(0, sorted_tok_c)
            grad_expert = gathered * weights_c.unsqueeze(-1).to(gathered.dtype)
            grad_bias = (
                reduce_expert_bias_grad(grad_expert, offs_i32, ctx.num_experts, out_dtype=ctx.bias_dtype)
                if need_b
                else None
            )
            if not need_w:
                return grad_expert if need_x else None, grad_bias, None, None, None, None, None
            acc = torch.promote_types(expert_out.dtype, torch.float32)
            biased = (expert_out + bias_c.index_select(0, eids_c)).to(acc)
            grad_w = (gathered.to(acc) * biased).sum(-1)
            return grad_expert if need_x else None, grad_bias, grad_w.to(weights_c.dtype), None, None, None, None
        n_sorted, hidden = sorted_tok_c.shape[0], grad_out.shape[-1]
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if need_w else 0, device=grad_out.device, dtype=torch.float32)
        if n_sorted > 0:
            _weighted_unpermute_bias_bwd_kernel[(n_sorted,)](
                grad_out,
                expert_out if need_w else grad_expert,
                bias_c,
                eids_c,
                weights_c,
                sorted_tok_c,
                grad_expert,
                grad_weights,
                hidden,
                grad_out.stride(0),
                bias_c.stride(0),
                int(need_w),
                ROUND_BIAS=ctx.round_bias,
                BLOCK_H=_BLOCK_H,
            )
        grad_bias = (
            reduce_expert_bias_grad(grad_expert, offs_i32, ctx.num_experts, out_dtype=ctx.bias_dtype)
            if need_b
            else None
        )
        return (
            grad_expert if need_x else None,
            grad_bias,
            grad_weights.to(weights_c.dtype) if need_w else None,
            None,
            None,
            None,
            None,
        )


def fused_unpermute_with_expert_bias(expert_out, bias, weights, sorted_token_idx, inv_map, eids, offs):
    """Fused ``sum_k w[j] * (expert_out[j] + bias[eids[j]])`` unpermute with exact bias-inclusive router ``grad_w``."""
    if bias is None:
        return MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map)
    return _MoEWeightedUnpermuteWithBias.apply(expert_out, bias, weights, sorted_token_idx, inv_map, eids, offs)


def warm_fused_unpermute_bias(
    hidden: int,
    top_k: int,
    num_experts: int,
    device: torch.device,
    dtype: torch.dtype,
    bias_dtype: torch.dtype,
    num_tokens: int = 16,
) -> None:
    """Warm fused bias-unpermute fwd+bwd kernels with zeros (zero RNG draw) before the first DeepEP dispatch."""
    sorted_tok = torch.arange(num_tokens, device=device).repeat_interleave(top_k)
    inv_map = build_inv_map(sorted_tok, num_tokens, top_k)
    n_sorted = sorted_tok.numel()
    eids = (torch.arange(n_sorted, device=device) % num_experts).sort().values
    offs = torch.bincount(eids, minlength=num_experts).cumsum(0, dtype=torch.int32)
    x = torch.zeros((n_sorted, hidden), device=device, dtype=dtype, requires_grad=True)
    b = torch.zeros((num_experts, hidden), device=device, dtype=bias_dtype, requires_grad=True)
    w = torch.zeros((n_sorted,), device=device, dtype=dtype, requires_grad=True)
    torch.autograd.grad(fused_unpermute_with_expert_bias(x, b, w, sorted_tok, inv_map, eids, offs).sum(), (x, b, w))
