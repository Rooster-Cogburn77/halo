"""Bit-exact (0-ULP, no-FMA) fused SM90 Triton rotary embedding for Muse Glimmer's sliding-window RoPE layers.

Ported from opt-gemma's ``gemma4_rope.py``, head-dim generic (Muse runs head_dim 128); the raw SM90 PTX on
int16 views keeps every operation's bf16 rounding identical to eager's ``(x * cos) + (rotate_half(x) * sin)``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

MUSE_GLIMMER_FUSED_ROPE_ENABLED = env_flag("HALO_MUSE_GLIMMER_FUSED_ROPE", True)
_VALID_DIMS = (64, 128, 256, 512)
_sm90_devices: dict[int, bool] = {}


def _is_sm90(device: torch.device) -> bool:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ok = _sm90_devices.get(idx)
    if ok is None:
        ok = _sm90_devices[idx] = torch.cuda.get_device_capability(idx)[0] >= 9
    return ok


@triton.jit
def _bf16_rope_pos(a, b, c, d):
    return tl.inline_asm_elementwise(
        "{\n.reg .b16 %p0, %p1;\nmul.rn.bf16 %p0, $1, $2;\nmul.rn.bf16 %p1, $3, $4;\nadd.rn.bf16 $0, %p0, %p1;\n}",
        "=h,h,h,h,h",
        [a, b, c, d],
        dtype=tl.int16,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _bf16_rope_neg(a, b, c, d):
    return tl.inline_asm_elementwise(
        "{\n.reg .b16 %nx, %p0, %p1;\nxor.b16 %nx, $3, 0x8000;\nmul.rn.bf16 %p0, $1, $2;\nmul.rn.bf16 %p1, %nx, $4;\nadd.rn.bf16 $0, %p0, %p1;\n}",
        "=h,h,h,h,h",
        [a, b, c, d],
        dtype=tl.int16,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _muse_glimmer_rope_kernel(
    X,
    Cos,
    Sin,
    Out,
    sxb,
    sxh,
    sxs,
    scb,
    scs,
    ssb,
    sss,
    sob,
    soh,
    sos,
    H,
    S,
    HALF: tl.constexpr,
    IS_BWD: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // S
    s = pid % S
    d = tl.arange(0, HALF)
    c_base = Cos + b * scb + s * scs
    s_base = Sin + b * ssb + s * sss
    c0 = tl.load(c_base + d)
    c1 = tl.load(c_base + HALF + d)
    sn0 = tl.load(s_base + d)
    sn1 = tl.load(s_base + HALF + d)
    x_bs = X + b * sxb + s * sxs
    o_bs = Out + b * sob + s * sos
    for h in range(H):
        xh = x_bs + h * sxh
        oh = o_bs + h * soh
        x0 = tl.load(xh + d)
        x1 = tl.load(xh + HALF + d)
        if IS_BWD:
            y0 = _bf16_rope_pos(x0, c0, x1, sn1)
            y1 = _bf16_rope_neg(x1, c1, x0, sn0)
        else:
            y0 = _bf16_rope_neg(x0, c0, x1, sn0)
            y1 = _bf16_rope_pos(x1, c1, x0, sn1)
        tl.store(oh + d, y0)
        tl.store(oh + HALF + d, y1)


def _launch_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, unsqueeze_dim: int, is_bwd: bool
) -> torch.Tensor:
    if unsqueeze_dim == 1:
        b, h, s, d = x.shape
        out = torch.empty((b, h, s, d), device=x.device, dtype=x.dtype)
        sxb, sxh, sxs = x.stride(0), x.stride(1), x.stride(2)
        sob, soh, sos = out.stride(0), out.stride(1), out.stride(2)
    else:
        b, s, h, d = x.shape
        out = torch.empty((b, s, h, d), device=x.device, dtype=x.dtype)
        sxb, sxh, sxs = x.stride(0), x.stride(2), x.stride(1)
        sob, soh, sos = out.stride(0), out.stride(2), out.stride(1)
    scb = 0 if cos.shape[0] == 1 else cos.stride(0)
    ssb = 0 if sin.shape[0] == 1 else sin.stride(0)
    _muse_glimmer_rope_kernel[(b * s,)](
        x.view(torch.int16),
        cos.view(torch.int16),
        sin.view(torch.int16),
        out.view(torch.int16),
        sxb,
        sxh,
        sxs,
        scb,
        cos.stride(1),
        ssb,
        sin.stride(1),
        sob,
        soh,
        sos,
        h,
        s,
        HALF=d // 2,
        IS_BWD=is_bwd,
        num_warps=4,
    )
    return out


class _MuseGlimmerFusedRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> torch.Tensor:
        ctx.unsqueeze_dim = unsqueeze_dim
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(cos, sin)
        return _launch_rope(x, cos, sin, unsqueeze_dim=unsqueeze_dim, is_bwd=False)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        cos, sin = ctx.saved_tensors
        dy = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        return _launch_rope(dy, cos, sin, unsqueeze_dim=ctx.unsqueeze_dim, is_bwd=True), None, None, None


def can_use_muse_glimmer_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1) -> bool:
    if not (
        MUSE_GLIMMER_FUSED_ROPE_ENABLED
        and unsqueeze_dim in (1, 2)
        and x.is_cuda
        and cos.is_cuda
        and sin.is_cuda
        and x.dtype == torch.bfloat16
        and cos.dtype == torch.bfloat16
        and sin.dtype == torch.bfloat16
        and _is_sm90(x.device)
        and not cos.requires_grad
        and not sin.requires_grad
        and x.ndim == 4
        and cos.ndim == 3
        and sin.ndim == 3
        and x.shape[-1] in _VALID_DIMS
        and x.stride(-1) == 1
        and cos.stride(-1) == 1
        and sin.stride(-1) == 1
        and cos.shape[0] in (1, x.shape[0])
        and sin.shape[0] in (1, x.shape[0])
    ):
        return False
    seq_dim = 2 if unsqueeze_dim == 1 else 1
    return (
        cos.shape[1] == x.shape[seq_dim]
        and sin.shape[1] == x.shape[seq_dim]
        and cos.shape[2] == x.shape[3]
        and sin.shape[2] == x.shape[3]
    )


def apply_muse_glimmer_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
) -> torch.Tensor:
    return _MuseGlimmerFusedRoPE.apply(x, cos, sin, unsqueeze_dim)
