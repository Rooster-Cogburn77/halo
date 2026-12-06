"""Bit-exact in-place upper-triangle causal mask fill for fp32 attention scores."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

FUSED_CAUSAL_SOFTMAX_ENABLED = env_flag("HALO_GEMMA4_FUSED_CAUSAL_SOFTMAX", True)


@triton.jit
def _fill_upper_tri_kernel(scores, ssm, ssn, seq_len, fill_val, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    start_col = (pid % seq_len) + 1
    if start_col >= seq_len:
        return
    row = scores + pid * ssm
    lane = tl.arange(0, BLOCK_N).to(tl.int64)
    val = tl.full([BLOCK_N], fill_val, dtype=tl.float32)
    for st in range(start_col, seq_len, BLOCK_N):
        offs = st + lane
        tl.store(row + offs * ssn, val, mask=offs < seq_len)


def fill_upper_tri_(scores_f32_2d: torch.Tensor, seq_len: int) -> None:
    """Fill strict upper triangle ``col > (row % seq_len)`` with ``finfo(float32).min`` in place."""
    rows = scores_f32_2d.shape[0]
    if rows == 0 or seq_len <= 1:
        return
    bn = min(1024, max(64, triton.next_power_of_2(seq_len)))
    nw = 8 if bn >= 512 else 4
    _fill_upper_tri_kernel[(rows,)](
        scores_f32_2d,
        scores_f32_2d.stride(0),
        scores_f32_2d.stride(1),
        seq_len,
        torch.finfo(scores_f32_2d.dtype).min,
        BLOCK_N=bn,
        num_warps=nw,
    )
