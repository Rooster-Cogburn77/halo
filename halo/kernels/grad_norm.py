"""Fused multi-tensor Triton squared-L2 norm and optional in-place reciprocal gradient divide.

Replaces hundreds of ATen multi_tensor_apply launches and fuses expert grad div_ with norm accumulation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import torch
import triton
import triton.language as tl

from halo.env import env_flag

FUSED_GRAD_NORM_ENABLED = env_flag("HALO_FUSED_GRAD_NORM", True)
_MAX_TENSORS_PER_LAUNCH = 1024
_BLOCK_SIZE = 2048
_BLOCKS_PER_PROGRAM = 64
_ROW_NUMEL = tl.constexpr(1)
_ROW_OFF = tl.constexpr(2)
_ELIGIBLE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_PINNED_RING_SLOTS = 16
_pinned_index_rings: dict[int, list[tuple[torch.Tensor, torch.cuda.Event]]] = {}
_pinned_ring_pos: dict[int, int] = {}


def _stage_index_to_device(rows: list[list[int]], device: torch.device) -> torch.Tensor:
    if device.type != "cuda":
        return torch.tensor(rows, dtype=torch.int64).pin_memory().to(device, non_blocking=True)
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ring = _pinned_index_rings.get(idx)
    if ring is None:
        ring = [
            (torch.empty((3, _MAX_TENSORS_PER_LAUNCH), dtype=torch.int64, pin_memory=True), torch.cuda.Event())
            for _ in range(_PINNED_RING_SLOTS)
        ]
        _pinned_index_rings[idx] = ring
        _pinned_ring_pos[idx] = 0
    pos = _pinned_ring_pos[idx]
    _pinned_ring_pos[idx] = (pos + 1) % _PINNED_RING_SLOTS
    buf, ev = ring[pos]
    ev.synchronize()
    view = buf[:, : len(rows[0])]
    view.copy_(torch.tensor(rows, dtype=torch.int64))
    out = view.to(device, non_blocking=True)
    ev.record(torch.cuda.current_stream(device))
    return out


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit(do_not_specialize=["num_tensors"])
def _multi_tensor_l2norm_sq_kernel(
    base_ptr,
    index_table,
    partials_ptr,
    num_tensors,
    inv_divisor,
    divisor,
    DIV_INPLACE: tl.constexpr,
    DIV_IS_POW2: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tensor = tl.zeros((), dtype=tl.int64)
    nt = num_tensors.to(tl.int64)
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), nt - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    first_prog = tl.load(index_table + tensor)
    n_elements = tl.load(index_table + _ROW_NUMEL * nt + tensor)
    elem_off = tl.load(index_table + _ROW_OFF * nt + tensor)
    first_block = (pid - first_prog) * BLOCKS_PER_PROGRAM
    end_block = tl.minimum(first_block + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))
    lane = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for block in range(first_block, end_block):
        offs = block * BLOCK_SIZE + lane
        mask = offs < n_elements
        ptrs = base_ptr + elem_off + offs
        x = tl.load(ptrs, mask=mask, other=0.0)
        if DIV_INPLACE:
            xf_in = x.to(tl.float32)
            if DIV_IS_POW2:  # noqa: SIM108
                x_s = (xf_in * inv_divisor).to(x.dtype)
            else:
                x_s = (xf_in / divisor).to(x.dtype)
            tl.store(ptrs, x_s, mask=mask)
            xf = x_s.to(tl.float32)
        else:
            xf = x.to(tl.float32)
        acc += xf * xf
    tl.store(partials_ptr + pid, tl.sum(acc, axis=0))


def _launch_chunk(
    tensors: Sequence[torch.Tensor], inv_divisor: float, divisor: float, *, div_inplace: bool, div_is_pow2: bool
) -> torch.Tensor:
    base = tensors[0]
    base_ptr, elem_size, per_prog = base.data_ptr(), base.element_size(), _BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    first_progs, numels, offsets, num_progs = [], [], [], 0
    for t in tensors:
        n = t.numel()
        first_progs.append(num_progs)
        numels.append(n)
        offsets.append((t.data_ptr() - base_ptr) // elem_size)
        num_progs += (n + per_prog - 1) // per_prog
    index = _stage_index_to_device([first_progs, numels, offsets], base.device)
    partials = torch.empty((num_progs,), device=base.device, dtype=torch.float32)
    table_size = 1 << (len(tensors) - 1).bit_length()
    _multi_tensor_l2norm_sq_kernel[(num_progs,)](
        base,
        index,
        partials,
        len(tensors),
        float(inv_divisor),
        float(divisor),
        DIV_INPLACE=div_inplace,
        DIV_IS_POW2=div_is_pow2,
        TABLE_SIZE=table_size,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=_BLOCK_SIZE,
        num_warps=8,
    )
    return partials.sum(dtype=torch.float32)


def _run_norm_sq(shards: Sequence[torch.Tensor], *, device, divisor: float | None = None) -> torch.Tensor:
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)
    if not FUSED_GRAD_NORM_ENABLED:
        if divisor is not None:
            for t in shards:
                t.div_(divisor)
        return (
            torch.linalg.vector_norm(torch.stack(torch._foreach_norm(list(shards), dtype=torch.float32)))
            .pow(2)
            .to(device)
        )
    div_inplace = divisor is not None
    div_val = float(divisor) if div_inplace else 1.0
    inv_div = 1.0 / div_val if div_inplace else 1.0
    div_int = int(div_val) if div_inplace and div_val > 0.0 and div_val.is_integer() else 0
    div_is_pow2 = div_int > 0 and (div_int & (div_int - 1)) == 0
    groups: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = defaultdict(list)
    fallback: list[torch.Tensor] = []
    for t in shards:
        if t.numel() == 0:
            continue
        if t.is_cuda and t.is_contiguous() and t.dtype in _ELIGIBLE_DTYPES and t.data_ptr() % t.element_size() == 0:
            groups[(t.device, t.dtype)].append(t)
        else:
            fallback.append(t)
    total: torch.Tensor | None = None
    for tensors in groups.values():
        for start in range(0, len(tensors), _MAX_TENSORS_PER_LAUNCH):
            part = _launch_chunk(
                tensors[start : start + _MAX_TENSORS_PER_LAUNCH],
                inv_div,
                div_val,
                div_inplace=div_inplace,
                div_is_pow2=div_is_pow2,
            ).to(device)
            total = part if total is None else total + part
    if fallback:
        if div_inplace:
            for t in fallback:
                t.div_(divisor)
        fb = (
            torch.linalg.vector_norm(torch.stack(torch._foreach_norm(fallback, dtype=torch.float32))).pow(2).to(device)
        )
        total = fb if total is None else total + fb
    return torch.zeros((), device=device, dtype=torch.float32) if total is None else total


def fused_l2_norm_sq(shards: Sequence[torch.Tensor], *, device) -> torch.Tensor:
    """Sum of squared fp32 L2 norms across ``shards`` via 1 Triton launch per <=1024 contiguous CUDA tensors."""
    return _run_norm_sq(shards, device=device)


def fused_div_and_l2_norm_sq_(shards: Sequence[torch.Tensor], divisor: float, *, device) -> torch.Tensor:
    """Divide each shard in-place by ``divisor`` (reciprocal multiply) and return fp32 squared L2 norm."""
    return _run_norm_sq(shards, device=device, divisor=divisor)
