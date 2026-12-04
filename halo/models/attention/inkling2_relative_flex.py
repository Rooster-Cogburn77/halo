"""The ``inkling2_relative_flex`` attention: Inkling 2's attention layers on compiled FlexAttention, the relative
logits read per score at their compact ``[batch, heads, q_len, rel_extent]`` size, the sinks applied from the softmax
normalizer, and causality, the sliding window, padding and packed documents in one block mask per row and forward. A
KV-cache decode step runs the eager attention."""

from __future__ import annotations

import importlib
import logging
import os
from typing import NamedTuple

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, create_block_mask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag

logger = logging.getLogger(__name__)
_BATCHED_FLEX_ENABLED = env_flag("HALO_INKLING2_BATCHED_FLEX", True)
_SPLIT_FA3_ENABLED = env_flag("HALO_INKLING2_SPLIT_FA3", True)

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and they are freed
# with the forward.
_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_block_masks"
_SPLIT_FAR_PLAN_ATTR = "_inkling2_relative_flex_split_far_plan"

# Inkling-2-Mini's are transformers' copies of Inkling 2's, classes of their own.
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)

# Backward tiles of the 16-bit head_dim-128 kernels: the defaults, with a score_mod reading a captured tensor, exceed
# SM100's 227 KiB of shared memory per block. fp32 inputs keep the defaults, whose fp32 accumulation these tiles drop.
_KERNEL_OPTIONS = {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}

# FlexAttention's block-sparsity tile.
_TILE = 128
# Dynamo specializes an axis of size 1, so every call is one row of more than one tile: a batch runs row by row, and a
# shorter row is padded to this length.
_MIN_ROW_LENGTH = _TILE + 1

# Every call has one shape family per attention signature (heads, widths, relative extent and scaling of the layer; all
# inputs requiring grad or none), so it compiles twice per signature, a training and a forward-only graph, both at
# warm-up. Dynamic, so each micro-batch's length reuses the graph.
_compiled_flex = torch.compile(flex_attention, dynamic=True)
# Compiled, the mask function fuses into the block reduction, so no dense ``[q_len, kv_len]`` mask is built.
_compiled_block_mask = torch.compile(create_block_mask, dynamic=True)


class _WarmupCall(NamedTuple):
    """What the compiled kernel's guards key on."""

    heads: int
    kv_heads: int
    head_dim: int
    extent: int
    scaling: float


def _first_keys(position_ids: torch.Tensor, window: int | None, batch: int, length: int) -> torch.Tensor:
    """``[batch, seq]`` int32, the first key each query reaches: the start of its document (the last token at or before
    it whose position is 0), or the edge of the sliding window where that is later."""
    index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
    first = torch.where(position_ids.expand(batch, -1) == 0, index, 0).cummax(dim=-1).values
    if window is not None:
        first = torch.maximum(first, index - (window - 1))
    return first


def _row_block_mask(first: torch.Tensor, valid: torch.Tensor) -> BlockMask:
    """``first`` and ``valid`` are int32 ``[seq]``. One mask function for every call, so the window and an absent
    padding mask are no guard of either compiled graph. ``valid`` is no bool tensor: with one captured, the fp32
    kernel's products round to about 1e-3 on a row of several tiles."""
    length = first.shape[0]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (kv_idx >= first[q_idx]) & (valid[kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        return _compiled_block_mask(mask_mod, B=1, H=None, Q_LEN=length, KV_LEN=length, device=first.device)


def _row_block_masks(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> list[BlockMask]:
    """One mask per batch row, each over ``max(length, _MIN_ROW_LENGTH)`` tokens: a padding token past ``length``
    reaches itself alone. ``position_ids`` is ``[batch, seq]`` or one ``[1, seq]`` row every batch row shares."""
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    key = (window, batch, length)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]

    first = _first_keys(position_ids, window, batch, length)
    if padding_mask is None:
        valid = torch.ones(batch, length, dtype=torch.int32, device=first.device)
    else:
        valid = padding_mask.bool().to(torch.int32)
    if length < _MIN_ROW_LENGTH:
        tail = torch.arange(length, _MIN_ROW_LENGTH, device=first.device, dtype=first.dtype)
        first = torch.cat([first, tail.expand(batch, -1)], dim=-1)
        valid = torch.nn.functional.pad(valid, (0, _MIN_ROW_LENGTH - length), value=1)
    # Each row's bounds as tensors of their own: the compiled graph guards on the batch size of a view's base.
    block_masks = [
        _row_block_mask(row_first.clone(), row_valid.clone())
        for row_first, row_valid in zip(first, valid, strict=True)
    ]
    cache[key] = (padding_mask, block_masks)
    return block_masks


def _batched_block_mask(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> BlockMask:
    """One ``B=batch`` block mask on CUDA, cached on ``position_ids`` across layers and checkpoint recomputes."""
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    key = ("batched", window, batch, length)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]

    first = _first_keys(position_ids, window, batch, length)
    if padding_mask is None:
        valid = torch.ones(batch, length, dtype=torch.int32, device=first.device)
    else:
        valid = padding_mask.bool().to(torch.int32)
    if length < _MIN_ROW_LENGTH:
        tail = torch.arange(length, _MIN_ROW_LENGTH, device=first.device, dtype=first.dtype)
        first = torch.cat([first, tail.expand(batch, -1)], dim=-1)
        valid = torch.nn.functional.pad(valid, (0, _MIN_ROW_LENGTH - length), value=1)
    padded_len = first.shape[1]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (kv_idx >= first[b, q_idx]) & (valid[b, kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        block_mask = _compiled_block_mask(
            mask_mod, B=batch, H=None, Q_LEN=padded_len, KV_LEN=padded_len, device=first.device
        )
    cache[key] = (padding_mask, block_mask)
    return block_mask


def _relative_score_mod(position_bias: torch.Tensor):
    """Adds the ``[1, heads, q_len, rel_extent]`` logits' entry at each score's distance, none at or past
    ``rel_extent``."""
    extent = position_bias.shape[-1]

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        relative = position_bias[b, h, q_idx, torch.clamp(distance, 0, extent - 1)]
        return torch.where(distance < extent, score + relative, score)

    return score_mod


_fa3_ops_cache: tuple | None = None
_fa3_probed = False


def _fa3_ops():
    """Return ``(_flash_attn_forward, _flash_attn_backward)`` from ``flash_attn_interface``, or None if absent."""
    global _fa3_ops_cache, _fa3_probed
    if not _fa3_probed:
        _fa3_probed = True
        try:
            fai = importlib.import_module("flash_attn_interface")
            fwd = getattr(fai, "_flash_attn_forward", None)
            bwd = getattr(fai, "_flash_attn_backward", None)
            if fwd is not None and bwd is not None:
                _fa3_ops_cache = (fwd, bwd)
        except Exception:
            _fa3_ops_cache = None
    return _fa3_ops_cache


def _fa3_deterministic() -> bool:
    return os.environ.get("FLASH_ATTENTION_DETERMINISTIC", "0") == "1" or torch.are_deterministic_algorithms_enabled()


def _split_far_plan(position_ids: torch.Tensor, batch: int, length: int, extent: int) -> tuple:
    """Cached per-forward plan for far keys (``q - k >= extent`` within each document): ``("dense",)`` when no row
    restarts, ``("none",)`` when every packed document is ``<= extent``, or ``("varlen", q_idx, kv_idx, cu_seqlens,
    max_seqlen)`` for packed rows with long documents."""
    cache = getattr(position_ids, _SPLIT_FAR_PLAN_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _SPLIT_FAR_PLAN_ATTR, cache)
    key = (batch, length, extent)
    plan = cache.get(key)
    if plan is not None:
        return plan

    with torch.no_grad():
        pos_rows = position_ids.shape[0]
        if pos_rows == 1:
            restarts = torch.nonzero(position_ids[0, 1:length] == 0, as_tuple=False).flatten()
            if restarts.numel() == 0:
                plan = ("dense",)
            else:
                bounds = [0, *(r + 1 for r in restarts.tolist()), length]
                spans = [(s, e) for s, e in zip(bounds[:-1], bounds[1:], strict=True) if e - s > extent]
                if not spans:
                    plan = ("none",)
                else:
                    q_parts, kv_parts, lens = [], [], []
                    dev = position_ids.device
                    for b in range(batch):
                        base = b * length
                        for s, e in spans:
                            q_parts.append(torch.arange(base + s + extent, base + e, device=dev, dtype=torch.int64))
                            kv_parts.append(torch.arange(base + s, base + e - extent, device=dev, dtype=torch.int64))
                            lens.append(e - s - extent)
                    cu = torch.cat(
                        [
                            torch.zeros(1, device=dev, dtype=torch.int32),
                            torch.tensor(lens, device=dev, dtype=torch.int32).cumsum(0).to(torch.int32),
                        ]
                    )
                    plan = ("varlen", torch.cat(q_parts), torch.cat(kv_parts), cu, max(lens))
        else:
            has_restart = bool((position_ids[:, 1:length] == 0).any().item())
            if not has_restart:
                plan = ("dense",)
            else:
                q_parts, kv_parts, lens = [], [], []
                dev = position_ids.device
                for b in range(batch):
                    restarts = torch.nonzero(position_ids[b, 1:length] == 0, as_tuple=False).flatten()
                    bounds = [0, *(r + 1 for r in restarts.tolist()), length]
                    base = b * length
                    for s, e in zip(bounds[:-1], bounds[1:], strict=True):
                        if e - s > extent:
                            q_parts.append(torch.arange(base + s + extent, base + e, device=dev, dtype=torch.int64))
                            kv_parts.append(torch.arange(base + s, base + e - extent, device=dev, dtype=torch.int64))
                            lens.append(e - s - extent)
                if not lens:
                    plan = ("none",)
                else:
                    cu = torch.cat(
                        [
                            torch.zeros(1, device=dev, dtype=torch.int32),
                            torch.tensor(lens, device=dev, dtype=torch.int32).cumsum(0).to(torch.int32),
                        ]
                    )
                    plan = ("varlen", torch.cat(q_parts), torch.cat(kv_parts), cu, max(lens))
    cache[key] = plan
    return plan


def _fa3_fwd_call(q, k, v, cu_q, cu_k, max_q, max_k, scaling: float):
    fwd_op, _ = _fa3_ops()
    out, lse, *_ = fwd_op(
        q,
        k,
        v,
        None,
        None,
        None,
        None,
        cu_q,
        cu_k,
        None,
        None,
        None,
        max_q,
        max_k,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        scaling,
        causal=True,
        window_size_left=-1,
        window_size_right=-1,
        attention_chunk=0,
        softcap=0.0,
        num_splits=1,
        pack_gqa=None,
        sm_margin=0,
    )
    return out, lse


def _fa3_bwd_call(dout, q, k, v, out, lse, cu_q, cu_k, max_q, max_k, scaling: float):
    _, bwd_op = _fa3_ops()
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    bwd_op(
        dout,
        q,
        k,
        v,
        out,
        lse,
        cu_q,
        cu_k,
        None,
        None,
        max_q,
        max_k,
        dq,
        dk,
        dv,
        scaling,
        True,
        -1,
        -1,
        0.0,
        _fa3_deterministic(),
        0,
    )
    return dq, dk, dv


class _SplitDenseFA3Merge(torch.autograd.Function):
    """Merge local-band FlexAttention ``(out_loc, lse_loc)`` with far causal FA3 (``q - k >= extent``) and sinks.

    Passing merged ``(out_tot, lse_tot)`` into ``_flash_attn_backward`` computes exact global softmax probabilities
    ``exp(S - lse_tot)`` and ``D = <dO, out_tot>``, yielding exact ``dQ/dK/dV`` without saving ``out_far``.
    """

    @staticmethod
    def forward(ctx, out_loc, lse_loc, q_far, k_far, v_far, sinks, scaling: float, extent: int):
        q_c, k_c, v_c = q_far.contiguous(), k_far.contiguous(), v_far.contiguous()
        out_far, lse_far = _fa3_fwd_call(q_c, k_c, v_c, None, None, None, None, scaling)
        s = sinks.squeeze(-1).float()

        lse_loc_pre, s_pre = lse_loc[:, :, :extent], s[:, :, :extent]
        lse_tot_pre = torch.logaddexp(lse_loc_pre, s_pre)
        w_loc_pre = torch.exp(lse_loc_pre - lse_tot_pre)
        w_sink_pre = torch.exp(s_pre - lse_tot_pre)
        out_pre = (w_loc_pre.unsqueeze(-1) * out_loc[:, :, :extent].float()).to(out_loc.dtype).transpose(1, 2)

        lse_loc_f, s_f = lse_loc[:, :, extent:], s[:, :, extent:]
        lse_tot_f = torch.logaddexp(torch.logaddexp(lse_loc_f, lse_far), s_f)
        w_loc_f = torch.exp(lse_loc_f - lse_tot_f)
        w_far = torch.exp(lse_far - lse_tot_f)
        w_sink_f = torch.exp(s_f - lse_tot_f)
        out_f = (
            w_loc_f.transpose(1, 2).unsqueeze(-1) * out_loc[:, :, extent:].transpose(1, 2).float()
            + w_far.transpose(1, 2).unsqueeze(-1) * out_far.float()
        ).to(out_loc.dtype)

        out_tot = torch.cat([out_pre, out_f], dim=1).contiguous()
        w_loc = torch.cat([w_loc_pre, w_loc_f], dim=2)
        w_sink = torch.cat([w_sink_pre, w_sink_f], dim=2)
        ctx.save_for_backward(q_c, k_c, v_c, out_loc, out_tot, lse_tot_f.contiguous(), w_loc, w_sink)
        ctx.scaling = scaling
        ctx.extent = extent
        ctx.sinks_dtype = sinks.dtype
        return out_tot

    @staticmethod
    def backward(ctx, grad_out):
        q_c, k_c, v_c, out_loc, out_tot, lse_tot_f, w_loc, w_sink = ctx.saved_tensors
        need_ol, need_ll, need_q, need_k, need_v, need_s, _, _ = ctx.needs_input_grad
        grad_c = grad_out.contiguous()
        dq = dk = dv = None
        if need_q or need_k or need_v:
            dq, dk, dv = _fa3_bwd_call(
                grad_c[:, ctx.extent :].contiguous(),
                q_c,
                k_c,
                v_c,
                out_tot[:, ctx.extent :].contiguous(),
                lse_tot_f,
                None,
                None,
                None,
                None,
                ctx.scaling,
            )
        grad_bhtd = grad_c.transpose(1, 2).float()
        d_tot = (grad_c.float() * out_tot.float()).sum(-1).transpose(1, 2)
        d_out_loc = (w_loc.unsqueeze(-1) * grad_bhtd).to(out_loc.dtype) if need_ol else None
        d_lse_loc = w_loc * ((grad_bhtd * out_loc.float()).sum(-1) - d_tot) if need_ll else None
        d_sinks = (-w_sink * d_tot).unsqueeze(-1).to(ctx.sinks_dtype) if need_s else None
        return (
            d_out_loc,
            d_lse_loc,
            dq if need_q else None,
            dk if need_k else None,
            dv if need_v else None,
            d_sinks,
            None,
            None,
        )


class _SplitVarlenFA3Merge(torch.autograd.Function):
    """Exact local-Flex + far-FA3 + sink merge for packed multi-document rows using FA3 varlen."""

    @staticmethod
    def forward(ctx, out_loc, lse_loc, q_far, k_far, v_far, sinks, q_idx, cu_seqlens, scaling: float, max_seqlen: int):
        batch, heads, length, head_dim = out_loc.shape
        q_c, k_c, v_c = q_far.contiguous(), k_far.contiguous(), v_far.contiguous()
        out_far, lse_far = _fa3_fwd_call(q_c, k_c, v_c, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, scaling)
        lse_far_th = lse_far.transpose(0, 1) if lse_far.shape == (heads, q_c.shape[0]) else lse_far

        lse_loc_th = lse_loc.transpose(1, 2).reshape(batch * length, heads)
        s_th = sinks.squeeze(-1).float().transpose(1, 2).reshape(batch * length, heads)
        out_loc_thd = out_loc.transpose(1, 2).reshape(batch * length, heads, head_dim)

        lse_tot_th = torch.logaddexp(lse_loc_th, s_th)
        lse_tot_far = torch.logaddexp(
            torch.logaddexp(lse_loc_th.index_select(0, q_idx), lse_far_th), s_th.index_select(0, q_idx)
        )
        lse_tot_th = lse_tot_th.index_copy(0, q_idx, lse_tot_far)

        w_loc_th = torch.exp(lse_loc_th - lse_tot_th)
        w_sink_th = torch.exp(s_th - lse_tot_th)
        out_tot_thd = (w_loc_th.unsqueeze(-1) * out_loc_thd.float()).to(out_loc.dtype)
        w_far_th = torch.exp(lse_far_th - lse_tot_far)
        out_far_merged = (
            w_loc_th.index_select(0, q_idx).unsqueeze(-1) * out_loc_thd.index_select(0, q_idx).float()
            + w_far_th.unsqueeze(-1) * out_far.float()
        ).to(out_loc.dtype)
        out_tot_thd = out_tot_thd.index_copy(0, q_idx, out_far_merged)

        lse_far_bwd = lse_tot_far.transpose(0, 1).contiguous()
        out_tot = out_tot_thd.view(batch, length, heads, head_dim).contiguous()
        w_loc = w_loc_th.view(batch, length, heads).transpose(1, 2)
        w_sink = w_sink_th.view(batch, length, heads).transpose(1, 2)
        ctx.save_for_backward(
            q_c,
            k_c,
            v_c,
            out_loc,
            out_tot,
            out_far_merged.contiguous(),
            lse_far_bwd,
            w_loc,
            w_sink,
            q_idx,
            cu_seqlens,
        )
        ctx.scaling = scaling
        ctx.max_seqlen = max_seqlen
        ctx.sinks_dtype = sinks.dtype
        return out_tot

    @staticmethod
    def backward(ctx, grad_out):
        q_c, k_c, v_c, out_loc, out_tot, out_far_tot, lse_far_bwd, w_loc, w_sink, q_idx, cu = ctx.saved_tensors
        need_ol, need_ll, need_q, need_k, need_v, need_s, *_ = ctx.needs_input_grad
        grad_c = grad_out.contiguous()
        dq = dk = dv = None
        if need_q or need_k or need_v:
            grad_far = grad_c.view(-1, grad_c.shape[2], grad_c.shape[3]).index_select(0, q_idx).contiguous()
            dq, dk, dv = _fa3_bwd_call(
                grad_far, q_c, k_c, v_c, out_far_tot, lse_far_bwd, cu, cu, ctx.max_seqlen, ctx.max_seqlen, ctx.scaling
            )
        grad_bhtd = grad_c.transpose(1, 2).float()
        d_tot = (grad_c.float() * out_tot.float()).sum(-1).transpose(1, 2)
        d_out_loc = (w_loc.unsqueeze(-1) * grad_bhtd).to(out_loc.dtype) if need_ol else None
        d_lse_loc = w_loc * ((grad_bhtd * out_loc.float()).sum(-1) - d_tot) if need_ll else None
        d_sinks = (-w_sink * d_tot).unsqueeze(-1).to(ctx.sinks_dtype) if need_s else None
        return (
            d_out_loc,
            d_lse_loc,
            dq if need_q else None,
            dk if need_k else None,
            dv if need_v else None,
            d_sinks,
            None,
            None,
            None,
            None,
        )


def inkling2_relative_flex_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | None:
    """The 2D padding mask the kernel reads on a full-sequence forward, as a varlen flash kernel takes it (the documents
    come off ``position_ids``); the eager mask on a KV-cache decode step, which the eager attention runs."""
    mask = flash_attention_mask if q_length == kv_length else eager_mask
    return mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)


def inkling2_relative_flex_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """``query`` ``[B, H, Q, D]``, ``key``/``value`` ``[B, KV, Q, D]``, ``position_bias`` the compact
    ``[B, H, Q, rel_extent]`` logits, ``sinks`` ``[B, H, Q, 1]``, ``attention_mask`` the 2D padding mask or None.

    The ``score_mod`` adds the bias entry at each score's distance, none at or past ``rel_extent``, so no
    ``[q_len, kv_len]`` bias or score plane is built. The sink column, logit ``sink`` and value zero, takes the share
    ``exp(sink) / (exp(lse) + exp(sink))`` of the softmax mass, so the output is the sink-free attention scaled by
    ``sigmoid(lse - sink)``.

    A KV-cache decode step (fewer queries than keys) arrives with the eager mask and the dense relative bias, and runs
    the eager attention. So does the composite's vision tower, whose config carries the same implementation name and
    whose attention passes neither a relative bias nor sinks."""
    if position_bias is None and sinks is None:
        return inkling2_modeling.eager_attention_forward(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
        )
    batch, _, length, _ = query.shape
    if key.shape[2] != length:
        return inkling2_modeling.eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
        )
    if dropout:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes no attention dropout, got {dropout}.")
    if position_bias is None or sinks is None:
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} serves Inkling 2's text attention layers, which pass both a relative bias and "
            f"sinks; this call passes one of them."
        )
    extent = position_bias.shape[-1]
    if position_bias.shape != (batch, query.shape[1], length, extent):
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} reads the compact [batch, heads, q_len, rel_extent] relative logits, got "
            f"{tuple(position_bias.shape)}: the relative-logits patch is not active on this layer."
        )
    if position_ids is None:
        position_ids = torch.arange(length, device=query.device).unsqueeze(0)
    if attention_mask is not None and attention_mask.dim() != 2:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask, got shape {tuple(attention_mask.shape)}.")
    use_split_fa3 = (
        sliding_window is None
        and attention_mask is None
        and length > extent
        and query.is_cuda
        and query.dtype in (torch.bfloat16, torch.float16)
        and query.shape[-1] % 8 == 0
        and query.shape[-1] <= 256
        and _SPLIT_FA3_ENABLED
        and _fa3_ops() is not None
    )
    far_plan = _split_far_plan(position_ids, batch, length, extent) if use_split_fa3 else None
    flex_window = extent if use_split_fa3 else sliding_window
    raw_query, raw_key, raw_value = query, key, value

    use_batched = batch > 1 and query.is_cuda and _BATCHED_FLEX_ENABLED
    batched_mask = (
        _batched_block_mask(position_ids, attention_mask, flex_window, batch, length) if use_batched else None
    )
    block_masks = None if use_batched else _row_block_masks(position_ids, attention_mask, flex_window, batch, length)
    padding = max(_MIN_ROW_LENGTH - length, 0)
    if padding:
        query, key, value = (torch.nn.functional.pad(t, (0, 0, 0, padding)) for t in (query, key, value))
        # Padded in the layout the relative-logits patch emits, a transposed [batch, q_len, heads, rel_extent].
        position_bias = torch.nn.functional.pad(position_bias.transpose(1, 2), (0, 0, 0, 0, 0, padding)).transpose(
            1, 2
        )
    else:
        # The compiled graph guards on strides, and the layers hand over transposed views and copies alike.
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value, position_bias = (
            t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value, position_bias)
        )
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        if use_batched:
            out, aux = _compiled_flex(
                query,
                key,
                value,
                score_mod=_relative_score_mod(position_bias),
                block_mask=batched_mask,
                scale=scaling,
                enable_gqa=key.shape[1] != query.shape[1],
                return_aux=AuxRequest(lse=True),
                kernel_options=None if query.dtype == torch.float32 else _KERNEL_OPTIONS,
            )
            out = out[:, :, :length]
            lse = aux.lse[:, :, :length]
        else:
            outputs, normalizers = [], []
            for row, block_mask in enumerate(block_masks):
                out_row, aux = _compiled_flex(
                    query[row : row + 1],
                    key[row : row + 1],
                    value[row : row + 1],
                    score_mod=_relative_score_mod(position_bias[row : row + 1]),
                    block_mask=block_mask,
                    scale=scaling,
                    enable_gqa=key.shape[1] != query.shape[1],
                    return_aux=AuxRequest(lse=True),
                    kernel_options=None if query.dtype == torch.float32 else _KERNEL_OPTIONS,
                )
                outputs.append(out_row)
                normalizers.append(aux.lse)
            out = torch.cat(outputs)[:, :, :length]
            lse = torch.cat(normalizers)[:, :, :length]
    if far_plan is not None and far_plan[0] == "dense":
        q_far = raw_query[:, :, extent:].transpose(1, 2)
        k_far = raw_key[:, :, :-extent].transpose(1, 2)
        v_far = raw_value[:, :, :-extent].transpose(1, 2)
        return _SplitDenseFA3Merge.apply(out, lse, q_far, k_far, v_far, sinks, scaling, extent), None
    if far_plan is not None and far_plan[0] == "varlen":
        _, q_idx, kv_idx, cu_seqlens, max_seqlen = far_plan
        q_flat = raw_query.transpose(1, 2).reshape(batch * length, raw_query.shape[1], raw_query.shape[3])
        k_flat = raw_key.transpose(1, 2).reshape(batch * length, raw_key.shape[1], raw_key.shape[3])
        v_flat = raw_value.transpose(1, 2).reshape(batch * length, raw_value.shape[1], raw_value.shape[3])
        q_far = q_flat.index_select(0, q_idx)
        k_far = k_flat.index_select(0, kv_idx)
        v_far = v_flat.index_select(0, kv_idx)
        return (
            _SplitVarlenFA3Merge.apply(out, lse, q_far, k_far, v_far, sinks, q_idx, cu_seqlens, scaling, max_seqlen),
            None,
        )
    # A query with no key in reach has lse -inf, so a zero share: it attends to the sink alone, as on the eager path.
    sink_share = torch.sigmoid(lse - sinks.squeeze(-1).float())
    out = (out.float() * sink_share.unsqueeze(-1)).to(query.dtype)
    return out.transpose(1, 2).contiguous(), None


def register_inkling2_relative_flex() -> str:
    if INKLING2_RELATIVE_FLEX not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_mask)
        logger.info(
            f"Registered attention '{INKLING2_RELATIVE_FLEX}': Inkling 2's relative logits and sinks on compiled "
            "block-sparse FlexAttention."
        )
    return INKLING2_RELATIVE_FLEX


def _warmup_calls(model: torch.nn.Module) -> set[_WarmupCall]:
    return {
        _WarmupCall(
            module.num_heads,
            module.num_key_value_heads,
            module.head_dim,
            module.rel_extent,
            module.scaling,
        )
        for module in model.modules()
        if isinstance(module, _ATTENTION_CLASSES) and module.config._attn_implementation == INKLING2_RELATIVE_FLEX
    }


def warm_inkling2_relative_flex_kernels(
    model: torch.nn.Module,
    *,
    dtype: torch.dtype,
    device: torch.device | None = None,
    warm_batched: bool = False,
) -> None:
    """Compile the block-mask graph and, per attention signature of the model, the training and forward-only graphs,
    so no rank compiles one mid-run. Rank-local; the caller fences it."""
    calls = _warmup_calls(model)
    if not calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    for call in sorted(calls, key=str):
        span = max(call.extent, _TILE)
        seq = 2 * span + 3  # past the relative extent (a sliding layer's window), off the tile edge; two documents
        position_ids = torch.cat([torch.arange(span), torch.arange(seq - span)]).to(device).unsqueeze(0)
        batch_sizes = (1, 2) if (warm_batched and device.type == "cuda" and _BATCHED_FLEX_ENABLED) else (1,)
        for warm_batch in batch_sizes:
            warm_positions = position_ids.expand(warm_batch, -1).contiguous()
            for records_grad in (True, False):

                def zeros(*shape, records_grad=records_grad) -> torch.Tensor:
                    return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

                out, _ = inkling2_relative_flex_attention(
                    None,
                    zeros(warm_batch, call.heads, seq, call.head_dim),
                    zeros(warm_batch, call.kv_heads, seq, call.head_dim),
                    zeros(warm_batch, call.kv_heads, seq, call.head_dim),
                    None,
                    call.scaling,
                    # Laid out as the relative-logits patch emits it: the compiled graph guards on the strides.
                    position_bias=zeros(warm_batch, seq, call.heads, call.extent).transpose(1, 2),
                    sinks=zeros(warm_batch, call.heads, seq, 1),
                    position_ids=warm_positions,
                )
                if records_grad:
                    out.sum().backward()
    logger.info(
        f"Compiled the {INKLING2_RELATIVE_FLEX} FlexAttention kernels of {len(calls)} call(s) (training and "
        "forward-only)"
    )
