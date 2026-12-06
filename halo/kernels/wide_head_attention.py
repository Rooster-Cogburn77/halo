"""Triton Split-D128 FlashAttention forward and backward for causal head_dim=512 GQA layers.

Targets Gemma 4 global attention with 4x128 quarters, M>=64 tiles, and per-query-head dK/dV."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from halo.env import env_flag

WIDE_FA_ENABLED = env_flag("HALO_GEMMA4_WIDE_FA", True)
WIDE_HEAD_DIM = 512
_HALF_D = 256
_QD = 128
_LOG2_E = 1.4426950408889634


@triton.jit
def _load_tile(base, offs, s0, d_offs, sd, mask, MASKED: tl.constexpr):
    ptrs = base + offs[:, None] * s0 + d_offs[None, :] * sd
    if MASKED:
        return tl.load(ptrs, mask=mask[:, None], other=0.0)
    return tl.load(ptrs)


@triton.jit
def _fwd_step(
    q0,
    q1,
    q2,
    q3,
    kb,
    vb,
    skn,
    skd,
    svn,
    svd,
    offs_m,
    start_n,
    S,
    qk_scale,
    d0,
    d1,
    d2,
    d3,
    m_i,
    l_i,
    acc0,
    acc1,
    acc2,
    acc3,
    BLOCK_N: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    offs_n = start_n + tl.arange(0, BLOCK_N)
    mask_n = offs_n < S
    k0 = _load_tile(kb, offs_n, skn, d0, skd, mask_n, CAUSAL)
    qk = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
    k1 = _load_tile(kb, offs_n, skn, d1, skd, mask_n, CAUSAL)
    qk = tl.dot(q1, tl.trans(k1), qk, out_dtype=tl.float32)
    k2 = _load_tile(kb, offs_n, skn, d2, skd, mask_n, CAUSAL)
    qk = tl.dot(q2, tl.trans(k2), qk, out_dtype=tl.float32)
    k3 = _load_tile(kb, offs_n, skn, d3, skd, mask_n, CAUSAL)
    qk = tl.dot(q3, tl.trans(k3), qk, out_dtype=tl.float32) * qk_scale
    if CAUSAL:
        qk = tl.where((offs_m[:, None] >= offs_n[None, :]) & mask_n[None, :], qk, float("-inf"))
    m_ij = tl.maximum(m_i, tl.max(qk, 1))
    m_safe = m_ij
    if CAUSAL:
        m_safe = tl.where(m_ij == float("-inf"), 0.0, m_ij)
    p = tl.math.exp2(qk - m_safe[:, None])
    alpha = tl.math.exp2(m_i - m_safe)
    l_i = l_i * alpha + tl.sum(p, 1)
    acc0 = acc0 * alpha[:, None]
    acc1 = acc1 * alpha[:, None]
    acc2 = acc2 * alpha[:, None]
    acc3 = acc3 * alpha[:, None]
    p_c = p.to(q0.dtype)
    v0 = _load_tile(vb, offs_n, svn, d0, svd, mask_n, CAUSAL)
    acc0 = tl.dot(p_c, v0, acc0, out_dtype=tl.float32)
    v1 = _load_tile(vb, offs_n, svn, d1, svd, mask_n, CAUSAL)
    acc1 = tl.dot(p_c, v1, acc1, out_dtype=tl.float32)
    v2 = _load_tile(vb, offs_n, svn, d2, svd, mask_n, CAUSAL)
    acc2 = tl.dot(p_c, v2, acc2, out_dtype=tl.float32)
    v3 = _load_tile(vb, offs_n, svn, d3, svd, mask_n, CAUSAL)
    acc3 = tl.dot(p_c, v3, acc3, out_dtype=tl.float32)
    return m_ij, l_i, acc0, acc1, acc2, acc3


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 32}, num_warps=8, num_stages=2),
    ],
    key=["S", "GQA_GROUP"],
)
@triton.jit
def _wide_fa_fwd_kernel(
    Q,
    K,
    V,
    Out,
    Lse,
    sqb,
    sqh,
    sqm,
    sqd,
    skb,
    skh,
    skn,
    skd,
    svb,
    svh,
    svn,
    svd,
    sob,
    som,
    soh,
    sod,
    slb,
    slh,
    slm,
    H,
    S,
    qk_scale,
    GQA_GROUP: tl.constexpr,
    QD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.num_programs(0) - 1 - tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    kv_h = h // GQA_GROUP

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < S
    d0 = tl.arange(0, QD)
    d1, d2, d3 = QD + d0, 2 * QD + d0, 3 * QD + d0

    qb = Q + b * sqb + h * sqh
    kb = K + b * skb + kv_h * skh
    vb = V + b * svb + kv_h * svh

    q0 = _load_tile(qb, offs_m, sqm, d0, sqd, mask_m, True)
    q1 = _load_tile(qb, offs_m, sqm, d1, sqd, mask_m, True)
    q2 = _load_tile(qb, offs_m, sqm, d2, sqd, mask_m, True)
    q3 = _load_tile(qb, offs_m, sqm, d3, sqd, mask_m, True)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_M, QD], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_M, QD], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_M, QD], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_M, QD], dtype=tl.float32)

    lo_diag = ((pid_m * BLOCK_M) // BLOCK_N) * BLOCK_N
    hi = tl.minimum(S, (pid_m + 1) * BLOCK_M)
    for start_n in range(0, lo_diag, BLOCK_N):
        m_i, l_i, acc0, acc1, acc2, acc3 = _fwd_step(
            q0,
            q1,
            q2,
            q3,
            kb,
            vb,
            skn,
            skd,
            svn,
            svd,
            offs_m,
            start_n,
            S,
            qk_scale,
            d0,
            d1,
            d2,
            d3,
            m_i,
            l_i,
            acc0,
            acc1,
            acc2,
            acc3,
            BLOCK_N,
            False,
        )
    for start_n in range(lo_diag, hi, BLOCK_N):
        m_i, l_i, acc0, acc1, acc2, acc3 = _fwd_step(
            q0,
            q1,
            q2,
            q3,
            kb,
            vb,
            skn,
            skd,
            svn,
            svd,
            offs_m,
            start_n,
            S,
            qk_scale,
            d0,
            d1,
            d2,
            d3,
            m_i,
            l_i,
            acc0,
            acc1,
            acc2,
            acc3,
            BLOCK_N,
            True,
        )

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    ob = Out + b * sob + h * soh
    odtype = Out.dtype.element_ty
    tl.store(ob + offs_m[:, None] * som + d0[None, :] * sod, (acc0 * inv_l[:, None]).to(odtype), mask=mask_m[:, None])
    tl.store(ob + offs_m[:, None] * som + d1[None, :] * sod, (acc1 * inv_l[:, None]).to(odtype), mask=mask_m[:, None])
    tl.store(ob + offs_m[:, None] * som + d2[None, :] * sod, (acc2 * inv_l[:, None]).to(odtype), mask=mask_m[:, None])
    tl.store(ob + offs_m[:, None] * som + d3[None, :] * sod, (acc3 * inv_l[:, None]).to(odtype), mask=mask_m[:, None])
    tl.store(Lse + b * slb + h * slh + offs_m * slm, m_i + tl.math.log2(tl.where(l_i > 0.0, l_i, 1.0)), mask=mask_m)


@triton.jit
def _wide_fa_bwd_pre_kernel(
    Out,
    dOut,
    Delta,
    sob,
    som,
    soh,
    sod,
    sdob,
    sdom,
    sdoh,
    sdod,
    sdb,
    sdh,
    sdm,
    H,
    S,
    HALF_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < S
    d0 = tl.arange(0, HALF_D)
    d1 = HALF_D + d0

    ob = Out + b * sob + h * soh
    dob = dOut + b * sdob + h * sdoh
    o0 = tl.load(ob + offs_m[:, None] * som + d0[None, :] * sod, mask=mask_m[:, None], other=0.0).to(tl.float32)
    do0 = tl.load(dob + offs_m[:, None] * sdom + d0[None, :] * sdod, mask=mask_m[:, None], other=0.0).to(tl.float32)
    o1 = tl.load(ob + offs_m[:, None] * som + d1[None, :] * sod, mask=mask_m[:, None], other=0.0).to(tl.float32)
    do1 = tl.load(dob + offs_m[:, None] * sdom + d1[None, :] * sdod, mask=mask_m[:, None], other=0.0).to(tl.float32)
    delta = tl.sum(o0 * do0 + o1 * do1, axis=1)
    tl.store(Delta + b * sdb + h * sdh + offs_m * sdm, delta, mask=mask_m)


@triton.jit
def _bwd_dv_step(
    qb,
    kb,
    dob,
    lb,
    sqm,
    sqd,
    skn,
    skd,
    sdom,
    sdod,
    slm,
    offs_n,
    mask_n,
    start_m,
    S,
    qk_scale,
    d0,
    dv0,
    dv1,
    dv2,
    dv3,
    QD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MASK_M: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    om = start_m + tl.arange(0, BLOCK_M)
    mm = om < S
    qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for qd in tl.static_range(4):
        dq = qd * QD + d0
        qk = tl.dot(
            _load_tile(qb, om, sqm, dq, sqd, mm, MASK_M),
            tl.trans(_load_tile(kb, offs_n, skn, dq, skd, mask_n, True)),
            qk,
            out_dtype=tl.float32,
        )
    lse = tl.load(lb + om * slm, mask=mm, other=0.0) if MASK_M else tl.load(lb + om * slm)
    p = tl.math.exp2(qk * qk_scale - lse[:, None])
    if CAUSAL:
        p = tl.where((om[:, None] >= offs_n[None, :]) & mm[:, None] & mask_n[None, :], p, 0.0)
    elif MASK_M:
        p = tl.where(mm[:, None], p, 0.0)
    pt = tl.trans(p.to(qb.dtype.element_ty))
    dv0 = tl.dot(pt, _load_tile(dob, om, sdom, d0, sdod, mm, MASK_M), dv0, out_dtype=tl.float32)
    dv1 = tl.dot(pt, _load_tile(dob, om, sdom, QD + d0, sdod, mm, MASK_M), dv1, out_dtype=tl.float32)
    dv2 = tl.dot(pt, _load_tile(dob, om, sdom, 2 * QD + d0, sdod, mm, MASK_M), dv2, out_dtype=tl.float32)
    dv3 = tl.dot(pt, _load_tile(dob, om, sdom, 3 * QD + d0, sdod, mm, MASK_M), dv3, out_dtype=tl.float32)
    return dv0, dv1, dv2, dv3


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=8, num_stages=2),
    ],
    key=["S", "GQA_GROUP"],
)
@triton.jit
def _wide_fa_bwd_dv_kernel(
    Q,
    K,
    dOut,
    Lse,
    dVh,
    sqb,
    sqh,
    sqm,
    sqd,
    skb,
    skh,
    skn,
    skd,
    sdob,
    sdom,
    sdoh,
    sdod,
    slb,
    slh,
    slm,
    sdvb,
    sdvh,
    sdvn,
    sdvd,
    H,
    S,
    qk_scale,
    GQA_GROUP: tl.constexpr,
    QD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n, pid_bh = tl.program_id(0), tl.program_id(1)
    b, h = pid_bh // H, pid_bh % H
    kv_h, sn = h // GQA_GROUP, pid_n * BLOCK_N
    on = sn + tl.arange(0, BLOCK_N)
    mn, d0 = on < S, tl.arange(0, QD)
    kb, qb = K + b * skb + kv_h * skh, Q + b * sqb + h * sqh
    dob, lb = dOut + b * sdob + h * sdoh, Lse + b * slb + h * slh
    dv0 = tl.zeros([BLOCK_N, QD], dtype=tl.float32)
    dv1 = tl.zeros([BLOCK_N, QD], dtype=tl.float32)
    dv2 = tl.zeros([BLOCK_N, QD], dtype=tl.float32)
    dv3 = tl.zeros([BLOCK_N, QD], dtype=tl.float32)
    n_diag: tl.constexpr = (BLOCK_N + BLOCK_M - 1) // BLOCK_M
    de = sn + n_diag * BLOCK_M
    dh, ts = tl.minimum(S, de), de + (tl.maximum(0, S - de) // BLOCK_M) * BLOCK_M
    for sm in range(sn, dh, BLOCK_M):
        dv0, dv1, dv2, dv3 = _bwd_dv_step(
            qb,
            kb,
            dob,
            lb,
            sqm,
            sqd,
            skn,
            skd,
            sdom,
            sdod,
            slm,
            on,
            mn,
            sm,
            S,
            qk_scale,
            d0,
            dv0,
            dv1,
            dv2,
            dv3,
            QD,
            BLOCK_M,
            BLOCK_N,
            True,
            True,
        )
    for sm in range(de, ts, BLOCK_M):
        dv0, dv1, dv2, dv3 = _bwd_dv_step(
            qb,
            kb,
            dob,
            lb,
            sqm,
            sqd,
            skn,
            skd,
            sdom,
            sdod,
            slm,
            on,
            mn,
            sm,
            S,
            qk_scale,
            d0,
            dv0,
            dv1,
            dv2,
            dv3,
            QD,
            BLOCK_M,
            BLOCK_N,
            False,
            False,
        )
    if ts < S:
        dv0, dv1, dv2, dv3 = _bwd_dv_step(
            qb,
            kb,
            dob,
            lb,
            sqm,
            sqd,
            skn,
            skd,
            sdom,
            sdod,
            slm,
            on,
            mn,
            ts,
            S,
            qk_scale,
            d0,
            dv0,
            dv1,
            dv2,
            dv3,
            QD,
            BLOCK_M,
            BLOCK_N,
            True,
            False,
        )
    dvb = dVh + b * sdvb + h * sdvh
    vt = dVh.dtype.element_ty
    tl.store(dvb + on[:, None] * sdvn + d0[None, :] * sdvd, dv0.to(vt), mask=mn[:, None])
    tl.store(dvb + on[:, None] * sdvn + (QD + d0)[None, :] * sdvd, dv1.to(vt), mask=mn[:, None])
    tl.store(dvb + on[:, None] * sdvn + (2 * QD + d0)[None, :] * sdvd, dv2.to(vt), mask=mn[:, None])
    tl.store(dvb + on[:, None] * sdvn + (3 * QD + d0)[None, :] * sdvd, dv3.to(vt), mask=mn[:, None])


@triton.jit
def _bwd_dk_step(
    qb,
    kb,
    vb,
    dob,
    lb,
    db,
    sqm,
    sqd,
    skn,
    skd,
    svn,
    svd,
    sdom,
    sdod,
    slm,
    offs_n,
    mask_n,
    start_m,
    S,
    qk_scale,
    d0,
    base_d,
    dk0,
    dk1,
    QD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MASK_M: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    om = start_m + tl.arange(0, BLOCK_M)
    mm = om < S
    dp = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for qd in tl.static_range(4):
        dq = qd * QD + d0
        dp = tl.dot(
            _load_tile(dob, om, sdom, dq, sdod, mm, MASK_M),
            tl.trans(_load_tile(vb, offs_n, svn, dq, svd, mask_n, True)),
            dp,
            out_dtype=tl.float32,
        )
    qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for qd in tl.static_range(4):
        dq = qd * QD + d0
        qk = tl.dot(
            _load_tile(qb, om, sqm, dq, sqd, mm, MASK_M),
            tl.trans(_load_tile(kb, offs_n, skn, dq, skd, mask_n, True)),
            qk,
            out_dtype=tl.float32,
        )
    di = tl.load(db + om * slm, mask=mm, other=0.0) if MASK_M else tl.load(db + om * slm)
    lse = tl.load(lb + om * slm, mask=mm, other=0.0) if MASK_M else tl.load(lb + om * slm)
    p = tl.math.exp2(qk * qk_scale - lse[:, None])
    if CAUSAL:
        p = tl.where((om[:, None] >= offs_n[None, :]) & mm[:, None] & mask_n[None, :], p, 0.0)
    elif MASK_M:
        p = tl.where(mm[:, None], p, 0.0)
    ds_t = tl.trans((p * (dp - di[:, None])).to(qb.dtype.element_ty))
    dk0 = tl.dot(ds_t, _load_tile(qb, om, sqm, base_d + d0, sqd, mm, MASK_M), dk0, out_dtype=tl.float32)
    dk1 = tl.dot(ds_t, _load_tile(qb, om, sqm, base_d + QD + d0, sqd, mm, MASK_M), dk1, out_dtype=tl.float32)
    return dk0, dk1


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=8, num_stages=2),
    ],
    key=["S", "GQA_GROUP"],
)
@triton.jit
def _wide_fa_bwd_dk_kernel(
    Q,
    K,
    V,
    dOut,
    Lse,
    Delta,
    dKh,
    sqb,
    sqh,
    sqm,
    sqd,
    skb,
    skh,
    skn,
    skd,
    svb,
    svh,
    svn,
    svd,
    sdob,
    sdom,
    sdoh,
    sdod,
    slb,
    slh,
    slm,
    sdkb,
    sdkh,
    sdkn,
    sdkd,
    H,
    S,
    scale,
    qk_scale,
    GQA_GROUP: tl.constexpr,
    QD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n, pid_bh, pid_half = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    b, h = pid_bh // H, pid_bh % H
    kv_h, sn, base_d = h // GQA_GROUP, pid_n * BLOCK_N, pid_half * (2 * QD)
    on = sn + tl.arange(0, BLOCK_N)
    mn, d0 = on < S, tl.arange(0, QD)
    kb, vb = K + b * skb + kv_h * skh, V + b * svb + kv_h * svh
    qb, dob = Q + b * sqb + h * sqh, dOut + b * sdob + h * sdoh
    lb, db = Lse + b * slb + h * slh, Delta + b * slb + h * slh
    dk0 = tl.zeros([BLOCK_N, QD], dtype=tl.float32)
    dk1 = tl.zeros([BLOCK_N, QD], dtype=tl.float32)
    n_diag: tl.constexpr = (BLOCK_N + BLOCK_M - 1) // BLOCK_M
    de = sn + n_diag * BLOCK_M
    dh, ts = tl.minimum(S, de), de + (tl.maximum(0, S - de) // BLOCK_M) * BLOCK_M
    for sm in range(sn, dh, BLOCK_M):
        dk0, dk1 = _bwd_dk_step(
            qb,
            kb,
            vb,
            dob,
            lb,
            db,
            sqm,
            sqd,
            skn,
            skd,
            svn,
            svd,
            sdom,
            sdod,
            slm,
            on,
            mn,
            sm,
            S,
            qk_scale,
            d0,
            base_d,
            dk0,
            dk1,
            QD,
            BLOCK_M,
            BLOCK_N,
            True,
            True,
        )
    for sm in range(de, ts, BLOCK_M):
        dk0, dk1 = _bwd_dk_step(
            qb,
            kb,
            vb,
            dob,
            lb,
            db,
            sqm,
            sqd,
            skn,
            skd,
            svn,
            svd,
            sdom,
            sdod,
            slm,
            on,
            mn,
            sm,
            S,
            qk_scale,
            d0,
            base_d,
            dk0,
            dk1,
            QD,
            BLOCK_M,
            BLOCK_N,
            False,
            False,
        )
    if ts < S:
        dk0, dk1 = _bwd_dk_step(
            qb,
            kb,
            vb,
            dob,
            lb,
            db,
            sqm,
            sqd,
            skn,
            skd,
            svn,
            svd,
            sdom,
            sdod,
            slm,
            on,
            mn,
            ts,
            S,
            qk_scale,
            d0,
            base_d,
            dk0,
            dk1,
            QD,
            BLOCK_M,
            BLOCK_N,
            True,
            False,
        )
    dkb = dKh + b * sdkb + h * sdkh
    kt = dKh.dtype.element_ty
    tl.store(dkb + on[:, None] * sdkn + (base_d + d0)[None, :] * sdkd, (dk0 * scale).to(kt), mask=mn[:, None])
    tl.store(dkb + on[:, None] * sdkn + (base_d + QD + d0)[None, :] * sdkd, (dk1 * scale).to(kt), mask=mn[:, None])


@triton.jit
def _bwd_dq_step(
    qb,
    dob,
    kb,
    vb,
    sqm,
    sqd,
    sdom,
    sdod,
    skn,
    skd,
    svn,
    svd,
    lse,
    di,
    offs_m,
    mask_m,
    start_n,
    S,
    qk_scale,
    d0,
    dq0,
    dq1,
    dq2,
    dq3,
    QD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    offs_n = start_n + tl.arange(0, BLOCK_N)
    mask_n = offs_n < S
    dp = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for qd in tl.static_range(4):
        dq = qd * QD + d0
        dp = tl.dot(
            _load_tile(dob, offs_m, sdom, dq, sdod, mask_m, True),
            tl.trans(_load_tile(vb, offs_n, svn, dq, svd, mask_n, CAUSAL)),
            dp,
            out_dtype=tl.float32,
        )
    qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for qd in tl.static_range(4):
        dq = qd * QD + d0
        qk = tl.dot(
            _load_tile(qb, offs_m, sqm, dq, sqd, mask_m, True),
            tl.trans(_load_tile(kb, offs_n, skn, dq, skd, mask_n, CAUSAL)),
            qk,
            out_dtype=tl.float32,
        )
    p = tl.math.exp2(qk * qk_scale - lse[:, None])
    if CAUSAL:
        p = tl.where((offs_m[:, None] >= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :], p, 0.0)
    ds = (p * (dp - di[:, None])).to(qb.dtype.element_ty)
    dq0 = tl.dot(ds, _load_tile(kb, offs_n, skn, d0, skd, mask_n, CAUSAL), dq0, out_dtype=tl.float32)
    dq1 = tl.dot(ds, _load_tile(kb, offs_n, skn, QD + d0, skd, mask_n, CAUSAL), dq1, out_dtype=tl.float32)
    dq2 = tl.dot(ds, _load_tile(kb, offs_n, skn, 2 * QD + d0, skd, mask_n, CAUSAL), dq2, out_dtype=tl.float32)
    dq3 = tl.dot(ds, _load_tile(kb, offs_n, skn, 3 * QD + d0, skd, mask_n, CAUSAL), dq3, out_dtype=tl.float32)
    return dq0, dq1, dq2, dq3


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=4, num_stages=2),
    ],
    key=["S", "GQA_GROUP"],
)
@triton.jit
def _wide_fa_bwd_dq_kernel(
    Q,
    K,
    V,
    dOut,
    Lse,
    Delta,
    dQ,
    sqb,
    sqh,
    sqm,
    sqd,
    skb,
    skh,
    skn,
    skd,
    svb,
    svh,
    svn,
    svd,
    sdob,
    sdom,
    sdoh,
    sdod,
    slb,
    slh,
    slm,
    sdqb,
    sdqh,
    sdqm,
    sdqd,
    H,
    S,
    scale,
    qk_scale,
    GQA_GROUP: tl.constexpr,
    QD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m, pid_bh = tl.num_programs(0) - 1 - tl.program_id(0), tl.program_id(1)
    b, h = pid_bh // H, pid_bh % H
    kv_h = h // GQA_GROUP
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m, d0 = offs_m < S, tl.arange(0, QD)
    qb, dob = Q + b * sqb + h * sqh, dOut + b * sdob + h * sdoh
    kb, vb = K + b * skb + kv_h * skh, V + b * svb + kv_h * svh
    lse = tl.load(Lse + b * slb + h * slh + offs_m * slm, mask=mask_m, other=0.0)
    di = tl.load(Delta + b * slb + h * slh + offs_m * slm, mask=mask_m, other=0.0)
    dq0 = tl.zeros([BLOCK_M, QD], dtype=tl.float32)
    dq1 = tl.zeros([BLOCK_M, QD], dtype=tl.float32)
    dq2 = tl.zeros([BLOCK_M, QD], dtype=tl.float32)
    dq3 = tl.zeros([BLOCK_M, QD], dtype=tl.float32)
    lo_diag, hi = ((pid_m * BLOCK_M) // BLOCK_N) * BLOCK_N, tl.minimum(S, (pid_m + 1) * BLOCK_M)
    for start_n in range(0, lo_diag, BLOCK_N):
        dq0, dq1, dq2, dq3 = _bwd_dq_step(
            qb,
            dob,
            kb,
            vb,
            sqm,
            sqd,
            sdom,
            sdod,
            skn,
            skd,
            svn,
            svd,
            lse,
            di,
            offs_m,
            mask_m,
            start_n,
            S,
            qk_scale,
            d0,
            dq0,
            dq1,
            dq2,
            dq3,
            QD,
            BLOCK_M,
            BLOCK_N,
            False,
        )
    for start_n in range(lo_diag, hi, BLOCK_N):
        dq0, dq1, dq2, dq3 = _bwd_dq_step(
            qb,
            dob,
            kb,
            vb,
            sqm,
            sqd,
            sdom,
            sdod,
            skn,
            skd,
            svn,
            svd,
            lse,
            di,
            offs_m,
            mask_m,
            start_n,
            S,
            qk_scale,
            d0,
            dq0,
            dq1,
            dq2,
            dq3,
            QD,
            BLOCK_M,
            BLOCK_N,
            True,
        )
    dqb = dQ + b * sdqb + h * sdqh
    qt = dQ.dtype.element_ty
    tl.store(dqb + offs_m[:, None] * sdqm + d0[None, :] * sdqd, (dq0 * scale).to(qt), mask=mask_m[:, None])
    tl.store(dqb + offs_m[:, None] * sdqm + (QD + d0)[None, :] * sdqd, (dq1 * scale).to(qt), mask=mask_m[:, None])
    tl.store(dqb + offs_m[:, None] * sdqm + (2 * QD + d0)[None, :] * sdqd, (dq2 * scale).to(qt), mask=mask_m[:, None])
    tl.store(dqb + offs_m[:, None] * sdqm + (3 * QD + d0)[None, :] * sdqd, (dq3 * scale).to(qt), mask=mask_m[:, None])


class _WideHeadFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> torch.Tensor:
        q = query if (query.is_contiguous() or query.transpose(1, 2).is_contiguous()) else query.contiguous()
        k = key if (key.is_contiguous() or key.transpose(1, 2).is_contiguous()) else key.contiguous()
        v = value if (value.is_contiguous() or value.transpose(1, 2).is_contiguous()) else value.contiguous()
        batch, heads, seq_len, dim = q.shape
        kv_heads = k.shape[1]
        if dim != WIDE_HEAD_DIM:
            raise ValueError(f"wide_head_flash_attention expects head_dim={WIDE_HEAD_DIM}, got {dim}")
        if heads % kv_heads != 0:
            raise ValueError(f"query heads ({heads}) must be divisible by kv heads ({kv_heads})")
        group = heads // kv_heads
        out = torch.empty((batch, seq_len, heads, dim), device=q.device, dtype=q.dtype)
        lse = torch.empty((batch, heads, seq_len), device=q.device, dtype=torch.float32)

        def grid(meta):
            return (triton.cdiv(seq_len, meta["BLOCK_M"]), batch * heads)

        _wide_fa_fwd_kernel[grid](
            q,
            k,
            v,
            out,
            lse,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *out.stride(),
            *lse.stride(),
            heads,
            seq_len,
            float(scale) * _LOG2_E,
            GQA_GROUP=group,
            QD=_QD,
        )
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(q, k, v, out, lse)
            ctx.scale = float(scale)
            ctx.group = group
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, out, lse = ctx.saved_tensors
        do = grad_out.contiguous()
        batch, heads, seq_len, _ = q.shape
        kv_heads = k.shape[1]
        group, scale, qk_scale = ctx.group, ctx.scale, ctx.scale * _LOG2_E
        need_q, need_k, need_v = ctx.needs_input_grad[:3]
        delta = None
        if need_q or need_k:
            delta = torch.empty((batch, heads, seq_len), device=q.device, dtype=torch.float32)
            _wide_fa_bwd_pre_kernel[(triton.cdiv(seq_len, 64), batch * heads)](
                out,
                do,
                delta,
                *out.stride(),
                *do.stride(),
                *delta.stride(),
                heads,
                seq_len,
                HALF_D=_HALF_D,
                BLOCK_M=64,
                num_warps=4,
            )
        dv = dk = dq = None
        if need_v:
            dv_h = torch.empty((batch, heads, seq_len, WIDE_HEAD_DIM), device=v.device, dtype=v.dtype)

            def grid_dv(meta):
                return (triton.cdiv(seq_len, meta["BLOCK_N"]), batch * heads)

            _wide_fa_bwd_dv_kernel[grid_dv](
                q,
                k,
                do,
                lse,
                dv_h,
                *q.stride(),
                *k.stride(),
                *do.stride(),
                *lse.stride(),
                *dv_h.stride(),
                heads,
                seq_len,
                qk_scale,
                GQA_GROUP=group,
                QD=_QD,
            )
            if group == 1:
                dv = dv_h
            else:
                dv = (
                    dv_h.view(batch, kv_heads, group, seq_len, WIDE_HEAD_DIM)
                    .sum(dim=2, dtype=torch.float32)
                    .to(v.dtype)
                )
                del dv_h
        if need_k:
            dk_h = torch.empty((batch, heads, seq_len, WIDE_HEAD_DIM), device=k.device, dtype=k.dtype)

            def grid_dk(meta):
                return (triton.cdiv(seq_len, meta["BLOCK_N"]), batch * heads, 2)

            _wide_fa_bwd_dk_kernel[grid_dk](
                q,
                k,
                v,
                do,
                lse,
                delta,
                dk_h,
                *q.stride(),
                *k.stride(),
                *v.stride(),
                *do.stride(),
                *lse.stride(),
                *dk_h.stride(),
                heads,
                seq_len,
                scale,
                qk_scale,
                GQA_GROUP=group,
                QD=_QD,
            )
            if group == 1:
                dk = dk_h
            else:
                dk = (
                    dk_h.view(batch, kv_heads, group, seq_len, WIDE_HEAD_DIM)
                    .sum(dim=2, dtype=torch.float32)
                    .to(k.dtype)
                )
                del dk_h
        if need_q:
            dq = torch.empty_like(q)

            def grid_dq(meta):
                return (triton.cdiv(seq_len, meta["BLOCK_M"]), batch * heads)

            _wide_fa_bwd_dq_kernel[grid_dq](
                q,
                k,
                v,
                do,
                lse,
                delta,
                dq,
                *q.stride(),
                *k.stride(),
                *v.stride(),
                *do.stride(),
                *lse.stride(),
                *dq.stride(),
                heads,
                seq_len,
                scale,
                qk_scale,
                GQA_GROUP=group,
                QD=_QD,
            )
        return dq, dk, dv, None


def wide_head_flash_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scaling: float | None = None
) -> torch.Tensor:
    """Causal FlashAttention for ``head_dim == 512``, ``bf16``/``fp16`` CUDA tensors. Returns ``[B, S, H, 512]``."""
    scale = (1.0 / math.sqrt(query.shape[-1])) if scaling is None else float(scaling)
    return _WideHeadFlashAttention.apply(query, key, value, scale)
