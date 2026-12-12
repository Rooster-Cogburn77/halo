"""Lazily compiled C11 fast paths for Tekken/Qwen3 ByteLevel BPE tokenization and parallel BFD packing."""

from __future__ import annotations

import base64
import ctypes
import json
import logging
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import unicodedata
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

logger = logging.getLogger(__name__)

# Exact Tekken pre-tokenizer regex (Mistral Small 4 and compatible ByteLevel BPE tokenizers).
_TEKKEN_REGEX = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_QWEN3_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_DIALECT_TEKKEN = 0
_DIALECT_QWEN3 = 1

# Exact Unicode White_Space property codepoints in the BMP.
_BMP_WHITE_SPACE = frozenset(
    {
        0x0009,
        0x000A,
        0x000B,
        0x000C,
        0x000D,
        0x0020,
        0x0085,
        0x00A0,
        0x1680,
        *range(0x2000, 0x200B),
        0x2028,
        0x2029,
        0x202F,
        0x205F,
        0x3000,
    }
)

_C_SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#define C_LU_LT 1
#define C_LL    2
#define C_L_OTH 4
#define C_M     8
#define C_N     16
#define C_SPACE 32
#define C_NL    64
#define C_NFC_UNSAFE 128
#define C_L     (C_LU_LT | C_LL | C_L_OTH)
#define C_A     (C_LU_LT | C_L_OTH | C_M)
#define C_B     (C_LL    | C_L_OTH | C_M)

typedef struct {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    int32_t  id;
} VocabSlot;

typedef struct {
    uint64_t key;
    uint32_t rank;
    int32_t  merged;
} MergeSlot;

typedef struct {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    int32_t  id;
} AddedSlot;

typedef struct {
    uint8_t *pool;
    VocabSlot *vslots;
    uint32_t vmask;
    MergeSlot *mslots;
    uint32_t mmask;
    uint8_t *added_pool;
    AddedSlot *aslots;
    uint32_t amask;
    uint8_t added_first[256];
    uint8_t added_bloom2[8192];
    uint32_t added_min_len;
    uint32_t added_max_len;
    uint32_t n_added;
    uint8_t bmp_cls[65536];
    int32_t byte_ids[256];
    int32_t eos_id;
    int32_t ignore_merges;
    int32_t max_len_no_eos;
    int32_t dialect;
    int32_t needs_nfc;
    int32_t total_vocab_size;
    uint32_t *supp_starts;
    uint32_t *supp_ends;
    uint8_t *supp_flags;
    uint32_t n_supp;
    int32_t has_supp;
    int32_t added_simple;
} BpeEngine;

static inline uint64_t fnv1a_64(const uint8_t *p, uint32_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0; i < n; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static inline uint64_t fast_piece_hash(const uint8_t *p, uint32_t n) {
    uint64_t h = (uint64_t)n * 0x9e3779b97f4a7c15ULL;
    uint32_t i = 0;
    while (i + 8 <= n) { uint64_t w; memcpy(&w, p + i, 8); h = mix64(h ^ w); i += 8; }
    if (i < n) { uint64_t tail = 0; memcpy(&tail, p + i, n - i); h = mix64(h ^ tail); }
    return h ? h : 1ULL;
}
static inline int32_t vocab_lookup_hashed(const BpeEngine *eng, const uint8_t *p, uint32_t n, uint64_t h) {
    uint32_t idx = (uint32_t)h & eng->vmask;
    const VocabSlot *slots = eng->vslots;
    const uint8_t *pool = eng->pool;
    for (;;) {
        const VocabSlot *s = &slots[idx];
        if (s->hash == 0) return -1;
        if (s->hash == h && s->len == n && memcmp(pool + s->off, p, n) == 0) return s->id;
        idx = (idx + 1) & eng->vmask;
    }
}
static inline int32_t vocab_lookup(const BpeEngine *eng, const uint8_t *p, uint32_t n) { return vocab_lookup_hashed(eng, p, n, fast_piece_hash(p, n)); }

static inline int merge_lookup(const BpeEngine *eng, int32_t a, int32_t b, uint32_t *out_rank, int32_t *out_merged) {
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    uint32_t idx = (uint32_t)mix64(key) & eng->mmask;
    const MergeSlot *slots = eng->mslots;
    for (;;) {
        const MergeSlot *s = &slots[idx];
        if (s->key == 0xFFFFFFFFFFFFFFFFULL) return 0;
        if (s->key == key) {
            *out_rank = s->rank;
            *out_merged = s->merged;
            return 1;
        }
        idx = (idx + 1) & eng->mmask;
    }
}

static inline uint32_t added_longest_match_at(const BpeEngine *eng, const uint8_t *p, uint32_t rem, int32_t *out_id) {
    uint32_t max_l = eng->added_max_len < rem ? eng->added_max_len : rem;
    if (max_l < eng->added_min_len) return 0;
    if (rem >= 2 && eng->added_min_len >= 2) {
        uint32_t b2 = ((uint32_t)p[0] << 8) | p[1];
        if (!(eng->added_bloom2[b2 >> 3] & (1U << (b2 & 7)))) return 0;
    }
    uint64_t h = 14695981039346656037ULL;
    const AddedSlot *slots = eng->aslots; const uint8_t *pool = eng->added_pool; uint32_t mask = eng->amask;
    uint32_t best_l = 0; int32_t best_id = -1;
    for (uint32_t l = 1; l <= max_l; ++l) {
        h ^= (uint64_t)p[l - 1]; h *= 1099511628211ULL;
        if (l < eng->added_min_len) continue;
        uint64_t key = h ? h : 1ULL; uint32_t idx = (uint32_t)key & mask;
        for (;;) {
            const AddedSlot *s = &slots[idx]; if (s->hash == 0) break;
            if (s->hash == key && s->len == l && memcmp(pool + s->off, p, l) == 0) { best_l = l; best_id = s->id; break; }
            idx = (idx + 1) & mask;
        }
    }
    if (best_l && out_id) *out_id = best_id;
    return best_l;
}
static inline int added_match_at(const BpeEngine *eng, const uint8_t *p, uint32_t rem) { return added_longest_match_at(eng, p, rem, NULL) > 0; }

BpeEngine *bpe_create(
    const uint8_t *pool, uint32_t pool_len,
    const uint32_t *v_offs, const uint32_t *v_lens, const int32_t *v_ids, uint32_t n_vocab,
    const int32_t *m_a, const int32_t *m_b, const int32_t *m_out, uint32_t n_merges,
    const uint8_t *a_pool, uint32_t a_pool_len,
    const uint32_t *a_offs, const uint32_t *a_lens, uint32_t n_added,
    const uint8_t *bmp_cls,
    const int32_t *byte_ids,
    int32_t eos_id, int32_t ignore_merges, int32_t max_len_no_eos, int32_t dialect, int32_t needs_nfc
) {
    BpeEngine *eng = (BpeEngine *)calloc(1, sizeof(BpeEngine));
    if (!eng) return NULL;
    eng->pool = (uint8_t *)malloc(pool_len ? pool_len : 1);
    if (!eng->pool) { free(eng); return NULL; }
    if (pool_len) memcpy(eng->pool, pool, pool_len);
    memcpy(eng->bmp_cls, bmp_cls, 65536);
    memcpy(eng->byte_ids, byte_ids, 256 * sizeof(int32_t));
    eng->eos_id = eos_id;
    eng->ignore_merges = ignore_merges;
    eng->max_len_no_eos = max_len_no_eos;
    eng->dialect = dialect;
    eng->needs_nfc = needs_nfc;

    uint32_t vcap = 1;
    while (vcap < (n_vocab + 1) * 3) vcap <<= 1;
    eng->vmask = vcap - 1;
    eng->vslots = (VocabSlot *)calloc(vcap, sizeof(VocabSlot));
    for (uint32_t i = 0; i < n_vocab; ++i) {
        const uint8_t *p = eng->pool + v_offs[i];
        uint32_t len = v_lens[i];
        uint64_t h = fast_piece_hash(p, len);
        uint32_t idx = (uint32_t)h & eng->vmask;
        while (eng->vslots[idx].hash != 0) idx = (idx + 1) & eng->vmask;
        eng->vslots[idx].hash = h;
        eng->vslots[idx].off = v_offs[i];
        eng->vslots[idx].len = len;
        eng->vslots[idx].id = v_ids[i];
    }

    uint32_t mcap = 1;
    while (mcap < (n_merges + 1) * 3) mcap <<= 1;
    eng->mmask = mcap - 1;
    eng->mslots = (MergeSlot *)malloc(mcap * sizeof(MergeSlot));
    for (uint32_t i = 0; i < mcap; ++i) eng->mslots[i].key = 0xFFFFFFFFFFFFFFFFULL;
    for (uint32_t i = 0; i < n_merges; ++i) {
        uint64_t key = ((uint64_t)(uint32_t)m_a[i] << 32) | (uint32_t)m_b[i];
        uint32_t idx = (uint32_t)mix64(key) & eng->mmask;
        while (eng->mslots[idx].key != 0xFFFFFFFFFFFFFFFFULL) idx = (idx + 1) & eng->mmask;
        eng->mslots[idx].key = key;
        eng->mslots[idx].rank = i;
        eng->mslots[idx].merged = m_out[i];
    }

    eng->n_added = n_added;
    eng->added_min_len = 0xFFFFFFFFU;
    eng->added_max_len = 0;
    if (n_added > 0) {
        eng->added_pool = (uint8_t *)malloc(a_pool_len ? a_pool_len : 1);
        if (a_pool_len) memcpy(eng->added_pool, a_pool, a_pool_len);
        uint32_t acap = 1;
        while (acap < n_added * 4) acap <<= 1;
        eng->amask = acap - 1;
        eng->aslots = (AddedSlot *)calloc(acap, sizeof(AddedSlot));
        for (uint32_t i = 0; i < n_added; ++i) {
            uint32_t len = a_lens[i];
            if (len == 0) continue;
            const uint8_t *p = eng->added_pool + a_offs[i];
            eng->added_first[p[0]] = 1;
            if (len >= 2) {
                uint32_t b2 = ((uint32_t)p[0] << 8) | p[1];
                eng->added_bloom2[b2 >> 3] |= (uint8_t)(1U << (b2 & 7));
            }
            if (len < eng->added_min_len) eng->added_min_len = len;
            if (len > eng->added_max_len) eng->added_max_len = len;
            uint64_t h = fnv1a_64(p, len);
            uint32_t idx = (uint32_t)h & eng->amask;
            while (eng->aslots[idx].hash != 0) idx = (idx + 1) & eng->amask;
            eng->aslots[idx].hash = h;
            eng->aslots[idx].off = a_offs[i];
            eng->aslots[idx].len = len;
        }
    }
    return eng;
}

void bpe_free(BpeEngine *eng) {
    if (!eng) return;
    free(eng->pool);
    free(eng->vslots);
    free(eng->mslots);
    free(eng->added_pool);
    free(eng->aslots);
    free(eng->supp_starts); free(eng->supp_ends); free(eng->supp_flags);
    free(eng);
}

typedef struct {
    int32_t *data;
    size_t len;
    size_t cap;
} IntVec;

static inline void vec_push(IntVec *v, int32_t x) {
    if (v->len == v->cap) {
        v->cap = v->cap ? v->cap * 2 : 1024;
        v->data = (int32_t *)realloc(v->data, v->cap * sizeof(int32_t));
    }
    v->data[v->len++] = x;
}

#define PCACHE_SIZE 65536U
#define PCACHE_MASK 65535U
#define PCACHE_MAX_KEY 22
#define PCACHE_MAX_TOKS 8
typedef struct __attribute__((aligned(64))) {
    uint64_t hash;
    uint8_t key[PCACHE_MAX_KEY];
    uint8_t klen;
    uint8_t ntoks;
    int32_t toks[PCACHE_MAX_TOKS];
} PieceCacheSlot;
static inline void vec_push_many(IntVec *v, const int32_t *src, size_t n) {
    if (v->len + n > v->cap) {
        size_t cap = v->cap ? v->cap : 1024;
        while (cap < v->len + n) cap *= 2;
        v->cap = cap;
        v->data = (int32_t *)realloc(v->data, cap * sizeof(int32_t));
    }
    memcpy(v->data + v->len, src, n * sizeof(int32_t));
    v->len += n;
}
static inline void encode_piece(const BpeEngine *eng, const uint8_t *p, uint32_t plen, IntVec *out, int32_t *scratch, uint32_t scratch_cap, PieceCacheSlot *pcache) {
    if (plen == 0) return;
    if (plen == 1) { vec_push(out, eng->byte_ids[p[0]]); return; }
    uint64_t ph = 0; PieceCacheSlot *cs = NULL;
    if (pcache && plen <= PCACHE_MAX_KEY) {
        ph = fast_piece_hash(p, plen);
        cs = &pcache[(uint32_t)ph & PCACHE_MASK];
        if (cs->hash == ph && cs->klen == plen && memcmp(cs->key, p, plen) == 0) {
            if (cs->ntoks == 1) { vec_push(out, cs->toks[0]); return; }
            vec_push_many(out, cs->toks, cs->ntoks);
            return;
        }
    }
    if (eng->ignore_merges) {
        int32_t id = cs ? vocab_lookup_hashed(eng, p, plen, ph) : vocab_lookup(eng, p, plen);
        if (id >= 0) {
            if (cs) { cs->hash = ph; memcpy(cs->key, p, plen); cs->klen = (uint8_t)plen; cs->ntoks = 1; cs->toks[0] = id; }
            vec_push(out, id); return;
        }
    }
    int32_t *buf = scratch; int heap_buf = 0;
    if (plen > scratch_cap) { buf = (int32_t *)malloc(plen * sizeof(int32_t)); heap_buf = 1; }
    uint32_t n = plen;
    for (uint32_t i = 0; i < n; ++i) buf[i] = eng->byte_ids[p[i]];
    while (n > 1) {
        uint32_t best_rank = 0xFFFFFFFFU; int32_t best_a = 0, best_b = 0, best_m = 0;
        for (uint32_t i = 0; i + 1 < n; ++i) {
            uint32_t r; int32_t m;
            if (merge_lookup(eng, buf[i], buf[i + 1], &r, &m) && r < best_rank) { best_rank = r; best_a = buf[i]; best_b = buf[i + 1]; best_m = m; }
        }
        if (best_rank == 0xFFFFFFFFU) break;
        uint32_t w = 0;
        for (uint32_t i = 0; i < n; ) {
            if (i + 1 < n && buf[i] == best_a && buf[i + 1] == best_b) { buf[w++] = best_m; i += 2; }
            else { buf[w++] = buf[i++]; }
        }
        n = w;
    }
    if (cs && n <= PCACHE_MAX_TOKS) { cs->hash = ph; memcpy(cs->key, p, plen); cs->klen = (uint8_t)plen; cs->ntoks = (uint8_t)n; memcpy(cs->toks, buf, (size_t)n * sizeof(int32_t)); }
    vec_push_many(out, buf, n);
    if (heap_buf) free(buf);
}

void bpe_set_supp_ranges(BpeEngine *e, const uint32_t *st, const uint32_t *en, const uint8_t *fl, uint32_t n) {
    if (!e) return;
    free(e->supp_starts); free(e->supp_ends); free(e->supp_flags);
    e->supp_starts = NULL; e->supp_ends = NULL; e->supp_flags = NULL; e->n_supp = 0; e->has_supp = 1;
    if (n > 0) {
        e->supp_starts = (uint32_t *)malloc(n * sizeof(uint32_t));
        e->supp_ends = (uint32_t *)malloc(n * sizeof(uint32_t));
        e->supp_flags = (uint8_t *)malloc(n * sizeof(uint8_t));
        memcpy(e->supp_starts, st, n * sizeof(uint32_t)); memcpy(e->supp_ends, en, n * sizeof(uint32_t)); memcpy(e->supp_flags, fl, n * sizeof(uint8_t));
        e->n_supp = n;
    }
}
void bpe_set_needs_nfc(BpeEngine *e, int32_t v) { if (e) e->needs_nfc = v; }
void bpe_set_runtime(BpeEngine *e, int32_t eos_id, int32_t max_len_no_eos) {
    if (e) { e->eos_id = eos_id; e->max_len_no_eos = max_len_no_eos; }
}
void bpe_set_added_ids(BpeEngine *e, const uint32_t *ao, const uint32_t *al, const int32_t *aids, uint32_t na, int32_t simple) {
    if (!e || !e->aslots) return;
    e->added_simple = simple;
    for (uint32_t i = 0; i < na; ++i) { uint32_t ln = al[i]; if (!ln) continue; const uint8_t *q = e->added_pool + ao[i]; uint64_t h = fnv1a_64(q, ln); uint32_t ix = (uint32_t)h & e->amask;
        while (e->aslots[ix].hash) { if (e->aslots[ix].hash == h && e->aslots[ix].len == ln && memcmp(e->added_pool + e->aslots[ix].off, q, ln) == 0) { e->aslots[ix].id = aids[i]; break; } ix = (ix + 1) & e->amask; } }
}
static inline uint8_t cp_cls(const BpeEngine *e, uint32_t cp) {
    if (cp < 65536U) return e->bmp_cls[cp];
    uint32_t lo = 0, hi = e->n_supp;
    while (lo < hi) { uint32_t m = lo + ((hi - lo) >> 1); if (cp < e->supp_starts[m]) hi = m; else if (cp >= e->supp_ends[m]) lo = m + 1; else return e->supp_flags[m]; }
    return 0;
}
static inline uint32_t decode_bmp(const uint8_t *s, uint32_t p, uint32_t *next_p) {
    uint8_t b0 = s[p];
    if (b0 < 0x80) { *next_p = p + 1; return b0; }
    if ((b0 & 0xE0) == 0xC0) { *next_p = p + 2; return ((uint32_t)(b0 & 0x1F) << 6) | (uint32_t)(s[p + 1] & 0x3F); }
    if ((b0 & 0xF0) == 0xE0) { *next_p = p + 3; return ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)(s[p + 1] & 0x3F) << 6) | (uint32_t)(s[p + 2] & 0x3F); }
    *next_p = p + 4;
    return ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)(s[p + 1] & 0x3F) << 12) | ((uint32_t)(s[p + 2] & 0x3F) << 6) | (uint32_t)(s[p + 3] & 0x3F);
}

static inline uint32_t match_tekken_word(const BpeEngine *eng, const uint8_t *s, uint32_t len, uint32_t q0, int *is_b1) {
    uint32_t q = q0;
    uint32_t last_b_end = 0;
    while (q < len) {
        uint32_t nq;
        uint32_t cp = decode_bmp(s, q, &nq);
        uint8_t f = cp_cls(eng, cp);
        if (f & C_A) {
            if (f & C_B) last_b_end = nq;
            q = nq;
        } else {
            break;
        }
    }
    uint32_t qA = q;
    while (q < len) {
        uint32_t nq;
        uint32_t cp = decode_bmp(s, q, &nq);
        if (cp_cls(eng, cp) & C_B) {
            q = nq;
        } else {
            break;
        }
    }
    if (q > qA) { *is_b1 = 1; return q; }
    if (last_b_end > 0) { *is_b1 = 1; return last_b_end; }
    if (qA > q0) { *is_b1 = 0; return qA; }
    *is_b1 = 0;
    return 0;
}

static void encode_bmp_tekken(const BpeEngine *eng, const uint8_t *s, uint32_t len, IntVec *out, int32_t *scratch, uint32_t scratch_cap, PieceCacheSlot *pcache) {
        uint32_t p = 0;
    while (p < len) {
        uint32_t np;
        uint32_t cp = decode_bmp(s, p, &np);
        uint8_t f = cp_cls(eng, cp);

        if (!(f & (C_NL | C_L | C_N))) {
            int b1_np = 0;
            uint32_t qe_np = (np < len) ? match_tekken_word(eng, s, len, np, &b1_np) : 0;
            if (qe_np > 0 && b1_np) {
                encode_piece(eng, s + p, qe_np - p, out, scratch, scratch_cap, pcache);
                p = qe_np;
                continue;
            }
            if (f & C_M) {
                int b1_p = 0;
                uint32_t qe_p = match_tekken_word(eng, s, len, p, &b1_p);
                if (qe_p > 0 && b1_p) {
                    encode_piece(eng, s + p, qe_p - p, out, scratch, scratch_cap, pcache);
                    p = qe_p;
                    continue;
                }
            }
            if (qe_np > 0) {
                encode_piece(eng, s + p, qe_np - p, out, scratch, scratch_cap, pcache);
                p = qe_np;
                continue;
            }
        } else if (f & C_L) {
            int dummy_b1 = 0;
            uint32_t qe = match_tekken_word(eng, s, len, p, &dummy_b1);
            encode_piece(eng, s + p, qe - p, out, scratch, scratch_cap, pcache);
            p = qe;
            continue;
        }

        if (f & C_N) {
            encode_piece(eng, s + p, np - p, out, scratch, scratch_cap, pcache);
            p = np;
            continue;
        }

        if (cp == ' ' && np < len) {
            uint32_t np2;
            uint32_t cp2 = decode_bmp(s, np, &np2);
            if (!(cp_cls(eng, cp2) & (C_SPACE | C_L | C_N))) {
                uint32_t q = np2;
                while (q < len) {
                    uint32_t nq;
                    uint32_t cq = decode_bmp(s, q, &nq);
                    if (cp_cls(eng, cq) & (C_SPACE | C_L | C_N)) break;
                    q = nq;
                }
                while (q < len && (s[q] == 13 || s[q] == 10 || s[q] == '/')) ++q;
                encode_piece(eng, s + p, q - p, out, scratch, scratch_cap, pcache);
                p = q;
                continue;
            }
        }
        if (!(f & (C_SPACE | C_L | C_N))) {
            uint32_t q = np;
            while (q < len) {
                uint32_t nq;
                uint32_t cq = decode_bmp(s, q, &nq);
                if (cp_cls(eng, cq) & (C_SPACE | C_L | C_N)) break;
                q = nq;
            }
            while (q < len && (s[q] == 13 || s[q] == 10 || s[q] == '/')) ++q;
            encode_piece(eng, s + p, q - p, out, scratch, scratch_cap, pcache);
            p = q;
            continue;
        }

        uint32_t q = p;
        uint32_t prev_q = p;
        uint32_t last_nl_end = 0;
        while (q < len) {
            uint32_t nq;
            uint32_t cq = decode_bmp(s, q, &nq);
            uint8_t fq = cp_cls(eng, cq);
            if (!(fq & C_SPACE)) break;
            if (fq & C_NL) last_nl_end = nq;
            prev_q = q;
            q = nq;
        }
        if (last_nl_end > 0) {
            q = last_nl_end;
        } else if (q < len && prev_q > p) {
            q = prev_q;
        }
        encode_piece(eng, s + p, q - p, out, scratch, scratch_cap, pcache);
        p = q;
    }
}

static void encode_bmp_qwen3(const BpeEngine *eng, const uint8_t *s, uint32_t len, IntVec *out, int32_t *scratch, uint32_t scratch_cap, PieceCacheSlot *pcache) {
        uint32_t p = 0;
    while (p < len) {
        uint32_t np; uint32_t cp = decode_bmp(s, p, &np);
        if (cp == '\'' && np < len) {
            uint32_t np2; uint32_t c1 = decode_bmp(s, np, &np2);
            uint32_t l1 = (c1 >= 'A' && c1 <= 'Z') ? (c1 | 32U) : c1;
            if (l1 == 's' || l1 == 't' || l1 == 'm' || l1 == 'd' || c1 == 0x017FU) { encode_piece(eng, s + p, np2 - p, out, scratch, scratch_cap, pcache); p = np2; continue; }
            if ((l1 == 'r' || l1 == 'v' || l1 == 'l') && np2 < len) {
                uint32_t np3; uint32_t c2 = decode_bmp(s, np2, &np3);
                uint32_t l2 = (c2 >= 'A' && c2 <= 'Z') ? (c2 | 32U) : c2;
                if (((l1 == 'r' || l1 == 'v') && l2 == 'e') || (l1 == 'l' && l2 == 'l')) { encode_piece(eng, s + p, np3 - p, out, scratch, scratch_cap, pcache); p = np3; continue; }
            }
        }
        uint8_t f = cp_cls(eng, cp);
        if (!(f & (C_NL | C_L | C_N))) {
            if (np < len) {
                uint32_t np2; uint32_t cp2 = decode_bmp(s, np, &np2);
                if (cp_cls(eng, cp2) & C_L) {
                    uint32_t q = np2;
                    while (q < len) { uint32_t nq; if (!(cp_cls(eng, decode_bmp(s, q, &nq)) & C_L)) break; q = nq; }
                    encode_piece(eng, s + p, q - p, out, scratch, scratch_cap, pcache); p = q; continue;
                }
            }
        } else if (f & C_L) {
            uint32_t q = np;
            while (q < len) { uint32_t nq; if (!(cp_cls(eng, decode_bmp(s, q, &nq)) & C_L)) break; q = nq; }
            encode_piece(eng, s + p, q - p, out, scratch, scratch_cap, pcache); p = q; continue;
        }
        if (f & C_N) { encode_piece(eng, s + p, np - p, out, scratch, scratch_cap, pcache); p = np; continue; }
        if (cp == ' ' && np < len) {
            uint32_t np2; uint32_t cp2 = decode_bmp(s, np, &np2);
            if (!(cp_cls(eng, cp2) & (C_SPACE | C_L | C_N))) {
                uint32_t q = np2;
                while (q < len) { uint32_t nq; if (cp_cls(eng, decode_bmp(s, q, &nq)) & (C_SPACE | C_L | C_N)) break; q = nq; }
                while (q < len && (s[q] == 13 || s[q] == 10)) ++q;
                encode_piece(eng, s + p, q - p, out, scratch, scratch_cap, pcache); p = q; continue;
            }
        }
        if (!(f & (C_SPACE | C_L | C_N))) {
            uint32_t q = np;
            while (q < len) { uint32_t nq; if (cp_cls(eng, decode_bmp(s, q, &nq)) & (C_SPACE | C_L | C_N)) break; q = nq; }
            while (q < len && (s[q] == 13 || s[q] == 10)) ++q;
            encode_piece(eng, s + p, q - p, out, scratch, scratch_cap, pcache); p = q; continue;
        }
        uint32_t q = p, prev_q = p, last_nl_end = 0;
        while (q < len) {
            uint32_t nq; uint8_t fq = cp_cls(eng, decode_bmp(s, q, &nq));
            if (!(fq & C_SPACE)) break;
            if (fq & C_NL) last_nl_end = nq;
            prev_q = q; q = nq;
        }
        if (last_nl_end > 0) q = last_nl_end;
        else if (q < len && prev_q > p) q = prev_q;
        encode_piece(eng, s + p, q - p, out, scratch, scratch_cap, pcache); p = q;
    }
}

static void encode_ascii_tekken(const BpeEngine *eng, const uint8_t *s, uint32_t len, IntVec *out, int32_t *scratch, uint32_t scratch_cap, PieceCacheSlot *pcache) {
    uint32_t p = 0;
    while (p < len) {
        uint8_t c = s[p];
        if (!((unsigned)((c | 32U) - 'a') < 26U || (unsigned)(c - '0') < 10U || c == 10 || c == 13)) {
            uint32_t q = p + 1;
            while (q < len && (unsigned)(s[q] - 'A') < 26U) ++q;
            while (q < len && (unsigned)(s[q] - 'a') < 26U) ++q;
            if (q > p + 1) {
                encode_piece(eng, s + p, q - p, out, scratch, scratch_cap, pcache);
                p = q;
                continue;
            }
        } else if ((unsigned)((c | 32U) - 'a') < 26U) {
            uint32_t q = p;
            while (q < len && (unsigned)(s[q] - 'A') < 26U) ++q;
            while (q < len && (unsigned)(s[q] - 'a') < 26U) ++q;
            encode_piece(eng, s + p, q - p, out, scratch, scratch_cap, pcache);
            p = q;
            continue;
        }
        if ((unsigned)(c - '0') < 10U) {
            vec_push(out, eng->byte_ids[c]);
            ++p;
            continue;
        }
        if (c == ' ' && p + 1 < len) {
            uint8_t c2 = s[p + 1];
            if (!((unsigned)((c2 | 32U) - 'a') < 26U || (unsigned)(c2 - '0') < 10U || c2 == ' ' || (unsigned)(c2 - 9U) <= 4U)) {
                uint32_t q = p + 2;
                while (q < len) {
                    uint8_t cq = s[q];
                    if ((unsigned)((cq | 32U) - 'a') < 26U || (unsigned)(cq - '0') < 10U || cq == ' ' || (unsigned)(cq - 9U) <= 4U) break;
                    ++q;
                }
                while (q < len && (s[q] == 13 || s[q] == 10 || s[q] == '/')) ++q;
                encode_piece(eng, s + p, q - p, out, scratch, scratch_cap, pcache);
                p = q;
                continue;
            }
        }
        if (!((unsigned)((c | 32U) - 'a') < 26U || (unsigned)(c - '0') < 10U || c == ' ' || (unsigned)(c - 9U) <= 4U)) {
            uint32_t q = p + 1;
            while (q < len) {
                uint8_t cq = s[q];
                if ((unsigned)((cq | 32U) - 'a') < 26U || (unsigned)(cq - '0') < 10U || cq == ' ' || (unsigned)(cq - 9U) <= 4U) break;
                ++q;
            }
            while (q < len && (s[q] == 13 || s[q] == 10 || s[q] == '/')) ++q;
            encode_piece(eng, s + p, q - p, out, scratch, scratch_cap, pcache);
            p = q;
            continue;
        }
        uint32_t q = p, prev_q = p, last_nl_end = 0;
        while (q < len) {
            uint8_t cq = s[q];
            if (!(cq == ' ' || (unsigned)(cq - 9U) <= 4U)) break;
            if (cq == 10 || cq == 13) last_nl_end = q + 1;
            prev_q = q;
            ++q;
        }
        if (last_nl_end > 0) q = last_nl_end;
        else if (q < len && prev_q > p) q = prev_q;
        encode_piece(eng, s + p, q - p, out, scratch, scratch_cap, pcache);
        p = q;
    }
}

static void encode_ascii_qwen3(const BpeEngine *eng, const uint8_t *s, uint32_t len, IntVec *out, int32_t *scratch, uint32_t scratch_cap, PieceCacheSlot *pcache) {
    uint32_t p = 0;
    while (p < len) {
        uint8_t c = s[p];
        if (c == '\'' && p + 1 < len) {
            uint8_t l1 = s[p + 1] | 32U;
            if (l1 == 's' || l1 == 't' || l1 == 'm' || l1 == 'd') {
                encode_piece(eng, s + p, 2, out, scratch, scratch_cap, pcache);
                p += 2;
                continue;
            }
            if ((l1 == 'r' || l1 == 'v' || l1 == 'l') && p + 2 < len) {
                uint8_t l2 = s[p + 2] | 32U;
                if (((l1 == 'r' || l1 == 'v') && l2 == 'e') || (l1 == 'l' && l2 == 'l')) {
                    encode_piece(eng, s + p, 3, out, scratch, scratch_cap, pcache);
                    p += 3;
                    continue;
                }
            }
        }
        if (!((unsigned)((c | 32U) - 'a') < 26U || (unsigned)(c - '0') < 10U || c == 10 || c == 13)) {
            if (p + 1 < len && (unsigned)((s[p + 1] | 32U) - 'a') < 26U) {
                uint32_t q = p + 2;
                while (q < len && (unsigned)((s[q] | 32U) - 'a') < 26U) ++q;
                encode_piece(eng, s + p, q - p, out, scratch, scratch_cap, pcache);
                p = q;
                continue;
            }
        } else if ((unsigned)((c | 32U) - 'a') < 26U) {
            uint32_t q = p + 1;
            while (q < len && (unsigned)((s[q] | 32U) - 'a') < 26U) ++q;
            encode_piece(eng, s + p, q - p, out, scratch, scratch_cap, pcache);
            p = q;
            continue;
        }
        if ((unsigned)(c - '0') < 10U) {
            vec_push(out, eng->byte_ids[c]);
            ++p;
            continue;
        }
        if (c == ' ' && p + 1 < len) {
            uint8_t c2 = s[p + 1];
            if (!((unsigned)((c2 | 32U) - 'a') < 26U || (unsigned)(c2 - '0') < 10U || c2 == ' ' || (unsigned)(c2 - 9U) <= 4U)) {
                uint32_t q = p + 2;
                while (q < len) {
                    uint8_t cq = s[q];
                    if ((unsigned)((cq | 32U) - 'a') < 26U || (unsigned)(cq - '0') < 10U || cq == ' ' || (unsigned)(cq - 9U) <= 4U) break;
                    ++q;
                }
                while (q < len && (s[q] == 13 || s[q] == 10)) ++q;
                encode_piece(eng, s + p, q - p, out, scratch, scratch_cap, pcache);
                p = q;
                continue;
            }
        }
        if (!((unsigned)((c | 32U) - 'a') < 26U || (unsigned)(c - '0') < 10U || c == ' ' || (unsigned)(c - 9U) <= 4U)) {
            uint32_t q = p + 1;
            while (q < len) {
                uint8_t cq = s[q];
                if ((unsigned)((cq | 32U) - 'a') < 26U || (unsigned)(cq - '0') < 10U || cq == ' ' || (unsigned)(cq - 9U) <= 4U) break;
                ++q;
            }
            while (q < len && (s[q] == 13 || s[q] == 10)) ++q;
            encode_piece(eng, s + p, q - p, out, scratch, scratch_cap, pcache);
            p = q;
            continue;
        }
        uint32_t q = p, prev_q = p, last_nl_end = 0;
        while (q < len) {
            uint8_t cq = s[q];
            if (!(cq == ' ' || (unsigned)(cq - 9U) <= 4U)) break;
            if (cq == 10 || cq == 13) last_nl_end = q + 1;
            prev_q = q;
            ++q;
        }
        if (last_nl_end > 0) q = last_nl_end;
        else if (q < len && prev_q > p) q = prev_q;
        encode_piece(eng, s + p, q - p, out, scratch, scratch_cap, pcache);
        p = q;
    }
}

static inline int row_is_c11_safe(const BpeEngine *eng, const uint8_t *ptr, uint32_t rlen) {
    const uint8_t *af = eng->added_first; const uint32_t has_added = eng->n_added > 0; const int32_t needs_nfc = eng->needs_nfc;
    int nfc_hit = 0, all_ascii = 1, added_hit = 0; uint32_t i = 0;
    while (i < rlen) {
        while (i + 8 <= rlen) {
            uint64_t w; memcpy(&w, ptr + i, 8);
            if (w & 0x8080808080808080ULL) break;
            if (has_added && (af[ptr[i]] | af[ptr[i+1]] | af[ptr[i+2]] | af[ptr[i+3]] | af[ptr[i+4]] | af[ptr[i+5]] | af[ptr[i+6]] | af[ptr[i+7]])) break;
            i += 8;
        }
        if (i >= rlen) break;
        uint8_t b = ptr[i];
        if (has_added && af[b]) { uint32_t ml = added_longest_match_at(eng, ptr + i, rlen - i, NULL); if (ml > 0) { if (!eng->added_simple) return 0; added_hit = 1; i += ml; continue; } }
        if (b < 0x80) { ++i; }
        else { all_ascii = 0; if ((b & 0xE0) == 0xC0) {
            if (i + 1 >= rlen || (ptr[i+1] & 0xC0) != 0x80 || b < 0xC2) return 0;
            uint32_t cp = ((uint32_t)(b & 0x1F) << 6) | (uint32_t)(ptr[i+1] & 0x3F);
            if (needs_nfc && (eng->bmp_cls[cp] & C_NFC_UNSAFE)) nfc_hit = 1; i += 2;
        } else if ((b & 0xF0) == 0xE0) {
            if (i + 2 >= rlen || (ptr[i+1] & 0xC0) != 0x80 || (ptr[i+2] & 0xC0) != 0x80) return 0;
            uint32_t cp = ((uint32_t)(b & 0x0F) << 12) | ((uint32_t)(ptr[i+1] & 0x3F) << 6) | (uint32_t)(ptr[i+2] & 0x3F);
            if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) return 0;
            if (needs_nfc && (eng->bmp_cls[cp] & C_NFC_UNSAFE)) nfc_hit = 1; i += 3;
        } else if ((b & 0xF8) == 0xF0 && eng->has_supp) {
            if (i + 3 >= rlen || (ptr[i+1] & 0xC0) != 0x80 || (ptr[i+2] & 0xC0) != 0x80 || (ptr[i+3] & 0xC0) != 0x80) return 0;
            uint32_t cp = ((uint32_t)(b & 0x07) << 18) | ((uint32_t)(ptr[i+1] & 0x3F) << 12) | ((uint32_t)(ptr[i+2] & 0x3F) << 6) | (uint32_t)(ptr[i+3] & 0x3F);
            if (cp < 0x10000U || cp > 0x10FFFFU) return 0;
            if (needs_nfc && (cp_cls(eng, cp) & C_NFC_UNSAFE)) nfc_hit = 1; i += 4;
        } else return 0; }
    }
    if (added_hit) return nfc_hit ? 0 : 4;
    return nfc_hit ? 2 : (all_ascii ? 3 : 1);
}
static void encode_row_with_added(const BpeEngine *eng, const uint8_t *s, uint32_t len, IntVec *out, int32_t *sc, uint32_t scc, PieceCacheSlot *pc) {
    const uint8_t *af = eng->added_first; uint32_t seg0 = 0, i = 0; int sa = 1;
    while (i < len) {
        if (af[s[i]] && (s[i] & 0xC0) != 0x80) { int32_t aid = -1; uint32_t ml = added_longest_match_at(eng, s + i, len - i, &aid);
            if (ml > 0) { if (i > seg0) { if (sa) { if (eng->dialect == 1) encode_ascii_qwen3(eng, s+seg0, i-seg0, out, sc, scc, pc); else encode_ascii_tekken(eng, s+seg0, i-seg0, out, sc, scc, pc); } else { if (eng->dialect == 1) encode_bmp_qwen3(eng, s+seg0, i-seg0, out, sc, scc, pc); else encode_bmp_tekken(eng, s+seg0, i-seg0, out, sc, scc, pc); } } vec_push(out, aid); i += ml; seg0 = i; sa = 1; continue; } }
        if (s[i] >= 0x80) sa = 0; ++i;
    }
    if (len > seg0) { if (sa) { if (eng->dialect == 1) encode_ascii_qwen3(eng, s+seg0, len-seg0, out, sc, scc, pc); else encode_ascii_tekken(eng, s+seg0, len-seg0, out, sc, scc, pc); } else { if (eng->dialect == 1) encode_bmp_qwen3(eng, s+seg0, len-seg0, out, sc, scc, pc); else encode_bmp_tekken(eng, s+seg0, len-seg0, out, sc, scc, pc); } }
}

typedef struct {
    const BpeEngine *eng;
    const uint8_t *text_buf;
    const int64_t *row_offs;
    const uint8_t *null_mask;
    uint32_t row_start;
    uint32_t row_end;
    int32_t *out_ids;
    size_t   out_ids_len;
    int32_t *out_lens;
} BpeWorkerArg;

static void *bpe_worker_fn(void *arg_ptr) {
    BpeWorkerArg *wa = (BpeWorkerArg *)arg_ptr;
    const BpeEngine *eng = wa->eng;
    uint32_t n_rows = wa->row_end - wa->row_start;
    wa->out_lens = (int32_t *)malloc((n_rows ? n_rows : 1) * sizeof(int32_t));
    IntVec vec = {0};
    size_t slice_bytes = n_rows ? (size_t)(wa->row_offs[wa->row_end] - wa->row_offs[wa->row_start]) : 0;
    vec.cap = (slice_bytes / 3) + (size_t)n_rows + 1024;
    vec.data = (int32_t *)malloc(vec.cap * sizeof(int32_t));
    int32_t scratch[256];
    PieceCacheSlot *pcache = (PieceCacheSlot *)calloc(PCACHE_SIZE, sizeof(PieceCacheSlot));
    for (uint32_t r = 0; r < n_rows; ++r) {
        uint32_t abs_r = wa->row_start + r;
        if (wa->null_mask && wa->null_mask[abs_r]) {
            wa->out_lens[r] = 0;
            continue;
        }
        int64_t s0 = wa->row_offs[abs_r];
        int64_t s1 = wa->row_offs[abs_r + 1];
        if (s1 <= s0) {
            wa->out_lens[r] = 0;
            continue;
        }
        uint32_t rlen = (uint32_t)(s1 - s0);
        const uint8_t *ptr = wa->text_buf + s0;
        int safe = row_is_c11_safe(eng, ptr, rlen);
        if (safe != 1 && safe != 3 && safe != 4) { wa->out_lens[r] = (safe == 2) ? -2 : -1; continue; }
        size_t before = vec.len;
        if (safe == 4) { encode_row_with_added(eng, ptr, rlen, &vec, scratch, 256, pcache); } else if (safe == 3) {
            if (eng->dialect == 1) encode_ascii_qwen3(eng, ptr, rlen, &vec, scratch, 256, pcache);
            else encode_ascii_tekken(eng, ptr, rlen, &vec, scratch, 256, pcache);
        } else {
            if (eng->dialect == 1) encode_bmp_qwen3(eng, ptr, rlen, &vec, scratch, 256, pcache);
            else encode_bmp_tekken(eng, ptr, rlen, &vec, scratch, 256, pcache);
        }
        if (eng->max_len_no_eos >= 0 && (int64_t)(vec.len - before) > eng->max_len_no_eos) {
            vec.len = before + (size_t)eng->max_len_no_eos;
        }
        if (eng->eos_id >= 0) {
            vec_push(&vec, eng->eos_id);
        }
        wa->out_lens[r] = (int32_t)(vec.len - before);
    }
    free(pcache);
    wa->out_ids = vec.data;
    wa->out_ids_len = vec.len;
    return NULL;
}

typedef struct {
    int32_t **chunk_ids;
    size_t   *chunk_id_lens;
    uint32_t *chunk_row_starts;
    uint32_t *chunk_row_ends;
    int32_t  *row_lens;
    uint32_t  n_chunks;
    uint32_t  n_rows;
} BpeBatchResult;

BpeBatchResult *bpe_encode_arrow_batch(
    const BpeEngine *eng,
    const uint8_t *text_buf,
    const int64_t *row_offs,
    const uint8_t *null_mask,
    uint32_t n_rows,
    uint32_t n_threads
) {
    if (n_threads < 1) n_threads = 1;
    if (n_rows == 0) n_threads = 1;
    else if (n_threads > n_rows) n_threads = n_rows;

    pthread_t *threads = (pthread_t *)malloc(n_threads * sizeof(pthread_t));
    BpeWorkerArg *args = (BpeWorkerArg *)calloc(n_threads, sizeof(BpeWorkerArg));
    int64_t base_off = row_offs[0];
    int64_t total_bytes = row_offs[n_rows] - base_off;
    uint32_t cur_start = 0;
    for (uint32_t t = 0; t < n_threads; ++t) {
        uint32_t r_end;
        if (t + 1 == n_threads) {
            r_end = n_rows;
        } else if (total_bytes > 0) {
            int64_t target = base_off + (int64_t)(((unsigned __int128)total_bytes * (t + 1)) / n_threads);
            uint32_t lo = cur_start, hi = n_rows;
            while (lo < hi) {
                uint32_t mid = lo + ((hi - lo) >> 1);
                if (row_offs[mid] < target) lo = mid + 1;
                else hi = mid;
            }
            r_end = lo;
        } else {
            r_end = (uint32_t)(((uint64_t)n_rows * (t + 1)) / n_threads);
        }
        args[t].eng = eng;
        args[t].text_buf = text_buf;
        args[t].row_offs = row_offs;
        args[t].null_mask = null_mask;
        args[t].row_start = cur_start;
        args[t].row_end = r_end;
        cur_start = r_end;
        if (n_threads == 1) bpe_worker_fn(&args[t]);
        else pthread_create(&threads[t], NULL, bpe_worker_fn, &args[t]);
    }
    if (n_threads > 1) {
        for (uint32_t t = 0; t < n_threads; ++t) pthread_join(threads[t], NULL);
    }

    BpeBatchResult *res = (BpeBatchResult *)calloc(1, sizeof(BpeBatchResult));
    res->n_chunks = n_threads;
    res->n_rows = n_rows;
    res->chunk_ids = (int32_t **)malloc(n_threads * sizeof(int32_t *));
    res->chunk_id_lens = (size_t *)malloc(n_threads * sizeof(size_t));
    res->chunk_row_starts = (uint32_t *)malloc(n_threads * sizeof(uint32_t));
    res->chunk_row_ends = (uint32_t *)malloc(n_threads * sizeof(uint32_t));
    res->row_lens = (int32_t *)malloc((n_rows ? n_rows : 1) * sizeof(int32_t));
    for (uint32_t t = 0; t < n_threads; ++t) {
        res->chunk_ids[t] = args[t].out_ids;
        res->chunk_id_lens[t] = args[t].out_ids_len;
        res->chunk_row_starts[t] = args[t].row_start;
        res->chunk_row_ends[t] = args[t].row_end;
        uint32_t cnt = args[t].row_end - args[t].row_start;
        if (cnt) memcpy(res->row_lens + args[t].row_start, args[t].out_lens, cnt * sizeof(int32_t));
        free(args[t].out_lens);
    }
    free(threads);
    free(args);
    return res;
}

typedef struct {
    const BpeBatchResult *res;
    int32_t *final_vals;
    const int32_t *fb_offsets;
    const int32_t *fb_vals;
    uint32_t chunk_idx;
    size_t dst_start;
    uint32_t fb_start;
} AssembleChunkArg;

static void *bpe_assemble_chunk_fn(void *arg_ptr) {
    AssembleChunkArg *a = (AssembleChunkArg *)arg_ptr;
    const BpeBatchResult *res = a->res;
    uint32_t t = a->chunk_idx;
    uint32_t r0 = res->chunk_row_starts[t];
    uint32_t r1 = res->chunk_row_ends[t];
    const int32_t *orig_lens = res->row_lens;
    const int32_t *c_arr = res->chunk_ids[t];
    int32_t *fv = a->final_vals;
    const int32_t *fbo = a->fb_offsets;
    const int32_t *fbv = a->fb_vals;
    size_t dp = a->dst_start, cp = 0, run = 0;
    uint32_t fp = a->fb_start;
    for (uint32_t r = r0; r < r1; ++r) {
        int32_t ln = orig_lens[r];
        if (ln > 0) {
            run += (size_t)ln;
        } else {
            if (run > 0) {
                memcpy(fv + dp, c_arr + cp, run * sizeof(int32_t));
                dp += run; cp += run; run = 0;
            }
            if (ln < 0) {
                int32_t fl = fbo[fp + 1] - fbo[fp];
                if (fl > 0) {
                    memcpy(fv + dp, fbv + fbo[fp], (size_t)fl * sizeof(int32_t));
                    dp += (size_t)fl;
                }
                ++fp;
            }
        }
    }
    if (run > 0) memcpy(fv + dp, c_arr + cp, run * sizeof(int32_t));
    return NULL;
}

void bpe_assemble_flat(
    const BpeBatchResult *res, int32_t *final_vals, const int32_t *fb_offsets, const int32_t *fb_vals
) {
    uint32_t nc = res->n_chunks;
    if (!nc) return;
    const int32_t *orig_lens = res->row_lens;
    AssembleChunkArg *aa = (AssembleChunkArg *)malloc(nc * sizeof(AssembleChunkArg));
    size_t dp = 0;
    uint32_t fp = 0;
    for (uint32_t t = 0; t < nc; ++t) {
        aa[t] = (AssembleChunkArg){res, final_vals, fb_offsets, fb_vals, t, dp, fp};
        for (uint32_t r = res->chunk_row_starts[t]; r < res->chunk_row_ends[t]; ++r) {
            int32_t ln = orig_lens[r];
            if (ln > 0) dp += (size_t)ln;
            else if (ln < 0) {
                int32_t fl = fb_offsets[fp + 1] - fb_offsets[fp];
                if (fl > 0) dp += (size_t)fl;
                ++fp;
            }
        }
    }
    if (nc == 1 || res->n_rows < 2048) {
        for (uint32_t t = 0; t < nc; ++t) bpe_assemble_chunk_fn(&aa[t]);
    } else {
        pthread_t *th = (pthread_t *)malloc(nc * sizeof(pthread_t));
        for (uint32_t t = 0; t < nc; ++t) pthread_create(&th[t], NULL, bpe_assemble_chunk_fn, &aa[t]);
        for (uint32_t t = 0; t < nc; ++t) pthread_join(th[t], NULL);
        free(th);
    }
    free(aa);
}

void bpe_free_result(BpeBatchResult *res) {
    if (!res) return;
    for (uint32_t i = 0; i < res->n_chunks; ++i) free(res->chunk_ids[i]);
    free(res->chunk_ids);
    free(res->chunk_id_lens);
    free(res->chunk_row_starts);
    free(res->chunk_row_ends);
    free(res->row_lens);
    free(res);
}

/* ======================== Parallel C11 BFD Packer ======================== */

typedef struct {
    uint32_t n_bins;
    uint32_t n_segs;
    size_t   total_tokens;
    int32_t *bin_tok_lens;
    int32_t *bin_seg_counts;
    int32_t *sl_vals;
    uint32_t *seg_row;
    uint32_t *seg_off;
    uint32_t *seg_len;
    int32_t *s_head;
    int32_t *s_next;
} BfdBatchOut;

typedef struct {
    const int32_t * const *col_offs;
    const uint8_t * const *col_vals;
    const uint32_t *elem_bytes;
    uint32_t n_cols;
    uint32_t n_rows;
    uint32_t batch_rows;
    uint32_t seq_length;
    int32_t  split_overflow;
    uint32_t b_start;
    uint32_t b_end;
    BfdBatchOut *outs;
} BfdWorkerArg;

static void pack_one_batch(const BfdWorkerArg *wa, uint32_t b_idx, BfdBatchOut *out) {
    uint32_t r0 = b_idx * wa->batch_rows;
    uint32_t r1 = r0 + wa->batch_rows;
    if (r1 > wa->n_rows) r1 = wa->n_rows;
    uint32_t seq_len = wa->seq_length;
    const int32_t *in_offs = wa->col_offs[0];

    uint32_t n_segs = 0;
    size_t total_tokens = 0;
    for (uint32_t r = r0; r < r1; ++r) {
        int32_t rl = in_offs[r + 1] - in_offs[r];
        if (rl <= 0) continue;
        if (wa->split_overflow && (uint32_t)rl > seq_len) {
            n_segs += ((uint32_t)rl + seq_len - 1) / seq_len;
            total_tokens += (size_t)rl;
        } else {
            uint32_t sl = (uint32_t)rl > seq_len ? seq_len : (uint32_t)rl;
            n_segs += 1;
            total_tokens += (size_t)sl;
        }
    }

    out->n_bins = 0;
    out->n_segs = n_segs;
    out->total_tokens = total_tokens;
    if (n_segs == 0) {
        out->bin_tok_lens = NULL;
        out->bin_seg_counts = NULL;
        out->sl_vals = NULL;
        return;
    }

    uint32_t *seg_row = (uint32_t *)malloc(n_segs * sizeof(uint32_t));
    uint32_t *seg_off = (uint32_t *)malloc(n_segs * sizeof(uint32_t));
    uint32_t *seg_len = (uint32_t *)malloc(n_segs * sizeof(uint32_t));
    uint32_t *counts  = (uint32_t *)calloc(seq_len + 1, sizeof(uint32_t));

    uint32_t sp = 0;
    for (uint32_t r = r0; r < r1; ++r) {
        int32_t rl = in_offs[r + 1] - in_offs[r];
        if (rl <= 0) continue;
        if (wa->split_overflow && (uint32_t)rl > seq_len) {
            for (uint32_t off = 0; off < (uint32_t)rl; off += seq_len) {
                uint32_t sl = (uint32_t)rl - off;
                if (sl > seq_len) sl = seq_len;
                seg_row[sp] = r;
                seg_off[sp] = off;
                seg_len[sp] = sl;
                counts[sl]++;
                sp++;
            }
        } else {
            uint32_t sl = (uint32_t)rl > seq_len ? seq_len : (uint32_t)rl;
            seg_row[sp] = r;
            seg_off[sp] = 0;
            seg_len[sp] = sl;
            counts[sl]++;
            sp++;
        }
    }

    uint32_t *starts = (uint32_t *)malloc((seq_len + 1) * sizeof(uint32_t));
    uint32_t acc = 0;
    for (uint32_t L = seq_len; L >= 1; --L) {
        starts[L] = acc;
        acc += counts[L];
    }
    uint32_t *order = (uint32_t *)malloc(n_segs * sizeof(uint32_t));
    for (uint32_t i = 0; i < n_segs; ++i) {
        order[starts[seg_len[i]]++] = i;
    }
    free(counts);
    free(starts);

    uint32_t tree_sz = 1;
    while (tree_sz < seq_len) tree_sz <<= 1;
    uint32_t *tree = (uint32_t *)calloc(2 * tree_sz, sizeof(uint32_t));
    uint32_t pos = seq_len - 1 + tree_sz;
    tree[pos] = seq_len;
    for (pos >>= 1; pos > 0; pos >>= 1) {
        uint32_t l = tree[pos << 1], r = tree[(pos << 1) | 1];
        tree[pos] = l >= r ? l : r;
    }

    int32_t *b_head = (int32_t *)malloc((seq_len + 1) * sizeof(int32_t));
    int32_t *b_tail = (int32_t *)malloc((seq_len + 1) * sizeof(int32_t));
    for (uint32_t i = 0; i <= seq_len; ++i) b_head[i] = b_tail[i] = -1;

    int32_t *b_next = (int32_t *)malloc(n_segs * sizeof(int32_t));
    int32_t *s_head = (int32_t *)malloc(n_segs * sizeof(int32_t));
    int32_t *s_tail = (int32_t *)malloc(n_segs * sizeof(int32_t));
    int32_t *s_next = (int32_t *)malloc(n_segs * sizeof(int32_t));
    uint32_t n_bins = 0;

    for (uint32_t k = 0; k < n_segs; ++k) {
        uint32_t sidx = order[k];
        uint32_t length = seg_len[sidx];
        uint32_t node = 1;
        while (node < tree_sz) {
            uint32_t lc = node << 1;
            node = tree[lc] >= length ? lc : (lc | 1);
        }
        uint32_t space = tree[node];
        int32_t bid;
        if (space < seq_len) {
            bid = b_head[space];
            b_head[space] = b_next[bid];
            if (b_head[space] < 0) {
                b_tail[space] = -1;
                uint32_t leaf = space - 1 + tree_sz;
                tree[leaf] = 0;
                for (leaf >>= 1; leaf > 0; leaf >>= 1) {
                    uint32_t l = tree[leaf << 1], r = tree[(leaf << 1) | 1];
                    uint32_t u = l >= r ? l : r;
                    if (tree[leaf] == u) break;
                    tree[leaf] = u;
                }
            }
            b_next[bid] = -1;
        } else {
            bid = (int32_t)(n_bins++);
            b_next[bid] = -1;
            s_head[bid] = -1;
            s_tail[bid] = -1;
        }
        s_next[sidx] = -1;
        if (s_tail[bid] < 0) {
            s_head[bid] = s_tail[bid] = (int32_t)sidx;
        } else {
            s_next[s_tail[bid]] = (int32_t)sidx;
            s_tail[bid] = (int32_t)sidx;
        }
        uint32_t rem = space - length;
        if (b_tail[rem] < 0) {
            b_head[rem] = b_tail[rem] = bid;
        } else {
            b_next[b_tail[rem]] = bid;
            b_tail[rem] = bid;
        }
        if (rem > 0 && tree[rem - 1 + tree_sz] == 0) {
            uint32_t leaf = rem - 1 + tree_sz;
            tree[leaf] = rem;
            for (leaf >>= 1; leaf > 0; leaf >>= 1) {
                if (tree[leaf] >= rem) break;
                tree[leaf] = rem;
            }
        }
    }

    free(order);
    free(tree);
    free(b_head);
    free(b_tail);
    free(b_next);

    out->n_bins = n_bins;
    out->bin_tok_lens = (int32_t *)malloc(n_bins * sizeof(int32_t));
    out->bin_seg_counts = (int32_t *)malloc(n_bins * sizeof(int32_t));
    out->sl_vals = (int32_t *)malloc(n_segs * sizeof(int32_t));
    uint32_t sl_pos = 0;
    for (uint32_t b = 0; b < n_bins; ++b) {
        int32_t b_toks = 0;
        int32_t b_segs = 0;
        for (int32_t s = s_head[b]; s >= 0; s = s_next[s]) {
            int32_t sl = (int32_t)seg_len[s];
            out->sl_vals[sl_pos++] = sl;
            b_toks += sl;
            b_segs += 1;
        }
        out->bin_tok_lens[b] = b_toks;
        out->bin_seg_counts[b] = b_segs;
    }
    free(s_tail);
    out->seg_row = seg_row;
    out->seg_off = seg_off;
    out->seg_len = seg_len;
    out->s_head = s_head;
    out->s_next = s_next;
}

static void *bfd_worker_fn(void *arg_ptr) {
    BfdWorkerArg *wa = (BfdWorkerArg *)arg_ptr;
    for (uint32_t b = wa->b_start; b < wa->b_end; ++b) {
        pack_one_batch(wa, b, &wa->outs[b]);
    }
    return NULL;
}

typedef struct {
    uint32_t n_bins;
    uint32_t n_segs;
    size_t   total_tokens;
    uint32_t n_cols;
    int32_t *tok_offsets;
    int32_t *sl_offsets;
    int32_t *sl_vals;
    uint8_t **col_vals;
} BfdTableResult;

typedef struct {
    uint32_t n_bins;
    uint32_t n_segs;
    size_t total_tokens;
    uint32_t n_batches;
    uint32_t n_threads;
    uint32_t *bb;
    uint32_t *bs;
    size_t *bt;
    BfdBatchOut *outs;
} BfdPlanResult;

void bfd_free_plan(BfdPlanResult *p) {
    if (!p) return;
    if (p->outs) {
        for (uint32_t b = 0; b < p->n_batches; ++b) {
            free(p->outs[b].bin_tok_lens);
            free(p->outs[b].bin_seg_counts);
            free(p->outs[b].sl_vals);
            free(p->outs[b].seg_row);
            free(p->outs[b].seg_off);
            free(p->outs[b].seg_len);
            free(p->outs[b].s_head);
            free(p->outs[b].s_next);
        }
        free(p->outs);
    }
    free(p->bb); free(p->bs); free(p->bt); free(p);
}

BfdPlanResult *bfd_pack_plan_c11(
    const int32_t *io0, uint32_t nr, uint32_t br, uint32_t sl, int32_t so, uint32_t nt
) {
    if (!nr || !br || !sl) return NULL;
    uint32_t nb = (nr + br - 1) / br;
    if (nt < 1) nt = 1;
    if (nt > nb) nt = nb;
    BfdBatchOut *outs = (BfdBatchOut *)calloc(nb, sizeof(BfdBatchOut));
    pthread_t *th = (pthread_t *)malloc(nt * sizeof(pthread_t));
    BfdWorkerArg *args = (BfdWorkerArg *)calloc(nt, sizeof(BfdWorkerArg));
    const int32_t *co_arr[1] = {io0};
    for (uint32_t t = 0; t < nt; ++t) {
        args[t] = (BfdWorkerArg){co_arr, NULL, NULL, 1, nr, br, sl, so, (nb * t) / nt, (nb * (t + 1)) / nt, outs};
        if (nt == 1) bfd_worker_fn(&args[t]);
        else pthread_create(&th[t], NULL, bfd_worker_fn, &args[t]);
    }
    if (nt > 1) { for (uint32_t t = 0; t < nt; ++t) pthread_join(th[t], NULL); }
    free(th); free(args);
    uint64_t tb = 0, ts = 0, tt = 0;
    uint32_t *bb = (uint32_t *)malloc(nb * sizeof(uint32_t));
    uint32_t *bs = (uint32_t *)malloc(nb * sizeof(uint32_t));
    size_t *bt = (size_t *)malloc(nb * sizeof(size_t));
    for (uint32_t b = 0; b < nb; ++b) {
        bb[b] = (uint32_t)tb; bs[b] = (uint32_t)ts; bt[b] = (size_t)tt;
        tb += outs[b].n_bins; ts += outs[b].n_segs; tt += outs[b].total_tokens;
    }
    BfdPlanResult *r = (BfdPlanResult *)calloc(1, sizeof(BfdPlanResult));
    r->n_batches = nb; r->n_threads = nt; r->outs = outs; r->bb = bb; r->bs = bs; r->bt = bt;
    if (tt > 0x7FFFFFFFULL || ts > 0x7FFFFFFFULL || tb > 0x7FFFFFFFULL) {
        bfd_free_plan(r); return NULL;
    }
    r->n_bins = (uint32_t)tb; r->n_segs = (uint32_t)ts; r->total_tokens = (size_t)tt;
    return r;
}

typedef struct {
    const BfdPlanResult *p;
    const int32_t * const *io;
    const uint8_t * const *iv;
    uint8_t * const *ov;
    const uint32_t *eb;
    uint32_t nc;
    int32_t *oto;
    int32_t *oso;
    int32_t *osv;
    uint32_t b0;
    uint32_t b1;
} BfdScatterArg;

static void *bfd_scatter_fn(void *vp) {
    BfdScatterArg *a = (BfdScatterArg *)vp;
    const BfdPlanResult *p = a->p;
    for (uint32_t b = a->b0; b < a->b1; ++b) {
        const BfdBatchOut *o = &p->outs[b];
        if (!o->n_bins) continue;
        uint32_t bp = p->bb[b];
        int32_t ta = (int32_t)p->bt[b], sa = (int32_t)p->bs[b];
        for (uint32_t i = 0; i < o->n_bins; ++i) {
            ta += o->bin_tok_lens[i]; sa += o->bin_seg_counts[i];
            a->oto[bp + i + 1] = ta; a->oso[bp + i + 1] = sa;
        }
        if (o->n_segs) memcpy(a->osv + p->bs[b], o->sl_vals, o->n_segs * sizeof(int32_t));
        size_t tp = p->bt[b];
        for (uint32_t bi = 0; bi < o->n_bins; ++bi) {
            for (int32_t s = o->s_head[bi]; s >= 0; s = o->s_next[s]) {
                uint32_t r = o->seg_row[s], off = o->seg_off[s], sl = o->seg_len[s];
                for (uint32_t c = 0; c < a->nc; ++c) {
                    uint32_t eb = a->eb[c];
                    size_t si = (size_t)a->io[c][r] + (size_t)off;
                    memcpy(a->ov[c] + tp * (size_t)eb, a->iv[c] + si * (size_t)eb, (size_t)sl * (size_t)eb);
                }
                tp += (size_t)sl;
            }
        }
    }
    return NULL;
}

void bfd_pack_scatter_c11(
    const BfdPlanResult *p, const int32_t * const *io, const uint8_t * const *iv,
    uint8_t * const *ov, const uint32_t *eb, uint32_t nc,
    int32_t *oto, int32_t *oso, int32_t *osv
) {
    if (!p) return;
    oto[0] = 0; oso[0] = 0;
    if (!p->n_bins) return;
    uint32_t nt = p->n_threads, nb = p->n_batches;
    pthread_t *th = (pthread_t *)malloc(nt * sizeof(pthread_t));
    BfdScatterArg *a = (BfdScatterArg *)calloc(nt, sizeof(BfdScatterArg));
    for (uint32_t t = 0; t < nt; ++t) {
        a[t] = (BfdScatterArg){p, io, iv, ov, eb, nc, oto, oso, osv, (nb * t) / nt, (nb * (t + 1)) / nt};
        if (nt == 1) bfd_scatter_fn(&a[t]);
        else pthread_create(&th[t], NULL, bfd_scatter_fn, &a[t]);
    }
    if (nt > 1) { for (uint32_t t = 0; t < nt; ++t) pthread_join(th[t], NULL); }
    free(th); free(a);
}

BfdTableResult *bfd_pack_batches_c11(
    const int32_t * const *co, const uint8_t * const *cv, const uint32_t *eb,
    uint32_t nc, uint32_t nr, uint32_t br, uint32_t sl, int32_t so, uint32_t nt
) {
    if (!nc) return NULL;
    BfdPlanResult *pl = bfd_pack_plan_c11(co[0], nr, br, sl, so, nt);
    if (!pl) return NULL;
    BfdTableResult *r = (BfdTableResult *)calloc(1, sizeof(BfdTableResult));
    r->n_bins = pl->n_bins; r->n_segs = pl->n_segs; r->total_tokens = pl->total_tokens; r->n_cols = nc;
    r->tok_offsets = (int32_t *)malloc((pl->n_bins + 1) * sizeof(int32_t));
    r->sl_offsets = (int32_t *)malloc((pl->n_bins + 1) * sizeof(int32_t));
    r->sl_vals = (int32_t *)malloc((pl->n_segs ? pl->n_segs : 1) * sizeof(int32_t));
    r->col_vals = (uint8_t **)malloc(nc * sizeof(uint8_t *));
    for (uint32_t c = 0; c < nc; ++c) {
        r->col_vals[c] = (uint8_t *)malloc((pl->total_tokens ? pl->total_tokens : 1) * (size_t)eb[c]);
    }
    bfd_pack_scatter_c11(pl, co, cv, r->col_vals, eb, nc, r->tok_offsets, r->sl_offsets, r->sl_vals);
    bfd_free_plan(pl);
    return r;
}

void bfd_free_result(BfdTableResult *res) {
    if (!res) return;
    free(res->tok_offsets);
    free(res->sl_offsets);
    free(res->sl_vals);
    if (res->col_vals) {
        for (uint32_t c = 0; c < res->n_cols; ++c) free(res->col_vals[c]);
        free(res->col_vals);
    }
    free(res);
}

static inline int hv(uint8_t c){if(c>='0'&&c<='9')return c-'0';if(c>='a'&&c<='f')return c-'a'+10;if(c>='A'&&c<='F')return c-'A'+10;return -1;}
static inline size_t sws(const uint8_t *s,size_t n,size_t p){while(p<n&&(s[p]==' '||s[p]=='\t'||s[p]=='\n'||s[p]=='\r'))++p;return p;}
static int sstr(const uint8_t *s,size_t n,size_t *pos){size_t p=*pos;if(p>=n||s[p]!='"')return -1;++p;while(p<n){uint8_t c=s[p++];if(c=='"'){*pos=p;return 0;}if(c=='\\'){if(p>=n)return -1;++p;}}return -1;}
static int sval(const uint8_t *s,size_t n,size_t *pos){size_t p=sws(s,n,*pos);if(p>=n)return -1;uint8_t c=s[p];if(c=='"'){*pos=p;return sstr(s,n,pos);}if(c=='{'||c=='['){int d=1;++p;while(p<n&&d>0){uint8_t ch=s[p];if(ch=='"'){if(sstr(s,n,&p)!=0)return -1;continue;}if(ch=='{'||ch=='[')++d;else if(ch=='}'||ch==']')--d;++p;}if(d!=0)return -1;*pos=p;return 0;}while(p<n&&s[p]!=','&&s[p]!='}'&&s[p]!=']'&&s[p]>' ')++p;*pos=p;return 0;}
int bpe_find_json_spans(const uint8_t *s,size_t n,uint64_t *o){
    size_t p=sws(s,n,0),ms=0,me=0;if(p>=n||s[p]!='{')return -1;++p;
    while(p<n){p=sws(s,n,p);if(p>=n||s[p]=='}')break;size_t ks=p;if(sstr(s,n,&p)!=0)return -1;size_t ke=p;p=sws(s,n,p);if(p>=n||s[p]!=':')return -1;p=sws(s,n,p+1);size_t vs=p;if(sval(s,n,&p)!=0)return -1;if(ke-ks==7&&memcmp(s+ks,"\"model\"",7)==0){ms=vs;me=p;}p=sws(s,n,p);if(p<n&&s[p]==',')++p;}
    if(me<=ms||s[ms]!='{')return -1;uint64_t v0=0,v1=0,m0=0,m1=0;p=ms+1;
    while(p<me){p=sws(s,me,p);if(p>=me||s[p]=='}')break;size_t ks=p;if(sstr(s,me,&p)!=0)return -1;size_t ke=p;p=sws(s,me,p);if(p>=me||s[p]!=':')return -1;p=sws(s,me,p+1);size_t vs=p;if(sval(s,me,&p)!=0)return -1;if(ke-ks==7&&memcmp(s+ks,"\"vocab\"",7)==0&&s[vs]=='{'){v0=vs;v1=p;}else if(ke-ks==8&&memcmp(s+ks,"\"merges\"",8)==0&&s[vs]=='['){m0=vs;m1=p;}p=sws(s,me,p);if(p<me&&s[p]==',')++p;}
    if(v1<=v0||m1<=m0)return -1;o[0]=v0;o[1]=v1;o[2]=m0;o[3]=m1;return 0;
}
static int dec_jch(const uint8_t *s,size_t n,size_t *pos,uint32_t *cp){
    size_t p=*pos;uint8_t c=s[p];
    if(c<0x80&&c!='\\'){*cp=c;*pos=p+1;return 0;}
    if(c=='\\'){++p;if(p>=n)return -1;uint8_t e=s[p++];
        if(e=='"')*cp='"';else if(e=='\\')*cp='\\';else if(e=='/')*cp='/';else if(e=='b')*cp=8;else if(e=='f')*cp=12;else if(e=='n')*cp=10;else if(e=='r')*cp=13;else if(e=='t')*cp=9;
        else if(e=='u'){if(p+4>n)return -1;int h0=hv(s[p]),h1=hv(s[p+1]),h2=hv(s[p+2]),h3=hv(s[p+3]);if(h0<0||h1<0||h2<0||h3<0)return -1;*cp=(uint32_t)((h0<<12)|(h1<<8)|(h2<<4)|h3);p+=4;if(*cp>=0xD800&&*cp<=0xDFFF)return -1;}
        else return -1;*pos=p;return 0;}
    if((c&0xE0)==0xC0){if(p+1>=n||(s[p+1]&0xC0)!=0x80)return -1;*cp=((uint32_t)(c&0x1F)<<6)|(uint32_t)(s[p+1]&0x3F);*pos=p+2;return 0;}
    return -1;
}
static int dec_bl(const uint8_t *s,size_t n,size_t *pos,const int16_t *u2b,uint8_t *out,uint32_t cap,uint32_t *ol){
    size_t p=*pos;if(p>=n||s[p]!='"')return -1;++p;uint32_t w=0;
    while(p<n){if(s[p]=='"'){*pos=p+1;*ol=w;return 0;}uint32_t cp;if(dec_jch(s,n,&p,&cp)!=0)return -1;if(cp>=324||u2b[cp]<0||w>=cap)return -1;out[w++]=(uint8_t)u2b[cp];}
    return -1;
}
static int dec_pair(const uint8_t *s,size_t n,size_t *pos,const int16_t *u2b,uint8_t *oa,uint32_t ca,uint32_t *la,uint8_t *ob,uint32_t cb,uint32_t *lb){
    size_t p=*pos;if(p>=n||s[p]!='"')return -1;++p;uint32_t wa=0,wb=0;int inb=0;
    while(p<n){if(s[p]=='"'){if(!inb)return -1;*pos=p+1;*la=wa;*lb=wb;return 0;}if(s[p]==' '&&!inb){inb=1;++p;continue;}uint32_t cp;if(dec_jch(s,n,&p,&cp)!=0)return -1;if(cp>=324||u2b[cp]<0)return -1;if(!inb){if(wa>=ca)return -1;oa[wa++]=(uint8_t)u2b[cp];}else{if(wb>=cb)return -1;ob[wb++]=(uint8_t)u2b[cp];}}
    return -1;
}
BpeEngine *bpe_create_from_json_slices(const uint8_t *vj,size_t vl,const uint8_t *mj,size_t ml,const uint8_t *ap,uint32_t apl,const uint32_t *ao,const uint32_t *al,uint32_t na,const uint8_t *bmp,int32_t eos,int32_t igm,int32_t cap,int32_t dial,int32_t nfc){
    if(!vj||vl<2||vj[0]!='{'||!mj||ml<2||mj[0]!='[')return NULL;
    int16_t u2b[324];for(int i=0;i<324;++i)u2b[i]=-1;int ex=0;
    for(int b=0;b<256;++b){if((b>=33&&b<=126)||(b>=161&&b<=172)||(b>=174&&b<=255))u2b[b]=(int16_t)b;else u2b[256+ex++]=(int16_t)b;}
    BpeEngine *e=(BpeEngine*)calloc(1,sizeof(BpeEngine));if(!e)return NULL;
    e->pool=(uint8_t*)malloc(vl+64);if(!e->pool){free(e);return NULL;}
    memcpy(e->bmp_cls,bmp,65536);for(int i=0;i<256;++i)e->byte_ids[i]=-1;
    e->eos_id=eos;e->ignore_merges=igm;e->max_len_no_eos=cap;e->dialect=dial;e->needs_nfc=nfc;
    uint32_t vcap=524288U;e->vmask=vcap-1;e->vslots=(VocabSlot*)calloc(vcap,sizeof(VocabSlot));if(!e->vslots){bpe_free(e);return NULL;}
    size_t p=1;uint32_t pp=0,nv=0;
    while(p<vl){p=sws(vj,vl,p);if(p>=vl){bpe_free(e);return NULL;}if(vj[p]=='}')break;uint32_t tl=0;
        if(dec_bl(vj,vl,&p,u2b,e->pool+pp,(uint32_t)(vl+64-pp),&tl)!=0){bpe_free(e);return NULL;}
        p=sws(vj,vl,p);if(p>=vl||vj[p]!=':'){bpe_free(e);return NULL;}p=sws(vj,vl,p+1);
        if(p>=vl||vj[p]<'0'||vj[p]>'9'){bpe_free(e);return NULL;}int32_t tid=0;while(p<vl&&vj[p]>='0'&&vj[p]<='9')tid=tid*10+(int32_t)(vj[p++]-'0');
        if((nv+1)*3>=vcap){uint32_t nc=vcap<<1;VocabSlot *ns=(VocabSlot*)calloc(nc,sizeof(VocabSlot));if(!ns){bpe_free(e);return NULL;}uint32_t nm=nc-1;for(uint32_t i=0;i<vcap;++i)if(e->vslots[i].hash){uint32_t ix=(uint32_t)e->vslots[i].hash&nm;while(ns[ix].hash)ix=(ix+1)&nm;ns[ix]=e->vslots[i];}free(e->vslots);e->vslots=ns;vcap=nc;e->vmask=nm;}
        uint64_t h=fast_piece_hash(e->pool+pp,tl);uint32_t ix=(uint32_t)h&e->vmask;while(e->vslots[ix].hash)ix=(ix+1)&e->vmask;
        e->vslots[ix]=(VocabSlot){h,pp,tl,tid};if(tl==1)e->byte_ids[e->pool[pp]]=tid;pp+=tl;++nv;p=sws(vj,vl,p);if(p<vl&&vj[p]==',')++p;}
    for(int i=0;i<256;++i)if(e->byte_ids[i]<0){bpe_free(e);return NULL;}
    uint32_t mcap=1048576U;e->mmask=mcap-1;e->mslots=(MergeSlot*)malloc(mcap*sizeof(MergeSlot));if(!e->mslots){bpe_free(e);return NULL;}
    memset(e->mslots, 0xFF, (size_t)mcap * sizeof(MergeSlot));
    uint8_t ba[1024],bb[1024],bab[2048];size_t mp=1;uint32_t rk=0;
    while(mp<ml){mp=sws(mj,ml,mp);if(mp>=ml){bpe_free(e);return NULL;}if(mj[mp]==']')break;uint32_t la=0,lb=0;
        if(mj[mp]=='['){mp=sws(mj,ml,mp+1);if(dec_bl(mj,ml,&mp,u2b,ba,1024,&la)!=0){bpe_free(e);return NULL;}mp=sws(mj,ml,mp);if(mp>=ml||mj[mp]!=','){bpe_free(e);return NULL;}mp=sws(mj,ml,mp+1);if(dec_bl(mj,ml,&mp,u2b,bb,1024,&lb)!=0){bpe_free(e);return NULL;}mp=sws(mj,ml,mp);if(mp>=ml||mj[mp]!=']'){bpe_free(e);return NULL;}++mp;}
        else if(mj[mp]=='"'){if(dec_pair(mj,ml,&mp,u2b,ba,1024,&la,bb,1024,&lb)!=0){bpe_free(e);return NULL;}}
        else{bpe_free(e);return NULL;}
        int32_t ia=vocab_lookup(e,ba,la),ib=vocab_lookup(e,bb,lb);if(ia<0||ib<0||la+lb>2048){bpe_free(e);return NULL;}
        memcpy(bab,ba,la);memcpy(bab+la,bb,lb);int32_t io=vocab_lookup(e,bab,la+lb);if(io<0){bpe_free(e);return NULL;}
        if((rk+1)*3>=mcap){uint32_t nc=mcap<<1;MergeSlot *ns=(MergeSlot*)malloc(nc*sizeof(MergeSlot));if(!ns){bpe_free(e);return NULL;}for(uint32_t i=0;i<nc;++i)ns[i].key=0xFFFFFFFFFFFFFFFFULL;uint32_t nm=nc-1;for(uint32_t i=0;i<mcap;++i)if(e->mslots[i].key!=0xFFFFFFFFFFFFFFFFULL){uint32_t ix=(uint32_t)mix64(e->mslots[i].key)&nm;while(ns[ix].key!=0xFFFFFFFFFFFFFFFFULL)ix=(ix+1)&nm;ns[ix]=e->mslots[i];}free(e->mslots);e->mslots=ns;mcap=nc;e->mmask=nm;}
        uint64_t k=((uint64_t)(uint32_t)ia<<32)|(uint32_t)ib;uint32_t ix=(uint32_t)mix64(k)&e->mmask;while(e->mslots[ix].key!=0xFFFFFFFFFFFFFFFFULL)ix=(ix+1)&e->mmask;
        e->mslots[ix]=(MergeSlot){k,rk,io};++rk;mp=sws(mj,ml,mp);if(mp<ml&&mj[mp]==',')++mp;}
    e->n_added=na;e->added_min_len=0xFFFFFFFFU;e->added_max_len=0;
    if(na>0){e->added_pool=(uint8_t*)malloc(apl?apl:1);if(!e->added_pool){bpe_free(e);return NULL;}if(apl)memcpy(e->added_pool,ap,apl);uint32_t ac=1;while(ac<na*4)ac<<=1;e->amask=ac-1;e->aslots=(AddedSlot*)calloc(ac,sizeof(AddedSlot));if(!e->aslots){bpe_free(e);return NULL;}
        for(uint32_t i=0;i<na;++i){uint32_t ln=al[i];if(!ln)continue;const uint8_t *q=e->added_pool+ao[i];e->added_first[q[0]]=1;if(ln>=2){uint32_t b2=((uint32_t)q[0]<<8)|q[1];e->added_bloom2[b2>>3]|=(uint8_t)(1U<<(b2&7));}if(ln<e->added_min_len)e->added_min_len=ln;if(ln>e->added_max_len)e->added_max_len=ln;uint64_t h=fnv1a_64(q,ln);uint32_t ix=(uint32_t)h&e->amask;while(e->aslots[ix].hash)ix=(ix+1)&e->amask;e->aslots[ix]=(AddedSlot){h,ao[i],ln};}}
    uint32_t extra_added = 0;
    for (uint32_t i = 0; i < na; ++i) {
        if (al[i] && vocab_lookup(e, e->added_pool + ao[i], al[i]) < 0) ++extra_added;
    }
    e->total_vocab_size = (int32_t)(nv + extra_added);
    return e;
}
int32_t bpe_total_vocab_size(const BpeEngine *eng) { return eng ? eng->total_vocab_size : -1; }

"""


class _BpeBatchResultC(ctypes.Structure):
    _fields_ = [
        ("chunk_ids", ctypes.POINTER(ctypes.POINTER(ctypes.c_int32))),
        ("chunk_id_lens", ctypes.POINTER(ctypes.c_size_t)),
        ("chunk_row_starts", ctypes.POINTER(ctypes.c_uint32)),
        ("chunk_row_ends", ctypes.POINTER(ctypes.c_uint32)),
        ("row_lens", ctypes.POINTER(ctypes.c_int32)),
        ("n_chunks", ctypes.c_uint32),
        ("n_rows", ctypes.c_uint32),
    ]


class _BfdPlanResultC(ctypes.Structure):
    _fields_ = [
        ("n_bins", ctypes.c_uint32),
        ("n_segs", ctypes.c_uint32),
        ("total_tokens", ctypes.c_size_t),
        ("n_batches", ctypes.c_uint32),
        ("n_threads", ctypes.c_uint32),
        ("bb", ctypes.c_void_p),
        ("bs", ctypes.c_void_p),
        ("bt", ctypes.c_void_p),
        ("outs", ctypes.c_void_p),
    ]


class _BfdTableResultC(ctypes.Structure):
    _fields_ = [
        ("n_bins", ctypes.c_uint32),
        ("n_segs", ctypes.c_uint32),
        ("total_tokens", ctypes.c_size_t),
        ("n_cols", ctypes.c_uint32),
        ("tok_offsets", ctypes.POINTER(ctypes.c_int32)),
        ("sl_offsets", ctypes.POINTER(ctypes.c_int32)),
        ("sl_vals", ctypes.POINTER(ctypes.c_int32)),
        ("col_vals", ctypes.POINTER(ctypes.c_void_p)),
    ]


_LIB_LOCK = threading.Lock()
_LIB_LOADED = False
_LIB: ctypes.CDLL | None = None
_BMP_CLS_TABLE: np.ndarray | None = None
_U2B_TRANS: dict[int, str] | None = None


def _byte_level_u2b_trans() -> dict[int, str]:
    global _U2B_TRANS
    if _U2B_TRANS is None:
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        extra = 0
        for byte_val in range(256):
            if byte_val not in bs:
                bs.append(byte_val)
                cs.append(256 + extra)
                extra += 1
        _U2B_TRANS = str.maketrans({chr(c): chr(b) for b, c in zip(bs, cs, strict=True)})
    return _U2B_TRANS


def _bmp_class_table() -> np.ndarray:
    global _BMP_CLS_TABLE
    if _BMP_CLS_TABLE is None:
        comp_second: set[int] = set()
        decomp_fn = unicodedata.decomposition
        for cp_all in range(0x110000):
            decomp = decomp_fn(chr(cp_all))
            if decomp and not decomp.startswith("<"):
                parts = decomp.split()
                if len(parts) == 2:
                    comp_second.add(int(parts[1], 16))
        table = np.zeros(65536, dtype=np.uint8)
        cat_fn, comb_fn, norm_fn, ws = (
            unicodedata.category,
            unicodedata.combining,
            unicodedata.normalize,
            _BMP_WHITE_SPACE,
        )
        for cp in range(65536):
            ch = chr(cp)
            cat = cat_fn(ch)
            flags = (
                1
                if cat in ("Lu", "Lt")
                else (
                    2
                    if cat == "Ll"
                    else (4 if cat in ("Lm", "Lo") else (8 if cat[0] == "M" else (16 if cat[0] == "N" else 0)))
                )
            )
            if cp in ws:
                flags |= 32
            if cp in (10, 13):
                flags |= 64
            if cp >= 0x80:
                nfd = norm_fn("NFD", ch)
                if (
                    (0x1100 <= cp <= 0x11FF)
                    or comb_fn(ch) != 0
                    or norm_fn("NFC", ch) != ch
                    or cp in comp_second
                    or comb_fn(nfd[0]) != 0
                    or ord(nfd[0]) in comp_second
                ):
                    flags |= 128
            table[cp] = flags
        _BMP_CLS_TABLE = table
    return _BMP_CLS_TABLE


def load_native_lib() -> ctypes.CDLL | None:
    """Lazily compile and load the C11 library inside a temporary directory unlinked immediately after dlopen."""
    global _LIB_LOADED, _LIB
    if _LIB_LOADED:
        return _LIB
    with _LIB_LOCK:
        if _LIB_LOADED:
            return _LIB
        if not sys.platform.startswith("linux"):
            _LIB_LOADED = True
            return None
        gcc = shutil.which("gcc")
        if not gcc:
            _LIB_LOADED = True
            return None
        try:
            with tempfile.TemporaryDirectory(prefix="halo_native_ops_") as td:
                so_path = Path(td) / "libhalo_native_ops.so"
                i1 = _C_SOURCE.index("BpeEngine *bpe_create(")
                i2 = _C_SOURCE.index("typedef struct {\n    int32_t *data;")
                i3 = _C_SOURCE.index("/* ======================== Parallel C11 BFD Packer")
                i4 = _C_SOURCE.index("static inline int hv(uint8_t c)")
                (Path(td) / "h.h").write_text(_C_SOURCE[:i1] + "\nvoid bpe_free(BpeEngine *eng);\n", encoding="utf-8")
                (Path(td) / "u1.c").write_text('#include "h.h"\n' + _C_SOURCE[i1:i2] + "\n" + _C_SOURCE[i4:], encoding="utf-8")
                (Path(td) / "u2.c").write_text('#include "h.h"\n' + _C_SOURCE[i2:i3], encoding="utf-8")
                (Path(td) / "u3.c").write_text('#include "h.h"\n' + _C_SOURCE[i3:i4], encoding="utf-8")
                def _par_cc(flags):
                    ps = [subprocess.Popen([gcc, *f, "-pipe", "-fPIC", "-c", str(Path(td)/s), "-o", str(Path(td)/o)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                          for f, s, o in ((["-O2"], "u1.c", "u1.o"), (flags, "u2.c", "u2.o"), (flags, "u3.c", "u3.o"))]
                    for p in ps:
                        _, err = p.communicate()
                        if p.returncode != 0:
                            raise subprocess.CalledProcessError(p.returncode, gcc, stderr=err)
                    subprocess.run([gcc, "-shared", "-fPIC", "-pthread", str(Path(td)/"u1.o"), str(Path(td)/"u2.o"), str(Path(td)/"u3.o"), "-o", str(so_path)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                try:
                    _par_cc(["-O3", "-march=native"])
                except subprocess.CalledProcessError:
                    _par_cc(["-O3"])
                lib = ctypes.CDLL(str(so_path))
        except (OSError, subprocess.SubprocessError) as exc:
            detail = exc.stderr.strip() if isinstance(exc, subprocess.CalledProcessError) and exc.stderr else str(exc)
            logger.warning("Native C11 text ops unavailable; falling back to Python/HF: %s", detail)
            _LIB_LOADED = True
            return None

        lib.bpe_create.restype = ctypes.c_void_p
        lib.bpe_create.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        lib.bpe_free.argtypes = [ctypes.c_void_p]
        lib.bpe_encode_arrow_batch.restype = ctypes.POINTER(_BpeBatchResultC)
        lib.bpe_encode_arrow_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.bpe_assemble_flat.argtypes = [
            ctypes.POINTER(_BpeBatchResultC),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.bpe_free_result.argtypes = [ctypes.POINTER(_BpeBatchResultC)]

        lib.bfd_pack_batches_c11.restype = ctypes.POINTER(_BfdTableResultC)
        lib.bfd_pack_batches_c11.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_uint32,
        ]
        lib.bfd_free_result.argtypes = [ctypes.POINTER(_BfdTableResultC)]
        lib.bpe_find_json_spans.restype = ctypes.c_int
        lib.bpe_find_json_spans.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        lib.bpe_create_from_json_slices.restype = ctypes.c_void_p
        lib.bpe_create_from_json_slices.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
        lib.bpe_total_vocab_size.restype = ctypes.c_int32
        lib.bpe_total_vocab_size.argtypes = [ctypes.c_void_p]
        lib.bpe_set_supp_ranges.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ]
        lib.bpe_set_needs_nfc.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.bpe_set_runtime.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
        lib.bpe_set_added_ids.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32]
        lib.bfd_pack_plan_c11.restype = ctypes.POINTER(_BfdPlanResultC)
        lib.bfd_pack_plan_c11.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint32,
        ]
        lib.bfd_pack_scatter_c11.argtypes = [
            ctypes.POINTER(_BfdPlanResultC), ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.bfd_free_plan.argtypes = [ctypes.POINTER(_BfdPlanResultC)]
        _LIB = lib
        _LIB_LOADED = True
        return _LIB


def parse_bpe_config(backend: Any) -> tuple[dict[str, Any], int, int] | None:
    """Return ``(cfg, dialect, needs_nfc)`` when ``backend`` matches a verified ByteLevel BPE contract."""
    try:
        cfg = json.loads(backend.to_str())
    except (AttributeError, TypeError, ValueError):
        return None
    norm = cfg.get("normalizer")
    if norm is None:
        needs_nfc = 0
    elif norm == {"type": "NFC"}:
        needs_nfc = 1
    else:
        return None
    model = cfg.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        return None
    if model.get("dropout") not in (None, 0, 0.0) or model.get("byte_fallback") or model.get("fuse_unk"):
        return None
    if model.get("continuing_subword_prefix") not in (None, "") or model.get("end_of_word_suffix") not in (None, ""):
        return None
    pre = cfg.get("pre_tokenizer")
    if not isinstance(pre, dict) or pre.get("type") != "Sequence":
        return None
    steps = pre.get("pretokenizers")
    if not isinstance(steps, list) or len(steps) != 2:
        return None
    split_step, byte_step = steps
    if (
        split_step.get("type") != "Split"
        or split_step.get("behavior") != "Isolated"
        or split_step.get("invert") is not False
    ):
        return None
    pat = split_step.get("pattern")
    if pat == {"Regex": _TEKKEN_REGEX}:
        dialect = _DIALECT_TEKKEN
    elif pat == {"Regex": _QWEN3_REGEX}:
        dialect = _DIALECT_QWEN3
    else:
        return None
    if (
        byte_step.get("type") != "ByteLevel"
        or byte_step.get("add_prefix_space") is not False
        or byte_step.get("use_regex") is not False
    ):
        return None
    added = cfg.get("added_tokens") or []
    if not all(isinstance(e, dict) and isinstance(e.get("content"), str) and e["content"] for e in added):
        return None
    if not isinstance(model.get("vocab"), dict) or not isinstance(model.get("merges"), list):
        return None
    return cfg, dialect, needs_nfc


def _encode_fallback_rows(
    text_arr: pa.Array,
    fb_indices: np.ndarray,
    backend: Any,
    eos_id: int | None,
    append_eos: bool,
    truncate: bool,
    max_length: int,
    workers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fb_texts = text_arr.take(pa.array(fb_indices, type=pa.int32())).to_pylist()
    add_eos = append_eos and eos_id is not None
    cap = (max(0, max_length - 1) if add_eos else max(0, max_length)) if truncate else None

    def _encode_slice(start: int) -> list[list[int]]:
        encs = backend.encode_batch_fast(fb_texts[start : start + 64], add_special_tokens=False)
        out: list[list[int]] = []
        for enc in encs:
            ids = enc.ids
            if cap is not None and len(ids) > cap:
                del ids[cap:]
            if add_eos:
                ids.append(eos_id)
            out.append(ids)
        return out

    starts = list(range(0, len(fb_texts), 64))
    if workers <= 1 or len(starts) <= 1:
        nested = [_encode_slice(st) for st in starts]
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(starts))) as pool:
            nested = list(pool.map(_encode_slice, starts))
    rows = [ids for block in nested for ids in block]
    fb_lens = np.fromiter((len(r) for r in rows), dtype=np.int32, count=len(rows))
    fb_offsets = np.empty(len(rows) + 1, dtype=np.int32)
    fb_offsets[0] = 0
    np.cumsum(fb_lens, out=fb_offsets[1:])
    fb_vals = np.fromiter((tok for r in rows for tok in r), dtype=np.int32, count=int(fb_offsets[-1]))
    return fb_lens, fb_offsets, fb_vals


def tokenize_arrow_bpe_c11(
    text_column: pa.ChunkedArray,
    backend: Any,
    *,
    eos_id: int | None,
    append_eos: bool,
    truncate: bool,
    max_length: int,
    workers: int,
) -> tuple[pa.ListArray, int] | None:
    """Encode an Arrow string column with the compiled C11 Tekken/Qwen3 ByteLevel BPE kernel, returning ``None`` to fall back."""
    if not (pa.types.is_string(text_column.type) or pa.types.is_large_string(text_column.type)):
        return None
    parsed = parse_bpe_config(backend)
    if parsed is None:
        return None
    cfg, dialect, needs_nfc = parsed
    lib = load_native_lib()
    if lib is None:
        return None

    model = cfg["model"]
    vocab: dict[str, int] = model["vocab"]
    merges: list[Any] = model["merges"]
    added: list[dict[str, Any]] = cfg.get("added_tokens") or []
    u2b_trans = _byte_level_u2b_trans()

    valid_chars = frozenset(chr(k) for k in u2b_trans)
    if not set("".join(vocab)).issubset(valid_chars):
        return None
    v_items = list(vocab.items())
    n_vocab = len(v_items)
    raw_vocab = [token.translate(u2b_trans).encode("latin1") for token, _ in v_items]
    v_lens = np.fromiter((len(b) for b in raw_vocab), dtype=np.uint32, count=n_vocab)
    v_offs = np.empty(max(1, n_vocab), dtype=np.uint32)
    v_offs[0] = 0
    if n_vocab > 1:
        np.cumsum(v_lens[:-1], out=v_offs[1:])
    v_ids = np.fromiter((tid for _, tid in v_items), dtype=np.int32, count=n_vocab)
    pool_bytes = b"".join(raw_vocab)
    pool_np = np.frombuffer(pool_bytes, dtype=np.uint8)
    byte_ids = np.full(256, -1, dtype=np.int32)
    for raw, tid in zip(raw_vocab, v_ids.tolist(), strict=True):
        if len(raw) == 1:
            byte_ids[raw[0]] = tid
    if int(byte_ids.min()) < 0:
        return None

    n_merges = len(merges)
    try:
        if n_merges and isinstance(merges[0], list):
            m_a = np.fromiter((vocab[a] for a, _ in merges), dtype=np.int32, count=n_merges)
            m_b = np.fromiter((vocab[b] for _, b in merges), dtype=np.int32, count=n_merges)
            m_out = np.fromiter((vocab[a + b] for a, b in merges), dtype=np.int32, count=n_merges)
        else:
            split_m = [m.split(" ", 1) for m in merges]
            m_a = np.fromiter((vocab[a] for a, _ in split_m), dtype=np.int32, count=n_merges)
            m_b = np.fromiter((vocab[b] for _, b in split_m), dtype=np.int32, count=n_merges)
            m_out = np.fromiter((vocab[a + b] for a, b in split_m), dtype=np.int32, count=n_merges)
    except (KeyError, ValueError):
        return None

    a_raw = [entry["content"].encode("utf-8") for entry in added]
    n_added = len(a_raw)
    a_lens = np.fromiter((len(b) for b in a_raw), dtype=np.uint32, count=n_added)
    a_offs = np.empty(max(1, n_added), dtype=np.uint32)
    a_offs[0] = 0
    if n_added > 1:
        np.cumsum(a_lens[:-1], out=a_offs[1:])
    a_pool_bytes = b"".join(a_raw)
    a_pool_np = np.frombuffer(a_pool_bytes, dtype=np.uint8)

    try:
        text_arr = text_column.chunk(0) if text_column.num_chunks == 1 else text_column.combine_chunks()
    except pa.ArrowCapacityError:
        return None
    n_rows = len(text_arr)
    if n_rows == 0:
        return pa.array([], type=pa.list_(pa.int32())), 0
    buffers = text_arr.buffers()
    if pa.types.is_string(text_arr.type):
        offsets_np = np.frombuffer(buffers[1], dtype=np.int32)[text_arr.offset : text_arr.offset + n_rows + 1].astype(
            np.int64, copy=True
        )
    else:
        offsets_np = np.ascontiguousarray(
            np.frombuffer(buffers[1], dtype=np.int64)[text_arr.offset : text_arr.offset + n_rows + 1]
        )
    buf_np = np.frombuffer(buffers[2], dtype=np.uint8) if buffers[2] is not None else np.empty(0, dtype=np.uint8)
    null_mask_np = (
        np.ascontiguousarray(text_arr.is_null().to_numpy(zero_copy_only=False), dtype=np.uint8)
        if text_arr.null_count > 0
        else None
    )

    add_eos = append_eos and eos_id is not None
    c_eos_id = int(eos_id) if add_eos else -1
    c_cap = (max(0, max_length - 1) if add_eos else max(0, max_length)) if truncate else -1
    ignore_merges = 1 if model.get("ignore_merges", False) else 0
    bmp_cls = _bmp_class_table()

    eng = lib.bpe_create(
        pool_np.ctypes.data if len(pool_bytes) else 0,
        len(pool_bytes),
        v_offs.ctypes.data,
        v_lens.ctypes.data if n_vocab else 0,
        v_ids.ctypes.data if n_vocab else 0,
        n_vocab,
        m_a.ctypes.data if n_merges else 0,
        m_b.ctypes.data if n_merges else 0,
        m_out.ctypes.data if n_merges else 0,
        n_merges,
        a_pool_np.ctypes.data if len(a_pool_bytes) else 0,
        len(a_pool_bytes),
        a_offs.ctypes.data,
        a_lens.ctypes.data if n_added else 0,
        n_added,
        bmp_cls.ctypes.data,
        byte_ids.ctypes.data,
        c_eos_id,
        ignore_merges,
        c_cap,
        dialect,
        needs_nfc,
    )
    if not eng:
        return None
    res_ptr = None
    try:
        res_ptr = lib.bpe_encode_arrow_batch(
            eng,
            buf_np.ctypes.data if len(buf_np) else 0,
            offsets_np.ctypes.data,
            null_mask_np.ctypes.data if null_mask_np is not None else 0,
            n_rows,
            max(1, int(workers)),
        )
        res = res_ptr.contents
        row_lens = np.ctypeslib.as_array(res.row_lens, shape=(n_rows,)).copy()
        fb_indices = np.flatnonzero(row_lens < 0).astype(np.int32)
        if len(fb_indices) > 0:
            fb_lens, fb_offsets, fb_vals = _encode_fallback_rows(
                text_arr, fb_indices, backend, eos_id, append_eos, truncate, max_length, max(1, int(workers))
            )
            row_lens[fb_indices] = fb_lens
        else:
            fb_offsets = np.zeros(1, dtype=np.int32)
            fb_vals = np.empty(0, dtype=np.int32)
        kept_lens = row_lens[row_lens > 0]
        kept_len = len(kept_lens)
        if kept_len == 0:
            return pa.array([], type=pa.list_(pa.int32())), 0
        total_tokens = int(kept_lens.sum(dtype=np.int64))
        if total_tokens > 0x7FFFFFFF:
            return None
        final_offsets = np.empty(kept_len + 1, dtype=np.int32)
        final_offsets[0] = 0
        np.cumsum(kept_lens, out=final_offsets[1:])
        final_vals = np.empty(total_tokens, dtype=np.int32)
        lib.bpe_assemble_flat(
            res_ptr,
            final_vals.ctypes.data if total_tokens else 0,
            fb_offsets.ctypes.data,
            fb_vals.ctypes.data if len(fb_vals) else 0,
        )
        return (
            pa.ListArray.from_arrays(pa.array(final_offsets, type=pa.int32()), pa.array(final_vals, type=pa.int32())),
            kept_len,
        )
    finally:
        if res_ptr is not None:
            lib.bpe_free_result(res_ptr)
        lib.bpe_free(eng)


def pack_bfd_table_c11(
    table: pa.Table,
    seq_length: int,
    *,
    split_overflow: bool,
    batch_rows: int,
    workers: int,
) -> pa.Table | None:
    """Pack contiguous ``batch_rows`` batches of numeric ``list<int32|int64>`` columns in parallel C11."""
    if table.num_rows == 0 or seq_length < 1 or batch_rows < 1 or "input_ids" not in table.column_names:
        return None
    lib = load_native_lib()
    if lib is None:
        return None
    col_names = ["input_ids", *[name for name in table.column_names if name != "input_ids"]]
    arrays: list[pa.ListArray] = []
    elem_bytes_list: list[int] = []
    value_types: list[pa.DataType] = []
    for name in col_names:
        col = table.column(name)
        if not pa.types.is_list(col.type) or col.null_count:
            return None
        vt = col.type.value_type
        if vt == pa.int32():
            eb = 4
        elif vt == pa.int64():
            eb = 8
        else:
            return None
        try:
            combined = col.combine_chunks()
        except pa.ArrowCapacityError:
            return None
        if combined.values.null_count or combined.values.offset != 0:
            return None
        arrays.append(combined)
        elem_bytes_list.append(eb)
        value_types.append(vt)

    offs_arrays = [np.ascontiguousarray(arr.offsets.to_numpy(), dtype=np.int32) for arr in arrays]
    ref_lens = np.diff(offs_arrays[0])
    for offs in offs_arrays[1:]:
        if not np.array_equal(np.diff(offs), ref_lens):
            return None
    vals_arrays = [np.ascontiguousarray(arr.values.to_numpy()) for arr in arrays]
    n_cols = len(col_names)
    c_offs = (ctypes.c_void_p * n_cols)(*(o.ctypes.data for o in offs_arrays))
    c_vals = (ctypes.c_void_p * n_cols)(*(v.ctypes.data if len(v) else 0 for v in vals_arrays))
    c_eb = (ctypes.c_uint32 * n_cols)(*elem_bytes_list)
    plan_ptr = lib.bfd_pack_plan_c11(
        offs_arrays[0].ctypes.data,
        table.num_rows,
        batch_rows,
        seq_length,
        1 if split_overflow else 0,
        max(1, int(workers)),
    )
    if not plan_ptr:
        return None
    try:
        plan = plan_ptr.contents
        n_bins = int(plan.n_bins)
        n_segs = int(plan.n_segs)
        total_tokens = int(plan.total_tokens)
        tok_offs = np.empty(n_bins + 1, dtype=np.int32)
        sl_offs = np.empty(n_bins + 1, dtype=np.int32)
        sl_vals = np.empty(n_segs, dtype=np.int32)
        out_vals_np = [np.empty(total_tokens, dtype=np.int32 if eb == 4 else np.int64) for eb in elem_bytes_list]
        c_out_vals = (ctypes.c_void_p * n_cols)(*(v.ctypes.data if total_tokens else 0 for v in out_vals_np))
        lib.bfd_pack_scatter_c11(
            plan_ptr,
            c_offs,
            c_vals,
            c_out_vals,
            c_eb,
            n_cols,
            tok_offs.ctypes.data,
            sl_offs.ctypes.data,
            sl_vals.ctypes.data if n_segs else 0,
        )
        pa_tok_offs = pa.array(tok_offs, type=pa.int32())
        packed_cols: dict[str, pa.Array] = {}
        for name, vt, vals_np in zip(col_names, value_types, out_vals_np, strict=True):
            packed_cols[name] = pa.ListArray.from_arrays(pa_tok_offs, pa.array(vals_np, type=vt))
        packed_cols["seq_lengths"] = pa.ListArray.from_arrays(
            pa.array(sl_offs, type=pa.int32()), pa.array(sl_vals, type=pa.int32())
        )
        ordered = {name: packed_cols[name] for name in table.column_names}
        ordered["seq_lengths"] = packed_cols["seq_lengths"]
        return pa.table(ordered)
    finally:
        lib.bfd_free_plan(plan_ptr)


_STATIC_UNIDATA_VERSION = "15.0.0"
_STATIC_BMP_B64 = (
    "eNrtnVmypCoQQFODDz5rCbW0Xsq9HX6wjF7qk0kRUEGrqm/0O8caHNCEzGQ2VCTw/PV8/pKCZ7b9WAg7hl388XGXfSFV+WqJ"
    "gdhTH8rGZU983L8rO64MF5fzHSdLOCus2I+9xjCsG+OwBBuiBH/IrYzKhlEz8ZyWOEV5w3h9CZrzsRhCpDfH7qGOjhU438i2"
    "V9JdSlThX+a16LMAVkeTDLMH21R+hUwyfDmfFW/fuisPLcr1PnTg1z6QBNv102vLc2/yJtD6ojfey4Xdi7SpaSmumhV1ySFl"
    "Xvxn4+914mE5Ir34yfVyqjHc1hdzIPV+RC0p8P82buJX1vg4TRTKOIvgkTHkbSnSK2qvPm63T3AFkd0ou1Br+GWr9Jcjadnx"
    "w/CSFd5rXG+5nwmG3y+wrUov2sSkdrHMV1PholPAhtu0miqmlVVD/nugIF+H+cCzUbxcEf81i/6c7qdJCvn2vJgflQ22yvfm"
    "OZc/uY9znyB9kW/XQgxs2mUqvNRpWycOlKbfCTmVr2Klvupf/NeUGbrQ/3IgObNP/4n8XP8xTSbqX5X2z+IhOvH9KMdbwskS"
    "WY6U7RwT9B8Ssqbf7JUSG9H+zDUDHKi/3J/oP5EfMq/E0nVP/4s6Nvpvk7+1v6nKD8aXSv7Tefpb3K9a4Cz2j/KXMs6shfJW"
    "fl4QbP0/Na46VYSszhpNbkJ8JJZIZa9N67YCfK/Y87VR1j7QodiTHTfbJ/j5keYlPbTKd3VhDFCTf9rYkUoDIHOhR810rt3l"
    "vWcWMS2Rnyo/kSlm2dBPCBqLVVRSzZvoUn4t+/Erxm3Ipri/RF8jJI2Brzpze6/tlfDvvrGgSA7V2jZzhk5rCpvAxua270cN"
    "He3tucVte2DT/5wXNrpVUnlKtt17/l058qJ03NKIpC3makEiUuukpQxvIeYTeWOfBaBw7mLX83i8Ql4qXZJu8m79p3WSa+v9"
    "vsP6c9u+KsoWOTjePxpQwejYrFGmbHkftM9cq6Nen7/FF9brt3TBzSv9oVn/kmp26S+lDeCuUZjteHRveo7DF9XMnfafic3L"
    "m8NVYqouuo7PNfqnqg+P6nIMrhN9YQDIZIky2xJmT/3VSJ5KT5Rmg3aM96Ux3ii/t/ypWbA6H6h645e01/vbOy5wRclSdRFf"
    "hoSixPZXVd/4fHXuqYvmOa4ecXcnrIbxJy53Z2cvSNrMb0U/XP0jn/86Cy+DX4rwv9Ol9frZtrjt70F+ew+229922225q9rj"
    "wb9/h/Pn419fm/Dz1p8/z8hhORkOPzuL1yL8Ixl/tiXGYXvjwnhGMbhvkvqmWkMMceQgzsCPbldyC8Mg3/b7PW/7yW6Xm72W"
    "fYBYgI3Vbt4Jw9gzXgZ/B5t1oJvHDT4REywEPy1XoB+AF1TZqOCUD9z/N6y35Q3xRtbQwb13H2pzHy8kdV51Pd61GG7t/4s/"
    "Z7w+/rgz3WzOBijLu0/6/k/vIOycLibH/Fs8vZM9zpsqwV+Ce4Zbyd41QeBvwLg1kds609uXhjfPlwaFt4/P3r3fo72l2hZO"
    "Otuy3a1e2sovhUlpAAAAAAAAAAAAAACAnwXzPwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAHDK"
    "x99nyPNvc/3nu9Y3bdbN0/cmZmW01sk7iUUdhlbGvCZhj+Qttn1ulKdwvPkuapW8GHtM3n4dBKkDGf7t2UPlndl+V7CHzMuy"
    "WU+aVa0aQwr1/DVxpYa2uJdVL69fvff86DQ2WvefrzOM3n+fbPnG69XV58jr1L9PJJrwSuKzKJnm8silv1sDZlfYLC5Pv8os"
    "m6VXLio9TZ9eg5T6Pyhp9BXbG+VMGMw4/xl14Ogb+SHids3kBir/d96/Prbjzlm2wiXHF9NhObHJbrQPAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAXKThfvJLt/IKAAAAAAAAAAAAAAAAAAAAwD/ABAlKTcr+rDvCtkp3XueT+m6zf3xWX77LO4eZ1ptlthcPvzKF"
    "z6LAj94NVIUbpv7KnVmvUf7VK7SWd/k5+bNU8/D501Pvlrde8I81X/F8TBl22RQgted/fiBLyv4DTNuc4j9C8ULz"
)
_STATIC_SUPP_B64 = (
    "eNqd1wtwFOUBwPFvwykHiER5KCpIBQrWVyzvBEmAQHgoHlqQoiJVVAqisSjKWMqNzxNpyWinVisYtT7AqgGnioAaFFpFq0FR"
    "GbQ1oI5aH41FawtY+7u7VY6U2k43/HKbvd29b7/NXf4cWRQsUWhLbwZTToo0LaMoVLCAL0gXRaGWRrYSWkShG8cwlGGMIcUc"
    "0tTyDBsJCa9Dilrq2EzYJwolVPNjFvJzbuYuHmY1YV/jaRmFqaS5jhWEZBSStGYAgylnElOZS5p7aeRTdhJaRaET3Uizhieo"
    "5yVC6yhE7MN+tGV/2lFMRzozkHIqmMo80iymnmd5hw8IbezHJKZyOWmWEvazTj07CG2j0IMSpu7vOe6nji8I7aLQhV6UMJLx"
    "VHMldaynkVAchRYMZCSnUM3FzOZS5pPmKup4jKdooIlwgHPQi970oT+VjKCKFLOZQ5qreJh61vIsG3iOF2hgC2+wlXBgFNpz"
    "NP0YwBDKGUqaDAtYxO3U8Sbv00Ro757RjvZ8h+/SjzJOYAjlVDGWk0hxGmdyNudRTejgWIYxnJFUkWIKZ5GmjuWsYjWP8wRP"
    "sY7f05Ddt2MUHqKOlTzJZt4gdHIvKaeCSlKkuZ9HWEk94SD3n6MooYJwsLljELXU08iXtOrs95iOHEwJxzOAMk6gnAqGMozh"
    "pKhlGRvZQiNbeYu3CYd4r9CGPvSlH6WUUUWK8ZzBAm5hMXWEw7x/OY6BlFNBih9xI0sJXbzXacPxlDKYcoYxnEpGUkWKqZzP"
    "DBZQw03czC+ppbFrFLYTDo9CES1IcCB9GcJQUtRRT+hGD/eGmuOslxhzX/tRRahkum0zjIFq6mmgiTDTPaCCFKdzDvOy2y50"
    "DGnCRVE4mRTjWcRNNPIWb9NEqCbDT/38UBQ+4wtCnd//5Y5nAtOoJqzxSJoaFrOE8KJxMWVjFM5lFldwDctYzbCXXAuNTH3Z"
    "MZuicAh9GcdEpnMlt7GEO7mbpTzII6zmcdbTwJ9JvOJvD23pRFcGUkYFIxnDKVzAtdSyik18TPLVKBzBYCZSzQLu4yneYBu7"
    "6PRaFA6jPykmUs0CaljGOjbwHC8QthgPl3I1v+IOwpt+j2lDT0KjsXAo3fk2JSwibLXOACoYR802c0M9H9JEw9vWaaLx3Si8"
    "x0c0Ed7zuUID4X3XTCVjSXHxh1F4gOVEH3l/ET72+ci36EEvjqQvgyhjGFWMZiwnMZ7vcRrf53TO5Cx+wDTO5wIuYS4/Ic0N"
    "3MHd3E/4xPh3egwi5N6iUPFoUei2sijUveDnv2fDpIXP4xbyZP+wnxbpRRlDGMcUdtJXl8xlIf9ksS7ZGPfJrqJ8n/Ro1idj"
    "4z65giWso4FXW+zukyUsYxO7st2iP6ZxBTdwE7/gTlawiscZoEcmMp1rWc5q9tUbrejPIE5gYtwnl8V9cjt1bOdvBX1yGKWs"
    "LOiThoI+SdByL33SgYPpT1ncJ6PjPpkf90ktz8R98i5N2f21yMS4T2bHfXIjdYzWJQ+zvaBPelPKfE2yjAdY0axPehf0yYS4"
    "T66N++R5Pm+3Z59U7aVP5uylT1bzNO+zo/jf+6QfFQV9Miruk0u4bC99sr6gT/5Q0Cev80c+48BmfTKwoE+GcR3X8zOWsLSg"
    "Tz5gBwld0ZYDOJLj6Utpsz4Zwei4T8Yxnklxn0xjFpe233ufjGVy3Cdn/w998jueYUuH3X3ySNwna+M++VPHPftkKCOY3KxP"
    "HmMDh8Z9cjSDqTpod5+UFfTJdlrqiNZ04KCCPunPoG/ok0omc1/cJ5sL+mRb3CfvdP7mPiln1F765FaW8A9axX0yoKBPhjKL"
    "Gu7jUVrqidZxnwygjCH/oU9GMZnz+GHcJ4u4saBPbmFZl3yffN51zz45IO6TsrhPhjOZ5bzCrd2jcJE+qewZhU80SklBn0zM"
    "Po40t1rkLGbwJBv4mM9m5PtkAJVM5mwup2bm7j65mbEFfZKJ+6SWbXGfvMNf+ft1PmcXmkuN8qk22cWXdNcjfTiViUxn14oo"
    "zNQj87ieW+M+uZ1j9UnVi/k+mcFsrmIhD7KWEdpkE58y9+U9+2RCsz5ZTC13cS8PxH2yijWsa9Yn+9KGjnSJ+6SUckZQxfj/"
    "o0/uYS2vx32yk45xn/Tj5LhPLuL6uE+W8nRBnzyf7ZPN7psemcUcrqGWui27++RwjqKlFunMEfTkKC6khmPiPhnCGE7emu+T"
    "hwr6ZMe23X2yg3d1yYf8hS9ZH/fJa+/t2ScnMpnfaJM6fsux+mQICY3Qje70pDd9GEgpgxnOKMZwIilOZQKTmMwZTGEq53Au"
    "M5nN5cxjPgu4jV+zjDW01Sg7NErjPUWhVJ901Sd36pOtH1jfUeT/jS1CXfcWoUmjJPJLcXFxJpHIFCfyX5nspqgoJxFZiiyJ"
    "giW/29ffihPJZDKTzB6WiU+SPVm8W1TkjMXZs2biJ7KPyUQy40WTiUx2LZmw7gzZ7YlM7sns1mTuJLm17BPZxT7xWvYAL5vd"
    "PZPbO5PIXUUykx9Lcfb5/LmS2RfMvWomd7rskHKnSH61R3Zz9qBkvH+8OfeK+SOTudX8dWbHlbvm/BPJ3E7xhSfyQ83PYyY7"
    "ObkZSMZnyCSaLdmLS2eyS9osmXKz7Vv01bzn1/Mbivb8avavOJlbihJFRbnzfT3juTnPX3Gxa88OKrsk/tsS73K1Qf4LHJaN"
    "QA=="
)
_SUPP_RANGES_CACHE: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None


def _bmp_class_table_fast() -> np.ndarray:
    global _BMP_CLS_TABLE
    if _BMP_CLS_TABLE is not None:
        return _BMP_CLS_TABLE
    if unicodedata.unidata_version == _STATIC_UNIDATA_VERSION:
        raw = zlib.decompress(base64.b64decode(_STATIC_BMP_B64))
        if len(raw) == 65536:
            _BMP_CLS_TABLE = np.frombuffer(raw, dtype=np.uint8).copy()
            return _BMP_CLS_TABLE
    return _bmp_class_table()


def _supp_class_ranges() -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    global _SUPP_RANGES_CACHE
    if _SUPP_RANGES_CACHE is not None:
        return _SUPP_RANGES_CACHE
    if unicodedata.unidata_version != _STATIC_UNIDATA_VERSION:
        return None
    raw = zlib.decompress(base64.b64decode(_STATIC_SUPP_B64))
    n = struct.unpack("<I", raw[:4])[0]
    off = 4
    st = np.frombuffer(raw, dtype=np.uint32, count=n, offset=off).copy()
    off += n * 4
    en = np.frombuffer(raw, dtype=np.uint32, count=n, offset=off).copy()
    off += n * 4
    fl = np.frombuffer(raw, dtype=np.uint8, count=n, offset=off).copy()
    _SUPP_RANGES_CACHE = (st, en, fl)
    return _SUPP_RANGES_CACHE


def start_bg_compile() -> threading.Thread:
    """Start compiling the native C11 shared libraries on background threads."""
    threading.Thread(target=load_parquet_lib, daemon=True).start()
    t = threading.Thread(target=load_native_lib, daemon=True)
    t.start()
    return t


class _PrebuiltC11Engine:
    """In-process background-built C11 BpeEngine overlapped behind input parquet loading."""

    def __init__(self, tok_json: str) -> None:
        self.tok_json = tok_json
        self.lib: ctypes.CDLL | None = None
        self.eng: int | None = None
        self.needs_nfc: int = 0
        self.total_vocab_size: int = -1
        self.consumed: bool = False
        self._lock = threading.Lock()
        self._ready = threading.Event()
        threading.Thread(target=load_parquet_lib, daemon=True).start()
        threading.Thread(target=self._build, daemon=True).start()

    def _build(self) -> None:
        try:
            lib = load_native_lib()
            if lib is None or not Path(self.tok_json).is_file():
                return
            raw_bytes = Path(self.tok_json).read_bytes()
            parsed = _parse_contract_from_raw(lib, raw_bytes)
            if parsed is None:
                return
            cfg, dialect, needs_nfc, (v0, v1, m0, m1) = parsed
            a_raw = [entry["content"].encode("utf-8") for entry in (cfg.get("added_tokens") or [])]
            n_added = len(a_raw)
            a_lens = np.fromiter((len(b) for b in a_raw), dtype=np.uint32, count=n_added)
            a_offs = np.empty(max(1, n_added), dtype=np.uint32)
            a_offs[0] = 0
            if n_added > 1:
                np.cumsum(a_lens[:-1], out=a_offs[1:])
            a_pool_bytes = b"".join(a_raw)
            a_pool_np = np.frombuffer(a_pool_bytes, dtype=np.uint8)
            ignore_merges = 1 if cfg["model"].get("ignore_merges", False) else 0
            bmp_cls = _bmp_class_table_fast()
            rn = np.frombuffer(raw_bytes, dtype=np.uint8)
            bp = rn.ctypes.data
            eng = lib.bpe_create_from_json_slices(
                bp + v0, v1 - v0, bp + m0, m1 - m0,
                a_pool_np.ctypes.data if a_pool_bytes else 0, len(a_pool_bytes),
                a_offs.ctypes.data, a_lens.ctypes.data if n_added else 0, n_added,
                bmp_cls.ctypes.data, -1, ignore_merges, -1, dialect, needs_nfc,
            )
            if not eng:
                return
            tvs = int(lib.bpe_total_vocab_size(eng))
            ae = cfg.get('added_tokens') or []
            if ae and len(ae) == len({e['content'] for e in ae}) and all(isinstance(e.get('id'), int) and not (e.get('single_word') or e.get('lstrip') or e.get('rstrip') or e.get('normalized')) for e in ae):
                aid_np = np.fromiter((int(e['id']) for e in ae), dtype=np.int32, count=n_added)
                lib.bpe_set_added_ids(eng, a_offs.ctypes.data, a_lens.ctypes.data, aid_np.ctypes.data, n_added, 1)
            supp = _supp_class_ranges()
            if supp is not None:
                lib.bpe_set_supp_ranges(
                    eng, supp[0].ctypes.data, supp[1].ctypes.data, supp[2].ctypes.data, len(supp[0])
                )
            with self._lock:
                if self.consumed:
                    lib.bpe_free(eng)
                else:
                    self.lib = lib
                    self.eng = eng
                    self.needs_nfc = needs_nfc
                    self.total_vocab_size = tvs
        except Exception as exc:
            logger.debug("bg c11 prepare skipped: %s", exc)
        finally:
            self._ready.set()

    def pop(self) -> tuple[ctypes.CDLL, int, int, int] | None:
        self._ready.wait()
        with self._lock:
            if self.consumed or self.eng is None or self.lib is None:
                self.consumed = True
                return None
            self.consumed = True
            out = (self.lib, self.eng, self.needs_nfc, self.total_vocab_size)
            self.eng = None
            return out

    def close(self) -> None:
        with self._lock:
            self.consumed = True
            if self.eng is not None and self.lib is not None:
                self.lib.bpe_free(self.eng)
                self.eng = None

    def __del__(self) -> None:
        self.close()


def start_bg_prepare(tok_json: str) -> _PrebuiltC11Engine:
    """Compile the C11 library and build BpeEngine on a background thread during input loading."""
    return _PrebuiltC11Engine(tok_json)


def _parse_contract_from_raw(
    lib: ctypes.CDLL, raw_bytes: bytes
) -> tuple[dict[str, Any], int, int, tuple[int, int, int, int]] | None:
    rn = np.frombuffer(raw_bytes, dtype=np.uint8)
    spans = np.zeros(4, dtype=np.uint64)
    if lib.bpe_find_json_spans(rn.ctypes.data, len(raw_bytes), spans.ctypes.data) != 0:
        return None
    v0, v1, m0, m1 = (int(spans[0]), int(spans[1]), int(spans[2]), int(spans[3]))
    if v0 < m0:
        skel = raw_bytes[:v0] + b"{}" + raw_bytes[v1:m0] + b"[]" + raw_bytes[m1:]
    else:
        skel = raw_bytes[:m0] + b"[]" + raw_bytes[m1:v0] + b"{}" + raw_bytes[v1:]
    try:
        cfg = json.loads(skel)
    except ValueError:
        return None
    norm = cfg.get("normalizer")
    if norm is None:
        needs_nfc = 0
    elif norm == {"type": "NFC"}:
        needs_nfc = 1
    else:
        return None
    model = cfg.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        return None
    if model.get("dropout") not in (None, 0, 0.0) or model.get("byte_fallback") or model.get("fuse_unk"):
        return None
    if model.get("continuing_subword_prefix") not in (None, "") or model.get("end_of_word_suffix") not in (None, ""):
        return None
    pre = cfg.get("pre_tokenizer")
    if not isinstance(pre, dict) or pre.get("type") != "Sequence":
        return None
    steps = pre.get("pretokenizers")
    if not isinstance(steps, list) or len(steps) != 2:
        return None
    split_step, byte_step = steps
    if (
        split_step.get("type") != "Split"
        or split_step.get("behavior") != "Isolated"
        or split_step.get("invert") is not False
    ):
        return None
    pat = split_step.get("pattern")
    if pat == {"Regex": _TEKKEN_REGEX}:
        dialect = _DIALECT_TEKKEN
    elif pat == {"Regex": _QWEN3_REGEX}:
        dialect = _DIALECT_QWEN3
    else:
        return None
    if (
        byte_step.get("type") != "ByteLevel"
        or byte_step.get("add_prefix_space") is not False
        or byte_step.get("use_regex") is not False
    ):
        return None
    added = cfg.get("added_tokens") or []
    if not all(isinstance(e, dict) and isinstance(e.get("content"), str) and e["content"] for e in added):
        return None
    return cfg, dialect, needs_nfc, (v0, v1, m0, m1)


def _resolve_fallback_backend(backend: Any, tokenizer_json_path: str | Path | None) -> Any:
    if backend is not None:
        return backend
    if tokenizer_json_path and Path(tokenizer_json_path).is_file():
        return Tokenizer.from_file(str(tokenizer_json_path))
    return None


_orig_tokenize_arrow_bpe_c11 = tokenize_arrow_bpe_c11


def tokenize_arrow_bpe_c11(  # noqa: F811
    text_column: pa.ChunkedArray,
    backend: Any,
    *,
    eos_id: int | None,
    append_eos: bool,
    truncate: bool,
    max_length: int,
    workers: int,
    tokenizer_json_path: str | Path | None = None,
    tokenizer_owner: Any = None,
) -> tuple[pa.ListArray, int] | None:
    """Encode an Arrow string column with C11 direct-JSON Tekken/Qwen3 ByteLevel BPE and automatic fallback."""
    if not (pa.types.is_string(text_column.type) or pa.types.is_large_string(text_column.type)):
        return None
    try:
        text_arr = text_column.chunk(0) if text_column.num_chunks == 1 else text_column.combine_chunks()
    except pa.ArrowCapacityError:
        return None
    n_rows = len(text_arr)
    if n_rows == 0:
        return pa.array([], type=pa.list_(pa.int32())), 0
    buffers = text_arr.buffers()
    if pa.types.is_string(text_arr.type):
        offsets_np = np.frombuffer(buffers[1], dtype=np.int32)[text_arr.offset : text_arr.offset + n_rows + 1].astype(
            np.int64, copy=True
        )
    else:
        offsets_np = np.ascontiguousarray(
            np.frombuffer(buffers[1], dtype=np.int64)[text_arr.offset : text_arr.offset + n_rows + 1]
        )
    buf_np = np.frombuffer(buffers[2], dtype=np.uint8) if buffers[2] is not None else np.empty(0, dtype=np.uint8)
    null_mask_np = (
        np.ascontiguousarray(text_arr.is_null().to_numpy(zero_copy_only=False), dtype=np.uint8)
        if text_arr.null_count > 0
        else None
    )

    add_eos = append_eos and eos_id is not None
    c_eos_id = int(eos_id) if add_eos else -1
    c_cap = (max(0, max_length - 1) if add_eos else max(0, max_length)) if truncate else -1
    holder = getattr(tokenizer_owner, "_c11_prebuilt_engine", None) if tokenizer_owner is not None else None
    prebuilt = holder.pop() if holder is not None else None
    if prebuilt is not None:
        lib, eng, needs_nfc, tvs = prebuilt
        lib.bpe_set_runtime(eng, c_eos_id, c_cap)
        if tokenizer_owner is not None and hasattr(tokenizer_owner, "_vocab_size") and tvs > 0:
            tokenizer_owner._vocab_size = tvs
    else:
        lib = load_native_lib()
        if lib is None:
            return None
        if tokenizer_json_path and Path(tokenizer_json_path).is_file():
            raw_bytes = Path(tokenizer_json_path).read_bytes()
        elif backend is not None:
            try:
                raw_bytes = backend.to_str().encode("utf-8")
            except (AttributeError, TypeError, ValueError):
                return None
        else:
            return None
        parsed = _parse_contract_from_raw(lib, raw_bytes)
        if parsed is None:
            return None
        cfg, dialect, needs_nfc, (v0, v1, m0, m1) = parsed
        a_raw = [entry["content"].encode("utf-8") for entry in (cfg.get("added_tokens") or [])]
        n_added = len(a_raw)
        a_lens = np.fromiter((len(b) for b in a_raw), dtype=np.uint32, count=n_added)
        a_offs = np.empty(max(1, n_added), dtype=np.uint32)
        a_offs[0] = 0
        if n_added > 1:
            np.cumsum(a_lens[:-1], out=a_offs[1:])
        a_pool_bytes = b"".join(a_raw)
        a_pool_np = np.frombuffer(a_pool_bytes, dtype=np.uint8)
        ignore_merges = 1 if cfg["model"].get("ignore_merges", False) else 0
        bmp_cls = _bmp_class_table_fast()
        rn = np.frombuffer(raw_bytes, dtype=np.uint8)
        bp = rn.ctypes.data
        eng = lib.bpe_create_from_json_slices(
            bp + v0, v1 - v0, bp + m0, m1 - m0,
            a_pool_np.ctypes.data if a_pool_bytes else 0, len(a_pool_bytes),
            a_offs.ctypes.data, a_lens.ctypes.data if n_added else 0, n_added,
            bmp_cls.ctypes.data, c_eos_id, ignore_merges, c_cap, dialect, needs_nfc,
        )
        if not eng:
            fb_be = _resolve_fallback_backend(backend, tokenizer_json_path)
            if fb_be is None:
                return None
            return _orig_tokenize_arrow_bpe_c11(
                text_column, fb_be, eos_id=eos_id, append_eos=append_eos,
                truncate=truncate, max_length=max_length, workers=workers,
            )
        if tokenizer_owner is not None and hasattr(tokenizer_owner, "_vocab_size"):
            tvs = int(lib.bpe_total_vocab_size(eng))
            if tvs > 0:
                tokenizer_owner._vocab_size = tvs
        ae = cfg.get('added_tokens') or []
        if ae and len(ae) == len({e['content'] for e in ae}) and all(isinstance(e.get('id'), int) and not (e.get('single_word') or e.get('lstrip') or e.get('rstrip') or e.get('normalized')) for e in ae):
            aid_np = np.fromiter((int(e['id']) for e in ae), dtype=np.int32, count=n_added)
            lib.bpe_set_added_ids(eng, a_offs.ctypes.data, a_lens.ctypes.data, aid_np.ctypes.data, n_added, 1)
        supp = _supp_class_ranges()
        if supp is not None:
            lib.bpe_set_supp_ranges(
                eng, supp[0].ctypes.data, supp[1].ctypes.data, supp[2].ctypes.data, len(supp[0])
            )

    res_ptr = None
    try:
        res_ptr = lib.bpe_encode_arrow_batch(
            eng,
            buf_np.ctypes.data if len(buf_np) else 0,
            offsets_np.ctypes.data,
            null_mask_np.ctypes.data if null_mask_np is not None else 0,
            n_rows,
            max(1, int(workers)),
        )
        row_lens = np.ctypeslib.as_array(res_ptr.contents.row_lens, shape=(n_rows,)).copy()
        fb_indices = np.flatnonzero(row_lens < 0).astype(np.int32)
        if len(fb_indices) > 0:
            soft_mask = row_lens[fb_indices] == -2
            fb_map: dict[int, np.ndarray] = {}
            hard_idxs: list[int] = fb_indices[~soft_mask].tolist()
            if soft_mask.any():
                soft_idxs = fb_indices[soft_mask]
                soft_raw = text_arr.take(pa.array(soft_idxs, type=pa.int32())).to_pylist()
                soft_nfc = [unicodedata.normalize("NFC", s) for s in soft_raw]
                sta = pa.array(soft_nfc, type=pa.string())
                sbufs = sta.buffers()
                soffs = np.frombuffer(sbufs[1], dtype=np.int32)[: len(soft_nfc) + 1].astype(np.int64, copy=True)
                sbnp = (
                    np.frombuffer(sbufs[2], dtype=np.uint8)
                    if sbufs[2] is not None
                    else np.empty(0, dtype=np.uint8)
                )
                lib.bpe_set_needs_nfc(eng, 0)
                srp = lib.bpe_encode_arrow_batch(
                    eng,
                    sbnp.ctypes.data if len(sbnp) else 0,
                    soffs.ctypes.data,
                    0,
                    len(soft_nfc),
                    max(1, min(int(workers), len(soft_nfc))),
                )
                lib.bpe_set_needs_nfc(eng, needs_nfc)
                try:
                    srl = np.ctypeslib.as_array(srp.contents.row_lens, shape=(len(soft_nfc),)).copy()
                    if not (srl < 0).any():
                        stotal = int(srl.sum(dtype=np.int64))
                        sfv = np.empty(stotal, dtype=np.int32)
                        z0 = np.zeros(1, dtype=np.int32)
                        z1 = np.empty(0, dtype=np.int32)
                        lib.bpe_assemble_flat(srp, sfv.ctypes.data if stotal else 0, z0.ctypes.data, z1.ctypes.data)
                        pos = 0
                        for k, ridx in enumerate(soft_idxs.tolist()):
                            ln = int(srl[k])
                            fb_map[ridx] = sfv[pos : pos + ln]
                            pos += ln
                    else:
                        hard_idxs.extend(soft_idxs.tolist())
                finally:
                    lib.bpe_free_result(srp)
            if hard_idxs:
                h_arr = np.asarray(sorted(hard_idxs), dtype=np.int32)
                fb_be = _resolve_fallback_backend(backend, tokenizer_json_path)
                if fb_be is None:
                    return None
                hl, ho, hv = _encode_fallback_rows(
                    text_arr, h_arr, fb_be, eos_id, append_eos, truncate, max_length, max(1, int(workers))
                )
                for k, ridx in enumerate(h_arr.tolist()):
                    fb_map[ridx] = hv[ho[k] : ho[k + 1]]
            fb_lens = np.fromiter((len(fb_map[int(ridx)]) for ridx in fb_indices), dtype=np.int32, count=len(fb_indices))
            fb_offsets = np.empty(len(fb_indices) + 1, dtype=np.int32)
            fb_offsets[0] = 0
            np.cumsum(fb_lens, out=fb_offsets[1:])
            fb_vals = (
                np.concatenate([fb_map[int(ridx)] for ridx in fb_indices]).astype(np.int32, copy=False)
                if int(fb_offsets[-1]) > 0
                else np.empty(0, dtype=np.int32)
            )
            row_lens[fb_indices] = fb_lens
        else:
            fb_offsets = np.zeros(1, dtype=np.int32)
            fb_vals = np.empty(0, dtype=np.int32)

        kept_lens = row_lens[row_lens > 0]
        kept_len = len(kept_lens)
        if kept_len == 0:
            return pa.array([], type=pa.list_(pa.int32())), 0
        total_tokens = int(kept_lens.sum(dtype=np.int64))
        if total_tokens > 0x7FFFFFFF:
            return None
        final_offsets = np.empty(kept_len + 1, dtype=np.int32)
        final_offsets[0] = 0
        np.cumsum(kept_lens, out=final_offsets[1:])
        final_vals = np.empty(total_tokens, dtype=np.int32)
        lib.bpe_assemble_flat(
            res_ptr,
            final_vals.ctypes.data if total_tokens else 0,
            fb_offsets.ctypes.data,
            fb_vals.ctypes.data if len(fb_vals) else 0,
        )
        return (
            pa.ListArray.from_arrays(pa.array(final_offsets, type=pa.int32()), pa.array(final_vals, type=pa.int32())),
            kept_len,
        )
    finally:
        if res_ptr is not None:
            lib.bpe_free_result(res_ptr)
        lib.bpe_free(eng)


# Backward-compatible aliases for Tekken-only callers/tests (opt-mistral)
tokenize_arrow_tekken_c11 = tokenize_arrow_bpe_c11
parse_tekken_config = parse_bpe_config
_PQ_C_SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>

static inline int rd_uleb(const uint8_t *p, size_t n, size_t *pos, uint64_t *out) {
    uint64_t v = 0; unsigned s = 0; size_t i = *pos;
    while (i < n && s < 64) { uint8_t b = p[i++]; v |= (uint64_t)(b & 0x7F) << s; if (!(b & 0x80)) { *pos = i; *out = v; return 0; } s += 7; }
    return -1;
}
static inline int rd_zz(const uint8_t *p, size_t n, size_t *pos, int64_t *out) {
    uint64_t u; if (rd_uleb(p, n, pos, &u) != 0) return -1;
    *out = (int64_t)((u >> 1) ^ (uint64_t)(-(int64_t)(u & 1))); return 0;
}
static int skip_tv(const uint8_t *p, size_t n, size_t *pos, uint8_t ft, int d);
static int skip_ts(const uint8_t *p, size_t n, size_t *pos, int d) {
    if (d > 16) return -1;
    while (*pos < n) {
        uint8_t b = p[(*pos)++]; if (!b) return 0;
        if (!((b >> 4) & 0xF)) { int64_t id; if (rd_zz(p, n, pos, &id) != 0) return -1; }
        if (skip_tv(p, n, pos, b & 0xF, d + 1) != 0) return -1;
    }
    return -1;
}
static int skip_tv(const uint8_t *p, size_t n, size_t *pos, uint8_t ft, int d) {
    if (ft == 1 || ft == 2) return 0;
    if (ft == 3) { if (*pos >= n) return -1; ++(*pos); return 0; }
    if (ft >= 4 && ft <= 6) { uint64_t u; return rd_uleb(p, n, pos, &u); }
    if (ft == 7) { if (*pos + 8 > n) return -1; *pos += 8; return 0; }
    if (ft == 8) { uint64_t l; if (rd_uleb(p, n, pos, &l) != 0 || *pos + l > n) return -1; *pos += (size_t)l; return 0; }
    if (ft == 9 || ft == 10) {
        if (*pos >= n) return -1; uint8_t h = p[(*pos)++]; uint64_t c = (h >> 4) & 0xF;
        if (c == 15 && rd_uleb(p, n, pos, &c) != 0) return -1;
        for (uint64_t i = 0; i < c; ++i) if (skip_tv(p, n, pos, h & 0xF, d + 1) != 0) return -1;
        return 0;
    }
    if (ft == 11) {
        uint64_t c; if (rd_uleb(p, n, pos, &c) != 0) return -1; if (!c) return 0; if (*pos >= n) return -1;
        uint8_t kv = p[(*pos)++];
        for (uint64_t i = 0; i < c; ++i) if (skip_tv(p, n, pos, (kv >> 4) & 0xF, d + 1) != 0 || skip_tv(p, n, pos, kv & 0xF, d + 1) != 0) return -1;
        return 0;
    }
    return ft == 12 ? skip_ts(p, n, pos, d + 1) : -1;
}
typedef struct { int32_t pt, us, cs, nv, enc, denc, dl2, rl2, ic2; size_t off; } PqPg;
static int parse_pg(const uint8_t *p, size_t n, size_t *pos, PqPg *g) {
    memset(g, 0, sizeof(*g)); g->pt = g->enc = -1; g->denc = 3; g->ic2 = 1;
    int16_t f = 0;
    while (*pos < n) {
        uint8_t b = p[(*pos)++]; if (!b) { g->off = *pos; return 0; }
        uint8_t dl = (b >> 4) & 0xF, ft = b & 0xF; int64_t v;
        if (!dl) { if (rd_zz(p, n, pos, &v) != 0) return -1; f = (int16_t)v; } else f = (int16_t)(f + dl);
        if (f == 1 && ft == 5) { if (rd_zz(p, n, pos, &v) != 0) return -1; g->pt = (int32_t)v; }
        else if (f == 2 && ft == 5) { if (rd_zz(p, n, pos, &v) != 0) return -1; g->us = (int32_t)v; }
        else if (f == 3 && ft == 5) { if (rd_zz(p, n, pos, &v) != 0) return -1; g->cs = (int32_t)v; }
        else if ((f == 5 || f == 7 || f == 8) && ft == 12) {
            int16_t sf = 0;
            while (*pos < n) {
                uint8_t sb = p[(*pos)++]; if (!sb) break;
                uint8_t sd = (sb >> 4) & 0xF, sft = sb & 0xF;
                if (!sd) { if (rd_zz(p, n, pos, &v) != 0) return -1; sf = (int16_t)v; } else sf = (int16_t)(sf + sd);
                if (f == 5 && sf == 1 && sft == 5) { if (rd_zz(p, n, pos, &v) != 0) return -1; g->nv = (int32_t)v; }
                else if (f == 5 && sf == 2 && sft == 5) { if (rd_zz(p, n, pos, &v) != 0) return -1; g->enc = (int32_t)v; }
                else if (f == 5 && sf == 3 && sft == 5) { if (rd_zz(p, n, pos, &v) != 0) return -1; g->denc = (int32_t)v; }
                else if (f == 7 && sf == 1 && sft == 5) { if (rd_zz(p, n, pos, &v) != 0) return -1; g->nv = (int32_t)v; }
                else if (f == 7 && sf == 2 && sft == 5) { if (rd_zz(p, n, pos, &v) != 0) return -1; g->enc = (int32_t)v; }
                else if (f == 8 && sf == 1 && sft == 5) { if (rd_zz(p, n, pos, &v) != 0) return -1; g->nv = (int32_t)v; }
                else if (f == 8 && sf == 2 && sft == 5) { if (rd_zz(p, n, pos, &v) != 0 || v != 0) return -1; }
                else if (f == 8 && sf == 4 && sft == 5) { if (rd_zz(p, n, pos, &v) != 0) return -1; g->enc = (int32_t)v; }
                else if (f == 8 && sf == 5 && sft == 5) { if (rd_zz(p, n, pos, &v) != 0) return -1; g->dl2 = (int32_t)v; }
                else if (f == 8 && sf == 6 && sft == 5) { if (rd_zz(p, n, pos, &v) != 0) return -1; g->rl2 = (int32_t)v; }
                else if (f == 8 && sf == 7 && (sft == 1 || sft == 2)) { g->ic2 = (sft == 1); }
                else if (skip_tv(p, n, pos, sft, 2) != 0) return -1;
            }
        } else if (skip_tv(p, n, pos, ft, 1) != 0) return -1;
    }
    return -1;
}
static int sn_uncomp(const uint8_t *s, size_t sl, uint8_t *d, size_t dl) {
    size_t sp = 0; uint64_t ul = 0; if (rd_uleb(s, sl, &sp, &ul) != 0 || ul != dl) return -1;
    const uint8_t *ip = s + sp, *ie = s + sl; uint8_t *op = d, *oe = d + dl;
    while (ip < ie) {
        uint8_t tg = *ip++, k = tg & 3;
        if (!k) {
            size_t ln = (size_t)(tg >> 2) + 1;
            if (ln > 60) { size_t nb = ln - 60; if ((size_t)(ie - ip) < nb) return -1; ln = 0; for (size_t i = 0; i < nb; ++i) ln |= ((size_t)ip[i]) << (8 * i); ip += nb; ++ln; }
            if ((size_t)(ie - ip) < ln || (size_t)(oe - op) < ln) return -1;
            memcpy(op, ip, ln); ip += ln; op += ln;
        } else {
            size_t ln, of;
            if (k == 1) { if (ip >= ie) return -1; ln = ((size_t)(tg >> 2) & 7) + 4; of = ((size_t)(tg & 0xE0) << 3) | (size_t)(*ip++); }
            else if (k == 2) { if ((size_t)(ie - ip) < 2) return -1; ln = (size_t)(tg >> 2) + 1; of = (size_t)ip[0] | ((size_t)ip[1] << 8); ip += 2; }
            else { if ((size_t)(ie - ip) < 4) return -1; ln = (size_t)(tg >> 2) + 1; of = (size_t)ip[0] | ((size_t)ip[1] << 8) | ((size_t)ip[2] << 16) | ((size_t)ip[3] << 24); ip += 4; }
            if (!of || of > (size_t)(op - d) || (size_t)(oe - op) < ln) return -1;
            const uint8_t *rf = op - of;
            if (of >= ln) { memcpy(op, rf, ln); op += ln; }
            else if (of >= 8) { while (ln >= 8) { memcpy(op, rf, 8); op += 8; rf += 8; ln -= 8; } while (ln--) *op++ = *rf++; }
            else { while (ln--) *op++ = *rf++; }
        }
    }
    return op == oe ? 0 : -1;
}
static int def_all1(const uint8_t *p, size_t n, uint32_t nv) {
    size_t pos = 0; uint32_t seen = 0;
    while (seen < nv) {
        uint64_t h; if (rd_uleb(p, n, &pos, &h) != 0) return -1;
        if (!(h & 1)) { if (pos >= n || p[pos++] != 1) return -1; seen += (uint32_t)(h >> 1); }
        else { uint64_t g = h >> 1; if (pos + g > n) return -1;
            for (uint64_t i = 0; i < g && seen < nv; ++i) { uint8_t b = p[pos + i]; uint32_t r = nv - seen;
                if (r >= 8) { if (b != 0xFF) return -1; seen += 8; } else { uint8_t m = (uint8_t)((1U << r) - 1U); if ((b & m) != m) return -1; seen += r; } }
            pos += (size_t)g; }
    }
    return 0;
}
static int dec_rled(const uint8_t *p, size_t n, uint32_t nv, const uint8_t *dd, const uint32_t *dof, uint32_t nd, int32_t *lns, uint8_t **bp, size_t *lp, size_t *cp) {
    if (n < 1) return -1; uint8_t bw = p[0]; size_t pos = 1; if (bw > 32) return -1;
    uint32_t oi = 0, byte_w = (bw + 7) >> 3;
    while (oi < nv) {
        if (!bw) { if (!nd) return -1; uint32_t sl = dof[1] - dof[0]; size_t ndb = *lp + (size_t)nv * sl;
            if (ndb > *cp) { *cp = ndb + 65536; *bp = (uint8_t *)realloc(*bp, *cp); if (!*bp) return -1; }
            for (uint32_t k = 0; k < nv; ++k) { lns[k] = (int32_t)sl; if (sl) { memcpy(*bp + *lp, dd + dof[0], sl); *lp += sl; } } return 0; }
        uint64_t h; if (rd_uleb(p, n, &pos, &h) != 0) return -1;
        if (!(h & 1)) {
            uint64_t c = h >> 1; if (pos + byte_w > n) return -1; uint32_t ix = 0;
            for (uint32_t b = 0; b < byte_w; ++b) ix |= ((uint32_t)p[pos++]) << (8 * b);
            if (ix >= nd) return -1; uint32_t d0 = dof[ix], sl = dof[ix + 1] - d0;
            for (uint64_t k = 0; k < c && oi < nv; ++k) {
                if (*lp + sl > *cp) { *cp = (*cp ? *cp * 2 : 65536) + sl; *bp = (uint8_t *)realloc(*bp, *cp); if (!*bp) return -1; }
                lns[oi++] = (int32_t)sl; if (sl) { memcpy(*bp + *lp, dd + d0, sl); *lp += sl; } }
        } else {
            uint64_t g = h >> 1; size_t nb = (size_t)(g * bw); if (pos + nb > n) return -1;
            const uint8_t *q = p + pos; pos += nb; uint64_t bitp = 0, tv = g * 8;
            uint32_t m = bw == 32 ? 0xFFFFFFFFU : ((1U << bw) - 1U);
            for (uint64_t k = 0; k < tv && oi < nv; ++k) {
                size_t bi = (size_t)(bitp >> 3); uint64_t w = 0; size_t av = nb - bi; if (av > 8) av = 8;
                memcpy(&w, q + bi, av); uint32_t ix = (uint32_t)((w >> (bitp & 7)) & m); bitp += bw;
                if (ix >= nd) return -1; uint32_t d0 = dof[ix], sl = dof[ix + 1] - d0;
                if (*lp + sl > *cp) { *cp = (*cp ? *cp * 2 : 65536) + sl; *bp = (uint8_t *)realloc(*bp, *cp); if (!*bp) return -1; }
                lns[oi++] = (int32_t)sl; if (sl) { memcpy(*bp + *lp, dd + d0, sl); *lp += sl; } }
        }
    }
    return 0;
}
typedef struct { const uint8_t *fb; const PqPg *pgs; uint32_t p0, p1; int32_t cod, mdef; const uint8_t *dd; const uint32_t *dof; uint32_t nd; int32_t *lns; uint8_t *sb; size_t sl; uint32_t nr; int err; } PqWA;
static void *pq_wrk(void *vp) {
    PqWA *a = (PqWA *)vp; uint32_t tr = 0; size_t eb = 0;
    for (uint32_t i = a->p0; i < a->p1; ++i) { tr += (uint32_t)a->pgs[i].nv; eb += (size_t)a->pgs[i].us; }
    a->nr = tr; if (!tr) return NULL;
    a->lns = (int32_t *)malloc(tr * sizeof(int32_t));
    size_t sc = eb + 65536, sl = 0, tc = 0; uint8_t *sb = (uint8_t *)malloc(sc), *tmp = NULL; uint32_t rp = 0;
    for (uint32_t i = a->p0; i < a->p1; ++i) {
        const PqPg *g = &a->pgs[i]; const uint8_t *pay = a->fb + g->off, *vp2 = NULL; size_t vl = 0;
        if (g->pt == 0) {
            if (a->cod == 1) { if ((size_t)g->us > tc) { tc = (size_t)g->us + 4096; tmp = (uint8_t *)realloc(tmp, tc); }
                if (!tmp || sn_uncomp(pay, (size_t)g->cs, tmp, (size_t)g->us) != 0) { a->err = 1; break; } vp2 = tmp; vl = (size_t)g->us; }
            else if (a->cod == 0) { vp2 = pay; vl = (size_t)g->us; } else { a->err = 1; break; }
            if (a->mdef > 0) { if (g->denc != 3 || vl < 4) { a->err = 1; break; } uint32_t dl; memcpy(&dl, vp2, 4); vp2 += 4; vl -= 4;
                if (dl > vl || def_all1(vp2, dl, (uint32_t)g->nv) != 0) { a->err = 1; break; } vp2 += dl; vl -= dl; }
        } else if (g->pt == 3) {
            size_t hl = (size_t)g->rl2 + (size_t)g->dl2; if (hl > (size_t)g->cs || hl > (size_t)g->us) { a->err = 1; break; }
            if (a->mdef > 0 && g->dl2 > 0 && def_all1(pay + g->rl2, (size_t)g->dl2, (uint32_t)g->nv) != 0) { a->err = 1; break; }
            size_t cl = (size_t)g->cs - hl, ul = (size_t)g->us - hl;
            if (g->ic2 && a->cod == 1) { if (ul > tc) { tc = ul + 4096; tmp = (uint8_t *)realloc(tmp, tc); }
                if (!tmp || sn_uncomp(pay + hl, cl, tmp, ul) != 0) { a->err = 1; break; } vp2 = tmp; vl = ul; }
            else if (!g->ic2 || a->cod == 0) { vp2 = pay + hl; vl = ul; } else { a->err = 1; break; }
        } else { a->err = 1; break; }
        uint32_t nv = (uint32_t)g->nv;
        if (g->enc == 0) {
            if (sl + vl > sc) { sc = sl + vl + 65536; sb = (uint8_t *)realloc(sb, sc); if (!sb) { a->err = 1; break; } }
            size_t p = 0;
            for (uint32_t k = 0; k < nv; ++k) { if (p + 4 > vl) { a->err = 1; break; } uint32_t l; memcpy(&l, vp2 + p, 4); p += 4;
                if (p + l > vl) { a->err = 1; break; } a->lns[rp++] = (int32_t)l; if (l) { memcpy(sb + sl, vp2 + p, l); sl += l; p += l; } }
            if (a->err || p != vl) { a->err = 1; break; }
        } else if (g->enc == 2 || g->enc == 8) {
            if (!a->dof || dec_rled(vp2, vl, nv, a->dd, a->dof, a->nd, a->lns + rp, &sb, &sl, &sc) != 0) { a->err = 1; break; }
            rp += nv;
        } else { a->err = 1; break; }
    }
    free(tmp); a->sb = sb; a->sl = sl; return NULL;
}
typedef struct { uint32_t n_rows; size_t data_len; uint32_t nt; PqWA *wa; } PqPlan;
typedef struct { const PqWA *wa; uint8_t *dd; int32_t *doff; uint32_t rb; size_t bb; } PqCp;
static void *pq_cpw(void *vp) {
    PqCp *c = (PqCp *)vp; if (c->wa->sl) memcpy(c->dd + c->bb, c->wa->sb, c->wa->sl);
    int32_t ac = (int32_t)c->bb; const int32_t *ln = c->wa->lns; int32_t *oo = c->doff + c->rb;
    for (uint32_t i = 0; i < c->wa->nr; ++i) { oo[i] = ac; ac += ln[i]; } return NULL;
}
void pq_free_plan_c11(PqPlan *pl) {
    if (!pl) return;
    for (uint32_t t = 0; t < pl->nt; ++t) { free(pl->wa[t].lns); free(pl->wa[t].sb); }
    free(pl->wa); free(pl);
}
PqPlan *pq_plan_str_col_c11(const char *path, uint64_t coff, uint64_t csz, uint32_t er, int32_t cod, int32_t mdef, uint32_t nt) {
    int fd = open(path, O_RDONLY); if (fd < 0) return NULL;
    struct stat st; if (fstat(fd, &st) != 0 || (uint64_t)st.st_size < coff + csz) { close(fd); return NULL; }
    uint8_t *fb = (uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0); close(fd);
    if (fb == MAP_FAILED) return NULL;
    size_t pos = (size_t)coff, end = (size_t)(coff + csz); PqPg *pgs = NULL; uint32_t np = 0, pc = 0, tr = 0, nd = 0;
    uint8_t *dd = NULL; uint32_t *dof = NULL; int bad = 0;
    while (pos < end && tr < er) {
        PqPg g; if (parse_pg(fb, end, &pos, &g) != 0 || g.cs < 0 || g.us < 0 || pos + (size_t)g.cs > end) { bad = 1; break; }
        pos += (size_t)g.cs;
        if (g.pt == 2) {
            if (dof || g.nv < 0) { bad = 1; break; }
            uint8_t *db = (uint8_t *)malloc((size_t)g.us + 1); if (!db) { bad = 1; break; }
            if (cod == 1) { if (sn_uncomp(fb + g.off, (size_t)g.cs, db, (size_t)g.us) != 0) { free(db); bad = 1; break; } }
            else if (cod == 0) memcpy(db, fb + g.off, (size_t)g.us); else { free(db); bad = 1; break; }
            nd = (uint32_t)g.nv; dof = (uint32_t *)malloc((nd + 1) * sizeof(uint32_t)); dd = (uint8_t *)malloc((size_t)g.us + 1);
            size_t dp = 0, wp = 0;
            for (uint32_t i = 0; i < nd; ++i) { if (dp + 4 > (size_t)g.us) { bad = 1; break; } uint32_t sl; memcpy(&sl, db + dp, 4); dp += 4;
                if (dp + sl > (size_t)g.us) { bad = 1; break; } dof[i] = (uint32_t)wp; if (sl) { memcpy(dd + wp, db + dp, sl); wp += sl; dp += sl; } }
            dof[nd] = (uint32_t)wp; free(db); if (bad) break;
        } else if (g.pt == 0 || g.pt == 3) {
            if (np == pc) { pc = pc ? pc * 2 : 512; pgs = (PqPg *)realloc(pgs, pc * sizeof(PqPg)); }
            pgs[np++] = g; tr += (uint32_t)g.nv;
        }
    }
    if (bad || tr != er || !np) { free(pgs); free(dd); free(dof); munmap(fb, (size_t)st.st_size); return NULL; }
    if (nt < 1) nt = 1;
    if (nt > np) nt = np;
    PqWA *wa = (PqWA *)calloc(nt, sizeof(PqWA)); pthread_t *th = (pthread_t *)malloc(nt * sizeof(pthread_t));
    for (uint32_t t = 0; t < nt; ++t) {
        wa[t] = (PqWA){fb, pgs, (np * t) / nt, (np * (t + 1)) / nt, cod, mdef, dd, dof, nd, NULL, NULL, 0, 0, 0};
        if (nt == 1) pq_wrk(&wa[t]); else pthread_create(&th[t], NULL, pq_wrk, &wa[t]);
    }
    if (nt > 1) for (uint32_t t = 0; t < nt; ++t) pthread_join(th[t], NULL);
    free(th); free(pgs); free(dd); free(dof); munmap(fb, (size_t)st.st_size);
    size_t tb = 0; for (uint32_t t = 0; t < nt; ++t) { if (wa[t].err) bad = 1; tb += wa[t].sl; }
    if (bad || tb > 0x7FFFFFF0ULL) { for (uint32_t t = 0; t < nt; ++t) { free(wa[t].lns); free(wa[t].sb); } free(wa); return NULL; }
    PqPlan *pl = (PqPlan *)calloc(1, sizeof(PqPlan)); pl->n_rows = er; pl->data_len = tb; pl->nt = nt; pl->wa = wa; return pl;
}
void pq_scatter_str_col_c11(const PqPlan *pl, int32_t *doff, uint8_t *dd) {
    if (!pl) return; uint32_t nt = pl->nt, rb = 0; size_t bb = 0;
    PqCp *ca = (PqCp *)calloc(nt, sizeof(PqCp)); pthread_t *th = (pthread_t *)malloc(nt * sizeof(pthread_t));
    for (uint32_t t = 0; t < nt; ++t) {
        ca[t] = (PqCp){&pl->wa[t], dd, doff, rb, bb}; rb += pl->wa[t].nr; bb += pl->wa[t].sl;
        if (nt == 1) pq_cpw(&ca[t]); else pthread_create(&th[t], NULL, pq_cpw, &ca[t]);
    }
    if (nt > 1) for (uint32_t t = 0; t < nt; ++t) pthread_join(th[t], NULL);
    doff[pl->n_rows] = (int32_t)pl->data_len; free(ca); free(th);
}
"""


class _PqPlanC(ctypes.Structure):
    _fields_ = [("n_rows", ctypes.c_uint32), ("data_len", ctypes.c_size_t), ("nt", ctypes.c_uint32), ("wa", ctypes.c_void_p)]


_PQ_LIB_LOCK = threading.Lock()
_PQ_LIB_LOADED = False
_PQ_LIB: ctypes.CDLL | None = None


def load_parquet_lib() -> ctypes.CDLL | None:
    """Compile the small standalone C11 parallel Snappy Parquet reader."""
    global _PQ_LIB_LOADED, _PQ_LIB
    if _PQ_LIB_LOADED:
        return _PQ_LIB
    with _PQ_LIB_LOCK:
        if _PQ_LIB_LOADED:
            return _PQ_LIB
        if not sys.platform.startswith("linux"):
            _PQ_LIB_LOADED = True
            return None
        gcc = shutil.which("gcc")
        if not gcc:
            _PQ_LIB_LOADED = True
            return None
        try:
            with tempfile.TemporaryDirectory(prefix="halo_pq_ops_") as td:
                sp, so = Path(td) / "pq.c", Path(td) / "libpq.so"
                sp.write_text(_PQ_C_SOURCE, encoding="utf-8")
                try:
                    subprocess.run([gcc, "-O2", "-march=native", "-pipe", "-shared", "-fPIC", "-pthread", str(sp), "-o", str(so)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                except subprocess.CalledProcessError:
                    subprocess.run([gcc, "-O2", "-pipe", "-shared", "-fPIC", "-pthread", str(sp), "-o", str(so)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                lib = ctypes.CDLL(str(so))
        except (OSError, subprocess.SubprocessError):
            _PQ_LIB_LOADED = True
            return None
        lib.pq_plan_str_col_c11.restype = ctypes.POINTER(_PqPlanC)
        lib.pq_plan_str_col_c11.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32]
        lib.pq_scatter_str_col_c11.argtypes = [ctypes.POINTER(_PqPlanC), ctypes.c_void_p, ctypes.c_void_p]
        lib.pq_free_plan_c11.argtypes = [ctypes.POINTER(_PqPlanC)]
        _PQ_LIB = lib
        _PQ_LIB_LOADED = True
        return _PQ_LIB


def read_parquet_table_c11(path: str, workers: int = 16) -> pa.Table | None:
    """Read a single-row-group SNAPPY/UNCOMPRESSED string Parquet table in parallel across workers."""
    lib = load_parquet_lib()
    if lib is None:
        return None
    try:
        pf = pq.ParquetFile(path)
        md = pf.metadata
        if md.num_row_groups != 1 or md.num_rows == 0:
            return None
        schema = pf.schema_arrow
        if schema.metadata and b"huggingface" in schema.metadata:
            return None
        rg = md.row_group(0)
        if rg.num_columns != len(schema):
            return None
        cols_out: dict[str, pa.Array] = {}
        pb = path.encode("utf-8")
        nw = max(1, min(int(workers), 16))
        for i in range(rg.num_columns):
            fld = schema.field(i)
            if not pa.types.is_string(fld.type):
                return None
            cm = rg.column(i)
            cod = 1 if cm.compression == "SNAPPY" else (0 if cm.compression == "UNCOMPRESSED" else -1)
            if cod < 0 or (cm.statistics is not None and cm.statistics.has_null_count and cm.statistics.null_count > 0):
                return None
            coff = int(cm.dictionary_page_offset if cm.has_dictionary_page else cm.data_page_offset)
            pl = lib.pq_plan_str_col_c11(pb, coff, int(cm.total_compressed_size), int(md.num_rows), cod, 1 if fld.nullable else 0, nw)
            if not pl:
                return None
            try:
                pc = pl.contents
                offs_np = np.empty(pc.n_rows + 1, dtype=np.int32)
                data_np = np.empty(pc.data_len, dtype=np.uint8)
                lib.pq_scatter_str_col_c11(pl, offs_np.ctypes.data, data_np.ctypes.data if pc.data_len else 0)
                cols_out[fld.name] = pa.Array.from_buffers(pa.string(), int(pc.n_rows), [None, pa.py_buffer(offs_np), pa.py_buffer(data_np)])
            finally:
                lib.pq_free_plan_c11(pl)
        return pa.table(cols_out, schema=schema)
    except Exception:
        return None
