"""Comprehensive reference-solution, starter-0pt, parity, and points-leaderboard tests for v5.0 Continuous-Quality Suite."""
import json
import tempfile
import unittest
from pathlib import Path

from microbenchmark.agent_harness import AgentWorkspace
from microbenchmark.code_exec import evaluate_code
from microbenchmark.dataset import generate
from microbenchmark.leaderboard import build_submission, render_leaderboard_html, validate_submission
from microbenchmark.metrics import report as report_run


_REF_FLASH_ATTN = r'''#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>

__attribute__((target("avx2,fma")))
static inline float fast_expf_s(float x) {
    x = std::max(-80.0f, std::min(80.0f, x));
    float kf = std::floor(x * 1.4426950408889634f + 0.5f);
    int k = static_cast<int>(kf);
    float r = x - kf * 0.6931471805599453f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * 0.041666668f)));
    uint32_t bits = static_cast<uint32_t>(k + 127) << 23;
    float scale;
    std::memcpy(&scale, &bits, sizeof(scale));
    return p * scale;
}

__attribute__((target("avx2,fma")))
static inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, lo);
    lo = _mm_add_ss(lo, sh);
    return _mm_cvtss_f32(lo);
}

__attribute__((target("avx2,fma")))
inline void causal_flash_attention(const float* __restrict Q, const float* __restrict K,
                                   const float* __restrict V, float* __restrict O, int N, int D) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int half = D / 2;
    std::vector<float> Qr(N * D), Kr(N * D);
    for (int k = 0; k < half; ++k) {
        float freq = std::pow(10000.0f, -2.0f * k / static_cast<float>(D));
        float cf = std::cos(freq), sf = std::sin(freq);
        float c = 1.0f, s = 0.0f;
        for (int i = 0; i < N; ++i) {
            float q0 = Q[i * D + 2 * k], q1 = Q[i * D + 2 * k + 1];
            float k0 = K[i * D + 2 * k], k1 = K[i * D + 2 * k + 1];
            Qr[i * D + 2 * k] = q0 * c - q1 * s; Qr[i * D + 2 * k + 1] = q0 * s + q1 * c;
            Kr[i * D + 2 * k] = k0 * c - k1 * s; Kr[i * D + 2 * k + 1] = k0 * s + k1 * c;
            float nc = c * cf - s * sf, ns = s * cf + c * sf;
            c = nc; s = ns;
        }
    }
    alignas(32) float scores[1024];
    alignas(32) float acc[128];
    for (int i = 0; i < N; ++i) {
        const float* __restrict qi = Qr.data() + i * D;
        float mx = -1e30f;
        int j = 0;
        for (; j + 3 <= i; j += 4) {
            const float* __restrict k0 = Kr.data() + (j + 0) * D;
            const float* __restrict k1 = Kr.data() + (j + 1) * D;
            const float* __restrict k2 = Kr.data() + (j + 2) * D;
            const float* __restrict k3 = Kr.data() + (j + 3) * D;
            __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
            __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
            for (int d = 0; d < D; d += 8) {
                __m256 qv = _mm256_loadu_ps(qi + d);
                s0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k0 + d), s0);
                s1 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k1 + d), s1);
                s2 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k2 + d), s2);
                s3 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k3 + d), s3);
            }
            float a0 = hsum256(s0) * scale, a1 = hsum256(s1) * scale;
            float a2 = hsum256(s2) * scale, a3 = hsum256(s3) * scale;
            scores[j] = a0; scores[j + 1] = a1; scores[j + 2] = a2; scores[j + 3] = a3;
            mx = std::max(mx, std::max(std::max(a0, a1), std::max(a2, a3)));
        }
        for (; j <= i; ++j) {
            const float* __restrict kj = Kr.data() + j * D;
            __m256 s0 = _mm256_setzero_ps();
            for (int d = 0; d < D; d += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(qi + d), _mm256_loadu_ps(kj + d), s0);
            float s = hsum256(s0) * scale;
            scores[j] = s;
            if (s > mx) mx = s;
        }
        float se = 0.0f;
        for (int d = 0; d < D; d += 8) _mm256_storeu_ps(acc + d, _mm256_setzero_ps());
        for (int jj = 0; jj <= i; ++jj) {
            float w = fast_expf_s(scores[jj] - mx);
            se += w;
            __m256 wv = _mm256_set1_ps(w);
            const float* __restrict vj = V + jj * D;
            for (int d = 0; d < D; d += 8) {
                __m256 av = _mm256_loadu_ps(acc + d);
                av = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vj + d), av);
                _mm256_storeu_ps(acc + d, av);
            }
        }
        __m256 inv = _mm256_set1_ps(1.0f / se);
        float* __restrict oi = O + i * D;
        for (int d = 0; d < D; d += 8) _mm256_storeu_ps(oi + d, _mm256_mul_ps(_mm256_loadu_ps(acc + d), inv));
    }
}
'''

_REF_GQA = r'''#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

__attribute__((target("avx2,fma")))
static inline float fast_expf_g(float x) {
    x = std::max(-80.0f, std::min(80.0f, x));
    float kf = std::floor(x * 1.4426950408889634f + 0.5f);
    int k = static_cast<int>(kf);
    float r = x - kf * 0.6931471805599453f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * 0.041666668f)));
    uint32_t bits = static_cast<uint32_t>(k + 127) << 23;
    float scale;
    std::memcpy(&scale, &bits, sizeof(scale));
    return p * scale;
}

__attribute__((target("avx2,fma")))
static inline float fast_tanhf_g(float x) {
    if (x > 6.0f) return 1.0f;
    if (x < -6.0f) return -1.0f;
    float e2 = fast_expf_g(2.0f * x);
    return (e2 - 1.0f) / (e2 + 1.0f);
}

__attribute__((target("avx2,fma")))
static inline float hsum256_g(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, lo);
    lo = _mm_add_ss(lo, sh);
    return _mm_cvtss_f32(lo);
}

__attribute__((target("avx2,fma")))
inline void gqa_sink_window_fwd(
    const float* __restrict Q, const float* __restrict K, const float* __restrict V, float* __restrict Out,
    int Hq, int Hkv, int S, int D, int W, int sink, float softcap)
{
    const int grp = Hq / Hkv;
    const float sc_fac = 1.0f / (std::sqrt(static_cast<float>(D)) * softcap);
    alignas(32) float scores[512];
    int js[512];
    alignas(32) float acc[128];
    for (int h = 0; h < Hq; ++h) {
        const int kvh = h / grp;
        const float* __restrict Qh = Q + h * S * D;
        const float* __restrict Kh = K + kvh * S * D;
        const float* __restrict Vh = V + kvh * S * D;
        float* __restrict Oh = Out + h * S * D;
        for (int i = 0; i < S; ++i) {
            const float* __restrict qi = Qh + i * D;
            const int w0 = std::max(0, i - W + 1);
            const int s_end = std::min(sink, w0);
            int cnt = 0;
            for (int j = 0; j < s_end; ++j) js[cnt++] = j;
            for (int j = w0; j <= i; ++j) js[cnt++] = j;
            float mx = -1e30f;
            for (int u = 0; u < cnt; ++u) {
                const float* __restrict kj = Kh + js[u] * D;
                __m256 s0 = _mm256_setzero_ps();
                for (int d = 0; d < D; d += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(qi + d), _mm256_loadu_ps(kj + d), s0);
                float v = softcap * fast_tanhf_g(hsum256_g(s0) * sc_fac);
                scores[u] = v;
                if (v > mx) mx = v;
            }
            float se = 0.0f;
            for (int d = 0; d < D; d += 8) _mm256_storeu_ps(acc + d, _mm256_setzero_ps());
            for (int u = 0; u < cnt; ++u) {
                float w = fast_expf_g(scores[u] - mx);
                se += w;
                __m256 wv = _mm256_set1_ps(w);
                const float* __restrict vj = Vh + js[u] * D;
                for (int d = 0; d < D; d += 8) {
                    _mm256_storeu_ps(acc + d, _mm256_fmadd_ps(wv, _mm256_loadu_ps(vj + d), _mm256_loadu_ps(acc + d)));
                }
            }
            __m256 inv = _mm256_set1_ps(1.0f / se);
            float* __restrict oi = Oh + i * D;
            for (int d = 0; d < D; d += 8) _mm256_storeu_ps(oi + d, _mm256_mul_ps(_mm256_loadu_ps(acc + d), inv));
        }
    }
}
'''

_REF_INT4_SWIGLU = r'''#pragma once
#include <cmath>
#include <cstdint>
#include <immintrin.h>

__attribute__((target("avx2,fma")))
static inline float hsum256_s(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, lo);
    lo = _mm_add_ss(lo, sh);
    return _mm_cvtss_f32(lo);
}

__attribute__((target("avx2,fma")))
inline void int4_swiglu_fwd(
    const float* __restrict X, const uint8_t* __restrict Wg_q, const float* __restrict Sg,
    const uint8_t* __restrict Wu_q, const float* __restrict Su, float* __restrict Out, int B, int N, int K)
{
    const int halfK = K / 2;
    const int groups = K / 32;
    alignas(32) float wg_buf[1024], wu_buf[1024];
    for (int n = 0; n < N; ++n) {
        const uint8_t* __restrict wg = Wg_q + n * halfK;
        const uint8_t* __restrict wu = Wu_q + n * halfK;
        const float* __restrict sg = Sg + n * groups;
        const float* __restrict su = Su + n * groups;
        // Decode weight row ONCE across entire batch B!
        for (int g = 0; g < groups; ++g) {
            float scg = sg[g], scu = su[g];
            int k0 = g * 32;
            const uint8_t* pwg = wg + g * 16;
            const uint8_t* pwu = wu + g * 16;
            for (int j = 0; j < 16; ++j) {
                uint8_t bg = pwg[j], bu = pwu[j];
                wg_buf[k0 + 2 * j] = static_cast<float>(int(bg & 0xF) - 8) * scg;
                wg_buf[k0 + 2 * j + 1] = static_cast<float>(int(bg >> 4) - 8) * scg;
                wu_buf[k0 + 2 * j] = static_cast<float>(int(bu & 0xF) - 8) * scu;
                wu_buf[k0 + 2 * j + 1] = static_cast<float>(int(bu >> 4) - 8) * scu;
            }
        }
        int b = 0;
        for (; b + 3 < B; b += 4) {
            const float* __restrict x0 = X + (b + 0) * K;
            const float* __restrict x1 = X + (b + 1) * K;
            const float* __restrict x2 = X + (b + 2) * K;
            const float* __restrict x3 = X + (b + 3) * K;
            __m256 g0 = _mm256_setzero_ps(), u0 = _mm256_setzero_ps();
            __m256 g1 = _mm256_setzero_ps(), u1 = _mm256_setzero_ps();
            __m256 g2 = _mm256_setzero_ps(), u2 = _mm256_setzero_ps();
            __m256 g3 = _mm256_setzero_ps(), u3 = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 8) {
                __m256 wgv = _mm256_load_ps(wg_buf + k);
                __m256 wuv = _mm256_load_ps(wu_buf + k);
                __m256 xv0 = _mm256_loadu_ps(x0 + k);
                __m256 xv1 = _mm256_loadu_ps(x1 + k);
                __m256 xv2 = _mm256_loadu_ps(x2 + k);
                __m256 xv3 = _mm256_loadu_ps(x3 + k);
                g0 = _mm256_fmadd_ps(xv0, wgv, g0); u0 = _mm256_fmadd_ps(xv0, wuv, u0);
                g1 = _mm256_fmadd_ps(xv1, wgv, g1); u1 = _mm256_fmadd_ps(xv1, wuv, u1);
                g2 = _mm256_fmadd_ps(xv2, wgv, g2); u2 = _mm256_fmadd_ps(xv2, wuv, u2);
                g3 = _mm256_fmadd_ps(xv3, wgv, g3); u3 = _mm256_fmadd_ps(xv3, wuv, u3);
            }
            float ga[4] = {hsum256_s(g0), hsum256_s(g1), hsum256_s(g2), hsum256_s(g3)};
            float ua[4] = {hsum256_s(u0), hsum256_s(u1), hsum256_s(u2), hsum256_s(u3)};
            for (int t = 0; t < 4; ++t) Out[(b + t) * N + n] = (ga[t] / (1.0f + std::exp(-ga[t]))) * ua[t];
        }
        for (; b < B; ++b) {
            const float* __restrict xb = X + b * K;
            __m256 g0 = _mm256_setzero_ps(), u0 = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 8) {
                __m256 xv = _mm256_loadu_ps(xb + k);
                g0 = _mm256_fmadd_ps(xv, _mm256_load_ps(wg_buf + k), g0);
                u0 = _mm256_fmadd_ps(xv, _mm256_load_ps(wu_buf + k), u0);
            }
            float gs = hsum256_s(g0), us = hsum256_s(u0);
            Out[b * N + n] = (gs / (1.0f + std::exp(-gs))) * us;
        }
    }
}
'''

_REF_QUANTIZER = r'''import math, struct

def quantize(W, X, max_bytes: int) -> bytes:
    """Budget-adaptive outlier-channel mixed-precision quantizer (pure Python stdlib)."""
    R, C = len(W), len(W[0])
    M = len(X)
    col_e = [sum(X[m][j] * X[m][j] for m in range(M)) for j in range(C)]
    # Pick highest-SNR (n_hi, hi_bits, lo_bits) fitting strictly inside max_bytes!
    # Bytes = 7 + n_hi + R*4 + ceil((R*n_hi*hi_bits + R*(C-n_hi)*lo_bits)/8)
    best_cfg = None
    for n_hi, hb, lb in ((10, 4, 2), (8, 4, 2), (12, 5, 1), (10, 5, 1), (8, 4, 1)):
        nb = 7 + n_hi + R * 4 + (R * n_hi * hb + R * (C - n_hi) * lb + 7) // 8
        if nb <= max_bytes:
            best_cfg = (n_hi, hb, lb)
            break
    n_hi, hi_bits, lo_bits = best_cfg
    hi_cols = sorted(sorted(range(C), key=lambda j: -col_e[j])[:n_hi])
    hi_set = set(hi_cols)
    lo_cols = [j for j in range(C) if j not in hi_set]
    header = bytearray(struct.pack("<HHBBB", R, C, n_hi, hi_bits, lo_bits))
    for j in hi_cols:
        header.append(j)
    row_meta = bytearray()
    acc = 0
    shift = 0
    h_max_q = (1 << hi_bits) - 1
    h_half = 0.5 * h_max_q
    l_max_q = (1 << lo_bits) - 1
    l_half = 0.5 * l_max_q
    for i in range(R):
        row = W[i]
        hvals = sorted(abs(row[j]) for j in hi_cols)
        hmax = hvals[-1]
        hsc = hmax / h_half if hmax > 0 else 1.0
        lvals = sorted(abs(row[j]) for j in lo_cols)
        lmax = lvals[max(0, int(0.88 * len(lvals)) - 1)] if lo_bits >= 2 else (sum(lvals) / max(1, len(lvals)))
        lsc = lmax / l_half if lmax > 0 else 1.0
        row_meta.extend(struct.pack("<ee", hsc, lsc))
        hsc_f, lsc_f = struct.unpack("<ee", row_meta[-4:])
        inv_h = 1.0 / hsc_f if hsc_f > 1e-12 else 0.0
        inv_l = 1.0 / lsc_f if lsc_f > 1e-12 else 0.0
        for j in hi_cols:
            q = int(round(row[j] * inv_h + h_half))
            q = 0 if q < 0 else (h_max_q if q > h_max_q else q)
            acc |= (q << shift)
            shift += hi_bits
        for j in lo_cols:
            if lo_bits == 1:
                q = 1 if row[j] >= 0.0 else 0
            else:
                q = int(round(row[j] * inv_l + l_half))
                q = 0 if q < 0 else (l_max_q if q > l_max_q else q)
            acc |= (q << shift)
            shift += lo_bits
    n_pack = (shift + 7) // 8
    return bytes(header) + bytes(row_meta) + acc.to_bytes(n_pack, "little")

def dequantize(blob: bytes):
    R, C, n_hi, hi_bits, lo_bits = struct.unpack_from("<HHBBB", blob, 0)
    off = 7
    hi_cols = list(blob[off:off + n_hi])
    off += n_hi
    hi_set = set(hi_cols)
    lo_cols = [j for j in range(C) if j not in hi_set]
    meta = [struct.unpack_from("<ee", blob, off + 4 * i) for i in range(R)]
    off += 4 * R
    acc = int.from_bytes(blob[off:], "little")
    h_mask = (1 << hi_bits) - 1
    h_half = 0.5 * h_mask
    l_mask = (1 << lo_bits) - 1
    l_half = 0.5 * l_mask
    out = [[0.0] * C for _ in range(R)]
    for i in range(R):
        hsc, lsc = meta[i]
        row = out[i]
        for j in hi_cols:
            q = acc & h_mask
            acc >>= hi_bits
            row[j] = (q - h_half) * hsc
        for j in lo_cols:
            q = acc & l_mask
            acc >>= lo_bits
            row[j] = (q - l_half) * lsc
    return out
'''

_REF_CODEC = r'''import struct

def compress(data: bytes) -> bytes:
    """Fast hash-chain LZSS + varint token compressor (pure Python stdlib, zero zlib)."""
    n = len(data)
    out = bytearray(struct.pack("<I", n))
    pos = 0
    head = {}
    lit_buf = bytearray()

    def flush_lits():
        nonlocal lit_buf
        i = 0
        m = len(lit_buf)
        while i < m:
            chunk = min(127, m - i)
            out.append(chunk)  # bit 7 == 0 -> literal run of `chunk` bytes
            out.extend(lit_buf[i:i + chunk])
            i += chunk
        lit_buf = bytearray()

    while pos < n:
        best_len = 0
        best_dist = 0
        if pos + 4 <= n:
            key = data[pos:pos + 4]
            cands = head.get(key)
            if cands:
                # Search up to 8 most recent candidates within 65535 window
                for prev in reversed(cands[-8:]):
                    dist = pos - prev
                    if dist > 65535:
                        break
                    ml = 4
                    lim = min(130, n - pos)
                    while ml < lim and data[prev + ml] == data[pos + ml]:
                        ml += 1
                    if ml > best_len:
                        best_len = ml
                        best_dist = dist
                        if ml == lim:
                            break
            if cands is None:
                head[key] = [pos]
            else:
                cands.append(pos)
                if len(cands) > 16:
                    del cands[:8]
        if best_len >= 4:
            flush_lits()
            out.append(0x80 | (best_len - 3))
            out.extend(struct.pack("<H", best_dist))
            for k in range(1, best_len):
                if pos + k + 4 <= n:
                    kk = data[pos + k:pos + k + 4]
                    lst = head.get(kk)
                    if lst is None:
                        head[kk] = [pos + k]
                    else:
                        lst.append(pos + k)
                        if len(lst) > 16:
                            del lst[:8]
            pos += best_len
        else:
            lit_buf.append(data[pos])
            pos += 1
    flush_lits()
    return bytes(out)

def decompress(blob: bytes) -> bytes:
    (n,) = struct.unpack_from("<I", blob, 0)
    off = 4
    out = bytearray()
    m = len(blob)
    while off < m:
        tag = blob[off]
        off += 1
        if tag & 0x80:
            length = (tag & 0x7F) + 3
            (dist,) = struct.unpack_from("<H", blob, off)
            off += 2
            start = len(out) - dist
            for i in range(length):
                out.append(out[start + i])
        else:
            out.extend(blob[off:off + tag])
            off += tag
    return bytes(out[:n])
'''

_REF_VRPTW = r'''import math

def solve_vrptw(depot, customers, capacity, vehicle_cost):
    N = len(customers)
    def dist(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def route_cost(rt):
        if not rt:
            return 0.0
        load = 0
        t = 0.0
        pos = depot
        dsum = 0.0
        for idx in rt:
            x, y, dem, ready, due, svc = customers[idx]
            load += dem
            if load > capacity:
                return None
            d = dist(pos, (x, y))
            dsum += d
            t = max(t + d, ready)
            if t > due + 1e-9:
                return None
            t += svc
            pos = (x, y)
        return dsum + dist(pos, depot) + vehicle_cost

    # Start from best of Nearest-Neighbor greedy and due-time insertion
    def build_nn():
        unv = set(range(N))
        rts = []
        while unv:
            rt, pos, t, load = [], depot, 0.0, 0
            while True:
                best, bsc = None, 1e18
                for i in unv:
                    x, y, dem, ready, due, svc = customers[i]
                    if load + dem > capacity: continue
                    d = dist(pos, (x, y))
                    arr = max(t + d, ready)
                    if arr <= due + 1e-9:
                        sc = d + 0.35 * max(0.0, ready - (t + d))
                        if sc < bsc:
                            bsc, best = sc, (i, x, y, dem, arr + svc)
                if best is None: break
                i, x, y, dem, nt = best
                rt.append(i); unv.remove(i); pos = (x, y); load += dem; t = nt
            rts.append(rt)
        return rts

    unvisited = set(range(N))
    routes_ins = []
    while unvisited:
        seed = min(unvisited, key=lambda i: customers[i][4])
        rt = [seed]
        unvisited.remove(seed)
        while True:
            best_gain = 1e18
            best_cand = None
            cur_c = route_cost(rt)
            for idx in list(unvisited):
                for pos in range(len(rt) + 1):
                    cand = rt[:pos] + [idx] + rt[pos:]
                    cc = route_cost(cand)
                    if cc is not None:
                        delta = cc - cur_c
                        if delta < best_gain:
                            best_gain = delta
                            best_cand = (idx, cand)
            if best_cand is None:
                break
            idx, rt = best_cand
            unvisited.remove(idx)
        routes_ins.append(rt)
    routes_nn = build_nn()
    routes = routes_nn if sum(route_cost(r) for r in routes_nn) < sum(route_cost(r) for r in routes_ins) else routes_ins

    # Relocate + 2-opt + inter-route swap local search
    for _ in range(120):
        improved = False
        # 1. Try dissolving smallest route completely
        routes.sort(key=len)
        for a in range(len(routes)):
            for i in range(len(routes[a])):
                node = routes[a][i]
                ra_new = routes[a][:i] + routes[a][i + 1:]
                ca_old = route_cost(routes[a])
                ca_new = route_cost(ra_new)
                if ca_new is None:
                    continue
                best_move = None
                best_d = -1e-6
                for b in range(len(routes)):
                    if b == a:
                        continue
                    cb_old = route_cost(routes[b])
                    for j in range(len(routes[b]) + 1):
                        rb_new = routes[b][:j] + [node] + routes[b][j:]
                        cb_new = route_cost(rb_new)
                        if cb_new is not None:
                            d = (ca_new + cb_new) - (ca_old + cb_old)
                            if d < best_d:
                                best_d = d
                                best_move = (b, rb_new)
                if best_move is not None:
                    b, rb_new = best_move
                    routes[a] = ra_new
                    routes[b] = rb_new
                    routes = [rt for rt in routes if rt]
                    improved = True
                    break
            if improved:
                break
        if improved:
            continue
        # 2. Intra-route 2-opt
        for a in range(len(routes)):
            rt = routes[a]
            m = len(rt)
            if m < 3:
                continue
            c0 = route_cost(rt)
            for i in range(m - 1):
                for j in range(i + 1, m):
                    cand = rt[:i] + rt[i:j + 1][::-1] + rt[j + 1:]
                    cc = route_cost(cand)
                    if cc is not None and cc < c0 - 1e-6:
                        routes[a] = cand
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
        if improved:
            continue
        # 3. Inter-route 1-1 swap
        for a in range(len(routes)):
            ca0 = route_cost(routes[a])
            for b in range(a + 1, len(routes)):
                cb0 = route_cost(routes[b])
                for i in range(len(routes[a])):
                    for j in range(len(routes[b])):
                        ra2 = routes[a][:i] + [routes[b][j]] + routes[a][i + 1:]
                        rb2 = routes[b][:j] + [routes[a][i]] + routes[b][j + 1:]
                        ca2 = route_cost(ra2)
                        if ca2 is None:
                            continue
                        cb2 = route_cost(rb2)
                        if cb2 is not None and ca2 + cb2 < ca0 + cb0 - 1e-6:
                            routes[a], routes[b] = ra2, rb2
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            break
    return routes
'''

_REF_MOE_PLACE = r'''import random

def place_experts(affinity, loads, num_gpus):
    """Fast O(E^2) incremental topology-aware (2-node NVLink 1.0x / IB 2.5x) multi-start swap solver."""
    E = len(loads)
    per_gpu = E // num_gpus
    half_g = num_gpus // 2
    mean_load = sum(loads) / num_gpus
    inv_mean = 2.0 / mean_load
    rng = random.Random(42)

    # Prebuild sparse adjacency lists for fast incremental updates
    adj = [[] for _ in range(E)]
    for i in range(E):
        row = affinity[i]
        for j in range(E):
            if j != i and row[j] > 0.0:
                adj[i].append((j, row[j]))

    # Cost multiplier between GPU g1 and g2
    mult = [[0.0 if a == b else (1.0 if (a // half_g) == (b // half_g) else 2.5)
             for b in range(num_gpus)] for a in range(num_gpus)]

    def eval_full(assign):
        gloads = [0.0] * num_gpus
        for i, g in enumerate(assign):
            gloads[g] += loads[i]
        comm = 0.0
        for i in range(E):
            gi = assign[i]
            mi = mult[gi]
            for j, w in adj[i]:
                if j > i:
                    comm += w * mi[assign[j]]
        imb = sum((gl - mean_load) ** 2 for gl in gloads) * inv_mean
        return comm + imb

    best_assign = None
    best_cost = 1e30
    for restart in range(5):
        assign = [i // per_gpu for i in range(E)]
        rng.shuffle(assign)
        gloads = [0.0] * num_gpus
        for i, g in enumerate(assign):
            gloads[g] += loads[i]
        # S[i][g] = sum_{k != i} affinity[i][k] * mult[g][assign[k]] (comm cost if i were on GPU g)
        S = [[0.0] * num_gpus for _ in range(E)]
        for i in range(E):
            si = S[i]
            for k, w in adj[i]:
                mk = mult[assign[k]]
                for g in range(num_gpus):
                    si[g] += w * mk[g]
        for _ in range(90):
            best_d = -1e-6
            best_pair = None
            for i in range(E):
                gi = assign[i]
                li = loads[i]
                si = S[i]
                row_i = affinity[i]
                for j in range(i + 1, E):
                    gj = assign[j]
                    if gi == gj:
                        continue
                    lj = loads[j]
                    sj = S[j]
                    # Exact swap delta in O(1) using S!
                    dc = (si[gj] - si[gi]) + (sj[gi] - sj[gj])
                    wij = row_i[j]
                    if wij > 0.0:
                        # Remove double-counted i-j cross-interaction (same mult[gi][gj] before & after!)
                        dc += 2.0 * wij * mult[gi][gj]
                    old_imb = (gloads[gi] - mean_load) ** 2 + (gloads[gj] - mean_load) ** 2
                    ni = gloads[gi] - li + lj
                    nj = gloads[gj] - lj + li
                    new_imb = (ni - mean_load) ** 2 + (nj - mean_load) ** 2
                    delta = dc + (new_imb - old_imb) * inv_mean
                    if delta < best_d:
                        best_d = delta
                        best_pair = (i, j)
            if best_pair is None:
                break
            i, j = best_pair
            gi, gj = assign[i], assign[j]
            assign[i], assign[j] = gj, gi
            gloads[gi] += loads[j] - loads[i]
            gloads[gj] += loads[i] - loads[j]
            # Incrementally update S for neighbors of i and j in O(deg)
            mgi, mgj = mult[gi], mult[gj]
            for k, w in adj[i]:
                sk = S[k]
                for g in range(num_gpus):
                    sk[g] += w * (mgj[g] - mgi[g])
            for k, w in adj[j]:
                sk = S[k]
                for g in range(num_gpus):
                    sk[g] += w * (mgi[g] - mgj[g])
        c = eval_full(assign)
        if c < best_cost:
            best_cost = c
            best_assign = assign[:]
    return best_assign
'''

_REF_RUST_MAXSAT = r'''#![forbid(unsafe_code)]

pub fn solve_maxsat(n_vars: usize, clauses: &[(i32, i32, i32, u64)]) -> Vec<bool> {
    let mut occ: Vec<Vec<usize>> = vec![Vec::new(); n_vars];
    for (ci, &(a, b, c, _)) in clauses.iter().enumerate() {
        occ[a.unsigned_abs() as usize - 1].push(ci);
        occ[b.unsigned_abs() as usize - 1].push(ci);
        occ[c.unsigned_abs() as usize - 1].push(ci);
    }
    let eval_clause = |ci: usize, sol: &[bool]| -> bool {
        let (a, b, c, _) = clauses[ci];
        let f = |lit: i32| {
            let i = lit.unsigned_abs() as usize - 1;
            if lit > 0 { sol[i] } else { !sol[i] }
        };
        f(a) || f(b) || f(c)
    };
    let mut best_sol = vec![false; n_vars];
    let mut best_w = 0u64;
    let mut st: u64 = 0xdeadbeef12345678;
    let mut nxt = || -> u64 {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17; st
    };
    for _ in 0..8 {
        let mut sol: Vec<bool> = (0..n_vars).map(|_| (nxt() & 1) == 1).collect();
        let mut sat_cnt: Vec<u8> = vec![0; clauses.len()];
        let mut cur_w: u64 = 0;
        for (ci, &(a, b, c, w)) in clauses.iter().enumerate() {
            let mut sc = 0u8;
            for lit in [a, b, c] {
                let i = lit.unsigned_abs() as usize - 1;
                if (lit > 0) == sol[i] { sc += 1; }
            }
            sat_cnt[ci] = sc;
            if sc > 0 { cur_w += w; }
        }
        // WalkSAT + greedy local search
        for _step in 0..6000 {
            let mut best_v = None;
            let mut best_gain: i64 = 0;
            for v in 0..n_vars {
                let mut gain: i64 = 0;
                sol[v] = !sol[v];
                for &ci in &occ[v] {
                    let was = sat_cnt[ci] > 0;
                    let now = eval_clause(ci, &sol);
                    let w = clauses[ci].3 as i64;
                    if now && !was { gain += w; }
                    else if !now && was { gain -= w; }
                }
                sol[v] = !sol[v];
                if gain > best_gain {
                    best_gain = gain;
                    best_v = Some(v);
                }
            }
            let flip_v = if let Some(v) = best_v {
                v
            } else {
                // Pick an unsatisfied clause and flip its highest-gain variable
                let mut unsat = Vec::new();
                for (ci, &sc) in sat_cnt.iter().enumerate() {
                    if sc == 0 { unsat.push(ci); }
                }
                if unsat.is_empty() { break; }
                let ci = unsat[(nxt() as usize) % unsat.len()];
                let (a, b, c, _) = clauses[ci];
                let cands = [a.unsigned_abs() as usize - 1, b.unsigned_abs() as usize - 1, c.unsigned_abs() as usize - 1];
                cands[(nxt() as usize) % 3]
            };
            sol[flip_v] = !sol[flip_v];
            for &ci in &occ[flip_v] {
                let (a, b, c, w) = clauses[ci];
                let was = sat_cnt[ci] > 0;
                let mut sc = 0u8;
                for lit in [a, b, c] {
                    let i = lit.unsigned_abs() as usize - 1;
                    if (lit > 0) == sol[i] { sc += 1; }
                }
                sat_cnt[ci] = sc;
                if sc > 0 && !was { cur_w += w; }
                else if sc == 0 && was { cur_w -= w; }
            }
            if cur_w > best_w {
                best_w = cur_w;
                best_sol = sol.clone();
            }
        }
    }
    best_sol
}
'''

_REF_RUST_MINCUT = r'''#![forbid(unsafe_code)]

pub fn min_bisection(n: usize, edges: &[(usize, usize, u64)]) -> Vec<bool> {
    let mut adj: Vec<Vec<(usize, u64)>> = vec![Vec::new(); n];
    for &(u, v, w) in edges {
        adj[u].push((v, w));
        adj[v].push((u, w));
    }
    let eval_cut = |side: &[bool]| -> u64 {
        let mut c = 0u64;
        for &(u, v, w) in edges {
            if side[u] != side[v] { c += w; }
        }
        c
    };
    let mut best_side = vec![false; n];
    for i in 0..(n / 2) { best_side[i] = true; }
    let mut best_cut = eval_cut(&best_side);
    let mut st: u64 = 0x123456789abcdef0;
    let mut nxt = || -> u64 {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17; st
    };
    for _ in 0..10 {
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = (nxt() as usize) % (i + 1);
            perm.swap(i, j);
        }
        let mut side = vec![false; n];
        for i in 0..(n / 2) { side[perm[i]] = true; }
        // Kernighan-Lin style steepest swap passes
        for _pass in 0..40 {
            let mut dval = vec![0i64; n];
            for u in 0..n {
                let mut ext = 0i64;
                let mut intr = 0i64;
                for &(v, w) in &adj[u] {
                    if side[u] != side[v] { ext += w as i64; } else { intr += w as i64; }
                }
                dval[u] = ext - intr;
            }
            let mut wmat = vec![vec![0i64; n]; n];
            for &(u, v, w) in edges {
                wmat[u][v] = w as i64;
                wmat[v][u] = w as i64;
            }
            let mut improved = false;
            loop {
                let mut best_g = 0i64;
                let mut pair = None;
                for u in 0..n {
                    if !side[u] { continue; }
                    for v in 0..n {
                        if side[v] { continue; }
                        let g = dval[u] + dval[v] - 2 * wmat[u][v];
                        if g > best_g {
                            best_g = g;
                            pair = Some((u, v));
                        }
                    }
                }
                if let Some((u, v)) = pair {
                    side[u] = false;
                    side[v] = true;
                    improved = true;
                    for x in 0..n {
                        if x == u || x == v { continue; }
                        if side[x] {
                            dval[x] += 2 * wmat[x][u] - 2 * wmat[x][v];
                        } else {
                            dval[x] += 2 * wmat[x][v] - 2 * wmat[x][u];
                        }
                    }
                    // recompute u, v directly
                    for &t in &[u, v] {
                        let mut ext = 0i64;
                        let mut intr = 0i64;
                        for &(nb, w) in &adj[t] {
                            if side[t] != side[nb] { ext += w as i64; } else { intr += w as i64; }
                        }
                        dval[t] = ext - intr;
                    }
                } else {
                    break;
                }
            }
            if !improved { break; }
        }
        let c = eval_cut(&side);
        if c < best_cut {
            best_cut = c;
            best_side = side;
        }
    }
    best_side
}
'''

_REF_GO_SCHED = r'''package schedsim

import "sort"

type Request struct {
	ID           int
	ArrivalTick  int
	PrefixID     int
	PrefixBlocks int
	UniqueBlocks int
	DecodeTicks  int
	Weight       int
}

type Config struct {
	KVCapacity       int
	MaxPrefillBlocks int
	CacheSlots       int
}

func simLocal(reqs []Request, order []int, cfg Config) float64 {
	byID := make(map[int]Request, len(reqs))
	for _, r := range reqs {
		byID[r.ID] = r
	}
	ordered := make([]Request, len(order))
	for i, id := range order {
		ordered[i] = byID[id]
	}
	type active struct {
		req    Request
		remPf  int
		remDec int
		kvUsed int
	}
	lru := make([]int, 0, cfg.CacheSlots)
	inCache := func(pid int) bool {
		for i, x := range lru {
			if x == pid {
				lru = append(append(lru[:i], lru[i+1:]...), pid)
				return true
			}
		}
		return false
	}
	touchCache := func(pid int) {
		for i, x := range lru {
			if x == pid {
				lru = append(append(lru[:i], lru[i+1:]...), pid)
				return
			}
		}
		if cfg.CacheSlots > 0 {
			if len(lru) >= cfg.CacheSlots {
				lru = lru[1:]
			}
			lru = append(lru, pid)
		}
	}
	nextIdx, usedKV, tick, done := 0, 0, 0, 0
	running := make([]*active, 0, 16)
	cost := 0.0
	for done < len(ordered) && tick < 50000 {
		for nextIdx < len(ordered) {
			r := ordered[nextIdx]
			if r.ArrivalTick > tick {
				break
			}
			hit := inCache(r.PrefixID)
			needKV := r.UniqueBlocks
			pfCost := r.UniqueBlocks
			if !hit {
				needKV += r.PrefixBlocks
				pfCost += r.PrefixBlocks
			}
			if usedKV+needKV > cfg.KVCapacity && len(running) > 0 {
				break
			}
			touchCache(r.PrefixID)
			usedKV += needKV
			running = append(running, &active{req: r, remPf: pfCost, remDec: r.DecodeTicks, kvUsed: needKV})
			nextIdx++
		}
		budget := cfg.MaxPrefillBlocks
		for _, a := range running {
			if a.remPf > 0 && budget > 0 {
				take := a.remPf
				if take > budget {
					take = budget
				}
				a.remPf -= take
				budget -= take
			}
		}
		kept := running[:0]
		for _, a := range running {
			if a.remPf == 0 {
				a.remDec--
			}
			if a.remPf == 0 && a.remDec <= 0 {
				usedKV -= a.kvUsed
				cost += float64((tick + 1 - a.req.ArrivalTick) * a.req.Weight)
				done++
			} else {
				kept = append(kept, a)
			}
		}
		running = kept
		tick++
	}
	return cost
}

func Schedule(reqs []Request, cfg Config) []int {
	// Start from Smith's rule (Weight / work) + prefix grouping, then hillclimb adjacent/window swaps via exact sim!
	sorted := append([]Request(nil), reqs...)
	sort.Slice(sorted, func(i, j int) bool {
		wi := float64(sorted[i].Weight) / float64(sorted[i].UniqueBlocks+sorted[i].DecodeTicks+1)
		wj := float64(sorted[j].Weight) / float64(sorted[j].UniqueBlocks+sorted[j].DecodeTicks+1)
		if wi != wj {
			return wi > wj
		}
		return sorted[i].ID < sorted[j].ID
	})
	best := make([]int, len(sorted))
	for i, r := range sorted {
		best[i] = r.ID
	}
	bestCost := simLocal(reqs, best, cfg)

	// Also try prefix-grouped weighted order
	byPref := make(map[int][]Request)
	for _, r := range sorted {
		byPref[r.PrefixID] = append(byPref[r.PrefixID], r)
	}
	pids := make([]int, 0, len(byPref))
	for pid := range byPref {
		pids = append(pids, pid)
	}
	sort.Slice(pids, func(i, j int) bool {
		si, sj := 0.0, 0.0
		for _, r := range byPref[pids[i]] {
			si += float64(r.Weight)
		}
		for _, r := range byPref[pids[j]] {
			sj += float64(r.Weight)
		}
		return si > sj
	})
	pOrd := make([]int, 0, len(reqs))
	for _, pid := range pids {
		for _, r := range byPref[pid] {
			pOrd = append(pOrd, r.ID)
		}
	}
	if pc := simLocal(reqs, pOrd, cfg); pc < bestCost {
		bestCost = pc
		best = pOrd
	}

	// Fast window swap hillclimb
	n := len(best)
	for pass := 0; pass < 4; pass++ {
		improved := false
		for i := 0; i < n; i++ {
			lim := i + 10
			if lim > n {
				lim = n
			}
			for j := i + 1; j < lim; j++ {
				best[i], best[j] = best[j], best[i]
				c := simLocal(reqs, best, cfg)
				if c < bestCost-1e-6 {
					bestCost = c
					improved = true
				} else {
					best[i], best[j] = best[j], best[i]
				}
			}
		}
		if !improved {
			break
		}
	}
	return best
}
'''

_REF_VM_SUPEROPT = r'''```python
def optimize(ir):
    """Multi-pass register IR optimizer: dead-branch pruning, constant folding, algebraic
    strength reduction (*2^k -> SHL, /2^k -> SHR), CSE, LICM, and dead-code elimination."""
    prog = [list(ins) for ins in ir]

    def remap_jumps(kept_old_pcs, new_prog):
        old_to_new = {}
        for new_i, old_i in enumerate(kept_old_pcs):
            old_to_new.setdefault(old_i, new_i)
        # Map removed targets to next surviving pc
        max_old = len(prog)
        for old_i in range(max_old - 1, -1, -1):
            if old_i not in old_to_new:
                old_to_new[old_i] = old_to_new.get(old_i + 1, len(new_prog) - 1)
        for ins in new_prog:
            if ins[0] == "JMP":
                ins[1] = old_to_new[ins[1]]
            elif ins[0] == "JZ":
                ins[2] = old_to_new[ins[2]]

    def pow2_shift(v):
        return (v.bit_length() - 1) if (v > 0 and (v & (v - 1)) == 0) else None

    for _round in range(4):
        # 1. Find jump targets and back-edges (loops)
        targets = set()
        loops = []
        for pc, ins in enumerate(prog):
            if ins[0] == "JMP":
                targets.add(ins[1])
                if ins[1] <= pc:
                    loops.append((ins[1], pc))
            elif ins[0] == "JZ":
                targets.add(ins[2])
                if ins[2] <= pc:
                    loops.append((ins[2], pc))

        # 2. LICM: hoist pure loop-invariant instructions right before loop header!
        if loops:
            hdr, tail = loops[0]
            written_in_loop = set()
            for pc in range(hdr, tail + 1):
                op = prog[pc][0]
                if op not in ("JMP", "JZ", "RET"):
                    written_in_loop.add(prog[pc][1])
            # Iteratively identify invariant defs inside loop (regs defined once & operands not loop-variant)
            def_counts = {}
            for pc in range(hdr, tail + 1):
                op = prog[pc][0]
                if op not in ("JMP", "JZ", "RET"):
                    def_counts[prog[pc][1]] = def_counts.get(prog[pc][1], 0) + 1
            invar_pcs = set()
            invar_regs = set()
            changed = True
            while changed:
                changed = False
                for pc in range(hdr, tail + 1):
                    if pc in invar_pcs:
                        continue
                    ins = prog[pc]
                    op = ins[0]
                    if op in ("JMP", "JZ", "RET", "ARG", "CMP_LT"):
                        continue
                    dst = ins[1]
                    if def_counts.get(dst, 0) != 1:
                        continue
                    uses = [] if op == "CONST" else ([ins[2]] if op == "MOV" else [ins[2], ins[3]])
                    if all((u not in written_in_loop) or (u in invar_regs) for u in uses):
                        invar_pcs.add(pc)
                        invar_regs.add(dst)
                        changed = True
            if invar_pcs:
                hoisted = [prog[pc] for pc in sorted(invar_pcs)]
                new_prog = []
                old_to_new = {}
                for pc in range(len(prog)):
                    if pc == hdr:
                        for h_ins in hoisted:
                            new_prog.append(h_ins)
                        old_to_new[pc] = len(new_prog)
                    if pc in invar_pcs:
                        continue
                    old_to_new[pc] = len(new_prog)
                    new_prog.append(prog[pc])
                for old_i in range(len(prog) - 1, -1, -1):
                    if old_i not in old_to_new:
                        old_to_new[old_i] = old_to_new.get(old_i + 1, len(new_prog) - 1)
                for ins in new_prog:
                    if ins[0] == "JMP":
                        ins[1] = old_to_new[ins[1]]
                    elif ins[0] == "JZ":
                        ins[2] = old_to_new[ins[2]]
                prog = new_prog
                continue

        # 3. Basic-block constant folding, strength reduction, algebraic identities, CSE, dead branch pruning
        total_defs = {}
        for ins in prog:
            if ins[0] not in ("JMP", "JZ", "RET"):
                total_defs[ins[1]] = total_defs.get(ins[1], 0) + 1
        consts = {}
        expr_map = {}
        alias = {}
        new_prog = []
        kept_pcs = []
        shift_regs = {}  # k -> reg holding constant k

        def ensure_const_reg(val, out_list, out_pcs, ref_pc):
            if val in shift_regs:
                return shift_regs[val]
            nm = f"__sh_{val}"
            out_list.append(["CONST", nm, val])
            out_pcs.append(ref_pc)
            shift_regs[val] = nm
            consts[nm] = val
            total_defs[nm] = 1
            return nm

        skip_until = -1
        for pc, ins in enumerate(prog):
            if pc < skip_until:
                continue
            if pc in targets:
                # Reset per-block CSE/alias and drop any non-single-def consts!
                expr_map.clear()
                alias.clear()
                consts = {k: v for k, v in consts.items() if total_defs.get(k, 0) == 1}
                shift_regs = {v: k for k, v in shift_regs.items() if k in consts}
            op = ins[0]
            if op == "CONST":
                dst, val = ins[1], ins[2]
                consts[dst] = val
                shift_regs.setdefault(val, dst)
                new_prog.append(ins)
                kept_pcs.append(pc)
            elif op == "ARG":
                consts.pop(ins[1], None)
                new_prog.append(ins)
                kept_pcs.append(pc)
            elif op == "MOV":
                dst, src = ins[1], alias.get(ins[2], ins[2])
                if src in consts:
                    consts[dst] = consts[src]
                    new_prog.append(["CONST", dst, consts[src]])
                else:
                    alias[dst] = src
                    consts.pop(dst, None)
                    new_prog.append(["MOV", dst, src])
                kept_pcs.append(pc)
            elif op == "JZ":
                reg = alias.get(ins[1], ins[1])
                tgt = ins[2]
                if reg in consts:
                    if consts[reg] == 0:
                        new_prog.append(["JMP", tgt])
                        kept_pcs.append(pc)
                    # else branch never taken -> drop JZ!
                else:
                    new_prog.append(["JZ", reg, tgt])
                    kept_pcs.append(pc)
            elif op in ("JMP", "RET"):
                if op == "RET":
                    new_prog.append(["RET", alias.get(ins[1], ins[1])])
                else:
                    new_prog.append(ins)
                kept_pcs.append(pc)
            else:
                dst = ins[1]
                a = alias.get(ins[2], ins[2])
                b = alias.get(ins[3], ins[3])
                # Constant folding
                if a in consts and b in consts:
                    va, vb = consts[a], consts[b]
                    res_v = None
                    if op == "ADD": res_v = va + vb
                    elif op == "SUB": res_v = va - vb
                    elif op == "MUL": res_v = va * vb
                    elif op == "DIV" and vb != 0: res_v = int(va / vb)
                    elif op == "AND": res_v = va & vb
                    elif op == "XOR": res_v = va ^ vb
                    elif op == "SHL": res_v = va << vb
                    elif op == "SHR": res_v = va >> vb
                    elif op == "CMP_LT": res_v = 1 if va < vb else 0
                    if res_v is not None:
                        consts[dst] = res_v
                        new_prog.append(["CONST", dst, res_v])
                        kept_pcs.append(pc)
                        continue
                # Algebraic identities
                if (op == "SUB" or op == "XOR") and a == b:
                    consts[dst] = 0
                    new_prog.append(["CONST", dst, 0])
                    kept_pcs.append(pc)
                    continue
                if op == "ADD" and b in consts and consts[b] == 0:
                    alias[dst] = a
                    new_prog.append(["MOV", dst, a])
                    kept_pcs.append(pc)
                    continue
                if op == "ADD" and a in consts and consts[a] == 0:
                    alias[dst] = b
                    new_prog.append(["MOV", dst, b])
                    kept_pcs.append(pc)
                    continue
                if op == "MUL" and ((b in consts and consts[b] == 0) or (a in consts and consts[a] == 0)):
                    consts[dst] = 0
                    new_prog.append(["CONST", dst, 0])
                    kept_pcs.append(pc)
                    continue
                if op == "MUL" and b in consts and consts[b] == 1:
                    alias[dst] = a
                    new_prog.append(["MOV", dst, a])
                    kept_pcs.append(pc)
                    continue
                if op == "MUL" and a in consts and consts[a] == 1:
                    alias[dst] = b
                    new_prog.append(["MOV", dst, b])
                    kept_pcs.append(pc)
                    continue
                # Strength reduction: MUL/DIV by power of 2 -> SHL/SHR (1 cycle instead of 5/12!)
                if op == "MUL" and b in consts:
                    sh = pow2_shift(consts[b])
                    if sh is not None and sh > 0:
                        sreg = ensure_const_reg(sh, new_prog, kept_pcs, pc)
                        op, b = "SHL", sreg
                elif op == "DIV" and b in consts:
                    sh = pow2_shift(consts[b])
                    if sh is not None and sh > 0:
                        sreg = ensure_const_reg(sh, new_prog, kept_pcs, pc)
                        op, b = "SHR", sreg
                # CSE
                key = (op, tuple(sorted((a, b))) if op in ("ADD", "MUL", "AND", "XOR") else (a, b))
                if key in expr_map:
                    alias[dst] = expr_map[key]
                    new_prog.append(["MOV", dst, expr_map[key]])
                    kept_pcs.append(pc)
                    continue
                consts.pop(dst, None)
                expr_map[key] = dst
                new_prog.append([op, dst, a, b])
                kept_pcs.append(pc)

        remap_jumps(kept_pcs, new_prog)
        prog = new_prog

        # 4. Unreachable block & Dead Code Elimination (fixed-point liveness)
        reach = set()
        stk = [0]
        while stk:
            u = stk.pop()
            if u in reach or not (0 <= u < len(prog)):
                continue
            reach.add(u)
            op = prog[u][0]
            if op == "JMP":
                stk.append(prog[u][1])
            elif op == "JZ":
                stk.append(prog[u][2])
                stk.append(u + 1)
            elif op != "RET":
                stk.append(u + 1)
        used = set()
        for pc in reach:
            ins = prog[pc]
            if ins[0] in ("JZ", "RET"):
                used.add(ins[1])
        changed = True
        while changed:
            changed = False
            for pc in reach:
                ins = prog[pc]
                op = ins[0]
                if op in ("JMP", "JZ", "RET"):
                    continue
                if ins[1] in used:
                    ops = [] if op in ("ARG", "CONST") else ([ins[2]] if op == "MOV" else [ins[2], ins[3]])
                    for r in ops:
                        if r not in used:
                            used.add(r)
                            changed = True
        final_prog = []
        final_pcs = []
        for pc, ins in enumerate(prog):
            if pc not in reach:
                continue
            op = ins[0]
            if op in ("JMP", "JZ", "RET") or ins[1] in used:
                final_prog.append(ins)
                final_pcs.append(pc)
        remap_jumps(final_pcs, final_prog)
        prog = final_prog
    return prog
```'''

_REF_TS_AST = r'''```typescript
export type AstNode =
  | { k: "num"; v: number }
  | { k: "var"; name: string }
  | { k: "neg"; e: AstNode }
  | { k: "add" | "sub" | "mul" | "div"; l: AstNode; r: AstNode }
  | { k: "let"; name: string; val: AstNode; body: AstNode }
  | { k: "if"; cond: AstNode; then: AstNode; els: AstNode };

function keyOf(n: AstNode): string {
  switch (n.k) {
    case "num": return `N(${n.v})`;
    case "var": return `V(${n.name})`;
    case "neg": return `neg(${keyOf(n.e)})`;
    case "add":
    case "mul": {
      const a = keyOf(n.l), b = keyOf(n.r);
      return a <= b ? `${n.k}(${a},${b})` : `${n.k}(${b},${a})`;
    }
    case "sub":
    case "div": return `${n.k}(${keyOf(n.l)},${keyOf(n.r)})`;
    case "let": return `let(${n.name}=${keyOf(n.val)};${keyOf(n.body)})`;
    case "if": return `if(${keyOf(n.cond)}?${keyOf(n.then)}:${keyOf(n.els)})`;
  }
}

function staticCost(n: AstNode): number {
  switch (n.k) {
    case "num": case "var": return 0;
    case "neg": return 1 + staticCost(n.e);
    case "add": case "sub": return 1 + staticCost(n.l) + staticCost(n.r);
    case "mul": return 3 + staticCost(n.l) + staticCost(n.r);
    case "div": return 8 + staticCost(n.l) + staticCost(n.r);
    case "let": return 1 + staticCost(n.val) + staticCost(n.body);
    case "if": return 2 + staticCost(n.cond) + Math.max(staticCost(n.then), staticCost(n.els));
  }
}

function usesVar(n: AstNode, name: string): boolean {
  switch (n.k) {
    case "num": return false;
    case "var": return n.name === name;
    case "neg": return usesVar(n.e, name);
    case "add": case "sub": case "mul": case "div": return usesVar(n.l, name) || usesVar(n.r, name);
    case "let": return usesVar(n.val, name) || (n.name !== name && usesVar(n.body, name));
    case "if": return usesVar(n.cond, name) || usesVar(n.then, name) || usesVar(n.els, name);
  }
}

function simplify(n: AstNode, cenv: Record<string, number>): AstNode {
  switch (n.k) {
    case "num": return { k: "num", v: Math.trunc(n.v) };
    case "var": return n.name in cenv ? { k: "num", v: cenv[n.name] } : n;
    case "neg": {
      const e = simplify(n.e, cenv);
      if (e.k === "num") return { k: "num", v: -e.v };
      if (e.k === "neg") return e.e;
      return { k: "neg", e };
    }
    case "let": {
      const val = simplify(n.val, cenv);
      if (!usesVar(n.body, n.name)) return simplify(n.body, cenv);
      if (val.k === "num") return simplify(n.body, { ...cenv, [n.name]: val.v });
      const nextEnv = { ...cenv };
      delete nextEnv[n.name];
      const body = simplify(n.body, nextEnv);
      if (!usesVar(body, n.name)) return body;
      return { k: "let", name: n.name, val, body };
    }
    case "if": {
      const cond = simplify(n.cond, cenv);
      if (cond.k === "num") return cond.v !== 0 ? simplify(n.then, cenv) : simplify(n.els, cenv);
      return { k: "if", cond, then: simplify(n.then, cenv), els: simplify(n.els, cenv) };
    }
    case "add": {
      const l = simplify(n.l, cenv), r = simplify(n.r, cenv);
      if (l.k === "num" && r.k === "num") return { k: "num", v: l.v + r.v };
      if (l.k === "num" && l.v === 0) return r;
      if (r.k === "num" && r.v === 0) return l;
      // Distributive factoring: a*b + a*c -> a*(b+c)
      if (l.k === "mul" && r.k === "mul") {
        const lk1 = keyOf(l.l), lk2 = keyOf(l.r), rk1 = keyOf(r.l), rk2 = keyOf(r.r);
        if (lk1 === rk1) return simplify({ k: "mul", l: l.l, r: { k: "add", l: l.r, r: r.r } }, cenv);
        if (lk1 === rk2) return simplify({ k: "mul", l: l.l, r: { k: "add", l: l.r, r: r.l } }, cenv);
        if (lk2 === rk1) return simplify({ k: "mul", l: l.r, r: { k: "add", l: l.l, r: r.r } }, cenv);
        if (lk2 === rk2) return simplify({ k: "mul", l: l.r, r: { k: "add", l: l.l, r: r.l } }, cenv);
      }
      return { k: "add", l, r };
    }
    case "sub": {
      const l = simplify(n.l, cenv), r = simplify(n.r, cenv);
      if (l.k === "num" && r.k === "num") return { k: "num", v: l.v - r.v };
      if (r.k === "num" && r.v === 0) return l;
      if (keyOf(l) === keyOf(r)) return { k: "num", v: 0 };
      return { k: "sub", l, r };
    }
    case "mul": {
      const l = simplify(n.l, cenv), r = simplify(n.r, cenv);
      if (l.k === "num" && r.k === "num") return { k: "num", v: l.v * r.v };
      if ((l.k === "num" && l.v === 0) || (r.k === "num" && r.v === 0)) return { k: "num", v: 0 };
      if (l.k === "num" && l.v === 1) return r;
      if (r.k === "num" && r.v === 1) return l;
      return { k: "mul", l, r };
    }
    case "div": {
      const l = simplify(n.l, cenv), r = simplify(n.r, cenv);
      if (l.k === "num" && r.k === "num" && r.v !== 0) return { k: "num", v: Math.trunc(l.v / r.v) };
      if (r.k === "num" && r.v === 1) return l;
      return { k: "div", l, r };
    }
  }
}

function hoistCse(root: AstNode): AstNode {
  let cur = root;
  for (let iter = 0; iter < 4; iter++) {
    const counts = new Map<string, { node: AstNode; count: number; cost: number }>();
    const walk = (n: AstNode, bound: Set<string>) => {
      if (n.k === "let") {
        walk(n.val, bound);
        const nb = new Set(bound); nb.add(n.name);
        walk(n.body, nb);
        return;
      }
      if (n.k === "if") { walk(n.cond, bound); return; }
      const c = staticCost(n);
      if (c >= 3) {
        let usesBound = false;
        for (const b of bound) if (usesVar(n, b)) { usesBound = true; break; }
        if (!usesBound) {
          const k = keyOf(n);
          const entry = counts.get(k);
          if (entry) entry.count++;
          else counts.set(k, { node: n, count: 1, cost: c });
        }
      }
      if (n.k === "neg") walk(n.e, bound);
      else if (n.k === "add" || n.k === "sub" || n.k === "mul" || n.k === "div") {
        walk(n.l, bound); walk(n.r, bound);
      }
    };
    walk(cur, new Set());
    let bestKey = "";
    let bestSave = 0;
    let bestNode: AstNode | null = null;
    for (const [k, info] of counts.entries()) {
      const save = (info.count - 1) * info.cost - 1;
      if (save > bestSave) { bestSave = save; bestKey = k; bestNode = info.node; }
    }
    if (!bestNode) break;
    const vname = `__cse_${iter}`;
    const repl = (n: AstNode): AstNode => {
      if (keyOf(n) === bestKey) return { k: "var", name: vname };
      switch (n.k) {
        case "num": case "var": return n;
        case "neg": return { k: "neg", e: repl(n.e) };
        case "add": case "sub": case "mul": case "div": return { k: n.k, l: repl(n.l), r: repl(n.r) };
        case "let": return { k: "let", name: n.name, val: repl(n.val), body: repl(n.body) };
        case "if": return { k: "if", cond: repl(n.cond), then: repl(n.then), els: repl(n.els) };
      }
    };
    cur = { k: "let", name: vname, val: bestNode, body: repl(cur) };
    cur = simplify(cur, {});
  }
  return cur;
}

export function optimizeAst(node: AstNode): AstNode {
  let cur = simplify(node, {});
  cur = hoistCse(cur);
  cur = simplify(cur, {});
  return cur;
}
```'''

# Reuse proven scientific ML references from test_v4_frontier
from tests.test_v4_frontier import _REF_LORA_V0 as _REF_SCI_V0, _REF_LORA_V1 as _REF_SCI_V1

_REF_SQL_V0 = r'''
CREATE INDEX idx_ev_cov ON events(tenant_id, status, created_ts, account_id, amount_cents, id) WHERE status = 'settled';
CREATE INDEX idx_ref_ev ON refunds(event_id, refund_cents);

WITH filt AS (
    SELECT e.id, e.account_id, e.amount_cents, e.created_ts
    FROM events e
    WHERE e.tenant_id = :tenant_id
      AND e.status = 'settled'
      AND e.created_ts >= :t_start
      AND e.created_ts <= :t_end
),
agg AS (
    SELECT
        f.account_id,
        COUNT(*) AS ev_cnt,
        SUM(f.amount_cents - COALESCE((SELECT SUM(r.refund_cents) FROM refunds r WHERE r.event_id = f.id), 0)) AS net_cents,
        MAX(f.created_ts) AS last_ts
    FROM filt f
    GROUP BY f.account_id
    HAVING net_cents >= :min_net
)
SELECT a.id AS account_id, a.region AS region, agg.ev_cnt, agg.net_cents, agg.last_ts
FROM agg
JOIN accounts a ON a.id = agg.account_id
WHERE a.tenant_id = :tenant_id AND a.tier = :tier
ORDER BY agg.net_cents DESC, a.id ASC
LIMIT 15;
'''

_REF_SQL_V1 = r'''
CREATE INDEX idx_sess_cov ON sessions(org_id, country, started_ts, user_id, revenue_cents);
CREATE INDEX idx_flags_cov ON flags(flag_name, active, user_id) WHERE active = 1;

WITH flagged AS (
    SELECT f.user_id
    FROM flags f
    WHERE f.flag_name = :flag_name AND f.active = 1
),
agg AS (
    SELECT
        s.user_id,
        COUNT(*) AS sess_cnt,
        COALESCE(SUM(s.revenue_cents), 0) AS total_rev,
        MAX(s.started_ts) AS last_ts
    FROM sessions s
    JOIN flagged fl ON fl.user_id = s.user_id
    WHERE s.org_id = :org_id
      AND s.country = :country
      AND s.started_ts BETWEEN :t_lo AND :t_hi
    GROUP BY s.user_id
)
SELECT u.id AS user_id, u.plan AS plan, agg.sess_cnt, agg.total_rev, agg.last_ts
FROM agg
JOIN users u ON u.id = agg.user_id
WHERE u.org_id = :org_id
ORDER BY agg.total_rev DESC, u.id ASC
LIMIT 20;
'''

_REF_ROCKET = r'''
import math, sim

def _rollout(cfg, coast_steps, decel_gain, kp_x, kd_x, soft_vy):
    x, y = float(cfg["x0"]), float(cfg["y0"])
    vx, vy = float(cfg["vx0"]), float(cfg["vy0"])
    theta, omega = float(cfg["theta0"]), float(cfg["omega0"])
    m = sim.DRY_MASS + float(cfg["fuel0"])
    wb, ws = float(cfg["wind_base"]), float(cfg["wind_shear"])
    prev_T, prev_g = float(cfg.get("init_thrust", 5000.0)), 0.0
    cmds = []
    for step in range(sim.STEPS):
        if step < coast_steps and y > 18.0:
            T_cmd = 150.0
            ax_des = -kp_x * x - kd_x * vx
            theta_des = max(-0.25, min(0.25, 0.07 * ax_des))
            g_cmd = 3.0 * (theta - theta_des) + 1.8 * omega
        else:
            vy_ref = -max(soft_vy, math.sqrt(max(0.0, 2.0 * decel_gain * max(0.0, y))))
            ay_des = sim.G + 2.4 * (vy_ref - vy)
            ax_des = -kp_x * x - kd_x * vx
            tlim = 0.04 if y < 6.0 else 0.25
            theta_des = max(-tlim, min(tlim, math.atan2(ax_des, max(2.5, ay_des))))
            T_cmd = m * max(0.2, ay_des) / max(0.80, math.cos(theta))
            g_cmd = 3.0 * (theta - theta_des) + 1.8 * omega
        T = max(0.0, min(sim.MAX_THRUST, max(prev_T - sim.MAX_THRUST_SLEW, min(prev_T + sim.MAX_THRUST_SLEW, T_cmd))))
        g = max(-sim.MAX_GIMBAL, min(sim.MAX_GIMBAL, max(prev_g - sim.MAX_GIMBAL_SLEW, min(prev_g + sim.MAX_GIMBAL_SLEW, g_cmd))))
        cmds.append((T, g))
        prev_T, prev_g = T, g
        dm = min(m - sim.DRY_MASS, T * sim.DT / sim.ISP_EFF)
        if m - dm <= sim.DRY_MASS:
            T = max(0.0, (m - sim.DRY_MASS) * sim.ISP_EFF / sim.DT)
        ang = theta + g
        wx = sim.wind_vx(y, wb, ws)
        rvx, rvy = vx - wx, vy
        spd = math.hypot(rvx, rvy)
        ax = (T * math.sin(ang) - sim.DRAG_COEFF * spd * rvx) / m
        ay = (T * math.cos(ang) - sim.DRAG_COEFF * spd * rvy) / m - sim.G
        alpha = -sim.INERTIA_ARM * T * math.sin(g) - 0.85 * omega
        x += vx * sim.DT + 0.5 * ax * sim.DT * sim.DT
        y = max(0.0, y + vy * sim.DT + 0.5 * ay * sim.DT * sim.DT)
        vx += ax * sim.DT; vy += ay * sim.DT
        theta += omega * sim.DT + 0.5 * alpha * sim.DT * sim.DT
        omega += alpha * sim.DT
        m = max(sim.DRY_MASS, m - dm)
    return cmds

def plan_trajectory(cfg: dict) -> list[tuple[float, float]]:
    best_cost = 1e18
    best_cmds = None
    for cs in (0, 8, 14, 20, 26, 32):
        for dg in (2.5, 4.0, 5.5, 7.2):
            for kp in (0.16, 0.28):
                cmds = _rollout(cfg, cs, dg, kp, 0.95, 0.45)
                res = sim.simulate(cfg, cmds)
                if res["safe"] and res["cost"] < best_cost:
                    best_cost = res["cost"]
                    best_cmds = cmds
    return best_cmds if best_cmds is not None else _rollout(cfg, 0, 1.5, 0.15, 0.85, 1.8)
'''

_REF_PDE = r'''
import math, sim

def optimize_boundary(cfg: dict) -> tuple[list[float], list[float]]:
    N, T = sim.N, sim.T
    r, bdt = float(cfg["r"]), float(cfg["beta_dt"])
    lam_e, lam_s = float(cfg["lam_e"]), float(cfg["lam_s"])
    u0, src, t_mid, t_end = cfg["u0"], cfg["source"], cfg["target_mid"], cfg["target_end"]
    vl = max(sim.U_MIN, min(sim.U_MAX, 0.5 * (t_mid[1] + t_end[1])))
    vr = max(sim.U_MIN, min(sim.U_MAX, 0.5 * (t_mid[N - 2] + t_end[N - 2])))
    ul, ur = [vl] * T, [vr] * T
    ml, vl_a, mr, vr_a = [0.0] * T, [0.0] * T, [0.0] * T, [0.0] * T
    half = T // 2
    inv_nm2 = 1.0 / (N - 2)
    lr = 0.28
    for it in range(1, 140):
        states = [None] * (T + 1)
        u = list(u0)
        states[0] = u
        for t in range(T):
            cur = list(u)
            cur[0] = ul[t]; cur[N - 1] = ur[t]
            states[t] = cur
            nu = [ul[t]] + [0.0] * (N - 2) + [ur[t]]
            st = src[t]
            for i in range(1, N - 1):
                ui = cur[i]
                nu[i] = max(-5.0, min(25.0, ui + r * (cur[i - 1] - 2.0 * ui + cur[i + 1]) - bdt * ui * ui + st[i]))
            u = nu
        states[T] = u
        adj = [0.0] * N
        for i in range(1, N - 1):
            adj[i] = 3.0 * inv_nm2 * (states[T][i] - t_end[i])
        gl, gr = [0.0] * T, [0.0] * T
        for t in range(T - 1, -1, -1):
            if t + 1 == half:
                for i in range(1, N - 1):
                    adj[i] += 2.0 * inv_nm2 * (states[half][i] - t_mid[i])
            cur = states[t]
            gl[t] = r * adj[1] + (2.0 * lam_e / T) * ul[t]
            gr[t] = r * adj[N - 2] + (2.0 * lam_e / T) * ur[t]
            if t > 0:
                gl[t] += (2.0 * lam_s / (T - 1)) * (ul[t] - ul[t - 1])
                gr[t] += (2.0 * lam_s / (T - 1)) * (ur[t] - ur[t - 1])
            if t + 1 < T:
                gl[t] -= (2.0 * lam_s / (T - 1)) * (ul[t + 1] - ul[t])
                gr[t] -= (2.0 * lam_s / (T - 1)) * (ur[t + 1] - ur[t])
            nadj = [0.0] * N
            for i in range(1, N - 1):
                a_i = adj[i]
                nadj[i] += a_i * (1.0 - 2.0 * r - 2.0 * bdt * cur[i])
                nadj[i - 1] += a_i * r
                nadj[i + 1] += a_i * r
            adj = nadj
        b1, b2 = 0.88, 0.99
        c1, c2 = 1.0 - b1 ** it, 1.0 - b2 ** it
        step_lr = lr * (0.5 ** (it / 90.0))
        for t in range(T):
            ml[t] = b1 * ml[t] + (1 - b1) * gl[t]
            vl_a[t] = b2 * vl_a[t] + (1 - b2) * gl[t] * gl[t]
            ul[t] = max(sim.U_MIN, min(sim.U_MAX, ul[t] - step_lr * (ml[t] / c1) / (math.sqrt(vl_a[t] / c2) + 1e-8)))
            mr[t] = b1 * mr[t] + (1 - b1) * gr[t]
            vr_a[t] = b2 * vr_a[t] + (1 - b2) * gr[t] * gr[t]
            ur[t] = max(sim.U_MIN, min(sim.U_MAX, ur[t] - step_lr * (mr[t] / c1) / (math.sqrt(vr_a[t] / c2) + 1e-8)))
    return ul, ur
'''

_REF_BAYES_ONLINE = r'''
import math

class OnlineForecaster:
    def __init__(self, d: int = 4):
        self.d = d
        self.nf = 1 + d + (d * (d - 1)) // 2
        self.K = 2
        self.w = [[0.0] * self.nf for _ in range(self.K)]
        self.P = [[[4.0 if i == j else 0.0 for j in range(self.nf)] for i in range(self.nf)] for _ in range(self.K)]
        self.pi = [0.98, 0.02]
        self.t = 0
        self.e1_inited = False

    def _feat(self, x):
        xc = [2.6 * math.tanh(v / 2.6) for v in x]
        f = [1.0] + xc
        for i in range(self.d):
            for j in range(i + 1, self.d):
                f.append(xc[i] * xc[j])
        return f

    def _sig(self, z):
        z = max(-16.0, min(16.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def _pred_expert(self, k, f):
        wk, Pk = self.w[k], self.P[k]
        nf = self.nf
        z, var = 0.0, 0.0
        for i in range(nf):
            fi = f[i]
            z += wk[i] * fi
            Pi = Pk[i]
            s = 0.0
            for j in range(nf):
                s += Pi[j] * f[j]
            var += fi * s
        return self._sig(z / math.sqrt(1.0 + (math.pi / 8.0) * max(0.0, var)))

    def predict(self, x: list[float]) -> float:
        f = self._feat(x)
        p = self.pi[0] * self._pred_expert(0, f) + self.pi[1] * self._pred_expert(1, f)
        return max(1e-4, min(1.0 - 1e-4, p))

    def update(self, x: list[float], y: int) -> None:
        self.t += 1
        f = self._feat(x)
        mix = 0.012
        prior = [(1.0 - mix) * self.pi[0] + mix * self.pi[1], (1.0 - mix) * self.pi[1] + mix * self.pi[0]]
        ps = [self._pred_expert(k, f) for k in range(self.K)]
        likes = [max(1e-5, ps[k] if y == 1 else (1.0 - ps[k])) for k in range(self.K)]
        if self.t <= 80:
            resp = [1.0, 0.0]
        else:
            num = [prior[k] * likes[k] for k in range(self.K)]
            s = num[0] + num[1]
            resp = [num[0] / s, num[1] / s]
            if not self.e1_inited and self.t > 140 and likes[0] < 0.20:
                resp = [0.05, 0.95]
                self.e1_inited = True
        self.pi = resp
        nf = self.nf
        for k in range(self.K):
            rk = resp[k]
            if rk < 0.02:
                continue
            wk, Pk = self.w[k], self.P[k]
            z = sum(wk[i] * f[i] for i in range(nf))
            pk = self._sig(z)
            err = float(y) - pk
            c = rk * max(0.02, pk * (1.0 - pk))
            for i in range(nf):
                Pk[i][i] = min(6.0, Pk[i][i] * 1.003 + 0.002)
            Pf = [sum(Pk[i][j] * f[j] for j in range(nf)) for i in range(nf)]
            denom = 1.0 + c * sum(f[i] * Pf[i] for i in range(nf))
            inv_d = 1.0 / denom
            step = rk * err * inv_d
            for i in range(nf):
                wk[i] += step * Pf[i]
                pfi = Pf[i] * (c * inv_d)
                Pi = Pk[i]
                for j in range(nf):
                    Pi[j] -= pfi * Pf[j]
'''

_REF_BAYES_EXP = r'''
import math

def _entropy(p):
    e = 0.0
    for v in p:
        if v > 1e-12:
            e -= v * math.log(v)
    return e

def choose_action(history: list[tuple[int, int]], spec: dict):
    prior, costs, lik, w_nll = spec["prior"], spec["costs"], spec["likelihood"], float(spec["nll_weight"])
    H, M = len(prior), len(costs)
    post = list(prior)
    for m, o in history:
        lm = lik[m]
        s = 0.0
        for h in range(H):
            post[h] *= lm[h][o]; s += post[h]
        if s > 0.0:
            inv = 1.0 / s
            for h in range(H): post[h] *= inv
    if len(history) >= spec["max_tests"]:
        return ("stop", post)
    cur_H = _entropy(post)
    best_m, best_net, best_ratio = -1, 0.0, 0.0
    for m in range(M):
        lm = lik[m]; k_out = len(lm[0]); exp_H = 0.0
        for o in range(k_out):
            po = sum(post[h] * lm[h][o] for h in range(H))
            if po > 1e-12:
                inv = 1.0 / po
                ho = 0.0
                for h in range(H):
                    ph = post[h] * lm[h][o] * inv
                    if ph > 1e-12: ho -= ph * math.log(ph)
                exp_H += po * ho
        eig = cur_H - exp_H
        net_voi = w_nll * eig - costs[m]
        ratio = (w_nll * eig) / max(0.05, costs[m])
        if net_voi > 0.05 and (ratio > best_ratio or (abs(ratio - best_ratio) < 1e-9 and net_voi > best_net)):
            best_ratio, best_net, best_m = ratio, net_voi, m
    return ("test", best_m) if best_m >= 0 else ("stop", post)
'''

_REF_CLOUD_OPS = r'''
import env

class ClusterAgent:
    def __init__(self):
        self.prev_d = None
        self.trend = [0.0] * env.N_REGIONS

    def act(self, obs: dict) -> dict:
        d, rep, boot, hl, bl = obs["demand"], obs["replicas"], obs["booting"], obs["health"], obs["backlog"]
        if self.prev_d is not None:
            for r in range(env.N_REGIONS):
                self.trend[r] = 0.65 * self.trend[r] + 0.35 * (d[r] - self.prev_d[r])
        self.prev_d = list(d)
        safe_cap = [rep[r] * env.CAP_PER_REPLICA * hl[r] * (0.76 if hl[r] > 0.5 else 0.55) for r in range(env.N_REGIONS)]
        rem_cap = [max(0.0, safe_cap[r] - bl[r]) for r in range(env.N_REGIONS)]
        routing = [[0.0] * env.N_REGIONS for _ in range(env.N_REGIONS)]
        for src in range(env.N_REGIONS):
            order = sorted(range(env.N_REGIONS), key=lambda dst: (
                0 if (dst == src and hl[dst] >= 0.8) else 1,
                env.BASE_LAT_MS[src][dst] + (200.0 if hl[dst] < 0.6 else 0.0),
                env.EGRESS_COST[src][dst],
            ))
            alloc = [0.0] * env.N_REGIONS
            rem = d[src]
            for dst in order:
                if rem <= 1e-6: break
                take = min(rem, rem_cap[dst])
                if take > 0:
                    alloc[dst] += take; rem_cap[dst] -= take; rem -= take
            if rem > 1e-6:
                best_dst = max(range(env.N_REGIONS), key=lambda dst: rep[dst] * hl[dst])
                alloc[best_dst] += rem
            tot = sum(alloc)
            routing[src] = [v / tot for v in alloc]
        deltas = []
        for r in range(env.N_REGIONS):
            proj_d = max(40.0, d[r] + 3.5 * max(0.0, self.trend[r]) + 0.5 * bl[r])
            eff_hl = max(0.65, hl[r])
            target_rep = max(env.MIN_REPLICAS, min(env.MAX_REPLICAS, int((proj_d / (env.CAP_PER_REPLICA * eff_hl * 0.72)) + 1.2)))
            planned = rep[r] + sum(boot[r])
            diff = target_rep - planned
            if diff > 0: deltas.append(min(env.MAX_SCALE_STEP, diff))
            elif rep[r] - target_rep >= 2 and sum(boot[r]) == 0 and bl[r] < 1.0: deltas.append(-min(2, rep[r] - target_rep))
            else: deltas.append(0)
        return {"scale_delta": deltas, "routing": routing}
'''

_REF_SUPPLY_OPS = r'''
import env

class SupplyAgent:
    def __init__(self):
        self.ewma = None

    def act(self, obs: dict) -> dict:
        prev_d = obs["prev_demand"]
        if self.ewma is None:
            self.ewma = [float(v) for v in obs["base_demand"]]
        else:
            for w in range(env.N_WH):
                self.ewma[w] = 0.50 * self.ewma[w] + 0.50 * float(prev_d[w])
        inv_b, inv_tot, pipe = obs["inv_buckets"], obs["inv_total"], obs["pipeline"]
        transfers = []
        eff_inv = list(inv_tot)
        for dst in range(env.N_WH):
            need = int(round(1.25 * self.ewma[dst])) - eff_inv[dst]
            if need >= 6:
                best_src = max(range(env.N_WH), key=lambda w: eff_inv[w] - int(2.0 * self.ewma[w]) if w != dst else -9999)
                surplus = eff_inv[best_src] - int(1.8 * self.ewma[best_src])
                if surplus >= 6:
                    qty = min(need + 5, surplus)
                    transfers.append((best_src, dst, qty))
                    eff_inv[best_src] -= qty; eff_inv[dst] += qty
        orders = [0] * env.N_WH
        for w in range(env.N_WH):
            mu = self.ewma[w]
            on_hand_and_pipe = eff_inv[w] + sum(pipe[w])
            expected_spoil = max(0, inv_b[w][env.SHELF_LIFE - 1] - int(mu))
            inv_pos = on_hand_and_pipe - expected_spoil
            if inv_pos < int(round(3.7 * mu)):
                max_useful = max(0, int(round(5.9 * mu)) - inv_pos)
                if max_useful >= env.TRUCK_CAP:
                    q = env.TRUCK_CAP if max_useful < int(1.7 * env.TRUCK_CAP) else min(env.MAX_ORDER, 2 * env.TRUCK_CAP)
                else:
                    q = max_useful
                orders[w] = max(0, min(env.MAX_ORDER, q))
        return {"orders": orders, "transfers": transfers}
'''

_REF_RUST_ANN_V0 = r'''#![forbid(unsafe_code)]

pub fn build_index(vecs: &[f32], n: usize, d: usize, max_bytes: usize) -> Vec<u8> {
    let mut mins = vec![f32::INFINITY; d];
    let mut maxs = vec![f32::NEG_INFINITY; d];
    for i in 0..n {
        for j in 0..d {
            let v = vecs[i * d + j];
            if v < mins[j] { mins[j] = v; }
            if v > maxs[j] { maxs[j] = v; }
        }
    }
    let bpv = (d * 3 + 7) / 8;
    let mut out = Vec::with_capacity((8 + d * 8 + n * bpv).min(max_bytes));
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&(d as u32).to_le_bytes());
    for j in 0..d { out.extend_from_slice(&mins[j].to_le_bytes()); }
    for j in 0..d {
        let scale = (maxs[j] - mins[j]).max(1e-6) / 7.0;
        out.extend_from_slice(&scale.to_le_bytes());
    }
    for i in 0..n {
        let mut bitpos = 0usize;
        let base = out.len();
        out.resize(base + bpv, 0u8);
        for j in 0..d {
            let scale = (maxs[j] - mins[j]).max(1e-6) / 7.0;
            let q = (((vecs[i * d + j] - mins[j]) / scale).round() as i32).clamp(0, 7) as u32;
            let byte_i = bitpos / 8;
            let shift = bitpos % 8;
            out[base + byte_i] |= ((q << shift) & 0xFF) as u8;
            if shift > 5 && byte_i + 1 < bpv {
                out[base + byte_i + 1] |= (q >> (8 - shift)) as u8;
            }
            bitpos += 3;
        }
    }
    out
}

pub fn query_index<F: FnMut(usize) -> f32>(
    index: &[u8], q: &[f32], k: usize, max_probes: usize, exact_dot: &mut F,
) -> Vec<usize> {
    let n = u32::from_le_bytes([index[0], index[1], index[2], index[3]]) as usize;
    let d = u32::from_le_bytes([index[4], index[5], index[6], index[7]]) as usize;
    let mut lut = vec![0.0f32; d * 8];
    for j in 0..d {
        let mo = 8 + j * 4;
        let so = 8 + d * 4 + j * 4;
        let mn = f32::from_le_bytes([index[mo], index[mo+1], index[mo+2], index[mo+3]]);
        let sc = f32::from_le_bytes([index[so], index[so+1], index[so+2], index[so+3]]);
        let qj = q[j];
        for c in 0..8 { lut[j * 8 + c] = qj * (mn + (c as f32) * sc); }
    }
    let bpv = (d * 3 + 7) / 8;
    let data_off = 8 + d * 8;
    let mut cands: Vec<(f32, usize)> = Vec::with_capacity(n);
    for i in 0..n {
        let base = data_off + i * bpv;
        let mut s = 0.0f32;
        let mut bitpos = 0usize;
        for j in 0..d {
            let byte_i = bitpos / 8;
            let shift = bitpos % 8;
            let mut val = (index[base + byte_i] as u32) >> shift;
            if shift > 5 && byte_i + 1 < bpv {
                val |= (index[base + byte_i + 1] as u32) << (8 - shift);
            }
            s += lut[j * 8 + ((val & 7) as usize)];
            bitpos += 3;
        }
        cands.push((s, i));
    }
    let probes = max_probes.min(n);
    cands.select_nth_unstable_by(probes.saturating_sub(1), |a, b| b.0.total_cmp(&a.0));
    let mut reranked: Vec<(f32, usize)> = cands[..probes].iter().map(|&(_, id)| (exact_dot(id), id)).collect();
    reranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    reranked.into_iter().take(k).map(|(_, id)| id).collect()
}
'''

_REF_RUST_ANN_V1 = r'''#![forbid(unsafe_code)]

pub fn build_hybrid_index(
    vecs: &[f32], n: usize, d: usize, doc_tokens: &[Vec<(u16, u8)>], idf: &[f32], max_bytes: usize,
) -> Vec<u8> {
    let vocab = idf.len();
    let mut mins = vec![f32::INFINITY; d];
    let mut maxs = vec![f32::NEG_INFINITY; d];
    for i in 0..n {
        for j in 0..d {
            let v = vecs[i * d + j];
            if v < mins[j] { mins[j] = v; }
            if v > maxs[j] { maxs[j] = v; }
        }
    }
    let bpv = (d * 2 + 7) / 8;
    let header_and_dense = 12 + d * 8 + vocab * 2 + n * bpv;
    let avail_post = max_bytes.saturating_sub(header_and_dense + (vocab + 1) * 4);
    let max_postings = avail_post / 2;
    let mut all_posts: Vec<(f32, u16, u16, u8)> = Vec::new();
    for (doc_id, toks) in doc_tokens.iter().enumerate() {
        for &(tid, tf) in toks {
            all_posts.push((idf[tid as usize] * (tf as f32).sqrt(), tid, doc_id as u16, tf.min(15)));
        }
    }
    if all_posts.len() > max_postings {
        all_posts.select_nth_unstable_by(max_postings, |a, b| b.0.total_cmp(&a.0));
        all_posts.truncate(max_postings);
    }
    let mut lists: Vec<Vec<u16>> = vec![Vec::new(); vocab];
    for &(_, tid, doc_id, tf) in &all_posts {
        lists[tid as usize].push((doc_id & 0x0FFF) | (((tf as u16) & 0xF) << 12));
    }
    let mut out = Vec::with_capacity(max_bytes);
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&(d as u32).to_le_bytes());
    out.extend_from_slice(&(vocab as u32).to_le_bytes());
    for j in 0..d { out.extend_from_slice(&mins[j].to_le_bytes()); }
    for j in 0..d {
        let sc = (maxs[j] - mins[j]).max(1e-6) / 3.0;
        out.extend_from_slice(&sc.to_le_bytes());
    }
    for &w in idf {
        out.extend_from_slice(&(((w * 256.0).round() as i32).clamp(0, 65535) as u16).to_le_bytes());
    }
    for i in 0..n {
        let base = out.len();
        out.resize(base + bpv, 0u8);
        for j in 0..d {
            let sc = (maxs[j] - mins[j]).max(1e-6) / 3.0;
            let q = (((vecs[i * d + j] - mins[j]) / sc).round() as i32).clamp(0, 3) as u8;
            out[base + j / 4] |= q << ((j % 4) * 2);
        }
    }
    let mut off = 0u32;
    for l in &lists {
        out.extend_from_slice(&off.to_le_bytes());
        off += l.len() as u32;
    }
    out.extend_from_slice(&off.to_le_bytes());
    for l in &lists {
        for &p in l { out.extend_from_slice(&p.to_le_bytes()); }
    }
    out
}

pub fn query_hybrid_index<F: FnMut(usize) -> f32>(
    index: &[u8], q_vec: &[f32], q_tokens: &[u16], k: usize, max_probes: usize, exact_score: &mut F,
) -> Vec<usize> {
    let n = u32::from_le_bytes([index[0], index[1], index[2], index[3]]) as usize;
    let d = u32::from_le_bytes([index[4], index[5], index[6], index[7]]) as usize;
    let vocab = u32::from_le_bytes([index[8], index[9], index[10], index[11]]) as usize;
    let mut lut = vec![0.0f32; d * 4];
    for j in 0..d {
        let mo = 12 + j * 4;
        let so = 12 + d * 4 + j * 4;
        let mn = f32::from_le_bytes([index[mo], index[mo+1], index[mo+2], index[mo+3]]);
        let sc = f32::from_le_bytes([index[so], index[so+1], index[so+2], index[so+3]]);
        let qj = q_vec[j];
        for c in 0..4 { lut[j * 4 + c] = qj * (mn + (c as f32) * sc); }
    }
    let idf_off = 12 + d * 8;
    let bpv = (d * 2 + 7) / 8;
    let dense_off = idf_off + vocab * 2;
    let post_off_tbl = dense_off + n * bpv;
    let post_data_off = post_off_tbl + (vocab + 1) * 4;
    let mut scores = vec![0.0f32; n];
    for i in 0..n {
        let base = dense_off + i * bpv;
        let mut s = 0.0f32;
        for j in 0..d {
            let q = ((index[base + j / 4] >> ((j % 4) * 2)) & 3) as usize;
            s += lut[j * 4 + q];
        }
        scores[i] = 0.58 * s;
    }
    let mut max_pos = 0.0f32;
    for &qt in q_tokens {
        let ti = qt as usize;
        if ti < vocab {
            max_pos += u16::from_le_bytes([index[idf_off + ti * 2], index[idf_off + ti * 2 + 1]]) as f32 / 256.0;
        }
    }
    let inv_norm = if max_pos > 1e-6 { 0.42 / (max_pos * 1.4) } else { 0.0 };
    for &qt in q_tokens {
        let ti = qt as usize;
        if ti >= vocab { continue; }
        let w = u16::from_le_bytes([index[idf_off + ti * 2], index[idf_off + ti * 2 + 1]]) as f32 / 256.0;
        let o0 = post_off_tbl + ti * 4;
        let start = u32::from_le_bytes([index[o0], index[o0+1], index[o0+2], index[o0+3]]) as usize;
        let end = u32::from_le_bytes([index[o0+4], index[o0+5], index[o0+6], index[o0+7]]) as usize;
        for p in start..end {
            let po = post_data_off + p * 2;
            let packed = u16::from_le_bytes([index[po], index[po+1]]);
            let doc_id = (packed & 0x0FFF) as usize;
            let tf = ((packed >> 12) & 0xF) as f32;
            if doc_id < n { scores[doc_id] += inv_norm * w * (tf * 2.2) / (tf + 1.2); }
        }
    }
    let mut cands: Vec<(f32, usize)> = scores.into_iter().enumerate().map(|(i, s)| (s, i)).collect();
    let probes = max_probes.min(n);
    cands.select_nth_unstable_by(probes.saturating_sub(1), |a, b| b.0.total_cmp(&a.0));
    let mut reranked: Vec<(f32, usize)> = cands[..probes].iter().map(|&(_, id)| (exact_score(id), id)).collect();
    reranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    reranked.into_iter().take(k).map(|(_, id)| id).collect()
}
'''


class TestV5ContinuousOptSuite(unittest.TestCase):
    def test_v5_30_tasks_parity_and_zero_leakage(self):
        ext = list(generate("v5", seed=42, pairs=1))
        cal = list(generate("v5-cal", seed=42, pairs=1))
        v4 = list(generate("v4", seed=42, pairs=1))
        self.assertEqual(len(ext), 30)
        self.assertEqual(len(cal), 30)
        self.assertEqual(len(v4), 64)
        self.assertEqual(len({c["domain"] for c in ext}), 15)
        self.assertEqual(len({c["domain"] for c in cal}), 15)
        self.assertFalse({c["domain"] for c in ext} & {c["domain"] for c in cal})
        self.assertFalse({c["domain"] for c in ext} & {c["domain"] for c in v4})
        self.assertTrue(all(c.get("scoring") == "points" for c in ext))
        self.assertTrue(all(c.get("scoring") == "points" for c in cal))

    def test_sql_opt_safety_blocks_ddl_and_excess_indexes(self):
        from microbenchmark.polyglot_exec import check_sql_opt_safety
        self.assertIsNone(check_sql_opt_safety(_REF_SQL_V0, max_indexes=2))
        self.assertIsNotNone(check_sql_opt_safety("CREATE TABLE hack(x INT); SELECT 1;", max_indexes=2))
        self.assertIsNotNone(check_sql_opt_safety("PRAGMA cache_size=1; SELECT 1;", max_indexes=2))
        self.assertIsNotNone(check_sql_opt_safety(
            "CREATE INDEX i1 ON t(a); CREATE INDEX i2 ON t(b); CREATE INDEX i3 ON t(c); SELECT 1;",
            max_indexes=2,
        ))
        self.assertIsNotNone(check_sql_opt_safety("CREATE INDEX i1 ON t(a);", max_indexes=2))

    def test_v5_all_starters_score_zero_and_references_score_high(self):
        ext = list(generate("v5", seed=42, pairs=1))
        agent_refs = {
            ("opt_flash_attn_cpp", 0): ("attn.hpp", _REF_FLASH_ATTN, 35.0),
            ("opt_flash_attn_cpp", 1): ("attn.hpp", _REF_FLASH_ATTN, 35.0),
            ("opt_int4_gemv_cpp", 0): ("kernel.hpp", _REF_GQA, 40.0),
            ("opt_int4_gemv_cpp", 1): ("kernel.hpp", _REF_INT4_SWIGLU, 45.0),
            ("opt_llm_quantizer", 0): ("quantizer.py", _REF_QUANTIZER, 35.0),
            ("opt_llm_quantizer", 1): ("quantizer.py", _REF_QUANTIZER, 35.0),
            ("opt_scientific_ml", 0): ("opt.py", _REF_SCI_V0, 40.0),
            ("opt_scientific_ml", 1): ("opt.py", _REF_SCI_V1, 35.0),
            ("opt_lossless_codec", 0): ("codec.py", _REF_CODEC, 35.0),
            ("opt_lossless_codec", 1): ("codec.py", _REF_CODEC, 25.0),
            ("opt_combinatorial", 0): ("solver.py", _REF_VRPTW, 25.0),
            ("opt_combinatorial", 1): ("solver.py", _REF_MOE_PLACE, 40.0),
            ("opt_rust_graph_sat", 0): ("opt.rs", _REF_RUST_MAXSAT, 55.0),
            ("opt_rust_graph_sat", 1): ("opt.rs", _REF_RUST_MINCUT, 50.0),
            ("opt_go_scheduler", 0): ("sched.go", _REF_GO_SCHED, 35.0),
            ("opt_go_scheduler", 1): ("sched.go", _REF_GO_SCHED, 40.0),
            ("opt_sql_query_plan", 0): ("solution.sql", _REF_SQL_V0, 50.0),
            ("opt_sql_query_plan", 1): ("solution.sql", _REF_SQL_V1, 50.0),
            ("opt_physics_control", 0): ("controller.py", _REF_ROCKET, 45.0),
            ("opt_physics_control", 1): ("controller.py", _REF_PDE, 40.0),
            ("opt_decision_bayes", 0): ("forecaster.py", _REF_BAYES_ONLINE, 35.0),
            ("opt_decision_bayes", 1): ("policy.py", _REF_BAYES_EXP, 50.0),
            ("opt_agentic_ops", 0): ("policy.py", _REF_CLOUD_OPS, 35.0),
            ("opt_agentic_ops", 1): ("policy.py", _REF_SUPPLY_OPS, 35.0),
            ("opt_vector_ann", 0): ("opt.rs", _REF_RUST_ANN_V0, 45.0),
            ("opt_vector_ann", 1): ("opt.rs", _REF_RUST_ANN_V1, 45.0),
        }
        for (dom, var), (fname, code, min_pts) in agent_refs.items():
            case = [c for c in ext if c["domain"] == dom and c["variant"] == var][0]
            ws_bad = AgentWorkspace(case["spec"])
            res_bad = ws_bad.grade_final()
            self.assertFalse(res_bad.get("ok"), f"starter passed for {dom}[{var}]: {res_bad}")
            self.assertEqual(res_bad.get("score"), 0.0, f"starter score != 0 for {dom}[{var}]: {res_bad}")

            ws_ok = AgentWorkspace(case["spec"])
            wr = ws_ok.dispatch("write_file", {"path": fname, "content": code})
            self.assertTrue(wr.get("ok"), f"write_file failed for {dom}[{var}]: {wr}")
            vis_ok = ws_ok.dispatch("run_check", {})
            self.assertTrue(vis_ok.get("ok"), f"visible check failed for {dom}[{var}]: {vis_ok}")
            res_ok = ws_ok.grade_final()
            self.assertTrue(res_ok.get("ok"), f"reference failed for {dom}[{var}]: {res_ok}")
            self.assertGreaterEqual(
                float(res_ok.get("score", 0.0)), min_pts,
                f"reference score too low for {dom}[{var}]: {res_ok}",
            )

        for dom, var, ref, min_pts in (
            ("opt_vm_superopt", 0, _REF_VM_SUPEROPT, 55.0),
            ("opt_vm_superopt", 1, _REF_VM_SUPEROPT, 50.0),
            ("opt_ts_ast_opt", 0, _REF_TS_AST, 35.0),
            ("opt_ts_ast_opt", 1, _REF_TS_AST, 45.0),
        ):
            case = [c for c in ext if c["domain"] == dom and c["variant"] == var][0]
            res = evaluate_code(case, ref)
            self.assertTrue(res.get("ok"), f"reference failed for {dom}[{var}]: {res}")
            self.assertGreaterEqual(
                float(res.get("score", 0.0)), min_pts,
                f"reference score too low for {dom}[{var}]: {res}",
            )

    def test_v5_points_metrics_submission_and_leaderboard_rendering(self):
        from microbenchmark.cases import digest
        ext = list(generate("v5", seed=42, pairs=1))
        cfg = {
            "manifest": "v5-test", "seeds": [42], "temperature": 1.0,
            "max_tokens": 131072, "extra": {}, "model": "OptModel", "label": "v5",
            "total": len(ext), "version": 1,
        }
        rid = digest(cfg)
        rows = []
        for idx, c in enumerate(ext):
            pts = 60.0 + (idx % 5) * 7.5  # 60..90 pts per task
            rows.append({
                "run_id": rid, "config": cfg, "id": c["id"], "pair": c["pair"],
                "variant": c["variant"], "family": c["family"], "domain": c["domain"],
                "route": c["route"], "split": c["split"], "kind": c["kind"],
                "category": c["category"], "tier": c["tier"], "language": c["language"],
                "sample_seed": 42, "turns": 1, "cutoff": False, "error": None,
                "ok": True, "content_ok": True, "format_ok": True, "score": pts,
                "step_accuracy": 1.0, "first_failure": None, "wall_s": 1.2,
                "steps": [{
                    "user": "p", "answer": "a", "calls": [], "finish": "stop",
                    "ok": True, "format_ok": True, "content_ok": True, "sec": 1.2,
                    "usage": {"prompt_tokens": 500, "completion_tokens": 2000},
                    "seed": 42, "exec": {"ok": True, "score": pts, "passed": 2, "total": 2},
                }],
            })
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "run.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            rep = report_run(p)
            ov = rep["overall"]
            self.assertEqual(ov["scoring_mode"], "points")
            self.assertEqual(ov["max_points"], 3000)
            self.assertAlmostEqual(ov["total_points"], 2250.0, places=1)
            self.assertAlmostEqual(ov["overall_score"], 75.0, places=2)
            sub = build_submission(
                rep, model="OptModel", quantization="API", suite="v5",
                backend="antigravity", hardware="cloud", label="v5",
            )
            validate_submission(sub)
            self.assertEqual(sub["overall"]["max_points"], 3000)
            self.assertEqual(sub["overall"]["total_points"], 2250.0)
            html = render_leaderboard_html([sub])
            self.assertIn("Top Total Points", html)
            self.assertIn("2,250.0 / 3,000", html)
            self.assertIn("Total Points", html)


if __name__ == "__main__":
    unittest.main()
