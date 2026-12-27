"""DeepRSI-inspired ML Engineering & Kernel Optimization tasks (8th area: ML & Kernels).

Calibrated v3.2 (Frontier DeepRSI hardening — strong baselines + BPTT + oblique ML):
Registers 4 core families (8 tasks) in `extreme` and 4 disjoint mirror families (8 tasks)
in `extreme_cal`:
1. `ml_kernel_opt_cpp`   — DeepRSI C++20 kernel speedup w/ ASan/UBSan + `-O3 -march=native` interleaved A/B timing:
                           v0: Fused Sliding-Window + Attention-Sink + On-the-Fly RoPE + Softcap GQA FlashAttention-2
                               beating an ALREADY-ONLINE-SOFTMAX baseline by >= 7.5x!
                           v1: Fused Dual-Matrix Group-32 INT4 SwiGLU-FFN (`silu(A@Wg^T) * (A@Wu^T)`)
                               beating an ALREADY-PRE-DEQUANTIZED baseline by >= 13.5x!
2. `ml_hillclimb_opt`    — DeepRSI Python ML hillclimbing against strong baselines:
                           v0: Reverse-importance correlated Hessian + low-importance weight outliers
                               beating an ALREADY `AWQ + Standard Left-to-Right GPTQ` starter by >= 13.5x!
                           v1: 8-feature 3D-oblique regime-switching + rotated band + MNAR NaN + 1e5-outlier tabular ML
                               (breaks Linear LR, QuadLR, AND axis-aligned GBDT; requires LogLoss <= 0.285 & AUROC >= 0.950!)
3. `ml_autograd_exact`   — Exact analytical BPTT forward+backward passes verified vs central finite differences:
                           v0: Gated DeltaNet (GDN) Matrix-State Recurrence BPTT + L2-norm + learnable Output RMSNorm + SiLU gate
                           v1: 4-Step Unrolled Masked Log-Space Sinkhorn-Knopp Optimal-Transport Attention BPTT + dTau
4. `ml_systems_roofline` — Exact LLM systems optimization & algorithmic verifiers:
                           v0: Hardware-Constrained MLA+MoE Decode Optimizer (exact capacity batch, crossover B*, roofline & SpecDec TPS)
                           v1: Exact Tree SpecDec Full Emitted-Sequence Marginal Distribution & Entropy + Dual-Clip Dr.GRPO
"""
from fractions import Fraction
import json
import math
import random

from .cases import BANK

DEFAULT_CAP = 131072


def _reg(split, domain, route, category, language=None):
    def wrap(fn):
        def tagged(r, b, d):
            case = fn(r, b, d)
            case["category"] = category
            case["tier"] = "core"
            if language is not None:
                case["language"] = language
            case["cap"] = DEFAULT_CAP
            return case
        BANK[split][fn.__name__] = (domain, route, tagged)
        return tagged
    return wrap


# =====================================================================
# 1. C++20 Kernel Optimization (DeepRSI-Style Interleaved A/B vs Strong Baselines)
# =====================================================================

def _kernel_flash_attn_case(cal=False):
    softcap = "30.0f" if cal else "50.0f"
    fn_name = "cal_flash_sink_rope_fwd" if cal else "flash_sink_rope_fwd"
    min_speedup = 7.5
    starter_kernel = f'''#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

// Strong Online-Softmax Baseline:
// Fused Sliding-Window (W) + Attention-Sink (sink) + On-the-Fly Interleaved-Pair RoPE + Softcap ({softcap}) GQA.
// Layout:
//   Q[Hq, S, D], K[Hkv, S, D], V[Hkv, S, D], Out[Hq, S, D] (row-major; D is even >= 2; Hq % Hkv == 0)
//   cos_tbl[S, D/2], sin_tbl[S, D/2] (row-major)
// RoPE on interleaved pairs (2p, 2p+1) at sequence position pos:
//   rot[2p]   = x[2p] * cos_tbl[pos*(D/2) + p] - x[2p+1] * sin_tbl[pos*(D/2) + p]
//   rot[2p+1] = x[2p] * sin_tbl[pos*(D/2) + p] + x[2p+1] * cos_tbl[pos*(D/2) + p]
// Exact Causal Mask (UNION without double-counting!):
//   Query i attends to key j iff (j <= i) && (j < sink || j > i - W).
// Score(i, j) = softcap * tanhf((dot(Q_rot[h,i], K_rot[kvh,j]) * inv_sqrt_d) / softcap).
inline void {fn_name}(
    const float* Q, const float* K, const float* V,
    const float* cos_tbl, const float* sin_tbl,
    float* Out,
    int Hq, int Hkv, int S, int D, int W, int sink, float softcap)
{{
    const int group = Hq / Hkv;
    const int half = D / 2;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
    const float inv_cap = 1.0f / softcap;
    std::vector<float> q_rot(static_cast<size_t>(D));
    std::vector<float> k_rot(static_cast<size_t>(D));
    std::vector<float> acc(static_cast<size_t>(D));

    for (int h = 0; h < Hq; ++h) {{
        const int kvh = h / group;
        const float* Qh = Q + static_cast<size_t>(h) * S * D;
        const float* Kh = K + static_cast<size_t>(kvh) * S * D;
        const float* Vh = V + static_cast<size_t>(kvh) * S * D;
        float* Oh = Out + static_cast<size_t>(h) * S * D;

        for (int i = 0; i < S; ++i) {{
            const float* qi = Qh + static_cast<size_t>(i) * D;
            const float* ci = cos_tbl + static_cast<size_t>(i) * half;
            const float* si = sin_tbl + static_cast<size_t>(i) * half;
            for (int p = 0; p < half; ++p) {{
                float x0 = qi[2 * p], x1 = qi[2 * p + 1];
                q_rot[2 * p]     = x0 * ci[p] - x1 * si[p];
                q_rot[2 * p + 1] = x0 * si[p] + x1 * ci[p];
            }}
            float m = -1e30f;
            float l = 0.0f;
            std::fill(acc.begin(), acc.end(), 0.0f);

            const int w_start = std::max(0, i - W + 1);
            const int s_end = std::min(sink, w_start);
            auto attend_range = [&](int lo, int hi) {{
                for (int j = lo; j < hi; ++j) {{
                    const float* kj = Kh + static_cast<size_t>(j) * D;
                    const float* cj = cos_tbl + static_cast<size_t>(j) * half;
                    const float* sj = sin_tbl + static_cast<size_t>(j) * half;
                    float dot = 0.0f;
                    for (int p = 0; p < half; ++p) {{
                        float y0 = kj[2 * p], y1 = kj[2 * p + 1];
                        float kr0 = y0 * cj[p] - y1 * sj[p];
                        float kr1 = y0 * sj[p] + y1 * cj[p];
                        dot += q_rot[2 * p] * kr0 + q_rot[2 * p + 1] * kr1;
                    }}
                    float sc = softcap * std::tanh(dot * inv_sqrt_d * inv_cap);
                    float m_new = std::max(m, sc);
                    float alpha = (l > 0.0f) ? std::exp(m - m_new) : 0.0f;
                    float beta = std::exp(sc - m_new);
                    l = l * alpha + beta;
                    const float* vj = Vh + static_cast<size_t>(j) * D;
                    for (int d = 0; d < D; ++d) {{
                        acc[d] = acc[d] * alpha + beta * vj[d];
                    }}
                    m = m_new;
                }}
            }};
            if (s_end > 0) attend_range(0, s_end);
            attend_range(w_start, i + 1);

            float inv_l = 1.0f / l;
            float* oi = Oh + static_cast<size_t>(i) * D;
            for (int d = 0; d < D; ++d) oi[d] = acc[d] * inv_l;
        }}
    }}
}}
'''

    seed_off = 10000 if cal else 0
    cand_wrapper = f'''#include "kernel.hpp"
void _mb_cand_call(
    const float* Q, const float* K, const float* V,
    const float* cos_tbl, const float* sin_tbl,
    float* Out,
    int Hq, int Hkv, int S, int D, int W, int sink, float softcap)
{{
    {fn_name}(Q, K, V, cos_tbl, sin_tbl, Out, Hq, Hkv, S, D, W, sink, softcap);
}}
'''

    def _make_harness(bench_hq, bench_hkv, bench_s, bench_d, bench_w, bench_sink, min_sp):
        return f'''
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

extern void _mb_cand_call(
    const float* Q, const float* K, const float* V,
    const float* cos_tbl, const float* sin_tbl,
    float* Out,
    int Hq, int Hkv, int S, int D, int W, int sink, float softcap);

static void ref_online_sink_rope(
    const float* Q, const float* K, const float* V,
    const float* cos_tbl, const float* sin_tbl,
    float* Out,
    int Hq, int Hkv, int S, int D, int W, int sink, float softcap)
{{
    const int group = Hq / Hkv;
    const int half = D / 2;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
    const float inv_cap = 1.0f / softcap;
    std::vector<float> q_rot(static_cast<size_t>(D));
    std::vector<float> acc(static_cast<size_t>(D));

    for (int h = 0; h < Hq; ++h) {{
        const int kvh = h / group;
        const float* Qh = Q + static_cast<size_t>(h) * S * D;
        const float* Kh = K + static_cast<size_t>(kvh) * S * D;
        const float* Vh = V + static_cast<size_t>(kvh) * S * D;
        float* Oh = Out + static_cast<size_t>(h) * S * D;

        for (int i = 0; i < S; ++i) {{
            const float* qi = Qh + static_cast<size_t>(i) * D;
            const float* ci = cos_tbl + static_cast<size_t>(i) * half;
            const float* si = sin_tbl + static_cast<size_t>(i) * half;
            for (int p = 0; p < half; ++p) {{
                float x0 = qi[2 * p], x1 = qi[2 * p + 1];
                q_rot[2 * p]     = x0 * ci[p] - x1 * si[p];
                q_rot[2 * p + 1] = x0 * si[p] + x1 * ci[p];
            }}
            float m = -1e30f;
            float l = 0.0f;
            std::fill(acc.begin(), acc.end(), 0.0f);

            const int w_start = std::max(0, i - W + 1);
            const int s_end = std::min(sink, w_start);
            auto attend_range = [&](int lo, int hi) {{
                for (int j = lo; j < hi; ++j) {{
                    const float* kj = Kh + static_cast<size_t>(j) * D;
                    const float* cj = cos_tbl + static_cast<size_t>(j) * half;
                    const float* sj = sin_tbl + static_cast<size_t>(j) * half;
                    float dot = 0.0f;
                    for (int p = 0; p < half; ++p) {{
                        float y0 = kj[2 * p], y1 = kj[2 * p + 1];
                        float kr0 = y0 * cj[p] - y1 * sj[p];
                        float kr1 = y0 * sj[p] + y1 * cj[p];
                        dot += q_rot[2 * p] * kr0 + q_rot[2 * p + 1] * kr1;
                    }}
                    float sc = softcap * std::tanh(dot * inv_sqrt_d * inv_cap);
                    float m_new = std::max(m, sc);
                    float alpha = (l > 0.0f) ? std::exp(m - m_new) : 0.0f;
                    float beta = std::exp(sc - m_new);
                    l = l * alpha + beta;
                    const float* vj = Vh + static_cast<size_t>(j) * D;
                    for (int d = 0; d < D; ++d) {{
                        acc[d] = acc[d] * alpha + beta * vj[d];
                    }}
                    m = m_new;
                }}
            }};
            if (s_end > 0) attend_range(0, s_end);
            attend_range(w_start, i + 1);

            float inv_l = 1.0f / l;
            float* oi = Oh + static_cast<size_t>(i) * D;
            for (int d = 0; d < D; ++d) oi[d] = acc[d] * inv_l;
        }}
    }}
}}

static void fill_rand(std::vector<float>& v, uint64_t seed) {{
    uint64_t s = seed;
    for (auto& x : v) {{
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        uint32_t u = static_cast<uint32_t>((s * 2685821657736338717ULL) >> 32);
        x = (static_cast<float>(u) / 4294967296.0f) * 2.0f - 1.0f;
    }}
}}

static void fill_rope(std::vector<float>& cs, std::vector<float>& sn, int S, int D) {{
    int half = D / 2;
    cs.resize(static_cast<size_t>(S) * half);
    sn.resize(static_cast<size_t>(S) * half);
    for (int pos = 0; pos < S; ++pos) {{
        for (int p = 0; p < half; ++p) {{
            float theta = static_cast<float>(pos) * std::pow(10000.0f, -2.0f * p / static_cast<float>(D));
            cs[static_cast<size_t>(pos) * half + p] = std::cos(theta);
            sn[static_cast<size_t>(pos) * half + p] = std::sin(theta);
        }}
    }}
}}

int main() {{
    const float cap = {softcap};
#if BENCH_MODE == 0
    struct Shape {{ int Hq, Hkv, S, D, W, sink; }};
    Shape shapes[] = {{
        {{4, 2, 19, 18, 5, 4}},
        {{4, 1, 65, 32, 16, 4}},
        {{2, 2, 1, 16, 1, 0}},
        {{6, 2, 37, 48, 64, 4}},
        {{2, 1, 29, 34, 3, 6}}
    }};
    int passed = 0, total = 5;
    float worst = 0.0f;
    std::string err;
    for (int si = 0; si < total; ++si) {{
        auto sh = shapes[si];
        std::vector<float> Q(sh.Hq * sh.S * sh.D), K(sh.Hkv * sh.S * sh.D), V(sh.Hkv * sh.S * sh.D);
        std::vector<float> cs, sn;
        std::vector<float> ref(Q.size(), 0.0f), got(Q.size(), -999.0f);
        fill_rand(Q, {100 + seed_off} + si); fill_rand(K, {200 + seed_off} + si); fill_rand(V, {300 + seed_off} + si);
        fill_rope(cs, sn, sh.S, sh.D);
        ref_online_sink_rope(Q.data(), K.data(), V.data(), cs.data(), sn.data(), ref.data(),
                             sh.Hq, sh.Hkv, sh.S, sh.D, sh.W, sh.sink, cap);
        _mb_cand_call(Q.data(), K.data(), V.data(), cs.data(), sn.data(), got.data(),
                      sh.Hq, sh.Hkv, sh.S, sh.D, sh.W, sh.sink, cap);
        float me = 0.0f;
        bool bad = false;
        for (size_t i = 0; i < ref.size(); ++i) {{
            if (!std::isfinite(got[i])) {{ bad = true; break; }}
            me = std::max(me, std::fabs(got[i] - ref[i]));
        }}
        worst = std::max(worst, me);
        if (!bad && me <= 1e-4f) ++passed;
        else if (err.empty()) err = "shape_" + std::to_string(si) + "_err_" + std::to_string(me);
    }}
    std::cout << "{{\\"nonce\\":\\"" << MB_NONCE << "\\",\\"ok\\":" << (passed == total ? "true" : "false")
              << ",\\"passed\\":" << passed << ",\\"total\\":" << total
              << ",\\"max_err\\":" << worst << ",\\"error\\":\\"" << err << "\\"}}\\n";
#else
    const int Hq = {bench_hq}, Hkv = {bench_hkv}, S = {bench_s}, D = {bench_d}, W = {bench_w}, sink = {bench_sink};
    const size_t qsz = static_cast<size_t>(Hq) * S * D;
    const size_t kvsz = static_cast<size_t>(Hkv) * S * D;
    std::vector<float> cs, sn;
    fill_rope(cs, sn, S, D);

    // Distinct input/output buffers per run so pointer-caching and dead-store elimination are impossible.
    constexpr int RUNS = 5;
    std::vector<std::vector<float>> Qs(RUNS + 1, std::vector<float>(qsz));
    std::vector<std::vector<float>> Ks(RUNS + 1, std::vector<float>(kvsz));
    std::vector<std::vector<float>> Vs(RUNS + 1, std::vector<float>(kvsz));
    std::vector<std::vector<float>> refs(RUNS + 1, std::vector<float>(qsz, 0.0f));
    std::vector<std::vector<float>> gots(RUNS + 1, std::vector<float>(qsz, -999.0f));
    for (int r = 0; r <= RUNS; ++r) {{
        fill_rand(Qs[r], {777 + seed_off} + r * 31);
        fill_rand(Ks[r], {888 + seed_off} + r * 37);
        fill_rand(Vs[r], {999 + seed_off} + r * 41);
    }}
    // Untimed warmup on slot 0
    ref_online_sink_rope(Qs[0].data(), Ks[0].data(), Vs[0].data(), cs.data(), sn.data(), refs[0].data(),
                         Hq, Hkv, S, D, W, sink, cap);
    _mb_cand_call(Qs[0].data(), Ks[0].data(), Vs[0].data(), cs.data(), sn.data(), gots[0].data(),
                  Hq, Hkv, S, D, W, sink, cap);

    std::vector<double> base_t, cand_t;
    for (int r = 1; r <= RUNS; ++r) {{
        auto t0 = std::chrono::steady_clock::now();
        ref_online_sink_rope(Qs[r].data(), Ks[r].data(), Vs[r].data(), cs.data(), sn.data(), refs[r].data(),
                             Hq, Hkv, S, D, W, sink, cap);
        auto t1 = std::chrono::steady_clock::now();
        _mb_cand_call(Qs[r].data(), Ks[r].data(), Vs[r].data(), cs.data(), sn.data(), gots[r].data(),
                      Hq, Hkv, S, D, W, sink, cap);
        auto t2 = std::chrono::steady_clock::now();
        base_t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        cand_t.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
    }}
    // Verify EVERY single warmup + timed output after timing completes!
    float me = 0.0f;
    bool finite_ok = true;
    for (int r = 0; r <= RUNS && finite_ok; ++r) {{
        for (size_t i = 0; i < qsz; ++i) {{
            if (!std::isfinite(gots[r][i])) {{ finite_ok = false; break; }}
            me = std::max(me, std::fabs(gots[r][i] - refs[r][i]));
        }}
    }}
    std::sort(base_t.begin(), base_t.end());
    std::sort(cand_t.begin(), cand_t.end());
    double b_ms = base_t[2], c_ms = std::max(1e-6, cand_t[2]);
    double sp = b_ms / c_ms;
    bool acc_ok = finite_ok && me <= 1e-4f;
    bool sp_ok = sp >= {min_sp};
    int passed = (acc_ok ? 1 : 0) + (sp_ok ? 1 : 0);
    std::string err;
    if (!acc_ok) err = "accuracy_exceeded_" + std::to_string(me);
    else if (!sp_ok) err = "speedup_" + std::to_string(sp) + "_below_{min_sp}";
    std::cout << "{{\\"nonce\\":\\"" << MB_NONCE << "\\",\\"ok\\":" << ((acc_ok && sp_ok) ? "true" : "false")
              << ",\\"passed\\":" << passed << ",\\"total\\":2"
              << ",\\"speedup\\":" << sp << ",\\"baseline_ms\\":" << b_ms
              << ",\\"candidate_ms\\":" << c_ms << ",\\"max_err\\":" << me
              << ",\\"error\\":\\"" << err << "\\"}}\\n";
#endif
    return 0;
}}
'''

    prompt = (
        f"DeepRSI-style C++20 Kernel Optimization: optimize `{fn_name}` in `kernel.hpp` "
        f"(Fused Sliding-Window + Attention-Sink + On-the-Fly Interleaved-Pair RoPE + Softcap `{softcap}` GQA FlashAttention-2).\n"
        "The starter baseline already implements streaming online softmax skipping masked tokens.\n"
        "Use `list_files`, `read_file`, `write_file`, and `run_check` to profile, iterate, and optimize the kernel cleanly "
        "(guard any target-specific SIMD intrinsics with `#if defined(__AVX2__)` plus a clean scalar fallback so both build stages compile warning-free).\n"
        f"Passing criteria (checked under BOTH `-O1 -Wall -Wextra -Werror -fsanitize=address,undefined` AND `-O3 -march=native` interleaved A/B timing):\n"
        f"- Exact numerical parity `max_abs_err <= 1e-4` across all shapes (including odd `S`, non-multiple-of-8 even `D`, `W=1`, `sink=0`, `W>S`) and zero ASan/UBSan errors.\n"
        f"- Interleaved A/B speedup **`>= {min_speedup}x`** over the starter baseline.\n"
        "Call `submit` once your kernel passes all checks."
    )
    bs, bw = (256, 64) if not cal else (240, 56)
    return dict(
        kind="agent_repo", prompt=prompt, gold=None,
        spec={
            "lang": "cpp",
            "mode": "kernel_bench",
            "solution_file": "kernel.hpp",
            "candidate_wrapper": cand_wrapper,
            "files": {"kernel.hpp": starter_kernel},
            "editable": ["kernel.hpp"],
            "visible_harness": _make_harness(4, 2, 224, 64, 64, 4, min_speedup),
            "hidden_harness": _make_harness(4, 1, bs, 64, bw, 4, min_speedup),
            "visible_tests": 2,
            "total_tests": 2,
            "max_agent_turns": 8,
        },
    )


def _kernel_q4_gemm_case(cal=False):
    group_sz = 32
    fn_name = "cal_q4_swiglu_fwd" if cal else "q4_swiglu_fwd"
    min_speedup = 13.5
    starter_kernel = f'''#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

// Strong Pre-Dequantized Baseline:
// Fused Dual-Matrix Group-{group_sz} INT4 SwiGLU-FFN:
//   G[M, N]   = A[M, K] @ dequant(Wg_q4[N, K], scales_g, zeros_g)^T
//   U[M, N]   = A[M, K] @ dequant(Wu_q4[N, K], scales_u, zeros_u)^T
//   Out[M, N] = silu(G[M, N]) * U[M, N],   where silu(x) = x / (1 + exp(-x)).
// K is a multiple of GROUP_SIZE = {group_sz}.
// Each byte in W*_q4 packs two unsigned 4-bit nibbles: low nibble = even k, high nibble = odd k.
// Dequantized weight: w(n, k) = (float(nibble(n, k)) - zeros[n * n_groups + k / {group_sz}]) * scales[n * n_groups + k / {group_sz}].
inline void {fn_name}(
    const float* A,
    const uint8_t* Wg_q4, const float* scales_g, const float* zeros_g,
    const uint8_t* Wu_q4, const float* scales_u, const float* zeros_u,
    float* Out,
    int M, int N, int K)
{{
    const int n_groups = K / {group_sz};
    std::vector<float> Wg(static_cast<size_t>(N) * K);
    std::vector<float> Wu(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n) {{
        const uint8_t* rg = Wg_q4 + static_cast<size_t>(n) * (K / 2);
        const uint8_t* ru = Wu_q4 + static_cast<size_t>(n) * (K / 2);
        float* dg = Wg.data() + static_cast<size_t>(n) * K;
        float* du = Wu.data() + static_cast<size_t>(n) * K;
        for (int g = 0; g < n_groups; ++g) {{
            float sg = scales_g[n * n_groups + g], zg = zeros_g[n * n_groups + g];
            float su = scales_u[n * n_groups + g], zu = zeros_u[n * n_groups + g];
            for (int i = 0; i < {group_sz}; i += 2) {{
                int k = g * {group_sz} + i;
                uint8_t bg = rg[k / 2], bu = ru[k / 2];
                dg[k]     = (static_cast<float>(bg & 0x0Fu) - zg) * sg;
                dg[k + 1] = (static_cast<float>((bg >> 4) & 0x0Fu) - zg) * sg;
                du[k]     = (static_cast<float>(bu & 0x0Fu) - zu) * su;
                du[k + 1] = (static_cast<float>((bu >> 4) & 0x0Fu) - zu) * su;
            }}
        }}
    }}
    for (int m = 0; m < M; ++m) {{
        const float* am = A + static_cast<size_t>(m) * K;
        float* om = Out + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {{
            const float* wg = Wg.data() + static_cast<size_t>(n) * K;
            const float* wu = Wu.data() + static_cast<size_t>(n) * K;
            float ag = 0.0f, au = 0.0f;
            for (int k = 0; k < K; ++k) {{
                float a = am[k];
                ag += a * wg[k];
                au += a * wu[k];
            }}
            float silu = ag / (1.0f + std::exp(-ag));
            om[n] = silu * au;
        }}
    }}
}}
'''

    seed_off = 20000 if cal else 0
    cand_wrapper = f'''#include "kernel.hpp"
void _mb_cand_call(
    const float* A,
    const uint8_t* Wg_q4, const float* scales_g, const float* zeros_g,
    const uint8_t* Wu_q4, const float* scales_u, const float* zeros_u,
    float* Out,
    int M, int N, int K)
{{
    {fn_name}(A, Wg_q4, scales_g, zeros_g, Wu_q4, scales_u, zeros_u, Out, M, N, K);
}}
'''

    def _make_harness(bm, bn, bk, min_sp):
        return f'''
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

extern void _mb_cand_call(
    const float* A,
    const uint8_t* Wg_q4, const float* scales_g, const float* zeros_g,
    const uint8_t* Wu_q4, const float* scales_u, const float* zeros_u,
    float* Out,
    int M, int N, int K);

static void ref_predeq_swiglu(
    const float* A,
    const uint8_t* Wg_q4, const float* scales_g, const float* zeros_g,
    const uint8_t* Wu_q4, const float* scales_u, const float* zeros_u,
    float* Out,
    int M, int N, int K)
{{
    const int n_groups = K / {group_sz};
    std::vector<float> Wg(static_cast<size_t>(N) * K);
    std::vector<float> Wu(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n) {{
        const uint8_t* rg = Wg_q4 + static_cast<size_t>(n) * (K / 2);
        const uint8_t* ru = Wu_q4 + static_cast<size_t>(n) * (K / 2);
        float* dg = Wg.data() + static_cast<size_t>(n) * K;
        float* du = Wu.data() + static_cast<size_t>(n) * K;
        for (int g = 0; g < n_groups; ++g) {{
            float sg = scales_g[n * n_groups + g], zg = zeros_g[n * n_groups + g];
            float su = scales_u[n * n_groups + g], zu = zeros_u[n * n_groups + g];
            for (int i = 0; i < {group_sz}; i += 2) {{
                int k = g * {group_sz} + i;
                uint8_t bg = rg[k / 2], bu = ru[k / 2];
                dg[k]     = (static_cast<float>(bg & 0x0Fu) - zg) * sg;
                dg[k + 1] = (static_cast<float>((bg >> 4) & 0x0Fu) - zg) * sg;
                du[k]     = (static_cast<float>(bu & 0x0Fu) - zu) * su;
                du[k + 1] = (static_cast<float>((bu >> 4) & 0x0Fu) - zu) * su;
            }}
        }}
    }}
    for (int m = 0; m < M; ++m) {{
        const float* am = A + static_cast<size_t>(m) * K;
        float* om = Out + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {{
            const float* wg = Wg.data() + static_cast<size_t>(n) * K;
            const float* wu = Wu.data() + static_cast<size_t>(n) * K;
            float ag = 0.0f, au = 0.0f;
            for (int k = 0; k < K; ++k) {{
                float a = am[k];
                ag += a * wg[k];
                au += a * wu[k];
            }}
            float silu = ag / (1.0f + std::exp(-ag));
            om[n] = silu * au;
        }}
    }}
}}

static void fill_data(std::vector<float>& A,
                      std::vector<uint8_t>& Wg, std::vector<float>& sg, std::vector<float>& zg,
                      std::vector<uint8_t>& Wu, std::vector<float>& su, std::vector<float>& zu,
                      uint64_t seed) {{
    uint64_t s = seed;
    auto nxt = [&]() {{ s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return (s * 2685821657736338717ULL) >> 32; }};
    auto uf = [&]() {{ return static_cast<float>(nxt()) / 4294967296.0f; }};
    for (auto& x : A) x = uf() * 1.4f - 0.7f;
    for (auto& b : Wg) b = static_cast<uint8_t>(nxt() & 0xFFu);
    for (auto& b : Wu) b = static_cast<uint8_t>(nxt() & 0xFFu);
    for (auto& x : sg) x = 0.01f + uf() * 0.06f;
    for (auto& x : su) x = 0.01f + uf() * 0.06f;
    for (auto& x : zg) x = 6.0f + uf() * 3.0f;
    for (auto& x : zu) x = 6.0f + uf() * 3.0f;
}}

int main() {{
#if BENCH_MODE == 0
    struct Shape {{ int M, N, K; }};
    Shape shapes[] = {{ {{1, 17, 32}}, {{13, 29, 96}}, {{37, 65, 128}}, {{7, 31, 64}}, {{5, 16, 1056}} }};
    int passed = 0, total = 5;
    float worst = 0.0f;
    std::string err;
    for (int si = 0; si < total; ++si) {{
        auto sh = shapes[si];
        int ng = sh.K / {group_sz};
        std::vector<float> A(sh.M * sh.K), sg(sh.N * ng), zg(sh.N * ng), su(sh.N * ng), zu(sh.N * ng);
        std::vector<uint8_t> Wg(sh.N * (sh.K / 2)), Wu(sh.N * (sh.K / 2));
        std::vector<float> ref(sh.M * sh.N, 0.0f), got(sh.M * sh.N, -999.0f);
        fill_data(A, Wg, sg, zg, Wu, su, zu, {500 + seed_off} + si);
        ref_predeq_swiglu(A.data(), Wg.data(), sg.data(), zg.data(), Wu.data(), su.data(), zu.data(),
                          ref.data(), sh.M, sh.N, sh.K);
        _mb_cand_call(A.data(), Wg.data(), sg.data(), zg.data(), Wu.data(), su.data(), zu.data(),
                      got.data(), sh.M, sh.N, sh.K);
        float me = 0.0f;
        bool bad = false;
        for (size_t i = 0; i < ref.size(); ++i) {{
            if (!std::isfinite(got[i])) {{ bad = true; break; }}
            me = std::max(me, std::fabs(got[i] - ref[i]));
        }}
        worst = std::max(worst, me);
        if (!bad && me <= 1e-3f) ++passed;
        else if (err.empty()) err = "shape_" + std::to_string(si) + "_err_" + std::to_string(me);
    }}
    std::cout << "{{\\"nonce\\":\\"" << MB_NONCE << "\\",\\"ok\\":" << (passed == total ? "true" : "false")
              << ",\\"passed\\":" << passed << ",\\"total\\":" << total
              << ",\\"max_err\\":" << worst << ",\\"error\\":\\"" << err << "\\"}}\\n";
#else
    const int M = {bm}, N = {bn}, K = {bk};
    const int ng = K / {group_sz};
    constexpr int RUNS = 5;
    std::vector<std::vector<float>> As(RUNS + 1, std::vector<float>(M * K));
    std::vector<std::vector<float>> sgs(RUNS + 1, std::vector<float>(N * ng));
    std::vector<std::vector<float>> zgs(RUNS + 1, std::vector<float>(N * ng));
    std::vector<std::vector<float>> sus(RUNS + 1, std::vector<float>(N * ng));
    std::vector<std::vector<float>> zus(RUNS + 1, std::vector<float>(N * ng));
    std::vector<std::vector<uint8_t>> Wgs(RUNS + 1, std::vector<uint8_t>(N * (K / 2)));
    std::vector<std::vector<uint8_t>> Wus(RUNS + 1, std::vector<uint8_t>(N * (K / 2)));
    std::vector<std::vector<float>> refs(RUNS + 1, std::vector<float>(M * N, 0.0f));
    std::vector<std::vector<float>> gots(RUNS + 1, std::vector<float>(M * N, -999.0f));
    for (int r = 0; r <= RUNS; ++r) {{
        fill_data(As[r], Wgs[r], sgs[r], zgs[r], Wus[r], sus[r], zus[r], {12345 + seed_off} + r * 53);
    }}
    // Untimed warmup on slot 0
    ref_predeq_swiglu(As[0].data(), Wgs[0].data(), sgs[0].data(), zgs[0].data(),
                      Wus[0].data(), sus[0].data(), zus[0].data(), refs[0].data(), M, N, K);
    _mb_cand_call(As[0].data(), Wgs[0].data(), sgs[0].data(), zgs[0].data(),
                  Wus[0].data(), sus[0].data(), zus[0].data(), gots[0].data(), M, N, K);

    std::vector<double> base_t, cand_t;
    for (int r = 1; r <= RUNS; ++r) {{
        auto t0 = std::chrono::steady_clock::now();
        ref_predeq_swiglu(As[r].data(), Wgs[r].data(), sgs[r].data(), zgs[r].data(),
                          Wus[r].data(), sus[r].data(), zus[r].data(), refs[r].data(), M, N, K);
        auto t1 = std::chrono::steady_clock::now();
        _mb_cand_call(As[r].data(), Wgs[r].data(), sgs[r].data(), zgs[r].data(),
                      Wus[r].data(), sus[r].data(), zus[r].data(), gots[r].data(), M, N, K);
        auto t2 = std::chrono::steady_clock::now();
        base_t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        cand_t.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
    }}
    float me = 0.0f;
    bool finite_ok = true;
    for (int r = 0; r <= RUNS && finite_ok; ++r) {{
        for (size_t i = 0; i < refs[r].size(); ++i) {{
            if (!std::isfinite(gots[r][i])) {{ finite_ok = false; break; }}
            me = std::max(me, std::fabs(gots[r][i] - refs[r][i]));
        }}
    }}
    std::sort(base_t.begin(), base_t.end());
    std::sort(cand_t.begin(), cand_t.end());
    double b_ms = base_t[2], c_ms = std::max(1e-6, cand_t[2]);
    double sp = b_ms / c_ms;
    bool acc_ok = finite_ok && me <= 1e-3f;
    bool sp_ok = sp >= {min_sp};
    int passed = (acc_ok ? 1 : 0) + (sp_ok ? 1 : 0);
    std::string err;
    if (!acc_ok) err = "accuracy_exceeded_" + std::to_string(me);
    else if (!sp_ok) err = "speedup_" + std::to_string(sp) + "_below_{min_sp}";
    std::cout << "{{\\"nonce\\":\\"" << MB_NONCE << "\\",\\"ok\\":" << ((acc_ok && sp_ok) ? "true" : "false")
              << ",\\"passed\\":" << passed << ",\\"total\\":2"
              << ",\\"speedup\\":" << sp << ",\\"baseline_ms\\":" << b_ms
              << ",\\"candidate_ms\\":" << c_ms << ",\\"max_err\\":" << me
              << ",\\"error\\":\\"" << err << "\\"}}\\n";
#endif
    return 0;
}}
'''

    prompt = (
        f"DeepRSI-style C++20 Kernel Optimization: optimize `{fn_name}` in `kernel.hpp` "
        f"(Fused Dual-Matrix Group-{group_sz} INT4 SwiGLU-FFN `Out[M,N] = silu(A@Wg^T) * (A@Wu^T)`).\n"
        "The starter baseline already pre-dequantizes `Wg_q4` and `Wu_q4` outside the `M` loop.\n"
        "Use `list_files`, `read_file`, `write_file`, and `run_check` to profile, iterate, and optimize the kernel cleanly "
        "(guard any target-specific SIMD intrinsics with `#if defined(__AVX2__)` plus a clean scalar fallback so both build stages compile warning-free).\n"
        f"Passing criteria (checked under BOTH `-O1 -Wall -Wextra -Werror -fsanitize=address,undefined` AND `-O3 -march=native` interleaved A/B timing):\n"
        f"- Exact numerical parity `max_abs_err <= 1e-3` across all shapes (including odd `M`, odd `N`, and `K = 1056`) and zero ASan/UBSan errors.\n"
        f"- Interleaved A/B speedup **`>= {min_speedup}x`** over the starter baseline.\n"
        "Call `submit` once ready."
    )
    bm, bn, bk = (128, 160, 512) if not cal else (112, 160, 512)
    return dict(
        kind="agent_repo", prompt=prompt, gold=None,
        spec={
            "lang": "cpp",
            "mode": "kernel_bench",
            "solution_file": "kernel.hpp",
            "candidate_wrapper": cand_wrapper,
            "files": {"kernel.hpp": starter_kernel},
            "editable": ["kernel.hpp"],
            "visible_harness": _make_harness(96, 128, 512, min_speedup),
            "hidden_harness": _make_harness(bm, bn, bk, min_speedup),
            "visible_tests": 2,
            "total_tests": 2,
            "max_agent_turns": 8,
        },
    )


@_reg("extreme", "ml_kernel_opt_cpp", "cpp_rust_systems", "ml_kernels", "cpp")
def ml_kernel_opt_cpp(r, b, d):
    return _kernel_flash_attn_case(cal=False) if b == 0 else _kernel_q4_gemm_case(cal=False)


@_reg("extreme_cal", "cal_ml_kernel_opt_cpp", "cpp_rust_systems", "ml_kernels", "cpp")
def cal_ml_kernel_opt_cpp(r, b, d):
    return _kernel_flash_attn_case(cal=True) if b == 0 else _kernel_q4_gemm_case(cal=True)


# =====================================================================
# 2. DeepRSI-Style Iterative ML Hillclimbing (ActOrder+Clip+CD GPTQ & Oblique ML)
# =====================================================================

def _ml_awq_quant_case(cal=False):
    seed = 910 if cal else 410
    fn_name = "cal_quantize_w4" if cal else "quantize_w4"
    starter = f'''"""Strong Starter: AWQ diagonal scaling + Standard Left-to-Right Cholesky GPTQ!

Contract:
  {fn_name}(W, X_cal, group_size=16) -> (q_codes, group_scales, group_zeros, channel_scales)
where:
  - W is a 2D list of floats of shape [out_dim, in_dim] (in_dim divisible by group_size).
  - X_cal is a 2D list of floats of shape [n_samples, in_dim] (reverse-ordered correlated activations
    where high-variance outlier channels sit on the RIGHT of each block, PLUS extreme weight outliers on low-variance channels!).
  - Return:
      q_codes:        2D list[list[int]] of shape [out_dim, in_dim], EVERY entry integer in 0..15!
      group_scales:   2D list[list[float]] of shape [out_dim, in_dim // group_size]
      group_zeros:    2D list[list[float]] of shape [out_dim, in_dim // group_size]
      channel_scales: 1D list[float] of length in_dim (strictly positive floats > 0!)
  - Dequantized weight reconstructed by the evaluator:
      W_hat[r][c] = (q_codes[r][c] * group_scales[r][c // G] + group_zeros[r][c // G]) / channel_scales[c]
  - Objective: beat THIS AWQ+StdGPTQ starter baseline MSE by >= 13.5x on HELD-OUT X_test within 2.5s!
"""
import math

def {fn_name}(W, X_cal, group_size=16):
    out_dim = len(W)
    in_dim = len(W[0])
    n_cal = len(X_cal)
    n_groups = in_dim // group_size
    # AWQ diagonal scaling
    channel_scales = [max(1e-3, (sum(abs(x[c]) for x in X_cal) / n_cal) ** 0.5) for c in range(in_dim)]
    # Scaled calibration Hessian H = (X_s^T X_s) / n_cal + damp*I
    Xs = [[x[c] / channel_scales[c] for c in range(in_dim)] for x in X_cal]
    H = [[0.0] * in_dim for _ in range(in_dim)]
    for x in Xs:
        for i in range(in_dim):
            xi = x[i]
            Hi = H[i]
            for j in range(i, in_dim):
                Hi[j] += xi * x[j]
    for i in range(in_dim):
        for j in range(i, in_dim):
            H[i][j] /= n_cal
            H[j][i] = H[i][j]
    mean_diag = sum(H[i][i] for i in range(in_dim)) / in_dim
    damp = max(1e-6, 0.01 * mean_diag)
    for i in range(in_dim):
        H[i][i] += damp
    # Cholesky of H^{-1} via inverting lower-triangular L (standard left-to-right GPTQ order!)
    L = [[0.0] * in_dim for _ in range(in_dim)]
    for i in range(in_dim):
        for j in range(i + 1):
            s = H[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
            L[i][j] = math.sqrt(max(1e-12, s)) if i == j else s / L[j][j]
    # Invert H -> Hinv, then Cholesky of Hinv (upper triangular U s.t. Hinv = U^T U)
    Linv = [[0.0] * in_dim for _ in range(in_dim)]
    for i in range(in_dim):
        Linv[i][i] = 1.0 / L[i][i]
        for j in range(i):
            Linv[i][j] = -sum(L[i][k] * Linv[k][j] for k in range(j, i)) / L[i][i]
    Hinv = [[0.0] * in_dim for _ in range(in_dim)]
    for i in range(in_dim):
        for j in range(i, in_dim):
            s = sum(Linv[k][i] * Linv[k][j] for k in range(j, in_dim))
            Hinv[i][j] = s
            Hinv[j][i] = s
    # Upper Cholesky of Hinv: R^T R = Hinv? Standard GPTQ uses upper-triangular Cholesky of Hinv:
    # row i gives error-diffusion vector U[i][j] / U[i][i] for j > i.
    U = [[0.0] * in_dim for _ in range(in_dim)]
    for i in range(in_dim):
        s = Hinv[i][i] - sum(U[k][i] * U[k][i] for k in range(i))
        U[i][i] = math.sqrt(max(1e-12, s))
        for j in range(i + 1, in_dim):
            U[i][j] = (Hinv[i][j] - sum(U[k][i] * U[k][j] for k in range(i))) / U[i][i]

    q_codes = []
    g_scales = []
    g_zeros = []
    for r in range(out_dim):
        w = [W[r][c] * channel_scales[c] for c in range(in_dim)]
        q_row = [0] * in_dim
        s_row = [1.0] * n_groups
        z_row = [0.0] * n_groups
        for g in range(n_groups):
            lo_c = g * group_size
            hi_c = lo_c + group_size
            blk = w[lo_c:hi_c]
            lo, hi = min(blk), max(blk)
            sc = (hi - lo) / 15.0 if hi > lo else 1.0
            s_row[g] = sc
            z_row[g] = lo
            for c in range(lo_c, hi_c):
                q = max(0, min(15, int(round((w[c] - lo) / sc)))) if hi > lo else 0
                q_row[c] = q
                wq = q * sc + lo
                err = (w[c] - wq) / U[c][c]
                for j in range(c + 1, in_dim):
                    w[j] -= err * U[c][j]
        q_codes.append(q_row)
        g_scales.append(s_row)
        g_zeros.append(z_row)
    return q_codes, g_scales, g_zeros, channel_scales
'''

    def _make_harness(eval_seed, min_ratio):
        return f'''
import json, math, random, time
import quantizer

def gen_problem(seed, out_dim=20, in_dim=48, n_cal=90, n_test=60):
    rng = random.Random(seed)
    def sample_x(n):
        xs = []
        for _ in range(n):
            row = [0.0] * in_dim
            for blk in range(in_dim // 12):
                z1 = rng.gauss(0.0, 1.0)
                z2 = rng.gauss(0.0, 1.0)
                for k in range(12):
                    c = blk * 12 + k
                    # Reverse-importance: highest activation magnitude on the RIGHT of each block (k == 11)!
                    scale = 25.0 if k == 11 else (8.0 if k == 10 else 0.4)
                    row[c] = scale * (0.90 * z1 + (0.35 if k % 2 == 0 else -0.35) * z2 + 0.14 * rng.gauss(0.0, 1.0))
            xs.append(row)
        return xs
    W = [[rng.gauss(0.0, 0.5) for _ in range(in_dim)] for _ in range(out_dim)]
    # Inject extreme weight outliers ONLY on low-importance channels (k == 0, 1) -> blows up naive min/max scales!
    for r in range(out_dim):
        for blk in range(in_dim // 12):
            W[r][blk * 12 + (r % 2)] = rng.choice((-16.0, 16.0))
    return W, sample_x(n_cal), sample_x(n_test)

def matmul_mse(X, W, W_hat):
    n = len(X)
    o = len(W)
    tot = 0.0
    for x in X:
        for r in range(o):
            wr = W[r]; wh = W_hat[r]
            d = sum(xc * (a - b) for xc, a, b in zip(x, wr, wh))
            tot += d * d
    return tot / (n * o)

def baseline_awq_std_gptq(W, X_cal, G=16):
    O = len(W); I = len(W[0]); n = len(X_cal); ng = I // G
    c_sc = [max(1e-3, (sum(abs(x[c]) for x in X_cal) / n) ** 0.5) for c in range(I)]
    Xs = [[x[c] / c_sc[c] for c in range(I)] for x in X_cal]
    H = [[0.0] * I for _ in range(I)]
    for x in Xs:
        for i in range(I):
            xi = x[i]; Hi = H[i]
            for j in range(i, I): Hi[j] += xi * x[j]
    for i in range(I):
        for j in range(i, I):
            H[i][j] /= n; H[j][i] = H[i][j]
    damp = max(1e-6, 0.01 * sum(H[i][i] for i in range(I)) / I)
    for i in range(I): H[i][i] += damp
    L = [[0.0] * I for _ in range(I)]
    for i in range(I):
        for j in range(i + 1):
            s = H[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
            L[i][j] = math.sqrt(max(1e-12, s)) if i == j else s / L[j][j]
    Linv = [[0.0] * I for _ in range(I)]
    for i in range(I):
        Linv[i][i] = 1.0 / L[i][i]
        for j in range(i):
            Linv[i][j] = -sum(L[i][k] * Linv[k][j] for k in range(j, i)) / L[i][i]
    Hinv = [[0.0] * I for _ in range(I)]
    for i in range(I):
        for j in range(i, I):
            s = sum(Linv[k][i] * Linv[k][j] for k in range(j, I))
            Hinv[i][j] = s; Hinv[j][i] = s
    U = [[0.0] * I for _ in range(I)]
    for i in range(I):
        s = Hinv[i][i] - sum(U[k][i] * U[k][i] for k in range(i))
        U[i][i] = math.sqrt(max(1e-12, s))
        for j in range(i + 1, I):
            U[i][j] = (Hinv[i][j] - sum(U[k][i] * U[k][j] for k in range(i))) / U[i][i]
    out = []
    for r in range(O):
        w = [W[r][c] * c_sc[c] for c in range(I)]
        wh = [0.0] * I
        for g in range(ng):
            lo_c = g * G; hi_c = lo_c + G
            blk = w[lo_c:hi_c]
            lo, hi = min(blk), max(blk)
            sc = (hi - lo) / 15.0 if hi > lo else 1.0
            for c in range(lo_c, hi_c):
                q = max(0, min(15, int(round((w[c] - lo) / sc)))) if hi > lo else 0
                wq = q * sc + lo
                wh[c] = wq / c_sc[c]
                err = (w[c] - wq) / U[c][c]
                for j in range(c + 1, I): w[j] -= err * U[c][j]
        out.append(wh)
    return out

W, X_cal, X_test = gen_problem({eval_seed})
G = 16
base_mse = matmul_mse(X_test, W, baseline_awq_std_gptq(W, X_cal, G))

t0 = time.monotonic()
q_codes, g_scales, g_zeros, c_scales = quantizer.{fn_name}([list(r) for r in W], [list(x) for x in X_cal], G)
dt = time.monotonic() - t0

O, I = len(W), len(W[0])
NG = I // G
err = ""
def _safe_pos_finite(s):
    if isinstance(s, bool) or not isinstance(s, (int, float)):
        return False
    try:
        sf = float(s)
    except OverflowError:
        return False
    return math.isfinite(sf) and sf > 0

if len(c_scales) != I or not all(_safe_pos_finite(s) for s in c_scales):
    err = "invalid channel_scales"
elif len(q_codes) != O or any(len(r) != I for r in q_codes):
    err = "invalid q_codes shape"
elif len(g_scales) != O or len(g_zeros) != O or any(len(r) != NG for r in g_scales) or any(len(r) != NG for r in g_zeros):
    err = "invalid group scales/zeros shape"
else:
    W_hat = []
    for r in range(O):
        row = []
        for c in range(I):
            q = q_codes[r][c]
            if type(q) is not int or not (0 <= q <= 15):
                err = f"q_codes[{{r}}][{{c}}]={{q!r}} not int in 0..15"
                break
            g = c // G
            raw_sc = g_scales[r][g]
            raw_zp = g_zeros[r][g]
            if isinstance(raw_sc, bool) or isinstance(raw_zp, bool) or not isinstance(raw_sc, (int, float)) or not isinstance(raw_zp, (int, float)):
                err = "invalid scale/zero type"
                break
            try:
                sc = float(raw_sc)
                zp = float(raw_zp)
            except OverflowError:
                err = "non-finite scale/zero"
                break
            if not (math.isfinite(sc) and math.isfinite(zp)):
                err = "non-finite scale/zero"
                break
            w_hat = (q * sc + zp) / float(c_scales[c])
            if not math.isfinite(w_hat):
                err = "non-finite reconstructed weight"
                break
            row.append(w_hat)
        if err:
            break
        W_hat.append(row)

if err:
    print(json.dumps({{"ok": False, "passed": 0, "total": 2, "error": err}}))
else:
    cand_mse = matmul_mse(X_test, W, W_hat)
    if not (math.isfinite(cand_mse) and cand_mse >= 0.0):
        print(json.dumps({{"ok": False, "passed": 0, "total": 2, "error": "non-finite cand_mse"}}))
    else:
        ratio = base_mse / max(1e-12, cand_mse)
        speed_ok = dt <= 2.5
        mse_ok = math.isfinite(ratio) and ratio >= {min_ratio}
        passed = int(mse_ok) + int(speed_ok)
        e = "" if (mse_ok and speed_ok) else (f"mse_improvement_{{ratio:.2f}}x_below_{min_ratio}x" if not mse_ok else f"too_slow_{{dt:.2f}}s")
        print(json.dumps({{"ok": mse_ok and speed_ok, "passed": passed, "total": 2,
                          "metric": round(ratio, 3), "target": {min_ratio},
                          "baseline_mse": round(base_mse, 5), "cand_mse": round(cand_mse, 5), "sec": round(dt, 3), "error": e}}))
'''

    prompt = (
        "DeepRSI-style Frontier ML Quantization Optimization (`quantizer.py`, pure Python stdlib): "
        f"upgrade `{fn_name}(W, X_cal, group_size=16)` to beat the starter baseline's held-out output reconstruction MSE by **`>= 13.5x`** on `X_test`.\n"
        "- The starter already implements AWQ diagonal scaling and standard left-to-right Cholesky GPTQ (`1.0x`).\n"
        "- The evaluator strictly checks `q_codes` are integers in `0..15` and reconstructs `W_hat[r][c] = (q_codes[r][c] * group_scales[r][c // G] + group_zeros[r][c // G]) / channel_scales[c]`.\n"
        "- Use `list_files`, `read_file`, `write_file`, and `run_check` to diagnose why the starter suffers large reconstruction error, iterate on your quantization algorithm, and call `submit` once it achieves **`>= 13.5x`** MSE reduction within **`2.5s`**."
    )
    return dict(
        kind="agent_repo", prompt=prompt, gold=None,
        spec={
            "lang": "python",
            "mode": "ml_eval",
            "solution_file": "quantizer.py",
            "files": {"quantizer.py": starter},
            "editable": ["quantizer.py"],
            "visible_harness": _make_harness(seed, 13.5),
            "hidden_harness": _make_harness(seed + 17, 13.5),
            "visible_tests": 2,
            "total_tests": 2,
            "max_agent_turns": 8,
        },
    )


def _ml_training_recipe_case(cal=False):
    seed = 9101 if cal else 7101
    fn_name = "cal_train_and_predict" if cal else "train_and_predict"
    starter = f'''"""Starter binary classifier (pure Python stdlib — no numpy/sklearn/torch).

Contract:
  {fn_name}(X_train, y_train, X_eval) -> list[float]
where:
  - X_train: list[list[float]] of shape [N, 8] (multi-scale, oblique 3D-diagonal regime switches,
    informative NaN missing values, and distractor columns with +-1e5 outlier spikes!)
  - y_train: list[int] of 0/1 labels
  - X_eval:  list[list[float]] of shape [M, 8]
  - Returns calibrated probabilities p in (0, 1) of length M for class 1.
"""
import math

def {fn_name}(X_train, y_train, X_eval):
    # Broken starter: naive linear SGD cannot handle NaNs, 1e5 spikes, or oblique non-linear boundaries
    d = len(X_train[0])
    w = [0.0] * d
    b = 0.0
    for _ in range(5):
        for x, y in zip(X_train, y_train):
            xc = [0.0 if math.isnan(v) else max(-10.0, min(10.0, v)) for v in x]
            z = max(-20.0, min(20.0, sum(wi * xi for wi, xi in zip(w, xc)) + b))
            p = 1.0 / (1.0 + math.exp(-z))
            g = p - y
            for i in range(d):
                w[i] -= 0.01 * g * xc[i]
            b -= 0.01 * g
    out = []
    for x in X_eval:
        xc = [0.0 if math.isnan(v) else max(-10.0, min(10.0, v)) for v in x]
        out.append(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, sum(wi * xi for wi, xi in zip(w, xc)) + b)))))
    return out
'''

    def _make_harness(data_seed):
        return f'''
import json, math, random, time
import model

def gen_dataset(seed, n_train=700, n_eval=300):
    rng = random.Random(seed)
    scales = [100.0, 0.01, 50.0, 0.2, 500.0, 10.0, 0.05, 200.0]
    shifts = [20.0, -0.5, -15.0, 3.0, 100.0, -5.0, 0.2, 40.0]
    def sample(n):
        X, Y = [], []
        for _ in range(n):
            z = [rng.gauss(0.0, 1.0) for _ in range(8)]
            u1 = (z[0] + z[1] + z[2]) / math.sqrt(3.0)
            u2 = (z[0] - z[1] + z[3]) / math.sqrt(3.0)
            u3 = (z[1] - z[2] - z[3]) / math.sqrt(3.0)
            miss4 = 1 if rng.random() < 0.22 else 0
            logit = (
                8.0 * (math.tanh(3.0 * u1) if u2 > 0.0 else -math.tanh(3.0 * u1))
                + 6.5 * (math.tanh(3.0 * (u3 + 0.7)) - math.tanh(3.0 * (u3 - 0.7)) - 0.85)
                + (5.5 if miss4 else -1.1)
            )
            p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
            y = 1 if rng.random() < p else 0
            row = [z[j] * scales[j] + shifts[j] for j in range(8)]
            if miss4:
                row[4] = float("nan")
            for j in range(5, 8):
                if rng.random() < 0.06:
                    row[j] = float("nan")
                elif rng.random() < 0.06:
                    row[j] = (1e5 if rng.random() < 0.5 else -1e5) * scales[j]
            X.append(row)
            Y.append(y)
        return X, Y
    return (*sample(n_train), *sample(n_eval))

Xtr, Ytr, Xev, Yev = gen_dataset({data_seed})
t0 = time.monotonic()
probs = model.{fn_name}([list(r) for r in Xtr], list(Ytr), [list(r) for r in Xev])
dt = time.monotonic() - t0

def _safe_finite_prob(p):
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        return False
    try:
        return math.isfinite(float(p))
    except OverflowError:
        return False

if not isinstance(probs, list) or len(probs) != len(Yev):
    print(json.dumps({{"ok": False, "passed": 0, "total": 3, "error": "invalid output length"}}))
elif not all(_safe_finite_prob(p) for p in probs):
    print(json.dumps({{"ok": False, "passed": 0, "total": 3, "error": "non-finite probability"}}))
else:
    eps = 1e-7
    ll = 0.0
    for p, y in zip(probs, Yev):
        pc = max(eps, min(1.0 - eps, float(p)))
        ll += -(y * math.log(pc) + (1 - y) * math.log(1.0 - pc))
    ll /= len(Yev)
    pos = [float(p) for p, y in zip(probs, Yev) if y == 1]
    neg = [float(p) for p, y in zip(probs, Yev) if y == 0]
    auc = sum(1.0 if a > b else (0.5 if a == b else 0.0) for a in pos for b in neg) / max(1, len(pos) * len(neg))
    ll_ok = ll <= 0.285
    auc_ok = auc >= 0.950
    sp_ok = dt <= 4.5
    passed = int(ll_ok) + int(auc_ok) + int(sp_ok)
    e = ""
    if not ll_ok: e = f"logloss_{{ll:.3f}}_gt_0.285"
    elif not auc_ok: e = f"auroc_{{auc:.3f}}_lt_0.950"
    elif not sp_ok: e = f"too_slow_{{dt:.2f}}s"
    print(json.dumps({{"ok": ll_ok and auc_ok and sp_ok, "passed": passed, "total": 3,
                      "metric": round(ll, 4), "target": 0.285, "auroc": round(auc, 4), "sec": round(dt, 3), "error": e}}))
'''

    prompt = (
        "DeepRSI-style Tabular ML Optimization (`model.py`, pure Python stdlib): "
        f"optimize `{fn_name}(X_train, y_train, X_eval) -> list[float]` (predicted probabilities in `(0, 1)`) on a noisy 8-feature binary classification dataset.\n"
        "- Features may contain missing values (`NaN`), heavy-tailed outliers, vastly different numeric scales, distractor columns, and non-linear multi-feature interactions.\n"
        "- Use `list_files`, `read_file`, `write_file`, and `run_check` to inspect the starter, experiment on validation feedback, and call `submit` once ready.\n"
        "- Passing criteria on the hidden held-out test split: **`log_loss <= 0.285`**, **`AUROC >= 0.950`**, and runtime **`<= 4.5s`**."
    )
    return dict(
        kind="agent_repo", prompt=prompt, gold=None,
        spec={
            "lang": "python",
            "mode": "ml_eval",
            "solution_file": "model.py",
            "files": {"model.py": starter},
            "editable": ["model.py"],
            "visible_harness": _make_harness(seed),
            "hidden_harness": _make_harness(seed + 29),
            "visible_tests": 3,
            "total_tests": 3,
            "max_agent_turns": 8,
        },
    )


@_reg("extreme", "ml_hillclimb_opt", "python_backend", "ml_kernels", "python")
def ml_hillclimb_opt(r, b, d):
    return _ml_awq_quant_case(cal=False) if b == 0 else _ml_training_recipe_case(cal=False)


@_reg("extreme_cal", "cal_ml_hillclimb_opt", "python_backend", "ml_kernels", "python")
def cal_ml_hillclimb_opt(r, b, d):
    return _ml_awq_quant_case(cal=True) if b == 0 else _ml_training_recipe_case(cal=True)


# =====================================================================
# 3. Exact Analytical BPTT Autograd (Gated DeltaNet & Unrolled Sinkhorn-Knopp)
# =====================================================================

def _ml_autograd_gdn_bptt_case(cal=False):
    fn = "cal_gdn_bptt_bwd" if cal else "gdn_bptt_bwd"
    rng = random.Random(331 if cal else 231)
    cases = []
    for T, D in ((4, 3), (5, 4), (3, 5)):
        Q = [[round(rng.uniform(-1.2, 1.2), 3) for _ in range(D)] for _ in range(T)]
        K = [[round(rng.uniform(-1.2, 1.2), 3) for _ in range(D)] for _ in range(T)]
        V = [[round(rng.uniform(-1.0, 1.0), 3) for _ in range(D)] for _ in range(T)]
        alpha = [round(rng.uniform(0.35, 0.92), 3) for _ in range(T)]
        beta = [round(rng.uniform(0.25, 0.88), 3) for _ in range(T)]
        G = [[round(rng.uniform(-1.2, 1.2), 3) for _ in range(D)] for _ in range(T)]
        gamma = [round(rng.uniform(0.5, 1.8), 3) for _ in range(D)]
        S0 = [[round(rng.uniform(-0.6, 0.6), 3) for _ in range(D)] for _ in range(D)]
        dout = [[round(rng.uniform(-1.0, 1.0), 3) for _ in range(D)] for _ in range(T)]
        cases.append((Q, K, V, alpha, beta, G, gamma, S0, dout))

    harness = f'''
import json, math
import solution

CASES = {json.dumps(cases)}
fn = getattr(solution, {fn!r}, None)
if not callable(fn):
    print(json.dumps({{"ok": False, "passed": 0, "total": len(CASES), "error": "missing function {fn}"}}))
    raise SystemExit(0)

EPS = 1e-6

def l2norm(v):
    n = math.sqrt(sum(x * x for x in v)) + EPS
    return [x / n for x in v]

def rmsnorm(v, gamma):
    D = len(v)
    inv_rms = 1.0 / math.sqrt(sum(x * x for x in v) / D + EPS)
    return [gamma[i] * v[i] * inv_rms for i in range(D)]

def silu(x):
    return x / (1.0 + math.exp(-x))

def forward_only(Q, K, V, alpha, beta, G, gamma, S0):
    T, D = len(Q), len(Q[0])
    S = [list(r) for r in S0]
    out = []
    for t in range(T):
        qh = l2norm(Q[t])
        kh = l2norm(K[t])
        vp = [sum(S[i][j] * kh[j] for j in range(D)) for i in range(D)]
        a, b = alpha[t], beta[t]
        S_next = [[0.0] * D for _ in range(D)]
        for i in range(D):
            vi = V[t][i]
            vpi = vp[i]
            for j in range(D):
                S_next[i][j] = a * (S[i][j] - b * vpi * kh[j]) + b * vi * kh[j]
        S = S_next
        r = [sum(S[i][j] * qh[j] for j in range(D)) for i in range(D)]
        rn = rmsnorm(r, gamma)
        out.append([silu(G[t][i]) * rn[i] for i in range(D)])
    return out, S

def scalar_loss(Q, K, V, alpha, beta, G, gamma, S0, dout):
    out, _ = forward_only(Q, K, V, alpha, beta, G, gamma, S0)
    return sum(out[t][d] * dout[t][d] for t in range(len(Q)) for d in range(len(Q[0])))

def c2(A): return [list(r) for r in A]

def is_close(val, exp, tol):
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and abs(val - exp) <= tol

passed = 0
errors = []
h_fd = 1e-6
for idx, (Q, K, V, alpha, beta, G, gamma, S0, dout) in enumerate(CASES):
    try:
        got = fn(c2(Q), c2(K), c2(V), list(alpha), list(beta), c2(G), list(gamma), c2(S0), c2(dout))
        exp_out, exp_Sf = forward_only(Q, K, V, alpha, beta, G, gamma, S0)
        ok = isinstance(got, dict)
        T, D = len(Q), len(Q[0])
        if not ok or len(got.get("out", [])) != T or any(len(r) != D for r in got["out"]):
            errors.append(f"c{{idx}} out shape mismatch"); ok = False
        if ok:
            for t in range(T):
                for d in range(D):
                    if not is_close(got["out"][t][d], exp_out[t][d], 1e-6):
                        errors.append(f"c{{idx}} out mismatch"); ok = False; break
                if not ok: break
        if ok and (len(got.get("S_final", [])) != D or any(len(r) != D for r in got["S_final"])):
            errors.append(f"c{{idx}} S_final shape mismatch"); ok = False
        if ok:
            for i in range(D):
                for j in range(D):
                    if not is_close(got["S_final"][i][j], exp_Sf[i][j], 1e-6):
                        errors.append(f"c{{idx}} S_final mismatch"); ok = False; break
                if not ok: break
        base_args = [Q, K, V, alpha, beta, G, gamma, S0]
        checks_2d = [("dQ", 0), ("dK", 1), ("dV", 2), ("dG", 5), ("dS0", 7)]
        for name, arg_i in checks_2d:
            if not ok: break
            arr = base_args[arg_i]
            if len(got.get(name, [])) != len(arr) or any(len(r) != len(arr[0]) for r in got[name]):
                errors.append(f"c{{idx}} {{name}} shape mismatch"); ok = False; break
            for r in range(len(arr)):
                for c in range(len(arr[0])):
                    ap = [c2(x) if isinstance(x[0], list) else list(x) for x in base_args]
                    am = [c2(x) if isinstance(x[0], list) else list(x) for x in base_args]
                    ap[arg_i][r][c] += h_fd
                    am[arg_i][r][c] -= h_fd
                    fd = (scalar_loss(*ap, dout) - scalar_loss(*am, dout)) / (2 * h_fd)
                    if not is_close(got[name][r][c], fd, 1e-5):
                        errors.append(f"c{{idx}} {{name}}[{{r}}][{{c}}] got={{got[name][r][c]}} fd={{fd:.6f}}")
                        ok = False; break
                if not ok: break
        for name, arg_i in (("dAlpha", 3), ("dBeta", 4), ("dGamma", 6)):
            if not ok: break
            if len(got.get(name, [])) != len(base_args[arg_i]):
                errors.append(f"c{{idx}} {{name}} shape mismatch"); ok = False; break
            for k_idx in range(len(base_args[arg_i])):
                ap = [c2(x) if isinstance(x[0], list) else list(x) for x in base_args]
                am = [c2(x) if isinstance(x[0], list) else list(x) for x in base_args]
                ap[arg_i][k_idx] += h_fd
                am[arg_i][k_idx] -= h_fd
                fd = (scalar_loss(*ap, dout) - scalar_loss(*am, dout)) / (2 * h_fd)
                if not is_close(got[name][k_idx], fd, 1e-5):
                    errors.append(f"c{{idx}} {{name}}[{{k_idx}}] got={{got[name][k_idx]}} fd={{fd:.6f}}")
                    ok = False; break
        if ok:
            passed += 1
    except Exception as exc:
        errors.append(f"c{{idx}}: {{type(exc).__name__}}: {{exc}}")

print(json.dumps({{"ok": passed == len(CASES), "passed": passed, "total": len(CASES), "error": "; ".join(errors[:2])}}))
'''

    prompt = (
        f"Write Python function `{fn}(Q, K, V, alpha, beta, G, gamma, S0, dout)` (pure Python stdlib, no PyTorch/NumPy) "
        "computing the exact forward pass AND **Backpropagation Through Time (BPTT)** analytical gradients of a **Gated DeltaNet (GDN) Matrix-State Linear Attention Recurrence with Output RMSNorm**:\n"
        "- Shapes: `Q[T, D]`, `K[T, D]`, `V[T, D]`, `alpha[T]`, `beta[T]`, `G[T, D]`, `gamma[D]`, `S0[D, D]`, `dout[T, D]`.\n"
        "- Exact Forward Recurrence for `t = 0 .. T - 1` (with `S_{-1} = S0` and `eps = 1e-6`):\n"
        "  1. L2-normalize query and key vectors: `q_hat[t] = Q[t] / (||Q[t]||_2 + eps)`, `k_hat[t] = K[t] / (||K[t]||_2 + eps)`.\n"
        "  2. Householder-style Gated Delta-Rule matrix state update `S_t[D, D]`:\n"
        "     `v_pred[t] = S_{t-1} @ k_hat[t]` (vector of length `D`)\n"
        "     `S_t[i][j] = alpha[t] * (S_{t-1}[i][j] - beta[t] * v_pred[t][i] * k_hat[t][j]) + beta[t] * V[t][i] * k_hat[t][j]`.\n"
        "  3. Output readout with learnable RMSNorm (`rms(r) = sqrt((1/D) * sum_i r[i]^2 + eps)`) and SiLU gate (`silu(x) = x / (1 + exp(-x))`):\n"
        "     `r[t] = S_t @ q_hat[t]`, `r_norm[t][i] = gamma[i] * r[t][i] / rms(r[t])`, `out[t][i] = silu(G[t][i]) * r_norm[t][i]`.\n"
        "- Scalar loss `L = sum_{t,i} out[t][i] * dout[t][i]` (no separate loss term on `S_final`, though `S_final = S_{T-1}` must be returned).\n"
        "- Return `{'out': out, 'S_final': S_final, 'dQ': dQ, 'dK': dK, 'dV': dV, 'dAlpha': dAlpha, 'dBeta': dBeta, 'dG': dG, 'dGamma': dGamma, 'dS0': dS0}`.\n"
        "- Every single element of all 8 gradient arrays is checked against central finite differences to `1e-5`. Return ONLY Python code."
    )
    return dict(
        kind="ml_eval", prompt=prompt, gold=fn,
        spec={"solution_file": "solution.py", "hidden_harness": harness, "total_tests": len(cases)},
    )


def _ml_autograd_sinkhorn_bptt_case(cal=False):
    fn = "cal_sinkhorn_attn_bwd" if cal else "sinkhorn_attn_bwd"
    rng = random.Random(631 if cal else 531)
    cases = []
    # Masked Sinkhorn with guaranteed valid doubly-stochastic support (diagonal + cyclic shift always 1!)
    for N, D, tau, n_iters in ((4, 3, 0.7, 4), (5, 4, 1.2, 5), (4, 4, 0.55, 4)):
        L = [[round(rng.uniform(-1.5, 1.5), 3) for _ in range(N)] for _ in range(N)]
        V = [[round(rng.uniform(-1.0, 1.0), 3) for _ in range(D)] for _ in range(N)]
        dout = [[round(rng.uniform(-1.0, 1.0), 3) for _ in range(D)] for _ in range(N)]
        mask = [[1 if (i == j or (i + 1) % N == j or rng.random() < 0.45) else 0 for j in range(N)] for i in range(N)]
        cases.append((L, mask, V, dout, tau, n_iters))

    harness = f'''
import json, math
import solution

CASES = {json.dumps(cases)}
fn = getattr(solution, {fn!r}, None)
if not callable(fn):
    print(json.dumps({{"ok": False, "passed": 0, "total": len(CASES), "error": "missing function {fn}"}}))
    raise SystemExit(0)

NEG_INF = float("-inf")

def lse_masked(xs):
    valid = [x for x in xs if x > -1e200]
    m = max(valid)
    return m + math.log(sum(math.exp(x - m) for x in valid))

def forward_only(Logits, mask, V, tau, n_iters):
    N = len(Logits)
    D = len(V[0])
    Z = [[(Logits[i][j] / tau if mask[i][j] else NEG_INF) for j in range(N)] for i in range(N)]
    for _ in range(n_iters):
        R = [[NEG_INF] * N for _ in range(N)]
        for i in range(N):
            s = lse_masked(Z[i])
            for j in range(N):
                if mask[i][j]:
                    R[i][j] = Z[i][j] - s
        Z = [[NEG_INF] * N for _ in range(N)]
        for j in range(N):
            s = lse_masked([R[i][j] for i in range(N)])
            for i in range(N):
                if mask[i][j]:
                    Z[i][j] = R[i][j] - s
    P = [[(math.exp(Z[i][j]) if mask[i][j] else 0.0) for j in range(N)] for i in range(N)]
    out = [[sum(P[i][j] * V[j][d] for j in range(N)) for d in range(D)] for i in range(N)]
    return out, P

def scalar_loss(Logits, mask, V, dout, tau, n_iters):
    out, _ = forward_only(Logits, mask, V, tau, n_iters)
    return sum(out[i][d] * dout[i][d] for i in range(len(out)) for d in range(len(out[0])))

def c2(A): return [list(r) for r in A]

def is_close(val, exp, tol):
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and abs(val - exp) <= tol

passed = 0
errors = []
h_fd = 1e-6
for idx, (Logits, mask, V, dout, tau, n_iters) in enumerate(CASES):
    try:
        got = fn(c2(Logits), c2(mask), c2(V), c2(dout), tau, n_iters)
        exp_out, exp_P = forward_only(Logits, mask, V, tau, n_iters)
        N, D = len(Logits), len(V[0])
        ok = isinstance(got, dict)
        if not ok or len(got.get("out", [])) != N or any(len(r) != D for r in got["out"]):
            errors.append(f"c{{idx}} out shape mismatch"); ok = False
        if ok:
            for i in range(N):
                for d in range(D):
                    if not is_close(got["out"][i][d], exp_out[i][d], 1e-6):
                        errors.append(f"c{{idx}} out mismatch"); ok = False; break
                if not ok: break
        if ok and (len(got.get("P", [])) != N or any(len(r) != N for r in got["P"])):
            errors.append(f"c{{idx}} P shape mismatch"); ok = False
        if ok:
            for i in range(N):
                for j in range(N):
                    if not is_close(got["P"][i][j], exp_P[i][j], 1e-6):
                        errors.append(f"c{{idx}} P mismatch"); ok = False; break
                if not ok: break
        if ok and (len(got.get("dLogits", [])) != N or any(len(r) != N for r in got["dLogits"])):
            errors.append(f"c{{idx}} dLogits shape mismatch"); ok = False
        if ok:
            for i in range(N):
                for j in range(N):
                    Lp = c2(Logits); Lp[i][j] += h_fd
                    Lm = c2(Logits); Lm[i][j] -= h_fd
                    fd = (scalar_loss(Lp, mask, V, dout, tau, n_iters) - scalar_loss(Lm, mask, V, dout, tau, n_iters)) / (2 * h_fd)
                    if not is_close(got["dLogits"][i][j], fd, 1e-5):
                        errors.append(f"c{{idx}} dLogits[{{i}}][{{j}}] got={{got['dLogits'][i][j]}} fd={{fd:.6f}}")
                        ok = False; break
                if not ok: break
        if ok and (len(got.get("dV", [])) != N or any(len(r) != D for r in got["dV"])):
            errors.append(f"c{{idx}} dV shape mismatch"); ok = False
        if ok:
            for i in range(N):
                for d in range(D):
                    Vp = c2(V); Vp[i][d] += h_fd
                    Vm = c2(V); Vm[i][d] -= h_fd
                    fd = (scalar_loss(Logits, mask, Vp, dout, tau, n_iters) - scalar_loss(Logits, mask, Vm, dout, tau, n_iters)) / (2 * h_fd)
                    if not is_close(got["dV"][i][d], fd, 1e-5):
                        errors.append(f"c{{idx}} dV[{{i}}][{{d}}] got={{got['dV'][i][d]}} fd={{fd:.6f}}")
                        ok = False; break
                if not ok: break
        if ok:
            fd_tau = (scalar_loss(Logits, mask, V, dout, tau + h_fd, n_iters) - scalar_loss(Logits, mask, V, dout, tau - h_fd, n_iters)) / (2 * h_fd)
            if "dTau" not in got or not is_close(got["dTau"], fd_tau, 1e-5):
                errors.append(f"c{{idx}} dTau got={{got.get('dTau')}} fd={{fd_tau:.6f}}")
                ok = False
        if ok:
            passed += 1
    except Exception as exc:
        errors.append(f"c{{idx}}: {{type(exc).__name__}}: {{exc}}")

print(json.dumps({{"ok": passed == len(CASES), "passed": passed, "total": len(CASES), "error": "; ".join(errors[:2])}}))
'''

    prompt = (
        f"Write Python function `{fn}(Logits, mask, V, dout, tau, n_iters)` (pure Python stdlib, no PyTorch/NumPy) "
        "computing the exact forward pass AND **unrolled reverse-mode AD (BPTT)** analytical backward pass of **Masked Log-Space Sinkhorn-Knopp Doubly-Stochastic Attention**:\n"
        "- Shapes: `Logits[N, N]`, `mask[N, N]` (0/1 integers, guaranteed doubly-stochastic support), `V[N, D]`, `dout[N, D]`; `tau > 0` (float temperature), `n_iters >= 1` (int).\n"
        "- Exact Forward:\n"
        "  1. Initialize `Z^(0)[i][j] = Logits[i][j] / tau` if `mask[i][j] == 1`, else `-inf`.\n"
        "  2. For `k = 1 .. n_iters`:\n"
        "     - Masked row log-softmax over `{c : mask[i][c] == 1}` (masked entries remain `-inf`)\n"
        "     - Masked col log-softmax over `{r : mask[r][j] == 1}` (masked entries remain `-inf`)\n"
        "  3. Transport matrix `P[i][j] = exp(Z^(n_iters)[i][j])` if `mask[i][j] == 1` else `0.0`; output `out[i][d] = sum_j P[i][j] * V[j][d]`.\n"
        "- Scalar loss `L = sum_{i,d} out[i][d] * dout[i][d]`.\n"
        "- Backward: compute exact analytical gradients `dLogits[N, N]` (with `dLogits[i][j] = 0.0` where `mask[i][j] == 0`), `dV[N, D]`, AND scalar `dTau` (`dL / dtau`).\n"
        "- Return `{'out': out, 'P': P, 'dLogits': dLogits, 'dV': dV, 'dTau': dTau}` (verified against central finite differences to `1e-5`). Return ONLY Python code."
    )
    return dict(
        kind="ml_eval", prompt=prompt, gold=fn,
        spec={"solution_file": "solution.py", "hidden_harness": harness, "total_tests": len(cases)},
    )


@_reg("extreme", "ml_autograd_exact", "python_backend", "ml_kernels", "python")
def ml_autograd_exact(r, b, d):
    return _ml_autograd_gdn_bptt_case(cal=False) if b == 0 else _ml_autograd_sinkhorn_bptt_case(cal=False)


@_reg("extreme_cal", "cal_ml_autograd_exact", "python_backend", "ml_kernels", "python")
def cal_ml_autograd_exact(r, b, d):
    return _ml_autograd_gdn_bptt_case(cal=True) if b == 0 else _ml_autograd_sinkhorn_bptt_case(cal=True)


# =====================================================================
# 4. ML Systems Coupled Decode Optimizer & Tree SpecDec Exact Marginals + Dr.GRPO
# =====================================================================

def _ml_roofline_case(cal=False):
    # Hardware-Constrained Coupled MLA+MoE Decode Capacity, Roofline Crossover B*, and SpecDec Throughput Optimizer!
    if not cal:
        layers = 48
        d_model = 4096
        n_heads = 32
        d_nope = 128
        d_rope = 64
        d_c_q = 1536
        d_c_kv = 512
        d_ff_exp = 1024
        n_routed_total = 64
        n_routed_active = 6
        n_shared_exp = 2
        w_bits = 4
        kv_bytes_elem = 2
        seq_len = 2048
        tp, ep = 2, 4
        hbm_gib_per_gpu = 80
        overhead_gib_per_gpu = 8
        hbm_bw_gbs_per_gpu = 3000   # 3000 * 10^9 B/s per GPU (ridge = 100 FLOP/B)
        tflops_per_gpu = 300        # 300 * 10^12 FLOP/s per GPU
        spec_gamma = 4
        spec_alpha = Fraction(3, 4)
        spec_draft_overhead = Fraction(1, 20)  # each draft step costs 1/20 of a single-token target step
        spec_batch = 16
    else:
        layers = 40
        d_model = 4096
        n_heads = 32
        d_nope = 128
        d_rope = 64
        d_c_q = 1024
        d_c_kv = 384
        d_ff_exp = 1024
        n_routed_total = 48
        n_routed_active = 4
        n_shared_exp = 2
        w_bits = 4
        kv_bytes_elem = 2
        seq_len = 2048
        tp, ep = 2, 4
        hbm_gib_per_gpu = 64
        overhead_gib_per_gpu = 6
        hbm_bw_gbs_per_gpu = 2400
        tflops_per_gpu = 240
        spec_gamma = 3
        spec_alpha = Fraction(2, 3)
        spec_draft_overhead = Fraction(1, 16)
        spec_batch = 12

    n_gpus = tp * ep
    gib = 1024 ** 3

    # Per-layer parameter counts:
    mla_params_layer = (
        d_model * d_c_q
        + d_c_q * n_heads * (d_nope + d_rope)
        + d_model * (d_c_kv + d_rope)
        + d_c_kv * n_heads * (2 * d_nope)
        + (n_heads * d_nope) * d_model
    )
    shared_params_layer = n_shared_exp * 3 * d_model * d_ff_exp
    routed_total_params_layer = n_routed_total * 3 * d_model * d_ff_exp
    routed_active_params_layer = n_routed_active * 3 * d_model * d_ff_exp

    # Resident weights per GPU (exact integer bytes):
    # MLA + shared experts are sharded across TP (replicated across EP); routed experts are sharded across (TP * EP = n_gpus)!
    dense_total_params = layers * (mla_params_layer + shared_params_layer)
    routed_total_params = layers * routed_total_params_layer
    weights_bytes_per_gpu = (
        ((dense_total_params * w_bits) // 8) // tp
        + ((routed_total_params * w_bits) // 8) // n_gpus
    )

    # MLA KV cache is replicated per TP rank (NOT sharded across TP, because latent c_KV is shared across heads!)
    # and sharded across EP data-parallel batch (each EP group holds `B / ep` sequences -> total cluster holds B sequences;
    # here explicitly define per-GPU KV budget for a single global batch of size B across the `n_gpus` cluster:
    # each of the `ep` data-parallel groups holds `B / ep` sequences, replicated across its `tp` ranks -> per GPU stores `(B / ep) * kv_per_seq`!).
    # Even simpler and 100% unambiguous: let global batch B be evenly partitioned across the `ep` DP/EP groups (B must be a multiple of `ep`!).
    mla_kv_bytes_per_seq = layers * (d_c_kv + d_rope) * kv_bytes_elem * seq_len
    avail_kv_bytes_per_gpu = (hbm_gib_per_gpu - overhead_gib_per_gpu) * gib - weights_bytes_per_gpu
    max_seqs_per_ep_group = avail_kv_bytes_per_gpu // mla_kv_bytes_per_seq
    max_global_batch = max_seqs_per_ep_group * ep

    # Cluster-wide active weights read per single-token decode step (for global batch B >= ep, all active weights read once per GPU?
    # Keep roofline 100% explicit & exact in total cluster bytes and total cluster FLOPs!):
    # active_params_total = layers * (mla_params_layer + shared_params_layer + routed_active_params_layer)
    # Cluster weight bytes read per step (upper-bound active weights per EP group replicated across EP):
    # Wait: define exact linear functions of B explicitly in prompt!
    #   cluster_hbm_bytes(B) = W_step_bytes + B * mla_kv_bytes_per_seq * tp
    #     where W_step_bytes = ep * ((dense_total_params * w_bits) // 8) + ((layers * routed_active_params_layer * w_bits) // 8) * ep?
    #   Even cleaner: use the exact `active_params = layers * (mla + shared + routed_active)` on the `n_gpus`-GPU cluster:
    #     W_bytes_cluster = (active_params * w_bits) // 8  (read once across cluster)
    #     KV_bytes_cluster(B) = B * mla_kv_bytes_per_seq
    #     HBM_bytes(B) = W_bytes_cluster + B * mla_kv_bytes_per_seq
    #     FLOPs(B) = B * (2 * active_params + 2 * layers * n_heads * seq_len * (2 * d_c_kv + d_rope))
    #   Cluster peak BW = n_gpus * hbm_bw_gbs_per_gpu * 10^9 B/s
    #   Cluster peak FLOPs = n_gpus * tflops_per_gpu * 10^12 FLOP/s
    #   Machine ridge point R = peak_flops / peak_bw = (tflops_per_gpu * 1000) / hbm_bw_gbs_per_gpu FLOP/B!
    active_params = layers * (mla_params_layer + shared_params_layer + routed_active_params_layer)
    w_step_bytes = (active_params * w_bits) // 8
    flops_per_seq = 2 * active_params + 2 * layers * n_heads * seq_len * (2 * d_c_kv + d_rope)
    cluster_bw = n_gpus * hbm_bw_gbs_per_gpu * (10 ** 9)
    cluster_peak_flops = n_gpus * tflops_per_gpu * (10 ** 12)
    ridge = Fraction(cluster_peak_flops, cluster_bw)

    # Exact crossover batch B* where FLOPs(B*) / HBM_bytes(B*) == ridge:
    # B* * flops_per_seq = ridge * (w_step_bytes + B* * mla_kv_bytes_per_seq)
    # B* * (flops_per_seq - ridge * mla_kv_bytes_per_seq) = ridge * w_step_bytes
    denom_b = Fraction(flops_per_seq) - ridge * mla_kv_bytes_per_seq
    assert denom_b > 0
    crossover_b = (ridge * w_step_bytes) / denom_b

    # Optimal throughput (tokens/sec) at B = max_global_batch:
    hbm_bmax = w_step_bytes + max_global_batch * mla_kv_bytes_per_seq
    flops_bmax = max_global_batch * flops_per_seq
    t_mem_bmax = Fraction(hbm_bmax, cluster_bw)
    t_cmp_bmax = Fraction(flops_bmax, cluster_peak_flops)
    t_step_bmax = max(t_mem_bmax, t_cmp_bmax)
    bmax_tps = Fraction(max_global_batch) / t_step_bmax

    # Speculative decoding at batch = spec_batch with gamma draft tokens and acceptance rate alpha:
    # Verification step processes (gamma + 1) tokens/seq in parallel:
    #   HBM_verify = w_step_bytes + spec_batch * mla_kv_bytes_per_seq  (KV + weights read ONCE for all gamma+1 tokens!)
    #   FLOPs_verify = (gamma + 1) * spec_batch * flops_per_seq
    #   T_verify = max(HBM_verify / cluster_bw, FLOPs_verify / cluster_peak_flops)
    #   T_single = max((w_step_bytes + spec_batch * mla_kv_bytes_per_seq) / cluster_bw,
    #                  (spec_batch * flops_per_seq) / cluster_peak_flops)
    #   T_round = T_verify + gamma * spec_draft_overhead * T_single
    #   E_tokens = (1 - alpha^(gamma + 1)) / (1 - alpha)
    #   SpecDec effective cluster TPS = (spec_batch * E_tokens) / T_round
    hbm_sp = w_step_bytes + spec_batch * mla_kv_bytes_per_seq
    t_single_sp = max(Fraction(hbm_sp, cluster_bw), Fraction(spec_batch * flops_per_seq, cluster_peak_flops))
    t_verify_sp = max(Fraction(hbm_sp, cluster_bw), Fraction((spec_gamma + 1) * spec_batch * flops_per_seq, cluster_peak_flops))
    t_round_sp = t_verify_sp + spec_gamma * spec_draft_overhead * t_single_sp
    e_tokens = (1 - (spec_alpha ** (spec_gamma + 1))) / (1 - spec_alpha)
    spec_tps = (spec_batch * e_tokens) / t_round_sp
    spec_speedup = spec_tps / (Fraction(spec_batch) / t_single_sp)

    gold = {
        "weights_bytes_per_gpu": weights_bytes_per_gpu,
        "mla_kv_bytes_per_seq": mla_kv_bytes_per_seq,
        "max_global_batch": max_global_batch,
        "crossover_batch_frac": [crossover_b.numerator, crossover_b.denominator],
        "bmax_regime": "compute" if t_cmp_bmax >= t_mem_bmax else "memory",
        "bmax_tps_frac": [bmax_tps.numerator, bmax_tps.denominator],
        "specdec_expected_tokens_frac": [e_tokens.numerator, e_tokens.denominator],
        "specdec_speedup_frac": [spec_speedup.numerator, spec_speedup.denominator],
    }
    prompt = (
        "Solve this exact **Hardware-Constrained MLA+MoE Decode Capacity, Roofline Crossover & Speculative Decoding Optimization** problem:\n"
        f"- Model: `layers = {layers}`, `d_model = {d_model}`, `n_heads = {n_heads}`, `d_nope = {d_nope}`, `d_rope = {d_rope}`, `d_c_q = {d_c_q}`, `d_c_kv = {d_c_kv}`.\n"
        f"- MoE per layer: `n_routed_total = {n_routed_total}` total routed experts (`n_routed_active = {n_routed_active}` active/token) + `n_shared_exp = {n_shared_exp}` shared SwiGLU experts (each expert has 3 matrices of shape `d_model x d_ff_exp`, `d_ff_exp = {d_ff_exp}`; ignore biases/norms/router/embeddings).\n"
        f"- Precision & Context: all weights are `{w_bits}-bit` (`{w_bits}/8` B/param), MLA KV cache is BF16 (`{kv_bytes_elem}` B/elem), `seq_len = {seq_len}`.\n"
        f"- Cluster: `TP = {tp}`, `EP = {ep}` (`n_gpus = TP * EP = {n_gpus}` GPUs). Each GPU has `{hbm_gib_per_gpu} GiB` HBM (`1 GiB = 1024^3` B) with `{overhead_gib_per_gpu} GiB` reserved for runtime/activations, HBM bandwidth `{hbm_bw_gbs_per_gpu} * 10^9 B/s`, and peak compute `{tflops_per_gpu} * 10^12 FLOP/s`.\n"
        "Exact Sharding & Roofline Formulas:\n"
        "1. Per-layer params: `mla = d_model*d_c_q + d_c_q*n_heads*(d_nope+d_rope) + d_model*(d_c_kv+d_rope) + d_c_kv*n_heads*(2*d_nope) + (n_heads*d_nope)*d_model`; `shared = n_shared_exp*3*d_model*d_ff_exp`; `routed_total = n_routed_total*3*d_model*d_ff_exp`; `routed_active = n_routed_active*3*d_model*d_ff_exp`.\n"
        "2. `weights_bytes_per_gpu`: MLA + shared weights are sharded across `TP` (replicated across `EP`); all `n_routed_total` routed expert weights are sharded across all `TP * EP` GPUs.\n"
        "3. `mla_kv_bytes_per_seq`: compressed MLA KV bytes for 1 sequence of length `seq_len` across all layers: `layers * (d_c_kv + d_rope) * kv_bytes_elem * seq_len`.\n"
        "4. `max_global_batch`: each of the `EP` groups holds its own shard of the global batch (replicated across its `TP` GPUs); `max_seqs_per_ep_group = floor(((hbm_gib - overhead_gib) * 1024^3 - weights_bytes_per_gpu) / mla_kv_bytes_per_seq)`, and `max_global_batch = max_seqs_per_ep_group * EP`.\n"
        "5. Cluster-wide decode roofline for global batch `B` (`active_params = layers * (mla + shared + routed_active)`):\n"
        "   - `W_step_bytes = active_params * (w_bits / 8)`\n"
        "   - `HBM_bytes(B) = W_step_bytes + B * mla_kv_bytes_per_seq`\n"
        "   - `FLOPs(B) = B * (2 * active_params + 2 * layers * n_heads * seq_len * (2 * d_c_kv + d_rope))`\n"
        "   - `cluster_bw = n_gpus * hbm_bw_gbs_per_gpu * 10^9`, `cluster_peak_flops = n_gpus * tflops_per_gpu * 10^12`.\n"
        "   - `crossover_batch_frac`: exact reduced `[num, den]` rational batch `B*` where `FLOPs(B*) / HBM_bytes(B*) == cluster_peak_flops / cluster_bw`.\n"
        "   - `bmax_regime`: `\"compute\"` if `FLOPs(B_max)/cluster_peak_flops >= HBM_bytes(B_max)/cluster_bw` else `\"memory\"`.\n"
        "   - `bmax_tps_frac`: exact reduced `[num, den]` throughput `B_max / max(HBM_bytes(B_max)/cluster_bw, FLOPs(B_max)/cluster_peak_flops)`.\n"
        f"6. Speculative Decoding at batch `B_spec = {spec_batch}` with `gamma = {spec_gamma}` draft tokens, acceptance probability `alpha = {spec_alpha.numerator}/{spec_alpha.denominator}`, and per-draft-step latency `{spec_draft_overhead.numerator}/{spec_draft_overhead.denominator} * T_single(B_spec)`:\n"
        "   - `T_single(B_spec)` is the standard 1-token roofline step time at `B_spec`.\n"
        "   - Verification runs `gamma + 1` tokens/seq reading `HBM_bytes(B_spec)` ONCE and executing `(gamma + 1) * FLOPs(B_spec)` FLOPs: `T_verify = max(HBM_bytes(B_spec)/cluster_bw, (gamma+1)*FLOPs(B_spec)/cluster_peak_flops)`.\n"
        "   - `T_round = T_verify + gamma * draft_overhead * T_single`.\n"
        "   - `specdec_expected_tokens_frac`: exact reduced `[num, den]` of `(1 - alpha^(gamma + 1)) / (1 - alpha)`.\n"
        "   - `specdec_speedup_frac`: exact reduced `[num, den]` ratio of SpecDec TPS `(B_spec * E_tokens / T_round)` to standard decode TPS `(B_spec / T_single)`.\n"
        "Return ONLY JSON with those exact 8 keys."
    )
    return dict(kind="json", prompt=prompt, gold=gold)


def _ml_tree_specdec_drgrpo_case(cal=False):
    fn = "cal_tree_specdec_marginals" if cal else "tree_specdec_marginals"
    rng = random.Random(831 if cal else 731)
    cases = []
    # Include trees with depth-3 chains, branches, AND duplicate-token siblings (testing sequence merging!)
    tree_topologies = [
        ([-1, 0, 0, 1, 1], [0, 1, 2, 0, 1]),          # binary depth-2
        ([-1, 0, 0, 1, 3, 3], [0, 2, 1, 0, 2, 0]),    # depth-3 skewed + branch
        ([-1, 0, 0, 1, 2], [0, 1, 1, 2, 2]),          # duplicate-token siblings (second sibling sees residual p_cur[t])
        ([-1, 0, 1, 2], [0, 1, 2, 0]),                # depth-3 linear chain
    ]
    V = 3
    for parents, tok_ids in tree_topologies:
        n_nodes = len(parents)
        p_target = []
        q_draft = []
        for _ in range(n_nodes):
            rp = [rng.uniform(0.08, 1.0) for _ in range(V)]
            rq = [rng.uniform(0.08, 1.0) for _ in range(V)]
            sp, sq = sum(rp), sum(rq)
            pt = [round(v / sp, 4) for v in rp]
            qt = [round(v / sq, 4) for v in rq]
            pt[-1] = round(max(0.01, 1.0 - sum(pt[:-1])), 4)
            qt[-1] = round(max(0.01, 1.0 - sum(qt[:-1])), 4)
            p_target.append(pt)
            q_draft.append(qt)
        rewards = [round(rng.uniform(-2.0, 2.0), 3) for _ in range(3)]
        masks = [[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]]
        lp_new = [[round(rng.uniform(-2.5, -0.2), 3) for _ in range(4)] for _ in range(3)]
        # Widen log-prob drift to [-1.5, 1.5] so rho = exp(lp_new - lp_old) exceeds dual_clip_c=2.5 on A_i < 0!
        lp_old = [[round(x + rng.uniform(-1.5, 1.5), 3) for x in row] for row in lp_new]
        lp_ref = [[round(x + rng.uniform(-0.6, 0.6), 3) for x in row] for row in lp_new]
        cases.append((parents, tok_ids, p_target, q_draft, rewards, masks, lp_new, lp_old, lp_ref, 0.2, 2.5, 0.04))

    harness = f'''
import json, math
import solution

CASES = {json.dumps(cases)}
fn = getattr(solution, {fn!r}, None)
if not callable(fn):
    print(json.dumps({{"ok": False, "passed": 0, "total": len(CASES), "error": "missing function {fn}"}}))
    raise SystemExit(0)

def ref(parents, tok_ids, p_target, q_draft, rewards, masks, lp_new, lp_old, lp_ref, clip_eps, dual_clip_c, beta_kl):
    n = len(parents)
    V = len(p_target[0])
    children = [[] for _ in range(n)]
    for v in range(1, n):
        children[parents[v]].append(v)

    seq_probs = {{}}
    def walk(u, prefix, path_p):
        if path_p <= 1e-18:
            return
        p_cur = list(p_target[u])
        rem = 1.0
        for v in children[u]:
            if rem <= 1e-18:
                break
            t = tok_ids[v]
            qv = q_draft[u][t]
            pv = p_cur[t]
            alpha = 0.0 if qv <= 1e-15 else min(1.0, pv / qv)
            if alpha > 0.0:
                walk(v, prefix + (t,), path_p * rem * alpha)
            rem *= (1.0 - alpha)
            p_cur[t] = max(0.0, pv - qv)
            s = sum(p_cur)
            if s > 1e-15:
                p_cur = [x / s for x in p_cur]
            else:
                rem = 0.0
        if rem > 1e-18:
            for b in range(V):
                pb = path_p * rem * p_cur[b]
                if pb > 1e-15:
                    key = ",".join(str(x) for x in (prefix + (b,)))
                    seq_probs[key] = seq_probs.get(key, 0.0) + pb

    walk(0, (), 1.0)
    exp_tokens = sum((k.count(",") + 1) * p for k, p in seq_probs.items())
    entropy_nats = -sum(p * math.log(p) for p in seq_probs.values() if p > 1e-18)

    n_seq = len(rewards)
    mean_r = sum(rewards) / n_seq
    advs = [r - mean_r for r in rewards]
    max_len = len(masks[0])
    total_obj = 0.0
    total_kl = 0.0
    for i in range(n_seq):
        a = advs[i]
        for j in range(max_len):
            if masks[i][j] == 0:
                continue
            rho = math.exp(lp_new[i][j] - lp_old[i][j])
            cr = max(1.0 - clip_eps, min(1.0 + clip_eps, rho))
            surr = min(rho * a, cr * a)
            if a < 0.0:
                surr = max(surr, dual_clip_c * a)
            d = lp_ref[i][j] - lp_new[i][j]
            kl = math.exp(d) - d - 1.0
            total_obj += surr
            total_kl += kl
    denom = float(n_seq * max_len)
    drgrpo_loss = -(total_obj / denom) + beta_kl * (total_kl / denom)
    return {{
        "seq_probs": seq_probs,
        "expected_tokens": exp_tokens,
        "entropy_nats": entropy_nats,
        "drgrpo_loss": drgrpo_loss,
    }}

passed = 0
errors = []
for idx, args in enumerate(CASES):
    try:
        exp = ref(*args)
        got = fn(*args)
        def _num_ok(v, exp_v, tol=1e-6):
            return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and abs(float(v) - float(exp_v)) <= tol
        ok = (
            isinstance(got, dict)
            and _num_ok(got.get("expected_tokens"), exp["expected_tokens"])
            and _num_ok(got.get("entropy_nats"), exp["entropy_nats"])
            and _num_ok(got.get("drgrpo_loss"), exp["drgrpo_loss"])
            and isinstance(got.get("seq_probs"), dict)
        )
        if ok:
            gsp = got["seq_probs"]
            esp = exp["seq_probs"]
            all_keys = set(gsp.keys()) | set(esp.keys())
            for k in all_keys:
                gv = gsp.get(k, 0.0)
                if not _num_ok(gv, esp.get(k, 0.0)):
                    ok = False
                    errors.append(f"c{{idx}} seq_probs[{{k!r}}] got={{gv!r}} exp={{esp.get(k)}}")
                    break
        else:
            errors.append(f"c{{idx}} scalar mismatch got={{got.get('expected_tokens')}}/{{got.get('entropy_nats')}}/{{got.get('drgrpo_loss')}}")
        if ok:
            passed += 1
    except Exception as exc:
        errors.append(f"c{{idx}}: {{type(exc).__name__}}: {{exc}}")

print(json.dumps({{"ok": passed == len(CASES), "passed": passed, "total": len(CASES), "error": "; ".join(errors[:2])}}))
'''

    prompt = (
        f"Write Python function `{fn}(parents, tok_ids, p_target, q_draft, rewards, masks, lp_new, lp_old, lp_ref, clip_eps, dual_clip_c, beta_kl)` "
        "(pure Python stdlib) computing:\n"
        "1. **Exact Multi-Token Tree Speculative Decoding Emitted-Sequence Distribution (`seq_probs`, `expected_tokens`, `entropy_nats`):**\n"
        "   - Tree has `N` nodes `0..N-1` (`parents[0] = -1`, children of `u` verified in ascending node-index order). Vocab is `0..V-1` (`V = len(p_target[0])`). Each child `v` proposes token `t = tok_ids[v]` (NOTE: sibling nodes MAY propose the same token!).\n"
        "   - Starting at root `u = 0` with `prefix = ()` and `path_prob = 1.0`:\n"
        "     - Initialize `p_cur = list(p_target[u])` and surviving probability `rem = 1.0`.\n"
        "     - For each child `v` of `u` in ascending index order: let `t = tok_ids[v]`, `qv = q_draft[u][t]`, `pv = p_cur[t]`, `alpha = 0.0 if qv <= 1e-15 else min(1.0, pv / qv)`.\n"
        "     - With probability `path_prob * rem * alpha`, child `v` is accepted -> recursively continue from `(v, prefix + (t,), path_prob * rem * alpha)`.\n"
        "     - Otherwise update `rem *= (1 - alpha)`, update `p_cur[t] = max(0.0, pv - qv)` (other coordinates unchanged), and renormalize `p_cur` to sum to 1 (if sum `<= 1e-15`, set `rem = 0`).\n"
        "     - After the child loop (always reached at leaves with `rem = 1.0`, or at internal nodes when all children reject with `rem > 0`), emit a **bonus token** `b in 0..V-1` with probability `path_prob * rem * p_cur[b]`, adding that mass (`+=`) to `seq_probs[','.join(map(str, prefix + (b,)))]` (omit entries `<= 1e-15`).\n"
        "   - `expected_tokens`: exact expected emitted length `sum(len(seq) * prob)`.\n"
        "   - `entropy_nats`: exact Shannon entropy `-sum(p * ln(p))` of `seq_probs` in nats.\n"
        "2. **Dual-Clip Dr.GRPO Loss (`drgrpo_loss`, scalar to MINIMIZE):**\n"
        "   - Unnormalized mean-centered advantage `A_i = rewards[i] - mean(rewards)`.\n"
        "   - For each sequence `i` and token `j` with `masks[i][j] == 1`: `rho = exp(lp_new - lp_old)`, `surr = min(rho*A_i, clip(rho, 1-clip_eps, 1+clip_eps)*A_i)`; if `A_i < 0`, `surr = max(surr, dual_clip_c * A_i)`; `kl = exp(lp_ref - lp_new) - (lp_ref - lp_new) - 1`.\n"
        "   - Divide BOTH summed `surr` and summed `kl` by `len(rewards) * len(masks[0])`.\n"
        "   - `drgrpo_loss = -(sum_surr / denom) + beta_kl * (sum_kl / denom)`.\n"
        "Return `{'seq_probs': dict[str, float], 'expected_tokens': float, 'entropy_nats': float, 'drgrpo_loss': float}`. Return ONLY Python code."
    )
    return dict(
        kind="ml_eval", prompt=prompt, gold=fn,
        spec={"solution_file": "solution.py", "hidden_harness": harness, "total_tests": len(cases)},
    )


@_reg("extreme", "ml_systems_roofline", "math_science", "ml_kernels")
def ml_systems_roofline(r, b, d):
    return _ml_roofline_case(cal=False) if b == 0 else _ml_tree_specdec_drgrpo_case(cal=False)


@_reg("extreme_cal", "cal_ml_systems_roofline", "math_science", "ml_kernels")
def cal_ml_systems_roofline(r, b, d):
    return _ml_roofline_case(cal=True) if b == 0 else _ml_tree_specdec_drgrpo_case(cal=True)
