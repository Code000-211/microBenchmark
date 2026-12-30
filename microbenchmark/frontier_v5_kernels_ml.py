"""v5.0 Pure Continuous-Quality Optimization Suite — Part 1: LLM Kernels & ML Optimization.

4 families (8 tasks = 800 max points) in `extreme` + 4 disjoint mirror families in `extreme_cal`:
1. `opt_flash_attn_cpp`  / `cal_opt_flash_attn_cpp`  (llm_kernels, C++20 `agent_repo`: RoPE FlashAttention speedup)
2. `opt_int4_gemv_cpp`   / `cal_opt_int4_gemv_cpp`   (llm_kernels, C++20 `agent_repo`: GQA Sink + Group-32 INT4 SwiGLU)
3. `opt_llm_quantizer`   / `cal_opt_llm_quantizer`   (ml_opt, Python `agent_repo`: <=3.5/3.0 bpw Outlier-Aware Quantizer)
4. `opt_scientific_ml`   / `cal_opt_scientific_ml`   (ml_opt, Python `agent_repo`: Sparse Non-Linear & Harmonic Forecast)

Every task has:
- A hard correctness / feasibility gate (wrong/invalid/slower-than-starter = 0.0 pts),
- A zero-point naive starter baseline,
- A smooth asymptotic continuous score in [0.0, 100.0].
"""
from .cases import BANK

DEFAULT_CAP = 131072


def _reg(split, domain, route, category, language=None):
    def wrap(fn):
        def tagged(r, b, d):
            case = fn(r, b, d)
            case["category"] = category
            case["tier"] = "core"
            case["cap"] = DEFAULT_CAP
            case["scoring"] = "points"
            if language is not None:
                case["language"] = language
            return case
        BANK[split][fn.__name__] = (domain, route, tagged)
        return tagged
    return wrap


# =====================================================================
# 1. C++20 Causal RoPE FlashAttention Speedup (`llm_kernels`, 0..100 pts)
# =====================================================================

_FLASH_STARTER = r'''#pragma once
#include <cmath>
#include <vector>

// Causal RoPE scaled dot-product attention:
//   Q, K, V: row-major [N, D] floats (D = 64 even)
//   O:       row-major [N, D] output floats
//   RoPE applied to Q[i] (pos=i) and K[j] (pos=j) with theta_k = 10000^(-2k/D) for k in [0, D/2).
//
// Starter baseline ALREADY pre-computes RoPE cos/sin & reuses score buffer -> scores 0.0 pts.
// Score (if max_abs_err < 1e-3, speedup > 1.25): 100 * (1 - (speedup/1.25)^(-0.42)).
inline void causal_flash_attention(const float* Q, const float* K, const float* V, float* O, int N, int D) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int half = D / 2;
    std::vector<float> Qr(N * D), Kr(N * D), scores(N);
    for (int k = 0; k < half; ++k) {
        float freq = std::pow(10000.0f, -2.0f * k / static_cast<float>(D));
        float dc = std::cos(freq), ds = std::sin(freq);
        float c = 1.0f, s = 0.0f;
        for (int i = 0; i < N; ++i) {
            float q0 = Q[i * D + 2 * k], q1 = Q[i * D + 2 * k + 1];
            float k0 = K[i * D + 2 * k], k1 = K[i * D + 2 * k + 1];
            Qr[i * D + 2 * k] = q0 * c - q1 * s; Qr[i * D + 2 * k + 1] = q0 * s + q1 * c;
            Kr[i * D + 2 * k] = k0 * c - k1 * s; Kr[i * D + 2 * k + 1] = k0 * s + k1 * c;
            float nc = c * dc - s * ds;
            float ns = s * dc + c * ds;
            c = nc; s = ns;
        }
    }
    for (int i = 0; i < N; ++i) {
        float mx = -1e30f;
        for (int j = 0; j <= i; ++j) {
            float s = 0.0f;
            for (int d = 0; d < D; ++d) s += Qr[i * D + d] * Kr[j * D + d];
            s *= scale;
            scores[j] = s;
            if (s > mx) mx = s;
        }
        float sum_e = 0.0f;
        for (int j = 0; j <= i; ++j) {
            scores[j] = std::exp(scores[j] - mx);
            sum_e += scores[j];
        }
        float inv = 1.0f / sum_e;
        for (int d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (int j = 0; j <= i; ++j) acc += (scores[j] * inv) * V[j * D + d];
            O[i * D + d] = acc;
        }
    }
}
'''


def _flash_harness(N: int, D: int, seed_hex: str) -> str:
    return rf'''#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>
#include "attn.hpp"

static void ref_attn(const float* Q, const float* K, const float* V, double* O, int N, int D) {{
    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    const int half = D / 2;
    std::vector<double> Qr(N * D), Kr(N * D);
    for (int i = 0; i < N; ++i) {{
        for (int k = 0; k < half; ++k) {{
            double freq = std::pow(10000.0, -2.0 * k / double(D));
            double c = std::cos(i * freq), s = std::sin(i * freq);
            double q0 = Q[i * D + 2 * k], q1 = Q[i * D + 2 * k + 1];
            double k0 = K[i * D + 2 * k], k1 = K[i * D + 2 * k + 1];
            Qr[i * D + 2 * k] = q0 * c - q1 * s; Qr[i * D + 2 * k + 1] = q0 * s + q1 * c;
            Kr[i * D + 2 * k] = k0 * c - k1 * s; Kr[i * D + 2 * k + 1] = k0 * s + k1 * c;
        }}
    }}
    std::vector<double> scores(N);
    for (int i = 0; i < N; ++i) {{
        double mx = -1e300;
        for (int j = 0; j <= i; ++j) {{
            double s = 0.0;
            for (int d = 0; d < D; ++d) s += Qr[i * D + d] * Kr[j * D + d];
            s *= scale;
            scores[j] = s;
            if (s > mx) mx = s;
        }}
        double se = 0.0;
        for (int j = 0; j <= i; ++j) {{ scores[j] = std::exp(scores[j] - mx); se += scores[j]; }}
        double inv = 1.0 / se;
        for (int d = 0; d < D; ++d) {{
            double acc = 0.0;
            for (int j = 0; j <= i; ++j) acc += (scores[j] * inv) * double(V[j * D + d]);
            O[i * D + d] = acc;
        }}
    }}
}}

__attribute__((noinline))
static void baseline_attn(const float* Q, const float* K, const float* V, float* O, int N, int D) {{
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int half = D / 2;
    std::vector<float> Qr(N * D), Kr(N * D), scores(N);
    for (int k = 0; k < half; ++k) {{
        float freq = std::pow(10000.0f, -2.0f * k / static_cast<float>(D));
        float dc = std::cos(freq), ds = std::sin(freq);
        float c = 1.0f, s = 0.0f;
        for (int i = 0; i < N; ++i) {{
            float q0 = Q[i * D + 2 * k], q1 = Q[i * D + 2 * k + 1];
            float k0 = K[i * D + 2 * k], k1 = K[i * D + 2 * k + 1];
            Qr[i * D + 2 * k] = q0 * c - q1 * s; Qr[i * D + 2 * k + 1] = q0 * s + q1 * c;
            Kr[i * D + 2 * k] = k0 * c - k1 * s; Kr[i * D + 2 * k + 1] = k0 * s + k1 * c;
            float nc = c * dc - s * ds;
            float ns = s * dc + c * ds;
            c = nc; s = ns;
        }}
    }}
    for (int i = 0; i < N; ++i) {{
        float mx = -1e30f;
        for (int j = 0; j <= i; ++j) {{
            float s = 0.0f;
            for (int d = 0; d < D; ++d) s += Qr[i * D + d] * Kr[j * D + d];
            s *= scale;
            scores[j] = s;
            if (s > mx) mx = s;
        }}
        float se = 0.0f;
        for (int j = 0; j <= i; ++j) {{ scores[j] = std::exp(scores[j] - mx); se += scores[j]; }}
        float inv = 1.0f / se;
        for (int d = 0; d < D; ++d) {{
            float acc = 0.0f;
            for (int j = 0; j <= i; ++j) acc += (scores[j] * inv) * V[j * D + d];
            O[i * D + d] = acc;
        }}
    }}
}}

__attribute__((noinline))
static void call_cand_attn(const float* Q, const float* K, const float* V, float* O, int N, int D) {{
    causal_flash_attention(Q, K, V, O, N, D);
}}

int main() {{
    volatile int vN = {N}, vD = {D};
    const int N = vN, D = vD;
    std::vector<float> Q(N * D), K(N * D), V(N * D), O(N * D), Ob(N * D);
    uint64_t st = {seed_hex};
    auto nxt = [&]() -> float {{
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        return (float(st & 0xFFFF) / 32768.0f) - 1.0f;
    }};
    for (int i = 0; i < N * D; ++i) {{ Q[i] = nxt(); K[i] = nxt(); V[i] = nxt(); }}
    std::vector<double> Oref(N * D);
    ref_attn(Q.data(), K.data(), V.data(), Oref.data(), N, D);

    call_cand_attn(Q.data(), K.data(), V.data(), O.data(), N, D);
    double max_err = 0.0;
    for (int i = 0; i < N * D; ++i) {{
        double e = std::fabs(double(O[i]) - Oref[i]);
        if (e > max_err) max_err = e;
    }}
    bool acc_ok = std::isfinite(max_err) && max_err < 1e-3;
    double speedup = 0.0;
    double score = 0.0;
    if (acc_ok) {{
        baseline_attn(Q.data(), K.data(), V.data(), Ob.data(), N, D);
        call_cand_attn(Q.data(), K.data(), V.data(), O.data(), N, D);
        std::vector<double> b_times, c_times;
        volatile float sink = 0.0f;
        for (int r = 0; r < 5; ++r) {{
            if (r % 2 == 0) {{
                auto t0 = std::chrono::steady_clock::now();
                baseline_attn(Q.data(), K.data(), V.data(), Ob.data(), N, D);
                auto t1 = std::chrono::steady_clock::now();
                call_cand_attn(Q.data(), K.data(), V.data(), O.data(), N, D);
                auto t2 = std::chrono::steady_clock::now();
                b_times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                c_times.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
            }} else {{
                auto t0 = std::chrono::steady_clock::now();
                call_cand_attn(Q.data(), K.data(), V.data(), O.data(), N, D);
                auto t1 = std::chrono::steady_clock::now();
                baseline_attn(Q.data(), K.data(), V.data(), Ob.data(), N, D);
                auto t2 = std::chrono::steady_clock::now();
                c_times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                b_times.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
            }}
            sink += O[r] + Ob[r];
        }}
        (void)sink;
        std::sort(b_times.begin(), b_times.end());
        std::sort(c_times.begin(), c_times.end());
        speedup = b_times[2] / std::max(1e-6, c_times[2]);
        if (speedup > 1.25) {{
            score = 100.0 * (1.0 - std::pow(speedup / 1.25, -0.42));
        }}
    }}
    bool ok = acc_ok && score > 0.0;
    std::cout << std::fixed << std::setprecision(4)
              << "{{\"ok\":" << (ok ? "true" : "false")
              << ",\"score\":" << score
              << ",\"passed\":" << (ok ? 2 : int(acc_ok))
              << ",\"total\":2"
              << ",\"max_err\":" << max_err
              << ",\"speedup\":" << speedup
              << ",\"metric_name\":\"speedup_x\",\"metric_value\":" << speedup << "}}\n";
    return 0;
}}
'''


def _make_opt_flash_attn(r, b, cal=False):
    N = (256 if b == 0 else 320) if cal else (288 if b == 0 else 352)
    vis_N = 176 if cal else 192
    seed_h = ("0x91a2b3c4d5e6f701ULL" if b == 0 else "0x91a2b3c4d5e6f702ULL") if cal else ("0x123456789abcdef1ULL" if b == 0 else "0x123456789abcdef2ULL")
    vis_seed = "0x5555aaaa11112222ULL" if cal else "0x1111222233334444ULL"
    tag = ("cal-" if cal else "") + f"N={N}"
    prompt = (
        f"Continuous Optimization [0–100 pts] — C++20 Causal RoPE FlashAttention (`attn.hpp`, {tag}, D=64):\n"
        "Optimize `causal_flash_attention(Q, K, V, O, N, D)` in `attn.hpp`.\n"
        "- **Hard correctness gate:** Match FP64 causal RoPE attention within `max_abs_err < 1e-3` (otherwise `0.0` pts).\n"
        "- **Continuous Score (0–100 pts):** `100 * (1 - (speedup / 1.25)^(-0.42))` measured symmetric ABBA median at `-O2` against a clean recurrence-RoPE pre-allocated baseline (`5x=44`, `10x=58`, `20x=69`, `40x=77`, `100x=84` pts).\n"
        "- Techniques that push score highest: `__attribute__((target(\"avx2,fma\")))` SIMD/FMA 4x-unrolled Q×K^T tiling, fast polynomial `expf`, AVX2 row-major `V` accumulation, zero per-row heap allocations, recurrence RoPE.\n"
        "Use `list_files`, `read_file`, `write_file`, `run_check` (shows live score & speedup), and `submit` (max 5 turns)."
    )
    spec = {
        "lang": "cpp",
        "scoring": "points",
        "solution_file": "attn.hpp",
        "files": {"attn.hpp": ("// [cal]\n" if cal else "") + _FLASH_STARTER},
        "editable": ["attn.hpp"],
        "visible_harness": _flash_harness(vis_N, 64, vis_seed),
        "hidden_harness": _flash_harness(N, 64, seed_h),
        "visible_tests": 2,
        "total_tests": 2,
        "asan": False,
        "max_agent_turns": 5,
    }
    return dict(kind="agent_repo", prompt=prompt, gold=None, spec=spec)


@_reg("extreme", "opt_flash_attn_cpp", "cpp_systems", "llm_kernels", "cpp")
def opt_flash_attn_cpp(r, b, d):
    return _make_opt_flash_attn(r, b, cal=False)


@_reg("extreme_cal", "cal_opt_flash_attn_cpp", "cpp_systems", "llm_kernels", "cpp")
def cal_opt_flash_attn_cpp(r, b, d):
    return _make_opt_flash_attn(r, b, cal=True)


# =====================================================================
# 2. C++20 Fused GQA & Group-32 INT4 SwiGLU GEMV (`llm_kernels`, 0..100 pts)
# =====================================================================

_GQA_STARTER = r'''#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

// Fused Sliding-Window (W) + Attention-Sink (sink) + Softcap GQA Attention:
//   Q[Hq, S, D], K[Hkv, S, D], V[Hkv, S, D], Out[Hq, S, D] (row-major, Hq % Hkv == 0, D = 64)
//   Query i attends to key j iff (j <= i) && (j < sink || j > i - W) (union without double-counting).
//   score(i, j) = softcap * tanhf((dot(Q[h,i], K[kvh,j]) / sqrt(D)) / softcap).
//
// Starter baseline -> 0.0 pts. Continuous score: 100 * (1 - speedup^(-0.50)) if max_err < 1e-3.
inline void gqa_sink_window_fwd(
    const float* Q, const float* K, const float* V, float* Out,
    int Hq, int Hkv, int S, int D, int W, int sink, float softcap)
{
    const int grp = Hq / Hkv;
    const float inv_sd = 1.0f / std::sqrt(static_cast<float>(D));
    const float inv_cap = 1.0f / softcap;
    for (int h = 0; h < Hq; ++h) {
        const int kvh = h / grp;
        for (int i = 0; i < S; ++i) {
            const int w0 = std::max(0, i - W + 1);
            const int s_end = std::min(sink, w0);
            std::vector<int> js;
            for (int j = 0; j < s_end; ++j) js.push_back(j);
            for (int j = w0; j <= i; ++j) js.push_back(j);
            std::vector<float> sc(js.size());
            float mx = -1e30f;
            for (size_t u = 0; u < js.size(); ++u) {
                int j = js[u];
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += Q[(h * S + i) * D + d] * K[(kvh * S + j) * D + d];
                float v = softcap * std::tanh(dot * inv_sd * inv_cap);
                sc[u] = v;
                if (v > mx) mx = v;
            }
            float se = 0.0f;
            for (size_t u = 0; u < js.size(); ++u) { sc[u] = std::exp(sc[u] - mx); se += sc[u]; }
            float inv = 1.0f / se;
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (size_t u = 0; u < js.size(); ++u) acc += (sc[u] * inv) * V[(kvh * S + js[u]) * D + d];
                Out[(h * S + i) * D + d] = acc;
            }
        }
    }
}
'''


def _gqa_harness(Hq: int, Hkv: int, S: int, D: int, W: int, sink: int, seed_hex: str) -> str:
    return rf'''#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>
#include "kernel.hpp"

__attribute__((noinline))
static void baseline_gqa(
    const float* Q, const float* K, const float* V, float* Out,
    int Hq, int Hkv, int S, int D, int W, int sink, float softcap)
{{
    const int grp = Hq / Hkv;
    const float inv_sd = 1.0f / std::sqrt(static_cast<float>(D));
    const float inv_cap = 1.0f / softcap;
    for (int h = 0; h < Hq; ++h) {{
        const int kvh = h / grp;
        for (int i = 0; i < S; ++i) {{
            const int w0 = std::max(0, i - W + 1);
            const int s_end = std::min(sink, w0);
            std::vector<int> js;
            for (int j = 0; j < s_end; ++j) js.push_back(j);
            for (int j = w0; j <= i; ++j) js.push_back(j);
            std::vector<float> sc(js.size());
            float mx = -1e30f;
            for (size_t u = 0; u < js.size(); ++u) {{
                int j = js[u];
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += Q[(h * S + i) * D + d] * K[(kvh * S + j) * D + d];
                float v = softcap * std::tanh(dot * inv_sd * inv_cap);
                sc[u] = v;
                if (v > mx) mx = v;
            }}
            float se = 0.0f;
            for (size_t u = 0; u < js.size(); ++u) {{ sc[u] = std::exp(sc[u] - mx); se += sc[u]; }}
            float inv = 1.0f / se;
            for (int d = 0; d < D; ++d) {{
                float acc = 0.0f;
                for (size_t u = 0; u < js.size(); ++u) acc += (sc[u] * inv) * V[(kvh * S + js[u]) * D + d];
                Out[(h * S + i) * D + d] = acc;
            }}
        }}
    }}
}}

__attribute__((noinline))
static void call_cand_gqa(
    const float* Q, const float* K, const float* V, float* Out,
    int Hq, int Hkv, int S, int D, int W, int sink, float softcap)
{{
    gqa_sink_window_fwd(Q, K, V, Out, Hq, Hkv, S, D, W, sink, softcap);
}}

int main() {{
    volatile int vHq = {Hq}, vHkv = {Hkv}, vS = {S}, vD = {D}, vW = {W}, vSink = {sink};
    const int Hq = vHq, Hkv = vHkv, S = vS, D = vD, W = vW, sink = vSink;
    const float softcap = 30.0f;
    std::vector<float> Q(Hq * S * D), K(Hkv * S * D), V(Hkv * S * D), O(Hq * S * D), Oref(Hq * S * D);
    uint64_t st = {seed_hex};
    auto nxt = [&]() -> float {{
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        return (float(st & 0xFFFF) / 32768.0f) - 1.0f;
    }};
    for (auto& x : Q) x = nxt();
    for (auto& x : K) x = nxt();
    for (auto& x : V) x = nxt();

    baseline_gqa(Q.data(), K.data(), V.data(), Oref.data(), Hq, Hkv, S, D, W, sink, softcap);
    call_cand_gqa(Q.data(), K.data(), V.data(), O.data(), Hq, Hkv, S, D, W, sink, softcap);
    double max_err = 0.0;
    for (size_t i = 0; i < O.size(); ++i) {{
        double e = std::fabs(double(O[i]) - double(Oref[i]));
        if (e > max_err) max_err = e;
    }}
    bool acc_ok = std::isfinite(max_err) && max_err < 1e-3;
    double speedup = 0.0, score = 0.0;
    if (acc_ok) {{
        std::vector<double> b_times, c_times;
        volatile float vs = 0.0f;
        for (int r = 0; r < 5; ++r) {{
            if (r % 2 == 0) {{
                auto t0 = std::chrono::steady_clock::now();
                baseline_gqa(Q.data(), K.data(), V.data(), Oref.data(), Hq, Hkv, S, D, W, sink, softcap);
                auto t1 = std::chrono::steady_clock::now();
                call_cand_gqa(Q.data(), K.data(), V.data(), O.data(), Hq, Hkv, S, D, W, sink, softcap);
                auto t2 = std::chrono::steady_clock::now();
                b_times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                c_times.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
            }} else {{
                auto t0 = std::chrono::steady_clock::now();
                call_cand_gqa(Q.data(), K.data(), V.data(), O.data(), Hq, Hkv, S, D, W, sink, softcap);
                auto t1 = std::chrono::steady_clock::now();
                baseline_gqa(Q.data(), K.data(), V.data(), Oref.data(), Hq, Hkv, S, D, W, sink, softcap);
                auto t2 = std::chrono::steady_clock::now();
                c_times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                b_times.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
            }}
            vs += O[r] + Oref[r];
        }}
        (void)vs;
        std::sort(b_times.begin(), b_times.end());
        std::sort(c_times.begin(), c_times.end());
        speedup = b_times[2] / std::max(1e-6, c_times[2]);
        if (speedup > 1.25) score = 100.0 * (1.0 - std::pow(speedup / 1.25, -0.50));
    }}
    bool ok = acc_ok && score > 0.0;
    std::cout << std::fixed << std::setprecision(4)
              << "{{\"ok\":" << (ok ? "true" : "false")
              << ",\"score\":" << score
              << ",\"passed\":" << (ok ? 2 : int(acc_ok))
              << ",\"total\":2"
              << ",\"max_err\":" << max_err
              << ",\"speedup\":" << speedup
              << ",\"metric_name\":\"speedup_x\",\"metric_value\":" << speedup << "}}\n";
    return 0;
}}
'''


_INT4_SWIGLU_STARTER = r'''#pragma once
#include <cmath>
#include <cstdint>

// Fused Group-32 INT4 Dual-Matrix SwiGLU-FFN:
//   X: [B, K] float activations (K divisible by 32)
//   Wg_q, Wu_q: [N, K/2] uint8 packed signed-offset INT4 weights:
//     for column k, byte = W_q[n * (K/2) + (k >> 1)], nib = (k & 1) ? (byte >> 4) : (byte & 0xF),
//     dequantized weight = (int(nib) - 8) * scales[n * (K/32) + (k >> 5)].
//   Out[b, n] = silu(dot(X[b], Wg[n])) * dot(X[b], Wu[n]), where silu(z) = z / (1 + exp(-z)).
//
// Starter baseline -> 0.0 pts. Continuous score: 100 * (1 - speedup^(-0.45)) if max_err < 1e-3.
inline void int4_swiglu_fwd(
    const float* X, const uint8_t* Wg_q, const float* Sg,
    const uint8_t* Wu_q, const float* Su, float* Out, int B, int N, int K)
{
    const int halfK = K / 2;
    const int groups = K / 32;
    for (int b = 0; b < B; ++b) {
        const float* xb = X + b * K;
        for (int n = 0; n < N; ++n) {
            const uint8_t* wg = Wg_q + n * halfK;
            const float* sg = Sg + n * groups;
            const uint8_t* wu = Wu_q + n * halfK;
            const float* su = Su + n * groups;
            float g_acc = 0.0f, u_acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                int gp = k >> 5;
                uint8_t bg = wg[k >> 1], bu = wu[k >> 1];
                int ng = (k & 1) ? (bg >> 4) : (bg & 0xF);
                int nu = (k & 1) ? (bu >> 4) : (bu & 0xF);
                g_acc += xb[k] * (static_cast<float>(ng - 8) * sg[gp]);
                u_acc += xb[k] * (static_cast<float>(nu - 8) * su[gp]);
            }
            float silu_g = g_acc / (1.0f + std::exp(-g_acc));
            Out[b * N + n] = silu_g * u_acc;
        }
    }
}
'''


def _int4_swiglu_harness(B: int, N: int, K: int, seed_hex: str) -> str:
    return rf'''#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>
#include "kernel.hpp"

__attribute__((noinline))
static void baseline_int4_swiglu(
    const float* X, const uint8_t* Wg_q, const float* Sg,
    const uint8_t* Wu_q, const float* Su, float* Out, int B, int N, int K)
{{
    const int halfK = K / 2;
    const int groups = K / 32;
    for (int b = 0; b < B; ++b) {{
        const float* xb = X + b * K;
        for (int n = 0; n < N; ++n) {{
            const uint8_t* wg = Wg_q + n * halfK;
            const float* sg = Sg + n * groups;
            const uint8_t* wu = Wu_q + n * halfK;
            const float* su = Su + n * groups;
            float g_acc = 0.0f, u_acc = 0.0f;
            for (int k = 0; k < K; ++k) {{
                int gp = k >> 5;
                uint8_t bg = wg[k >> 1], bu = wu[k >> 1];
                int ng = (k & 1) ? (bg >> 4) : (bg & 0xF);
                int nu = (k & 1) ? (bu >> 4) : (bu & 0xF);
                g_acc += xb[k] * (static_cast<float>(ng - 8) * sg[gp]);
                u_acc += xb[k] * (static_cast<float>(nu - 8) * su[gp]);
            }}
            float silu_g = g_acc / (1.0f + std::exp(-g_acc));
            Out[b * N + n] = silu_g * u_acc;
        }}
    }}
}}

__attribute__((noinline))
static void call_cand_int4(
    const float* X, const uint8_t* Wg_q, const float* Sg,
    const uint8_t* Wu_q, const float* Su, float* Out, int B, int N, int K)
{{
    int4_swiglu_fwd(X, Wg_q, Sg, Wu_q, Su, Out, B, N, K);
}}

int main() {{
    volatile int vB = {B}, vN = {N}, vK = {K};
    const int B = vB, N = vN, K = vK;
    const int halfK = K / 2, groups = K / 32;
    std::vector<float> X(B * K), Sg(N * groups), Su(N * groups), Out(B * N), Oref(B * N);
    std::vector<uint8_t> Wg(N * halfK), Wu(N * halfK);
    uint64_t st = {seed_hex};
    auto nxt_u = [&]() -> uint64_t {{
        st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st;
    }};
    for (auto& x : X) x = (float(nxt_u() & 0xFFFF) / 32768.0f - 1.0f) * 0.25f;
    for (auto& s : Sg) s = 0.01f + (float(nxt_u() & 0xFFF) / 4096.0f) * 0.04f;
    for (auto& s : Su) s = 0.01f + (float(nxt_u() & 0xFFF) / 4096.0f) * 0.04f;
    for (auto& w : Wg) w = static_cast<uint8_t>(nxt_u() & 0xFF);
    for (auto& w : Wu) w = static_cast<uint8_t>(nxt_u() & 0xFF);

    baseline_int4_swiglu(X.data(), Wg.data(), Sg.data(), Wu.data(), Su.data(), Oref.data(), B, N, K);
    call_cand_int4(X.data(), Wg.data(), Sg.data(), Wu.data(), Su.data(), Out.data(), B, N, K);
    double max_err = 0.0;
    for (size_t i = 0; i < Out.size(); ++i) {{
        double e = std::fabs(double(Out[i]) - double(Oref[i]));
        if (e > max_err) max_err = e;
    }}
    bool acc_ok = std::isfinite(max_err) && max_err < 1e-3;
    double speedup = 0.0, score = 0.0;
    if (acc_ok) {{
        std::vector<double> b_times, c_times;
        volatile float vs = 0.0f;
        for (int r = 0; r < 5; ++r) {{
            if (r % 2 == 0) {{
                auto t0 = std::chrono::steady_clock::now();
                baseline_int4_swiglu(X.data(), Wg.data(), Sg.data(), Wu.data(), Su.data(), Oref.data(), B, N, K);
                auto t1 = std::chrono::steady_clock::now();
                call_cand_int4(X.data(), Wg.data(), Sg.data(), Wu.data(), Su.data(), Out.data(), B, N, K);
                auto t2 = std::chrono::steady_clock::now();
                b_times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                c_times.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
            }} else {{
                auto t0 = std::chrono::steady_clock::now();
                call_cand_int4(X.data(), Wg.data(), Sg.data(), Wu.data(), Su.data(), Out.data(), B, N, K);
                auto t1 = std::chrono::steady_clock::now();
                baseline_int4_swiglu(X.data(), Wg.data(), Sg.data(), Wu.data(), Su.data(), Oref.data(), B, N, K);
                auto t2 = std::chrono::steady_clock::now();
                c_times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                b_times.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
            }}
            vs += Out[r] + Oref[r];
        }}
        (void)vs;
        std::sort(b_times.begin(), b_times.end());
        std::sort(c_times.begin(), c_times.end());
        speedup = b_times[2] / std::max(1e-6, c_times[2]);
        if (speedup > 1.25) score = 100.0 * (1.0 - std::pow(speedup / 1.25, -0.45));
    }}
    bool ok = acc_ok && score > 0.0;
    std::cout << std::fixed << std::setprecision(4)
              << "{{\"ok\":" << (ok ? "true" : "false")
              << ",\"score\":" << score
              << ",\"passed\":" << (ok ? 2 : int(acc_ok))
              << ",\"total\":2"
              << ",\"max_err\":" << max_err
              << ",\"speedup\":" << speedup
              << ",\"metric_name\":\"speedup_x\",\"metric_value\":" << speedup << "}}\n";
    return 0;
}}
'''


def _make_opt_int4_gemv(r, b, cal=False):
    tag = ("cal-" if cal else "") + ("gqa-sink" if b == 0 else "int4-swiglu")
    if b == 0:
        S = 224 if cal else 256
        prompt = (
            f"Continuous Optimization [0–100 pts] — C++20 Fused Sliding-Window + Sink GQA (`kernel.hpp`, {tag}):\n"
            "Optimize `gqa_sink_window_fwd` in `kernel.hpp`.\n"
            "- **Hard gate:** `max_abs_err < 1e-3` (else `0.0` pts).\n"
            "- **Continuous Score (0–100 pts):** `100 * (1 - speedup^(-0.50))` at `-O2` (use `__attribute__((target(\"avx2,fma\")))`, fast tanh/exp, zero heap allocs, shared KV head reuse across Q heads).\n"
            "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` (max 5 turns)."
        )
        spec = {
            "lang": "cpp", "scoring": "points", "solution_file": "kernel.hpp",
            "files": {"kernel.hpp": ("// [cal]\n" if cal else "") + _GQA_STARTER},
            "editable": ["kernel.hpp"],
            "visible_harness": _gqa_harness(4, 2, 128 if cal else 144, 64, 64, 4, "0xaa11bb22ULL" if cal else "0x11aa22bbULL"),
            "hidden_harness": _gqa_harness(8, 2, S, 64, 96, 4, "0xcc33dd44ULL" if cal else "0x33cc44ddULL"),
            "visible_tests": 2, "total_tests": 2, "asan": False, "max_agent_turns": 5,
        }
    else:
        B = 12 if cal else 16
        N = 320 if cal else 384
        K = 768
        prompt = (
            f"Continuous Optimization [0–100 pts] — C++20 Group-32 INT4 Dual-Matrix SwiGLU (`kernel.hpp`, {tag}, B={B}, N={N}, K={K}):\n"
            "Optimize `int4_swiglu_fwd` in `kernel.hpp`.\n"
            "- **Hard gate:** `max_abs_err < 1e-3` (else `0.0` pts).\n"
            "- **Continuous Score (0–100 pts):** `100 * (1 - speedup^(-0.45))` at `-O2` (use `__attribute__((target(\"avx2,fma\")))`, vectorized nibble unpack, 4-row/4-col register blocking across `B` so weights are decoded once per batch!).\n"
            "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` (max 5 turns)."
        )
        spec = {
            "lang": "cpp", "scoring": "points", "solution_file": "kernel.hpp",
            "files": {"kernel.hpp": ("// [cal]\n" if cal else "") + _INT4_SWIGLU_STARTER},
            "editable": ["kernel.hpp"],
            "visible_harness": _int4_swiglu_harness(8, 192 if cal else 224, 512, "0x77118822ULL" if cal else "0x11772288ULL"),
            "hidden_harness": _int4_swiglu_harness(B, N, K, "0x9933aa44ULL" if cal else "0x339944aaULL"),
            "visible_tests": 2, "total_tests": 2, "asan": False, "max_agent_turns": 5,
        }
    return dict(kind="agent_repo", prompt=prompt, gold=None, spec=spec)


@_reg("extreme", "opt_int4_gemv_cpp", "cpp_systems", "llm_kernels", "cpp")
def opt_int4_gemv_cpp(r, b, d):
    return _make_opt_int4_gemv(r, b, cal=False)


@_reg("extreme_cal", "cal_opt_int4_gemv_cpp", "cpp_systems", "llm_kernels", "cpp")
def cal_opt_int4_gemv_cpp(r, b, d):
    return _make_opt_int4_gemv(r, b, cal=True)


# =====================================================================
# 3. Low-Bit Outlier-Aware LLM Weight Quantizer (`ml_opt`, Python, 100% HW-independent!)
# =====================================================================

_QUANT_STARTER = r'''"""Starter per-row 2-bit symmetric RTN quantizer (scores 0.0 pts baseline)."""
import struct

def quantize(W, X, max_bytes: int) -> bytes:
    """Compress R x C float matrix W into <= max_bytes bytes using calibration activations X (M x C).
    Must be reconstructible by `dequantize(blob)` WITHOUT access to W or X. Pure Python stdlib (no zlib)."""
    R, C = len(W), len(W[0])
    meta = bytearray(struct.pack("<HH", R, C))
    acc = 0
    shift = 0
    for row in W:
        rmax = max(abs(v) for v in row)
        sc = rmax / 1.5 if rmax > 0 else 1.0
        meta.extend(struct.pack("<e", sc))
        (sc_f,) = struct.unpack("<e", meta[-2:])
        inv = 1.0 / sc_f if sc_f > 1e-12 else 0.0
        for v in row:
            q = int(round(v * inv + 1.5))
            q = 0 if q < 0 else (3 if q > 3 else q)
            acc |= (q << shift)
            shift += 2
    nbytes = (shift + 7) // 8
    return bytes(meta) + acc.to_bytes(nbytes, "little")

def dequantize(blob: bytes):
    R, C = struct.unpack_from("<HH", blob, 0)
    scales = [struct.unpack_from("<e", blob, 4 + 2 * i)[0] for i in range(R)]
    acc = int.from_bytes(blob[4 + 2 * R:], "little")
    out = []
    for i in range(R):
        sc = scales[i]
        row = []
        for _ in range(C):
            row.append(((acc & 3) - 1.5) * sc)
            acc >>= 2
        out.append(row)
    return out
'''


def _quant_harness(seed: int, R: int, C: int, M: int, max_bytes: int, heavy: bool) -> str:
    return f"""import json, math, random, struct, time
import quantizer

rng = random.Random({seed})
R, C, M = {R}, {C}, {M}
# Hard realistic transformer projection:
# 12 power-law activation-outlier channels + 6 correlated latent activation factors (non-diagonal Hessian X^T X!)
out_order = rng.sample(range(C), 12)
col_std = [rng.uniform(0.4, 0.9) for _ in range(C)]
for rank_i, j in enumerate(out_order):
    col_std[j] = 14.0 / (1.0 + 0.35 * rank_i)
factors = [[rng.gauss(0.0, 0.55) for _ in range(C)] for _ in range(6)]
X = []
for _ in range(M):
    z = [rng.gauss(0.0, 1.0) for _ in range(6)]
    row = [col_std[j] * (rng.gauss(0.0, 0.72) + sum(z[k] * factors[k][j] for k in range(6))) for j in range(C)]
    X.append(row)
# Full-rank weights (NO cheap low-rank SVD shortcut!) with heavy row-scale spread & Student-t tails in v1
row_scales = [rng.uniform(0.15, 2.8) for _ in range(R)]
if {str(heavy)}:
    W = [[row_scales[i] * (rng.gauss(0.0, 0.65) / (0.45 + abs(rng.gauss(0.0, 0.55))))
          for j in range(C)] for i in range(R)]
else:
    W = [[row_scales[i] * rng.gauss(0.0, 0.70) for j in range(C)] for i in range(R)]
for _ in range(36):
    W[rng.randrange(R)][rng.randrange(C)] *= rng.uniform(3.5, 6.5)

def matmul_err_sqnr(W_hat):
    sig = 0.0
    err = 0.0
    for x in X:
        for i in range(R):
            wi = W[i]
            wh = W_hat[i]
            yt = 0.0
            de = 0.0
            for j in range(C):
                xj = x[j]
                yt += xj * wi[j]
                de += xj * (wi[j] - wh[j])
            sig += yt * yt
            err += de * de
    return 10.0 * math.log10(max(1e-18, sig) / max(1e-18, err))

# Strong deterministic baseline: Per-row 2-bit symmetric RTN (matches starter exactly -> 0.0 pts!)
W_base = []
for row in W:
    rmax = max(abs(v) for v in row)
    sc = struct.unpack("<e", struct.pack("<e", rmax / 1.5 if rmax > 0 else 1.0))[0]
    inv = 1.0 / sc if sc > 1e-12 else 0.0
    W_base.append([(max(0, min(3, int(round(v * inv + 1.5)))) - 1.5) * sc for v in row])
sqnr_base = matmul_err_sqnr(W_base)

t0 = time.monotonic()
blob = quantizer.quantize([row[:] for row in W], [row[:] for row in X], {max_bytes})
W_hat = quantizer.dequantize(bytes(blob)) if isinstance(blob, (bytes, bytearray)) else None
dt = time.monotonic() - t0

valid = (
    isinstance(blob, (bytes, bytearray))
    and len(blob) <= {max_bytes}
    and isinstance(W_hat, list) and len(W_hat) == R
    and all(isinstance(row, list) and len(row) == C and all(isinstance(v, (int, float)) and math.isfinite(v) for v in row) for row in W_hat)
    and dt <= 2.5
)
if not valid:
    err_msg = f"invalid_or_overbudget: bytes={{len(blob) if isinstance(blob, (bytes, bytearray)) else -1}}/{max_bytes}, sec={{round(dt,3)}}"
    print(json.dumps({{"ok": False, "score": 0.0, "passed": 0, "total": 2, "error": err_msg}}))
else:
    sqnr = matmul_err_sqnr(W_hat)
    gain = max(0.0, sqnr - sqnr_base)
    score = round(100.0 * (1.0 - math.exp(-gain / 14.0)), 2) if gain > 0.05 else 0.0
    ok = score > 0.0
    print(json.dumps({{
        "ok": ok, "score": score, "passed": 2 if ok else 1, "total": 2,
        "sqnr_db": round(sqnr, 3), "base_sqnr_db": round(sqnr_base, 3),
        "bytes": len(blob), "max_bytes": {max_bytes}, "sec": round(dt, 3),
        "metric_name": "sqnr_db", "metric_value": round(sqnr, 3),
    }}))
"""


def _make_opt_quantizer(r, b, cal=False):
    bpw = 2.875 if b == 0 else 2.375
    R, C, M = 64, 64, 32
    max_bytes = 1472 if b == 0 else 1216  # 2.875 bpw / 2.375 bpw incl. ALL headers, scales & codebooks!
    vis_seed = (1520 if cal else 1510) + b
    hid_seed = (1620 if cal else 1610) + b
    tag = ("cal-" if cal else "") + f"{bpw:.3f}bpw"
    prompt = (
        f"Continuous Optimization [0–100 pts] — Ultra-Low-Bit Outlier-Aware LLM Weight Quantizer (`quantizer.py`, {tag}, 100% HW-independent):\n"
        f"Implement `quantize(W, X, max_bytes) -> bytes` and `dequantize(blob) -> list[list[float]]` in `quantizer.py` (pure Python stdlib, `zlib` forbidden).\n"
        f"- `W` is a full-rank `{R}×{C}` transformer weight matrix (heavy-tailed with spikes in v1) and `X` is a `{M}×{C}` correlated calibration matrix with 12 power-law activation-outlier input channels.\n"
        f"- **Hard gate:** `len(blob) <= {max_bytes}` bytes (`<= {max_bytes * 8 / (R * C):.3f}` bits/weight INCLUDING all headers/scales/codebooks!), exact `{R}×{C}` finite output from `dequantize(blob)` alone, runtime `<= 2.5s`.\n"
        "- **Continuous Score (0–100 pts):** `100 * (1 - exp(-max(0, SQNR - SQNR_base) / 14))` above the **per-row 2-bit symmetric RTN** starter (`0.0` pts).\n"
        "- High-scoring ideas: GPTQ/OBQ Hessian error diffusion (`H = X^T X + λI`), Walsh-Hadamard incoherent rotation, mixed-precision outlier-channel bit allocation, AWQ channel scaling + clipping, non-uniform Lloyd-Max / vector codebooks.\n"
        "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` (max 5 turns)."
    )
    spec = {
        "lang": "python", "mode": "ml_eval", "scoring": "points",
        "solution_file": "quantizer.py",
        "files": {"quantizer.py": ("# [cal]\n" if cal else "") + _QUANT_STARTER},
        "editable": ["quantizer.py"],
        "forbidden_modules": ("zlib", "gzip", "bz2", "lzma"),
        "visible_harness": _quant_harness(vis_seed, R, C, M, max_bytes, heavy=(b == 1)),
        "hidden_harness": _quant_harness(hid_seed, R, C, M, max_bytes, heavy=(b == 1)),
        "visible_tests": 2, "total_tests": 2, "max_agent_turns": 5,
    }
    return dict(kind="agent_repo", prompt=prompt, gold=None, spec=spec)


@_reg("extreme", "opt_llm_quantizer", "python_backend", "ml_opt", "python")
def opt_llm_quantizer(r, b, d):
    return _make_opt_quantizer(r, b, cal=False)


@_reg("extreme_cal", "cal_opt_llm_quantizer", "python_backend", "ml_opt", "python")
def cal_opt_llm_quantizer(r, b, d):
    return _make_opt_quantizer(r, b, cal=True)


# =====================================================================
# 4. Scientific ML Discovery (`ml_opt`, Python, 100% HW-independent!)
# =====================================================================

_SCI_ML_STARTER_V0 = r'''"""Starter mean regressor (scores 0.0 pts)."""
def fit_and_predict(X_train, y_train, X_test):
    m = sum(y_train) / max(1, len(y_train))
    return [m] * len(X_test)
'''

_SCI_ML_STARTER_V1 = r'''"""Starter last-value forecaster (scores 0.0 pts)."""
def forecast(y_hist, horizon=30):
    return [float(y_hist[-1])] * horizon
'''


def _sci_ml_harness_v0(seed: int) -> str:
    return f"""import json, math, random, time
import opt

rng = random.Random({seed})
N_tr, N_te, D = 260, 140, 16
idx = rng.sample(range(D), 10)
a, b, c, d, e, f, g, h, p1, p2 = idx
w1 = rng.choice([-1.0, 1.0]) * rng.uniform(2.2, 3.4)
w2 = rng.choice([-1.0, 1.0]) * rng.uniform(2.0, 3.2)
w3 = rng.choice([-1.0, 1.0]) * rng.uniform(1.8, 2.8)
w4 = rng.choice([-1.0, 1.0]) * rng.uniform(1.4, 2.4)
w5 = rng.choice([-1.0, 1.0]) * rng.uniform(1.0, 1.8)
w6 = rng.choice([-1.0, 1.0]) * rng.uniform(1.0, 1.8)
bias = rng.uniform(-1.5, 1.5)

def dgp(x):
    return (bias + w1 * math.sin(2.0 * x[a]) * x[b]
            + w2 * abs(x[c] - x[d])
            + w3 * max(0.0, x[e]) * x[f]
            + w4 * math.cos(2.0 * x[p1]) * math.exp(-0.35 * x[p2] * x[p2])
            + w5 * x[g] + w6 * x[h])

X_tr = [[rng.uniform(-1.8, 1.8) for _ in range(D)] for _ in range(N_tr)]
y_tr = [dgp(x) + rng.gauss(0.0, 0.22) for x in X_tr]
for oi in rng.sample(range(N_tr), int(0.12 * N_tr)):
    y_tr[oi] += rng.choice([-1.0, 1.0]) * rng.uniform(18.0, 45.0)
X_te = [[rng.uniform(-1.8, 1.8) for _ in range(D)] for _ in range(N_te)]
y_te = [dgp(x) for x in X_te]

t0 = time.monotonic()
preds = opt.fit_and_predict([r[:] for r in X_tr], list(y_tr), [r[:] for r in X_te])
dt = time.monotonic() - t0
valid = (isinstance(preds, list) and len(preds) == N_te
         and all(isinstance(p, (int, float)) and math.isfinite(p) for p in preds) and dt <= 2.5)
if not valid:
    print(json.dumps({{"ok": False, "score": 0.0, "passed": 0, "total": 2, "error": "invalid_or_timeout"}}))
else:
    ym = sum(y_te) / N_te
    ss_tot = sum((y - ym) ** 2 for y in y_te)
    ss_res = sum((y - float(p)) ** 2 for y, p in zip(y_te, preds))
    r2 = 1.0 - ss_res / max(1e-12, ss_tot)
    r2_c = max(0.0, min(0.999999, r2))
    score = round(100.0 * (1.0 - (1.0 - r2_c) ** 0.22), 2) if r2 > 0.02 else 0.0
    ok = score > 0.0
    print(json.dumps({{"ok": ok, "score": score, "passed": 2 if ok else 1, "total": 2,
                      "r2": round(r2, 5), "sec": round(dt, 3), "metric_name": "r2", "metric_value": round(r2, 5)}}))
"""


def _sci_ml_harness_v1(seed: int) -> str:
    return f"""import json, math, random, time
import opt

rng = random.Random({seed})
T_hist, H = 200, 36
cp1 = rng.randrange(45, 72)
cp2 = rng.randrange(110, 140)
w_pre = rng.uniform(0.18, 0.30)
amp_pre = rng.uniform(2.0, 4.0)
lvl = rng.uniform(-4.0, 4.0)
slope = rng.choice([-1.0, 1.0]) * rng.uniform(0.03, 0.08)
# Two INCOMMENSURABLE frequencies + 2nd harmonic in final regime!
w1 = rng.uniform(0.28, 0.44)
w2 = rng.uniform(0.62, 0.88)
amp1 = rng.uniform(2.6, 4.4)
phi1 = rng.uniform(0.0, 6.28)
amp2 = rng.uniform(1.4, 2.4)
phi2 = rng.uniform(0.0, 6.28)
amp3 = rng.uniform(0.7, 1.3)
phi3 = rng.uniform(0.0, 6.28)

y_clean = []
for t in range(T_hist + H):
    if t < cp1:
        v = 1.5 + 0.02 * t + amp_pre * math.sin(w_pre * t) + rng.gauss(0.0, 0.14)
    elif t < cp2:
        v = -2.0 - 0.03 * (t - cp1) + 2.8 * math.cos(0.48 * (t - cp1)) + rng.gauss(0.0, 0.14)
    else:
        dt_t = t - cp2
        v = (lvl + slope * dt_t
             + amp1 * math.sin(w1 * dt_t + phi1)
             + amp2 * math.sin(w2 * dt_t + phi2)
             + amp3 * math.cos(2.0 * w1 * dt_t + phi3)
             + rng.gauss(0.0, 0.12))
    y_clean.append(v)

y_hist = list(y_clean[:T_hist])
for si in rng.sample(range(T_hist), 12):
    y_hist[si] += rng.choice([-1.0, 1.0]) * rng.uniform(14.0, 30.0)
y_true = y_clean[T_hist:]

std = math.sqrt(sum((a - sum(y_true) / H) ** 2 for a in y_true) / H)
base_mse = sum((a - y_hist[-1]) ** 2 for a in y_true) / H
nrmse_base = math.sqrt(base_mse) / max(1e-9, std)

t0 = time.monotonic()
preds = opt.forecast(list(y_hist), horizon=H)
dt = time.monotonic() - t0
valid = (isinstance(preds, list) and len(preds) == H
         and all(isinstance(p, (int, float)) and math.isfinite(p) for p in preds) and dt <= 2.5)
if not valid:
    print(json.dumps({{"ok": False, "score": 0.0, "passed": 0, "total": 2, "error": "invalid_or_timeout"}}))
else:
    mse = sum((a - float(b)) ** 2 for a, b in zip(y_true, preds)) / H
    nrmse = math.sqrt(mse) / max(1e-9, std)
    if nrmse >= nrmse_base * 0.98:
        score = 0.0
    else:
        gain = math.log(nrmse_base / max(1e-6, nrmse))
        score = round(100.0 * (1.0 - math.exp(-gain / 2.2)), 2)
    ok = score > 0.0
    print(json.dumps({{"ok": ok, "score": score, "passed": 2 if ok else 1, "total": 2,
                      "nrmse": round(nrmse, 5), "base_nrmse": round(nrmse_base, 4), "sec": round(dt, 3),
                      "metric_name": "nrmse", "metric_value": round(nrmse, 5)}}))
"""


def _make_opt_sci_ml(r, b, cal=False):
    tag = ("cal-" if cal else "") + ("sparse-nonlin" if b == 0 else "regime-harmonic")
    if b == 0:
        prompt = (
            f"Continuous Optimization [0–100 pts] — Unknown Sparse Non-Linear Outlier Regression (`opt.py`, {tag}, pure Python stdlib):\n"
            "Implement `fit_and_predict(X_train, y_train, X_test) -> list[float]` in `opt.py`.\n"
            "- `X_train` is `260×16` (with irrelevant distractor features); `y_train` comes from an unknown sparse non-linear DGP (periodic `sin`/`cos`, Gaussian-damped interaction, `abs`, hinge, linear) corrupted by ~12% heavy outliers.\n"
            "- **Hard gate:** Finite predictions of length `len(X_test)` within `2.5s`.\n"
            "- **Continuous Score (0–100 pts):** `100 * (1 - (1 - max(0, R^2))^0.22)` (`R^2=0.90→40`, `0.98→58`, `0.995→69`, `0.999→78` pts).\n"
            "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` (max 5 turns)."
        )
        spec = {
            "lang": "python", "mode": "ml_eval", "scoring": "points", "solution_file": "opt.py",
            "files": {"opt.py": ("# [cal]\n" if cal else "") + _SCI_ML_STARTER_V0}, "editable": ["opt.py"],
            "visible_harness": _sci_ml_harness_v0(1720 if cal else 1710),
            "hidden_harness": _sci_ml_harness_v0(1721 if cal else 1711),
            "visible_tests": 2, "total_tests": 2, "max_agent_turns": 5,
        }
    else:
        prompt = (
            f"Continuous Optimization [0–100 pts] — Multi-Break Dual-Frequency Harmonic Forecasting (`opt.py`, {tag}, pure Python stdlib):\n"
            "Implement `forecast(y_hist, horizon=36) -> list[float]` in `opt.py`.\n"
            "- `y_hist` (length 200) has TWO unknown structural breaks + ~6% isolated impulse spikes; the latest post-break regime has a linear trend plus TWO incommensurable oscillation frequencies and harmonics.\n"
            "- **Hard gate:** Finite predictions of length `horizon` within `2.5s`.\n"
            "- **Continuous Score (0–100 pts):** `100 * (1 - exp(-ln(NRMSE_base / NRMSE) / 2.2))` (`NRMSE=0.20→57`, `0.08→72`, `0.04→79` pts).\n"
            "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` (max 5 turns)."
        )
        spec = {
            "lang": "python", "mode": "ml_eval", "scoring": "points", "solution_file": "opt.py",
            "files": {"opt.py": ("# [cal]\n" if cal else "") + _SCI_ML_STARTER_V1}, "editable": ["opt.py"],
            "visible_harness": _sci_ml_harness_v1(1820 if cal else 1810),
            "hidden_harness": _sci_ml_harness_v1(1821 if cal else 1811),
            "visible_tests": 2, "total_tests": 2, "max_agent_turns": 5,
        }
    return dict(kind="agent_repo", prompt=prompt, gold=None, spec=spec)


@_reg("extreme", "opt_scientific_ml", "python_backend", "ml_opt", "python")
def opt_scientific_ml(r, b, d):
    return _make_opt_sci_ml(r, b, cal=False)


@_reg("extreme_cal", "cal_opt_scientific_ml", "python_backend", "ml_opt", "python")
def cal_opt_scientific_ml(r, b, d):
    return _make_opt_sci_ml(r, b, cal=True)
