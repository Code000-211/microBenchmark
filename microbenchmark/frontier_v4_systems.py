"""v4.0 Terminal-Bench & DeepRSI Frontier Systems Suite (Artificial Analysis Pillar 2b).

4 families in `extreme` + 4 disjoint families in `extreme_cal` (8 families, 16 tasks):
1. `tb_linux_forensics`  / `cal_tb_linux_forensics`  (agentic_tools, Python `agent_repo`: multi-file log/pipeline forensics)
2. `tb_build_crypt_debug`/ `cal_tb_build_crypt_debug`(agentic_tools, C++20 `agent_repo`: wire framing, endianness & MAC bugs)
3. `ml_flash_attn_cpp`   / `cal_ml_flash_attn_cpp`   (ml_kernels, C++20 `agent_repo`: causal tiled online-softmax FlashAttention)
4. `ml_lora_svd_opt`     / `cal_ml_lora_svd_opt`     (ml_kernels, Python `agent_repo`: Sparse+Low-Rank compression & L-BFGS opt)
"""
import json
import random

from .cases import BANK

DEFAULT_CAP = 131072


def _reg(split, domain, route, category, language=None):
    def wrap(fn):
        def tagged(r, b, d):
            case = fn(r, b, d)
            case.setdefault("category", category)
            case["tier"] = "core"
            case["cap"] = DEFAULT_CAP
            if language is not None:
                case["language"] = language
            return case
        BANK[split][fn.__name__] = (domain, route, tagged)
        return tagged
    return wrap


# =====================================================================
# 1. Terminal-Bench Multi-File Log & Pipeline Forensics (`agent_repo`)
# =====================================================================

_TB_RECON_STARTER = r'''"""Billing ledger reconciliation pipeline (pure Python stdlib: json, datetime)."""
import json

def reconcile(files: dict[str, str]) -> dict:
    total = 0
    count = 0
    for name in sorted(files):
        if not name.startswith("events_") or not name.endswith(".ndjson"):
            continue
        for line in files[name].splitlines():
            row = json.loads(line)
            total += int(row["amount_minor"])
            count += 1
    return {"net_usd_cents": total, "valid_events": count, "deduped": 0}
'''


def _build_forensics_workspace(seed: int):
    rng = random.Random(seed)
    fx = {"USD": 1.0, "EUR": 1.10, "GBP": 1.25}
    cfg = {"window_start_utc": "2026-06-15T00:00:00Z", "window_end_utc": "2026-06-16T00:00:00Z"}

    # Generate ground-truth events across 3 shards + decoys
    seen_idem = set()
    void_ids = {"chg_004", "chg_011"}
    raw_lines_by_shard = [[], [], []]
    expected_net = 0
    expected_valid = 0
    expected_deduped = 0

    events = [
        # (shard, ts_str, in_window, idem_key, charge_id, kind, cur, amt_minor, dup_in_shard)
        (0, "2026-06-15T01:30:00Z", True, "ik_01", "chg_001", "CHARGE", "USD", 5000, 1),
        (0, "2026-06-15T02:15:00+02:00", True, "ik_02", "chg_002", "CHARGE", "EUR", 2000, None),   # 00:15Z -> IN!
        (0, "2026-06-15T01:00:00+03:00", False, "ik_03", "chg_003", "CHARGE", "USD", 9900, None),  # 2026-06-14T22:00Z -> OUT!
        (0, "2026-06-15T05:00:00Z", True, "ik_04", "chg_004", "CHARGE", "USD", 3000, None),        # VOIDED!
        (1, "2026-06-15T10:00:00-04:00", True, "ik_05", "chg_005", "CHARGE", "GBP", 4000, 2),      # 14:00Z -> IN!
        (1, "2026-06-15T12:00:00Z", True, "ik_06", "chg_001", "REFUND", "USD", 1500, None),        # REFUND -> subtract!
        (1, "2026-06-15T22:30:00-03:00", False, "ik_07", "chg_007", "CHARGE", "EUR", 8000, None),  # 2026-06-16T01:30Z -> OUT!
        (2, "2026-06-15T18:00:00Z", True, "ik_08", "chg_008", "CHARGE", "EUR", 1000, None),
        (2, "2026-06-15T19:00:00Z", True, "ik_09", "chg_008", "REFUND", "EUR", 500, 0),            # dup across shard!
        (2, "2026-06-15T23:59:59Z", True, "ik_10", "chg_010", "CHARGE", "GBP", 1200, None),
        (2, "2026-06-15T20:00:00Z", True, "ik_11", "chg_011", "CHARGE", "USD", 7700, None),        # VOIDED!
    ]
    # Add seed-dependent perturbation to amounts
    delta = (seed % 5) * 100
    for sh, ts, in_win, ik, cid, kind, cur, amt, dup_sh in events:
        amt_adj = amt + delta
        obj = {"ts": ts, "idem_key": ik, "charge_id": cid, "kind": kind, "currency": cur, "amount_minor": amt_adj}
        line = json.dumps(obj)
        raw_lines_by_shard[sh].append(line)
        if dup_sh is not None:
            raw_lines_by_shard[dup_sh].append(line)
            if in_win and cid not in void_ids:
                expected_deduped += 1
        if in_win and cid not in void_ids and ik not in seen_idem:
            seen_idem.add(ik)
            usd = int(round(amt_adj * fx[cur]))
            expected_net += usd if kind == "CHARGE" else -usd
            expected_valid += 1

    # Inject UTF-8 BOM on shard 0, comment & blank lines on shard 1
    files = {
        "reconcile.py": _TB_RECON_STARTER,
        "data/config.json": json.dumps(cfg, indent=2),
        "data/fx_rates.json": json.dumps(fx, indent=2),
        "data/voids.txt": "# Voided charge IDs (exclude both CHARGE and REFUND for these IDs)\nchg_004\nchg_011\n",
        "data/README_OPS.md": (
            "Ops Runbook:\n"
            "- All `events_*.ndjson` shards may start with a UTF-8 BOM and contain blank lines or `#` comment lines.\n"
            "- Filter strictly to `window_start_utc <= ts_utc < window_end_utc` after parsing ISO-8601 timezone offsets.\n"
            "- Exclude any event whose `charge_id` is listed in `voids.txt` (ignore `#` comments/blank lines).\n"
            "- Deduplicate remaining in-window non-voided events by `idem_key` (count how many duplicates were skipped in `deduped`).\n"
            "- Convert `amount_minor` to USD cents via `int(round(amount_minor * fx_rates[currency]))`.\n"
            "- `CHARGE` adds to `net_usd_cents`, `REFUND` subtracts from `net_usd_cents`.\n"
        ),
        "data/events_0.ndjson": "\ufeff" + "\n".join(raw_lines_by_shard[0]) + "\n",
        "data/events_1.ndjson": "# shard 1 exported from eu-west\n\n" + "\n".join(raw_lines_by_shard[1]) + "\n",
        "data/events_2.ndjson": "\n".join(raw_lines_by_shard[2]) + "\n",
        "data/debug_noise.log": "WARN 2026-06-15T00:01:02Z worker-3 retry backoff 200ms\nINFO healthcheck ok\n",
    }
    expected = {"net_usd_cents": expected_net, "valid_events": expected_valid, "deduped": expected_deduped}
    return files, expected


def _tb_forensics_harness(expected: dict, extra_check: bool) -> str:
    return f"""import json, pathlib
import reconcile

data_files = {{p.name: p.read_text(encoding="utf-8") for p in sorted(pathlib.Path("data").iterdir()) if p.is_file()}}
got = reconcile.reconcile(data_files)
exp = {json.dumps(expected)}
passed = 0
total = {3 if extra_check else 2}
if isinstance(got, dict) and got.get("net_usd_cents") == exp["net_usd_cents"]:
    passed += 1
if isinstance(got, dict) and got.get("valid_events") == exp["valid_events"] and got.get("deduped") == exp["deduped"]:
    passed += 1
if {str(extra_check)}:
    adv = {{
        "config.json": json.dumps({{"window_start_utc": "2026-07-01T00:00:00Z", "window_end_utc": "2026-07-02T00:00:00Z"}}),
        "fx_rates.json": json.dumps({{"USD": 1.0, "EUR": 1.2}}),
        "voids.txt": "# voids\\nc_void\\n",
        "events_0.ndjson": "\\ufeff# hdr\\n" + "\\n".join([
            json.dumps({{"ts": "2026-06-30T23:30:00-02:00", "idem_key": "k1", "charge_id": "c1", "kind": "CHARGE", "currency": "EUR", "amount_minor": 1000}}),
            json.dumps({{"ts": "2026-06-30T23:30:00-02:00", "idem_key": "k1", "charge_id": "c1", "kind": "CHARGE", "currency": "EUR", "amount_minor": 1000}}),
            json.dumps({{"ts": "2026-07-01T05:00:00Z", "idem_key": "k2", "charge_id": "c_void", "kind": "CHARGE", "currency": "USD", "amount_minor": 5000}}),
            json.dumps({{"ts": "2026-07-01T12:00:00Z", "idem_key": "k3", "charge_id": "c1", "kind": "REFUND", "currency": "USD", "amount_minor": 200}}),
        ]) + "\\n",
    }}
    g2 = reconcile.reconcile(adv)
    if g2 == {{"net_usd_cents": 1000, "valid_events": 2, "deduped": 1}}:
        passed += 1
print(json.dumps({{"ok": passed == total, "passed": passed, "total": total, "got": got}}))
"""


def _make_forensics_case(r, b, cal=False):
    seed_id = (523 if cal else 420) + b
    files, exp = _build_forensics_workspace(seed_id)
    tag = ("cal-" if cal else "") + f"shard-{seed_id}"
    prompt = (
        f"Terminal-Bench Forensics & Pipeline Debugging [{tag}] (`reconcile.py`):\n"
        "Investigate the workspace files under `data/` (including the ops runbook, configs, void list, and NDJSON shards) "
        "and fix `reconcile(files: dict[str, str])` in `reconcile.py` (pure Python stdlib `json`/`datetime`, no `os`/`pathlib`) so it passes both the workspace reconciliation and hidden edge-case shards.\n"
        "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` once ready."
    )
    if cal:
        files = {
            k: (v if k.endswith(".json") else (f"# [cal]\n{v}" if not v.startswith("\ufeff") else f"\ufeff# [cal]\n{v[1:]}"))
            for k, v in files.items()
        }
        files["data/config.json"] = json.dumps({"window_start_utc": "2026-06-15T00:00:00Z", "window_end_utc": "2026-06-16T00:00:00Z", "split": "cal"}, indent=2)
        files["data/fx_rates.json"] = json.dumps({"USD": 1.0, "EUR": 1.10, "GBP": 1.25, "CHF": 1.12}, indent=2)
    spec = {
        "lang": "python",
        "mode": "ml_eval",
        "solution_file": "reconcile.py",
        "files": files,
        "editable": ["reconcile.py"],
        "visible_harness": _tb_forensics_harness(exp, extra_check=False),
        "hidden_harness": _tb_forensics_harness(exp, extra_check=True),
        "visible_tests": 2,
        "total_tests": 3,
        "max_agent_turns": 6,
    }
    return dict(kind="agent_repo", prompt=prompt, gold=None, spec=spec)


@_reg("extreme", "tb_linux_forensics", "agentic_tools", "agentic_tools", "python")
def tb_linux_forensics(r, b, d):
    return _make_forensics_case(r, b, cal=False)


@_reg("extreme_cal", "cal_tb_linux_forensics", "agentic_tools", "agentic_tools", "python")
def cal_tb_linux_forensics(r, b, d):
    return _make_forensics_case(r, b, cal=True)


# =====================================================================
# 2. Terminal-Bench C++20 Binary Wire-Protocol & Keyed MAC Debugging
# =====================================================================

_WIRE_STARTER = r'''#pragma once
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

// Wire format (Big-Endian):
//   [0..1]   magic = 0xCAFE (big-endian: 0xCA, 0xFE)
//   [2..5]   payload_len (uint32 big-endian, max 65536)
//   [6..6+L-1] payload bytes
//   [6+L..13+L] tag = 64-bit keyed FNV-1a MAC over (key || header[0..6) || payload) stored big-endian!
//
// Keyed MAC specification:
//   uint64_t h = 0xcbf29ce484222325ULL;
//   for each byte b in key:          h ^= b; h *= 0x100000001b3ULL;
//   h ^= 0xFF; h *= 0x100000001b3ULL; // domain separator
//   for each byte b in header[0..6): h ^= b; h *= 0x100000001b3ULL;
//   for each byte b in payload:      h ^= b; h *= 0x100000001b3ULL;

inline uint64_t compute_mac(const std::string& key, const uint8_t* hdr, const uint8_t* payload, size_t len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (unsigned char b : key) { h ^= b; h *= 0x100000001b3ULL; }
    (void)hdr;
    for (size_t i = 0; i < len; ++i) { h ^= payload[i]; h *= 0x100000001b3ULL; }
    return h;
}

inline std::vector<uint8_t> encode_frame(const std::string& key, const std::vector<uint8_t>& payload) {
    std::vector<uint8_t> out;
    if (payload.size() > 65536) return out;
    out.push_back(0xFE); out.push_back(0xCA);
    uint32_t len = static_cast<uint32_t>(payload.size());
    for (int i = 0; i < 4; ++i) out.push_back((len >> (8 * i)) & 0xFF);
    out.insert(out.end(), payload.begin(), payload.end());
    uint64_t tag = compute_mac(key, out.data(), payload.data(), payload.size());
    for (int i = 0; i < 8; ++i) out.push_back((tag >> (8 * i)) & 0xFF);
    return out;
}

inline std::optional<std::vector<uint8_t>> decode_frame(const std::string& key, const std::vector<uint8_t>& buf) {
    (void)key;
    if (buf.size() < 14) return std::nullopt;
    uint32_t len = buf[2] | (uint32_t(buf[3]) << 8) | (uint32_t(buf[4]) << 16) | (uint32_t(buf[5]) << 24);
    if (buf.size() < 14 + len) return std::nullopt;
    return std::vector<uint8_t>(buf.begin() + 6, buf.begin() + 6 + len);
}

// 64-bit Anti-Replay Sliding Window (RFC 6479 style, window size = 64):
// - seq == 0 is ALWAYS invalid (return false).
// - First valid seq sets max_seq = seq and marks it seen.
// - If seq > max_seq: advance window by (seq - max_seq) (if >= 64 clear bitmap), set bit 0, update max_seq.
// - If seq <= max_seq: let diff = max_seq - seq; if diff >= 64 return false; if bit `diff` already set return false; else set bit `diff` and return true.
class ReplayGuard {
public:
    bool check_and_record(uint64_t seq) { (void)seq; return true; }
};

// Streaming TCP chunked frame decoder:
// - `feed(key, chunk)` appends `chunk` to an internal buffer and extracts ALL complete valid frames in order.
// - If a frame's magic != 0xCAFE or len > 65536 or MAC fails, clear buffer and return std::nullopt (fatal protocol error).
// - If buffer holds an incomplete frame, keep buffered bytes and return the frames decoded so far.
class StreamDecoder {
public:
    std::optional<std::vector<std::vector<uint8_t>>> feed(const std::string& key, const std::vector<uint8_t>& chunk) {
        (void)key; (void)chunk;
        return std::nullopt;
    }
};
'''

_WIRE_VISIBLE = r'''#include <algorithm>
#include <iostream>
#include "wire.hpp"
int main() {
    int passed = 0, total = 2;
    std::string key = "secret-key";
    std::vector<uint8_t> msg = {'h','e','l','l','o'};
    auto frame = encode_frame(key, msg);
    if (frame.size() == 19 && frame[0] == 0xCA && frame[1] == 0xFE && frame[5] == 5) passed++;
    auto dec = decode_frame(key, frame);
    if (dec.has_value() && *dec == msg) passed++;
    std::cout << "{\"ok\":" << (passed == total ? "true" : "false")
              << ",\"passed\":" << passed << ",\"total\":" << total << "}\n";
    return 0;
}
'''

_WIRE_HIDDEN = r'''#include <algorithm>
#include <iostream>
#include "wire.hpp"
static uint64_t ref_mac(const std::string& key, const uint8_t* hdr, const uint8_t* p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (unsigned char b : key) { h ^= b; h *= 0x100000001b3ULL; }
    h ^= 0xFF; h *= 0x100000001b3ULL;
    for (size_t i = 0; i < 6; ++i) { h ^= hdr[i]; h *= 0x100000001b3ULL; }
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 0x100000001b3ULL; }
    return h;
}
int main() {
    int passed = 0, total = 8;
    std::string key = "k_v4_test";
    std::vector<uint8_t> msg = {0x01, 0x02, 0xFF, 0x00, 0x42};
    auto f = encode_frame(key, msg);
    // 1. Exact big-endian wire layout + exact spec MAC
    uint64_t emac = ref_mac(key, f.data(), msg.data(), msg.size());
    bool tag_ok = f.size() == 19 && f[0] == 0xCA && f[1] == 0xFE && f[2] == 0 && f[3] == 0 && f[4] == 0 && f[5] == 5;
    for (int i = 0; i < 8 && tag_ok; ++i) {
        if (f[11 + i] != uint8_t((emac >> (56 - 8 * i)) & 0xFF)) tag_ok = false;
    }
    if (tag_ok) passed++;
    // 2. Roundtrip decode (including empty payload)
    auto d1 = decode_frame(key, f);
    auto fe = encode_frame(key, {});
    auto de = decode_frame(key, fe);
    if (d1 == msg && de.has_value() && de->empty()) passed++;
    // 3. Rejects 1-bit tamper in payload or header or wrong key
    auto f_bad = f; f_bad[8] ^= 1;
    auto f_hdr = f; f_hdr[0] ^= 1;
    if (!decode_frame(key, f_bad).has_value() && !decode_frame(key, f_hdr).has_value() && !decode_frame("wrong", f).has_value()) passed++;
    // 4. Rejects trailing garbage bytes
    auto f_tr = f; f_tr.push_back(0x00);
    if (!decode_frame(key, f_tr).has_value()) passed++;
    // 5. Rejects u32 overflow / giant claimed length without crashing
    std::vector<uint8_t> f_ovf(14, 0);
    f_ovf[0] = 0xCA; f_ovf[1] = 0xFE; f_ovf[2] = 0xFF; f_ovf[3] = 0xFF; f_ovf[4] = 0xFF; f_ovf[5] = 0xF8;
    if (!decode_frame(key, f_ovf).has_value()) passed++;
    // 6. Rejects oversized payload > 65536 on encode
    std::vector<uint8_t> big(65537, 1);
    if (encode_frame(key, big).empty()) passed++;
    // 7. ReplayGuard 64-bit sliding window edge cases (seq=0, dup, diff==63 ok, diff==64 reject, jump >=64)
    {
        ReplayGuard rg;
        bool ok = !rg.check_and_record(0)
               && rg.check_and_record(10) && !rg.check_and_record(10)
               && rg.check_and_record(73) && rg.check_and_record(11) && !rg.check_and_record(11)
               && !rg.check_and_record(9)  // diff = 73 - 9 = 64 -> outside window!
               && rg.check_and_record(200) && !rg.check_and_record(136) && rg.check_and_record(137);
        if (ok) passed++;
    }
    // 8. StreamDecoder: 1-byte & 3-byte TCP splits across 2 back-to-back frames + corrupt MAC detection
    {
        StreamDecoder sd;
        auto f1 = encode_frame(key, {'A','B','C'});
        auto f2 = encode_frame(key, {'X','Y'});
        std::vector<uint8_t> wire = f1;
        wire.insert(wire.end(), f2.begin(), f2.end());
        std::vector<std::vector<uint8_t>> got;
        bool ok = true;
        for (size_t i = 0; i < wire.size(); i += 3) {
            std::vector<uint8_t> ch(wire.begin() + i, wire.begin() + std::min(wire.size(), i + 3));
            auto res = sd.feed(key, ch);
            if (!res.has_value()) { ok = false; break; }
            for (auto& fr : *res) got.push_back(fr);
        }
        auto bad = f1; bad[7] ^= 1;
        auto res_bad = sd.feed(key, bad);
        if (ok && got.size() == 2 && got[0] == std::vector<uint8_t>({'A','B','C'})
            && got[1] == std::vector<uint8_t>({'X','Y'}) && !res_bad.has_value()) passed++;
    }
    std::cout << "{\"ok\":" << (passed == total ? "true" : "false")
              << ",\"passed\":" << passed << ",\"total\":" << total << "}\n";
    return 0;
}
'''


def _make_wire_case(r, b, cal=False):
    tag = ("cal-" if cal else "") + ("be-mac" if b == 0 else "overflow-ct-mac")
    prompt = (
        f"Terminal-Bench C++20 Binary Wire-Protocol & MAC Security Fix [{tag}] (`wire.hpp`):\n"
        "Inspect `wire.hpp` and fix all endianness, domain-separated keyed MAC, bounds/overflow, "
        "trailing-byte rejection, constant-time tag verification, 64-bit `ReplayGuard` sliding window (window=64), "
        "and `StreamDecoder` chunked TCP frame reassembly to match the exact specification in the header comments.\n"
        "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` once ready."
    )
    spec = {
        "lang": "cpp",
        "solution_file": "wire.hpp",
        "files": {"wire.hpp": ("// [cal]\n" if cal else "") + _WIRE_STARTER},
        "editable": ["wire.hpp"],
        "visible_harness": _WIRE_VISIBLE.replace("secret-key", "cal-secret" if cal else "secret-key"),
        "hidden_harness": _WIRE_HIDDEN.replace("k_v4_test", "k_v4_cal" if cal else "k_v4_test"),
        "visible_tests": 2,
        "total_tests": 8,
        "max_agent_turns": 6,
    }
    return dict(kind="agent_repo", prompt=prompt, gold=None, spec=spec)


@_reg("extreme", "tb_build_crypt_debug", "agentic_tools", "agentic_tools", "cpp")
def tb_build_crypt_debug(r, b, d):
    return _make_wire_case(r, b, cal=False)


@_reg("extreme_cal", "cal_tb_build_crypt_debug", "agentic_tools", "agentic_tools", "cpp")
def cal_tb_build_crypt_debug(r, b, d):
    return _make_wire_case(r, b, cal=True)


# =====================================================================
# 3. DeepRSI C++20 Causal Tiled Online-Softmax FlashAttention Kernel
# =====================================================================

_FLASH_ATTN_STARTER = r'''#pragma once
#include <cmath>
#include <vector>

// Compute causal RoPE scaled dot-product attention:
//   Q, K, V: row-major [N, D] floats (D = 64 even, N = 384..512)
//   O:       row-major [N, D] output floats
//   RoPE applied to Q[i] (pos=i) and K[j] (pos=j) with theta_k = 10000^(-2k/D) for k in [0, D/2).
//
// Starter baseline ALREADY pre-rotates Q and K in O(N*D)!
// To beat it by >= 4.5x at identical -O2 flags, you must optimize the O(N^2*D) attention core itself
// (e.g. cache-blocked Q/K/V tiling, fast polynomial exp2f/expf, unrolled FMA/SIMD dot products, zero per-row allocs).
inline void causal_flash_attention(const float* Q, const float* K, const float* V, float* O, int N, int D) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int half = D / 2;
    std::vector<float> Qr(N * D), Kr(N * D);
    for (int k = 0; k < half; ++k) {
        float freq = std::pow(10000.0f, -2.0f * k / static_cast<float>(D));
        for (int i = 0; i < N; ++i) {
            float c = std::cos(i * freq), s = std::sin(i * freq);
            float q0 = Q[i * D + 2 * k], q1 = Q[i * D + 2 * k + 1];
            float k0 = K[i * D + 2 * k], k1 = K[i * D + 2 * k + 1];
            Qr[i * D + 2 * k] = q0 * c - q1 * s; Qr[i * D + 2 * k + 1] = q0 * s + q1 * c;
            Kr[i * D + 2 * k] = k0 * c - k1 * s; Kr[i * D + 2 * k + 1] = k0 * s + k1 * c;
        }
    }
    for (int i = 0; i < N; ++i) {
        std::vector<float> scores(i + 1, 0.0f);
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


def _flash_attn_harness(N: int, D: int, min_speedup: float) -> str:
    return rf'''#include <chrono>
#include <cmath>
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

// Baseline ALREADY pre-rotates Q & K in O(N*D)!
__attribute__((noinline))
static void baseline_attn(const float* Q, const float* K, const float* V, float* O, int N, int D) {{
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int half = D / 2;
    std::vector<float> Qr(N * D), Kr(N * D);
    for (int k = 0; k < half; ++k) {{
        float freq = std::pow(10000.0f, -2.0f * k / static_cast<float>(D));
        for (int i = 0; i < N; ++i) {{
            float c = std::cos(i * freq), s = std::sin(i * freq);
            float q0 = Q[i * D + 2 * k], q1 = Q[i * D + 2 * k + 1];
            float k0 = K[i * D + 2 * k], k1 = K[i * D + 2 * k + 1];
            Qr[i * D + 2 * k] = q0 * c - q1 * s; Qr[i * D + 2 * k + 1] = q0 * s + q1 * c;
            Kr[i * D + 2 * k] = k0 * c - k1 * s; Kr[i * D + 2 * k + 1] = k0 * s + k1 * c;
        }}
    }}
    for (int i = 0; i < N; ++i) {{
        std::vector<float> scores(i + 1, 0.0f);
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

int main() {{
    const int N = {N}, D = {D};
    std::vector<float> Q(N * D), K(N * D), V(N * D), O(N * D), Ob(N * D);
    uint64_t st = 0x123456789abcdef0ULL;
    auto nxt = [&]() -> float {{
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        return (float(st & 0xFFFF) / 32768.0f) - 1.0f;
    }};
    for (int i = 0; i < N * D; ++i) {{ Q[i] = nxt(); K[i] = nxt(); V[i] = nxt(); }}
    std::vector<double> Oref(N * D);
    ref_attn(Q.data(), K.data(), V.data(), Oref.data(), N, D);

    causal_flash_attention(Q.data(), K.data(), V.data(), O.data(), N, D);
    double max_err = 0.0;
    for (int i = 0; i < N * D; ++i) {{
        double e = std::fabs(double(O[i]) - Oref[i]);
        if (e > max_err) max_err = e;
    }}
    bool acc_ok = std::isfinite(max_err) && max_err < 1e-3;

    baseline_attn(Q.data(), K.data(), V.data(), Ob.data(), N, D);
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 2; ++it) baseline_attn(Q.data(), K.data(), V.data(), Ob.data(), N, D);
    auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < 6; ++it) causal_flash_attention(Q.data(), K.data(), V.data(), O.data(), N, D);
    auto t2 = std::chrono::steady_clock::now();

    double base_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 2.0;
    double cand_ms = std::chrono::duration<double, std::milli>(t2 - t1).count() / 6.0;
    double speedup = base_ms / std::max(1e-6, cand_ms);
    bool sp_ok = speedup >= {min_speedup};
    int passed = int(acc_ok) + int(sp_ok);
    std::cout << "{{\"ok\":" << (passed == 2 ? "true" : "false")
              << ",\"passed\":" << passed << ",\"total\":2"
              << ",\"max_err\":" << max_err
              << ",\"speedup\":" << speedup << "}}\n";
    return 0;
}}
'''


def _make_flash_attn_case(r, b, cal=False):
    N = (384 if b == 0 else 448) if cal else (416 if b == 0 else 480)
    min_sp = 4.5 if b == 0 else 5.0
    tag = "cal-" if cal else ""
    prompt = (
        f"DeepRSI C++20 Kernel Optimization [{tag}N={N}] — Causal RoPE FlashAttention (`attn.hpp`, N={N}, D=64):\n"
        f"Optimize `causal_flash_attention(Q, K, V, O, N, D)` in `attn.hpp`.\n"
        "NOTE: The starter baseline ALREADY pre-rotates `Q` and `K` in `O(N*D)`!\n"
        f"1. Match the exact FP64 causal RoPE scaled dot-product attention reference within `max_abs_err < 1e-3`.\n"
        f"2. Achieve at least **`{min_sp}x`** speedup over the already-pre-rotated starter baseline (compiled at identical `-O2` flags!).\n"
        "To hit this target, you need serious kernel engineering: `__attribute__((target(\"avx2,fma\")))` SIMD/FMA register-blocked QxK^T GEMM, "
        "fast polynomial `expf`, contiguous row-major AVX2 `V` accumulation, and zero per-row heap allocations.\n\n"
        "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` once ready."
    )
    spec = {
        "lang": "cpp",
        "solution_file": "attn.hpp",
        "files": {"attn.hpp": ("// [cal]\n" if cal else "") + _FLASH_ATTN_STARTER},
        "editable": ["attn.hpp"],
        "visible_harness": _flash_attn_harness(256 if cal else 288, 64, 3.5),
        "hidden_harness": _flash_attn_harness(N, 64, min_sp),
        "visible_tests": 2,
        "total_tests": 2,
        "asan": False,
        "max_agent_turns": 6,
    }
    return dict(kind="agent_repo", prompt=prompt, gold=None, spec=spec)


@_reg("extreme", "ml_flash_attn_cpp", "cpp_systems", "ml_kernels", "cpp")
def ml_flash_attn_cpp(r, b, d):
    return _make_flash_attn_case(r, b, cal=False)


@_reg("extreme_cal", "cal_ml_flash_attn_cpp", "cpp_systems", "ml_kernels", "cpp")
def cal_ml_flash_attn_cpp(r, b, d):
    return _make_flash_attn_case(r, b, cal=True)


# =====================================================================
# 4. DeepRSI Python ML Optimization (Sparse+Low-Rank & L-BFGS Non-Convex)
# =====================================================================

_LORA_OPT_STARTER_V0 = r'''"""Starter naive regressor (pure Python stdlib) — returns mean of y_train."""
def fit_and_predict(X_train, y_train, X_test):
    """Given X_train (N x 10 floats), y_train (N floats, ~8% corrupted by heavy outliers),
    and X_test (M x 10 floats), return list[float] of length M predicting y_test.
    The true DGP is an UNKNOWN sparse non-linear combination of features (may include interactions,
    periodic/sinusoidal, abs-diff, or threshold/hinge terms). Pure Python stdlib only."""
    m = sum(y_train) / max(1, len(y_train))
    return [m] * len(X_test)
'''


def _lora_harness_v0(seed: int, min_r2: float) -> str:
    return f"""import json, math, random, time
import opt

rng = random.Random({seed})
N_tr, N_te, D = 260, 120, 10
idx = rng.sample(range(D), 8)
a, b, c, d, e, f, g, h = idx
w1 = rng.choice([-1.0, 1.0]) * rng.uniform(2.2, 3.4)
w2 = rng.choice([-1.0, 1.0]) * rng.uniform(2.0, 3.2)
w3 = rng.choice([-1.0, 1.0]) * rng.uniform(1.8, 2.8)
w4 = rng.choice([-1.0, 1.0]) * rng.uniform(1.0, 1.8)
w5 = rng.choice([-1.0, 1.0]) * rng.uniform(1.0, 1.8)
bias = rng.uniform(-1.5, 1.5)

def dgp(x):
    return (bias + w1 * math.sin(2.0 * x[a]) * x[b]
            + w2 * abs(x[c] - x[d])
            + w3 * max(0.0, x[e]) * x[f]
            + w4 * x[g] + w5 * x[h])

X_tr = [[rng.uniform(-1.8, 1.8) for _ in range(D)] for _ in range(N_tr)]
y_tr = [dgp(x) + rng.gauss(0.0, 0.15) for x in X_tr]
# Inject 8% heavy-tailed outliers into y_train ONLY
for oi in rng.sample(range(N_tr), int(0.08 * N_tr)):
    y_tr[oi] += rng.choice([-1.0, 1.0]) * rng.uniform(18.0, 40.0)

X_te = [[rng.uniform(-1.8, 1.8) for _ in range(D)] for _ in range(N_te)]
y_te = [dgp(x) for x in X_te]

t0 = time.monotonic()
preds = opt.fit_and_predict([r[:] for r in X_tr], list(y_tr), [r[:] for r in X_te])
dt = time.monotonic() - t0
if not isinstance(preds, list) or len(preds) != N_te:
    print(json.dumps({{"ok": False, "passed": 0, "total": 2, "error": "bad_pred_len"}}))
else:
    y_mean = sum(y_te) / N_te
    ss_tot = sum((y - y_mean) ** 2 for y in y_te)
    ss_res = sum((y - float(p)) ** 2 for y, p in zip(y_te, preds))
    r2 = 1.0 - ss_res / max(1e-12, ss_tot)
    acc_ok = math.isfinite(r2) and r2 >= {min_r2}
    sp_ok = dt <= 3.5
    passed = int(acc_ok) + int(sp_ok)
    print(json.dumps({{"ok": passed == 2, "passed": passed, "total": 2, "r2": round(r2, 4), "target": {min_r2}, "sec": round(dt, 3)}}))
"""


_LORA_OPT_STARTER_V1 = r'''"""Starter naive forecaster (pure Python stdlib) — repeats last value."""
def forecast(y_hist, horizon=30):
    """Given univariate time series `y_hist` (length 180, containing an UNKNOWN structural regime break
    plus ~5% isolated impulse spikes), forecast the next `horizon` steps (`list[float]`).
    Pure Python stdlib only."""
    return [float(y_hist[-1])] * horizon
'''


def _lora_harness_v1(seed: int, max_nrmse: float) -> str:
    return f"""import json, math, random, time
import opt

rng = random.Random({seed})
T_hist, H = 180, 30
cp = rng.randrange(80, 118)
# Pre-break regime
a1_pre, a2_pre = 0.55, -0.25
w_pre = rng.uniform(0.18, 0.30)
amp_pre = rng.uniform(2.0, 4.0)
# Post-break regime: shifted level, slope, harmonic frequency & AR(2)
lvl = rng.uniform(-4.0, 4.0)
slope = rng.choice([-1.0, 1.0]) * rng.uniform(0.03, 0.07)
w_post = rng.uniform(0.32, 0.52)
amp1 = rng.uniform(2.5, 4.5)
phi1 = rng.uniform(0.0, 6.28)
amp2 = rng.uniform(0.8, 1.6)
phi2 = rng.uniform(0.0, 6.28)

y_clean = []
for t in range(T_hist + H):
    if t < cp:
        v = 1.5 + 0.02 * t + amp_pre * math.sin(w_pre * t) + rng.gauss(0.0, 0.12)
    else:
        dt_t = t - cp
        v = lvl + slope * dt_t + amp1 * math.sin(w_post * dt_t + phi1) + amp2 * math.cos(2.0 * w_post * dt_t + phi2) + rng.gauss(0.0, 0.08)
    y_clean.append(v)

y_hist = list(y_clean[:T_hist])
for si in rng.sample(range(T_hist), 9):
    y_hist[si] += rng.choice([-1.0, 1.0]) * rng.uniform(14.0, 28.0)
y_true = y_clean[T_hist:]

t0 = time.monotonic()
preds = opt.forecast(list(y_hist), horizon=H)
dt = time.monotonic() - t0
if not isinstance(preds, list) or len(preds) != H:
    print(json.dumps({{"ok": False, "passed": 0, "total": 2, "error": "bad_horizon_len"}}))
else:
    mse = sum((a - float(b)) ** 2 for a, b in zip(y_true, preds)) / H
    std = math.sqrt(sum((a - sum(y_true) / H) ** 2 for a in y_true) / H)
    nrmse = math.sqrt(mse) / max(1e-9, std)
    acc_ok = math.isfinite(nrmse) and nrmse <= {max_nrmse}
    sp_ok = dt <= 3.0
    passed = int(acc_ok) + int(sp_ok)
    print(json.dumps({{"ok": passed == 2, "passed": passed, "total": 2, "nrmse": round(nrmse, 4), "target": {max_nrmse}, "sec": round(dt, 3)}}))
"""


def _make_lora_opt_case(r, b, cal=False):
    tag = "cal-" if cal else ""
    if b == 0:
        prompt = (
            f"DeepRSI Scientific ML Discovery [{tag}v0] — Unknown Non-Linear Sparse Interaction Regression (`opt.py`, pure Python stdlib):\n"
            "Implement `fit_and_predict(X_train, y_train, X_test) -> list[float]` in `opt.py`.\n"
            "`X_train` has 260 rows x 10 features; `y_train` comes from an UNKNOWN sparse non-linear DGP "
            "(may contain linear, pairwise interaction, periodic `sin`, `abs`, or hinge terms) corrupted by ~8% heavy-tailed outliers.\n"
            "Achieve held-out **`R^2 >= 0.94`** on hidden test splits within `3.5s` using pure Python stdlib only.\n\n"
            "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` once ready."
        )
        spec = {
            "lang": "python", "mode": "ml_eval", "solution_file": "opt.py",
            "files": {"opt.py": ("# [cal]\n" if cal else "") + _LORA_OPT_STARTER_V0}, "editable": ["opt.py"],
            "visible_harness": _lora_harness_v0(720 if cal else 710, 0.90),
            "hidden_harness": _lora_harness_v0(721 if cal else 711, 0.94),
            "visible_tests": 2, "total_tests": 2, "max_agent_turns": 6,
        }
    else:
        prompt = (
            f"DeepRSI Scientific ML Discovery [{tag}v1] — Unknown Structural-Break Harmonic Time-Series Forecasting (`opt.py`, pure Python stdlib):\n"
            "Implement `forecast(y_hist, horizon=30) -> list[float]` in `opt.py`.\n"
            "`y_hist` (length 180) contains an UNKNOWN structural regime break plus ~5% isolated impulse spikes, followed by a post-break trend + multi-harmonic oscillatory regime.\n"
            "Detect the post-break regime, reject outliers, and forecast the next 30 steps with **`NRMSE <= 0.16`** within `3.0s` (pure Python stdlib only).\n\n"
            "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` once ready."
        )
        spec = {
            "lang": "python", "mode": "ml_eval", "solution_file": "opt.py",
            "files": {"opt.py": ("# [cal]\n" if cal else "") + _LORA_OPT_STARTER_V1}, "editable": ["opt.py"],
            "visible_harness": _lora_harness_v1(820 if cal else 810, 0.20),
            "hidden_harness": _lora_harness_v1(821 if cal else 811, 0.16),
            "visible_tests": 2, "total_tests": 2, "max_agent_turns": 6,
        }
    return dict(kind="agent_repo", prompt=prompt, gold=None, spec=spec)


@_reg("extreme", "ml_lora_svd_opt", "python_backend", "ml_kernels", "python")
def ml_lora_svd_opt(r, b, d):
    return _make_lora_opt_case(r, b, cal=False)


@_reg("extreme_cal", "cal_ml_lora_svd_opt", "python_backend", "ml_kernels", "python")
def cal_ml_lora_svd_opt(r, b, d):
    return _make_lora_opt_case(r, b, cal=True)


# =====================================================================
# 5. v5.0 Multi-File Distributed Saga Engine & WAL Crash Recovery (`agentic_tools`)
# =====================================================================

_SAGA_README = r'''# Distributed Saga Engine & Crash-Recovery Specification (`wal.py`, `ledger.py`, `state_machine.py`, `coordinator.py`)

This 4-module Python package implements a crash-safe, two-phase Distributed Saga Coordinator over an append-only Write-Ahead Log (WAL) and an idempotent transactional Ledger. All 4 Python modules are editable; pure Python stdlib only (no `os`/`open`/`pathlib`).

## 1. `wal.py` — Checksummed Append-Only WAL & Compaction
- `DiskBuffer` simulates durable storage with `data: str`, `writes: int`, and optional `crash_after: int | None` (raises `CrashInjectedError` once `writes >= crash_after` on `append()` or `replace()`).
- Wire format per record: `"{seq}|{crc32_hex}|{payload_json}\n"`, where:
  - `payload_json = json.dumps(record, sort_keys=True, separators=(",", ":"))`
  - `crc32_hex = f"{zlib.crc32(f'{seq}|{payload_json}'.encode('utf-8')) & 0xFFFFFFFF:08x}"`
- `WriteAheadLog.append(record: dict) -> int`:
  - Assigns strictly monotonic `seq = self.next_seq`, writes formatted line to `self.storage.append(line)`, and increments `self.next_seq` ONLY after the write succeeds.
- `WriteAheadLog.read_records() -> list[tuple[int, dict]]`:
  - Parses lines from `self.storage.read()`, validating newline termination, exact 3-field format, strictly increasing `seq > prev_seq` (`seq >= 1`), exact CRC32 match, and valid JSON `dict` payload.
  - **Torn-tail truncation**: If ONLY the **final** line is incomplete or fails validation, truncate `self.storage.data` directly to the exact prefix of valid lines and return the valid records.
  - **Mid-log corruption**: If any **non-final** line fails validation (bad CRC32, malformed syntax, non-monotonic `seq`), raise `WalCorruptionError`.
  - Syncs `self.next_seq = max(self.next_seq, last_valid_seq + 1)`.
- `WriteAheadLog.checkpoint(snapshot: dict, active_records: list[dict]) -> int`:
  - Allocates `ckpt_seq = max(self.next_seq, last_valid_seq + 1)` without resetting sequence numbers!
  - Builds a compacted WAL starting with `{"type": "CHECKPOINT", "snapshot": snapshot}` at `ckpt_seq`, followed by every record in `active_records` at `ckpt_seq + 1, ckpt_seq + 2, ...`.
  - Atomically persists via `self.storage.replace(compacted_data)` BEFORE advancing `self.next_seq = ckpt_seq + 1 + len(active_records)`.

## 2. `ledger.py` — Two-Phase Holds & Idempotent Operation Keys
- `Ledger(initial_balances: dict[str, int])` tracks `balances`, `holds` (`op_id -> {account, amount, status}` where status is `"ACTIVE"`, `"COMMITTED"`, or `"RELEASED"`), and `credits` (`op_id -> {account, amount}`).
- `available(account: str) -> int`: `balances[account] - sum(active holds on account)`.
- `reserve(account: str, amount: int, op_id: str)`:
  - Idempotent on `op_id`: if `op_id` already exists with matching `(account, amount)`, return no-op; if conflicting `(account, amount)`, raise `LedgerError`.
  - Rejects unknown account, `amount <= 0`, or `available(account) < amount` with `LedgerError` (MUST check `available`, NOT raw `balance`!).
- `commit_hold(op_id: str)`:
  - Unknown `op_id` or status `"RELEASED"` -> raise `LedgerError`.
  - Status `"COMMITTED"` -> idempotent no-op.
  - Status `"ACTIVE"` -> deduct `amount` from `balances[account]` and set status `"COMMITTED"`.
- `release_hold(op_id: str)`:
  - Unknown `op_id` or status `"COMMITTED"` -> raise `LedgerError`.
  - Status `"RELEASED"` -> idempotent no-op.
  - Status `"ACTIVE"` -> set status `"RELEASED"` without altering `balances`.
- `credit(account: str, amount: int, op_id: str)`:
  - Idempotent on `op_id` (matching `(account, amount)` -> no-op; conflicting -> `LedgerError`). Validates account exists and `amount > 0`.
- `snapshot() -> dict` and `load_snapshot(snap: dict)` deep-copy all ledger state (`balances`, `holds`, `credits`).

## 3. `state_machine.py` — Saga Transitions & LIFO Compensation
- Legal transitions (`VALID_TRANSITIONS`):
  - `PENDING -> {RUNNING, COMPENSATING, ABORTED}`
  - `RUNNING -> {COMMIT_DECIDED, COMPENSATING}`
  - `COMMIT_DECIDED -> {COMMITTED}`
  - `COMPENSATING -> {ABORTED}`
  - `COMMITTED -> set()` (terminal)
  - `ABORTED -> set()` (terminal)
- `SagaState.transition(new_status)`: no-op if `new_status == self.status`; otherwise enforce `VALID_TRANSITIONS` or raise `InvalidTransitionError`.
- `SagaState.steps_to_compensate() -> list[dict]`: return completed steps in **strict LIFO (reverse execution) order**, excluding any `step_id` already in `self.compensated_steps`.

## 4. `coordinator.py` — WAL-Before-Apply, Presumed-Abort & Roll-Forward Recovery
- Each step is `{"step_id": str, "from": str, "to": str, "amount": int}`.
- Deterministic operation keys:
  - Hold op: `f"{saga_id}:{step_id}:hold"`
  - Credit op: `f"{saga_id}:{step_id}:credit"`
- `execute_saga(saga_id, steps, fail_on_step=None) -> dict`:
  1. **Saga-level idempotency**: If `saga_id` is already terminal (`COMMITTED` or `ABORTED`), return `{"saga_id": saga_id, "status": st.status, "error": st.error}` immediately with zero ledger/WAL mutations.
  2. **Phase 1 (Prepare / Reserve)**: Log `SAGA_BEGIN` to WAL first. For each step, check `fail_on_step == step_id`, valid accounts, `amount > 0`, and `ledger.available(step["from"]) >= step["amount"]`. If valid: log `STEP_RESERVED` to WAL FIRST, then `ledger.reserve(...)` and `st.record_step(...)`. On failure (either `fail_on_step` or insufficient funds): transition to `COMPENSATING`, log `SAGA_COMPENSATING`, compensate all previously reserved steps in **strict LIFO order** (for each step: log `STEP_COMPENSATED`, call `ledger.release_hold(op_id)`, mark compensated, append `(saga_id, step_id)` to `self.compensation_log`), transition to `ABORTED`, log `SAGA_ABORTED`, and return `{"saga_id": saga_id, "status": "ABORTED", "error": err}`.
  3. **Phase 2 (Durable Commit Decision & Roll-Forward)**: Once all steps are reserved, transition `RUNNING -> COMMIT_DECIDED` and log `SAGA_COMMIT_DECISION` to WAL FIRST. Then for each step: log `STEP_COMMITTED`, call `ledger.commit_hold(hold_op)` and `ledger.credit(to, amount, credit_op)`. Finally transition `COMMIT_DECIDED -> COMMITTED`, log `SAGA_COMMITTED`, and return `{"saga_id": saga_id, "status": "COMMITTED", "error": None}`.
  - Note: NEVER catch `CrashInjectedError` — let simulated crashes abort the process mid-execution!
- `recover() -> dict`:
  - Rebuilds `self.ledger` from `self.initial_balances`, resets `self.sagas = {}` and `self.compensation_log = []`, reads all valid WAL records via `self.wal.read_records()` (raising `WalCorruptionError` on mid-log corruption, truncating torn tails), and replays `CHECKPOINT` and saga records in order (replaying historical `STEP_COMPENSATED` records updates ledger/state only and does NOT append to `self.compensation_log`).
  - Then resolves all non-terminal sagas in sorted `saga_id` order:
    - **`COMMIT_DECIDED` -> Roll Forward**: idempotently commit all remaining holds & credits (logging `STEP_COMMITTED` for any step not yet committed), transition to `COMMITTED`, log `SAGA_COMMITTED`.
    - **`RUNNING` or `COMPENSATING` -> Presumed Abort**: transition to `COMPENSATING` (if `RUNNING`, log `SAGA_COMPENSATING`), compensate ONLY uncompensated reserved steps in **strict LIFO order** (logging `STEP_COMPENSATED` to WAL, releasing holds, appending `(saga_id, step_id)` to `self.compensation_log`), transition to `ABORTED`, log `SAGA_ABORTED`.
  - Returns `{"rolled_forward": int, "aborted": int, "committed_total": int, "aborted_total": int}`.
- `checkpoint() -> int`:
  - Snapshots `ledger.snapshot()` plus all terminal (`COMMITTED`/`ABORTED`) sagas, collects all WAL records belonging to currently non-terminal sagas so in-doubt sagas remain recoverable, and calls `self.wal.checkpoint(snapshot, active_records)`.
'''

_SAGA_WAL_STARTER = r'''"""Append-only Write-Ahead Log with CRC32 framing and checkpoint compaction."""
import json
import zlib


class WalCorruptionError(Exception):
    pass


class CrashInjectedError(Exception):
    pass


class DiskBuffer:
    def __init__(self, initial: str = "", crash_after: int | None = None):
        self.data = initial
        self.writes = 0
        self.crash_after = crash_after

    def append(self, chunk: str) -> None:
        if self.crash_after is not None and self.writes >= self.crash_after:
            raise CrashInjectedError("simulated disk crash on append")
        self.writes += 1
        self.data += chunk

    def replace(self, content: str) -> None:
        if self.crash_after is not None and self.writes >= self.crash_after:
            raise CrashInjectedError("simulated disk crash on replace")
        self.writes += 1
        self.data = content

    def read(self) -> str:
        return self.data


def _crc32_hex(seq: int, payload_json: str) -> str:
    raw = f"{seq}|{payload_json}".encode("utf-8")
    return f"{zlib.crc32(raw) & 0xFFFFFFFF:08x}"


class WriteAheadLog:
    def __init__(self, storage: DiskBuffer):
        self.storage = storage
        self.next_seq = 1

    def append(self, record: dict) -> int:
        seq = self.next_seq
        self.next_seq += 1
        payload_json = json.dumps(record, sort_keys=True, separators=(",", ":"))
        crc = _crc32_hex(seq, payload_json)
        self.storage.append(f"{seq}|{crc}|{payload_json}\n")
        return seq

    def read_records(self) -> list[tuple[int, dict]]:
        # BUG 1: Ignores CRC32 checksums, sequence monotonicity, mid-log corruption, and torn tails!
        out = []
        raw = self.storage.read()
        if not raw:
            return out
        for line in raw.splitlines():
            parts = line.split("|", 2)
            seq = int(parts[0])
            rec = json.loads(parts[2])
            out.append((seq, rec))
            self.next_seq = max(self.next_seq, seq + 1)
        return out

    def checkpoint(self, snapshot: dict, active_records: list[dict]) -> int:
        # BUG 2: Resets sequence numbers to 1 and drops active_records!
        self.next_seq = 1
        payload_json = json.dumps({"type": "CHECKPOINT", "snapshot": snapshot}, sort_keys=True, separators=(",", ":"))
        crc = _crc32_hex(1, payload_json)
        self.storage.replace(f"1|{crc}|{payload_json}\n")
        self.next_seq = 2
        return 1
'''

_SAGA_LEDGER_STARTER = r'''"""Multi-account transactional ledger with two-phase holds and idempotency keys."""
import copy


class LedgerError(Exception):
    pass


class Ledger:
    def __init__(self, initial_balances: dict[str, int]):
        self.balances: dict[str, int] = dict(initial_balances)
        self.holds: dict[str, dict] = {}
        self.credits: dict[str, dict] = {}

    def available(self, account: str) -> int:
        if account not in self.balances:
            raise LedgerError(f"unknown account: {account}")
        held = sum(
            h["amount"] for h in self.holds.values()
            if h["account"] == account and h["status"] == "ACTIVE"
        )
        return self.balances[account] - held

    def reserve(self, account: str, amount: int, op_id: str) -> None:
        # BUG 3: Checks raw balance instead of available balance, and lacks op_id idempotency!
        if account not in self.balances or amount <= 0:
            raise LedgerError("invalid reserve")
        if self.balances[account] < amount:
            raise LedgerError("insufficient funds")
        self.holds[op_id] = {"account": account, "amount": amount, "status": "ACTIVE"}

    def commit_hold(self, op_id: str) -> None:
        # BUG 4: Double-deducts on repeated commit_hold and ignores RELEASED status!
        if op_id not in self.holds:
            raise LedgerError("unknown hold")
        h = self.holds[op_id]
        self.balances[h["account"]] -= h["amount"]
        h["status"] = "COMMITTED"

    def release_hold(self, op_id: str) -> None:
        if op_id not in self.holds:
            raise LedgerError("unknown hold")
        self.holds[op_id]["status"] = "RELEASED"

    def credit(self, account: str, amount: int, op_id: str) -> None:
        if account not in self.balances or amount <= 0:
            raise LedgerError("invalid credit")
        self.balances[account] += amount
        self.credits[op_id] = {"account": account, "amount": amount}

    def snapshot(self) -> dict:
        return {
            "balances": copy.deepcopy(self.balances),
            "holds": copy.deepcopy(self.holds),
            "credits": copy.deepcopy(self.credits),
        }

    def load_snapshot(self, snap: dict) -> None:
        self.balances = copy.deepcopy(snap["balances"])
        self.holds = copy.deepcopy(snap["holds"])
        self.credits = copy.deepcopy(snap["credits"])
'''

_SAGA_SM_STARTER = r'''"""Saga state machine enforcing legal transitions and LIFO compensation order."""


class InvalidTransitionError(Exception):
    pass


VALID_TRANSITIONS = {
    "PENDING": {"RUNNING", "COMPENSATING", "ABORTED"},
    "RUNNING": {"COMMIT_DECIDED", "COMPENSATING"},
    "COMMIT_DECIDED": {"COMMITTED"},
    "COMPENSATING": {"ABORTED"},
    "COMMITTED": set(),
    "ABORTED": set(),
}


class SagaState:
    def __init__(self, saga_id: str, status: str = "PENDING", error: str | None = None):
        self.saga_id = saga_id
        self.status = status
        self.completed_steps: list[dict] = []
        self.compensated_steps: list[str] = []
        self.error = error

    def transition(self, new_status: str) -> None:
        # BUG 5a: Does not enforce VALID_TRANSITIONS!
        self.status = new_status

    def record_step(self, step_id: str, op_id: str, action: dict) -> None:
        if not any(s["step_id"] == step_id for s in self.completed_steps):
            self.completed_steps.append({"step_id": step_id, "op_id": op_id, "action": dict(action)})

    def steps_to_compensate(self) -> list[dict]:
        # BUG 5b: Returns forward (FIFO) order and does not filter already-compensated steps!
        return list(self.completed_steps)

    def mark_compensated(self, step_id: str) -> None:
        if step_id not in self.compensated_steps:
            self.compensated_steps.append(step_id)
'''

_SAGA_COORD_STARTER = r'''"""Distributed Saga Coordinator tying WAL, Ledger, and SagaState together."""
from ledger import Ledger, LedgerError
from state_machine import SagaState
from wal import WriteAheadLog


class SagaCoordinator:
    def __init__(self, initial_balances: dict[str, int], wal: WriteAheadLog):
        self.initial_balances = dict(initial_balances)
        self.wal = wal
        self.ledger = Ledger(initial_balances)
        self.sagas: dict[str, SagaState] = {}
        self.compensation_log: list[tuple[str, str]] = []

    def execute_saga(self, saga_id: str, steps: list[dict], fail_on_step: str | None = None) -> dict:
        # BUG 6: No saga idempotency, mutates ledger before WAL, leaks holds on failure!
        st = SagaState(saga_id)
        self.sagas[saga_id] = st
        st.transition("RUNNING")
        self.wal.append({"type": "SAGA_BEGIN", "saga_id": saga_id, "steps": steps})
        for step in steps:
            if fail_on_step == step["step_id"]:
                st.transition("ABORTED")
                st.error = f"injected failure at {step['step_id']}"
                return {"saga_id": saga_id, "status": "ABORTED", "error": st.error}
            hold_op = f"{saga_id}:{step['step_id']}:hold"
            try:
                self.ledger.reserve(step["from"], step["amount"], hold_op)
            except LedgerError as exc:
                st.transition("ABORTED")
                st.error = str(exc)
                return {"saga_id": saga_id, "status": "ABORTED", "error": st.error}
            st.record_step(step["step_id"], hold_op, step)
            self.wal.append({
                "type": "STEP_RESERVED",
                "saga_id": saga_id,
                "step_id": step["step_id"],
                "op_id": hold_op,
                "step": step,
            })
        st.transition("COMMIT_DECIDED")
        self.wal.append({"type": "SAGA_COMMIT_DECISION", "saga_id": saga_id})
        for done in st.completed_steps:
            step = done["action"]
            credit_op = f"{saga_id}:{done['step_id']}:credit"
            self.ledger.commit_hold(done["op_id"])
            self.ledger.credit(step["to"], step["amount"], credit_op)
            self.wal.append({
                "type": "STEP_COMMITTED",
                "saga_id": saga_id,
                "step_id": done["step_id"],
                "hold_op": done["op_id"],
                "credit_op": credit_op,
                "to": step["to"],
                "amount": step["amount"],
            })
        st.transition("COMMITTED")
        self.wal.append({"type": "SAGA_COMMITTED", "saga_id": saga_id})
        return {"saga_id": saga_id, "status": "COMMITTED", "error": None}

    def recover(self) -> dict:
        # BUG 6b: Incomplete recovery — ignores presumed-abort, roll-forward, and checkpoints!
        self.ledger = Ledger(self.initial_balances)
        self.sagas = {}
        self.compensation_log = []
        self.wal.read_records()
        return {"rolled_forward": 0, "aborted": 0, "committed_total": 0, "aborted_total": 0}

    def checkpoint(self) -> int:
        snap = {"ledger": self.ledger.snapshot(), "finalized_sagas": {}}
        return self.wal.checkpoint(snap, [])
'''


def _saga_visible_harness(seed: int) -> str:
    b0 = 500 + (seed - 900) * 15
    return f"""import json
from wal import DiskBuffer, WriteAheadLog
from coordinator import SagaCoordinator

passed = 0
total = 2
init = {{"A": {b0}, "B": 200, "C": 100}}
buf = DiskBuffer()
wal = WriteAheadLog(buf)
coord = SagaCoordinator(init, wal)

# 1. Happy-path multi-step saga + saga-level idempotency on replay
r1 = coord.execute_saga("s1", [
    {{"step_id": "st1", "from": "A", "to": "B", "amount": 150}},
    {{"step_id": "st2", "from": "B", "to": "C", "amount": 50}},
])
r1_dup = coord.execute_saga("s1", [
    {{"step_id": "st1", "from": "A", "to": "B", "amount": 150}},
    {{"step_id": "st2", "from": "B", "to": "C", "amount": 50}},
])
if (r1["status"] == "COMMITTED" and r1_dup["status"] == "COMMITTED"
        and coord.ledger.balances == {{"A": {b0 - 150}, "B": 300, "C": 150}}):
    passed += 1

# 2. Mid-saga failure releases prior holds in strict LIFO order
r2 = coord.execute_saga("s2", [
    {{"step_id": "p1", "from": "A", "to": "B", "amount": 100}},
    {{"step_id": "p2", "from": "B", "to": "C", "amount": 80}},
    {{"step_id": "p3", "from": "C", "to": "A", "amount": 9999}},
])
if (r2["status"] == "ABORTED"
        and coord.compensation_log == [("s2", "p2"), ("s2", "p1")]
        and coord.ledger.available("A") == {b0 - 150}
        and coord.ledger.available("B") == 300):
    passed += 1

print(json.dumps({{"ok": passed == total, "passed": passed, "total": total}}))
"""


def _saga_hidden_harness(seed: int) -> str:
    b0 = 600 + (seed - 900) * 15
    return f"""import json
from wal import DiskBuffer, WriteAheadLog, WalCorruptionError, CrashInjectedError
from ledger import Ledger, LedgerError
from state_machine import SagaState, InvalidTransitionError
from coordinator import SagaCoordinator

passed = 0
total = 7

# 1. Ledger available-balance hold overdraft guard + op_id idempotency + commit/release conflict guards
try:
    lg = Ledger({{"A": 100, "B": 50}})
    lg.reserve("A", 60, "op1")
    lg.reserve("A", 60, "op1")  # idempotent
    overdraft_blocked = False
    try:
        lg.reserve("A", 50, "op2")  # only 40 available!
    except LedgerError:
        overdraft_blocked = True
    lg.commit_hold("op1")
    lg.commit_hold("op1")  # idempotent
    rel_after_commit = False
    try:
        lg.release_hold("op1")
    except LedgerError:
        rel_after_commit = True
    lg.reserve("A", 30, "op3")
    lg.release_hold("op3")
    lg.release_hold("op3")  # idempotent
    com_after_rel = False
    try:
        lg.commit_hold("op3")
    except LedgerError:
        com_after_rel = True
    lg.credit("B", 25, "cr1")
    lg.credit("B", 25, "cr1")  # idempotent
    if (overdraft_blocked and rel_after_commit and com_after_rel
            and lg.balances == {{"A": 40, "B": 75}} and lg.available("A") == 40):
        passed += 1
except Exception:
    pass

# 2. State machine illegal transition enforcement + LIFO skipping already-compensated steps
try:
    sm = SagaState("sx")
    sm.transition("RUNNING")
    sm.record_step("s1", "op1", {{"from": "A", "to": "B", "amount": 10}})
    sm.record_step("s2", "op2", {{"from": "B", "to": "C", "amount": 20}})
    sm.record_step("s3", "op3", {{"from": "C", "to": "A", "amount": 30}})
    sm.mark_compensated("s3")
    rem = [x["step_id"] for x in sm.steps_to_compensate()]
    sm.transition("COMMIT_DECIDED")
    sm.transition("COMMITTED")
    bad_tr = False
    try:
        sm.transition("ABORTED")
    except InvalidTransitionError:
        bad_tr = True
    if rem == ["s2", "s1"] and bad_tr:
        passed += 1
except Exception:
    pass

# 3. WAL CRC32: torn trailing record truncated cleanly, mid-log bitflip raises WalCorruptionError
try:
    buf = DiskBuffer()
    w = WriteAheadLog(buf)
    w.append({{"type": "A", "v": 1}})
    w.append({{"type": "B", "v": 2}})
    good_data = buf.data
    buf.data = good_data + '3|deadbeef|{{"type":"PARTIAL"'
    recs = w.read_records()
    torn_ok = len(recs) == 2 and buf.data == good_data and w.next_seq == 3
    # Flip a character in line 1 (non-trailing)
    lines = good_data.splitlines(keepends=True)
    corrupt_line1 = lines[0].replace('"v":1', '"v":9')
    buf2 = DiskBuffer(initial=corrupt_line1 + lines[1])
    w2 = WriteAheadLog(buf2)
    mid_caught = False
    try:
        w2.read_records()
    except WalCorruptionError:
        mid_caught = True
    if torn_ok and mid_caught:
        passed += 1
except Exception:
    pass

# 4. Presumed-Abort Recovery: crash BEFORE SAGA_COMMIT_DECISION + torn tail -> recover() rolls back in LIFO!
try:
    init = {{"A": {b0}, "B": 200, "C": 100}}
    buf = DiskBuffer(crash_after=3)  # allows SAGA_BEGIN + 2 STEP_RESERVED, crashes on 3rd STEP_RESERVED!
    c1 = SagaCoordinator(init, WriteAheadLog(buf))
    crashed = False
    try:
        c1.execute_saga("s_abort", [
            {{"step_id": "k1", "from": "A", "to": "B", "amount": 100}},
            {{"step_id": "k2", "from": "A", "to": "C", "amount": 120}},
            {{"step_id": "k3", "from": "B", "to": "C", "amount": 50}},
        ])
    except CrashInjectedError:
        crashed = True
    # Also append a torn half-written WAL tail!
    buf.data += '4|00000000|{{"type":"STEP_RES'
    buf.crash_after = None
    c2 = SagaCoordinator(init, WriteAheadLog(buf))
    rec = c2.recover()
    # Second recover() must be completely idempotent!
    rec2 = c2.recover()
    if (crashed and rec["aborted"] == 1 and rec["rolled_forward"] == 0
            and c2.ledger.balances == init
            and c2.ledger.available("A") == {b0}
            and c2.sagas["s_abort"].status == "ABORTED"
            and rec2["aborted"] == 0 and rec2["rolled_forward"] == 0):
        passed += 1
except Exception:
    pass

# 5. Roll-Forward Recovery: crash AFTER SAGA_COMMIT_DECISION (mid step-commit!) -> recover() finishes all commits!
try:
    init = {{"A": {b0}, "B": 200, "C": 100}}
    # 1 SAGA_BEGIN + 2 STEP_RESERVED + 1 SAGA_COMMIT_DECISION + 1 STEP_COMMITTED = 5 writes -> crash before 2nd STEP_COMMITTED!
    buf = DiskBuffer(crash_after=5)
    c1 = SagaCoordinator(init, WriteAheadLog(buf))
    crashed = False
    try:
        c1.execute_saga("s_rf", [
            {{"step_id": "r1", "from": "A", "to": "B", "amount": 100}},
            {{"step_id": "r2", "from": "B", "to": "C", "amount": 75}},
        ])
    except CrashInjectedError:
        crashed = True
    buf.crash_after = None
    c2 = SagaCoordinator(init, WriteAheadLog(buf))
    rec = c2.recover()
    # Replaying already-committed saga_id after recovery must be a no-op!
    rep = c2.execute_saga("s_rf", [
        {{"step_id": "r1", "from": "A", "to": "B", "amount": 100}},
        {{"step_id": "r2", "from": "B", "to": "C", "amount": 75}},
    ])
    if (crashed and rec["rolled_forward"] == 1 and rec["aborted"] == 0
            and rep["status"] == "COMMITTED"
            and c2.ledger.balances == {{"A": {b0 - 100}, "B": 225, "C": 175}}
            and c2.ledger.available("A") == {b0 - 100}):
        passed += 1
except Exception:
    pass

# 6. Checkpoint compaction preserves monotonic seqs, finalized idempotency, AND active in-doubt sagas!
try:
    init = {{"A": {b0}, "B": 200, "C": 100}}
    buf = DiskBuffer()
    w = WriteAheadLog(buf)
    c = SagaCoordinator(init, w)
    c.execute_saga("s_done", [{{"step_id": "d1", "from": "A", "to": "B", "amount": 50}}])
    prev_max = w.next_seq - 1
    ckpt_seq = c.checkpoint()
    seq_mono = ckpt_seq > prev_max and w.next_seq > ckpt_seq
    # Run another saga after checkpoint, then recover into a brand-new coordinator
    c.execute_saga("s_after", [{{"step_id": "a1", "from": "B", "to": "C", "amount": 30}}])
    c_new = SagaCoordinator(init, WriteAheadLog(buf))
    c_new.recover()
    # Replaying s_done after checkpoint+recover MUST still be idempotent!
    dup = c_new.execute_saga("s_done", [{{"step_id": "d1", "from": "A", "to": "B", "amount": 50}}])
    if (seq_mono and dup["status"] == "COMMITTED"
            and c_new.ledger.balances == {{"A": {b0 - 50}, "B": 220, "C": 130}}):
        passed += 1
except Exception:
    pass

# 7. Crash mid-compensation (after 1 of 2 steps compensated) -> recover() compensates ONLY the remaining step!
try:
    init = {{"A": {b0}, "B": 200, "C": 100}}
    # 1 SAGA_BEGIN + 2 STEP_RESERVED + 1 SAGA_COMPENSATING + 1 STEP_COMPENSATED (for k2) = 5 writes -> crash before k1 compensated!
    buf = DiskBuffer(crash_after=5)
    c1 = SagaCoordinator(init, WriteAheadLog(buf))
    crashed = False
    try:
        c1.execute_saga("s_half_comp", [
            {{"step_id": "k1", "from": "A", "to": "B", "amount": 90}},
            {{"step_id": "k2", "from": "B", "to": "C", "amount": 60}},
            {{"step_id": "k3", "from": "C", "to": "A", "amount": 10}},
        ], fail_on_step="k3")
    except CrashInjectedError:
        crashed = True
    buf.crash_after = None
    pre_recs = WriteAheadLog(DiskBuffer(buf.data)).read_records()
    c2 = SagaCoordinator(init, WriteAheadLog(buf))
    rec = c2.recover()
    post_recs = WriteAheadLog(DiskBuffer(buf.data)).read_records()
    new_comp_steps = [r["step_id"] for _, r in post_recs[len(pre_recs):] if r.get("type") == "STEP_COMPENSATED"]
    if (crashed and rec["aborted"] == 1
            and new_comp_steps == ["k1"]
            and c2.sagas["s_half_comp"].status == "ABORTED"
            and c2.sagas["s_half_comp"].compensated_steps == ["k2", "k1"]
            and c2.compensation_log in ([("s_half_comp", "k1")], [("s_half_comp", "k2"), ("s_half_comp", "k1")])
            and c2.ledger.balances == init
            and c2.ledger.available("A") == {b0}
            and c2.ledger.available("B") == 200):
        passed += 1
except Exception:
    pass

print(json.dumps({{"ok": passed == total, "passed": passed, "total": total}}))
"""


def _make_distributed_saga_case(r, b, cal=False):
    seed_id = (930 if cal else 910) + b
    tag = ("cal-" if cal else "") + ("wal-presumed-abort" if b == 0 else "ckpt-roll-forward")
    hdr = "# [cal]\n" if cal else ""
    files = {
        "README_SPEC.md": ("<!-- [cal] -->\n" if cal else "") + _SAGA_README,
        "wal.py": hdr + _SAGA_WAL_STARTER,
        "ledger.py": hdr + _SAGA_LEDGER_STARTER,
        "state_machine.py": hdr + _SAGA_SM_STARTER,
        "coordinator.py": hdr + _SAGA_COORD_STARTER,
    }
    prompt = (
        f"Terminal-Bench Multi-File Distributed Systems Debugging [{tag}] (`wal.py`, `ledger.py`, `state_machine.py`, `coordinator.py`):\n"
        "Inspect `README_SPEC.md` and all four Python modules in this workspace.\n"
        "There are 6 coupled bugs spanning the WAL framing/CRC32/torn-tail/checkpoint layer, the two-phase idempotent ledger, "
        "the saga transition/LIFO state machine, and the WAL-before-apply / presumed-abort / roll-forward coordinator.\n"
        "Fix all 4 Python files (pure Python stdlib only — `json`, `zlib`, `copy`, etc.; no `os`/`open`/`pathlib`) "
        "so both visible checks and hidden crash-recovery, mid-log corruption, double-recovery, and checkpoint compaction tests pass.\n"
        "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` once ready."
    )
    spec = {
        "lang": "python",
        "mode": "ml_eval",
        "solution_file": "coordinator.py",
        "files": files,
        "readonly": ["README_SPEC.md"],
        "editable": ["wal.py", "ledger.py", "state_machine.py", "coordinator.py"],
        "visible_harness": _saga_visible_harness(seed_id),
        "hidden_harness": _saga_hidden_harness(seed_id),
        "visible_tests": 2,
        "total_tests": 7,
        "max_agent_turns": 8,
    }
    return dict(kind="agent_repo", prompt=prompt, gold=None, spec=spec)


@_reg("extreme", "tb_distributed_saga", "agentic_tools", "agentic_tools", "python")
def tb_distributed_saga(r, b, d):
    return _make_distributed_saga_case(r, b, cal=False)


@_reg("extreme_cal", "cal_tb_distributed_saga", "agentic_tools", "agentic_tools", "python")
def cal_tb_distributed_saga(r, b, d):
    return _make_distributed_saga_case(r, b, cal=True)
