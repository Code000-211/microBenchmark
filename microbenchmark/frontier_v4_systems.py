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
