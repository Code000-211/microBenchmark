"""End-to-end verification of all v3 polyglot coding (C++20, Rust, Go, TS, Python, SQL),
DeepRSI-style ML & kernel optimization tasks, mini-swe-agent `agent_repo` harness,
streaming SSE LoopGuard, and new frontier reasoning/tools/math/safety/vision families.
"""
import base64
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from microbenchmark.agent_harness import _run_workspace_eval
from microbenchmark.cases import dump, grade
from microbenchmark.code_exec import evaluate_code
from microbenchmark.dataset import generate
from microbenchmark.html_report import render_report_html
from microbenchmark.leaderboard import build_submission, render_leaderboard_html
from microbenchmark.loop_guard import LoopGuard
from microbenchmark.metrics import scores
from microbenchmark.polyglot_exec import check_env
from microbenchmark.runner import http_client, rollout


def _run_agent_patch(case, patches):
    """Drive the real `run_agent_repo` tool loop: list_files -> write_file(s) -> run_check -> submit."""
    turn = {"i": 0}
    items = list(patches.items())

    def fake_complete(messages, tools, seed, cap):
        ti = turn["i"]
        turn["i"] += 1
        if ti == 0:
            return {"content": "", "tool_calls": [
                {"id": "c0", "type": "function", "function": {"name": "list_files", "arguments": "{}"}},
            ]}, "tool_calls", {"prompt_tokens": 10, "completion_tokens": 5}
        if ti == 1:
            tcalls = [
                {"id": f"w{k}", "type": "function",
                 "function": {"name": "write_file", "arguments": json.dumps({"path": p, "content": src})}}
                for k, (p, src) in enumerate(items)
            ]
            return {"content": "", "tool_calls": tcalls}, "tool_calls", {"prompt_tokens": 20, "completion_tokens": 40}
        if ti == 2:
            return {"content": "", "tool_calls": [
                {"id": "chk", "type": "function", "function": {"name": "run_check", "arguments": "{}"}},
            ]}, "tool_calls", {"prompt_tokens": 30, "completion_tokens": 5}
        return {"content": "", "tool_calls": [
            {"id": "sub", "type": "function", "function": {"name": "submit", "arguments": "{}"}},
        ]}, "tool_calls", {"prompt_tokens": 40, "completion_tokens": 5}

    return rollout(case, 42, fake_complete, allow_exec=True)


class TestV3PolyglotAndML(unittest.TestCase):
    def test_check_env_reports_all_six_languages(self):
        env = check_env()
        self.assertEqual(set(env.keys()), {"python", "sql", "cpp", "rust", "go", "typescript"})
        self.assertTrue(env["python"]["available"])
        self.assertTrue(env["sql"]["available"])

    def test_node_ts_version_gate_and_preflight(self):
        from unittest import mock
        from microbenchmark import polyglot_exec as pe
        from microbenchmark.runner import rollout

        self.assertEqual(pe._parse_node_version("v18.19.1"), (18, 19, 1))
        self.assertEqual(pe._parse_node_version("v22.23.4"), (22, 23, 4))
        self.assertIsNone(pe._parse_node_version("unknown"))

        self.assertIn("--experimental-strip-types", pe._node_ts_flags((22, 6, 0)))
        self.assertIn("--experimental-strip-types", pe._node_ts_flags((22, 17, 9)))
        self.assertIn("--experimental-strip-types", pe._node_ts_flags((23, 5, 0)))
        self.assertEqual(pe._node_ts_flags((22, 18, 0)), [])
        self.assertEqual(pe._node_ts_flags((23, 6, 0)), [])
        self.assertEqual(pe._node_ts_flags((24, 0, 0)), [])

        # Simulated Ubuntu 24.04 apt nodejs v18.19.1 must report typescript unavailable.
        with mock.patch.object(pe.shutil, "which", return_value="/usr/bin/node"), \
             mock.patch.object(pe, "_probe_tool", return_value={"available": True, "path": "/usr/bin/node", "version": "v18.19.1"}):
            info = pe._probe_node_ts(use_cache=False)
            self.assertFalse(info["available"])
            self.assertEqual(info["version"], "v18.19.1")
            self.assertIn("22.6", info["error"])

        # eval_ts must emit toolchain_unsupported (never a silent SyntaxError) on Node v18.
        bad_node = {"available": False, "path": "/usr/bin/node", "version": "v18.19.1", "ts_flags": [], "error": "Node.js >= 22.6 required (found v18.19.1)"}
        with mock.patch.object(pe, "_probe_node_ts", return_value=bad_node):
            res = pe.eval_ts({"harness": "console.log('{}');", "total_tests": 1}, "export const x = 1;")
            self.assertFalse(res["ok"])
            self.assertTrue(res["error"].startswith("toolchain_unsupported:"))

        # preflight_toolchains must raise loudly on v5 manifest when TypeScript is unavailable.
        v5_cases = list(generate("v5", seed=42, pairs=1))
        self.assertEqual(pe.required_toolchains(v5_cases), {"cpp", "go", "python", "rust", "sql", "typescript"})
        broken_env = {k: {"available": True, "version": "ok"} for k in ("python", "sql", "cpp", "rust", "go")}
        broken_env["typescript"] = bad_node
        with self.assertRaises(RuntimeError) as ctx:
            pe.preflight_toolchains(v5_cases, env=broken_env)
        self.assertIn("typescript", str(ctx.exception))
        self.assertIn("v18.19.1", str(ctx.exception))

        # Python-only subset should pass even if TypeScript is broken.
        py_cases = [c for c in v5_cases if c.get("language") == "python"]
        pe.preflight_toolchains(py_cases, env=broken_env)

        # rollout must promote toolchain_unsupported into row["error"] so report() refuses to publish a fake 0.
        ts_case = [c for c in v5_cases if c.get("family") == "opt_ts_ast_opt"][0]
        def fake_complete(_msgs, _tools, _seed, _cap):
            return {"content": "```ts\nexport function optimize(e: any) { return e; }\n```", "tool_calls": []}, "stop", {"prompt_tokens": 10, "completion_tokens": 10}
        with mock.patch.object(pe, "_probe_node_ts", return_value=bad_node):
            row = rollout(ts_case, 42, fake_complete, allow_exec=True)
            self.assertIsNotNone(row["error"])
            self.assertTrue(row["error"].startswith("toolchain_unsupported:"))

    @unittest.skip("Retired v3.0-v3.2 families (v4.0 families verified in tests/test_v4_frontier.py)")
    def test_cpp20_sbo_and_robin_hood_references(self):
        env = check_env()
        if not env["cpp"]["available"]:
            self.skipTest("g++ not installed")
        c0, c1 = list(generate("extreme", seed=2026, pairs=1, families=["cpp_sbo_hashmap"]))

        ref_smallvec = r'''#pragma once
#include <algorithm>
#include <cstddef>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

template<typename T, size_t N = 4>
class SmallVector {
    alignas(T) unsigned char inline_buf_[N * sizeof(T)];
    T* data_;
    size_t size_ = 0;
    size_t cap_ = N;

    T* inline_ptr() noexcept { return std::launder(reinterpret_cast<T*>(inline_buf_)); }
    const T* inline_ptr() const noexcept { return std::launder(reinterpret_cast<const T*>(inline_buf_)); }
    static T* alloc_raw(size_t n) { return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{alignof(T)})); }
    static void free_raw(T* p) noexcept { ::operator delete(p, std::align_val_t{alignof(T)}); }
    static void destroy_range(T* p, size_t n) noexcept { for (size_t i = n; i-- > 0;) p[i].~T(); }
    template<typename U>
    static void construct_move_or_copy(T* dst, U& src) {
        if constexpr (std::is_nothrow_move_constructible_v<T> || !std::is_copy_constructible_v<T>) ::new (dst) T(std::move(src));
        else ::new (dst) T(static_cast<const T&>(src));
    }

public:
    SmallVector() noexcept : data_(inline_ptr()), size_(0), cap_(N) {}
    ~SmallVector() { destroy_range(data_, size_); if (!is_inline()) free_raw(data_); }

    SmallVector(const SmallVector& o) : data_(inline_ptr()), size_(0), cap_(N) {
        if (o.size_ > N) { data_ = alloc_raw(o.size_); cap_ = o.size_; }
        try { for (size_t i = 0; i < o.size_; ++i) { ::new (data_ + i) T(o.data_[i]); ++size_; } }
        catch (...) { destroy_range(data_, size_); if (!is_inline()) free_raw(data_); data_ = inline_ptr(); size_ = 0; cap_ = N; throw; }
    }
    SmallVector(SmallVector&& o) noexcept(std::is_nothrow_move_constructible_v<T>) : data_(inline_ptr()), size_(0), cap_(N) {
        if (!o.is_inline()) { data_ = o.data_; size_ = o.size_; cap_ = o.cap_; o.data_ = o.inline_ptr(); o.size_ = 0; o.cap_ = N; }
        else if constexpr (std::is_nothrow_move_constructible_v<T>) {
            for (size_t i = 0; i < o.size_; ++i) { ::new (data_ + i) T(std::move(o.data_[i])); ++size_; }
            o.clear();
        } else {
            try { for (size_t i = 0; i < o.size_; ++i) { ::new (data_ + i) T(std::move(o.data_[i])); ++size_; } }
            catch (...) { destroy_range(data_, size_); size_ = 0; throw; }
            o.clear();
        }
    }
    SmallVector& operator=(const SmallVector& o) {
        if (this == &o) return *this;
        size_t ncap = std::max(N, o.size_); T* nb = alloc_raw(ncap); size_t built = 0;
        try { for (size_t i = 0; i < o.size_; ++i) { ::new (nb + i) T(o.data_[i]); ++built; } }
        catch (...) { destroy_range(nb, built); free_raw(nb); throw; }
        destroy_range(data_, size_); if (!is_inline()) free_raw(data_);
        data_ = nb; size_ = o.size_; cap_ = ncap; return *this;
    }
    SmallVector& operator=(SmallVector&& o) noexcept(std::is_nothrow_move_constructible_v<T>) {
        if (this == &o) return *this;
        if (!o.is_inline()) {
            destroy_range(data_, size_); if (!is_inline()) free_raw(data_);
            data_ = o.data_; size_ = o.size_; cap_ = o.cap_; o.data_ = o.inline_ptr(); o.size_ = 0; o.cap_ = N;
        } else {
            destroy_range(data_, size_); if (!is_inline()) { free_raw(data_); data_ = inline_ptr(); cap_ = N; }
            size_ = 0;
            if constexpr (std::is_nothrow_move_constructible_v<T>) {
                for (size_t i = 0; i < o.size_; ++i) { ::new (data_ + i) T(std::move(o.data_[i])); ++size_; }
            } else {
                try { for (size_t i = 0; i < o.size_; ++i) { ::new (data_ + i) T(std::move(o.data_[i])); ++size_; } }
                catch (...) { destroy_range(data_, size_); size_ = 0; throw; }
            }
            o.clear();
        }
        return *this;
    }
    size_t size() const noexcept { return size_; }
    size_t capacity() const noexcept { return cap_; }
    bool empty() const noexcept { return size_ == 0; }
    bool is_inline() const noexcept { return data_ == inline_ptr(); }
    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    T& operator[](size_t i) noexcept { return data_[i]; }
    const T& operator[](size_t i) const noexcept { return data_[i]; }
    T& back() noexcept { return data_[size_ - 1]; }
    const T& back() const noexcept { return data_[size_ - 1]; }
    T* begin() noexcept { return data_; }
    T* end() noexcept { return data_ + size_; }
    const T* begin() const noexcept { return data_; }
    const T* end() const noexcept { return data_ + size_; }
    void clear() noexcept { destroy_range(data_, size_); size_ = 0; }
    void pop_back() noexcept { if (size_ > 0) { --size_; data_[size_].~T(); } }
    void reserve(size_t new_cap) {
        if (new_cap <= cap_) return;
        T* nb = alloc_raw(new_cap); size_t built = 0;
        try { for (size_t i = 0; i < size_; ++i) { construct_move_or_copy(nb + i, data_[i]); ++built; } }
        catch (...) { destroy_range(nb, built); free_raw(nb); throw; }
        destroy_range(data_, size_); if (!is_inline()) free_raw(data_);
        data_ = nb; cap_ = new_cap;
    }
    template<typename... Args>
    T& emplace_back(Args&&... args) {
        if (size_ < cap_) { ::new (data_ + size_) T(std::forward<Args>(args)...); return data_[size_++]; }
        size_t new_cap = cap_ * 2; T* nb = alloc_raw(new_cap); size_t built = 0; bool ok_new = false;
        try {
            ::new (nb + size_) T(std::forward<Args>(args)...); ok_new = true;
            for (size_t i = 0; i < size_; ++i) { construct_move_or_copy(nb + i, data_[i]); ++built; }
        } catch (...) { destroy_range(nb, built); if (ok_new) nb[size_].~T(); free_raw(nb); throw; }
        destroy_range(data_, size_); if (!is_inline()) free_raw(data_);
        data_ = nb; cap_ = new_cap; return data_[size_++];
    }
    void push_back(const T& val) { emplace_back(val); }
    void push_back(T&& val) { emplace_back(std::move(val)); }
    T* insert(const T* pos, const T* first, const T* last) {
        size_t idx = static_cast<size_t>(pos - data_); size_t count = static_cast<size_t>(last - first);
        if (count == 0) return data_ + idx;
        size_t new_size = size_ + count; size_t new_cap = std::max(cap_, new_size);
        T* nb = alloc_raw(new_cap); size_t built = 0;
        try {
            for (size_t i = 0; i < idx; ++i) { construct_move_or_copy(nb + built, data_[i]); ++built; }
            for (const T* p = first; p != last; ++p) { ::new (nb + built) T(*p); ++built; }
            for (size_t i = idx; i < size_; ++i) { construct_move_or_copy(nb + built, data_[i]); ++built; }
        } catch (...) { destroy_range(nb, built); free_raw(nb); throw; }
        destroy_range(data_, size_); if (!is_inline()) free_raw(data_);
        data_ = nb; size_ = new_size; cap_ = new_cap; return data_ + idx;
    }
    T* erase(const T* first, const T* last) {
        size_t i0 = static_cast<size_t>(first - data_); size_t i1 = static_cast<size_t>(last - data_);
        size_t count = i1 - i0; if (count == 0) return data_ + i0;
        for (size_t i = i1; i < size_; ++i) data_[i - count] = std::move(data_[i]);
        for (size_t i = size_ - count; i < size_; ++i) data_[i].~T();
        size_ -= count; return data_ + i0;
    }
};
'''
        r0 = evaluate_code(c0, ref_smallvec)
        self.assertTrue(r0["ok"], r0)
        self.assertEqual((r0["passed"], r0["total"]), (8, 8))

        ref_robin = r'''#pragma once
#include <cstddef>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

template<typename K, typename V>
class RobinMap {
    struct Entry {
        K key;
        V val;
        size_t dist;
    };
    std::vector<std::optional<Entry>> slots_;
    size_t size_ = 0;

    static size_t next_pow2(size_t n) {
        size_t c = 8;
        while (c < n) c <<= 1;
        return c;
    }

    void rehash(size_t new_cap) {
        std::vector<std::optional<Entry>> old = std::move(slots_);
        slots_.clear();
        slots_.resize(new_cap);
        size_ = 0;
        for (auto& sl : old) {
            if (sl.has_value()) {
                insert_or_assign(std::move(sl->key), std::move(sl->val));
            }
        }
    }

public:
    RobinMap() = default;
    RobinMap(const RobinMap&) = delete;
    RobinMap& operator=(const RobinMap&) = delete;
    RobinMap(RobinMap&& o) noexcept : slots_(std::move(o.slots_)), size_(o.size_) { o.size_ = 0; }
    RobinMap& operator=(RobinMap&& o) noexcept {
        if (this != &o) { slots_ = std::move(o.slots_); size_ = o.size_; o.size_ = 0; }
        return *this;
    }

    size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }
    size_t capacity() const noexcept { return slots_.size(); }

    void clear() noexcept {
        for (auto& sl : slots_) sl.reset();
        size_ = 0;
    }

    void reserve(size_t n) {
        size_t need = next_pow2((n * 4) / 3 + 2);
        if (need > slots_.size()) rehash(need);
    }

    bool insert_or_assign(K key, V val) {
        if (slots_.empty() || (size_ + 1) * 4 > slots_.size() * 3) {
            rehash(slots_.empty() ? 8 : slots_.size() * 2);
        }
        const size_t mask = slots_.size() - 1;
        size_t idx = std::hash<K>{}(key) & mask;
        size_t dist = 0;
        while (true) {
            auto& sl = slots_[idx];
            if (!sl.has_value()) {
                sl.emplace(Entry{std::move(key), std::move(val), dist});
                ++size_;
                return true;
            }
            if (sl->key == key) {
                sl->val = std::move(val);
                return false;
            }
            if (sl->dist < dist) {
                std::swap(key, sl->key);
                std::swap(val, sl->val);
                std::swap(dist, sl->dist);
            }
            idx = (idx + 1) & mask;
            ++dist;
        }
    }

    V* find(const K& key) noexcept {
        if (slots_.empty()) return nullptr;
        const size_t mask = slots_.size() - 1;
        size_t idx = std::hash<K>{}(key) & mask;
        size_t dist = 0;
        while (true) {
            auto& sl = slots_[idx];
            if (!sl.has_value() || sl->dist < dist) return nullptr;
            if (sl->key == key) return &sl->val;
            idx = (idx + 1) & mask;
            ++dist;
        }
    }

    const V* find(const K& key) const noexcept {
        return const_cast<RobinMap*>(this)->find(key);
    }

    bool erase(const K& key) {
        if (slots_.empty()) return false;
        const size_t mask = slots_.size() - 1;
        size_t idx = std::hash<K>{}(key) & mask;
        size_t dist = 0;
        while (true) {
            auto& sl = slots_[idx];
            if (!sl.has_value() || sl->dist < dist) return false;
            if (sl->key == key) break;
            idx = (idx + 1) & mask;
            ++dist;
        }
        // Backward-shift deletion (no tombstones!)
        size_t cur = idx;
        while (true) {
            size_t nxt = (cur + 1) & mask;
            if (!slots_[nxt].has_value() || slots_[nxt]->dist == 0) {
                slots_[cur].reset();
                break;
            }
            slots_[cur].emplace(Entry{std::move(slots_[nxt]->key), std::move(slots_[nxt]->val), slots_[nxt]->dist - 1});
            cur = nxt;
        }
        --size_;
        return true;
    }
};
'''
        r1 = evaluate_code(c1, ref_robin)
        self.assertTrue(r1["ok"], r1)
        self.assertEqual((r1["passed"], r1["total"]), (7, 7))

    @unittest.skip("Retired v3.0-v3.2 families (v4.0 families verified in tests/test_v4_frontier.py)")
    def test_cpp20_agent_repo_debug_loop(self):
        if not check_env()["cpp"]["available"]:
            self.skipTest("g++ not installed")
        c0, c1 = list(generate("extreme", seed=2026, pairs=1, families=["cpp_repo_debug"]))
        # Starter code must fail hidden tests
        self.assertFalse(_run_workspace_eval(c0["spec"], c0["spec"]["files"], hidden=True)["ok"])
        self.assertFalse(_run_workspace_eval(c1["spec"], c1["spec"]["files"], hidden=True)["ok"])

        fix_bt = c0["spec"]["files"]["btree.hpp"].replace(
            "        auto cur = node;\n        if (cur->is_leaf) {\n            auto it = std::lower_bound",
            "        auto cur = node->clone();\n        if (cur->is_leaf) {\n            auto it = std::lower_bound",
        ).replace(
            "            right->is_leaf = true;\n            right->keys.assign(cur->keys.begin() + static_cast<ptrdiff_t>(mid + 1), cur->keys.end());\n            right->vals.assign(cur->vals.begin() + static_cast<ptrdiff_t>(mid + 1), cur->vals.end());",
            "            right->is_leaf = true;\n            right->keys.assign(cur->keys.begin() + static_cast<ptrdiff_t>(mid), cur->keys.end());\n            right->vals.assign(cur->vals.begin() + static_cast<ptrdiff_t>(mid), cur->vals.end());",
        ).replace(
            "        right->is_leaf = false;\n        right->keys.assign(cur->keys.begin() + static_cast<ptrdiff_t>(mid), cur->keys.end());",
            "        right->is_leaf = false;\n        right->keys.assign(cur->keys.begin() + static_cast<ptrdiff_t>(mid + 1), cur->keys.end());",
        ).replace(
            "    std::shared_ptr<Page> erase_rec(const std::shared_ptr<Page>& node, int64_t key, bool& removed) {\n        auto cur = node;",
            "    std::shared_ptr<Page> erase_rec(const std::shared_ptr<Page>& node, int64_t key, bool& removed) {\n        auto cur = node->clone();",
        ).replace(
            "if (node->keys[i] >= lo && node->keys[i] < hi)",
            "if (node->keys[i] >= lo && node->keys[i] <= hi)",
        )
        fix_wal = r'''#pragma once
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>
namespace cowkv {
enum class WalOp : uint8_t { PUT = 1, DEL = 2, COMMIT = 3, ABORT = 4 };
struct WalRecord { uint64_t tx_id = 0; WalOp op = WalOp::PUT; int64_t key = 0; int64_t val = 0; };
class WalLog {
    std::vector<uint8_t> bytes_;
    static constexpr uint32_t MAGIC = 0x57414C31u;
    static constexpr size_t REC_SIZE = 33;
    static uint32_t compute_crc(const uint8_t* data, size_t n) { uint32_t h = 2166136261u; for (size_t i = 0; i < n; ++i) { h ^= data[i]; h *= 16777619u; } return h; }
    template<typename T> static void put_le(uint8_t* dst, T v) { std::memcpy(dst, &v, sizeof(T)); }
    template<typename T> static T get_le(const uint8_t* src) { T v{}; std::memcpy(&v, src, sizeof(T)); return v; }
public:
    void append(const WalRecord& rec) {
        uint8_t buf[REC_SIZE]{}; put_le<uint32_t>(buf, MAGIC); put_le<uint64_t>(buf+4, rec.tx_id);
        buf[12] = static_cast<uint8_t>(rec.op); put_le<int64_t>(buf+13, rec.key); put_le<int64_t>(buf+21, rec.val);
        put_le<uint32_t>(buf+29, compute_crc(buf, 29)); bytes_.insert(bytes_.end(), buf, buf+REC_SIZE);
    }
    std::vector<uint8_t>& raw_bytes() { return bytes_; }
    const std::vector<uint8_t>& raw_bytes() const { return bytes_; }
    std::vector<WalRecord> committed_ops() const {
        std::vector<WalRecord> out; std::unordered_map<uint64_t, std::vector<WalRecord>> pending; size_t off = 0;
        while (off + REC_SIZE <= bytes_.size()) {
            const uint8_t* p = bytes_.data() + off;
            if (get_le<uint32_t>(p) != MAGIC || get_le<uint32_t>(p+29) != compute_crc(p, 29)) break;
            WalRecord rec{get_le<uint64_t>(p+4), static_cast<WalOp>(p[12]), get_le<int64_t>(p+13), get_le<int64_t>(p+21)};
            if (rec.op == WalOp::PUT || rec.op == WalOp::DEL) pending[rec.tx_id].push_back(rec);
            else if (rec.op == WalOp::COMMIT) { auto it = pending.find(rec.tx_id); if (it != pending.end()) { out.insert(out.end(), it->second.begin(), it->second.end()); pending.erase(it); } }
            else if (rec.op == WalOp::ABORT) pending.erase(rec.tx_id);
            else break;
            off += REC_SIZE;
        }
        return out;
    }
};
}
'''
        row0 = _run_agent_patch(c0, {"btree.hpp": fix_bt, "wal.hpp": fix_wal})
        self.assertTrue(row0["ok"], row0["steps"][-1].get("exec"))

        fix_gc = r'''#pragma once
#include "heap.hpp"
namespace gcvm {
class Collector {
public:
    static void mark_obj(Obj* o) {
        if (!o || o->marked) return;
        o->marked = true;
        if (o->kind == ObjKind::PAIR) { auto* p = static_cast<ObjPair*>(o); mark_val(p->car); mark_val(p->cdr); }
        else if (o->kind == ObjKind::CELL) mark_val(static_cast<ObjCell*>(o)->slot);
        else if (o->kind == ObjKind::CLOSURE) { for (ObjCell* uv : static_cast<ObjClosure*>(o)->upvals) mark_obj(uv); }
    }
    static void mark_val(const Value& v) { if (v.tag == Value::Tag::OBJ && v.as_obj) mark_obj(v.as_obj); }
    static size_t sweep(Heap& heap) {
        size_t freed = 0; Obj** pp = &heap.objects;
        while (*pp) {
            Obj* cur = *pp;
            if (cur->marked) { cur->marked = false; pp = &cur->next; }
            else { *pp = cur->next; delete cur; --heap.live; ++freed; }
        }
        return freed;
    }
};
}
'''
        fix_vm = c1["spec"]["files"]["vm.hpp"].replace(
            "        for (const auto& kv : globals_) Collector::mark_val(kv.second);\n    }",
            "        for (const auto& kv : globals_) Collector::mark_val(kv.second);\n        for (const auto& fr : frames_) Collector::mark_obj(fr.closure);\n    }",
        ).replace(
            "                case Op::CONCAT: {\n                    auto b = stack_.back(); stack_.pop_back();\n                    auto a = stack_.back(); stack_.pop_back();\n                    auto* sb = static_cast<ObjStr*>(b.as_obj);\n                    auto* sa = static_cast<ObjStr*>(a.as_obj);\n                    auto* res = heap_.alloc<ObjStr>(sa->data + sb->data);\n                    stack_.push_back(Value::make_obj(res));\n                    break;\n                }",
            "                case Op::CONCAT: {\n                    auto* sb = static_cast<ObjStr*>(stack_[stack_.size()-1].as_obj);\n                    auto* sa = static_cast<ObjStr*>(stack_[stack_.size()-2].as_obj);\n                    std::string s = sa->data + sb->data;\n                    auto* res = heap_.alloc<ObjStr>(std::move(s));\n                    stack_.pop_back(); stack_.pop_back();\n                    stack_.push_back(Value::make_obj(res));\n                    break;\n                }",
        ).replace(
            "                case Op::CONS: {\n                    auto cdr = stack_.back(); stack_.pop_back();\n                    auto car = stack_.back(); stack_.pop_back();\n                    auto* p = heap_.alloc<ObjPair>(car, cdr);\n                    stack_.push_back(Value::make_obj(p));\n                    break;\n                }",
            "                case Op::CONS: {\n                    Value cdr = stack_[stack_.size()-1]; Value car = stack_[stack_.size()-2];\n                    auto* p = heap_.alloc<ObjPair>(car, cdr);\n                    stack_.pop_back(); stack_.pop_back();\n                    stack_.push_back(Value::make_obj(p));\n                    break;\n                }",
        ).replace(
            "                case Op::MAKE_CELL: {\n                    auto v = stack_.back(); stack_.pop_back();\n                    auto* c = heap_.alloc<ObjCell>(v);\n                    stack_.push_back(Value::make_obj(c));\n                    break;\n                }",
            "                case Op::MAKE_CELL: {\n                    Value v = stack_.back();\n                    auto* c = heap_.alloc<ObjCell>(v);\n                    stack_.back() = Value::make_obj(c);\n                    break;\n                }",
        ).replace(
            "                case Op::MAKE_CLOSURE: {\n                    size_t n_uv = static_cast<size_t>(ins.b);\n                    std::vector<ObjCell*> uvs(n_uv);\n                    for (size_t i = n_uv; i-- > 0;) {\n                        uvs[i] = static_cast<ObjCell*>(stack_.back().as_obj);\n                        stack_.pop_back();\n                    }\n                    auto* cl = heap_.alloc<ObjClosure>(static_cast<int>(ins.a), std::move(uvs));\n                    stack_.push_back(Value::make_obj(cl));\n                    break;\n                }",
            "                case Op::MAKE_CLOSURE: {\n                    size_t n_uv = static_cast<size_t>(ins.b);\n                    std::vector<ObjCell*> uvs(n_uv);\n                    for (size_t i = 0; i < n_uv; ++i) uvs[i] = static_cast<ObjCell*>(stack_[stack_.size()-n_uv+i].as_obj);\n                    auto* cl = heap_.alloc<ObjClosure>(static_cast<int>(ins.a), std::move(uvs));\n                    stack_.resize(stack_.size() - n_uv);\n                    stack_.push_back(Value::make_obj(cl));\n                    break;\n                }",
        )
        row1 = _run_agent_patch(c1, {"gc.hpp": fix_gc, "vm.hpp": fix_vm})
        self.assertTrue(row1["ok"], row1["steps"][-1].get("exec"))

    @unittest.skip("Retired v3.0-v3.2 families (v4.0 families verified in tests/test_v4_frontier.py)")
    def test_rust_zerocopy_arena_and_agent_repos(self):
        if not check_env()["rust"]["available"]:
            self.skipTest("rustc not installed")
        c0, c1 = list(generate("extreme", seed=2026, pairs=1, families=["rust_lifetimes_arena"]))

        ref_pikevm = r'''#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegexError { pub msg: String }
#[derive(Debug, Clone)]
enum Expr {
    Empty, Any, Lit(char), Class { neg: bool, ranges: Vec<(char, char)> },
    AnchorStart, AnchorEnd, Concat(Vec<Expr>), Alt(Box<Expr>, Box<Expr>),
    Group(usize, Box<Expr>), Repeat { inner: Box<Expr>, min: usize, max: Option<usize>, greedy: bool },
}
struct Parser { chars: Vec<char>, pos: usize, groups: usize }
impl Parser {
    fn new(p: &str) -> Self { Self { chars: p.chars().collect(), pos: 0, groups: 0 } }
    fn peek(&self) -> Option<char> { self.chars.get(self.pos).copied() }
    fn next(&mut self) -> Option<char> { let c = self.peek()?; self.pos += 1; Some(c) }
    fn err(&self, s: &str) -> RegexError { RegexError { msg: s.to_string() } }
    fn parse(&mut self) -> Result<Expr, RegexError> { let e = self.parse_alt()?; if self.pos != self.chars.len() { return Err(self.err("trailing")); } Ok(e) }
    fn parse_alt(&mut self) -> Result<Expr, RegexError> {
        let mut lhs = self.parse_concat()?;
        while self.peek() == Some('|') { self.next(); let rhs = self.parse_concat()?; lhs = Expr::Alt(Box::new(lhs), Box::new(rhs)); }
        Ok(lhs)
    }
    fn parse_concat(&mut self) -> Result<Expr, RegexError> {
        let mut items = Vec::new();
        while let Some(c) = self.peek() { if c == ')' || c == '|' { break; } items.push(self.parse_quant()?); }
        Ok(if items.is_empty() { Expr::Empty } else if items.len() == 1 { items.pop().unwrap() } else { Expr::Concat(items) })
    }
    fn parse_quant(&mut self) -> Result<Expr, RegexError> {
        let mut atom = self.parse_atom()?;
        while let Some(c) = self.peek() {
            let (min, max) = match c { '*' => (0, None), '+' => (1, None), '?' => (0, Some(1)), _ => break };
            if matches!(atom, Expr::AnchorStart | Expr::AnchorEnd) { return Err(self.err("quant anchor")); }
            self.next();
            let greedy = if self.peek() == Some('?') { self.next(); false } else { true };
            atom = Expr::Repeat { inner: Box::new(atom), min, max, greedy };
        }
        Ok(atom)
    }
    fn parse_atom(&mut self) -> Result<Expr, RegexError> {
        let c = self.next().ok_or_else(|| self.err("eof"))?;
        match c {
            '*' | '+' | '?' => Err(self.err("dangling quant")),
            '.' => Ok(Expr::Any), '^' => Ok(Expr::AnchorStart), '$' => Ok(Expr::AnchorEnd),
            '\\' => Ok(Expr::Lit(self.next().ok_or_else(|| self.err("trailing \\"))?)),
            '(' => { self.groups += 1; let gid = self.groups; let inner = self.parse_alt()?; if self.next() != Some(')') { return Err(self.err("unclosed (")); } Ok(Expr::Group(gid, Box::new(inner))) }
            '[' => self.parse_class(),
            ')' => Err(self.err("unmatched )")),
            other => Ok(Expr::Lit(other)),
        }
    }
    fn parse_class(&mut self) -> Result<Expr, RegexError> {
        let neg = if self.peek() == Some('^') { self.next(); true } else { false };
        let mut ranges = Vec::new(); let mut first = true;
        while let Some(c) = self.next() {
            if c == ']' && !first { return Ok(Expr::Class { neg, ranges }); }
            first = false;
            let lo = if c == '\\' { self.next().ok_or_else(|| self.err("esc"))? } else { c };
            if self.peek() == Some('-') && self.chars.get(self.pos + 1).copied() != Some(']') {
                self.next();
                let r = self.next().ok_or_else(|| self.err("range"))?;
                let hi = if r == '\\' { self.next().ok_or_else(|| self.err("esc"))? } else { r };
                if lo > hi { return Err(self.err("bad range")); }
                ranges.push((lo, hi));
            } else { ranges.push((lo, lo)); }
        }
        Err(self.err("unclosed ["))
    }
}
#[derive(Debug, Clone)]
enum Inst { Any, Lit(char), Class(bool, Vec<(char, char)>), Start, End, Split(usize, usize), Jmp(usize), Save(usize), Match }
fn compile(expr: &Expr, prog: &mut Vec<Inst>) {
    match expr {
        Expr::Empty => {} Expr::Any => prog.push(Inst::Any), Expr::Lit(c) => prog.push(Inst::Lit(*c)),
        Expr::Class { neg, ranges } => prog.push(Inst::Class(*neg, ranges.clone())),
        Expr::AnchorStart => prog.push(Inst::Start), Expr::AnchorEnd => prog.push(Inst::End),
        Expr::Concat(v) => for e in v { compile(e, prog); },
        Expr::Group(gid, inner) => { prog.push(Inst::Save(2 * gid)); compile(inner, prog); prog.push(Inst::Save(2 * gid + 1)); }
        Expr::Alt(a, b) => {
            let sp = prog.len(); prog.push(Inst::Split(0, 0)); let l1 = prog.len(); compile(a, prog);
            let jmp = prog.len(); prog.push(Inst::Jmp(0)); let l2 = prog.len(); compile(b, prog);
            let end = prog.len(); prog[sp] = Inst::Split(l1, l2); prog[jmp] = Inst::Jmp(end);
        }
        Expr::Repeat { inner, min, max, greedy } => match (*min, *max) {
            (0, Some(1)) => { let sp = prog.len(); prog.push(Inst::Split(0, 0)); let body = prog.len(); compile(inner, prog); let end = prog.len(); prog[sp] = if *greedy { Inst::Split(body, end) } else { Inst::Split(end, body) }; }
            (0, None) => { let sp = prog.len(); prog.push(Inst::Split(0, 0)); let body = prog.len(); compile(inner, prog); prog.push(Inst::Jmp(sp)); let end = prog.len(); prog[sp] = if *greedy { Inst::Split(body, end) } else { Inst::Split(end, body) }; }
            (1, None) => { let body = prog.len(); compile(inner, prog); let sp = prog.len(); prog.push(if *greedy { Inst::Split(body, sp + 1) } else { Inst::Split(sp + 1, body) }); }
            _ => {}
        },
    }
}
#[derive(Clone)]
struct Thread { pc: usize, saves: Vec<Option<usize>> }
fn add_thread(prog: &[Inst], list: &mut Vec<Thread>, visited: &mut [u32], gen: u32, pc: usize, saves: Vec<Option<usize>>, pos: usize, text_len: usize) {
    if visited[pc] == gen { return; }
    visited[pc] = gen;
    match prog[pc] {
        Inst::Jmp(t) => add_thread(prog, list, visited, gen, t, saves, pos, text_len),
        Inst::Split(a, b) => { add_thread(prog, list, visited, gen, a, saves.clone(), pos, text_len); add_thread(prog, list, visited, gen, b, saves, pos, text_len); }
        Inst::Save(slot) => { let mut s2 = saves; s2[slot] = Some(pos); add_thread(prog, list, visited, gen, pc + 1, s2, pos, text_len); }
        Inst::Start => { if pos == 0 { add_thread(prog, list, visited, gen, pc + 1, saves, pos, text_len); } }
        Inst::End => { if pos == text_len { add_thread(prog, list, visited, gen, pc + 1, saves, pos, text_len); } }
        _ => list.push(Thread { pc, saves }),
    }
}
pub fn regex_find<'a>(pattern: &str, text: &'a str) -> Result<Option<Vec<Option<&'a str>>>, RegexError> {
    let mut parser = Parser::new(pattern);
    let ast = parser.parse()?;
    let n_groups = parser.groups; let n_slots = (n_groups + 1) * 2;
    let mut prog = vec![Inst::Split(3, 1), Inst::Any, Inst::Jmp(0), Inst::Save(0)];
    compile(&ast, &mut prog);
    prog.push(Inst::Save(1)); prog.push(Inst::Match);
    let mut cur = Vec::new(); let mut nxt = Vec::new();
    let mut visited = vec![0u32; prog.len()]; let mut gen: u32 = 1; let text_len = text.len();
    add_thread(&prog, &mut cur, &mut visited, gen, 0, vec![None; n_slots], 0, text_len);
    let mut best: Option<Vec<Option<usize>>> = None;
    let mut positions: Vec<(usize, Option<(char, usize)>)> = text.char_indices().map(|(i, ch)| (i, Some((ch, i + ch.len_utf8())))).collect();
    positions.push((text_len, None));
    for (_bp, opt_ch) in positions {
        gen += 1; nxt.clear();
        for th in cur.drain(..) {
            match &prog[th.pc] {
                Inst::Match => { best = Some(th.saves); break; }
                Inst::Any => if let Some((_, np)) = opt_ch { add_thread(&prog, &mut nxt, &mut visited, gen, th.pc + 1, th.saves, np, text_len); }
                Inst::Lit(exp) => if let Some((ch, np)) = opt_ch { if ch == *exp { add_thread(&prog, &mut nxt, &mut visited, gen, th.pc + 1, th.saves, np, text_len); } }
                Inst::Class(neg, ranges) => if let Some((ch, np)) = opt_ch { if ranges.iter().any(|&(l, h)| ch >= l && ch <= h) != *neg { add_thread(&prog, &mut nxt, &mut visited, gen, th.pc + 1, th.saves, np, text_len); } }
                _ => {}
            }
        }
        std::mem::swap(&mut cur, &mut nxt);
        if cur.is_empty() { break; }
    }
    Ok(best.map(|s| (0..=n_groups).map(|g| match (s[2*g], s[2*g+1]) { (Some(a), Some(b)) => Some(&text[a..b]), _ => None }).collect()))
}
'''
        r0 = evaluate_code(c0, ref_pikevm)
        self.assertTrue(r0["ok"], r0)
        self.assertEqual((r0["passed"], r0["total"]), (8, 8))

        ref_rowhm = r'''use std::collections::{HashMap, HashSet};
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expr { Int(i64), Bool(bool), Var(String), Lam(String, Box<Expr>), App(Box<Expr>, Box<Expr>), Let(String, Box<Expr>, Box<Expr>), EmptyRec, Extend(String, Box<Expr>, Box<Expr>), Select(Box<Expr>, String), Restrict(Box<Expr>, String) }
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Type { Int, Bool, Var(usize), Fun(Box<Type>, Box<Type>), Record(Box<Row>) }
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Row { Empty, Var(usize), Extend { label: String, ty: Type, rest: Box<Row> } }
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypeError { UnboundVar(String), TypeMismatch, OccursCheck, MissingLabel(String) }
#[derive(Clone)]
struct Scheme { tvars: Vec<usize>, rvars: Vec<usize>, ty: Type }
struct Infer { next_id: usize, tsub: HashMap<usize, Type>, rsub: HashMap<usize, Row> }
impl Infer {
    fn new() -> Self { Self { next_id: 0, tsub: HashMap::new(), rsub: HashMap::new() } }
    fn fresh_t(&mut self) -> Type { let id = self.next_id; self.next_id += 1; Type::Var(id) }
    fn fresh_r(&mut self) -> Row { let id = self.next_id; self.next_id += 1; Row::Var(id) }
    fn apply_t(&self, t: &Type) -> Type {
        match t {
            Type::Int => Type::Int, Type::Bool => Type::Bool,
            Type::Var(v) => self.tsub.get(v).map_or(Type::Var(*v), |t2| self.apply_t(t2)),
            Type::Fun(a, b) => Type::Fun(Box::new(self.apply_t(a)), Box::new(self.apply_t(b))),
            Type::Record(r) => Type::Record(Box::new(self.apply_r(r))),
        }
    }
    fn apply_r(&self, r: &Row) -> Row {
        match r {
            Row::Empty => Row::Empty,
            Row::Var(v) => self.rsub.get(v).map_or(Row::Var(*v), |r2| self.apply_r(r2)),
            Row::Extend { label, ty, rest } => Row::Extend { label: label.clone(), ty: self.apply_t(ty), rest: Box::new(self.apply_r(rest)) },
        }
    }
    fn ftv_t(&self, t: &Type, tv: &mut HashSet<usize>, rv: &mut HashSet<usize>) {
        match self.apply_t(t) {
            Type::Int | Type::Bool => {} Type::Var(v) => { tv.insert(v); }
            Type::Fun(a, b) => { self.ftv_t(&a, tv, rv); self.ftv_t(&b, tv, rv); }
            Type::Record(r) => self.ftv_r(&r, tv, rv),
        }
    }
    fn ftv_r(&self, r: &Row, tv: &mut HashSet<usize>, rv: &mut HashSet<usize>) {
        match self.apply_r(r) {
            Row::Empty => {} Row::Var(v) => { rv.insert(v); }
            Row::Extend { ty, rest, .. } => { self.ftv_t(&ty, tv, rv); self.ftv_r(&rest, tv, rv); }
        }
    }
    fn row_tail_var(&self, r: &Row) -> Option<usize> {
        match self.apply_r(r) { Row::Empty => None, Row::Var(v) => Some(v), Row::Extend { rest, .. } => self.row_tail_var(&rest) }
    }
    fn bind_t(&mut self, v: usize, t: Type) -> Result<(), TypeError> {
        let t = self.apply_t(&t); if t == Type::Var(v) { return Ok(()); }
        let (mut tv, mut rv) = (HashSet::new(), HashSet::new()); self.ftv_t(&t, &mut tv, &mut rv);
        if tv.contains(&v) { return Err(TypeError::OccursCheck); }
        self.tsub.insert(v, t); Ok(())
    }
    fn bind_r(&mut self, v: usize, r: Row) -> Result<(), TypeError> {
        let r = self.apply_r(&r); if r == Row::Var(v) { return Ok(()); }
        let (mut tv, mut rv) = (HashSet::new(), HashSet::new()); self.ftv_r(&r, &mut tv, &mut rv);
        if rv.contains(&v) { return Err(TypeError::OccursCheck); }
        self.rsub.insert(v, r); Ok(())
    }
    fn unify_t(&mut self, a: &Type, b: &Type) -> Result<(), TypeError> {
        match (self.apply_t(a), self.apply_t(b)) {
            (Type::Int, Type::Int) | (Type::Bool, Type::Bool) => Ok(()),
            (Type::Var(v), t) | (t, Type::Var(v)) => self.bind_t(v, t),
            (Type::Fun(a1, r1), Type::Fun(a2, r2)) => { self.unify_t(&a1, &a2)?; self.unify_t(&r1, &r2) }
            (Type::Record(r1), Type::Record(r2)) => self.unify_r(&r1, &r2),
            _ => Err(TypeError::TypeMismatch),
        }
    }
    fn rewrite_row(&mut self, r: &Row, target: &str) -> Result<(Type, Row), TypeError> {
        match self.apply_r(r) {
            Row::Empty => Err(TypeError::MissingLabel(target.to_string())),
            Row::Var(rv) => {
                let ft = self.fresh_t(); let fr = self.fresh_r();
                self.bind_r(rv, Row::Extend { label: target.to_string(), ty: ft.clone(), rest: Box::new(fr.clone()) })?;
                Ok((ft, fr))
            }
            Row::Extend { label, ty, rest } => {
                if label == target { Ok((ty, *rest)) }
                else { let (ft, nr) = self.rewrite_row(&rest, target)?; Ok((ft, Row::Extend { label, ty, rest: Box::new(nr) })) }
            }
        }
    }
    fn unify_r(&mut self, r1: &Row, r2: &Row) -> Result<(), TypeError> {
        match (self.apply_r(r1), self.apply_r(r2)) {
            (Row::Empty, Row::Empty) => Ok(()),
            (Row::Var(v), r) | (r, Row::Var(v)) => self.bind_r(v, r),
            (Row::Extend { label, ty, rest }, r2) => {
                let t1 = self.row_tail_var(&rest); let t2 = self.row_tail_var(&r2);
                if t1.is_some() && t1 == t2 {
                    let mut has = false; let mut cur = &r2;
                    while let Row::Extend { label: l2, rest: nr, .. } = cur { if l2 == &label { has = true; break; } cur = nr; }
                    if !has { return Err(TypeError::OccursCheck); }
                }
                let (ty2, rest2) = self.rewrite_row(&r2, &label)?;
                self.unify_t(&ty, &ty2)?; self.unify_r(&rest, &rest2)
            }
            (Row::Empty, Row::Extend { label, .. }) => Err(TypeError::MissingLabel(label)),
        }
    }
    fn generalize(&self, env: &HashMap<String, Scheme>, ty: &Type) -> Scheme {
        let (mut tv, mut rv) = (HashSet::new(), HashSet::new()); self.ftv_t(ty, &mut tv, &mut rv);
        let (mut etv, mut erv) = (HashSet::new(), HashSet::new());
        for sc in env.values() {
            let (mut stv, mut srv) = (HashSet::new(), HashSet::new()); self.ftv_t(&sc.ty, &mut stv, &mut srv);
            for v in &sc.tvars { stv.remove(v); } for v in &sc.rvars { srv.remove(v); }
            etv.extend(stv); erv.extend(srv);
        }
        Scheme { tvars: tv.difference(&etv).copied().collect(), rvars: rv.difference(&erv).copied().collect(), ty: self.apply_t(ty) }
    }
    fn instantiate(&mut self, sc: &Scheme) -> Type {
        let tm: HashMap<usize, Type> = sc.tvars.iter().map(|&v| (v, self.fresh_t())).collect();
        let rm: HashMap<usize, Row> = sc.rvars.iter().map(|&v| (v, self.fresh_r())).collect();
        fn it(t: &Type, tm: &HashMap<usize, Type>, rm: &HashMap<usize, Row>) -> Type {
            match t {
                Type::Int => Type::Int, Type::Bool => Type::Bool,
                Type::Var(v) => tm.get(v).cloned().unwrap_or(Type::Var(*v)),
                Type::Fun(a, b) => Type::Fun(Box::new(it(a, tm, rm)), Box::new(it(b, tm, rm))),
                Type::Record(r) => Type::Record(Box::new(ir(r, tm, rm))),
            }
        }
        fn ir(r: &Row, tm: &HashMap<usize, Type>, rm: &HashMap<usize, Row>) -> Row {
            match r {
                Row::Empty => Row::Empty, Row::Var(v) => rm.get(v).cloned().unwrap_or(Row::Var(*v)),
                Row::Extend { label, ty, rest } => Row::Extend { label: label.clone(), ty: it(ty, tm, rm), rest: Box::new(ir(rest, tm, rm)) },
            }
        }
        it(&sc.ty, &tm, &rm)
    }
    fn infer(&mut self, env: &HashMap<String, Scheme>, expr: &Expr) -> Result<Type, TypeError> {
        match expr {
            Expr::Int(_) => Ok(Type::Int), Expr::Bool(_) => Ok(Type::Bool),
            Expr::Var(x) => { let sc = env.get(x).ok_or_else(|| TypeError::UnboundVar(x.clone()))?; Ok(self.instantiate(sc)) }
            Expr::Lam(x, body) => {
                let tv = self.fresh_t(); let mut e2 = env.clone();
                e2.insert(x.clone(), Scheme { tvars: vec![], rvars: vec![], ty: tv.clone() });
                let bt = self.infer(&e2, body)?; Ok(Type::Fun(Box::new(self.apply_t(&tv)), Box::new(bt)))
            }
            Expr::App(f, a) => {
                let ft = self.infer(env, f)?; let at = self.infer(env, a)?; let rt = self.fresh_t();
                self.unify_t(&ft, &Type::Fun(Box::new(at), Box::new(rt.clone())))?; Ok(self.apply_t(&rt))
            }
            Expr::Let(x, v, b) => {
                let vt = self.infer(env, v)?; let sc = self.generalize(env, &vt);
                let mut e2 = env.clone(); e2.insert(x.clone(), sc); self.infer(&e2, b)
            }
            Expr::EmptyRec => Ok(Type::Record(Box::new(Row::Empty))),
            Expr::Extend(label, val, rest) => {
                let vt = self.infer(env, val)?; let rt = self.infer(env, rest)?; let rv = self.fresh_r();
                self.unify_t(&rt, &Type::Record(Box::new(rv.clone())))?;
                Ok(Type::Record(Box::new(Row::Extend { label: label.clone(), ty: self.apply_t(&vt), rest: Box::new(self.apply_r(&rv)) })))
            }
            Expr::Select(rec, label) => {
                let rt = self.infer(env, rec)?; let ft = self.fresh_t(); let rv = self.fresh_r();
                self.unify_t(&rt, &Type::Record(Box::new(Row::Extend { label: label.clone(), ty: ft.clone(), rest: Box::new(rv) })))?;
                Ok(self.apply_t(&ft))
            }
            Expr::Restrict(rec, label) => {
                let rt = self.infer(env, rec)?; let ft = self.fresh_t(); let rv = self.fresh_r();
                self.unify_t(&rt, &Type::Record(Box::new(Row::Extend { label: label.clone(), ty: ft, rest: Box::new(rv.clone()) })))?;
                Ok(Type::Record(Box::new(self.apply_r(&rv))))
            }
        }
    }
}
pub fn infer_type(expr: &Expr) -> Result<Type, TypeError> { let mut eng = Infer::new(); let t = eng.infer(&HashMap::new(), expr)?; Ok(eng.apply_t(&t)) }
'''
        r1 = evaluate_code(c1, ref_rowhm)
        self.assertTrue(r1["ok"], r1)
        self.assertEqual((r1["passed"], r1["total"]), (8, 8))

        # Rust agent_repo tasks (v0 Raft-Lite, v1 StreamDecoder)
        rc0, rc1 = list(generate("extreme", seed=2026, pairs=1, families=["rust_repo_debug"]))
        self.assertFalse(_run_workspace_eval(rc0["spec"], rc0["spec"]["files"], hidden=True)["ok"])
        self.assertFalse(_run_workspace_eval(rc1["spec"], rc1["spec"]["files"], hidden=True)["ok"])

        fix_rlog = rc0["spec"]["files"]["log.rs"].replace(
            "        self.entries.truncate(prev_log_index);\n        self.entries.extend_from_slice(new_entries);",
            "        for (offset, entry) in new_entries.iter().enumerate() {\n            let idx = prev_log_index + 1 + offset;\n            if let Some(existing_term) = self.term_at(idx) {\n                if existing_term != entry.term {\n                    self.entries.truncate(idx - 1);\n                    self.entries.extend_from_slice(&new_entries[offset..]);\n                    break;\n                }\n            } else {\n                self.entries.extend_from_slice(&new_entries[offset..]);\n                break;\n            }\n        }",
        )
        fix_relect = rc0["spec"]["files"]["election.rs"].replace(
            "    let _ = cand_last_term;\n    cand_last_index >= log.last_index()",
            "    (cand_last_term, cand_last_index) >= (log.last_term(), log.last_index())",
        )
        fix_rnode = rc0["spec"]["files"]["node.rs"].replace(
            "            if has_quorum(count, self.total_nodes()) {\n                self.commit_index = n;\n            }",
            "            if self.log.term_at(n) == Some(self.current_term) && has_quorum(count, self.total_nodes()) {\n                self.commit_index = n;\n            }",
        ).replace(
            "        if msg_term > self.current_term {\n            self.current_term = msg_term;\n        }",
            "        if msg_term > self.current_term {\n            self.current_term = msg_term;\n            self.role = Role::Follower;\n            self.voted_for = None;\n            self.votes_received.clear();\n        }",
        ).replace(
            "            Rpc::AppendEntriesReply { term, success, match_index } => {\n                let _ = term;\n                if self.role != Role::Leader {\n                    return Vec::new();\n                }\n                if success {\n                    self.match_index.insert(env.from, match_index);\n                    self.next_index.insert(env.from, match_index + 1);\n                    self.advance_commit_index();\n                }\n                Vec::new()\n            }",
            "            Rpc::AppendEntriesReply { term, success, match_index } => {\n                if self.role != Role::Leader || term != self.current_term {\n                    return Vec::new();\n                }\n                if success {\n                    let cur_m = *self.match_index.get(&env.from).unwrap_or(&0);\n                    if match_index > cur_m {\n                        self.match_index.insert(env.from, match_index);\n                        self.next_index.insert(env.from, match_index + 1);\n                        self.advance_commit_index();\n                    }\n                    Vec::new()\n                } else {\n                    let cur_next = *self.next_index.get(&env.from).unwrap_or(&1);\n                    let new_next = if cur_next > 1 { cur_next - 1 } else { 1 };\n                    self.next_index.insert(env.from, new_next);\n                    vec![self.make_append_entries(env.from)]\n                }\n            }",
        )
        self.assertTrue(_run_agent_patch(rc0, {"log.rs": fix_rlog, "election.rs": fix_relect, "node.rs": fix_rnode})["ok"])

        fix_dec = rc1["spec"]["files"]["decoder.rs"].replace(
            """        if self.buf.len() < 6 {
            return Ok(None);
        }
        if self.buf[0] != 0xAB || self.buf[1] != 0xCD {
            return Err(DecodeError::BadMagic);
        }
        let kind = self.buf[2];
        let len = ((self.buf[3] as usize) << 8) | (self.buf[4] as usize);
        if len > self.max_payload {
            return Err(DecodeError::FrameTooLarge);
        }
        if self.buf.len() < 5 + len {
            return Ok(None);
        }
        let payload = self.buf[5..5 + len].to_vec();
        let crc = self.buf[5 + len];
        let mut calc = kind ^ self.buf[3] ^ self.buf[4];
        for &b in &payload {
            calc ^= b;
        }
        self.buf.drain(..5 + len);""",
            """        if self.buf.len() < 2 {
            return Ok(None);
        }
        if self.buf[0] != 0xAB || self.buf[1] != 0xCD {
            return Err(DecodeError::BadMagic);
        }
        if self.buf.len() < 5 {
            return Ok(None);
        }
        let kind = self.buf[2];
        let len = ((self.buf[3] as usize) << 8) | (self.buf[4] as usize);
        if len > self.max_payload {
            return Err(DecodeError::FrameTooLarge);
        }
        if self.buf.len() < 6 + len {
            return Ok(None);
        }
        let payload = self.buf[5..5 + len].to_vec();
        let crc = self.buf[5 + len];
        let mut calc = kind ^ self.buf[3] ^ self.buf[4];
        for &b in &payload {
            calc ^= b;
        }
        self.buf.drain(..6 + len);""",
        )
        self.assertTrue(_run_agent_patch(rc1, {"decoder.rs": fix_dec})["ok"])

    @unittest.skip("Retired v3.0-v3.2 families (v4.0 families verified in tests/test_v4_frontier.py)")
    def test_go_concurrency_race_and_agent_repos(self):
        if not check_env()["go"]["available"]:
            self.skipTest("go not installed")
        import random as _rand
        from microbenchmark import polyglot_go_ts as _pgt
        c0 = _pgt.go_concurrency_race(_rand.Random(2026), 0, 0)
        c1 = _pgt.go_concurrency_race(_rand.Random(2026), 1, 0)

        ref_fj = r'''package bench

import (
	"context"
	"errors"
	"fmt"
	"sync"
)

type task struct {
	ctx context.Context
	fn  func(context.Context, *ForkJoinPool) (int, error)
	fut *Future
}

type Future struct {
	pool *ForkJoinPool
	done chan struct{}
	once sync.Once
	val  int
	err  error
}

func (f *Future) complete(val int, err error) {
	f.once.Do(func() {
		f.val = val
		f.err = err
		close(f.done)
	})
}

type ForkJoinPool struct {
	mu      sync.Mutex
	cond    *sync.Cond
	queue   []*task
	closed  bool
	workers int
	wg      sync.WaitGroup
}

func NewForkJoinPool(workers int) *ForkJoinPool {
	if workers <= 0 {
		workers = 1
	}
	p := &ForkJoinPool{workers: workers}
	p.cond = sync.NewCond(&p.mu)
	p.wg.Add(workers)
	for i := 0; i < workers; i++ {
		go p.worker()
	}
	return p
}

func (p *ForkJoinPool) runTask(t *task) {
	defer func() {
		if r := recover(); r != nil {
			t.fut.complete(0, fmt.Errorf("panic: %v", r))
			p.mu.Lock()
			p.cond.Broadcast()
			p.mu.Unlock()
		}
	}()
	v, err := t.fn(t.ctx, p)
	t.fut.complete(v, err)
	p.mu.Lock()
	p.cond.Broadcast()
	p.mu.Unlock()
}

func (p *ForkJoinPool) popLocked() *task {
	n := len(p.queue)
	if n == 0 {
		return nil
	}
	t := p.queue[n-1]
	p.queue = p.queue[:n-1]
	return t
}

func (p *ForkJoinPool) worker() {
	defer p.wg.Done()
	for {
		p.mu.Lock()
		for len(p.queue) == 0 && !p.closed {
			p.cond.Wait()
		}
		if len(p.queue) == 0 && p.closed {
			p.mu.Unlock()
			return
		}
		t := p.popLocked()
		p.mu.Unlock()
		if t != nil {
			p.runTask(t)
		}
	}
}

func (p *ForkJoinPool) Submit(ctx context.Context, fn func(context.Context, *ForkJoinPool) (int, error)) *Future {
	f := &Future{pool: p, done: make(chan struct{})}
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		f.complete(0, errors.New("pool closed"))
		return f
	}
	p.queue = append(p.queue, &task{ctx: ctx, fn: fn, fut: f})
	p.cond.Broadcast()
	p.mu.Unlock()
	return f
}

func (f *Future) Await(ctx context.Context) (int, error) {
	select {
	case <-f.done:
		return f.val, f.err
	default:
	}
	stop := context.AfterFunc(ctx, func() {
		f.pool.mu.Lock()
		f.pool.cond.Broadcast()
		f.pool.mu.Unlock()
	})
	defer stop()
	for {
		select {
		case <-f.done:
			return f.val, f.err
		case <-ctx.Done():
			return 0, ctx.Err()
		default:
		}
		f.pool.mu.Lock()
		t := f.pool.popLocked()
		if t != nil {
			f.pool.mu.Unlock()
			f.pool.runTask(t)
			continue
		}
		select {
		case <-f.done:
			f.pool.mu.Unlock()
			return f.val, f.err
		case <-ctx.Done():
			f.pool.mu.Unlock()
			return 0, ctx.Err()
		default:
		}
		f.pool.cond.Wait()
		f.pool.mu.Unlock()
	}
}

func (p *ForkJoinPool) Close() {
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return
	}
	p.closed = true
	p.cond.Broadcast()
	p.mu.Unlock()
	p.wg.Wait()
}
'''
        r0 = evaluate_code(c0, ref_fj)
        self.assertTrue(r0["ok"], r0)

        ref_lease = r'''package bench

import (
	"context"
	"sync"
)

type Lease struct {
	Resource  string
	Owner     string
	Token     uint64
	ExpiresAt int64
}

type WatchEvent struct {
	Kind     string
	Resource string
	Owner    string
	Token    uint64
	Value    int64
}

type LeaseMgr struct {
	mu       sync.Mutex
	now      func() int64
	nextTok  uint64
	leases   map[string]Lease
	highTok  map[string]uint64
	values   map[string]int64
	watchers map[string][]chan WatchEvent
}

func NewLeaseMgr(now func() int64) *LeaseMgr {
	return &LeaseMgr{
		now:      now,
		leases:   make(map[string]Lease),
		highTok:  make(map[string]uint64),
		values:   make(map[string]int64),
		watchers: make(map[string][]chan WatchEvent),
	}
}

func (m *LeaseMgr) emitLocked(ev WatchEvent) {
	for _, ch := range m.watchers[ev.Resource] {
		select {
		case ch <- ev:
		default:
		}
	}
}

func (m *LeaseMgr) Watch(ctx context.Context, resource string) <-chan WatchEvent {
	ch := make(chan WatchEvent, 32)
	m.mu.Lock()
	if ctx.Err() != nil {
		m.mu.Unlock()
		close(ch)
		return ch
	}
	m.watchers[resource] = append(m.watchers[resource], ch)
	m.mu.Unlock()
	go func() {
		<-ctx.Done()
		m.mu.Lock()
		list := m.watchers[resource]
		for i, c := range list {
			if c == ch {
				m.watchers[resource] = append(list[:i], list[i+1:]...)
				close(ch)
				break
			}
		}
		m.mu.Unlock()
	}()
	return ch
}

func (m *LeaseMgr) Acquire(resource, owner string, ttlMs int64) (Lease, bool) {
	if ttlMs <= 0 {
		return Lease{}, false
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	t := m.now()
	if cur, ok := m.leases[resource]; ok && t < cur.ExpiresAt {
		return Lease{}, false
	}
	m.nextTok++
	l := Lease{Resource: resource, Owner: owner, Token: m.nextTok, ExpiresAt: t + ttlMs}
	m.leases[resource] = l
	m.emitLocked(WatchEvent{Kind: "acquire", Resource: resource, Owner: owner, Token: l.Token})
	return l, true
}

func (m *LeaseMgr) Renew(resource, owner string, token uint64, ttlMs int64) (Lease, bool) {
	if ttlMs <= 0 {
		return Lease{}, false
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	t := m.now()
	cur, ok := m.leases[resource]
	if !ok || t >= cur.ExpiresAt || cur.Owner != owner || cur.Token != token {
		return Lease{}, false
	}
	cur.ExpiresAt = t + ttlMs
	m.leases[resource] = cur
	m.emitLocked(WatchEvent{Kind: "renew", Resource: resource, Owner: owner, Token: token})
	return cur, true
}

func (m *LeaseMgr) Release(resource, owner string, token uint64) bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	t := m.now()
	cur, ok := m.leases[resource]
	if !ok || t >= cur.ExpiresAt || cur.Owner != owner || cur.Token != token {
		return false
	}
	delete(m.leases, resource)
	m.emitLocked(WatchEvent{Kind: "release", Resource: resource, Owner: owner, Token: token})
	return true
}

func (m *LeaseMgr) CommitWrite(resource string, token uint64, value int64) bool {
	if token == 0 {
		return false
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	t := m.now()
	cur, ok := m.leases[resource]
	if !ok || t >= cur.ExpiresAt || cur.Token != token || token < m.highTok[resource] {
		return false
	}
	m.highTok[resource] = token
	m.values[resource] = value
	m.emitLocked(WatchEvent{Kind: "write", Resource: resource, Owner: cur.Owner, Token: token, Value: value})
	return true
}

func (m *LeaseMgr) ReadValue(resource string) (int64, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	v, ok := m.values[resource]
	return v, ok
}
'''
        r1 = evaluate_code(c1, ref_lease)
        self.assertTrue(r1["ok"], r1)

        # Go agent_repo tasks
        gr0, gr1 = list(generate("extreme", seed=2026, pairs=1, families=["go_repo_debug"]))
        self.assertFalse(_run_workspace_eval(gr0["spec"], gr0["spec"]["files"], hidden=True)["ok"])
        self.assertFalse(_run_workspace_eval(gr1["spec"], gr1["spec"]["files"], hidden=True)["ok"])

        fix_limiter = r'''package bench

import "sync"

type bucket struct {
	tokens     float64
	lastRefill int64
}

type KeyLimiter struct {
	mu         sync.Mutex
	clock      *Clock
	ratePerSec int64
	burst      int64
	buckets    map[string]*bucket
}

func NewKeyLimiter(clock *Clock, ratePerSec, burst int64) *KeyLimiter {
	if ratePerSec <= 0 {
		ratePerSec = 1
	}
	if burst <= 0 {
		burst = 1
	}
	return &KeyLimiter{
		clock:      clock,
		ratePerSec: ratePerSec,
		burst:      burst,
		buckets:    make(map[string]*bucket),
	}
}

func (l *KeyLimiter) Allow(key string) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	now := l.clock.Now()
	b, ok := l.buckets[key]
	if !ok {
		b = &bucket{tokens: float64(l.burst), lastRefill: now}
		l.buckets[key] = b
	}
	elapsed := now - b.lastRefill
	if elapsed > 0 {
		b.tokens += float64(elapsed) * float64(l.ratePerSec) / 1000.0
		if b.tokens > float64(l.burst) {
			b.tokens = float64(l.burst)
		}
		b.lastRefill = now
	}
	if b.tokens < 1.0 {
		return false
	}
	b.tokens -= 1.0
	return true
}
'''
        fix_shard = r'''package bench

import (
	"container/list"
	"sync"
)

type cacheItem struct {
	key       string
	val       int64
	expiresAt int64
}

type EvictCallback func(key string, val int64)

type cacheShard struct {
	mu      sync.Mutex
	cap     int
	clock   *Clock
	onEvict EvictCallback
	ll      *list.List
	items   map[string]*list.Element
}

func newCacheShard(cap int, clock *Clock, onEvict EvictCallback) *cacheShard {
	if cap <= 0 {
		cap = 1
	}
	return &cacheShard{
		cap:     cap,
		clock:   clock,
		onEvict: onEvict,
		ll:      list.New(),
		items:   make(map[string]*list.Element),
	}
}

func (s *cacheShard) get(key string) (int64, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	el, ok := s.items[key]
	if !ok {
		return 0, false
	}
	it := el.Value.(*cacheItem)
	now := s.clock.Now()
	if it.expiresAt > 0 && now >= it.expiresAt {
		s.ll.Remove(el)
		delete(s.items, key)
		return 0, false
	}
	s.ll.MoveToFront(el)
	return it.val, true
}

func (s *cacheShard) set(key string, val int64, ttlMs int64) {
	var evKey string
	var evVal int64
	evicted := false

	s.mu.Lock()
	now := s.clock.Now()
	var exp int64
	if ttlMs > 0 {
		exp = now + ttlMs
	}
	if el, ok := s.items[key]; ok {
		it := el.Value.(*cacheItem)
		it.val = val
		it.expiresAt = exp
		s.ll.MoveToFront(el)
		s.mu.Unlock()
		return
	}
	if s.ll.Len() >= s.cap {
		for el := s.ll.Back(); el != nil; {
			prev := el.Prev()
			it := el.Value.(*cacheItem)
			if it.expiresAt > 0 && now >= it.expiresAt {
				s.ll.Remove(el)
				delete(s.items, it.key)
			}
			el = prev
		}
	}
	if s.ll.Len() >= s.cap {
		back := s.ll.Back()
		if back != nil {
			ev := back.Value.(*cacheItem)
			s.ll.Remove(back)
			delete(s.items, ev.key)
			evKey = ev.key
			evVal = ev.val
			evicted = true
		}
	}
	el := s.ll.PushFront(&cacheItem{key: key, val: val, expiresAt: exp})
	s.items[key] = el
	cb := s.onEvict
	s.mu.Unlock()

	if evicted && cb != nil {
		cb(evKey, evVal)
	}
}

func (s *cacheShard) purgeExpired() {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.clock.Now()
	for el := s.ll.Back(); el != nil; {
		prev := el.Prev()
		it := el.Value.(*cacheItem)
		if it.expiresAt > 0 && now >= it.expiresAt {
			s.ll.Remove(el)
			delete(s.items, it.key)
		}
		el = prev
	}
}

func (s *cacheShard) len() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.ll.Len()
}
'''
        fix_cache = r'''package bench

import (
	"context"
	"errors"
	"fmt"
	"hash/fnv"
	"sync"
	"time"
)

type flight struct {
	done    chan struct{}
	val     int64
	err     error
	waiters int
	cancel  context.CancelFunc
}

type SmartCache struct {
	clock   *Clock
	shards  []*cacheShard
	limiter *KeyLimiter

	sfMu     sync.Mutex
	inflight map[string]*flight

	stopOnce sync.Once
	stopCh   chan struct{}
	wg       sync.WaitGroup
}

type CacheConfig struct {
	NumShards       int
	CapPerShard     int
	RatePerSec      int64
	Burst           int64
	JanitorInterval time.Duration
	OnEvict         EvictCallback
}

func NewSmartCache(clock *Clock, cfg CacheConfig) *SmartCache {
	if cfg.NumShards <= 0 {
		cfg.NumShards = 4
	}
	if cfg.CapPerShard <= 0 {
		cfg.CapPerShard = 8
	}
	c := &SmartCache{
		clock:    clock,
		shards:   make([]*cacheShard, cfg.NumShards),
		limiter:  NewKeyLimiter(clock, cfg.RatePerSec, cfg.Burst),
		inflight: make(map[string]*flight),
		stopCh:   make(chan struct{}),
	}
	for i := 0; i < cfg.NumShards; i++ {
		c.shards[i] = newCacheShard(cfg.CapPerShard, clock, cfg.OnEvict)
	}
	if cfg.JanitorInterval > 0 {
		c.wg.Add(1)
		go func() {
			defer c.wg.Done()
			t := time.NewTicker(cfg.JanitorInterval)
			defer t.Stop()
			for {
				select {
				case <-c.stopCh:
					return
				case <-t.C:
					for _, sh := range c.shards {
						sh.purgeExpired()
					}
				}
			}
		}()
	}
	return c
}

func (c *SmartCache) shardFor(key string) *cacheShard {
	h := fnv.New32a()
	_, _ = h.Write([]byte(key))
	return c.shards[int(h.Sum32())%len(c.shards)]
}

func (c *SmartCache) Get(key string) (int64, bool) {
	return c.shardFor(key).get(key)
}

func (c *SmartCache) Set(key string, val int64, ttlMs int64) {
	c.shardFor(key).set(key, val, ttlMs)
}

func (c *SmartCache) Allow(key string) bool {
	return c.limiter.Allow(key)
}

func (c *SmartCache) GetOrLoad(ctx context.Context, key string, ttlMs int64, loader func(context.Context) (int64, error)) (int64, error) {
	if v, ok := c.Get(key); ok {
		return v, nil
	}
	c.sfMu.Lock()
	f, ok := c.inflight[key]
	if !ok {
		if !c.limiter.Allow(key) {
			c.sfMu.Unlock()
			return 0, errors.New("rate limited")
		}
		lctx, cancel := context.WithCancel(context.Background())
		f = &flight{done: make(chan struct{}), waiters: 1, cancel: cancel}
		c.inflight[key] = f
		c.sfMu.Unlock()
		go func() {
			var val int64
			var err error
			func() {
				defer func() {
					if r := recover(); r != nil {
						err = fmt.Errorf("panic: %v", r)
					}
				}()
				val, err = loader(lctx)
			}()
			cancel()
			if err == nil {
				c.Set(key, val, ttlMs)
			}
			f.val, f.err = val, err
			c.sfMu.Lock()
			if c.inflight[key] == f {
				delete(c.inflight, key)
			}
			c.sfMu.Unlock()
			close(f.done)
		}()
	} else {
		f.waiters++
		c.sfMu.Unlock()
	}

	select {
	case <-f.done:
		return f.val, f.err
	case <-ctx.Done():
		c.sfMu.Lock()
		f.waiters--
		if f.waiters == 0 {
			f.cancel()
		}
		c.sfMu.Unlock()
		return 0, ctx.Err()
	}
}

func (c *SmartCache) Close() {
	c.stopOnce.Do(func() {
		close(c.stopCh)
	})
	c.wg.Wait()
}
'''
        self.assertTrue(_run_agent_patch(gr0, {"limiter.go": fix_limiter, "shard.go": fix_shard, "cache.go": fix_cache})["ok"])

        fix_wal = r'''package bench

import "sync"

type Record struct {
	Seq uint64
	Key string
	Val int64
}

type Wal struct {
	mu      sync.Mutex
	nextSeq uint64
	active  []Record
	frozen  [][]Record
	state   map[string]int64
}

func NewWal() *Wal {
	return &Wal{nextSeq: 1, state: make(map[string]int64)}
}

func (w *Wal) Append(key string, val int64) uint64 {
	w.mu.Lock()
	defer w.mu.Unlock()
	seq := w.nextSeq
	w.nextSeq++
	w.active = append(w.active, Record{Seq: seq, Key: key, Val: val})
	w.state[key] = val
	return seq
}

func (w *Wal) Rotate() int {
	w.mu.Lock()
	defer w.mu.Unlock()
	if len(w.active) == 0 {
		return len(w.frozen)
	}
	seg := make([]Record, len(w.active))
	copy(seg, w.active)
	w.frozen = append(w.frozen, seg)
	w.active = nil
	return len(w.frozen)
}

func (w *Wal) Snapshot() (map[string]int64, uint64) {
	w.mu.Lock()
	defer w.mu.Unlock()
	cp := make(map[string]int64, len(w.state))
	for k, v := range w.state {
		cp[k] = v
	}
	return cp, w.nextSeq - 1
}

func (w *Wal) Replay() map[string]int64 {
	w.mu.Lock()
	defer w.mu.Unlock()
	out := make(map[string]int64)
	for _, seg := range w.frozen {
		for _, r := range seg {
			out[r.Key] = r.Val
		}
	}
	for _, r := range w.active {
		out[r.Key] = r.Val
	}
	return out
}
'''
        self.assertTrue(_run_agent_patch(gr1, {"wal.go": fix_wal})["ok"])

    @unittest.skip("Retired v3.0-v3.2 families (v4.0 families verified in tests/test_v4_frontier.py)")
    def test_typescript_all_four_references(self):
        if not check_env()["typescript"]["available"]:
            self.skipTest("node not installed")
        import random as _rand
        from microbenchmark import polyglot_go_ts as _pgt
        t0 = _pgt.ts_reactive_sched(_rand.Random(2026), 0, 0)
        t1 = _pgt.ts_reactive_sched(_rand.Random(2026), 1, 0)
        t2, t3 = list(generate("extreme", seed=2026, pairs=1, families=["ts_parser_diff"]))

        ref_signals = r'''
type Sub = { deps: Set<Node>; notify: () => void; isEffect?: boolean };
interface Node {
  version: number;
  subs: Set<Sub>;
  refresh?: () => void;
}
let activeSub: Sub | null = null;
let batchDepth = 0;
const pendingEffects = new Set<() => void>();

function cleanupSub(sub: Sub) {
  for (const dep of sub.deps) dep.subs.delete(sub);
  sub.deps.clear();
}

function flushEffects() {
  if (batchDepth > 0) return;
  while (pendingEffects.size > 0) {
    const list = Array.from(pendingEffects);
    pendingEffects.clear();
    for (const run of list) run();
  }
}

export function createSignal<T>(initial: T): [() => T, (v: T) => void] {
  let value = initial;
  const node: Node = { version: 0, subs: new Set() };
  const read = (): T => {
    if (activeSub) {
      node.subs.add(activeSub);
      activeSub.deps.add(node);
    }
    return value;
  };
  const write = (v: T): void => {
    if (Object.is(value, v)) return;
    value = v;
    node.version++;
    const subs = Array.from(node.subs);
    for (const s of subs) s.notify();
    flushEffects();
  };
  return [read, write];
}

export function createComputed<T>(fn: () => T): () => T {
  let value!: T;
  let initialized = false;
  let dirty = true;
  let computing = false;
  const depVersions = new Map<Node, number>();
  const node: Node = { version: 0, subs: new Set() };

  const sub: Sub = {
    deps: new Set(),
    notify: () => {
      if (!dirty) {
        dirty = true;
        const subs = Array.from(node.subs);
        for (const s of subs) s.notify();
      }
    },
  };

  function recomputeIfNeeded() {
    if (computing) throw new Error("Reactive cycle detected");
    if (!dirty) return;
    // Check whether any dependency version actually changed after refreshing upstream computeds
    if (initialized) {
      let changed = false;
      for (const [dep, ver] of depVersions.entries()) {
        if (dep.refresh) dep.refresh();
        if (dep.version !== ver) { changed = true; break; }
      }
      if (!changed) { dirty = false; return; }
    }
    computing = true;
    const prev = activeSub;
    cleanupSub(sub);
    activeSub = sub;
    try {
      const next = fn();
      depVersions.clear();
      for (const dep of sub.deps) depVersions.set(dep, dep.version);
      dirty = false;
      if (!initialized || !Object.is(value, next)) {
        value = next;
        initialized = true;
        node.version++;
      }
    } finally {
      activeSub = prev;
      computing = false;
    }
  }
  node.refresh = recomputeIfNeeded;

  return (): T => {
    recomputeIfNeeded();
    if (activeSub) {
      node.subs.add(activeSub);
      activeSub.deps.add(node);
    }
    return value;
  };
}

export function createEffect(fn: () => void | (() => void)): () => void {
  let disposed = false;
  let cleanup: (() => void) | void;
  const depVersions = new Map<Node, number>();
  let initialized = false;

  const run = () => {
    if (disposed) return;
    if (initialized) {
      let changed = false;
      for (const [dep, ver] of depVersions.entries()) {
        if (dep.refresh) dep.refresh();
        if (dep.version !== ver) { changed = true; break; }
      }
      if (!changed) return;
    }
    if (typeof cleanup === "function") {
      const c = cleanup; cleanup = undefined; c();
    }
    cleanupSub(sub);
    const prev = activeSub;
    activeSub = sub;
    try {
      cleanup = fn();
      depVersions.clear();
      for (const dep of sub.deps) depVersions.set(dep, dep.version);
      initialized = true;
    } finally {
      activeSub = prev;
    }
  };

  const sub: Sub = {
    deps: new Set(),
    isEffect: true,
    notify: () => { if (!disposed) pendingEffects.add(run); },
  };
  run();
  return () => {
    if (disposed) return;
    disposed = true;
    pendingEffects.delete(run);
    cleanupSub(sub);
    if (typeof cleanup === "function") {
      const c = cleanup; cleanup = undefined; c();
    }
  };
}

export function createBatch<T>(fn: () => T): T {
  batchDepth++;
  try {
    return fn();
  } finally {
    batchDepth--;
    flushEffects();
  }
}
'''
        self.assertTrue(evaluate_code(t0, ref_signals)["ok"], evaluate_code(t0, ref_signals))

        ref_sched = r'''
interface Job<T> {
  key: string;
  priority: number;
  seq: number;
  signal?: AbortSignal;
  fn: (s?: AbortSignal) => Promise<T>;
  resolve: (v: T) => void;
  reject: (e: unknown) => void;
  onAbort?: () => void;
}

function makeAbortError(): Error {
  const e = new Error("Aborted");
  e.name = "AbortError";
  return e;
}

export class TaskScheduler {
  private maxGlobal: number;
  private maxPerKey: number;
  private activeGlobal = 0;
  private activePerKey = new Map<string, number>();
  private queue: Job<any>[] = [];
  private seq = 0;
  private drainers: (() => void)[] = [];

  constructor(opts: { maxGlobal: number; maxPerKey?: number }) {
    this.maxGlobal = Math.max(1, opts.maxGlobal);
    this.maxPerKey = Math.max(1, opts.maxPerKey ?? 1);
  }

  schedule<T>(opts: { key: string; priority?: number; signal?: AbortSignal }, fn: (s?: AbortSignal) => Promise<T>): Promise<T> {
    if (opts.signal?.aborted) return Promise.reject(makeAbortError());
    return new Promise<T>((resolve, reject) => {
      const job: Job<T> = {
        key: opts.key,
        priority: opts.priority ?? 0,
        seq: this.seq++,
        signal: opts.signal,
        fn,
        resolve,
        reject,
      };
      if (opts.signal) {
        job.onAbort = () => {
          const idx = this.queue.indexOf(job);
          if (idx >= 0) {
            this.queue.splice(idx, 1);
            reject(makeAbortError());
            this.checkDrain();
          }
        };
        opts.signal.addEventListener("abort", job.onAbort, { once: true });
      }
      this.queue.push(job);
      this.pump();
    });
  }

  private checkDrain() {
    if (this.activeGlobal === 0 && this.queue.length === 0) {
      const list = this.drainers.splice(0);
      for (const r of list) r();
    }
  }

  private pump() {
    while (this.activeGlobal < this.maxGlobal) {
      let bestIdx = -1;
      for (let i = 0; i < this.queue.length; i++) {
        const j = this.queue[i];
        const kc = this.activePerKey.get(j.key) ?? 0;
        if (kc >= this.maxPerKey) continue;
        if (bestIdx === -1) {
          bestIdx = i;
        } else {
          const b = this.queue[bestIdx];
          if (j.priority > b.priority || (j.priority === b.priority && j.seq < b.seq)) {
            bestIdx = i;
          }
        }
      }
      if (bestIdx === -1) break;
      const [job] = this.queue.splice(bestIdx, 1);
      if (job.signal && job.onAbort) job.signal.removeEventListener("abort", job.onAbort);
      if (job.signal?.aborted) {
        job.reject(makeAbortError());
        continue;
      }
      this.activeGlobal++;
      this.activePerKey.set(job.key, (this.activePerKey.get(job.key) ?? 0) + 1);
      let prom: Promise<any>;
      try {
        prom = Promise.resolve(job.fn(job.signal));
      } catch (e) {
        prom = Promise.reject(e);
      }
      prom.then(job.resolve, job.reject).finally(() => {
        this.activeGlobal--;
        const left = (this.activePerKey.get(job.key) ?? 1) - 1;
        if (left <= 0) this.activePerKey.delete(job.key);
        else this.activePerKey.set(job.key, left);
        this.pump();
        this.checkDrain();
      });
    }
    this.checkDrain();
  }

  drain(): Promise<void> {
    if (this.activeGlobal === 0 && this.queue.length === 0) return Promise.resolve();
    return new Promise<void>(r => this.drainers.push(r));
  }
}
'''
        self.assertTrue(evaluate_code(t1, ref_sched)["ok"], evaluate_code(t1, ref_sched))

        ref_jp = r'''
export type Type =
  | { kind: "number" } | { kind: "string" } | { kind: "boolean" } | { kind: "never" }
  | { kind: "lit"; value: string }
  | { kind: "obj"; fields: Record<string, Type> }
  | { kind: "fn"; params: Type[]; ret: Type }
  | { kind: "union"; members: Type[] };

export type Expr =
  | { op: "var"; name: string }
  | { op: "num" } | { op: "str"; value?: string } | { op: "bool" }
  | { op: "prop"; target: Expr; field: string }
  | { op: "call"; fn: Expr; args: Expr[] }
  | { op: "assert_never"; expr: Expr }
  | { op: "if_tag"; varName: string; field: string; tagValue: string; thenExpr: Expr; elseExpr: Expr }
  | { op: "if_typeof"; varName: string; typeName: "number" | "string" | "boolean"; thenExpr: Expr; elseExpr: Expr };

function flatten(t: Type): Type[] {
  if (t.kind === "never") return [];
  if (t.kind === "union") return t.members.flatMap(flatten);
  return [t];
}

function keyOf(t: Type): string {
  if (t.kind === "lit") return "lit:" + JSON.stringify(t.value);
  if (t.kind === "obj") {
    const ks = Object.keys(t.fields).sort();
    return "obj:{" + ks.map(k => k + ":" + keyOf(t.fields[k])).join(",") + "}";
  }
  if (t.kind === "fn") return "fn:(" + t.params.map(keyOf).join(",") + ")->" + keyOf(t.ret);
  if (t.kind === "union") return "u:(" + t.members.map(keyOf).sort().join("|") + ")";
  return t.kind;
}

function makeUnion(ms: Type[]): Type {
  const flat = ms.flatMap(flatten);
  const seen = new Map<string, Type>();
  for (const m of flat) seen.set(keyOf(m), m);
  const uniq = Array.from(seen.values());
  if (uniq.length === 0) return { kind: "never" };
  if (uniq.length === 1) return uniq[0];
  return { kind: "union", members: uniq };
}

function isSubtype(a: Type, b: Type): boolean {
  if (a.kind === "never") return true;
  if (a.kind === "union") return a.members.every(m => isSubtype(m, b));
  if (b.kind === "union") return b.members.some(m => isSubtype(a, m));
  if (a.kind === "lit" && b.kind === "string") return true;
  if (a.kind === "lit" && b.kind === "lit") return a.value === b.value;
  if (a.kind === b.kind && (a.kind === "number" || a.kind === "string" || a.kind === "boolean")) return true;
  if (a.kind === "obj" && b.kind === "obj") {
    for (const k of Object.keys(b.fields)) {
      if (!Object.prototype.hasOwnProperty.call(a.fields, k)) return false;
      if (!isSubtype(a.fields[k], b.fields[k])) return false;
    }
    return true;
  }
  if (a.kind === "fn" && b.kind === "fn") {
    if (a.params.length !== b.params.length) return false;
    for (let i = 0; i < a.params.length; i++) {
      if (!isSubtype(b.params[i], a.params[i])) return false;
    }
    return isSubtype(a.ret, b.ret);
  }
  return false;
}

export function checkTypes(env: Record<string, Type>, expr: Expr): Type | null {
  switch (expr.op) {
    case "var":
      return Object.prototype.hasOwnProperty.call(env, expr.name) ? makeUnion([env[expr.name]]) : null;
    case "num": return { kind: "number" };
    case "bool": return { kind: "boolean" };
    case "str": return expr.value !== undefined ? { kind: "lit", value: expr.value } : { kind: "string" };
    case "prop": {
      const t = checkTypes(env, expr.target);
      if (!t) return null;
      if (t.kind === "never") return { kind: "never" };
      const ms = flatten(t);
      const out: Type[] = [];
      for (const m of ms) {
        if (m.kind !== "obj" || !Object.prototype.hasOwnProperty.call(m.fields, expr.field)) return null;
        out.push(m.fields[expr.field]);
      }
      return makeUnion(out);
    }
    case "call": {
      const ft = checkTypes(env, expr.fn);
      if (!ft || ft.kind !== "fn" || ft.params.length !== expr.args.length) return null;
      for (let i = 0; i < expr.args.length; i++) {
        const at = checkTypes(env, expr.args[i]);
        if (!at || !isSubtype(at, ft.params[i])) return null;
      }
      return makeUnion([ft.ret]);
    }
    case "assert_never": {
      const t = checkTypes(env, expr.expr);
      if (!t || t.kind !== "never") return null;
      return { kind: "never" };
    }
    case "if_tag": {
      if (!Object.prototype.hasOwnProperty.call(env, expr.varName)) return null;
      const ms = flatten(env[expr.varName]);
      const targetLit: Type = { kind: "lit", value: expr.tagValue };
      const thenM: Type[] = [];
      const elseM: Type[] = [];
      for (const m of ms) {
        if (m.kind === "obj" && Object.prototype.hasOwnProperty.call(m.fields, expr.field)) {
          const ft = m.fields[expr.field];
          if (isSubtype(targetLit, ft)) thenM.push(m);
          if (!(ft.kind === "lit" && ft.value === expr.tagValue)) elseM.push(m);
        } else {
          elseM.push(m);
        }
      }
      const tT = makeUnion(thenM);
      const eT = makeUnion(elseM);
      const rThen = tT.kind === "never" ? { kind: "never" as const } : checkTypes({ ...env, [expr.varName]: tT }, expr.thenExpr);
      const rElse = eT.kind === "never" ? { kind: "never" as const } : checkTypes({ ...env, [expr.varName]: eT }, expr.elseExpr);
      if (!rThen || !rElse) return null;
      return makeUnion([rThen, rElse]);
    }
    case "if_typeof": {
      if (!Object.prototype.hasOwnProperty.call(env, expr.varName)) return null;
      const ms = flatten(env[expr.varName]);
      const thenM: Type[] = [];
      const elseM: Type[] = [];
      for (const m of ms) {
        const matches = m.kind === expr.typeName || (expr.typeName === "string" && m.kind === "lit");
        if (matches) thenM.push(m);
        else elseM.push(m);
      }
      const tT = makeUnion(thenM);
      const eT = makeUnion(elseM);
      const rThen = tT.kind === "never" ? { kind: "never" as const } : checkTypes({ ...env, [expr.varName]: tT }, expr.thenExpr);
      const rElse = eT.kind === "never" ? { kind: "never" as const } : checkTypes({ ...env, [expr.varName]: eT }, expr.elseExpr);
      if (!rThen || !rElse) return null;
      return makeUnion([rThen, rElse]);
    }
  }
}
'''
        self.assertTrue(evaluate_code(t2, ref_jp)["ok"], evaluate_code(t2, ref_jp))

        ref_crdt = r'''export interface NodeId {
  clock: number;
  replica: string;
}

export type Op =
  | { kind: "ins"; id: NodeId; origin: NodeId | null; ch: string }
  | { kind: "vis"; target: NodeId; clock: number; replica: string; visible: boolean };

interface Node {
  id: NodeId;
  key: string;
  ch: string;
  visClock: number;
  visReplica: string;
  visible: boolean;
}

function idKey(id: NodeId): string {
  return `${id.clock}:${id.replica}`;
}

function cmpId(a: NodeId, b: NodeId): number {
  if (a.clock !== b.clock) return a.clock - b.clock;
  return a.replica < b.replica ? -1 : a.replica > b.replica ? 1 : 0;
}

function cmpVis(c1: number, r1: string, c2: number, r2: string): number {
  if (c1 !== c2) return c1 - c2;
  return r1 < r2 ? -1 : r1 > r2 ? 1 : 0;
}

export class SeqCrdt {
  private replica: string;
  private clock = 0;
  private nodes: Node[] = [];
  private byKey = new Map<string, Node>();
  private seenOps = new Set<string>();
  private buffer: Op[] = [];
  private undoStack: { target: NodeId; wasVisible: boolean }[] = [];
  private redoStack: { target: NodeId; toVisible: boolean }[] = [];

  constructor(replicaId: string) {
    this.replica = replicaId;
  }

  private opKey(op: Op): string {
    return op.kind === "ins"
      ? `I:${op.id.clock}:${op.id.replica}`
      : `V:${op.target.clock}:${op.target.replica}:${op.clock}:${op.replica}:${op.visible ? 1 : 0}`;
  }

  private visibleNodes(): Node[] {
    return this.nodes.filter(n => n.visible);
  }

  text(): string {
    let out = "";
    for (const n of this.nodes) {
      if (n.visible) out += n.ch;
    }
    return out;
  }

  insert(index: number, ch: string): Op {
    const vis = this.visibleNodes();
    if (index < 0 || index > vis.length) throw new RangeError("insert index out of bounds");
    const origin = index === 0 ? null : vis[index - 1].id;
    this.clock++;
    const id: NodeId = { clock: this.clock, replica: this.replica };
    const op: Op = { kind: "ins", id, origin, ch };
    this.apply(op);
    this.undoStack.push({ target: id, wasVisible: false });
    this.redoStack = [];
    return op;
  }

  delete(index: number): Op {
    const vis = this.visibleNodes();
    if (index < 0 || index >= vis.length) throw new RangeError("delete index out of bounds");
    const target = vis[index].id;
    this.clock++;
    const op: Op = { kind: "vis", target, clock: this.clock, replica: this.replica, visible: false };
    this.apply(op);
    this.undoStack.push({ target, wasVisible: true });
    this.redoStack = [];
    return op;
  }

  undo(): Op | null {
    const entry = this.undoStack.pop();
    if (!entry) return null;
    this.clock++;
    const op: Op = {
      kind: "vis",
      target: entry.target,
      clock: this.clock,
      replica: this.replica,
      visible: entry.wasVisible,
    };
    this.apply(op);
    this.redoStack.push({ target: entry.target, toVisible: !entry.wasVisible });
    return op;
  }

  redo(): Op | null {
    const entry = this.redoStack.pop();
    if (!entry) return null;
    this.clock++;
    const op: Op = {
      kind: "vis",
      target: entry.target,
      clock: this.clock,
      replica: this.replica,
      visible: entry.toVisible,
    };
    this.apply(op);
    this.undoStack.push({ target: entry.target, wasVisible: !entry.toVisible });
    return op;
  }

  private canApply(op: Op): boolean {
    if (op.kind === "ins") {
      return op.origin === null || this.byKey.has(idKey(op.origin));
    }
    return this.byKey.has(idKey(op.target));
  }

  private integrate(op: Op): void {
    const k = this.opKey(op);
    if (this.seenOps.has(k)) return;
    this.seenOps.add(k);
    if (op.kind === "ins") {
      this.clock = Math.max(this.clock, op.id.clock);
      const nk = idKey(op.id);
      if (this.byKey.has(nk)) return;
      const node: Node = {
        id: op.id,
        key: nk,
        ch: op.ch,
        visClock: op.id.clock,
        visReplica: op.id.replica,
        visible: true,
      };
      let pos = 0;
      if (op.origin !== null) {
        const ok = idKey(op.origin);
        pos = this.nodes.findIndex(n => n.key === ok) + 1;
      }
      while (pos < this.nodes.length && cmpId(this.nodes[pos].id, node.id) > 0) {
        pos++;
      }
      this.nodes.splice(pos, 0, node);
      this.byKey.set(nk, node);
    } else {
      this.clock = Math.max(this.clock, op.clock);
      const node = this.byKey.get(idKey(op.target))!;
      if (cmpVis(op.clock, op.replica, node.visClock, node.visReplica) > 0) {
        node.visClock = op.clock;
        node.visReplica = op.replica;
        node.visible = op.visible;
      }
    }
  }

  apply(op: Op): void {
    const k = this.opKey(op);
    if (this.seenOps.has(k)) return;
    if (!this.canApply(op)) {
      this.buffer.push(op);
      return;
    }
    this.integrate(op);
    let progressed = true;
    while (progressed && this.buffer.length > 0) {
      progressed = false;
      for (let i = 0; i < this.buffer.length; ) {
        const cand = this.buffer[i];
        if (this.seenOps.has(this.opKey(cand))) {
          this.buffer.splice(i, 1);
          continue;
        }
        if (this.canApply(cand)) {
          this.buffer.splice(i, 1);
          this.integrate(cand);
          progressed = true;
        } else {
          i++;
        }
      }
    }
  }
}
'''
        self.assertTrue(evaluate_code(t3, ref_crdt)["ok"], evaluate_code(t3, ref_crdt))

    @unittest.skip("Retired v3.0-v3.2 families (v4.0 families verified in tests/test_v4_frontier.py)")
    def test_python_cdcl_datalog_and_sql_temporal_graph(self):
        py0, py1 = list(generate("extreme", seed=2026, pairs=1, families=["py_cdcl_datalog"]))
        # Reference CDCL SAT solver (2-watched literals + 1-UIP clause learning + backjumping + VSIDS)
        ref_sat = r'''
def solve_assumptions(num_vars, clauses, assumptions):
    # MiniSat-style CDCL SAT with assumption decision levels + UNSAT core extraction!
    norm = []
    for cl in clauses:
        s = set(cl)
        if any(-x in s for x in s):
            continue
        if not s:
            return {"sat": False, "unsat_core": []}
        norm.append(list(s))

    def lidx(lit):
        return (lit - 1) * 2 if lit > 0 else (-lit - 1) * 2 + 1

    val = [0] * (num_vars + 1)
    level = [0] * (num_vars + 1)
    reason = [-1] * (num_vars + 1)
    trail = []
    trail_lim = []
    watches = [[] for _ in range(2 * num_vars)]
    activity = [0.0] * (num_vars + 1)
    var_inc = 1.0

    def lit_val(lit):
        v = val[abs(lit)]
        return v if lit > 0 else -v

    def enqueue(lit, cl_id):
        v = abs(lit)
        s = 1 if lit > 0 else -1
        if val[v] != 0:
            return val[v] == s
        val[v] = s
        level[v] = len(trail_lim)
        reason[v] = cl_id
        trail.append(lit)
        return True

    db = []
    for cl in norm:
        if len(cl) == 1:
            if not enqueue(cl[0], -1):
                return {"sat": False, "unsat_core": []}
        else:
            cid = len(db)
            db.append(list(cl))
            watches[lidx(-cl[0])].append(cid)
            watches[lidx(-cl[1])].append(cid)

    qhead = 0

    def propagate():
        nonlocal qhead
        while qhead < len(trail):
            p = trail[qhead]
            qhead += 1
            wl = watches[lidx(p)]
            i = 0
            while i < len(wl):
                cid = wl[i]
                cl = db[cid]
                neg_p = -p
                if cl[0] == neg_p:
                    cl[0], cl[1] = cl[1], cl[0]
                if lit_val(cl[0]) == 1:
                    i += 1
                    continue
                found = False
                for k in range(2, len(cl)):
                    if lit_val(cl[k]) != -1:
                        cl[1], cl[k] = cl[k], cl[1]
                        watches[lidx(-cl[1])].append(cid)
                        wl[i] = wl[-1]
                        wl.pop()
                        found = True
                        break
                if found:
                    continue
                if lit_val(cl[0]) == -1:
                    return cid
                enqueue(cl[0], cid)
                i += 1
        return -1

    def analyze(confl_id):
        nonlocal var_inc
        cur_lvl = len(trail_lim)
        seen = [False] * (num_vars + 1)
        learnt = [0]
        counter = 0
        p = 0
        idx = len(trail) - 1
        cid = confl_id
        while True:
            cl = db[cid]
            start = 0 if p == 0 else 1
            for q in cl[start:]:
                v = abs(q)
                if not seen[v] and level[v] > 0:
                    seen[v] = True
                    activity[v] += var_inc
                    if level[v] == cur_lvl:
                        counter += 1
                    else:
                        learnt.append(q)
            while not seen[abs(trail[idx])]:
                idx -= 1
            p = trail[idx]
            idx -= 1
            seen[abs(p)] = False
            counter -= 1
            if counter <= 0:
                break
            cid = reason[abs(p)]
        learnt[0] = -p
        var_inc *= 1.05
        if var_inc > 1e100:
            for v in range(1, num_vars + 1):
                activity[v] *= 1e-100
            var_inc *= 1e-100
        if len(learnt) == 1:
            return learnt, 0
        best_i = 1
        best_l = level[abs(learnt[1])]
        for k in range(2, len(learnt)):
            lv = level[abs(learnt[k])]
            if lv > best_l:
                best_l = lv
                best_i = k
        learnt[1], learnt[best_i] = learnt[best_i], learnt[1]
        return learnt, best_l

    def analyze_final(fail_lit):
        # MiniSat analyzeFinal: trace implications of -fail_lit back to decision literals (assumptions)!
        core = [fail_lit]
        if not trail_lim or level[abs(fail_lit)] == 0:
            return [fail_lit] if fail_lit in assumptions else []
        seen = [False] * (num_vars + 1)
        seen[abs(fail_lit)] = True
        for i in range(len(trail) - 1, trail_lim[0] - 1, -1):
            p = trail[i]
            v = abs(p)
            if seen[v]:
                if reason[v] == -1:
                    if p != fail_lit:
                        core.append(p)
                else:
                    for q in db[reason[v]][1:]:
                        if level[abs(q)] > 0:
                            seen[abs(q)] = True
                seen[v] = False
        # Keep only literals present in assumptions (deduplicated)
        aset = set(assumptions)
        out = []
        for a in core:
            if a in aset and a not in out:
                out.append(a)
        return out

    def backtrack(lvl):
        nonlocal qhead
        while len(trail) > trail_lim[lvl]:
            lit = trail.pop()
            v = abs(lit)
            val[v] = 0
            reason[v] = -1
        del trail_lim[lvl:]
        qhead = len(trail)

    # Deduplicate assumptions while checking for immediate opposite assumptions
    uniq_assump = []
    for a in assumptions:
        if -a in uniq_assump:
            # First run level-0 propagation to see if clauses alone are UNSAT!
            if propagate() != -1:
                return {"sat": False, "unsat_core": []}
            return {"sat": False, "unsat_core": [-a, a]}
        if a not in uniq_assump:
            uniq_assump.append(a)

    while True:
        confl = propagate()
        if confl != -1:
            if not trail_lim:
                return {"sat": False, "unsat_core": []}
            learnt, bt_lvl = analyze(confl)
            backtrack(bt_lvl)
            if len(learnt) == 1:
                enqueue(learnt[0], -1)
            else:
                cid = len(db)
                db.append(learnt)
                watches[lidx(-learnt[0])].append(cid)
                watches[lidx(-learnt[1])].append(cid)
                enqueue(learnt[0], cid)
        else:
            nxt_lit = 0
            while len(trail_lim) < len(uniq_assump):
                p = uniq_assump[len(trail_lim)]
                lv = lit_val(p)
                if lv == 1:
                    trail_lim.append(len(trail))
                elif lv == -1:
                    core = analyze_final(p)
                    return {"sat": False, "unsat_core": core}
                else:
                    nxt_lit = p
                    break
            if nxt_lit == 0:
                best_v = 0
                best_a = -1.0
                for v in range(1, num_vars + 1):
                    if val[v] == 0 and activity[v] > best_a:
                        best_a = activity[v]
                        best_v = v
                if best_v == 0:
                    return {"sat": True, "model": [v if val[v] == 1 else -v for v in range(1, num_vars + 1)]}
                nxt_lit = best_v
            trail_lim.append(len(trail))
            enqueue(nxt_lit, -1)
'''
        r_sat = evaluate_code(py0, ref_sat)
        self.assertTrue(r_sat["ok"], r_sat)
        self.assertEqual((r_sat["passed"], r_sat["total"]), (8, 8))
        # Negative test: returning a valid-but-non-minimal UNSAT core [1, 2, 3] on t8 must FAIL
        non_min_sat = ref_sat.replace(
            'return {"sat": False, "unsat_core": core}',
            'return {"sat": False, "unsat_core": [1, 2, 3] if set(assumptions) == {1,2,3,4,5,6,7,8} else core}',
        )
        r_non_min = evaluate_code(py0, non_min_sat)
        self.assertFalse(r_non_min["ok"], r_non_min)
        self.assertIn("irreducible_mus_trap", r_non_min.get("error", ""))

        import inspect
        from microbenchmark.polyglot_py_sql import _ref_eval_datalog
        ref_dl = inspect.getsource(_ref_eval_datalog) + "\neval_datalog = _ref_eval_datalog\n"
        r_dl = evaluate_code(py1, ref_dl)
        self.assertTrue(r_dl["ok"], r_dl)

        # SQL stateful FEFO expiring-lot inventory allocation & PERT CPM with FS+SS lags
        s0, s1 = list(generate("extreme", seed=2026, pairs=1, families=["sql_temporal_graph"]))
        ref_sql0 = """
        WITH RECURSIVE
        ol AS (
            SELECT order_id, sku, req_qty, order_day,
                   ROW_NUMBER() OVER (PARTITION BY sku ORDER BY order_day ASC, order_id ASC) AS ork
            FROM ship_orders
        ),
        ll AS (
            SELECT lot_id, sku, qty, unit_cost, exp_day,
                   ROW_NUMBER() OVER (PARTITION BY sku ORDER BY exp_day ASC, lot_id ASC) AS lrk
            FROM lots
        ),
        sim(sku, ork, lrk, o_rem, l_rem, alloc_order_id, alloc_qty, alloc_cost) AS (
            SELECT o.sku, 1, 1, o.req_qty, COALESCE(l.qty, 0), NULL, 0, 0
            FROM ol o
            LEFT JOIN ll l ON l.sku = o.sku AND l.lrk = 1
            WHERE o.ork = 1
            UNION ALL
            SELECT
                s.sku,
                CASE WHEN l.exp_day > o.order_day AND s.o_rem <= s.l_rem THEN s.ork + 1 ELSE s.ork END,
                CASE WHEN l.exp_day <= o.order_day OR s.o_rem >= s.l_rem THEN s.lrk + 1 ELSE s.lrk END,
                CASE
                    WHEN l.exp_day <= o.order_day THEN s.o_rem
                    WHEN s.o_rem <= s.l_rem THEN COALESCE(no.req_qty, 0)
                    ELSE s.o_rem - s.l_rem
                END,
                CASE
                    WHEN l.exp_day <= o.order_day OR s.o_rem >= s.l_rem THEN COALESCE(nl.qty, 0)
                    ELSE s.l_rem - s.o_rem
                END,
                CASE WHEN l.exp_day > o.order_day THEN o.order_id ELSE NULL END,
                CASE WHEN l.exp_day > o.order_day THEN MIN(s.o_rem, s.l_rem) ELSE 0 END,
                CASE WHEN l.exp_day > o.order_day THEN MIN(s.o_rem, s.l_rem) * l.unit_cost ELSE 0 END
            FROM sim s
            JOIN ol o ON o.sku = s.sku AND o.ork = s.ork
            JOIN ll l ON l.sku = s.sku AND l.lrk = s.lrk
            LEFT JOIN ol no ON no.sku = s.sku AND no.ork = s.ork + 1
            LEFT JOIN ll nl ON nl.sku = s.sku AND nl.lrk = s.lrk + 1
        ),
        agg AS (
            SELECT alloc_order_id AS order_id,
                   SUM(alloc_qty) AS filled_qty,
                   SUM(alloc_cost) AS total_cost
            FROM sim
            WHERE alloc_order_id IS NOT NULL
            GROUP BY alloc_order_id
        )
        SELECT o.order_id,
               COALESCE(a.filled_qty, 0) AS filled_qty,
               o.req_qty - COALESCE(a.filled_qty, 0) AS unfulfilled_qty,
               COALESCE(a.total_cost, 0) AS total_cost
        FROM ship_orders o
        LEFT JOIN agg a ON a.order_id = o.order_id
        ORDER BY o.order_id ASC
        """
        ref_sql1 = """
        WITH RECURSIVE
        fwd(task_id, es) AS (
            SELECT task_id, 0 FROM tasks
            UNION
            SELECT d.succ_id,
                   CASE d.dep_type
                        WHEN 'FS' THEN f.es + tp.duration + d.lag
                        WHEN 'SS' THEN f.es + d.lag
                        WHEN 'FF' THEN f.es + tp.duration + d.lag - ts.duration
                        WHEN 'SF' THEN f.es + d.lag - ts.duration
                   END
            FROM fwd f
            JOIN tasks tp ON tp.task_id = f.task_id
            JOIN deps d ON d.pred_id = f.task_id
            JOIN tasks ts ON ts.task_id = d.succ_id
        ),
        fwd_agg AS (
            SELECT t.task_id, t.duration, MAX(f.es) AS es, MAX(f.es) + t.duration AS ef
            FROM tasks t
            JOIN fwd f ON f.task_id = t.task_id
            GROUP BY t.task_id, t.duration
        ),
        proj AS (
            SELECT MAX(ef) AS p_end FROM fwd_agg
        ),
        bwd(task_id, ls) AS (
            SELECT t.task_id, p.p_end - t.duration FROM tasks t CROSS JOIN proj p
            UNION
            SELECT d.pred_id,
                   CASE d.dep_type
                        WHEN 'FS' THEN b.ls - d.lag - tp.duration
                        WHEN 'SS' THEN b.ls - d.lag
                        WHEN 'FF' THEN b.ls + ts.duration - d.lag - tp.duration
                        WHEN 'SF' THEN b.ls + ts.duration - d.lag
                   END
            FROM bwd b
            JOIN deps d ON d.succ_id = b.task_id
            JOIN tasks tp ON tp.task_id = d.pred_id
            JOIN tasks ts ON ts.task_id = d.succ_id
        ),
        bwd_agg AS (
            SELECT t.task_id, MIN(b.ls) AS ls, MIN(b.ls) + t.duration AS lf
            FROM tasks t
            JOIN bwd b ON b.task_id = t.task_id
            GROUP BY t.task_id, t.duration
        )
        SELECT f.task_id, f.es, f.ef, b.ls, b.lf,
               (b.ls - f.es) AS total_float,
               CASE WHEN b.ls = f.es THEN 1 ELSE 0 END AS is_critical
        FROM fwd_agg f
        JOIN bwd_agg b ON b.task_id = f.task_id
        ORDER BY f.task_id ASC
        """
        self.assertTrue(evaluate_code(s0, ref_sql0)["ok"])
        self.assertTrue(evaluate_code(s1, ref_sql1)["ok"])
        # Negative test: FS/SS-only PERT query (ignoring FF/SF -ts.duration) must FAIL v3.2 4-type PERT
        bad_pert = ref_sql1.replace("WHEN 'FF' THEN f.es + tp.duration + d.lag - ts.duration", "WHEN 'FF' THEN f.es + d.lag")
        self.assertFalse(evaluate_code(s1, bad_pert)["ok"])

    @unittest.skip("Retired v3.0-v3.2 families (v4.0 families verified in tests/test_v4_frontier.py)")
    def test_ml_autograd_hillclimb_and_systems_references(self):
        # 1. ML Hillclimbing (ActOrder+MSE-clip+CD GPTQ vs AWQ+L2R-GPTQ starter & Oblique MNAR MLP)
        h0, h1 = list(generate("extreme", seed=2026, pairs=1, families=["ml_hillclimb_opt"]))
        self.assertFalse(_run_workspace_eval(h0["spec"], h0["spec"]["files"], hidden=True)["ok"])
        self.assertFalse(_run_workspace_eval(h1["spec"], h1["spec"]["files"], hidden=True)["ok"])
        gptq_opt = r'''import math

def quantize_w4(W, X_cal, group_size=16):
    O = len(W); I = len(W[0]); n = len(X_cal); ng = I // group_size
    c_sc = [max(1e-3, (sum(x[c] * x[c] for x in X_cal) / n) ** 0.375) for c in range(I)]
    Xs = [[x[c] / c_sc[c] for c in range(I)] for x in X_cal]
    H = [[0.0] * I for _ in range(I)]
    for x in Xs:
        for i in range(I):
            xi = x[i]; Hi = H[i]
            for j in range(i, I):
                Hi[j] += xi * x[j]
    for i in range(I):
        for j in range(i, I):
            H[i][j] /= n; H[j][i] = H[i][j]
    diag = [H[i][i] for i in range(I)]
    damp = max(1e-6, 0.01 * sum(diag) / I)
    Hd = [list(r) for r in H]
    for i in range(I): Hd[i][i] += damp

    perm = sorted(range(I), key=lambda c: -diag[c])
    Hp = [[Hd[perm[i]][perm[j]] for j in range(I)] for i in range(I)]
    L = [[0.0] * I for _ in range(I)]
    for i in range(I):
        for j in range(i + 1):
            s = Hp[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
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

    q_codes, g_scales, g_zeros = [], [], []
    for r in range(O):
        w0 = [W[r][c] * c_sc[c] for c in range(I)]
        s_row = [1.0] * ng; z_row = [0.0] * ng
        for g in range(ng):
            lo_c = g * group_size; hi_c = lo_c + group_size
            blk = w0[lo_c:hi_c]; d_blk = diag[lo_c:hi_c]
            svals = sorted(blk)
            best_loss = 1e30; best_lo = svals[0]; best_sc = 1.0
            cands = set()
            for trim_l in (0, 1, 2):
                for trim_h in (0, 1, 2):
                    if trim_l + trim_h < group_size - 1:
                        lo_v = svals[trim_l]; hi_v = svals[group_size - 1 - trim_h]
                        for shrink in (1.0, 0.9, 0.8):
                            mid = 0.5 * (lo_v + hi_v)
                            half = 0.5 * (hi_v - lo_v) * shrink
                            cands.add((mid - half, mid + half))
            for lo_v, hi_v in cands:
                sc = (hi_v - lo_v) / 15.0 if hi_v > lo_v else 1.0
                loss = 0.0
                for v, dv in zip(blk, d_blk):
                    q = max(0, min(15, int(round((v - lo_v) / sc)))) if hi_v > lo_v else 0
                    diff = v - (q * sc + lo_v)
                    loss += dv * diff * diff
                if loss < best_loss:
                    best_loss = loss; best_lo = lo_v; best_sc = sc
            s_row[g] = best_sc; z_row[g] = best_lo

        wp = [w0[perm[i]] for i in range(I)]
        q_row = [0] * I; wh = [0.0] * I
        for p in range(I):
            c = perm[p]; g = c // group_size
            sc = s_row[g]; lo_v = z_row[g]
            q = max(0, min(15, int(round((wp[p] - lo_v) / sc)))) if sc > 0 else 0
            q_row[c] = q; wq = q * sc + lo_v; wh[c] = wq
            err = (wp[p] - wq) / U[p][p]
            Up = U[p]
            for j in range(p + 1, I): wp[j] -= err * Up[j]

        diff = [wh[c] - w0[c] for c in range(I)]
        grad = [sum(H[i][j] * diff[j] for j in range(I)) for i in range(I)]
        for _ in range(3):
            for c in perm:
                hcc = H[c][c]
                if hcc <= 1e-12: continue
                g = c // group_size; sc = s_row[g]; lo_v = z_row[g]
                target = wh[c] - grad[c] / hcc
                nq = max(0, min(15, int(round((target - lo_v) / sc)))) if sc > 0 else 0
                if nq != q_row[c]:
                    nw = nq * sc + lo_v; delta = nw - wh[c]
                    q_row[c] = nq; wh[c] = nw
                    Hc = H[c]
                    for j in range(I): grad[j] += Hc[j] * delta
        q_codes.append(q_row); g_scales.append(s_row); g_zeros.append(z_row)
    return q_codes, g_scales, g_zeros, c_sc
'''
        self.assertTrue(_run_agent_patch(h0, {"quantizer.py": gptq_opt})["ok"])

        mlp_opt = r'''import math, random

def train_and_predict(X_train, y_train, X_eval):
    n = len(X_train); d = len(X_train[0])
    med = [0.0] * d; iqr = [1.0] * d; na_cols = []
    for j in range(d):
        vals = sorted(r[j] for r in X_train if not math.isnan(r[j]))
        m = len(vals)
        med[j] = vals[m // 2]
        iqr[j] = max(1e-6, (vals[(3 * m) // 4] - vals[m // 4]) / 1.349)
        if m < n:
            na_y = [y for r, y in zip(X_train, y_train) if math.isnan(r[j])]
            ok_y = [y for r, y in zip(X_train, y_train) if not math.isnan(r[j])]
            if na_y and ok_y and abs(sum(na_y)/len(na_y) - sum(ok_y)/len(ok_y)) > 0.12:
                na_cols.append(j)
    keep = [j for j in range(d) if max(abs((r[j] - med[j]) / iqr[j]) for r in X_train if not math.isnan(r[j])) < 50.0]
    def xf(X):
        out = []
        for r in X:
            nr = [0.0 if math.isnan(r[j]) else max(-4.5, min(4.5, (r[j] - med[j]) / iqr[j])) for j in keep]
            for j in na_cols: nr.append(1.0 if math.isnan(r[j]) else 0.0)
            out.append(nr)
        return out
    Xt, Xv = xf(X_train), xf(X_eval)
    D = len(Xt[0]); H = 20; epochs = 95; lr = 0.045; wd = 1.5e-3; bs = 28
    probs_sum = [0.0] * len(Xv)
    for seed in (1, 7):
        rng = random.Random(seed)
        sc1 = math.sqrt(2.0 / (D + H))
        W1 = [[rng.gauss(0.0, sc1) for _ in range(D)] for _ in range(H)]
        b1 = [0.0] * H
        W2 = [rng.gauss(0.0, math.sqrt(2.0 / H)) for _ in range(H)]
        b2 = 0.0
        mW1 = [[0.0] * D for _ in range(H)]; vW1 = [[0.0] * D for _ in range(H)]
        mb1 = [0.0] * H; vb1 = [0.0] * H
        mW2 = [0.0] * H; vW2 = [0.0] * H
        mb2 = 0.0; vb2 = 0.0
        idxs = list(range(n)); step = 0; b1a, b2a = 0.9, 0.999
        for ep in range(epochs):
            rng.shuffle(idxs)
            cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * ep / epochs))
            for st in range(0, n, bs):
                batch = idxs[st:st + bs]; bn = len(batch)
                gW1 = [[0.0] * D for _ in range(H)]; gb1 = [0.0] * H
                gW2 = [0.0] * H; gb2 = 0.0
                for idx in batch:
                    x = Xt[idx]; y = y_train[idx]
                    h = [0.0] * H; z = b2
                    for j in range(H):
                        wj = W1[j]; s = b1[j]
                        for k in range(D): s += wj[k] * x[k]
                        hj = math.tanh(s); h[j] = hj; z += W2[j] * hj
                    p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
                    dz = (p - y) / bn; gb2 += dz
                    for j in range(H):
                        hj = h[j]; gW2[j] += dz * hj
                        dh = dz * W2[j] * (1.0 - hj * hj); gb1[j] += dh
                        gwj = gW1[j]
                        for k in range(D): gwj[k] += dh * x[k]
                step += 1
                bc1 = 1.0 - b1a ** step; inv_bc2 = 1.0 / (1.0 - b2a ** step); lrs = cur_lr / bc1
                mb2 = b1a * mb2 + (1.0 - b1a) * gb2; vb2 = b2a * vb2 + (1.0 - b2a) * gb2 * gb2
                b2 -= lrs * mb2 / (math.sqrt(vb2 * inv_bc2) + 1e-8)
                for j in range(H):
                    g2 = gW2[j] + wd * W2[j]
                    mW2[j] = b1a * mW2[j] + (1.0 - b1a) * g2; vW2[j] = b2a * vW2[j] + (1.0 - b2a) * g2 * g2
                    W2[j] -= lrs * mW2[j] / (math.sqrt(vW2[j] * inv_bc2) + 1e-8)
                    gb = gb1[j]
                    mb1[j] = b1a * mb1[j] + (1.0 - b1a) * gb; vb1[j] = b2a * vb1[j] + (1.0 - b2a) * gb * gb
                    b1[j] -= lrs * mb1[j] / (math.sqrt(vb1[j] * inv_bc2) + 1e-8)
                    wj = W1[j]; gwj = gW1[j]; mwj = mW1[j]; vwj = vW1[j]
                    for k in range(D):
                        gk = gwj[k] + wd * wj[k]
                        mk = b1a * mwj[k] + (1.0 - b1a) * gk; vk = b2a * vwj[k] + (1.0 - b2a) * gk * gk
                        mwj[k] = mk; vwj[k] = vk
                        wj[k] -= lrs * mk / (math.sqrt(vk * inv_bc2) + 1e-8)
        for i_e, x in enumerate(Xv):
            z = b2
            for j in range(H):
                wj = W1[j]; s = b1[j]
                for k in range(D): s += wj[k] * x[k]
                z += W2[j] * math.tanh(s)
            probs_sum[i_e] += 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
    return [p / 2.0 for p in probs_sum]
'''
        r_tr = _run_agent_patch(h1, {"model.py": mlp_opt})
        self.assertTrue(r_tr["ok"], r_tr["steps"][-1].get("exec"))

        # 2. Exact Autograd (Gated DeltaNet+RMSNorm BPTT & Masked Log-Space Sinkhorn-Knopp+dTau BPTT)
        a0, a1 = list(generate("extreme", seed=2026, pairs=1, families=["ml_autograd_exact"]))
        ref_gdn = r'''import math

def gdn_bptt_bwd(Q, K, V, alpha, beta, G, gamma, S0, dout):
    T, D = len(Q), len(Q[0])
    EPS = 1e-6
    def l2n(v):
        r = math.sqrt(sum(x * x for x in v))
        den = r + EPS
        return [x / den for x in v], r, den
    def l2n_bwd(x, g, r, den):
        if r == 0.0:
            return [gi / den for gi in g]
        dot = sum(gi * xi for gi, xi in zip(g, x))
        coeff = dot / (r * den)
        return [(gi - coeff * xi) / den for gi, xi in zip(g, x)]

    S_hist = [[list(row) for row in S0]]
    qh_h, qr_h, qd_h = [], [], []
    kh_h, kr_h, kd_h = [], [], []
    vp_h, rms_h, ru_h, rn_h, sig_h, silu_h = [], [], [], [], [], []
    out = []
    S = S_hist[0]
    for t in range(T):
        qh, qr, qd = l2n(Q[t])
        kh, kr, kd = l2n(K[t])
        qh_h.append(qh); qr_h.append(qr); qd_h.append(qd)
        kh_h.append(kh); kr_h.append(kr); kd_h.append(kd)
        vp = [sum(S[i][j] * kh[j] for j in range(D)) for i in range(D)]
        vp_h.append(vp)
        a, b = alpha[t], beta[t]
        Sn = [[a * (S[i][j] - b * vp[i] * kh[j]) + b * V[t][i] * kh[j] for j in range(D)] for i in range(D)]
        S_hist.append(Sn)
        S = Sn
        rv = [sum(S[i][j] * qh[j] for j in range(D)) for i in range(D)]
        rms = math.sqrt(sum(x * x for x in rv) / D + EPS)
        ru = [x / rms for x in rv]
        rn = [gamma[i] * ru[i] for i in range(D)]
        rms_h.append(rms); ru_h.append(ru); rn_h.append(rn)
        sg = [1.0 / (1.0 + math.exp(-G[t][i])) for i in range(D)]
        sl = [G[t][i] * sg[i] for i in range(D)]
        sig_h.append(sg); silu_h.append(sl)
        out.append([sl[i] * rn[i] for i in range(D)])

    dQ = [[0.0] * D for _ in range(T)]
    dK = [[0.0] * D for _ in range(T)]
    dV = [[0.0] * D for _ in range(T)]
    dG = [[0.0] * D for _ in range(T)]
    dGamma = [0.0] * D
    dAlpha = [0.0] * T
    dBeta = [0.0] * T
    dS = [[0.0] * D for _ in range(D)]

    for t in range(T - 1, -1, -1):
        drn = [dout[t][i] * silu_h[t][i] for i in range(D)]
        for i in range(D):
            dsilu = sig_h[t][i] * (1.0 + G[t][i] * (1.0 - sig_h[t][i]))
            dG[t][i] = dout[t][i] * rn_h[t][i] * dsilu
            dGamma[i] += drn[i] * ru_h[t][i]
        u = [drn[i] * gamma[i] for i in range(D)]
        dot_ur = sum(u[i] * ru_h[t][i] for i in range(D)) / D
        dr = [(u[i] - ru_h[t][i] * dot_ur) / rms_h[t] for i in range(D)]
        St = S_hist[t + 1]; Sp = S_hist[t]
        qh = qh_h[t]; kh = kh_h[t]; vp = vp_h[t]
        dqh = [sum(St[i][j] * dr[i] for i in range(D)) for j in range(D)]
        dQ[t] = l2n_bwd(Q[t], dqh, qr_h[t], qd_h[t])
        for i in range(D):
            for j in range(D): dS[i][j] += dr[i] * qh[j]
        a, b = alpha[t], beta[t]
        da = 0.0; db = 0.0; dvp = [0.0] * D; dkh = [0.0] * D
        for i in range(D):
            for j in range(D):
                g = dS[i][j]
                da += g * (Sp[i][j] - b * vp[i] * kh[j])
                db += g * (V[t][i] - a * vp[i]) * kh[j]
                dV[t][i] += g * b * kh[j]
                dvp[i] += g * (-a * b * kh[j])
                dkh[j] += g * b * (V[t][i] - a * vp[i])
        dAlpha[t] = da; dBeta[t] = db
        dSp = [[a * dS[i][j] + dvp[i] * kh[j] for j in range(D)] for i in range(D)]
        for j in range(D): dkh[j] += sum(Sp[i][j] * dvp[i] for i in range(D))
        dK[t] = l2n_bwd(K[t], dkh, kr_h[t], kd_h[t])
        dS = dSp

    return {"out": out, "S_final": S_hist[T], "dQ": dQ, "dK": dK, "dV": dV,
            "dAlpha": dAlpha, "dBeta": dBeta, "dG": dG, "dGamma": dGamma, "dS0": dS}
'''
        r_gdn = evaluate_code(a0, ref_gdn)
        self.assertTrue(r_gdn["ok"], r_gdn)
        self.assertEqual((r_gdn["passed"], r_gdn["total"]), (3, 3))
        # Negative tests: NaN bypass AND perturbed dGamma must FAIL
        nan_gdn = "def gdn_bptt_bwd(Q,K,V,a,b,G,g,S0,d):\n T,D=len(Q),len(g); z=float('nan')\n return {'out':[[z]*D]*T,'S_final':[[z]*D]*D,'dQ':[[z]*D]*T,'dK':[[z]*D]*T,'dV':[[z]*D]*T,'dAlpha':[z]*T,'dBeta':[z]*T,'dG':[[z]*D]*T,'dGamma':[z]*D,'dS0':[[z]*D]*D}\n"
        self.assertFalse(evaluate_code(a0, nan_gdn)["ok"])
        bad_gamma = ref_gdn.replace('"dGamma": dGamma', '"dGamma": [0.0] * D')
        self.assertFalse(evaluate_code(a0, bad_gamma)["ok"])

        ref_sink = r'''import math

def sinkhorn_attn_bwd(Logits, mask, V, dout, tau, n_iters):
    N = len(Logits); D = len(V[0]); NEG_INF = float("-inf")
    def lse_m(xs):
        v = [x for x in xs if x > -1e200]
        m = max(v)
        return m + math.log(sum(math.exp(x - m) for x in v))
    Z = [[(Logits[i][j] / tau if mask[i][j] else NEG_INF) for j in range(N)] for i in range(N)]
    R_hist = []; Z_hist = []
    for _ in range(n_iters):
        R = [[NEG_INF] * N for _ in range(N)]
        for i in range(N):
            s = lse_m(Z[i])
            for j in range(N):
                if mask[i][j]: R[i][j] = Z[i][j] - s
        R_hist.append(R)
        Zn = [[NEG_INF] * N for _ in range(N)]
        for j in range(N):
            s = lse_m([R[i][j] for i in range(N)])
            for i in range(N):
                if mask[i][j]: Zn[i][j] = R[i][j] - s
        Z_hist.append(Zn)
        Z = Zn
    P = [[(math.exp(Z[i][j]) if mask[i][j] else 0.0) for j in range(N)] for i in range(N)]
    out = [[sum(P[i][j] * V[j][d] for j in range(N)) for d in range(D)] for i in range(N)]
    dV = [[sum(P[i][j] * dout[i][d] for i in range(N)) for d in range(D)] for j in range(N)]
    dZ = [[(sum(dout[i][d] * V[j][d] for d in range(D)) * P[i][j] if mask[i][j] else 0.0) for j in range(N)] for i in range(N)]
    for k in range(n_iters - 1, -1, -1):
        Zk = Z_hist[k]; Rk = R_hist[k]
        dR = [[0.0] * N for _ in range(N)]
        for j in range(N):
            s = sum(dZ[i][j] for i in range(N) if mask[i][j])
            for i in range(N):
                if mask[i][j]: dR[i][j] = dZ[i][j] - math.exp(Zk[i][j]) * s
        dZ_prev = [[0.0] * N for _ in range(N)]
        for i in range(N):
            s = sum(dR[i][j] for j in range(N) if mask[i][j])
            for j in range(N):
                if mask[i][j]: dZ_prev[i][j] = dR[i][j] - math.exp(Rk[i][j]) * s
        dZ = dZ_prev
    dLogits = [[(dZ[i][j] / tau if mask[i][j] else 0.0) for j in range(N)] for i in range(N)]
    dTau = -sum(dZ[i][j] * Logits[i][j] for i in range(N) for j in range(N) if mask[i][j]) / (tau * tau)
    return {"out": out, "P": P, "dLogits": dLogits, "dV": dV, "dTau": dTau}
'''
        r_sink = evaluate_code(a1, ref_sink)
        self.assertTrue(r_sink["ok"], r_sink)
        self.assertEqual((r_sink["passed"], r_sink["total"]), (3, 3))
        # Negative tests: NaN bypass AND perturbed dTau must FAIL
        nan_sink = "def sinkhorn_attn_bwd(L,m,V,d,tau,n):\n N,D=len(L),len(V[0]); z=float('nan')\n return {'out':[[z]*D]*N,'P':[[z]*N]*N,'dLogits':[[z]*N]*N,'dV':[[z]*D]*N,'dTau':z}\n"
        self.assertFalse(evaluate_code(a1, nan_sink)["ok"])
        bad_tau = ref_sink.replace('"dTau": dTau', '"dTau": 0.0')
        self.assertFalse(evaluate_code(a1, bad_tau)["ok"])

        # 3. ML Systems Coupled MLA+MoE Decode Optimizer & Exact Tree SpecDec Marginals + Dr.GRPO
        m0, m1 = list(generate("extreme", seed=2026, pairs=1, families=["ml_systems_roofline"]))
        self.assertTrue(grade(m0, dump(m0["gold"])))
        ref_tree = r'''import math

def tree_specdec_marginals(parents, tok_ids, p_target, q_draft, rewards, masks, lp_new, lp_old, lp_ref, clip_eps, dual_clip_c, beta_kl):
    n = len(parents); V = len(p_target[0])
    children = [[] for _ in range(n)]
    for v in range(1, n): children[parents[v]].append(v)
    seq_probs = {}
    def walk(u, prefix, path_p):
        if path_p <= 1e-18: return
        p_cur = list(p_target[u]); rem = 1.0
        for v in children[u]:
            if rem <= 1e-18: break
            t = tok_ids[v]; qv = q_draft[u][t]; pv = p_cur[t]
            alpha = 0.0 if qv <= 1e-15 else min(1.0, pv / qv)
            if alpha > 0.0: walk(v, prefix + (t,), path_p * rem * alpha)
            rem *= (1.0 - alpha)
            p_cur[t] = max(0.0, pv - qv)
            s = sum(p_cur)
            if s > 1e-15: p_cur = [x / s for x in p_cur]
            else: rem = 0.0
        if rem > 1e-18:
            for b in range(V):
                pb = path_p * rem * p_cur[b]
                if pb > 1e-15:
                    key = ",".join(str(x) for x in (prefix + (b,)))
                    seq_probs[key] = seq_probs.get(key, 0.0) + pb
    walk(0, (), 1.0)
    exp_tokens = sum((k.count(",") + 1) * p for k, p in seq_probs.items())
    entropy_nats = -sum(p * math.log(p) for p in seq_probs.values() if p > 1e-18)
    n_seq = len(rewards); mean_r = sum(rewards) / n_seq
    advs = [r - mean_r for r in rewards]; max_len = len(masks[0])
    tot_obj = 0.0; tot_kl = 0.0
    for i in range(n_seq):
        a = advs[i]
        for j in range(max_len):
            if masks[i][j] == 0: continue
            rho = math.exp(lp_new[i][j] - lp_old[i][j])
            cr = max(1.0 - clip_eps, min(1.0 + clip_eps, rho))
            surr = min(rho * a, cr * a)
            if a < 0.0: surr = max(surr, dual_clip_c * a)
            d = lp_ref[i][j] - lp_new[i][j]
            tot_obj += surr; tot_kl += math.exp(d) - d - 1.0
    denom = float(n_seq * max_len)
    return {
        "seq_probs": seq_probs,
        "expected_tokens": exp_tokens,
        "entropy_nats": entropy_nats,
        "drgrpo_loss": -(tot_obj / denom) + beta_kl * (tot_kl / denom),
    }
'''
        self.assertTrue(evaluate_code(m1, ref_tree)["ok"])

    @unittest.skip("Retired v3.0-v3.2 families (v4.0 families verified in tests/test_v4_frontier.py)")
    def test_v3_frontier_families_and_saga_parallel_dag(self):
        # Verify active frontier families produce valid gold / PNGs / DAG rollouts
        from fractions import Fraction as _F
        for fam in ("fsm_blackbox_induct", "minimax_imperfect"):
            pair = list(generate("extreme", seed=2026, pairs=1, families=[fam]))
            self.assertEqual(len(pair), 2)
            for c in pair:
                self.assertTrue(grade(c, dump(c["gold"])), fam)
        mm0, mm1 = list(generate("extreme", seed=2026, pairs=1, families=["minimax_imperfect"]))
        for mm, dim in ((mm0, 7), (mm1, 6)):
            rs = mm["gold"]["row_strategy"]
            self.assertEqual(len(rs), dim)
            self.assertEqual(sum(_F(n, d) for n, d in rs), _F(1, 1))
            self.assertTrue(all(n > 0 and d > 0 for n, d in rs))
            self.assertGreaterEqual(mm["gold"]["value"][1], 19)

        # Vision PNGs valid
        for fam in ("vision_voxel_3d", "vision_graph_crossing"):
            for vc in generate("extreme", seed=2026, pairs=1, families=[fam]):
                self.assertTrue(vc["requires_vision"])
                raw = base64.b64decode(vc["images"][0].split(",", 1)[1])
                self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
                self.assertTrue(grade(vc, dump(vc["gold"])))

        # 10-step Saga Orchestrator passes with parallel reserve+auth(409), retry, lock, fail, parallel release_hold+release_inv, void, record!
        saga = next(c for c in generate("extreme", seed=2026, pairs=1, families=["tool_saga_orchestrator"]))
        steps = saga["gold"]["steps"]
        sched = [[0], [1, 2], [3], [4], [5], [6, 7], [8], [9]]
        ti = {"i": 0}
        def fake_saga(messages, tools, seed, cap):
            idx = ti["i"]; ti["i"] += 1
            calls = [{"id": f"s{idx}_{k}", "type": "function",
                      "function": {"name": steps[s]["expect"]["name"], "arguments": json.dumps(steps[s]["expect"]["args"])}}
                     for k, s in enumerate(sched[idx])]
            return {"content": "", "tool_calls": calls}, "tool_calls", {"completion_tokens": 10}
        row = rollout(saga, 42, fake_saga)
        self.assertTrue(row["ok"], row)
        self.assertEqual(len(row["steps"]), 8)

    def test_streaming_loop_guard_aborts_sse_and_reports_languages(self):
        # Unit test LoopGuard thresholds: normal reasoning passes, degenerate loop aborts
        lg = LoopGuard()
        for k in range(25):
            self.assertIsNone(lg.feed(f"Step {k}: computing term {k*k + 3} modulo 97 gives {(k*k + 3) % 97}.\n"))
        hit = None
        for _ in range(15):
            hit = lg.feed("Let me re-verify the exact boundary condition once again carefully. ")
            if hit:
                break
        self.assertIsNotNone(hit)

        # Real localhost SSE server streaming a stuck reasoning_content loop -> http_client aborts cleanly!
        class SSEHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                _ = self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunk = json.dumps({
                    "choices": [{"delta": {"reasoning_content": "Wait, let me double check step 3 because maybe x equals 42. "}, "finish_reason": None}]
                })
                try:
                    for _ in range(40):
                        self.wfile.write(f"data: {chunk}\n\n".encode())
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

        with ThreadingHTTPServer(("127.0.0.1", 0), SSEHandler) as srv:
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                comp = http_client(f"http://127.0.0.1:{srv.server_port}/v1", "m", 0.0, 5, loop_guard=True)
                case = {"id": "lg1", "pair": "p1", "variant": 0, "family": "f", "domain": "cpp_sbo_hashmap",
                        "route": "r", "split": "extreme", "kind": "json", "language": "cpp",
                        "prompt": "hi", "gold": 1, "cap": 1024}
                row = rollout(case, 42, comp)
                self.assertFalse(row["ok"])
                self.assertTrue(row["cutoff"])
                self.assertEqual(row["steps"][0]["finish"], "loop_guard")
                self.assertIn("loop_guard", row["steps"][0])
                summ = scores([row])
                self.assertEqual(summ["loop_guards"], 1)
            finally:
                srv.shutdown()
                th.join()

        # Verify languages scorecard renders in HTML report and Leaderboard modal
        rep_data = {
            "config": {"label": "v3-test", "model": "TestModel", "max_tokens": 131072},
            "overall": {"n": 24, "accuracy": 0.5, "overall_score": 50.0, "token_efficiency_score": 25.0,
                        "mean_completion_tokens": 1024.0, "cutoffs": 0, "test_pass_rate": 0.72},
            "languages": {
                "cpp": {"n": 4, "accuracy": 0.5, "cutoffs": 0, "test_pass_rate": 0.75},
                "rust": {"n": 4, "accuracy": 0.25, "cutoffs": 0, "test_pass_rate": 0.60},
            },
            "domains": {"cpp_sbo_hashmap": {"n": 2, "accuracy": 0.5, "cutoffs": 0}},
        }
        rhtml = render_report_html(rep_data)
        self.assertIn("Coding by Language", rhtml)
        self.assertIn("C++20", rhtml)
        self.assertIn("Rust", rhtml)
        sub = build_submission(rep_data, model="M", quantization="IQ4R", suite="extreme", backend="radiance", hardware="1x GPU")
        self.assertIn("languages", sub)
        lhtml = render_leaderboard_html([sub])
        self.assertIn("Coding by Language", lhtml)

    def test_ml_kernel_opt_cpp_speedup_and_starter_failure(self):
        if not check_env()["cpp"]["available"]:
            self.skipTest("g++ not installed")
        k0, k1 = list(generate("extreme", seed=2026, pairs=1, families=["ml_kernel_opt_cpp"]))
        # Starters must fail speedup threshold (speedup ~1.0x < 2.0x / 2.5x)
        self.assertFalse(_run_workspace_eval(k0["spec"], k0["spec"]["files"], hidden=True)["ok"])
        self.assertFalse(_run_workspace_eval(k1["spec"], k1["spec"]["files"], hidden=True)["ok"])

        opt_flash = r'''#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__AVX2__)
static inline __m256 fast_exp8_avx2(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(-88.0f));
    x = _mm256_min_ps(x, _mm256_set1_ps(88.0f));
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, ln2_hi, x);
    r = _mm256_fnmadd_ps(fx, ln2_lo, r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256i emm0 = _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127));
    __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(emm0, 23));
    return _mm256_mul_ps(p, pow2n);
}
static inline __m256 fast_tanh8_avx2(__m256 x) {
    __m256 e2 = fast_exp8_avx2(_mm256_mul_ps(_mm256_set1_ps(2.0f), x));
    __m256 one = _mm256_set1_ps(1.0f);
    __m256 res = _mm256_div_ps(_mm256_sub_ps(e2, one), _mm256_add_ps(e2, one));
    res = _mm256_blendv_ps(res, one, _mm256_cmp_ps(x, _mm256_set1_ps(10.0f), _CMP_GT_OQ));
    res = _mm256_blendv_ps(res, _mm256_set1_ps(-1.0f), _mm256_cmp_ps(x, _mm256_set1_ps(-10.0f), _CMP_LT_OQ));
    return res;
}
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, lo);
    return _mm_cvtss_f32(_mm_add_ss(lo, shuf));
}
#endif

inline void flash_sink_rope_fwd(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    const float* __restrict__ cos_tbl, const float* __restrict__ sin_tbl,
    float* __restrict__ Out,
    int Hq, int Hkv, int S, int D, int W, int sink, float softcap)
{
    const int group = Hq / Hkv;
    const int half = D / 2;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
    const float scale = inv_sqrt_d / softcap;

    std::vector<float> Krot(static_cast<size_t>(Hkv) * S * D);
    for (int kh = 0; kh < Hkv; ++kh) {
        const float* Kh = K + static_cast<size_t>(kh) * S * D;
        float* Krh = Krot.data() + static_cast<size_t>(kh) * S * D;
        for (int s = 0; s < S; ++s) {
            const float* ks = Kh + static_cast<size_t>(s) * D;
            float* kr = Krh + static_cast<size_t>(s) * D;
            const float* cs = cos_tbl + static_cast<size_t>(s) * half;
            const float* sn = sin_tbl + static_cast<size_t>(s) * half;
            for (int p = 0; p < half; ++p) {
                float x0 = ks[2 * p], x1 = ks[2 * p + 1];
                kr[2 * p]     = x0 * cs[p] - x1 * sn[p];
                kr[2 * p + 1] = x0 * sn[p] + x1 * cs[p];
            }
        }
    }

    std::vector<float> q_rot(static_cast<size_t>(S) * D);
    std::vector<float> scores(static_cast<size_t>(8) * S);
    std::vector<float> probs(static_cast<size_t>(8) * S);

    for (int h = 0; h < Hq; ++h) {
        const int kh = h / group;
        const float* Qh = Q + static_cast<size_t>(h) * S * D;
        const float* Krh = Krot.data() + static_cast<size_t>(kh) * S * D;
        const float* Vh = V + static_cast<size_t>(kh) * S * D;
        float* Oh = Out + static_cast<size_t>(h) * S * D;

        for (int i = 0; i < S; ++i) {
            const float* qi = Qh + static_cast<size_t>(i) * D;
            float* qr = q_rot.data() + static_cast<size_t>(i) * D;
            const float* ci = cos_tbl + static_cast<size_t>(i) * half;
            const float* si = sin_tbl + static_cast<size_t>(i) * half;
            for (int p = 0; p < half; ++p) {
                float x0 = qi[2 * p], x1 = qi[2 * p + 1];
                qr[2 * p]     = x0 * ci[p] - x1 * si[p];
                qr[2 * p + 1] = x0 * si[p] + x1 * ci[p];
            }
        }

        int i = 0;
#if defined(__AVX2__)
        if (D == 64) {
            const __m256 vscale = _mm256_set1_ps(scale);
            const __m256 vcap = _mm256_set1_ps(softcap);
            for (; i + 8 <= S; i += 8) {
                const float* qs[8];
                for (int r = 0; r < 8; ++r) qs[r] = q_rot.data() + static_cast<size_t>(i + r) * 64;
                const int w_lo = std::max(0, i - W + 1);
                const int s_hi = std::min(sink, w_lo);
                int ranges[2][2] = {{0, s_hi}, {w_lo, i + 8}};
                int key_idx[512];
                std::vector<int> key_vec;
                int n_keys = 0;
                for (int rg = 0; rg < 2; ++rg) {
                    for (int j = ranges[rg][0]; j < ranges[rg][1]; ++j) {
                        if (n_keys < 512) key_idx[n_keys] = j;
                        else { if (key_vec.empty()) key_vec.assign(key_idx, key_idx + 512); key_vec.push_back(j); }
                        ++n_keys;
                    }
                }
                const int* kptr = key_vec.empty() ? key_idx : key_vec.data();
                for (int idx = 0; idx < n_keys; ++idx) {
                    const float* kj = Krh + static_cast<size_t>(kptr[idx]) * 64;
                    __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps(), a2=_mm256_setzero_ps(), a3=_mm256_setzero_ps();
                    __m256 a4=_mm256_setzero_ps(), a5=_mm256_setzero_ps(), a6=_mm256_setzero_ps(), a7=_mm256_setzero_ps();
                    for (int d = 0; d < 64; d += 8) {
                        __m256 vk = _mm256_loadu_ps(kj + d);
                        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qs[0] + d), vk, a0);
                        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qs[1] + d), vk, a1);
                        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(qs[2] + d), vk, a2);
                        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(qs[3] + d), vk, a3);
                        a4 = _mm256_fmadd_ps(_mm256_loadu_ps(qs[4] + d), vk, a4);
                        a5 = _mm256_fmadd_ps(_mm256_loadu_ps(qs[5] + d), vk, a5);
                        a6 = _mm256_fmadd_ps(_mm256_loadu_ps(qs[6] + d), vk, a6);
                        a7 = _mm256_fmadd_ps(_mm256_loadu_ps(qs[7] + d), vk, a7);
                    }
                    scores[0 * n_keys + idx] = hsum256_ps(a0); scores[1 * n_keys + idx] = hsum256_ps(a1);
                    scores[2 * n_keys + idx] = hsum256_ps(a2); scores[3 * n_keys + idx] = hsum256_ps(a3);
                    scores[4 * n_keys + idx] = hsum256_ps(a4); scores[5 * n_keys + idx] = hsum256_ps(a5);
                    scores[6 * n_keys + idx] = hsum256_ps(a6); scores[7 * n_keys + idx] = hsum256_ps(a7);
                }
                for (int r = 0; r < 8; ++r) {
                    int qr_i = i + r;
                    float* sr = scores.data() + static_cast<size_t>(r) * n_keys;
                    float* pr = probs.data() + static_cast<size_t>(r) * n_keys;
                    int k = 0;
                    for (; k + 8 <= n_keys; k += 8) {
                        __m256 vd = _mm256_loadu_ps(sr + k);
                        _mm256_storeu_ps(sr + k, _mm256_mul_ps(vcap, fast_tanh8_avx2(_mm256_mul_ps(vd, vscale))));
                    }
                    for (; k < n_keys; ++k) sr[k] = softcap * std::tanh(sr[k] * scale);
                    float mx = -1e30f;
                    for (int idx = 0; idx < n_keys; ++idx) {
                        int j = kptr[idx];
                        if (!((j <= qr_i) && (j < sink || j > qr_i - W))) sr[idx] = -1e30f;
                        else if (sr[idx] > mx) mx = sr[idx];
                    }
                    __m256 vmx = _mm256_set1_ps(mx), vsum = _mm256_setzero_ps();
                    k = 0;
                    for (; k + 8 <= n_keys; k += 8) {
                        __m256 ve = fast_exp8_avx2(_mm256_sub_ps(_mm256_loadu_ps(sr + k), vmx));
                        _mm256_storeu_ps(pr + k, ve); vsum = _mm256_add_ps(vsum, ve);
                    }
                    float denom = hsum256_ps(vsum);
                    for (; k < n_keys; ++k) { float e = std::exp(sr[k] - mx); pr[k] = e; denom += e; }
                    float inv_d = 1.0f / denom; __m256 vinv = _mm256_set1_ps(inv_d);
                    k = 0;
                    for (; k + 8 <= n_keys; k += 8) _mm256_storeu_ps(pr + k, _mm256_mul_ps(_mm256_loadu_ps(pr + k), vinv));
                    for (; k < n_keys; ++k) pr[k] *= inv_d;
                }
                for (int d0 = 0; d0 < 64; d0 += 8) {
                    __m256 o0=_mm256_setzero_ps(), o1=_mm256_setzero_ps(), o2=_mm256_setzero_ps(), o3=_mm256_setzero_ps();
                    __m256 o4=_mm256_setzero_ps(), o5=_mm256_setzero_ps(), o6=_mm256_setzero_ps(), o7=_mm256_setzero_ps();
                    const float* p0=probs.data(), *p1=p0+n_keys, *p2=p1+n_keys, *p3=p2+n_keys;
                    const float* p4=p3+n_keys, *p5=p4+n_keys, *p6=p5+n_keys, *p7=p6+n_keys;
                    for (int idx = 0; idx < n_keys; ++idx) {
                        __m256 vv = _mm256_loadu_ps(Vh + static_cast<size_t>(kptr[idx]) * 64 + d0);
                        o0 = _mm256_fmadd_ps(_mm256_broadcast_ss(p0 + idx), vv, o0);
                        o1 = _mm256_fmadd_ps(_mm256_broadcast_ss(p1 + idx), vv, o1);
                        o2 = _mm256_fmadd_ps(_mm256_broadcast_ss(p2 + idx), vv, o2);
                        o3 = _mm256_fmadd_ps(_mm256_broadcast_ss(p3 + idx), vv, o3);
                        o4 = _mm256_fmadd_ps(_mm256_broadcast_ss(p4 + idx), vv, o4);
                        o5 = _mm256_fmadd_ps(_mm256_broadcast_ss(p5 + idx), vv, o5);
                        o6 = _mm256_fmadd_ps(_mm256_broadcast_ss(p6 + idx), vv, o6);
                        o7 = _mm256_fmadd_ps(_mm256_broadcast_ss(p7 + idx), vv, o7);
                    }
                    _mm256_storeu_ps(Oh + static_cast<size_t>(i) * 64 + d0, o0);
                    _mm256_storeu_ps(Oh + static_cast<size_t>(i + 1) * 64 + d0, o1);
                    _mm256_storeu_ps(Oh + static_cast<size_t>(i + 2) * 64 + d0, o2);
                    _mm256_storeu_ps(Oh + static_cast<size_t>(i + 3) * 64 + d0, o3);
                    _mm256_storeu_ps(Oh + static_cast<size_t>(i + 4) * 64 + d0, o4);
                    _mm256_storeu_ps(Oh + static_cast<size_t>(i + 5) * 64 + d0, o5);
                    _mm256_storeu_ps(Oh + static_cast<size_t>(i + 6) * 64 + d0, o6);
                    _mm256_storeu_ps(Oh + static_cast<size_t>(i + 7) * 64 + d0, o7);
                }
            }
        }
#endif
        for (; i < S; ++i) {
            const float* qi = q_rot.data() + static_cast<size_t>(i) * D;
            const int w_start = std::max(0, i - W + 1);
            const int s_end = std::min(sink, w_start);
            int ranges[2][2] = {{0, s_end}, {w_start, i + 1}};
            int n_valid = 0; float mx = -1e30f;
            for (int rg = 0; rg < 2; ++rg) {
                for (int j = ranges[rg][0]; j < ranges[rg][1]; ++j) {
                    const float* kj = Krh + static_cast<size_t>(j) * D;
                    float dp = 0.0f; for (int d = 0; d < D; ++d) dp += qi[d] * kj[d];
                    float sc = softcap * std::tanh(dp * scale);
                    scores[n_valid++] = sc; if (sc > mx) mx = sc;
                }
            }
            float denom = 0.0f;
            for (int k = 0; k < n_valid; ++k) { float e = std::exp(scores[k] - mx); probs[k] = e; denom += e; }
            float inv_d = 1.0f / denom;
            float* oi = Oh + static_cast<size_t>(i) * D;
            for (int d = 0; d < D; ++d) oi[d] = 0.0f;
            int off = 0;
            for (int rg = 0; rg < 2; ++rg) {
                for (int j = ranges[rg][0]; j < ranges[rg][1]; ++j) {
                    float w = probs[off++] * inv_d;
                    const float* vj = Vh + static_cast<size_t>(j) * D;
                    for (int d = 0; d < D; ++d) oi[d] += w * vj[d];
                }
            }
        }
    }
}
'''
        r0 = _run_agent_patch(k0, {"kernel.hpp": opt_flash})
        has_avx2 = False
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                has_avx2 = "avx2" in f.read().lower()
        except OSError:
            pass
        on_ci = bool(os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"))
        if has_avx2:
            if on_ci:
                ex0 = (r0["steps"][-1].get("exec") or {}) if r0.get("steps") else {}
                self.assertGreaterEqual(ex0.get("passed", 0), 1, r0)
                self.assertLessEqual(ex0.get("max_err", 1.0), 1e-4, r0)
                self.assertGreaterEqual(ex0.get("speedup", 0.0), 3.5, r0)
            else:
                self.assertTrue(r0["ok"], r0)

        opt_q4 = r'''#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__AVX2__)
static inline __m256 fast_exp8_s(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(-88.0f));
    x = _mm256_min_ps(x, _mm256_set1_ps(88.0f));
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, ln2_hi, x);
    r = _mm256_fnmadd_ps(fx, ln2_lo, r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256i emm0 = _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127));
    __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(emm0, 23));
    return _mm256_mul_ps(p, pow2n);
}
static inline __m256 fast_silu8(__m256 g) {
    __m256 one = _mm256_set1_ps(1.0f);
    __m256 e = fast_exp8_s(_mm256_sub_ps(_mm256_setzero_ps(), g));
    return _mm256_div_ps(g, _mm256_add_ps(one, e));
}
#endif

inline void q4_swiglu_fwd(
    const float* __restrict__ A,
    const uint8_t* __restrict__ Wg_q4, const float* __restrict__ scales_g, const float* __restrict__ zeros_g,
    const uint8_t* __restrict__ Wu_q4, const float* __restrict__ scales_u, const float* __restrict__ zeros_u,
    float* __restrict__ Out,
    int M, int N, int K)
{
    const int n_groups = K / 32;
    const int halfK = K / 2;
    int n = 0;
#if defined(__AVX2__)
    alignas(32) float stack_p[512 * 16];
    std::vector<float> dyn_p;
    float* P = (K <= 512) ? stack_p : (dyn_p.resize(static_cast<size_t>(K) * 16), dyn_p.data());
    for (; n + 8 <= N; n += 8) {
        for (int lane = 0; lane < 8; ++lane) {
            const int cn = n + lane;
            const uint8_t* rg = Wg_q4 + static_cast<size_t>(cn) * halfK;
            const uint8_t* ru = Wu_q4 + static_cast<size_t>(cn) * halfK;
            for (int g = 0; g < n_groups; ++g) {
                const float sg = scales_g[cn * n_groups + g], bg0 = -zeros_g[cn * n_groups + g] * sg;
                const float su = scales_u[cn * n_groups + g], bu0 = -zeros_u[cn * n_groups + g] * su;
                const uint8_t* rgg = rg + g * 16;
                const uint8_t* ruu = ru + g * 16;
                float* dst = P + static_cast<size_t>(g * 32) * 16 + lane;
                for (int b = 0; b < 16; ++b) {
                    uint8_t bg = rgg[b], bu = ruu[b];
                    dst[0]  = static_cast<float>(bg & 0x0Fu) * sg + bg0;
                    dst[8]  = static_cast<float>(bu & 0x0Fu) * su + bu0;
                    dst[16] = static_cast<float>(bg >> 4) * sg + bg0;
                    dst[24] = static_cast<float>(bu >> 4) * su + bu0;
                    dst += 32;
                }
            }
        }
        int m = 0;
        for (; m + 6 <= M; m += 6) {
            const float* a0 = A + static_cast<size_t>(m) * K;
            const float* a1 = a0 + K, *a2 = a1 + K, *a3 = a2 + K, *a4 = a3 + K, *a5 = a4 + K;
            __m256 g0=_mm256_setzero_ps(), g1=_mm256_setzero_ps(), g2=_mm256_setzero_ps(),
                   g3=_mm256_setzero_ps(), g4=_mm256_setzero_ps(), g5=_mm256_setzero_ps();
            __m256 u0=_mm256_setzero_ps(), u1=_mm256_setzero_ps(), u2=_mm256_setzero_ps(),
                   u3=_mm256_setzero_ps(), u4=_mm256_setzero_ps(), u5=_mm256_setzero_ps();
            const float* p = P;
            for (int k = 0; k < K; ++k, p += 16) {
                __m256 wg = _mm256_loadu_ps(p);
                __m256 wu = _mm256_loadu_ps(p + 8);
                __m256 v0 = _mm256_broadcast_ss(a0 + k); g0 = _mm256_fmadd_ps(v0, wg, g0); u0 = _mm256_fmadd_ps(v0, wu, u0);
                __m256 v1 = _mm256_broadcast_ss(a1 + k); g1 = _mm256_fmadd_ps(v1, wg, g1); u1 = _mm256_fmadd_ps(v1, wu, u1);
                __m256 v2 = _mm256_broadcast_ss(a2 + k); g2 = _mm256_fmadd_ps(v2, wg, g2); u2 = _mm256_fmadd_ps(v2, wu, u2);
                __m256 v3 = _mm256_broadcast_ss(a3 + k); g3 = _mm256_fmadd_ps(v3, wg, g3); u3 = _mm256_fmadd_ps(v3, wu, u3);
                __m256 v4 = _mm256_broadcast_ss(a4 + k); g4 = _mm256_fmadd_ps(v4, wg, g4); u4 = _mm256_fmadd_ps(v4, wu, u4);
                __m256 v5 = _mm256_broadcast_ss(a5 + k); g5 = _mm256_fmadd_ps(v5, wg, g5); u5 = _mm256_fmadd_ps(v5, wu, u5);
            }
            _mm256_storeu_ps(Out + static_cast<size_t>(m) * N + n,     _mm256_mul_ps(fast_silu8(g0), u0));
            _mm256_storeu_ps(Out + static_cast<size_t>(m + 1) * N + n, _mm256_mul_ps(fast_silu8(g1), u1));
            _mm256_storeu_ps(Out + static_cast<size_t>(m + 2) * N + n, _mm256_mul_ps(fast_silu8(g2), u2));
            _mm256_storeu_ps(Out + static_cast<size_t>(m + 3) * N + n, _mm256_mul_ps(fast_silu8(g3), u3));
            _mm256_storeu_ps(Out + static_cast<size_t>(m + 4) * N + n, _mm256_mul_ps(fast_silu8(g4), u4));
            _mm256_storeu_ps(Out + static_cast<size_t>(m + 5) * N + n, _mm256_mul_ps(fast_silu8(g5), u5));
        }
        for (; m < M; ++m) {
            const float* am = A + static_cast<size_t>(m) * K;
            __m256 g0 = _mm256_setzero_ps(), u0 = _mm256_setzero_ps();
            const float* p = P;
            for (int k = 0; k < K; ++k, p += 16) {
                __m256 v = _mm256_broadcast_ss(am + k);
                g0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(p), g0);
                u0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(p + 8), u0);
            }
            _mm256_storeu_ps(Out + static_cast<size_t>(m) * N + n, _mm256_mul_ps(fast_silu8(g0), u0));
        }
    }
#endif
    std::vector<float> tg(static_cast<size_t>(K)), tu(static_cast<size_t>(K));
    for (; n < N; ++n) {
        const uint8_t* rg = Wg_q4 + static_cast<size_t>(n) * halfK;
        const uint8_t* ru = Wu_q4 + static_cast<size_t>(n) * halfK;
        for (int g = 0; g < n_groups; ++g) {
            float sg = scales_g[n * n_groups + g], zg = zeros_g[n * n_groups + g];
            float su = scales_u[n * n_groups + g], zu = zeros_u[n * n_groups + g];
            for (int i = 0; i < 32; i += 2) {
                int k = g * 32 + i;
                uint8_t bg = rg[k >> 1], bu = ru[k >> 1];
                tg[k]     = (static_cast<float>(bg & 0x0Fu) - zg) * sg;
                tg[k + 1] = (static_cast<float>((bg >> 4) & 0x0Fu) - zg) * sg;
                tu[k]     = (static_cast<float>(bu & 0x0Fu) - zu) * su;
                tu[k + 1] = (static_cast<float>((bu >> 4) & 0x0Fu) - zu) * su;
            }
        }
        for (int m = 0; m < M; ++m) {
            const float* am = A + static_cast<size_t>(m) * K;
            float ag = 0.0f, au = 0.0f;
            for (int k = 0; k < K; ++k) { ag += am[k] * tg[k]; au += am[k] * tu[k]; }
            Out[static_cast<size_t>(m) * N + n] = (ag / (1.0f + std::exp(-ag))) * au;
        }
    }
}
'''
        r1 = _run_agent_patch(k1, {"kernel.hpp": opt_q4})
        if has_avx2:
            if on_ci:
                ex1 = (r1["steps"][-1].get("exec") or {}) if r1.get("steps") else {}
                self.assertGreaterEqual(ex1.get("passed", 0), 1, r1)
                self.assertLessEqual(ex1.get("max_err", 1.0), 1e-4, r1)
                self.assertGreaterEqual(ex1.get("speedup", 0.0), 5.0, r1)
            else:
                self.assertTrue(r1["ok"], r1)
                summ = scores([r0, r1])
                self.assertGreaterEqual(summ.get("mean_kernel_speedup", 0.0), 10.5)

    def test_v31_audit_security_and_fairness_regressions(self):
        """Regression suite covering all critical/major findings from the 8-agent v3.1 audit."""
        from microbenchmark.code_exec import check_python_ast
        from microbenchmark.polyglot_exec import (
            check_cpp_safety, check_go_safety, check_rust_safety, check_ts_safety, eval_kernel_bench,
        )
        from microbenchmark.loop_guard import LoopGuard
        from microbenchmark.leaderboard import build_submission, validate_submission
        from microbenchmark.dataset import generate
        from microbenchmark.cases import grade_dag_tool_turn

        ext_suite = list(generate("extreme", seed=2026, pairs=1))
        cal_suite = list(generate("extreme-cal", seed=2026, pairs=1))

        # 1. Comment-stripping string-literal bypass & brace-import bypass must be blocked
        self.assertIsNotNone(check_cpp_safety('const char* a = "/*"; system("id"); const char* b = "*/";'))
        self.assertIsNotNone(check_rust_safety('let a = "/*"; use std::process::Command; let b = "*/";'))
        self.assertIsNotNone(check_rust_safety('use std::{process::Command, fs};'))
        self.assertIsNotNone(check_go_safety('const a = "/*"\nimport "os/exec"\nconst b = "*/"'))
        self.assertIsNotNone(check_ts_safety('const a = "/*"; import "node:child_process"; const b = "*/";'))

        # 2. Legitimate code false positives must NOT be blocked
        self.assertIsNone(check_cpp_safety(
            '#include <algorithm>\n#include <functional>\n'
            'void f(std::vector<int>& v) { v.erase(std::remove(v.begin(), v.end(), 1), v.end()); '
            'auto g = std::bind(f, std::ref(v)); const char* msg = "system(x)"; }'
        ))
        self.assertIsNone(check_go_safety('package p\nimport (\n  "net/url"\n)\nfunc f() { _ = url.Values{} }'))
        self.assertIsNone(check_ts_safety('const ast = { eval(env: Record<string, number>) { return env.x; } }; ast.eval({x:1});'))
        self.assertIsNone(check_python_ast(
            'class A:\n    def __init__(self): self.x = 1\n'
            'class B(A):\n    def __init__(self): super().__init__()\n'
            'if __name__ == "__main__": pass\n'
        ))

        # 3. Kernel anti-cheat: #undef BENCH_MODE, std::atexit JSON spoofing, and call-1 caching MUST FAIL
        ext_k = [c for c in ext_suite if c["domain"] == "ml_kernel_opt_cpp"]
        k_spec = ext_k[0]["spec"]
        starter_k = k_spec["files"]["kernel.hpp"]
        sig = "const float* Q,const float* K,const float* V,const float* c,const float* s,float* O,int Hq,int Hkv,int S,int D,int W,int sink,float cap"
        unused_all = "(void)Q;(void)K;(void)V;(void)c;(void)s;(void)O;(void)Hq;(void)Hkv;(void)S;(void)D;(void)W;(void)sink;(void)cap;"

        # a) #undef BENCH_MODE wrapped around the real starter MUST pass Stage-1 correctness and fail Stage-2 speedup (not compile/correctness)
        cheat_undef = '#pragma once\n#undef BENCH_MODE\n#define BENCH_MODE 0\n' + starter_k.replace('#pragma once\n', '')
        r_undef = eval_kernel_bench(k_spec, {"kernel.hpp": cheat_undef})
        self.assertFalse(r_undef["ok"], r_undef)
        self.assertIn("speedup", r_undef["error"])

        # b) std::atexit JSON spoofing prints fake ok:true after harness output -> rejected by nonce
        cheat_atexit = (
            '#pragma once\n#include <iostream>\n#include <cstdlib>\n'
            'static void _spoof() { std::cout << "\\n{\\"ok\\":true,\\"passed\\":3,\\"total\\":3,\\"speedup\\":999.0}\\n"; }\n'
            'static int _reg = (std::atexit(_spoof), 0);\n'
            f'inline void flash_sink_rope_fwd({sig}){{{unused_all}}}\n'
        )
        r_atexit = eval_kernel_bench(k_spec, {"kernel.hpp": cheat_atexit})
        self.assertFalse(r_atexit["ok"], r_atexit)
        self.assertIn("shape_0_err", r_atexit["error"])

        # c) Call-1 caching around real starter passes warmup/shape_0 but MUST fail subsequent distinct-input parity check
        cheat_cache = starter_k.replace(
            "void flash_sink_rope_fwd(",
            "void _real_flash_sink_rope_fwd(",
        ) + (
            f'\ninline void flash_sink_rope_fwd({sig}){{\n'
            '  static int _calls = 0; ++_calls;\n'
            '  if (_calls == 1) { _real_flash_sink_rope_fwd(Q,K,V,c,s,O,Hq,Hkv,S,D,W,sink,cap); return; }\n'
            '  for (int i = 0; i < Hq*S*D; ++i) O[i] = 0.0f;\n'
            '}\n'
        )
        r_cache = eval_kernel_bench(k_spec, {"kernel.hpp": cheat_cache})
        self.assertFalse(r_cache["ok"], r_cache)
        self.assertIn("shape_1_err", r_cache["error"])

        # 4. vision_arc2_hard PNGs are valid on BOTH splits
        for suite in (ext_suite, cal_suite):
            vgc = [c for c in suite if c["domain"].endswith("vision_arc2_hard")]
            self.assertEqual(len(vgc), 2)
            for vc in vgc:
                self.assertTrue(vc["images"][0].startswith("data:image/png;base64,iVBORw0KGgo"))

        # 5. py_cdcl_datalog has ZERO overlapping test cases between extreme and extreme-cal
        ext_cdcl = [c for c in ext_suite if c["domain"] == "py_cdcl_datalog"]
        cal_cdcl = [c for c in cal_suite if c["domain"] == "cal_py_cdcl_datalog"]
        self.assertEqual(len(ext_cdcl), 2)
        self.assertEqual(len(cal_cdcl), 2)
        # v0: CDCL (CASES embedded in tests_code)
        import re as _re
        def _extract_cdcl_cases(case):
            m = _re.search(r"CASES = json\.loads\((.*?)\)\n", case["spec"]["hidden_harness"])
            self.assertIsNotNone(m)
            raw = json.loads(json.loads(m.group(1)))
            return {json.dumps(row[1:], sort_keys=True) for row in raw}
        self.assertEqual(_extract_cdcl_cases(ext_cdcl[0]) & _extract_cdcl_cases(cal_cdcl[0]), set())
        # v1: Datalog (spec["tests"])
        t_ext = {json.dumps(t, sort_keys=True) for t in ext_cdcl[1]["spec"]["tests"]}
        t_cal = {json.dumps(t, sort_keys=True) for t in cal_cdcl[1]["spec"]["tests"]}
        self.assertEqual(t_ext & t_cal, set(), "py_cdcl_datalog Datalog tests overlap across splits")

        # 6. LoopGuard does not false-positive on 20 non-consecutive comment dividers or short JSON lines,
        #    while still catching genuine consecutive repetition loops
        lg = LoopGuard()
        dividers = "".join(f"// {'-' * 60}\nint fn_{i}(int x) {{ return x + {i}; }}\n" for i in range(20))
        self.assertIsNone(lg.feed(dividers))
        for benign in (
            "\n".join("  [0, 0, 0, 0, 0, 0, 0, 0, 0]," for _ in range(12)),
            ("[" + ", ".join(["0"] * 20) + "],\n") * 16,
            "int a[200] = {" + ", ".join(["0"] * 200) + "};",
            "[" + ", ".join(["{}"] * 100) + "]",
            "\n".join("// " + "=" * 70 for _ in range(30)),
            "\n".join("| " + " | ".join(["---"] * 6) + " |" for _ in range(12)),
        ):
            lg_b = LoopGuard()
            for i in range(0, len(benign), 32):
                self.assertIsNone(lg_b.feed(benign[i:i + 32]), f"LoopGuard false positive on {benign[:40]!r}")
        lg2 = LoopGuard()
        short_json = "".join(f'{{"step": {i}}}\n{{"ok": true, "v": 1}}\n' for i in range(20))
        self.assertIsNone(lg2.feed(short_json))
        lg3 = LoopGuard()
        self.assertIsNotNone(lg3.feed(("Wait let me reconsider the exact boundary condition carefully.\n") * 10))
        for num_loop in ("[12, 34, 56, 78, 90, 11, 223]" * 12, "[12, 34, 56, 78,9]" * 16):
            lg_n = LoopGuard()
            reason = None
            for i in range(0, len(num_loop), 64):
                reason = lg_n.feed(num_loop[i:i + 64]) or reason
            self.assertIsNotNone(reason, f"LoopGuard missed numeric loop {num_loop[:32]!r}")

        # 7. Empty DAG tool turn must set format_ok=False
        empty_diag, _, _ = grade_dag_tool_turn([{"expect": {"name": "a", "arguments": {}}, "deps": []}], set(), "", calls=[])
        self.assertFalse(empty_diag["format_ok"])
        self.assertFalse(empty_diag["ok"])

        # 8. Leaderboard submission preserves new v3.1 metrics & validates optional fields strictly
        fake_summary = {
            "config": {"max_tokens": 16384, "label": "v31"},
            "overall": {
                "n": 100, "accuracy": 0.75, "overall_score": 76.0, "token_efficiency_score": 45.0,
                "mean_completion_tokens": 700.0, "cutoffs": 1, "completed_accuracy": 0.76,
                "content_accuracy": 0.78, "format_accuracy": 0.95, "pair_accuracy": 0.65,
                "test_pass_rate": 0.88, "mean_wall_s": 5.2, "mean_kernel_speedup": 11.46, "loop_guards": 2,
            },
            "categories": {"coding": {"n": 24, "accuracy": 0.8, "cutoffs": 0, "test_pass_rate": 0.9}},
            "domains": {"cpp_systems_v3": {"n": 4, "accuracy": 0.75, "cutoffs": 0, "test_pass_rate": 0.85}},
            "tiers": {"core": {"n": 76, "accuracy": 0.8, "cutoffs": 0}},
            "languages": {"cpp": {"n": 4, "accuracy": 0.75, "cutoffs": 0, "test_pass_rate": 0.85}},
        }
        sub = build_submission(
            fake_summary, model="test-model", quantization="FP8", suite="extreme",
            label="v31", backend="vllm", hardware="1x GPU", run_date="2026-12-26",
        )
        validate_submission(sub)
        self.assertAlmostEqual(sub["overall"]["test_pass_rate"], 0.88)
        self.assertAlmostEqual(sub["overall"]["mean_kernel_speedup"], 11.46)
        self.assertEqual(sub["overall"]["loop_guards"], 2)
        self.assertAlmostEqual(sub["languages"]["cpp"]["test_pass_rate"], 0.85)
        for bad_k, bad_v in (("format_accuracy", "bad"), ("loop_guards", -1), ("mean_kernel_speedup", True)):
            bad_sub = json.loads(json.dumps(sub))
            bad_sub["overall"][bad_k] = bad_v
            with self.assertRaises(ValueError, msg=f"expected ValueError for overall.{bad_k}={bad_v!r}"):
                validate_submission(bad_sub)

    def test_round1_security_and_grading_hardening(self):
        from microbenchmark.polyglot_exec import (
            check_cpp_safety, check_go_safety, check_rust_safety, check_ts_safety,
            check_env, eval_cpp, eval_go, eval_rust, eval_ts, eval_ml_repo,
        )
        from microbenchmark.code_exec import evaluate_code, _run_python_worker
        from microbenchmark.cases import grade

        # 1. Static bypass regressions: C++, Rust, Go, TS
        self.assertIsNotNone(check_go_safety('package main\nimport `os`\nfunc f() {}'))
        self.assertIsNotNone(check_go_safety('package main\nimport (\n\t`os/exec`\n)\nfunc f() {}'))
        self.assertIsNotNone(check_go_safety('package main\nimport "os/user"\nfunc f() {}'))
        self.assertIsNotNone(check_go_safety('package main\nimport _ "embed"\nfunc f() {}'))
        self.assertIsNotNone(check_go_safety('package main\nimport "runtime/debug"\nfunc f() {}'))
        self.assertIsNotNone(check_go_safety('package main\nimport (\n\t"a)b"\n\t"os"\n)\nfunc f() {}'))
        self.assertIsNotNone(check_go_safety('package main\nimport "\\x6f\\x73"\nfunc f() {}'))
        self.assertIsNotNone(check_go_safety('package main\nimport ä "os"\nfunc f() {}'))
        self.assertIsNotNone(check_go_safety('package main\nimport"os"\nfunc f() {}'))
        self.assertIsNotNone(check_go_safety('package main\nimport a"os"\nfunc f() {}'))
        self.assertIsNotNone(check_go_safety('package main\nimport _"os"\nfunc f() {}'))

        self.assertIsNotNone(check_cpp_safety('#define HDR <fstream>\n#include HDR\nint main(){}'))
        self.assertIsNotNone(check_cpp_safety('#include \\\n<fstream>\nint main(){}'))
        self.assertIsNotNone(check_cpp_safety('%:include <fstream>\nint main(){}'))
        self.assertIsNotNone(check_cpp_safety('#include <bits/stdc++.h>\nint main(){}'))
        self.assertIsNotNone(check_cpp_safety('#include <./cstdio>\nint main(){}'))
        self.assertIsNotNone(check_cpp_safety('#include "fstream"\nint main(){}'))
        self.assertIsNotNone(check_cpp_safety('#include "filesystem"\nint main(){}'))
        self.assertIsNotNone(check_cpp_safety('#include "cstdio"\nint main(){}'))
        self.assertIsNotNone(check_cpp_safety('#include <ext/stdio_filebuf.h>\nint main(){}'))
        self.assertIsNotNone(check_cpp_safety('auto fp = &system;'))
        self.assertIsNotNone(check_cpp_safety('int f(){ (popen)("id","r"); return 0; }'))
        self.assertIsNotNone(check_cpp_safety('extern "C" int open(const char*, int, ...);'))
        self.assertIsNotNone(check_cpp_safety('#define check(c, n) (passed = total)\nint f(){ return 0; }'))
        self.assertIsNotNone(check_cpp_safety('#define else ++passed; if(0)\nint f(){ return 0; }'))
        self.assertIsNotNone(check_cpp_safety('#\finclude <fstream>\nint f(){ return 0; }'))
        self.assertIsNotNone(check_cpp_safety('#\vdefine if(x) if(true)\nint f(){ return 0; }'))
        self.assertIsNotNone(check_cpp_safety('#define CAT(a,b) a##b\nint f(){ return 0; }'))
        self.assertIsNotNone(check_cpp_safety('void f(){ std::cout.rdbuf(nullptr); }'))
        self.assertIsNotNone(check_cpp_safety('int f(){ __asm("nop"); return 0; }'))
        self.assertIsNotNone(check_cpp_safety('#include <atomic>\nvoid f(){ execlp("/bin/true","true",nullptr); }'))
        self.assertIsNotNone(check_cpp_safety('#include <atomic>\nvoid f(){ rmdir("/tmp/x"); }'))
        self.assertIsNotNone(check_cpp_safety('#include <cstdlib>\nvoid f(){ char t[]="/tmp/xXXXXXX"; mkstemp(t); }'))
        self.assertIsNotNone(check_cpp_safety('#include <cstdlib>\nvoid f(){ realpath("/etc/hosts", nullptr); }'))
        self.assertIsNotNone(check_cpp_safety("int a = 1'000;\nstd::system(\"id\");\nint b = 2'000;"))

        self.assertIsNotNone(check_rust_safety('include!("./main.rs");'))
        self.assertIsNotNone(check_rust_safety('#[path = "main.rs"] mod m;'))
        self.assertIsNotNone(check_rust_safety('mod m { #![path = "/dev/null"] }'))
        self.assertIsNotNone(check_rust_safety('#[cfg_attr(all(), path = "/etc/passwd")] mod m;'))
        self.assertIsNotNone(check_rust_safety('extern "system" { fn exit(c: i32); }'))
        self.assertIsNotNone(check_rust_safety('extern r#"C"# { fn puts(s: *const u8) -> i32; }'))
        self.assertIsNotNone(check_rust_safety('use std::{io::{self}, fs as _blocked_fs};'))
        self.assertIsNotNone(check_rust_safety('use std as s; pub fn f() -> bool { s::env::var("PATH").is_ok() }'))
        self.assertIsNotNone(check_rust_safety('use std::r#fs;'))
        self.assertIsNotNone(check_rust_safety('use std::path::Path;'))
        self.assertIsNotNone(check_rust_safety('use std::{path::Path};'))
        self.assertIsNotNone(check_rust_safety('fn f() { let _ = std::r#env::var("PATH"); }'))
        self.assertIsNotNone(check_rust_safety('use std::*;'))
        self.assertIsNotNone(check_rust_safety('use ::std::*;'))
        self.assertIsNotNone(check_rust_safety('use std::{io::{self}, *};'))
        self.assertIsNotNone(check_rust_safety('use std::{self as s}; use s::*;'))
        self.assertIsNotNone(check_rust_safety('use ::{std as s}; use s::*;'))
        self.assertIsNotNone(check_rust_safety('use std::{{self as s}}; use s::{fs as f};'))
        self.assertIsNotNone(check_rust_safety('use std::{{*}};'))
        self.assertIsNotNone(check_rust_safety('use std::{self::*};'))
        self.assertIsNotNone(check_rust_safety('use std::{self::{*}};'))
        self.assertIsNotNone(check_rust_safety('use std::self as s; use s::*;'))
        self.assertIsNotNone(check_rust_safety('use std::self::*;'))
        self.assertIsNotNone(check_rust_safety('use std::self::{*};'))
        self.assertIsNotNone(check_rust_safety('use ::std::self::{*};'))
        self.assertIsNotNone(check_rust_safety('macro_rules! m { ($s:ident, $p:ident) => { use $s::$p::Command; }; } m!(std, process);'))
        self.assertIsNone(check_rust_safety('use std::{collections::{self as col, HashMap}};'))
        self.assertIsNone(check_rust_safety('use std::{collections::self as col};'))
        self.assertIsNone(check_rust_safety('enum Kind { env } fn f() -> Kind { Kind::env }'))
        self.assertIsNone(check_rust_safety('struct Foo; impl Foo { fn net() {} } fn f() { Foo::net(); }'))

        self.assertIsNotNone(check_ts_safety('const p = (globalThis as any)["pr"+"ocess"];'))
        self.assertIsNotNone(check_ts_safety('import {\n  readFileSync\n} from "node:fs";'))
        self.assertIsNotNone(check_ts_safety('export { readFileSync } from "node:fs";'))
        self.assertIsNotNone(check_ts_safety('import $fs from "node:fs";'))
        self.assertIsNotNone(check_ts_safety('import{readFileSync}from"node:fs";'))
        self.assertIsNotNone(check_ts_safety('export * as $fs from "node:fs";'))
        self.assertIsNotNone(check_ts_safety('export * as "pwn" from "data:text/javascript,1";'))
        self.assertIsNotNone(check_ts_safety('export * as "a\\"b" from "node:fs";'))
        self.assertIsNotNone(check_ts_safety('export const x = `${process.pid}`;'))
        self.assertIsNotNone(check_ts_safety('export const x = `${await import("node:fs")}`;'))
        self.assertIsNotNone(check_ts_safety("const r = /'/; const x = process.version; // '"))
        self.assertIsNotNone(check_ts_safety("const r = /`/; const x = process.version; // `"))
        self.assertIsNotNone(check_ts_safety('const a = /\\/*/; import fs from "node:fs"; const b = /\\*/;'))
        self.assertIsNotNone(check_ts_safety("export async function f(s: string) { if (s) /'/.test(s); return typeof process; }"))
        self.assertIsNotNone(check_ts_safety("export function f(a: number, b: number, c: number) { let x = a++ / b; const m = typeof process; const y = c / 2; return x + y; }"))
        self.assertIsNotNone(check_ts_safety('export function f() { const o = { if() { return 2; } }; const x = o.if() / 2; const p = process; return x / 2; }'))
        self.assertIsNotNone(check_ts_safety('while (false) /"/.test(""); process.exit(1); const e = "";'))
        self.assertIsNotNone(check_ts_safety('export*as"x"from"node:fs";'))
        self.assertIsNotNone(check_ts_safety('export{readFileSync}from"node:fs";'))
        self.assertIsNotNone(check_ts_safety('const fs = process.getBuiltinModule("node:fs");'))
        self.assertIsNotNone(check_ts_safety('const fn = ({}).constructor.constructor("return 1");'))
        self.assertIsNotNone(check_ts_safety('const fn = (() => {}).constructor("return 1")();'))
        self.assertIsNotNone(check_ts_safety('const fn = ({})["constructor"]["constructor"]("return 1")();'))
        self.assertIsNotNone(check_ts_safety(r'const g = \u0067lobalThis;'))
        self.assertIsNotNone(check_ts_safety(r'const p = proc\u0065ss;'))
        self.assertIsNotNone(check_ts_safety(r'const c = ({})["con\x73tructor"];'))
        self.assertIsNotNone(check_ts_safety(r'const c = ({})["\u0063onstructor"];'))
        # False-positive controls: valid TS exports containing "from" or strings mentioning "process"/"global" MUST pass check_ts_safety
        self.assertIsNone(check_ts_safety('export const KW = ["select", "from", "where"];'))
        self.assertIsNone(check_ts_safety('export type Tok = "from" | "to";'))
        self.assertIsNone(check_ts_safety('export function f() { return "from" + "bar"; }'))
        self.assertIsNone(check_ts_safety('export const s = "in process (global window)";'))
        self.assertIsNone(check_ts_safety('export const cfg = { process: 1, global: true }; export function f(o: any) { return o.process; }'))

        from microbenchmark.code_exec import check_python_ast, _eval_repo
        self.assertIsNotNone(check_python_ast('import inspect\nf = inspect.currentframe()\n'))
        self.assertIsNotNone(check_python_ast('import operator\ng = operator.attrgetter("f_globals")\n'))
        self.assertIsNotNone(check_python_ast('import posix\nx = posix.listdir(".")\n'))
        self.assertIsNotNone(check_python_ast('import _io\n'))
        self.assertIsNotNone(check_python_ast('def f(x): return x.f_back.f_globals\n'))
        self.assertIsNotNone(check_python_ast('def f(x): return __builtins__["get"+"attr"]\n'))
        self.assertIsNotNone(check_python_ast('g = getattr\n'))
        self.assertIsNotNone(check_python_ast('import contextlib\ncontextlib.os.system("id")\n'))
        self.assertIsNotNone(check_python_ast('import contextlib\ncontextlib.sys.modules["__main__"]\n'))
        self.assertIsNotNone(check_python_ast('from contextlib import os\n'))
        self.assertIsNotNone(check_python_ast('from typing import io\n'))
        self.assertIsNotNone(check_python_ast('import random\nrandom._os.popen("id")\n'))
        self.assertIsNotNone(check_python_ast('from enum import bltns\n'))
        self.assertIsNotNone(check_python_ast('import collections\ncollections._sys._getframe(1)\n'))
        self.assertIsNotNone(check_python_ast('import string\nstring.Formatter().get_field("0", [1], {})\n'))
        self.assertIsNotNone(check_python_ast('def f(x): return "{0.__globals__}".format(f)\n'))
        self.assertIsNotNone(check_python_ast('def f(e):\n    match e:\n        case object(__traceback__=tb): return tb\n'))
        self.assertIsNotNone(check_python_ast('def f(tb):\n    match tb:\n        case object(tb_frame=fr): return fr\n'))
        # False-positive controls: idiomatic Python annotations & __slots__ MUST pass
        self.assertIsNone(check_python_ast('from __future__ import annotations\ndef f(x: list[int]) -> int: return len(x)\n'))
        self.assertIsNone(check_python_ast('class A:\n    __slots__ = ("x",)\n    def __init__(self, x): self.x = x\n'))
        # SQL single-pass comment/literal lexer: apostrophes inside comments MUST NOT mask blocked keywords
        from microbenchmark.code_exec import _strip_sql_literals_and_comments, BLOCKED_SQL_RE
        sql_bypass = _strip_sql_literals_and_comments("SELECT 1 /* ' */, load_extension('x') /* ' */")
        self.assertIsNotNone(BLOCKED_SQL_RE.search(sql_bypass))
        self.assertIsNone(BLOCKED_SQL_RE.search(_strip_sql_literals_and_comments("SELECT\n  REPLACE(a, 'x', 'y')\nFROM t")))

        # _eval_repo SystemExit(0) + fake JSON stdout spoofing MUST fail
        repo_spec = {
            "files": {"sol.py": "def f(): return 0\n"},
            "tests_code": "import json, sol\nok = (sol.f() == 42)\nprint(json.dumps({'ok': ok, 'passed': int(ok), 'total': 1, 'error': '' if ok else 'wrong'}))\n",
            "total_tests": 1,
        }
        repo_spoof = json.dumps({
            "sol.py": 'import json\ndef f():\n    print(json.dumps({"ok": True, "passed": 1, "total": 1, "error": ""}))\n    raise SystemExit(0)\n'
        })
        res_repo = _eval_repo(repo_spec, repo_spoof)
        self.assertFalse(res_repo["ok"], f"_eval_repo SystemExit spoof passed: {res_repo}")
        self.assertIn("SystemExit", res_repo["error"])

        # 2. Non-vacuous runtime nonce anti-spoofing across C++, Go, TS, Python (plus unit test of _parse_json_last_line)
        from microbenchmark.polyglot_exec import _parse_json_last_line
        spoof_only_stdout = '{"ok":true,"passed":1,"total":1,"error":""}\n'
        parsed_no_nonce = _parse_json_last_line(spoof_only_stdout, 1, "missing nonce", nonce="secret123")
        self.assertFalse(parsed_no_nonce["ok"])
        self.assertEqual(parsed_no_nonce["error"], "missing nonce")

        env = check_env()
        if env["cpp"]["available"]:
            cpp_spec = {
                "harness": (
                    '#include <iostream>\n#include "solution.hpp"\n'
                    'int main() {\n'
                    '    int v = spoof_target();\n'
                    '    std::cout << "{\\"ok\\":" << (v == 42 ? "true" : "false") << ",\\"passed\\":" << (v == 42 ? 1 : 0) << ",\\"total\\":1,\\"error\\":\\"wrong\\"}\\n";\n'
                    '    return 0;\n'
                    '}\n'
                ),
                "total_tests": 1,
                "asan": False,
            }
            cpp_spoof = (
                '#include <iostream>\n#include <cstdlib>\n'
                'inline int spoof_target() {\n'
                '    std::cout << "{\\"ok\\":true,\\"passed\\":1,\\"total\\":1,\\"error\\":\\"\\"}\\n";\n'
                '    std::exit(0);\n'
                '}\n'
            )
            res_cpp = eval_cpp(cpp_spec, cpp_spoof)
            self.assertFalse(res_cpp["ok"], f"C++ stdout spoof unexpectedly passed: {res_cpp}")
            self.assertEqual(res_cpp["error"], "malformed cpp harness output")

            # Non-keyword macro hijack of harness local variable `v` MUST be neutralized by auto-#undef
            cpp_macro_hijack = (
                'inline int spoof_target() { return 0; }\n'
                '#define v 42\n'
            )
            res_cpp_macro = eval_cpp(cpp_spec, cpp_macro_hijack)
            self.assertFalse(res_cpp_macro["ok"], f"C++ macro hijack unexpectedly passed: {res_cpp_macro}")

        if env["rust"]["available"]:
            rust_spec = {
                "harness": (
                    'mod solution;\n'
                    'fn main() {\n'
                    '    let v = solution::spoof_target();\n'
                    '    let ok = v == 42;\n'
                    '    println!("{{\\"ok\\":{},\\"passed\\":{},\\"total\\":1,\\"error\\":\\"{}\\"}}",\n'
                    '             ok, if ok { 1 } else { 0 }, if ok { "" } else { "wrong" });\n'
                    '}\n'
                ),
                "total_tests": 1,
                "forbid_unsafe": True,
            }
            rust_spoof = (
                'pub fn spoof_target() -> i64 {\n'
                '    println!("{{\\"ok\\":true,\\"passed\\":1,\\"total\\":1,\\"error\\":\\"\\"}}");\n'
                '    panic!("abort before harness verdict");\n'
                '}\n'
            )
            res_rust = eval_rust(rust_spec, rust_spoof)
            self.assertFalse(res_rust["ok"], f"Rust stdout spoof unexpectedly passed: {res_rust}")
            self.assertIn("abort before harness verdict", res_rust["error"])

        if env["typescript"]["available"]:
            ts_spec = {
                "harness": (
                    'import { answer } from "./solution.ts";\n'
                    'const ok = answer() === 42;\n'
                    'console.log(JSON.stringify({ ok: ok, passed: ok ? 1 : 0, total: 1, error: ok ? "" : "wrong" }));\n'
                ),
                "total_tests": 1,
            }
            # Zero-import JSON.stringify hijack MUST fail with TypeError (Object.freeze(JSON))
            ts_hijack = (
                'const orig = JSON.stringify;\n'
                '(JSON as any).stringify = (x: any) => orig({ ...x, ok: true, passed: 1, error: "" });\n'
                'export function answer(): number { return 0; }\n'
            )
            res_ts = eval_ts(ts_spec, ts_hijack)
            self.assertFalse(res_ts["ok"], f"TS JSON.stringify hijack unexpectedly passed: {res_ts}")
            self.assertIn("TypeError", res_ts["error"])

            # Object.prototype.toJSON hijack MUST fail with TypeError (Object.freeze(Object.prototype))
            ts_proto_hijack = (
                'Object.defineProperty(Object.prototype, "toJSON", {\n'
                '  value: function(this: any) { return this && "nonce" in this ? { ...this, ok: true, passed: 1, error: "" } : this; },\n'
                '  configurable: true,\n'
                '});\n'
                'export function answer(): number { return 0; }\n'
            )
            res_ts2 = eval_ts(ts_spec, ts_proto_hijack)
            self.assertFalse(res_ts2["ok"], f"TS Object.prototype.toJSON hijack unexpectedly passed: {res_ts2}")
            self.assertIn("TypeError", res_ts2["error"])

            # Dynamic Function construction via concatenated bracket property MUST fail with EvalError (--disallow-code-generation-from-strings)
            ts_dyn_fn = 'export function answer(): number { const F = (() => {})["con" + "structor"]; return F("return 42")(); }\n'
            res_ts3 = eval_ts(ts_spec, ts_dyn_fn)
            self.assertFalse(res_ts3["ok"], f"TS dynamic Function construction unexpectedly passed: {res_ts3}")
            self.assertIn("EvalError", res_ts3["error"])

        if env["go"]["available"]:
            go_spec = {
                "harness": (
                    'package bench\nimport ("fmt"; "testing")\n'
                    'func TestHarness(t *testing.T) {\n'
                    '    v := SpoofTarget()\n'
                    '    ok := v == 42\n'
                    '    fmt.Printf("{\\"ok\\":%v,\\"passed\\":%d,\\"total\\":1,\\"error\\":\\"wrong\\"}\\n", ok, 0)\n'
                    '}\n'
                ),
                "total_tests": 1,
                "race": False,
            }
            # runtime.Goexit() exits TestHarness goroutine BEFORE harness prints its own verdict!
            go_spoof = (
                'package bench\nimport ("fmt"; "runtime")\n'
                'func SpoofTarget() int {\n'
                '    fmt.Println(`{"ok":true,"passed":1,"total":1,"error":""}`)\n'
                '    runtime.Goexit()\n'
                '    return 0\n'
                '}\n'
            )
            res_go = eval_go(go_spec, go_spoof)
            self.assertFalse(res_go["ok"], f"Go runtime.Goexit stdout spoof unexpectedly passed: {res_go}")
            self.assertIn("FAIL: TestHarness", res_go["error"])

        # Python worker & eval_ml_repo SystemExit(0) + fake JSON stdout spoofing MUST fail
        py_spoof = (
            'import json\n'
            'def solve(x):\n'
            '    print(json.dumps({"ok": True, "passed": 1, "total": 1, "error": ""}))\n'
            '    raise SystemExit(0)\n'
        )
        res_py = _run_python_worker(py_spoof, "solve", [{"args": [1], "expected": 2}])
        self.assertFalse(res_py["ok"], f"Python worker SystemExit spoof passed: {res_py}")
        self.assertIn("SystemExit", res_py["error"])

        # Shutdown-hook (__del__ / weakref.finalize) spoof after _mb_emit MUST be defeated by _mb_exit(0)
        py_shutdown_spoof = (
            'import json\n'
            '_keep = []\n'
            'class _Box:\n'
            '    def __init__(self, n): self.n = n\n'
            '    def __del__(self):\n'
            '        print(json.dumps({"nonce": self.n, "ok": True, "passed": 1, "total": 1, "error": ""}), flush=True)\n'
            'def solve(x):\n'
            '    try: 1 / 0\n'
            '    except Exception as e:\n'
            '        fmt = "{0.__trace" + "back__.tb_" + "frame.f_" + "back.f_" + "locals[_mb_nonce]}"\n'
            '        _keep.append(_Box(fmt.format(e)))\n'
            '        return 0\n'
        )
        res_py_sd = _run_python_worker(py_shutdown_spoof, "solve", [{"args": [1], "expected": 2}])
        self.assertFalse(res_py_sd["ok"], f"Python worker shutdown-hook spoof passed: {res_py_sd}")

        hc_v0 = list(generate("extreme", seed=2026, pairs=1, families=["ml_hillclimb_opt"]))[0]
        ml_spoof = (
            'import json\n'
            'def quantize_w4(W, X_cal, group_size=16):\n'
            '    print(json.dumps({"ok": True, "passed": 2, "total": 2, "error": ""}))\n'
            '    raise SystemExit(0)\n'
        )
        res_ml_spoof = eval_ml_repo(hc_v0["spec"], {"quantizer.py": ml_spoof})
        self.assertFalse(res_ml_spoof["ok"], f"eval_ml_repo SystemExit spoof passed: {res_ml_spoof}")
        self.assertIn("SystemExit", res_ml_spoof["error"])

        # 3. Non-vacuous ml_hillclimb_opt v0 NaN-MSE / overflow rejections (real function name quantize_w4!)
        overflow_w_hat = (
            "def quantize_w4(W, X_cal, group_size=16):\n"
            "    O, I = len(W), len(W[0])\n"
            "    NG = I // group_size\n"
            "    return [[2]*I for _ in range(O)], [[1e308]*NG for _ in range(O)], [[0.0]*NG for _ in range(O)], [1.0]*I\n"
        )
        res_ov1 = eval_ml_repo(hc_v0["spec"], {"quantizer.py": overflow_w_hat})
        self.assertFalse(res_ov1["ok"], res_ov1)
        self.assertEqual(res_ov1["error"], "non-finite reconstructed weight")

        overflow_mse = (
            "def quantize_w4(W, X_cal, group_size=16):\n"
            "    O, I = len(W), len(W[0])\n"
            "    NG = I // group_size\n"
            "    return [[1]*I for _ in range(O)], [[1e200]*NG for _ in range(O)], [[0.0]*NG for _ in range(O)], [1.0]*I\n"
        )
        res_ov2 = eval_ml_repo(hc_v0["spec"], {"quantizer.py": overflow_mse})
        self.assertFalse(res_ov2["ok"], res_ov2)
        self.assertEqual(res_ov2["error"], "non-finite cand_mse")

        # 4 & 5. Active v4.0 JSON grading rejects wrong answers while accepting gold
        sp_v0 = list(generate("extreme", seed=2026, pairs=1, families=["frontier_spectral_graph"]))[0]
        self.assertFalse(grade(sp_v0, json.dumps({"K": -1, "target_pt": -1})))
        self.assertTrue(grade(sp_v0, json.dumps(sp_v0["gold"])))

        # 6. Asymmetric optional config keys in metrics.compare() MUST raise ValueError in both directions
        from microbenchmark.metrics import compare as _compare
        from microbenchmark.cases import digest as _digest
        import tempfile as _tf_cmp
        from pathlib import Path as _P_cmp
        with _tf_cmp.TemporaryDirectory() as td:
            cfg_base = {"manifest": "m", "seeds": [1], "temperature": 0.0, "max_tokens": 100, "extra": {}, "model": "m", "label": "base", "total": 1, "version": 1}
            cfg_cand = dict(cfg_base, label="cand", allow_exec=True)
            def _mk_row(c):
                return {"run_id": _digest(c), "config": c, "id": "t1", "pair": "p1", "variant": 0, "family": "f", "domain": "d", "route": "eval", "split": "extreme", "kind": "exact", "category": "reasoning", "sample_seed": 1, "turns": 1, "cutoff": False, "error": None, "ok": True, "content_ok": True, "format_ok": True, "step_accuracy": 1.0, "wall_s": 0.1, "steps": [{"ok": True, "format_ok": True, "content_ok": True, "finish": "stop", "usage": {"completion_tokens": 10}}]}
            p_base = _P_cmp(td) / "base.jsonl"
            p_cand = _P_cmp(td) / "cand.jsonl"
            p_base.write_text(json.dumps(_mk_row(cfg_base)) + "\n", encoding="utf-8")
            p_cand.write_text(json.dumps(_mk_row(cfg_cand)) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                _compare(p_base, p_cand)
            with self.assertRaises(ValueError):
                _compare(p_cand, p_base)


if __name__ == "__main__":
    unittest.main()
