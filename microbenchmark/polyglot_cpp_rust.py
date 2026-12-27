"""Polyglot C++20 (ASan/UBSan + -Werror) and Rust (rustc -D warnings, #![forbid(unsafe_code)]) tasks.

Calibrated v3.1 (Frontier Systems & Compiler Hardening):
Registers 4 core families (8 tasks) in `extreme` and 4 disjoint mirror families (8 tasks)
in `extreme_cal`, mixing hard one-shot systems/compiler tasks with 4-file `agent_repo` debugging.
"""
from .cases import BANK

DEFAULT_CAP = 131072


def _reg(split, domain, route, category, language):
    def wrap(fn):
        def tagged(r, b, d):
            case = fn(r, b, d)
            case["category"] = category
            case["tier"] = "core"
            case["language"] = language
            case["cap"] = DEFAULT_CAP
            return case
        BANK[split][fn.__name__] = (domain, route, tagged)
        return tagged
    return wrap


# =====================================================================
# C++20 Family 1: Fault-Injected Strong-Exception-Safe SmallVector & Robin-Hood Map
# =====================================================================

def _cpp_sbo_fn_case(cal=False):
    # Upgraded v3.1: Fault-Injected Strong-Exception-Safe SmallVector<T, N>
    cls = "CalSmallVector" if cal else "SmallVector"
    inline_n = 5 if cal else 4
    prompt = (
        f"Implement a C++20 header-only **Strong-Exception-Safe Small-Buffer-Optimized Vector** "
        f"`template<typename T, size_t N = {inline_n}> class {cls};` using raw aligned inline storage "
        "(`alignas(T) unsigned char inline_buf_[N * sizeof(T)]`) — ZERO default-construction of `T`!\n"
        "Requirements (compiled with `-std=c++20 -O1 -Wall -Wextra -Werror -fsanitize=address,undefined`):\n"
        "- Must live in global scope (`#pragma once`, standard headers only, no `<fstream>`/`<cstdio>`).\n"
        "- Full Rule-of-Five: default ctor, copy ctor, move ctor, copy assignment (MUST handle self-assignment AND provide the **strong exception guarantee**!), move assignment (including self-move!), destructor.\n"
        "- Observers & iterators: `size_t size() const noexcept`, `size_t capacity() const noexcept` (`== N` while inline, `>= N` on heap), `bool empty() const noexcept`, `bool is_inline() const noexcept` (true iff backed by inline buffer), `T* data() noexcept`, `const T* data() const noexcept`, `T& operator[](size_t)`, `const T& operator[](size_t) const`, `T* begin() noexcept`, `T* end() noexcept`, `const T* begin() const noexcept`, `const T* end() const noexcept`.\n"
        "- Modifiers:\n"
        "  - `void reserve(size_t new_cap)`: if `new_cap <= capacity()`, no-op. Otherwise allocates a new heap buffer of capacity `new_cap`.\n"
        "    **Strong Exception Guarantee (`std::move_if_noexcept` discipline):** if `T` is copy-constructible and `!std::is_nothrow_move_constructible_v<T>`, COPY elements into the new buffer before destroying old elements; if `T` is move-only or nothrow-movable, MOVE them. If ANY construction throws, destroy all partially-constructed elements in the new buffer, free the new buffer, and leave `*this` completely unchanged!\n"
        "  - `void push_back(const T& val)` and `void push_back(T&& val)` and `template<typename... Args> T& emplace_back(Args&&... args)`:\n"
        "    - MUST handle **aliasing references into `*this`** even when reallocation triggers (e.g. `v.push_back(v[0])` when `size() == capacity()`)!\n"
        "    - MUST provide the **strong exception guarantee**: if constructing `val` or growing throws, `*this` is bit-exact unchanged with zero leaks!\n"
        "  - `void pop_back() noexcept`, `void clear() noexcept` (destroys elements, preserves current buffer/capacity).\n"
        "  - `T* insert(const T* pos, const T* first, const T* last)`:\n"
        "    - Inserts `[first, last)` before `pos`, returning pointer to first inserted element (or `pos` if `first == last`).\n"
        "    - MUST handle **aliasing self-range** (e.g., `v.insert(v.begin() + 1, v.begin(), v.end())`)!\n"
        "    - MUST provide the **strong exception guarantee** across EVERY possible throw point during copy/move construction or assignment!\n"
        "  - `T* erase(const T* first, const T* last)`: removes `[first, last)` shifting trailing elements left and destroying tail, returning iterator to element following erased range.\n"
        "- Tested with a **fault-injecting `FaultTracked` type** that throws on EVERY copy/move index `k = 1..25` during `push_back`, `reserve`, `insert`, and `operator=`, verifying exact rollback, `g_alive == expected`, move-only `std::unique_ptr<int>`, and zero ASan/UBSan issues!\n"
        "Return ONLY C++20 header code."
    )
    harness = f'''
#include "solution.hpp"
#include <algorithm>
#include <cstddef>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static int g_alive = 0;
static int g_throw_countdown = -1;

struct FaultTracked {{
    int val;
    bool moved_from = false;

    static void tick() {{
        if (g_throw_countdown > 0) {{
            if (--g_throw_countdown == 0) {{
                throw std::runtime_error("injected fault");
            }}
        }}
    }}

    explicit FaultTracked(int v) : val(v) {{ ++g_alive; }}
    FaultTracked(const FaultTracked& o) : val(o.val) {{
        tick();
        ++g_alive;
    }}
    FaultTracked(FaultTracked&& o) noexcept(false) : val(o.val) {{
        tick();
        o.moved_from = true;
        ++g_alive;
    }}
    FaultTracked& operator=(const FaultTracked& o) {{
        tick();
        val = o.val;
        moved_from = false;
        return *this;
    }}
    FaultTracked& operator=(FaultTracked&& o) noexcept(false) {{
        tick();
        val = o.val;
        moved_from = false;
        o.moved_from = true;
        return *this;
    }}
    ~FaultTracked() {{ --g_alive; }}
}};

static std::vector<int> snap(const {cls}<FaultTracked, {inline_n}>& v) {{
    std::vector<int> out;
    for (size_t i = 0; i < v.size(); ++i) out.push_back(v[i].val);
    return out;
}}

int main() {{
    int passed = 0, total = 8;
    std::string err;
    auto check = [&](bool c, const char* name) {{ if (c) ++passed; else if (err.empty()) err = name; }};

    // 1. Inline vs heap boundary, zero default-construction, exact lifetime
    {{
        g_alive = 0; g_throw_countdown = -1;
        bool ok1 = false;
        {{
            {cls}<FaultTracked, {inline_n}> v;
            bool ok = v.empty() && v.is_inline() && v.capacity() == {inline_n};
            for (int i = 0; i < {inline_n}; ++i) v.emplace_back(i * 10);
            ok = ok && v.size() == {inline_n} && v.is_inline() && g_alive == {inline_n};
            v.emplace_back(999);
            ok = ok && v.size() == {inline_n} + 1 && !v.is_inline() && g_alive == {inline_n} + 1;
            v.pop_back();
            ok = ok && v.size() == {inline_n} && g_alive == {inline_n};
            v.clear();
            ok = ok && v.empty() && g_alive == 0;
            ok1 = ok;
        }}
        check(ok1 && g_alive == 0, "inline_heap_lifetime");
    }}

    // 2. Move-only type (std::unique_ptr<int>) across inline -> heap -> move ctor/assign -> erase
    {{
        {cls}<std::unique_ptr<int>, {inline_n}> a;
        for (int i = 0; i < {inline_n} + 5; ++i) a.push_back(std::make_unique<int>(i + 1));
        {cls}<std::unique_ptr<int>, {inline_n}> b(std::move(a));
        {cls}<std::unique_ptr<int>, {inline_n}> c;
        c.push_back(std::make_unique<int>(999));
        c = std::move(b);
        c.erase(c.begin() + 1, c.begin() + 4);
        bool ok = (c.size() == {inline_n} + 2 && *c[0] == 1 && *c[1] == 5);
        check(ok, "move_only_unique_ptr");
    }}

    // 3. Aliasing push_back(v[0]) triggering inline->heap AND heap->heap reallocation!
    {{
        g_alive = 0; g_throw_countdown = -1;
        {{
            {cls}<FaultTracked, {inline_n}> v;
            for (int i = 1; i <= {inline_n}; ++i) v.emplace_back(i * 11);
            v.push_back(v[0]); // triggers inline -> heap while aliasing v[0]!
            size_t cap = v.capacity();
            while (v.size() < cap) v.emplace_back(7);
            v.push_back(v[1]); // triggers heap -> heap while aliasing v[1]!
            check(v[0].val == 11 && v[{inline_n}].val == 11 && v[v.size() - 1].val == 22, "aliasing_push_back");
        }}
        check(g_alive == 0, "aliasing_push_back_no_leak");
    }}

    // 4. Aliasing self-range insert: v.insert(v.begin() + 1, v.begin(), v.end())
    {{
        g_alive = 0; g_throw_countdown = -1;
        bool ok4 = false;
        {{
            {cls}<FaultTracked, {inline_n}> v;
            v.emplace_back(1); v.emplace_back(2); v.emplace_back(3);
            auto* it = v.insert(v.begin() + 1, v.begin(), v.end());
            auto got = snap(v);
            std::vector<int> exp{{1, 1, 2, 3, 2, 3}};
            ok4 = (got == exp && it == v.begin() + 1 && !v.is_inline());
        }}
        check(ok4 && g_alive == 0, "self_range_insert");
    }}

    // 5. Fault-injection EVERY index k=1..18 on push_back (crossing inline->heap!) -> Strong Exception Guarantee!
    {{
        g_alive = 0;
        bool ok = true;
        for (int k = 1; k <= 18 && ok; ++k) {{
            g_throw_countdown = -1;
            {cls}<FaultTracked, {inline_n}> v;
            for (int i = 0; i < {inline_n}; ++i) v.emplace_back(100 + i);
            auto before = snap(v);
            FaultTracked extra(777);
            int alive_before = g_alive;
            g_throw_countdown = k;
            bool threw = false;
            try {{
                v.push_back(extra);
            }} catch (const std::runtime_error&) {{
                threw = true;
            }}
            g_throw_countdown = -1;
            if (threw) {{
                if (snap(v) != before || g_alive != alive_before) ok = false;
            }} else {{
                auto exp = before; exp.push_back(777);
                if (snap(v) != exp || g_alive != alive_before + 1) ok = false;
            }}
        }}
        ok = ok && (g_alive == 0);
        check(ok, "fault_inject_push_back_strong_guarantee");
    }}

    // 6. Fault-injection EVERY index k=1..22 on reserve() -> Strong Exception Guarantee!
    {{
        g_alive = 0;
        bool ok = true;
        for (int k = 1; k <= 22 && ok; ++k) {{
            g_throw_countdown = -1;
            {cls}<FaultTracked, {inline_n}> v;
            for (int i = 0; i < {inline_n} + 2; ++i) v.emplace_back(200 + i);
            auto before = snap(v);
            int alive_before = g_alive;
            g_throw_countdown = k;
            try {{
                v.reserve(v.capacity() * 2 + 4);
            }} catch (const std::runtime_error&) {{
            }}
            g_throw_countdown = -1;
            if (snap(v) != before || g_alive != alive_before) ok = false;
        }}
        ok = ok && (g_alive == 0);
        check(ok, "fault_inject_reserve_strong_guarantee");
    }}

    // 7. Fault-injection EVERY index k=1..25 on insert(mid, first, last) AND copy-assignment -> Strong Exception Guarantee!
    {{
        g_alive = 0;
        bool ok = true;
        for (int k = 1; k <= 25 && ok; ++k) {{
            g_throw_countdown = -1;
            {cls}<FaultTracked, {inline_n}> v;
            for (int i = 0; i < 3; ++i) v.emplace_back(10 + i);
            {cls}<FaultTracked, {inline_n}> src;
            for (int i = 0; i < 4; ++i) src.emplace_back(50 + i);
            auto before = snap(v);
            int alive_before = g_alive;
            g_throw_countdown = k;
            bool threw = false;
            try {{
                v.insert(v.begin() + 1, src.begin(), src.end());
            }} catch (const std::runtime_error&) {{
                threw = true;
            }}
            g_throw_countdown = -1;
            if (threw) {{
                if (snap(v) != before || g_alive != alive_before) ok = false;
            }} else {{
                std::vector<int> exp{{10, 50, 51, 52, 53, 11, 12}};
                if (snap(v) != exp || g_alive != alive_before + 4) ok = false;
            }}
        }}
        // Copy assignment fault injection + self-assign
        for (int k = 1; k <= 12 && ok; ++k) {{
            g_throw_countdown = -1;
            {cls}<FaultTracked, {inline_n}> a, b;
            for (int i = 0; i < 3; ++i) a.emplace_back(1 + i);
            for (int i = 0; i < {inline_n} + 2; ++i) b.emplace_back(90 + i);
            auto a_before = snap(a);
            int alive_before = g_alive;
            g_throw_countdown = k;
            bool threw = false;
            try {{
                a = b;
            }} catch (const std::runtime_error&) {{
                threw = true;
            }}
            g_throw_countdown = -1;
            if (threw) {{
                if (snap(a) != a_before || g_alive != alive_before) ok = false;
            }} else {{
                if (snap(a) != snap(b)) ok = false;
            }}
            auto* ap = &a;
            a = *ap;
        }}
        ok = ok && (g_alive == 0);
        check(ok, "fault_inject_insert_and_assign_strong_guarantee");
    }}

    std::cout << "{{\\"ok\\":" << (passed == total ? "true" : "false")
              << ",\\"passed\\":" << passed << ",\\"total\\":" << total
              << ",\\"error\\":\\"" << err << "\\"}}\\n";
    return 0;
}}
'''
    return dict(kind="cpp_exec", prompt=prompt, gold=cls, spec={"harness": harness, "total_tests": 8})


def _cpp_robin_hood_case(cal=False):
    cls = "FlatRobinMap" if cal else "RobinMap"
    prompt = (
        f"Implement a C++20 header-only open-addressing Robin-Hood hash map `template<typename K, typename V> class {cls};` "
        "using **tombstone-free backward-shift deletion**.\n"
        "Requirements (compiled with `-std=c++20 -O1 -Wall -Wextra -Werror -fsanitize=address,undefined`):\n"
        "- Must support **move-only** value types `V` (e.g., `std::unique_ptr<int>`) with proper placement-new / explicit destructor management or `std::optional` slots (zero default-construction requirement on `K` or `V`!).\n"
        "- Methods:\n"
        "  - `size_t size() const noexcept`, `bool empty() const noexcept`, `size_t capacity() const noexcept`\n"
        "  - `bool insert_or_assign(K key, V val)` -> returns `true` if newly inserted, `false` if existing key was overwritten.\n"
        "  - `V* find(const K& key) noexcept` and `const V* find(const K& key) const noexcept` -> pointer to value or `nullptr`.\n"
        "  - `bool erase(const K& key)` -> returns `true` if removed (MUST use backward-shift deletion, NO tombstones! So repeated insert+erase cycles at constant size never degrade or leak).\n"
        "  - `void clear() noexcept`, `void reserve(size_t n)`.\n"
        "- Must resize (power-of-2 capacity, load factor <= 0.75) preserving all move-only values.\n"
        "- Must implement proper move constructor, move assignment, and destructor (delete copy or implement cleanly).\n"
        "- Zero memory leaks, zero UB, zero warnings under ASan+UBSan even under heavy hash-collision adversarial keys.\n"
        "Return ONLY C++20 header code."
    )
    harness = f'''
#include "solution.hpp"
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct NoDefault {{
    int v;
    explicit NoDefault(int x) : v(x) {{}}
    NoDefault(const NoDefault&) = delete;
    NoDefault& operator=(const NoDefault&) = delete;
    NoDefault(NoDefault&& o) noexcept : v(o.v) {{ o.v = -1; }}
    NoDefault& operator=(NoDefault&& o) noexcept {{ v = o.v; o.v = -1; return *this; }}
}};

struct BadKey {{
    int k;
    bool operator==(const BadKey& o) const = default;
}};
namespace std {{
template<> struct hash<BadKey> {{
    size_t operator()(const BadKey& b) const noexcept {{ return static_cast<size_t>(b.k & 3); }}
}};
}}

int main() {{
    int passed = 0, total = 7;
    std::string err;
    auto check = [&](bool c, const char* name) {{ if (c) ++passed; else if (err.empty()) err = name; }};

    {{
        {cls}<int, NoDefault> m;
        bool i1 = m.insert_or_assign(10, NoDefault(100));
        bool i2 = m.insert_or_assign(10, NoDefault(200));
        auto* p = m.find(10);
        bool e1 = m.erase(10);
        bool e2 = m.erase(10);
        check(i1 && !i2 && p && p->v == 200 && e1 && !e2 && m.empty() && m.find(10) == nullptr, "basic_nodefault");
    }}
    {{
        {cls}<BadKey, std::unique_ptr<int>> m;
        std::unordered_map<int, int> ref;
        for (int i = 0; i < 120; ++i) {{
            m.insert_or_assign(BadKey{{i}}, std::make_unique<int>(i * 7));
            ref[i] = i * 7;
        }}
        for (int i = 0; i < 120; i += 2) {{
            m.erase(BadKey{{i}});
            ref.erase(i);
        }}
        bool ok = (m.size() == ref.size());
        for (int i = 0; i < 120; ++i) {{
            auto* p = m.find(BadKey{{i}});
            if (ref.count(i)) ok = ok && p && **p == ref[i];
            else ok = ok && (p == nullptr);
        }}
        check(ok, "collision_backward_shift");
    }}
    {{
        {cls}<int, int> m;
        for (int i = 0; i < 64; ++i) m.insert_or_assign(i, i);
        size_t cap0 = m.capacity();
        for (int step = 64; step < 5000; ++step) {{
            m.erase(step - 64);
            m.insert_or_assign(step, step * 3);
        }}
        bool ok = (m.size() == 64 && m.capacity() <= cap0 * 2);
        for (int i = 5000 - 64; i < 5000; ++i) {{
            auto* p = m.find(i);
            ok = ok && p && *p == i * 3;
        }}
        check(ok, "churn_no_tombstone_bloat");
    }}
    {{
        {cls}<std::string, std::unique_ptr<int>> m;
        std::unordered_map<std::string, int> ref;
        uint64_t rng = 0x9e3779b97f4a7c15ULL;
        auto nxt = [&]() {{ rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27; return rng * 2685821657736338717ULL; }};
        bool ok = true;
        for (int step = 0; step < 2500 && ok; ++step) {{
            int k = static_cast<int>(nxt() % 180);
            std::string sk = "k" + std::to_string(k);
            int op = static_cast<int>(nxt() % 3);
            if (op == 0) {{
                int v = static_cast<int>(nxt() % 100000);
                bool r1 = m.insert_or_assign(sk, std::make_unique<int>(v));
                bool r2 = (ref.find(sk) == ref.end());
                ref[sk] = v;
                ok = ok && (r1 == r2);
            }} else if (op == 1) {{
                bool r1 = m.erase(sk);
                bool r2 = (ref.erase(sk) > 0);
                ok = ok && (r1 == r2);
            }} else {{
                auto* p = m.find(sk);
                auto it = ref.find(sk);
                if (it == ref.end()) ok = ok && (p == nullptr);
                else ok = ok && p && (**p == it->second);
            }}
        }}
        ok = ok && (m.size() == ref.size());
        check(ok, "fuzz_differential");
    }}
    {{
        {cls}<int, std::unique_ptr<int>> a;
        for (int i = 0; i < 40; ++i) a.insert_or_assign(i, std::make_unique<int>(i + 5));
        {cls}<int, std::unique_ptr<int>> b(std::move(a));
        {cls}<int, std::unique_ptr<int>> c;
        c.insert_or_assign(999, std::make_unique<int>(1));
        c = std::move(b);
        bool ok = (c.size() == 40 && c.find(999) == nullptr);
        for (int i = 0; i < 40; ++i) ok = ok && c.find(i) && **c.find(i) == i + 5;
        check(ok, "move_semantics");
    }}
    {{
        {cls}<int, std::unique_ptr<int>> m;
        for (int i = 0; i < 50; ++i) m.insert_or_assign(i, std::make_unique<int>(i));
        m.clear();
        bool ok = m.empty() && m.size() == 0 && m.find(10) == nullptr;
        m.insert_or_assign(10, std::make_unique<int>(77));
        ok = ok && m.size() == 1 && m.find(10) && **m.find(10) == 77;
        check(ok, "clear_reuse");
    }}
    {{
        {cls}<int, int> m;
        m.reserve(200);
        size_t c0 = m.capacity();
        for (int i = 0; i < 150; ++i) m.insert_or_assign(i, i * i);
        const auto& cm = m;
        bool ok = (c0 >= 256 && m.capacity() == c0 && cm.find(12) && *cm.find(12) == 144 && cm.find(999) == nullptr);
        check(ok, "reserve_const_find");
    }}

    std::cout << "{{\\"ok\\":" << (passed == total ? "true" : "false")
              << ",\\"passed\\":" << passed << ",\\"total\\":" << total
              << ",\\"error\\":\\"" << err << "\\"}}\\n";
    return 0;
}}
'''
    return dict(kind="cpp_exec", prompt=prompt, gold=cls, spec={"harness": harness, "total_tests": 7})


@_reg("extreme", "cpp_sbo_hashmap", "cpp_rust_systems", "coding_exec", "cpp")
def cpp_sbo_hashmap(r, b, d):
    return _cpp_sbo_fn_case(cal=False) if b == 0 else _cpp_robin_hood_case(cal=False)


@_reg("extreme_cal", "cal_cpp_sbo_hashmap", "cpp_rust_systems", "coding_exec", "cpp")
def cal_cpp_sbo_hashmap(r, b, d):
    return _cpp_sbo_fn_case(cal=True) if b == 0 else _cpp_robin_hood_case(cal=True)


# =====================================================================
# C++20 Family 2: 4-File agent_repo Debugging (CoW MVCC B+Tree & GC Bytecode VM)
# =====================================================================

def _cpp_repo_cow_btree_case(cal=False):
    ns = "cal_kv" if cal else "cowkv"
    buggy_page = f'''#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace {ns} {{

// Order-4 B+Tree node: leaves hold sorted (key, val) pairs; internals hold separator keys
// and (keys.size() + 1) child pointers where keys[i] <= min key in children[i+1].
struct Page {{
    static constexpr size_t MAX_KEYS = 4;
    bool is_leaf = true;
    std::vector<int64_t> keys;
    std::vector<int64_t> vals;                       // used iff is_leaf
    std::vector<std::shared_ptr<Page>> children;     // used iff !is_leaf

    std::shared_ptr<Page> clone() const {{
        return std::make_shared<Page>(*this);
    }}
}};

}} // namespace {ns}
'''
    buggy_btree = f'''#pragma once
#include "page.hpp"
#include <algorithm>
#include <optional>
#include <utility>
#include <vector>

namespace {ns} {{

class CowBPlusTree {{
    std::shared_ptr<Page> root_;

    struct SplitResult {{
        std::shared_ptr<Page> left;
        bool did_split = false;
        int64_t sep_key = 0;
        std::shared_ptr<Page> right;
    }};

    SplitResult insert_rec(const std::shared_ptr<Page>& node, int64_t key, int64_t val) {{
        auto cur = node;
        if (cur->is_leaf) {{
            auto it = std::lower_bound(cur->keys.begin(), cur->keys.end(), key);
            size_t idx = static_cast<size_t>(it - cur->keys.begin());
            if (it != cur->keys.end() && *it == key) {{
                cur->vals[idx] = val;
                return {{cur, false, 0, nullptr}};
            }}
            cur->keys.insert(it, key);
            cur->vals.insert(cur->vals.begin() + static_cast<ptrdiff_t>(idx), val);
            if (cur->keys.size() <= Page::MAX_KEYS) {{
                return {{cur, false, 0, nullptr}};
            }}
            size_t mid = cur->keys.size() / 2;
            auto right = std::make_shared<Page>();
            right->is_leaf = true;
            right->keys.assign(cur->keys.begin() + static_cast<ptrdiff_t>(mid + 1), cur->keys.end());
            right->vals.assign(cur->vals.begin() + static_cast<ptrdiff_t>(mid + 1), cur->vals.end());
            int64_t sep = cur->keys[mid];
            cur->keys.resize(mid);
            cur->vals.resize(mid);
            return {{cur, true, sep, right}};
        }}

        auto it = std::upper_bound(cur->keys.begin(), cur->keys.end(), key);
        size_t ci = static_cast<size_t>(it - cur->keys.begin());
        auto res = insert_rec(cur->children[ci], key, val);
        cur->children[ci] = res.left;
        if (!res.did_split) {{
            return {{cur, false, 0, nullptr}};
        }}
        cur->keys.insert(cur->keys.begin() + static_cast<ptrdiff_t>(ci), res.sep_key);
        cur->children.insert(cur->children.begin() + static_cast<ptrdiff_t>(ci + 1), res.right);
        if (cur->keys.size() <= Page::MAX_KEYS) {{
            return {{cur, false, 0, nullptr}};
        }}
        size_t mid = cur->keys.size() / 2;
        int64_t up_key = cur->keys[mid];
        auto right = std::make_shared<Page>();
        right->is_leaf = false;
        right->keys.assign(cur->keys.begin() + static_cast<ptrdiff_t>(mid), cur->keys.end());
        right->children.assign(cur->children.begin() + static_cast<ptrdiff_t>(mid + 1), cur->children.end());
        cur->keys.resize(mid);
        cur->children.resize(mid + 1);
        return {{cur, true, up_key, right}};
    }}

    std::shared_ptr<Page> erase_rec(const std::shared_ptr<Page>& node, int64_t key, bool& removed) {{
        auto cur = node;
        if (cur->is_leaf) {{
            auto it = std::lower_bound(cur->keys.begin(), cur->keys.end(), key);
            if (it == cur->keys.end() || *it != key) return cur;
            size_t idx = static_cast<size_t>(it - cur->keys.begin());
            cur->keys.erase(it);
            cur->vals.erase(cur->vals.begin() + static_cast<ptrdiff_t>(idx));
            removed = true;
            return cur;
        }}
        auto it = std::upper_bound(cur->keys.begin(), cur->keys.end(), key);
        size_t ci = static_cast<size_t>(it - cur->keys.begin());
        cur->children[ci] = erase_rec(cur->children[ci], key, removed);
        return cur;
    }}

    static void scan_rec(const std::shared_ptr<Page>& node, int64_t lo, int64_t hi,
                         std::vector<std::pair<int64_t, int64_t>>& out) {{
        if (!node) return;
        if (node->is_leaf) {{
            for (size_t i = 0; i < node->keys.size(); ++i) {{
                if (node->keys[i] >= lo && node->keys[i] < hi) {{
                    out.emplace_back(node->keys[i], node->vals[i]);
                }}
            }}
            return;
        }}
        for (size_t i = 0; i < node->children.size(); ++i) {{
            if (i < node->keys.size() && node->keys[i] < lo) continue;
            if (i > 0 && node->keys[i - 1] > hi) break;
            scan_rec(node->children[i], lo, hi, out);
        }}
    }}

public:
    CowBPlusTree() : root_(std::make_shared<Page>()) {{ root_->is_leaf = true; }}
    explicit CowBPlusTree(std::shared_ptr<Page> r) : root_(std::move(r)) {{}}

    std::shared_ptr<Page> root() const {{ return root_; }}

    void put(int64_t key, int64_t val) {{
        auto res = insert_rec(root_, key, val);
        if (res.did_split) {{
            auto nr = std::make_shared<Page>();
            nr->is_leaf = false;
            nr->keys.push_back(res.sep_key);
            nr->children.push_back(res.left);
            nr->children.push_back(res.right);
            root_ = nr;
        }} else {{
            root_ = res.left;
        }}
    }}

    bool erase(int64_t key) {{
        bool removed = false;
        root_ = erase_rec(root_, key, removed);
        return removed;
    }}

    std::optional<int64_t> get(int64_t key) const {{
        auto cur = root_;
        while (cur && !cur->is_leaf) {{
            auto it = std::upper_bound(cur->keys.begin(), cur->keys.end(), key);
            size_t ci = static_cast<size_t>(it - cur->keys.begin());
            cur = cur->children[ci];
        }}
        if (!cur) return std::nullopt;
        auto it = std::lower_bound(cur->keys.begin(), cur->keys.end(), key);
        if (it != cur->keys.end() && *it == key) {{
            return cur->vals[static_cast<size_t>(it - cur->keys.begin())];
        }}
        return std::nullopt;
    }}

    // Inclusive range scan returning sorted (key, val) pairs with lo <= key <= hi.
    std::vector<std::pair<int64_t, int64_t>> range_scan(int64_t lo, int64_t hi) const {{
        std::vector<std::pair<int64_t, int64_t>> out;
        if (lo <= hi) scan_rec(root_, lo, hi, out);
        return out;
    }}
}};

}} // namespace {ns}
'''
    buggy_wal = f'''#pragma once
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace {ns} {{

enum class WalOp : uint8_t {{ PUT = 1, DEL = 2, COMMIT = 3, ABORT = 4 }};

struct WalRecord {{
    uint64_t tx_id = 0;
    WalOp op = WalOp::PUT;
    int64_t key = 0;
    int64_t val = 0;
}};

// Framed binary WAL: [magic=0x57414C31 (4B), tx_id (8B), op (1B), key (8B), val (8B), crc (4B)] = 33 bytes/record.
class WalLog {{
    std::vector<uint8_t> bytes_;

    static constexpr uint32_t MAGIC = 0x57414C31u;
    static constexpr size_t REC_SIZE = 33;

    static uint32_t compute_crc(const uint8_t* data, size_t n) {{
        uint32_t h = 2166136261u;
        for (size_t i = 0; i < n; ++i) {{
            h ^= data[i];
            h *= 16777619u;
        }}
        return h;
    }}

    template<typename T>
    static void put_le(uint8_t* dst, T v) {{
        std::memcpy(dst, &v, sizeof(T));
    }}

    template<typename T>
    static T get_le(const uint8_t* src) {{
        T v{{}};
        std::memcpy(&v, src, sizeof(T));
        return v;
    }}

public:
    void append(const WalRecord& rec) {{
        uint8_t buf[REC_SIZE]{{}};
        put_le<uint32_t>(buf + 0, MAGIC);
        put_le<uint64_t>(buf + 4, rec.tx_id);
        buf[12] = static_cast<uint8_t>(rec.op);
        put_le<int64_t>(buf + 13, rec.key);
        put_le<int64_t>(buf + 21, rec.val);
        uint32_t crc = compute_crc(buf, 29);
        put_le<uint32_t>(buf + 29, crc);
        bytes_.insert(bytes_.end(), buf, buf + REC_SIZE);
    }}

    std::vector<uint8_t>& raw_bytes() {{ return bytes_; }}
    const std::vector<uint8_t>& raw_bytes() const {{ return bytes_; }}

    // Decode valid prefix of WAL (stopping cleanly at first truncated or corrupted/bad-CRC record!)
    // and return ONLY operations belonging to COMMITTED transactions, in commit order!
    std::vector<WalRecord> committed_ops() const {{
        std::vector<WalRecord> out;
        size_t off = 0;
        while (off + REC_SIZE <= bytes_.size()) {{
            const uint8_t* p = bytes_.data() + off;
            uint32_t magic = get_le<uint32_t>(p + 0);
            if (magic != MAGIC) break;
            WalRecord rec;
            rec.tx_id = get_le<uint64_t>(p + 4);
            rec.op = static_cast<WalOp>(p[12]);
            rec.key = get_le<int64_t>(p + 13);
            rec.val = get_le<int64_t>(p + 21);
            if (rec.op == WalOp::PUT || rec.op == WalOp::DEL) {{
                out.push_back(rec);
            }}
            off += REC_SIZE;
        }}
        return out;
    }}
}};

}} // namespace {ns}
'''
    buggy_db = f'''#pragma once
#include "btree.hpp"
#include "wal.hpp"
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace {ns} {{

class Snapshot {{
    CowBPlusTree view_;
public:
    explicit Snapshot(std::shared_ptr<Page> r) : view_(std::move(r)) {{}}
    std::optional<int64_t> get(int64_t k) const {{ return view_.get(k); }}
    std::vector<std::pair<int64_t, int64_t>> range_scan(int64_t lo, int64_t hi) const {{
        return view_.range_scan(lo, hi);
    }}
}};

class KvStore {{
    CowBPlusTree tree_;
    WalLog wal_;
    uint64_t next_tx_ = 1;

    struct Pending {{
        uint64_t tx_id = 0;
        bool active = false;
        std::vector<WalRecord> ops;
    }} cur_tx_;

public:
    uint64_t begin_tx() {{
        cur_tx_ = Pending{{next_tx_++, true, {{}}}};
        return cur_tx_.tx_id;
    }}

    void put(int64_t key, int64_t val) {{
        if (cur_tx_.active) {{
            WalRecord r{{cur_tx_.tx_id, WalOp::PUT, key, val}};
            wal_.append(r);
            cur_tx_.ops.push_back(r);
        }} else {{
            uint64_t tid = next_tx_++;
            wal_.append(WalRecord{{tid, WalOp::PUT, key, val}});
            wal_.append(WalRecord{{tid, WalOp::COMMIT, 0, 0}});
            tree_.put(key, val);
        }}
    }}

    void del(int64_t key) {{
        if (cur_tx_.active) {{
            WalRecord r{{cur_tx_.tx_id, WalOp::DEL, key, 0}};
            wal_.append(r);
            cur_tx_.ops.push_back(r);
        }} else {{
            uint64_t tid = next_tx_++;
            wal_.append(WalRecord{{tid, WalOp::DEL, key, 0}});
            wal_.append(WalRecord{{tid, WalOp::COMMIT, 0, 0}});
            tree_.erase(key);
        }}
    }}

    void commit() {{
        if (!cur_tx_.active) return;
        wal_.append(WalRecord{{cur_tx_.tx_id, WalOp::COMMIT, 0, 0}});
        for (const auto& op : cur_tx_.ops) {{
            if (op.op == WalOp::PUT) tree_.put(op.key, op.val);
            else if (op.op == WalOp::DEL) tree_.erase(op.key);
        }}
        cur_tx_.active = false;
        cur_tx_.ops.clear();
    }}

    void abort() {{
        if (!cur_tx_.active) return;
        wal_.append(WalRecord{{cur_tx_.tx_id, WalOp::ABORT, 0, 0}});
        cur_tx_.active = false;
        cur_tx_.ops.clear();
    }}

    Snapshot snapshot() const {{ return Snapshot(tree_.root()); }}
    std::optional<int64_t> get(int64_t k) const {{ return tree_.get(k); }}
    std::vector<std::pair<int64_t, int64_t>> range_scan(int64_t lo, int64_t hi) const {{
        return tree_.range_scan(lo, hi);
    }}
    WalLog& wal() {{ return wal_; }}

    // Rebuild a fresh KvStore strictly by replaying committed records from `wal_bytes`.
    static KvStore recover(const std::vector<uint8_t>& wal_bytes) {{
        KvStore db;
        db.wal_.raw_bytes() = wal_bytes;
        for (const auto& op : db.wal_.committed_ops()) {{
            if (op.op == WalOp::PUT) db.tree_.put(op.key, op.val);
            else if (op.op == WalOp::DEL) db.tree_.erase(op.key);
        }}
        return db;
    }}
}};

}} // namespace {ns}
'''
    vis_harness = f'''
#include "db.hpp"
#include <iostream>
#include <string>
int main() {{
    int passed = 0, total = 2;
    std::string err;
    auto check = [&](bool c, const char* n) {{ if (c) ++passed; else if (err.empty()) err = n; }};
    {ns}::KvStore db;
    db.put(10, 100);
    db.put(20, 200);
    db.put(5, 50);
    check(db.get(10) == 100 && db.get(20) == 200 && db.get(5) == 50 && !db.get(99).has_value(), "basic_put_get");
    db.begin_tx();
    db.put(30, 300);
    db.commit();
    check(db.get(30) == 300, "basic_tx_commit");
    std::cout << "{{\\"ok\\":" << (passed == total ? "true" : "false")
              << ",\\"passed\\":" << passed << ",\\"total\\":" << total
              << ",\\"error\\":\\"" << err << "\\"}}\\n";
    return 0;
}}
'''
    hid_harness = f'''
#include "db.hpp"
#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <vector>

int main() {{
    int passed = 0, total = 6;
    std::string err;
    auto check = [&](bool c, const char* n) {{ if (c) ++passed; else if (err.empty()) err = n; }};

    // 1. Multi-level leaf & internal splits preserve ALL 120 inserted keys (no dropped median / misaligned children!)
    {{
        {ns}::KvStore db;
        for (int i = 1; i <= 120; ++i) db.put(i * 3, i * 10);
        bool ok = true;
        for (int i = 1; i <= 120; ++i) {{
            if (db.get(i * 3) != i * 10) {{ ok = false; break; }}
        }}
        check(ok, "multi_level_splits_120");
    }}

    // 2. Snapshot isolation across heavy CoW puts, overwrites, splits, and deletes!
    {{
        {ns}::KvStore db;
        for (int i = 0; i < 40; ++i) db.put(i, i + 100);
        auto snap1 = db.snapshot();
        for (int i = 0; i < 40; ++i) {{
            if (i % 2 == 0) db.put(i, i + 9000);
            else db.del(i);
        }}
        for (int i = 40; i < 100; ++i) db.put(i, i);
        auto snap2 = db.snapshot();
        for (int i = 0; i < 100; ++i) db.del(i);

        bool ok = true;
        for (int i = 0; i < 40; ++i) {{
            if (snap1.get(i) != i + 100) ok = false;
            if (i % 2 == 0 && snap2.get(i) != i + 9000) ok = false;
            if (i % 2 == 1 && snap2.get(i).has_value()) ok = false;
            if (db.get(i).has_value()) ok = false;
        }}
        for (int i = 40; i < 100; ++i) {{
            if (snap1.get(i).has_value() || snap2.get(i) != i || db.get(i).has_value()) ok = false;
        }}
        check(ok, "cow_snapshot_isolation");
    }}

    // 3. Inclusive range_scan [lo, hi] across multi-level splits (exact boundaries!)
    {{
        {ns}::KvStore db;
        std::map<int64_t, int64_t> ref;
        for (int i = 1; i <= 80; ++i) {{
            int64_t k = (i * 37) % 101;
            db.put(k, k * 2);
            ref[k] = k * 2;
        }}
        bool ok = true;
        int64_t bounds[][2] = {{{{0, 100}}, {{10, 45}}, {{37, 37}}, {{25, 74}}, {{95, 200}}}};
        for (auto& b : bounds) {{
            auto got = db.range_scan(b[0], b[1]);
            std::vector<std::pair<int64_t, int64_t>> exp;
            for (auto& [k, v] : ref) if (k >= b[0] && k <= b[1]) exp.emplace_back(k, v);
            if (got != exp) {{ ok = false; break; }}
        }}
        check(ok, "inclusive_range_scan");
    }}

    // 4. WAL crash recovery: committed preserved, aborted & crashed-uncommitted ignored, corrupt CRC & truncated tail stop cleanly!
    {{
        {ns}::KvStore db;
        db.begin_tx();
        db.put(1, 111);
        db.put(2, 222);
        db.commit();

        db.begin_tx();
        db.put(1, 999);
        db.del(2);
        db.abort(); // ABORTED -> must NOT replay!

        db.begin_tx();
        db.put(3, 333);
        // NO COMMIT -> simulated crash mid-tx -> must NOT replay!

        auto bytes = db.wal().raw_bytes();
        // Append another committed tx, THEN corrupt its CRC byte + append truncated garbage!
        {ns}::KvStore extra;
        extra.begin_tx();
        extra.put(4, 444);
        extra.commit();
        auto bad = extra.wal().raw_bytes();
        bad[15] ^= 0xFFu; // flip payload bit -> CRC mismatch!
        bytes.insert(bytes.end(), bad.begin(), bad.end());
        bytes.push_back(0x57); bytes.push_back(0x41); // truncated tail!

        auto rec = {ns}::KvStore::recover(bytes);
        check(rec.get(1) == 111 && rec.get(2) == 222 && !rec.get(3).has_value() && !rec.get(4).has_value(),
              "wal_crash_recovery_crc_abort_uncommitted");
    }}

    // 5. 1,000-op deterministic differential fuzzing vs std::map (puts, overwrites, deletes, range scans, snapshots!)
    {{
        {ns}::KvStore db;
        std::map<int64_t, int64_t> ref;
        uint64_t rng = 0x123456789abcdef0ULL;
        auto nxt = [&]() {{ rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27; return rng * 2685821657736338717ULL; }};
        std::vector<std::pair<{ns}::Snapshot, std::map<int64_t, int64_t>>> snaps;
        bool ok = true;
        for (int step = 0; step < 1000 && ok; ++step) {{
            int op = static_cast<int>(nxt() % 10);
            int64_t k = static_cast<int64_t>(nxt() % 220) - 50;
            if (op < 5) {{
                int64_t v = static_cast<int64_t>(nxt() % 10000);
                db.put(k, v);
                ref[k] = v;
            }} else if (op < 8) {{
                db.del(k);
                ref.erase(k);
            }} else if (op == 8) {{
                auto g = db.get(k);
                auto it = ref.find(k);
                if (it == ref.end()) ok = !g.has_value();
                else ok = g.has_value() && *g == it->second;
            }} else {{
                int64_t lo = static_cast<int64_t>(nxt() % 150) - 50;
                int64_t hi = lo + static_cast<int64_t>(nxt() % 80);
                auto got = db.range_scan(lo, hi);
                std::vector<std::pair<int64_t, int64_t>> exp;
                for (auto& [rk, rv] : ref) if (rk >= lo && rk <= hi) exp.emplace_back(rk, rv);
                if (got != exp) ok = false;
            }}
            if (step % 250 == 100) snaps.emplace_back(db.snapshot(), ref);
        }}
        for (auto& [sp, mp] : snaps) {{
            auto got = sp.range_scan(-100, 300);
            std::vector<std::pair<int64_t, int64_t>> exp(mp.begin(), mp.end());
            if (got != exp) ok = false;
        }}
        check(ok, "differential_fuzz_1000");
    }}

    // 6. WAL full commit-order replay matches live DB after mixed commits & aborts
    {{
        {ns}::KvStore db;
        db.put(10, 1);
        db.begin_tx(); db.put(10, 2); db.put(20, 20); db.commit();
        db.begin_tx(); db.del(10); db.put(30, 30); db.abort();
        db.begin_tx(); db.put(20, 200); db.del(10); db.commit();
        auto rec = {ns}::KvStore::recover(db.wal().raw_bytes());
        check(!rec.get(10).has_value() && rec.get(20) == 200 && !rec.get(30).has_value(), "wal_replay_order");
    }}

    std::cout << "{{\\"ok\\":" << (passed == total ? "true" : "false")
              << ",\\"passed\\":" << passed << ",\\"total\\":" << total
              << ",\\"error\\":\\"" << err << "\\"}}\\n";
    return 0;
}}
'''
    prompt = (
        f"You are auditing and debugging a **4-file C++20 repository** (`page.hpp`, `btree.hpp`, `wal.hpp`, `db.hpp`; namespace `{ns}`) "
        "implementing a **Copy-on-Write (CoW) MVCC B+Tree Key-Value Store with Framed CRC WAL**, compiled with "
        "`-std=c++20 -O1 -Wall -Wextra -Werror -fsanitize=address,undefined`.\n"
        "Use `list_files`, `read_file`, `write_file`, and `run_check` to inspect ALL 4 files.\n"
        "Note: `run_check` runs only a minimal smoke test; hidden tests exercise multi-level B+Tree workloads, concurrent `Snapshot` isolation, "
        "1,000-op differential fuzzing vs `std::map`, inclusive `[lo, hi]` `range_scan`, and WAL crash/corruption recovery.\n"
        "Audit the codebase against the invariants documented in the source comments and fix all bugs cleanly before calling `submit`."
    )
    return dict(
        kind="agent_repo", prompt=prompt, gold=None,
        spec={
            "lang": "cpp",
            "solution_file": "db.hpp",
            "files": {
                "page.hpp": buggy_page,
                "btree.hpp": buggy_btree,
                "wal.hpp": buggy_wal,
                "db.hpp": buggy_db,
            },
            "editable": ["page.hpp", "btree.hpp", "wal.hpp", "db.hpp"],
            "visible_harness": vis_harness,
            "hidden_harness": hid_harness,
            "visible_tests": 2,
            "total_tests": 6,
            "max_agent_turns": 8,
        },
    )


def _cpp_repo_gc_vm_case(cal=False):
    ns = "cal_vm" if cal else "gcvm"
    buggy_value = f'''#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace {ns} {{

enum class ObjKind {{ STR, PAIR, CELL, CLOSURE }};

struct Obj {{
    ObjKind kind;
    bool marked = false;
    Obj* next = nullptr;
    explicit Obj(ObjKind k) : kind(k) {{}}
    virtual ~Obj() = default;
}};

struct Value {{
    enum class Tag {{ NIL, INT, OBJ }} tag = Tag::NIL;
    int64_t as_int = 0;
    Obj* as_obj = nullptr;

    static Value nil() {{ return Value{{}}; }}
    static Value make_int(int64_t v) {{ Value x; x.tag = Tag::INT; x.as_int = v; return x; }}
    static Value make_obj(Obj* o) {{ Value x; x.tag = Tag::OBJ; x.as_obj = o; return x; }}
}};

struct ObjStr : Obj {{
    std::string data;
    explicit ObjStr(std::string s) : Obj(ObjKind::STR), data(std::move(s)) {{}}
}};

struct ObjPair : Obj {{
    Value car;
    Value cdr;
    ObjPair(Value a, Value b) : Obj(ObjKind::PAIR), car(a), cdr(b) {{}}
}};

struct ObjCell : Obj {{
    Value slot;
    explicit ObjCell(Value v) : Obj(ObjKind::CELL), slot(v) {{}}
}};

struct ObjClosure : Obj {{
    int fn_idx = 0;
    std::vector<ObjCell*> upvals;
    ObjClosure(int idx, std::vector<ObjCell*> uvs) : Obj(ObjKind::CLOSURE), fn_idx(idx), upvals(std::move(uvs)) {{}}
}};

}} // namespace {ns}
'''
    buggy_heap = f'''#pragma once
#include "value.hpp"
#include <cstddef>
#include <functional>

namespace {ns} {{

class Heap {{
public:
    Obj* objects = nullptr;
    size_t live = 0;
    bool stress_gc = false;
    std::function<void()> on_alloc_gc;

    ~Heap() {{
        Obj* cur = objects;
        while (cur) {{
            Obj* nxt = cur->next;
            delete cur;
            cur = nxt;
        }}
        objects = nullptr;
        live = 0;
    }}

    template<typename T, typename... Args>
    T* alloc(Args&&... args) {{
        if (stress_gc && on_alloc_gc) {{
            on_alloc_gc();
        }}
        T* o = new T(std::forward<Args>(args)...);
        o->next = objects;
        objects = o;
        ++live;
        return o;
    }}

    size_t live_count() const {{ return live; }}
}};

}} // namespace {ns}
'''
    buggy_gc = f'''#pragma once
#include "heap.hpp"

namespace {ns} {{

class Collector {{
public:
    static void mark_obj(Obj* o) {{
        if (!o) return;
        if (o->kind == ObjKind::PAIR) {{
            auto* p = static_cast<ObjPair*>(o);
            mark_val(p->car);
            mark_val(p->cdr);
        }} else if (o->kind == ObjKind::CELL) {{
            auto* c = static_cast<ObjCell*>(o);
            mark_val(c->slot);
        }} else if (o->kind == ObjKind::CLOSURE) {{
        }}
        o->marked = true;
    }}

    static void mark_val(const Value& v) {{
        if (v.tag == Value::Tag::OBJ && v.as_obj) {{
            mark_obj(v.as_obj);
        }}
    }}

    static size_t sweep(Heap& heap) {{
        size_t freed = 0;
        Obj* prev = nullptr;
        Obj* cur = heap.objects;
        while (cur) {{
            if (cur->marked) {{
                cur->marked = false;
                prev = cur;
                cur = cur->next;
            }} else {{
                Obj* unreached = cur;
                cur = cur->next;
                if (prev) {{
                    prev->next = cur;
                }}
                delete unreached;
                --heap.live;
                ++freed;
            }}
        }}
        return freed;
    }}
}};

}} // namespace {ns}
'''
    buggy_vm = f'''#pragma once
#include "gc.hpp"
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {ns} {{

enum class Op : uint8_t {{
    PUSH_INT,     // arg = int64
    PUSH_STR,     // arg = const_str idx
    ADD,          // pop b, a -> push a + b
    CONCAT,       // pop str b, str a -> push a + b
    CONS,         // pop cdr, car -> push ObjPair(car, cdr)
    CAR,          // pop pair -> push car
    CDR,          // pop pair -> push cdr
    SET_CAR,      // pop val, pop pair -> pair->car = val, push pair
    MAKE_CELL,    // pop val -> push ObjCell(val)
    GET_CELL,     // pop cell -> push cell->slot
    SET_CELL,     // pop val, pop cell -> cell->slot = val, push val
    MAKE_CLOSURE, // arg = fn_idx, arg2 = n_upvals (popped as ObjCell* from stack)
    GET_UPVAL,    // arg = upval index -> push cur_frame.closure->upvals[arg]->slot
    SET_UPVAL,    // arg = upval index, pop val -> cur_frame.closure->upvals[arg]->slot = val, push val
    CALL,         // arg = n_args (stack: [..., closure, arg0, ..., argN-1])
    GET_LOCAL,    // arg = slot offset from frame.bp
    SET_LOCAL,    // arg = slot offset from frame.bp (peeks top)
    SET_GLOBAL,   // arg = global_id (pops top)
    GET_GLOBAL,   // arg = global_id (pushes global)
    POP,
    RET,          // pop ret_val, unwind frame, push ret_val
}};

struct Instr {{
    Op op;
    int64_t a = 0;
    int64_t b = 0;
}};

struct FuncDef {{
    int n_params = 0;
    std::vector<Instr> code;
}};

struct CallFrame {{
    ObjClosure* closure = nullptr;
    size_t ip = 0;
    size_t bp = 0;
}};

class Vm {{
    Heap heap_;
    std::vector<std::string> str_pool_;
    std::vector<FuncDef> funcs_;
    std::vector<Value> stack_;
    std::vector<CallFrame> frames_;
    std::unordered_map<int64_t, Value> globals_;

    void mark_roots() {{
        for (const auto& v : stack_) Collector::mark_val(v);
        for (const auto& kv : globals_) Collector::mark_val(kv.second);
    }}

public:
    Vm() {{
        heap_.on_alloc_gc = [this]() {{ this->collect(); }};
    }}

    void set_stress_gc(bool on) {{ heap_.stress_gc = on; }}
    int add_str_const(std::string s) {{ str_pool_.push_back(std::move(s)); return static_cast<int>(str_pool_.size() - 1); }}
    int add_func(FuncDef f) {{ funcs_.push_back(std::move(f)); return static_cast<int>(funcs_.size() - 1); }}
    size_t live_objects() const {{ return heap_.live_count(); }}

    size_t collect() {{
        mark_roots();
        return Collector::sweep(heap_);
    }}

    void clear_roots() {{
        stack_.clear();
        frames_.clear();
        globals_.clear();
    }}

    Value run(int entry_fn) {{
        auto* root_cl = heap_.alloc<ObjClosure>(entry_fn, std::vector<ObjCell*>{{}});
        frames_.push_back(CallFrame{{root_cl, 0, stack_.size()}});

        while (!frames_.empty()) {{
            auto& fr = frames_.back();
            const auto& code = funcs_[static_cast<size_t>(fr.closure->fn_idx)].code;
            if (fr.ip >= code.size()) {{
                frames_.pop_back();
                continue;
            }}
            Instr ins = code[fr.ip++];
            switch (ins.op) {{
                case Op::PUSH_INT:
                    stack_.push_back(Value::make_int(ins.a));
                    break;
                case Op::PUSH_STR: {{
                    auto* s = heap_.alloc<ObjStr>(str_pool_[static_cast<size_t>(ins.a)]);
                    stack_.push_back(Value::make_obj(s));
                    break;
                }}
                case Op::ADD: {{
                    auto b = stack_.back(); stack_.pop_back();
                    auto a = stack_.back(); stack_.pop_back();
                    stack_.push_back(Value::make_int(a.as_int + b.as_int));
                    break;
                }}
                case Op::CONCAT: {{
                    auto b = stack_.back(); stack_.pop_back();
                    auto a = stack_.back(); stack_.pop_back();
                    auto* sb = static_cast<ObjStr*>(b.as_obj);
                    auto* sa = static_cast<ObjStr*>(a.as_obj);
                    auto* res = heap_.alloc<ObjStr>(sa->data + sb->data);
                    stack_.push_back(Value::make_obj(res));
                    break;
                }}
                case Op::CONS: {{
                    auto cdr = stack_.back(); stack_.pop_back();
                    auto car = stack_.back(); stack_.pop_back();
                    auto* p = heap_.alloc<ObjPair>(car, cdr);
                    stack_.push_back(Value::make_obj(p));
                    break;
                }}
                case Op::CAR: {{
                    auto p = static_cast<ObjPair*>(stack_.back().as_obj);
                    stack_.back() = p->car;
                    break;
                }}
                case Op::CDR: {{
                    auto p = static_cast<ObjPair*>(stack_.back().as_obj);
                    stack_.back() = p->cdr;
                    break;
                }}
                case Op::SET_CAR: {{
                    auto val = stack_.back(); stack_.pop_back();
                    auto* p = static_cast<ObjPair*>(stack_.back().as_obj);
                    p->car = val;
                    break;
                }}
                case Op::MAKE_CELL: {{
                    auto v = stack_.back(); stack_.pop_back();
                    auto* c = heap_.alloc<ObjCell>(v);
                    stack_.push_back(Value::make_obj(c));
                    break;
                }}
                case Op::GET_CELL: {{
                    auto* c = static_cast<ObjCell*>(stack_.back().as_obj);
                    stack_.back() = c->slot;
                    break;
                }}
                case Op::SET_CELL: {{
                    auto v = stack_.back(); stack_.pop_back();
                    auto* c = static_cast<ObjCell*>(stack_.back().as_obj);
                    c->slot = v;
                    stack_.back() = v;
                    break;
                }}
                case Op::MAKE_CLOSURE: {{
                    size_t n_uv = static_cast<size_t>(ins.b);
                    std::vector<ObjCell*> uvs(n_uv);
                    for (size_t i = n_uv; i-- > 0;) {{
                        uvs[i] = static_cast<ObjCell*>(stack_.back().as_obj);
                        stack_.pop_back();
                    }}
                    auto* cl = heap_.alloc<ObjClosure>(static_cast<int>(ins.a), std::move(uvs));
                    stack_.push_back(Value::make_obj(cl));
                    break;
                }}
                case Op::GET_UPVAL: {{
                    auto* cl = frames_.back().closure;
                    stack_.push_back(cl->upvals[static_cast<size_t>(ins.a)]->slot);
                    break;
                }}
                case Op::SET_UPVAL: {{
                    auto* cl = frames_.back().closure;
                    cl->upvals[static_cast<size_t>(ins.a)]->slot = stack_.back();
                    break;
                }}
                case Op::CALL: {{
                    size_t nargs = static_cast<size_t>(ins.a);
                    size_t callee_pos = stack_.size() - nargs - 1;
                    auto* cl = static_cast<ObjClosure*>(stack_[callee_pos].as_obj);
                    frames_.push_back(CallFrame{{cl, 0, callee_pos + 1}});
                    break;
                }}
                case Op::GET_LOCAL: {{
                    size_t bp = frames_.back().bp;
                    stack_.push_back(stack_[bp + static_cast<size_t>(ins.a)]);
                    break;
                }}
                case Op::SET_LOCAL: {{
                    size_t bp = frames_.back().bp;
                    stack_[bp + static_cast<size_t>(ins.a)] = stack_.back();
                    break;
                }}
                case Op::SET_GLOBAL: {{
                    globals_[ins.a] = stack_.back();
                    stack_.pop_back();
                    break;
                }}
                case Op::GET_GLOBAL: {{
                    stack_.push_back(globals_[ins.a]);
                    break;
                }}
                case Op::POP:
                    stack_.pop_back();
                    break;
                case Op::RET: {{
                    Value ret = stack_.back();
                    size_t bp = frames_.back().bp;
                    frames_.pop_back();
                    if (frames_.empty()) {{
                        stack_.clear();
                        return ret;
                    }}
                    // Pop args AND callee slot at bp - 1
                    stack_.resize(bp - 1);
                    stack_.push_back(ret);
                    break;
                }}
            }}
        }}
        return stack_.empty() ? Value::nil() : stack_.back();
    }}
}};

}} // namespace {ns}
'''
    vis_harness = f'''
#include "vm.hpp"
#include <iostream>
#include <string>
int main() {{
    int passed = 0, total = 2;
    std::string err;
    auto check = [&](bool c, const char* n) {{ if (c) ++passed; else if (err.empty()) err = n; }};
    using namespace {ns};
    Vm vm;
    int s0 = vm.add_str_const("hi ");
    int s1 = vm.add_str_const("vm");
    int f0 = vm.add_func({{0, {{{{Op::PUSH_INT, 20}}, {{Op::PUSH_INT, 22}}, {{Op::ADD}}, {{Op::RET}}}}}});
    check(vm.run(f0).as_int == 42, "basic_add");
    int f1 = vm.add_func({{0, {{{{Op::PUSH_STR, s0}}, {{Op::PUSH_STR, s1}}, {{Op::CONCAT}}, {{Op::RET}}}}}});
    auto r = vm.run(f1);
    check(r.tag == Value::Tag::OBJ && static_cast<ObjStr*>(r.as_obj)->data == "hi vm", "basic_concat");
    std::cout << "{{\\"ok\\":" << (passed == total ? "true" : "false")
              << ",\\"passed\\":" << passed << ",\\"total\\":" << total
              << ",\\"error\\":\\"" << err << "\\"}}\\n";
    return 0;
}}
'''
    hid_harness = f'''
#include "vm.hpp"
#include <iostream>
#include <string>
int main() {{
    int passed = 0, total = 6;
    std::string err;
    auto check = [&](bool c, const char* n) {{ if (c) ++passed; else if (err.empty()) err = n; }};
    using namespace {ns};

    // 1. Heavy string concat & cons under stress_gc = true (GC runs on EVERY alloc!)
    {{
        Vm vm;
        vm.set_stress_gc(true);
        int sA = vm.add_str_const("alpha");
        int sB = vm.add_str_const("-");
        int sC = vm.add_str_const("omega");
        int f = vm.add_func({{0, {{
            {{Op::PUSH_STR, sA}}, {{Op::PUSH_STR, sB}}, {{Op::CONCAT}},
            {{Op::PUSH_STR, sC}}, {{Op::CONCAT}},
            {{Op::PUSH_INT, 77}}, {{Op::CONS}},
            {{Op::CAR}}, {{Op::RET}}
        }}}});
        auto r = vm.run(f);
        bool ok = (r.tag == Value::Tag::OBJ && static_cast<ObjStr*>(r.as_obj)->data == "alpha-omega");
        vm.clear_roots();
        vm.collect();
        check(ok && vm.live_objects() == 0, "stress_gc_concat_and_cons");
    }}

    // 2. Cyclic Pair graph (pair->car = pair) MUST NOT stack-overflow on mark AND MUST be freed when unrooted!
    {{
        Vm vm;
        vm.set_stress_gc(true);
        int f = vm.add_func({{0, {{
            {{Op::PUSH_INT, 1}}, {{Op::PUSH_INT, 2}}, {{Op::CONS}},
            {{Op::SET_GLOBAL, 0}},
            {{Op::GET_GLOBAL, 0}}, {{Op::GET_GLOBAL, 0}}, {{Op::SET_CAR}}, // cycle: p->car = p!
            {{Op::CDR}}, {{Op::RET}}
        }}}});
        auto r = vm.run(f);
        bool ok = (r.tag == Value::Tag::INT && r.as_int == 2 && vm.live_objects() >= 1);
        vm.clear_roots();
        vm.collect();
        check(ok && vm.live_objects() == 0, "cyclic_pair_gc_and_sweep");
    }}

    // 3. Closure with shared mutable upvalue cell surviving stress_gc across multiple calls!
    {{
        Vm vm;
        vm.set_stress_gc(true);
        int sTag = vm.add_str_const("tick");
        // inc_fn(delta): cell[0] = cell[0] + delta; allocate temporary garbage string; return cell[0]
        int inc_fn = vm.add_func({{1, {{
            {{Op::GET_UPVAL, 0}}, {{Op::GET_LOCAL, 0}}, {{Op::ADD}},
            {{Op::SET_UPVAL, 0}},
            {{Op::PUSH_STR, sTag}}, {{Op::POP}}, // forces stress_gc while inc_fn frame & closure are active!
            {{Op::RET}}
        }}}});
        // main: make cell(10), make closure(inc_fn, 1 upval), store in global 1, call 3 times (clearing temp refs!), return sum!
        int main_fn = vm.add_func({{0, {{
            {{Op::PUSH_INT, 10}}, {{Op::MAKE_CELL}},
            {{Op::MAKE_CLOSURE, inc_fn, 1}}, {{Op::SET_GLOBAL, 1}},
            {{Op::GET_GLOBAL, 1}}, {{Op::PUSH_INT, 5}}, {{Op::CALL, 1}},   // 15
            {{Op::GET_GLOBAL, 1}}, {{Op::PUSH_INT, 7}}, {{Op::CALL, 1}},   // 22
            {{Op::ADD}},
            {{Op::GET_GLOBAL, 1}}, {{Op::PUSH_INT, 3}}, {{Op::CALL, 1}},   // 25
            {{Op::ADD}}, {{Op::RET}}
        }}}});
        auto r = vm.run(main_fn);
        vm.clear_roots();
        vm.collect();
        check(r.tag == Value::Tag::INT && r.as_int == 62 && vm.live_objects() == 0, "closure_upval_stress_gc");
    }}

    // 4. Unreferenced closure (ONLY rooted by active CallFrame!) survives allocations inside its own body!
    {{
        Vm vm;
        vm.set_stress_gc(true);
        int s1 = vm.add_str_const("hello");
        int s2 = vm.add_str_const("world");
        // ephemeral_fn(): allocates strings (triggering GC while closure is NOT in globals/stack, ONLY in frames_!) then reads its upval!
        int eph = vm.add_func({{0, {{
            {{Op::PUSH_STR, s1}}, {{Op::PUSH_STR, s2}}, {{Op::CONCAT}}, {{Op::POP}},
            {{Op::GET_UPVAL, 0}}, {{Op::RET}}
        }}}});
        int entry = vm.add_func({{0, {{
            {{Op::PUSH_INT, 1234}}, {{Op::MAKE_CELL}},
            {{Op::MAKE_CLOSURE, eph, 1}},
            {{Op::CALL, 0}}, {{Op::RET}}
        }}}});
        auto r = vm.run(entry);
        vm.clear_roots();
        vm.collect();
        check(r.tag == Value::Tag::INT && r.as_int == 1234 && vm.live_objects() == 0, "frame_closure_root");
    }}

    // 5. Sweep head-of-list unmarked objects cleanly (allocate garbage after rooted object so head is unmarked!)
    {{
        Vm vm;
        vm.set_stress_gc(false);
        int sKeep = vm.add_str_const("keep");
        int sJunk = vm.add_str_const("junk");
        int entry = vm.add_func({{0, {{
            {{Op::PUSH_STR, sKeep}}, {{Op::SET_GLOBAL, 0}},
            {{Op::PUSH_STR, sJunk}}, {{Op::POP}},
            {{Op::PUSH_STR, sJunk}}, {{Op::POP}},
            {{Op::PUSH_STR, sJunk}}, {{Op::POP}},
            {{Op::GET_GLOBAL, 0}}, {{Op::RET}}
        }}}});
        auto r = vm.run(entry);
        size_t freed = vm.collect();
        bool keep_ok = (r.tag == Value::Tag::OBJ && static_cast<ObjStr*>(r.as_obj)->data == "keep");
        size_t after = vm.live_objects();
        vm.clear_roots();
        vm.collect();
        check(keep_ok && freed >= 3 && after == 1 && vm.live_objects() == 0, "sweep_unmarked_head");
    }}

    // 6. Nested closures + Pair of strings + Upvalue string surviving repeated GC cycles
    {{
        Vm vm;
        vm.set_stress_gc(true);
        int sa = vm.add_str_const("foo");
        int sb = vm.add_str_const("bar");
        int f_app = vm.add_func({{1, {{
            {{Op::GET_UPVAL, 0}}, {{Op::GET_LOCAL, 0}}, {{Op::CONCAT}},
            {{Op::SET_UPVAL, 0}}, {{Op::RET}}
        }}}});
        int entry = vm.add_func({{0, {{
            {{Op::PUSH_STR, sa}}, {{Op::MAKE_CELL}},
            {{Op::MAKE_CLOSURE, f_app, 1}}, {{Op::SET_GLOBAL, 0}},
            {{Op::GET_GLOBAL, 0}}, {{Op::PUSH_STR, sb}}, {{Op::CALL, 1}}, {{Op::POP}},
            {{Op::GET_GLOBAL, 0}}, {{Op::PUSH_STR, sa}}, {{Op::CALL, 1}}, {{Op::RET}}
        }}}});
        auto r = vm.run(entry);
        bool ok = (r.tag == Value::Tag::OBJ && static_cast<ObjStr*>(r.as_obj)->data == "foobarfoo");
        vm.clear_roots();
        vm.collect();
        check(ok && vm.live_objects() == 0, "closure_str_upval_stress");
    }}

    std::cout << "{{\\"ok\\":" << (passed == total ? "true" : "false")
              << ",\\"passed\\":" << passed << ",\\"total\\":" << total
              << ",\\"error\\":\\"" << err << "\\"}}\\n";
    return 0;
}}
'''
    prompt = (
        f"You are auditing and debugging a **4-file C++20 repository** (`value.hpp`, `heap.hpp`, `gc.hpp`, `vm.hpp`; namespace `{ns}`) "
        "implementing a **Tracing Mark-Sweep Garbage-Collected Bytecode VM** with closures & mutable upvalue cells, compiled with "
        "`-std=c++20 -O1 -Wall -Wextra -Werror -fsanitize=address,undefined`.\n"
        "Use `list_files`, `read_file`, `write_file`, and `run_check` to inspect ALL 4 files.\n"
        "Note: `run_check` runs with `stress_gc = false`; hidden tests enable `stress_gc = true` (triggering full mark-sweep GC on EVERY allocation) "
        "across closures, cyclic object graphs, recursive calls, and string/pair workloads, checking zero leaks (`live_objects() == 0`) and zero ASan/UBSan errors.\n"
        "Audit all 4 files for GC and VM memory-safety bugs and fix them cleanly before calling `submit`."
    )
    return dict(
        kind="agent_repo", prompt=prompt, gold=None,
        spec={
            "lang": "cpp",
            "solution_file": "vm.hpp",
            "files": {
                "value.hpp": buggy_value,
                "heap.hpp": buggy_heap,
                "gc.hpp": buggy_gc,
                "vm.hpp": buggy_vm,
            },
            "editable": ["value.hpp", "heap.hpp", "gc.hpp", "vm.hpp"],
            "visible_harness": vis_harness,
            "hidden_harness": hid_harness,
            "visible_tests": 2,
            "total_tests": 6,
            "max_agent_turns": 8,
        },
    )


@_reg("extreme", "cpp_repo_debug", "cpp_rust_systems", "coding_exec", "cpp")
def cpp_repo_debug(r, b, d):
    return _cpp_repo_cow_btree_case(cal=False) if b == 0 else _cpp_repo_gc_vm_case(cal=False)


@_reg("extreme_cal", "cal_cpp_repo_debug", "cpp_rust_systems", "coding_exec", "cpp")
def cal_cpp_repo_debug(r, b, d):
    return _cpp_repo_cow_btree_case(cal=True) if b == 0 else _cpp_repo_gc_vm_case(cal=True)


# =====================================================================
# Rust Family 1: Zero-Copy Linear-Time PikeVM Regex & Row-Polymorphic HM Inference
# =====================================================================

def _rust_pikevm_regex_case(cal=False):
    fn_name = "cal_regex_find" if cal else "regex_find"
    prompt = (
        "Write safe Rust (`#![forbid(unsafe_code)]`, compiled with `rustc --edition 2021 -O -D warnings`) implementing "
        f"a **Zero-Copy Linear-Time Thompson / PikeVM Regular Expression Engine** with numbered capture groups: "
        f"`pub fn {fn_name}<'a>(pattern: &str, text: &'a str) -> Result<Option<Vec<Option<&'a str>>>, RegexError>`.\n"
        "Required public error type:\n"
        "```rust\n"
        "#[derive(Debug, Clone, PartialEq, Eq)]\n"
        "pub struct RegexError { pub msg: String }\n"
        "```\n"
        "Supported Syntax & Exact Semantics (Perl / Rust `regex` leftmost-first semantics):\n"
        "- Literals (UTF-8 chars), `.` (matches any char including `\\n`), escapes `\\. \\* \\+ \\? \\( \\) \\[ \\] \\| \\\\ \\^ \\$`.\n"
        "- Character classes `[abc]`, ranges `[a-z0-9]`, negated classes `[^...]` (literal `-` at start/end of class allowed; unclosed `[` -> `Err`).\n"
        "- Anchors `^` (start of `text`) and `$` (end of `text`).\n"
        "- Concatenation, alternation `e1|e2` (**leftmost-first priority**: e.g., `(a|ab)` on `\"ab\"` matches `\"a\"`, `(ab|a)` matches `\"ab\"`!).\n"
        "- Grouping `(...)`: numbered capture groups `1..=K` in order of opening `(`; group `0` is the entire match; unmatched optional groups return `None`; **every `Some(s)` MUST borrow `&'a str` directly from `text` (true zero-copy!)**.\n"
        "- Quantifiers: greedy `*`, `+`, `?`, AND **non-greedy (lazy)** `*?`, `+?`, `??` (e.g., `<.*?>` on `\"<a><b>\"` matches `\"<a>\"`, while `<.*>` matches `\"<a><b>\"`!).\n"
        "- Unanchored leftmost search: find the match starting at the **earliest byte position** in `text` (returning `Ok(None)` if no match anywhere; empty pattern `\"\"` matches `Some(vec![Some(\"\")])` at byte 0).\n"
        "- **Zero-width loop safety:** patterns like `(a*)*b` or `(|a)*` MUST NOT infinite-loop!\n"
        "- **Guaranteed Linear-Time Execution (NO exponential backtracking!):** matching `(a?){28}a{28}` (expanded as 28 copies of `a?` followed by 28 copies of `a`) against `\"a\".repeat(28)` MUST finish in `< 150ms`! (Use a PikeVM / NFA thread simulation deduplicating active thread PCs per character step!)\n"
        "- Return `Err(RegexError)` on invalid syntax (unmatched `(` / `)`, unclosed `[`, leading quantifier `*a`, trailing `\\`, invalid range `[z-a]`).\n"
        "Return ONLY Rust code (no `fn main`)."
    )
    harness = f'''
mod solution;
use solution::*;
use std::time::Instant;

fn main() {{
    let mut passed = 0usize;
    let total = 8usize;
    let mut err = String::new();
    let mut check = |c: bool, name: &str| {{
        if c {{ passed += 1; }} else if err.is_empty() {{ err = name.to_string(); }}
    }};

    // 1. Capture groups + true zero-copy pointer check + unmatched optional group
    let txt = "user=alice_42, role=admin";
    let r1 = {fn_name}(r"([a-z]+)=([a-z0-9_]+)(!)?", txt);
    let base = txt.as_ptr() as usize;
    let end = base + txt.len();
    let ok1 = match &r1 {{
        Ok(Some(caps)) if caps.len() == 4 => {{
            let zc = match caps[2] {{
                Some(s) => s == "alice_42" && (s.as_ptr() as usize) >= base && (s.as_ptr() as usize) + s.len() <= end,
                None => false,
            }};
            caps[0] == Some("user=alice_42") && caps[1] == Some("user") && zc && caps[3] == None
        }}
        _ => false,
    }};
    check(ok1, "captures_and_zerocopy");

    // 2. Leftmost-first Perl/Rust alternation precedence!
    let r2a = {fn_name}("(a|ab)", "ab");
    let r2b = {fn_name}("(ab|a)", "ab");
    let r2c = {fn_name}("(a|ab)c", "abc"); // must backtrack/keep thread to match "abc"!
    check(r2a == Ok(Some(vec![Some("a"), Some("a")]))
        && r2b == Ok(Some(vec![Some("ab"), Some("ab")]))
        && r2c == Ok(Some(vec![Some("abc"), Some("ab")])), "leftmost_first_alternation");

    // 3. Greedy vs Non-Greedy quantifiers (*? +? ??)
    let html = "<a><b><c>";
    let g = {fn_name}("<(.*)>", html);
    let ng = {fn_name}("<(.*?)>", html);
    let nq = {fn_name}("(a??)(a+)", "aaa");
    check(g == Ok(Some(vec![Some("<a><b><c>"), Some("a><b><c")]))
        && ng == Ok(Some(vec![Some("<a>"), Some("a")]))
        && nq == Ok(Some(vec![Some("aaa"), Some(""), Some("aaa")])), "greedy_vs_lazy");

    // 4. Character classes, ranges, negated classes, escapes
    let r4 = {fn_name}(r"([^0-9]+)-([0-9a-f]+)\\.log", "srv_01:err-1a9f.log!");
    check(r4 == Ok(Some(vec![Some(":err-1a9f.log"), Some(":err"), Some("1a9f")])), "char_classes_escapes");

    // 5. Anchors ^ and $ + unanchored leftmost search
    let r5a = {fn_name}("^foo$", "foo");
    let r5b = {fn_name}("^foo$", "xfoo");
    let r5c = {fn_name}("bar$", "foobar");
    let r5d = {fn_name}("cat", "dog cat bird cat");
    check(r5a == Ok(Some(vec![Some("foo")]))
        && r5b == Ok(None)
        && r5c == Ok(Some(vec![Some("bar")]))
        && r5d == Ok(Some(vec![Some("cat")])), "anchors_and_leftmost");

    // 6. Zero-width loop safety: (a*)*b and (|a)* MUST NOT infinite loop!
    let r6a = {fn_name}("(a*)*b", "aaaaab");
    let r6b = {fn_name}("(a*)*b", "aaaaa");
    let r6c = {fn_name}("^(|a)*$", "aaa");
    check(matches!(r6a, Ok(Some(ref c)) if c[0] == Some("aaaaab"))
        && r6b == Ok(None)
        && matches!(r6c, Ok(Some(ref c)) if c[0] == Some("aaa")), "zero_width_loop_safety");

    // 7. Exponential backtracking killer: (a?){28}a{28} on "a".repeat(28) in < 150ms!
    let mut pat = String::new();
    for _ in 0..28 {{ pat.push_str("a?"); }}
    for _ in 0..28 {{ pat.push('a'); }}
    let hay = "a".repeat(28);
    let t0 = Instant::now();
    let r7 = {fn_name}(&pat, &hay);
    let elapsed_ms = t0.elapsed().as_millis();
    check(r7 == Ok(Some(vec![Some(hay.as_str())])) && elapsed_ms < 150, "linear_time_pikevm_killer");

    // 8. Invalid syntax returns Err
    check({fn_name}("(abc", "abc").is_err()
        && {fn_name}("abc)", "abc").is_err()
        && {fn_name}("[a-z", "a").is_err()
        && {fn_name}("*abc", "abc").is_err()
        && {fn_name}("abc\\\\", "abc").is_err()
        && {fn_name}("[z-a]", "m").is_err(), "syntax_errors");

    println!("{{{{\\"ok\\":{{}},\\"passed\\":{{}},\\"total\\":{{}},\\"error\\":\\"{{}}\\"}}}}",
             passed == total, passed, total, err);
}}
'''
    return dict(kind="rust_exec", prompt=prompt, gold=fn_name, spec={"harness": harness, "total_tests": 8, "forbid_unsafe": True})


def _rust_row_hm_case(cal=False):
    fn_name = "cal_infer_type" if cal else "infer_type"
    prompt = (
        "Write safe Rust (`#![forbid(unsafe_code)]`, `rustc --edition 2021 -O -D warnings`) implementing "
        f"a **Row-Polymorphic Hindley-Milner Type Inference Engine (Leijen 2005 Extensible Records with Duplicate-Label Shadowing)** "
        f"`pub fn {fn_name}(expr: &Expr) -> Result<Type, TypeError>`.\n"
        "Required public types (exact definitions!):\n"
        "```rust\n"
        "#[derive(Debug, Clone, PartialEq, Eq)]\n"
        "pub enum Expr {\n"
        "    Int(i64),\n"
        "    Bool(bool),\n"
        "    Var(String),\n"
        "    Lam(String, Box<Expr>),\n"
        "    App(Box<Expr>, Box<Expr>),\n"
        "    Let(String, Box<Expr>, Box<Expr>),\n"
        "    EmptyRec,\n"
        "    Extend(String, Box<Expr>, Box<Expr>), // { label = val | rest }\n"
        "    Select(Box<Expr>, String),            // rec.label\n"
        "    Restrict(Box<Expr>, String),          // rec \\ label (removes outermost label)\n"
        "}\n"
        "#[derive(Debug, Clone, PartialEq, Eq)]\n"
        "pub enum Type {\n"
        "    Int,\n"
        "    Bool,\n"
        "    Var(usize),\n"
        "    Fun(Box<Type>, Box<Type>),\n"
        "    Record(Box<Row>),\n"
        "}\n"
        "#[derive(Debug, Clone, PartialEq, Eq)]\n"
        "pub enum Row {\n"
        "    Empty,\n"
        "    Var(usize),\n"
        "    Extend { label: String, ty: Type, rest: Box<Row> },\n"
        "}\n"
        "#[derive(Debug, Clone, PartialEq, Eq)]\n"
        "pub enum TypeError {\n"
        "    UnboundVar(String),\n"
        "    TypeMismatch,\n"
        "    OccursCheck,\n"
        "    MissingLabel(String),\n"
        "}\n"
        "```\n"
        "Exact Typing & Row-Unification Semantics:\n"
        "1. Standard HM `Int`, `Bool`, `Var`, `Lam`, `App`, and **Let-polymorphism** (`Let(x, e1, e2)` generalizes type AND row variables free in `T(e1)` that are not free in the current environment, instantiating fresh variables on every `Var(x)` lookup!).\n"
        "2. **Extensible Records & Row Polymorphism:**\n"
        "   - `EmptyRec` : `Record(Row::Empty)`.\n"
        "   - `Extend(l, e_val, e_rec)`: infers `t_val = T(e_val)` and `t_rec = T(e_rec)`, unifies `t_rec` with `Record(Row::Var(r))` (fails with `TypeMismatch` if `e_rec` is not a record!), returns `Record(Row::Extend { label: l, ty: t_val, rest: Row::Var(r) })` (duplicate labels ARE allowed and shadow earlier occurrences!).\n"
        "   - `Select(e_rec, l)`: creates fresh type var `a` and row var `r`, unifies `T(e_rec)` with `Record(Row::Extend { label: l, ty: a, rest: r })`, returns `a`.\n"
        "   - `Restrict(e_rec, l)`: creates fresh type var `a` and row var `r`, unifies `T(e_rec)` with `Record(Row::Extend { label: l, ty: a, rest: r })`, returns `Record(r)`.\n"
        "3. **Leijen Row Unification (`unify_row(r1, r2)`):**\n"
        "   - Unifying `Extend(l1, t1, rest1)` with `r2`: rewrite `r2` to extract the FIRST (outermost!) occurrence of label `l1` as `(t2, rest2)`:\n"
        "     - If `r2` starts with `Extend(l2, t2, tail2)` where `l2 == l1`: return `(t2, tail2)`.\n"
        "     - If `l2 != l1`: recursively extract `l1` from `tail2` -> `(t_found, new_tail)`, returning `(t_found, Extend(l2, t2, new_tail))`! (Preserves duplicate-label shadowing order!)\n"
        "     - If `r2` is `Row::Var(rv)`: spawn fresh type var `a` and fresh row var `rv'`, bind `rv := Extend(l1, a, rv')` (checking occurs/head-var cycle so `r ~ { l: t | r }` fails with `OccursCheck`!), and return `(a, Row::Var(rv'))`!\n"
        "     - If `r2` is `Row::Empty`: return `Err(TypeError::MissingLabel(l1))`!\n"
        "   - **Row-tail cycle guard:** unifying `{ x: Int | r }` with `r` (or `{ x: Int, y: Bool | r }` with `{ y: Bool | r }`) MUST fail with `Err(TypeError::OccursCheck)`!\n"
        "4. Return the fully substituted (zonked) principal `Type` (the test harness checks exact α-equivalence modulo `Var(usize)` renaming and distinct-label reordering while preserving duplicate-label order!).\n"
        "Return ONLY Rust code (no `fn main`)."
    )
    harness = f'''
mod solution;
use solution::*;
use std::collections::HashMap;

// Canonicalize a Type/Row for alpha-equivalence checking:
// - Distinct labels in a row prefix are sorted alphabetically, while duplicate labels keep their exact relative order!
// - Type and Row Var IDs are renamed sequentially in deterministic left-to-right traversal order.
struct Canon {{
    tmap: HashMap<usize, usize>,
    rmap: HashMap<usize, usize>,
}}
impl Canon {{
    fn new() -> Self {{ Self {{ tmap: HashMap::new(), rmap: HashMap::new() }} }}
    fn c_type(&mut self, t: &Type) -> Type {{
        match t {{
            Type::Int => Type::Int,
            Type::Bool => Type::Bool,
            Type::Var(v) => {{
                let n = self.tmap.len();
                let id = *self.tmap.entry(*v).or_insert(n);
                Type::Var(id)
            }}
            Type::Fun(a, b) => Type::Fun(Box::new(self.c_type(a)), Box::new(self.c_type(b))),
            Type::Record(r) => Type::Record(Box::new(self.c_row(r))),
        }}
    }}
    fn c_row(&mut self, r: &Row) -> Row {{
        let mut fields: Vec<(String, Type)> = Vec::new();
        let mut cur = r;
        let tail = loop {{
            match cur {{
                Row::Empty => break Row::Empty,
                Row::Var(v) => {{
                    let n = self.rmap.len();
                    let id = *self.rmap.entry(*v).or_insert(n);
                    break Row::Var(id);
                }}
                Row::Extend {{ label, ty, rest }} => {{
                    fields.push((label.clone(), ty.clone()));
                    cur = rest;
                }}
            }}
        }};
        // Stable sort by label name ONLY -> preserves exact relative order of duplicate labels!
        fields.sort_by(|a, b| a.0.cmp(&b.0));
        let mut cfields: Vec<(String, Type)> = fields.into_iter().map(|(l, t)| (l, self.c_type(&t))).collect();
        let mut acc = tail;
        while let Some((label, ty)) = cfields.pop() {{
            acc = Row::Extend {{ label, ty, rest: Box::new(acc) }};
        }}
        acc
    }}
}}

fn alpha_eq(a: &Type, b: &Type) -> bool {{
    Canon::new().c_type(a) == Canon::new().c_type(b)
}}

fn var(s: &str) -> Box<Expr> {{ Box::new(Expr::Var(s.into())) }}
fn lam(x: &str, b: Box<Expr>) -> Box<Expr> {{ Box::new(Expr::Lam(x.into(), b)) }}
fn app(f: Box<Expr>, a: Box<Expr>) -> Box<Expr> {{ Box::new(Expr::App(f, a)) }}
fn let_e(x: &str, v: Box<Expr>, b: Box<Expr>) -> Box<Expr> {{ Box::new(Expr::Let(x.into(), v, b)) }}
fn ext(l: &str, v: Box<Expr>, r: Box<Expr>) -> Box<Expr> {{ Box::new(Expr::Extend(l.into(), v, r)) }}
fn sel(r: Box<Expr>, l: &str) -> Box<Expr> {{ Box::new(Expr::Select(r, l.into())) }}
fn res(r: Box<Expr>, l: &str) -> Box<Expr> {{ Box::new(Expr::Restrict(r, l.into())) }}
fn empty() -> Box<Expr> {{ Box::new(Expr::EmptyRec) }}

fn main() {{
    let mut passed = 0usize;
    let total = 8usize;
    let mut err = String::new();
    let mut check = |c: bool, name: &str| {{
        if c {{ passed += 1; }} else if err.is_empty() {{ err = name.to_string(); }}
    }};

    // 1. Let-polymorphic row accessor: let getX = \\r. r.x in rec a, b
    let e1 = let_e(
        "getX", lam("r", sel(var("r"), "x")),
        ext("a", app(var("getX"), ext("x", Box::new(Expr::Int(1)), ext("y", Box::new(Expr::Bool(true)), empty()))),
        ext("b", app(var("getX"), ext("x", Box::new(Expr::Bool(false)), ext("z", Box::new(Expr::Int(2)), empty()))),
        empty())),
    );
    let exp1 = Type::Record(Box::new(Row::Extend {{
        label: "a".into(), ty: Type::Int,
        rest: Box::new(Row::Extend {{ label: "b".into(), ty: Type::Bool, rest: Box::new(Row::Empty) }}),
    }}));
    check(matches!({fn_name}(&e1), Ok(ref t) if alpha_eq(t, &exp1)), "let_poly_row_select");

    // 2. Principal row-polymorphic function: \\r. extend z = r.x onto (r restrict y)
    let e2 = lam("r", ext("z", sel(var("r"), "x"), res(var("r"), "y")));
    let exp2 = Type::Fun(
        Box::new(Type::Record(Box::new(Row::Extend {{
            label: "x".into(), ty: Type::Var(0),
            rest: Box::new(Row::Extend {{ label: "y".into(), ty: Type::Var(1), rest: Box::new(Row::Var(0)) }}),
        }}))),
        Box::new(Type::Record(Box::new(Row::Extend {{
            label: "x".into(), ty: Type::Var(0),
            rest: Box::new(Row::Extend {{ label: "z".into(), ty: Type::Var(0), rest: Box::new(Row::Var(0)) }}),
        }}))),
    );
    check(matches!({fn_name}(&e2), Ok(ref t) if alpha_eq(t, &exp2)), "row_poly_select_and_restrict");

    // 3. Duplicate-label shadowing + Restrict reveals inner label of DIFFERENT type!
    let e3 = let_e(
        "r", ext("x", Box::new(Expr::Bool(true)), ext("x", Box::new(Expr::Int(42)), empty())),
        ext("outer", sel(var("r"), "x"), ext("inner", sel(res(var("r"), "x"), "x"), empty())),
    );
    let exp3 = Type::Record(Box::new(Row::Extend {{
        label: "inner".into(), ty: Type::Int,
        rest: Box::new(Row::Extend {{ label: "outer".into(), ty: Type::Bool, rest: Box::new(Row::Empty) }}),
    }}));
    check(matches!({fn_name}(&e3), Ok(ref t) if alpha_eq(t, &exp3)), "duplicate_label_shadowing_restrict");

    // 4. Higher-order row-polymorphic update function: setX true (x=1, y=2)
    let e4 = let_e(
        "setX", lam("v", lam("r", ext("x", var("v"), res(var("r"), "x")))),
        app(app(var("setX"), Box::new(Expr::Bool(true))), ext("x", Box::new(Expr::Int(1)), ext("y", Box::new(Expr::Int(2)), empty()))),
    );
    let exp4 = Type::Record(Box::new(Row::Extend {{
        label: "x".into(), ty: Type::Bool,
        rest: Box::new(Row::Extend {{ label: "y".into(), ty: Type::Int, rest: Box::new(Row::Empty) }}),
    }}));
    check(matches!({fn_name}(&e4), Ok(ref t) if alpha_eq(t, &exp4)), "poly_type_changing_field_update");

    // 5. Classic occurs check failure: \\x. x x -> Err(OccursCheck)
    let e5 = lam("x", app(var("x"), var("x")));
    check({fn_name}(&e5) == Err(TypeError::OccursCheck), "occurs_check_self_app");

    // 6. Row-tail occurs check failure: unifies r with extend(x: Int, r) -> Err(OccursCheck)!
    let e6 = lam("f", lam("r", let_e("_", app(var("f"), var("r")), app(var("f"), ext("x", Box::new(Expr::Int(1)), var("r"))))));
    check({fn_name}(&e6) == Err(TypeError::OccursCheck), "row_tail_occurs_check");

    // 7. Missing label in closed record -> Err(MissingLabel("z"))
    let e7 = sel(ext("x", Box::new(Expr::Int(1)), empty()), "z");
    check({fn_name}(&e7) == Err(TypeError::MissingLabel("z".into())), "missing_label_err");

    // 8. Non-record extend -> TypeMismatch, unbound var -> UnboundVar, & lambda param is monomorphic!
    let e8a = ext("a", Box::new(Expr::Int(1)), Box::new(Expr::Int(2)));
    let e8b = var("ghost");
    let e8c = lam("f", ext("a", app(var("f"), Box::new(Expr::Int(1))), ext("b", app(var("f"), Box::new(Expr::Bool(true))), empty())));
    check({fn_name}(&e8a) == Err(TypeError::TypeMismatch)
        && {fn_name}(&e8b) == Err(TypeError::UnboundVar("ghost".into()))
        && {fn_name}(&e8c) == Err(TypeError::TypeMismatch), "mismatch_unbound_mono_lam");

    println!("{{{{\\"ok\\":{{}},\\"passed\\":{{}},\\"total\\":{{}},\\"error\\":\\"{{}}\\"}}}}",
             passed == total, passed, total, err);
}}
'''
    return dict(kind="rust_exec", prompt=prompt, gold=fn_name, spec={"harness": harness, "total_tests": 8, "forbid_unsafe": True})


@_reg("extreme", "rust_lifetimes_arena", "cpp_rust_systems", "coding_exec", "rust")
def rust_lifetimes_arena(r, b, d):
    return _rust_pikevm_regex_case(cal=False) if b == 0 else _rust_row_hm_case(cal=False)


@_reg("extreme_cal", "cal_rust_lifetimes_arena", "cpp_rust_systems", "coding_exec", "rust")
def cal_rust_lifetimes_arena(r, b, d):
    return _rust_pikevm_regex_case(cal=True) if b == 0 else _rust_row_hm_case(cal=True)


# =====================================================================
# Rust Family 2: 4-File Raft-Lite Consensus Engine & Streaming Decoder
# =====================================================================

def _rust_repo_raft_case(cal=False):
    crate_tag = "cal_raft" if cal else "raft_lite"
    buggy_types = f'// {crate_tag} types module\n' + '''#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Follower,
    Candidate,
    Leader,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogEntry {
    pub term: u64,
    pub cmd: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Rpc {
    RequestVote {
        term: u64,
        candidate_id: usize,
        last_log_index: usize,
        last_log_term: u64,
    },
    RequestVoteReply {
        term: u64,
        vote_granted: bool,
    },
    AppendEntries {
        term: u64,
        leader_id: usize,
        prev_log_index: usize,
        prev_log_term: u64,
        entries: Vec<LogEntry>,
        leader_commit: usize,
    },
    AppendEntriesReply {
        term: u64,
        success: bool,
        match_index: usize,
    },
}

impl Rpc {
    pub fn term(&self) -> u64 {
        match *self {
            Rpc::RequestVote { term, .. }
            | Rpc::RequestVoteReply { term, .. }
            | Rpc::AppendEntries { term, .. }
            | Rpc::AppendEntriesReply { term, .. } => term,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Envelope {
    pub from: usize,
    pub to: usize,
    pub rpc: Rpc,
}
'''
    buggy_log = f'// {crate_tag} log module\n' + '''use crate::types::LogEntry;

/// 1-indexed Raft log (index 0 is a virtual sentinel with term 0).
#[derive(Debug, Clone)]
pub struct RaftLog {
    entries: Vec<LogEntry>,
}

impl RaftLog {
    pub fn new() -> Self {
        Self { entries: Vec::new() }
    }

    pub fn last_index(&self) -> usize {
        self.entries.len()
    }

    pub fn last_term(&self) -> u64 {
        self.entries.last().map_or(0, |e| e.term)
    }

    pub fn term_at(&self, index: usize) -> Option<u64> {
        if index == 0 {
            return Some(0);
        }
        self.entries.get(index - 1).map(|e| e.term)
    }

    pub fn entry_at(&self, index: usize) -> Option<&LogEntry> {
        if index == 0 {
            return None;
        }
        self.entries.get(index - 1)
    }

    pub fn append_local(&mut self, term: u64, cmd: i64) -> usize {
        self.entries.push(LogEntry { term, cmd });
        self.entries.len()
    }

    pub fn slice_from(&self, start_index: usize) -> Vec<LogEntry> {
        if start_index == 0 || start_index > self.entries.len() {
            return Vec::new();
        }
        self.entries[start_index - 1..].to_vec()
    }

    /// Raft Figure 2 AppendEntries log consistency check and entry replication.
    pub fn try_append(&mut self, prev_log_index: usize, prev_log_term: u64, new_entries: &[LogEntry]) -> bool {
        match self.term_at(prev_log_index) {
            Some(t) if t == prev_log_term => {}
            _ => return false,
        }
        self.entries.truncate(prev_log_index);
        self.entries.extend_from_slice(new_entries);
        true
    }
}
'''
    buggy_election = '''use crate::log::RaftLog;

/// Raft Figure 2 §5.4.1 Election Restriction: returns true iff candidate's log is at least as up-to-date as receiver's.
pub fn is_log_up_to_date(log: &RaftLog, cand_last_term: u64, cand_last_index: usize) -> bool {
    cand_last_term >= log.last_term() && cand_last_index >= log.last_index()
}

pub fn has_quorum(count: usize, total_nodes: usize) -> bool {
    count * 2 > total_nodes
}
''' if cal else '''use crate::log::RaftLog;

/// Raft Figure 2 §5.4.1 Election Restriction: returns true iff candidate's log is at least as up-to-date as receiver's.
pub fn is_log_up_to_date(log: &RaftLog, cand_last_term: u64, cand_last_index: usize) -> bool {
    let _ = cand_last_term;
    cand_last_index >= log.last_index()
}

pub fn has_quorum(count: usize, total_nodes: usize) -> bool {
    count * 2 > total_nodes
}
'''
    buggy_node = f'// {crate_tag} node module\n' + '''use std::collections::{HashMap, HashSet};
use crate::election::{has_quorum, is_log_up_to_date};
use crate::log::RaftLog;
use crate::types::{Envelope, Role, Rpc};

pub struct RaftNode {
    pub id: usize,
    pub peers: Vec<usize>,
    pub role: Role,
    pub current_term: u64,
    pub voted_for: Option<usize>,
    pub log: RaftLog,
    pub commit_index: usize,
    votes_received: HashSet<usize>,
    pub next_index: HashMap<usize, usize>,
    pub match_index: HashMap<usize, usize>,
}

impl RaftNode {
    pub fn new(id: usize, peers: Vec<usize>) -> Self {
        Self {
            id,
            peers,
            role: Role::Follower,
            current_term: 0,
            voted_for: None,
            log: RaftLog::new(),
            commit_index: 0,
            votes_received: HashSet::new(),
            next_index: HashMap::new(),
            match_index: HashMap::new(),
        }
    }

    pub fn total_nodes(&self) -> usize {
        self.peers.len() + 1
    }

    pub fn committed_cmds(&self) -> Vec<i64> {
        (1..=self.commit_index)
            .filter_map(|idx| self.log.entry_at(idx).map(|e| e.cmd))
            .collect()
    }

    /// Start an election: increment current_term, become Candidate, vote for self, broadcast RequestVote.
    pub fn start_election(&mut self) -> Vec<Envelope> {
        self.current_term += 1;
        self.role = Role::Candidate;
        self.voted_for = Some(self.id);
        self.votes_received.clear();
        self.votes_received.insert(self.id);

        let mut out = Vec::new();
        for &p in &self.peers {
            out.push(Envelope {
                from: self.id,
                to: p,
                rpc: Rpc::RequestVote {
                    term: self.current_term,
                    candidate_id: self.id,
                    last_log_index: self.log.last_index(),
                    last_log_term: self.log.last_term(),
                },
            });
        }
        out
    }

    /// Leader-only: append client command to local log and broadcast AppendEntries to all peers.
    pub fn propose(&mut self, cmd: i64) -> Result<(usize, Vec<Envelope>), ()> {
        if self.role != Role::Leader {
            return Err(());
        }
        let idx = self.log.append_local(self.current_term, cmd);
        let msgs = self.broadcast_append_entries();
        Ok((idx, msgs))
    }

    pub fn broadcast_append_entries(&self) -> Vec<Envelope> {
        if self.role != Role::Leader {
            return Vec::new();
        }
        let mut out = Vec::new();
        for &p in &self.peers {
            out.push(self.make_append_entries(p));
        }
        out
    }

    fn make_append_entries(&self, peer: usize) -> Envelope {
        let next = *self.next_index.get(&peer).unwrap_or(&(self.log.last_index() + 1));
        let prev_idx = next.saturating_sub(1);
        let prev_term = self.log.term_at(prev_idx).unwrap_or(0);
        let entries = self.log.slice_from(next);
        Envelope {
            from: self.id,
            to: peer,
            rpc: Rpc::AppendEntries {
                term: self.current_term,
                leader_id: self.id,
                prev_log_index: prev_idx,
                prev_log_term: prev_term,
                entries,
                leader_commit: self.commit_index,
            },
        }
    }

    fn become_leader(&mut self) -> Vec<Envelope> {
        self.role = Role::Leader;
        let next = self.log.last_index() + 1;
        for &p in &self.peers {
            self.next_index.insert(p, next);
            self.match_index.insert(p, 0);
        }
        self.broadcast_append_entries()
    }

    fn advance_commit_index(&mut self) {
        if self.role != Role::Leader {
            return;
        }
        let last = self.log.last_index();
        for n in (self.commit_index + 1)..=last {
            let mut count = 1usize; // self
            for &p in &self.peers {
                if *self.match_index.get(&p).unwrap_or(&0) >= n {
                    count += 1;
                }
            }
            if has_quorum(count, self.total_nodes()) {
                self.commit_index = n;
            }
        }
    }

    pub fn step(&mut self, env: Envelope) -> Vec<Envelope> {
        let msg_term = env.rpc.term();
        if msg_term > self.current_term {
            self.current_term = msg_term;
        }

        match env.rpc {
            Rpc::RequestVote { term, candidate_id, last_log_index, last_log_term } => {
                let mut grant = false;
                if term == self.current_term {
                    let can_vote = self.voted_for.is_none() || self.voted_for == Some(candidate_id);
                    if can_vote && is_log_up_to_date(&self.log, last_log_term, last_log_index) {
                        self.voted_for = Some(candidate_id);
                        grant = true;
                    }
                }
                vec![Envelope {
                    from: self.id,
                    to: env.from,
                    rpc: Rpc::RequestVoteReply { term: self.current_term, vote_granted: grant },
                }]
            }
            Rpc::RequestVoteReply { term, vote_granted } => {
                if self.role == Role::Candidate && term == self.current_term && vote_granted {
                    self.votes_received.insert(env.from);
                    if has_quorum(self.votes_received.len(), self.total_nodes()) {
                        return self.become_leader();
                    }
                }
                Vec::new()
            }
            Rpc::AppendEntries { term, leader_id: _, prev_log_index, prev_log_term, entries, leader_commit } => {
                if term < self.current_term {
                    return vec![Envelope {
                        from: self.id,
                        to: env.from,
                        rpc: Rpc::AppendEntriesReply { term: self.current_term, success: false, match_index: 0 },
                    }];
                }
                self.role = Role::Follower;
                let ok = self.log.try_append(prev_log_index, prev_log_term, &entries);
                let match_idx = if ok { prev_log_index + entries.len() } else { 0 };
                if ok && leader_commit > self.commit_index {
                    // Note: Raft Figure 2 rule 5: commitIndex = min(leaderCommit, index of last new entry)
                    let last_new = prev_log_index + entries.len();
                    let bound = last_new.min(self.log.last_index());
                    if leader_commit.min(bound) > self.commit_index {
                        self.commit_index = leader_commit.min(bound);
                    }
                }
                vec![Envelope {
                    from: self.id,
                    to: env.from,
                    rpc: Rpc::AppendEntriesReply { term: self.current_term, success: ok, match_index: match_idx },
                }]
            }
            Rpc::AppendEntriesReply { term, success, match_index } => {
                let _ = term;
                if self.role != Role::Leader {
                    return Vec::new();
                }
                if success {
                    self.match_index.insert(env.from, match_index);
                    self.next_index.insert(env.from, match_index + 1);
                    self.advance_commit_index();
                }
                Vec::new()
            }
        }
    }
}
'''
    vis_leader = 2 if cal else 0
    vis_cmd = 73 if cal else 42
    vis_peer = 0 if cal else 1
    vis_harness = f'''
mod types;
mod log;
mod election;
mod node;
use node::RaftNode;
use types::Role;

fn main() {{
    let mut passed = 0usize;
    let total = 2usize;
    let mut err = String::new();
    let mut check = |c: bool, n: &str| {{ if c {{ passed += 1; }} else if err.is_empty() {{ err = n.into(); }} }};

    // Basic 3-node election & single log replication without faults
    let mut nodes = vec![
        RaftNode::new(0, vec![1, 2]),
        RaftNode::new(1, vec![0, 2]),
        RaftNode::new(2, vec![0, 1]),
    ];
    let mut q = nodes[{vis_leader}].start_election();
    while let Some(m) = q.pop() {{
        let replies = nodes[m.to].step(m);
        q.extend(replies);
    }}
    check(nodes[{vis_leader}].role == Role::Leader && nodes[{vis_leader}].current_term == 1, "basic_election");

    let (_, msgs) = nodes[{vis_leader}].propose({vis_cmd}).unwrap();
    q.extend(msgs);
    while let Some(m) = q.pop() {{
        let replies = nodes[m.to].step(m);
        q.extend(replies);
    }}
    q.extend(nodes[{vis_leader}].broadcast_append_entries());
    while let Some(m) = q.pop() {{
        let replies = nodes[m.to].step(m);
        q.extend(replies);
    }}
    check(nodes[{vis_leader}].committed_cmds() == vec![{vis_cmd}] && nodes[{vis_peer}].committed_cmds() == vec![{vis_cmd}], "basic_replicate");

    println!("{{{{\\"ok\\":{{}},\\"passed\\":{{}},\\"total\\":{{}},\\"error\\":\\"{{}}\\"}}}}",
             passed == total, passed, total, err);
}}
'''
    t1_term = 5 if cal else 3
    t2_vterm = 3 if cal else 2
    t2_bad_term = 2 if cal else 1
    t2_bad_idx = 6 if cal else 5
    t2_good_term = 4 if cal else 3
    t3_term = 4 if cal else 2
    t3_c1, t3_c2 = (301, 302) if cal else (100, 200)
    t4_old_term, t4_new_term = (3, 6) if cal else (2, 4)
    t4_old_cmd, t4_new_cmd = (555, 666) if cal else (777, 888)
    t5_bad = (-10, -20, -30) if cal else (-1, -2, -3)
    t5_good = (111, 222) if cal else (10, 20)
    t6_c1, t6_c2 = (41, 42) if cal else (11, 22)
    t7_seed = "0xCAFEBABE13379001" if cal else "0xDEADBEEFCAFE1234"
    t7_init = 2 if cal else 0
    t7_failover = 4 if cal else 3
    t7_cmd_lo, t7_cmd_hi, t7_final_cmd = (10, 14, 205) if cal else (1, 5, 99)
    hid_harness = f'''
mod types;
mod log;
mod election;
mod node;
use node::RaftNode;
use types::{{Envelope, LogEntry, Role, Rpc}};
use std::collections::VecDeque;

fn deliver_all(nodes: &mut [RaftNode], q: &mut VecDeque<Envelope>, allowed: &[bool]) {{
    let mut steps = 0usize;
    while let Some(m) = q.pop_front() {{
        steps += 1;
        if steps > 5000 {{ break; }}
        if !allowed[m.from] || !allowed[m.to] {{ continue; }}
        let replies = nodes[m.to].step(m);
        for r in replies {{ q.push_back(r); }}
    }}
}}

fn main() {{
    let mut passed = 0usize;
    let total = 7usize;
    let mut err = String::new();
    let mut check = |c: bool, n: &str| {{ if c {{ passed += 1; }} else if err.is_empty() {{ err = n.into(); }} }};

    // 1. Term step-down: Leader seeing higher term MUST step down to Follower & clear voted_for!
    {{
        let mut n = RaftNode::new(0, vec![1, 2]);
        let _ = n.start_election(); // term 1, voted_for = Some(0)
        // Make leader
        let _ = n.step(Envelope {{ from: 1, to: 0, rpc: Rpc::RequestVoteReply {{ term: 1, vote_granted: true }} }});
        let was_leader = n.role == Role::Leader;
        // Receive RequestVote with higher term {t1_term} from node 2 -> MUST step down, reset voted_for, AND grant vote to 2!
        let replies = n.step(Envelope {{
            from: 2, to: 0,
            rpc: Rpc::RequestVote {{ term: {t1_term}, candidate_id: 2, last_log_index: 0, last_log_term: 0 }},
        }});
        let granted = matches!(replies.as_slice(), [Envelope {{ rpc: Rpc::RequestVoteReply {{ term: {t1_term}, vote_granted: true }}, .. }}]);
        check(was_leader && n.role == Role::Follower && n.current_term == {t1_term} && n.voted_for == Some(2) && granted, "higher_term_stepdown");
    }}

    // 2. Election restriction §5.4.1: shorter log with HIGHER last term beats longer log with LOWER last term!
    {{
        let mut voter = RaftNode::new(0, vec![1, 2]);
        voter.current_term = {t2_vterm};
        voter.log.append_local({t2_bad_term}, 10);
        voter.log.append_local({t2_vterm}, 20); // last = (term={t2_vterm}, idx=2)
        // Candidate 1 has longer log (idx={t2_bad_idx}) but older last_term={t2_bad_term} -> MUST REJECT!
        let r_bad = voter.step(Envelope {{
            from: 1, to: 0,
            rpc: Rpc::RequestVote {{ term: {t2_good_term}, candidate_id: 1, last_log_index: {t2_bad_idx}, last_log_term: {t2_bad_term} }},
        }});
        let rejected = matches!(r_bad.as_slice(), [Envelope {{ rpc: Rpc::RequestVoteReply {{ vote_granted: false, .. }}, .. }}]);
        // Candidate 2 has shorter log (idx=1) but HIGHER last_term={t2_good_term} -> MUST GRANT!
        let r_good = voter.step(Envelope {{
            from: 2, to: 0,
            rpc: Rpc::RequestVote {{ term: {t2_good_term + 1}, candidate_id: 2, last_log_index: 1, last_log_term: {t2_good_term} }},
        }});
        let granted = matches!(r_good.as_slice(), [Envelope {{ rpc: Rpc::RequestVoteReply {{ vote_granted: true, .. }}, .. }}]);
        check(rejected && granted, "election_log_term_precedence");
    }}

    // 3. Stale/reordered shorter AppendEntries MUST NOT truncate newer matching entries!
    {{
        let mut f = RaftNode::new(1, vec![0, 2]);
        f.current_term = {t3_term};
        // First receive entries [1:t={t3_term}={t3_c1}, 2:t={t3_term}={t3_c2}]
        let _ = f.step(Envelope {{
            from: 0, to: 1,
            rpc: Rpc::AppendEntries {{
                term: {t3_term}, leader_id: 0, prev_log_index: 0, prev_log_term: 0,
                entries: vec![LogEntry {{ term: {t3_term}, cmd: {t3_c1} }}, LogEntry {{ term: {t3_term}, cmd: {t3_c2} }}],
                leader_commit: 2,
            }},
        }});
        // Now delayed shorter AppendEntries [1:t={t3_term}={t3_c1}] arrives -> MUST keep index 2 intact!
        let _ = f.step(Envelope {{
            from: 0, to: 1,
            rpc: Rpc::AppendEntries {{
                term: {t3_term}, leader_id: 0, prev_log_index: 0, prev_log_term: 0,
                entries: vec![LogEntry {{ term: {t3_term}, cmd: {t3_c1} }}],
                leader_commit: 1,
            }},
        }});
        check(f.log.last_index() == 2 && f.log.entry_at(2).map(|e| e.cmd) == Some({t3_c2}) && f.commit_index == 2,
              "no_stale_truncation");
    }}

    // 4. Raft Figure-8 Safety Bug: Leader MUST NOT commit an entry from a PREVIOUS term directly!
    {{
        let mut leader = RaftNode::new(0, vec![1, 2, 3, 4]);
        leader.current_term = {t4_old_term};
        leader.log.append_local({t4_old_term}, {t4_old_cmd}); // index 1 has term {t4_old_term}
        // Now node 0 wins election in term {t4_new_term}
        leader.current_term = {t4_new_term - 1};
        let _ = leader.start_election(); // term {t4_new_term}
        let _ = leader.step(Envelope {{ from: 1, to: 0, rpc: Rpc::RequestVoteReply {{ term: {t4_new_term}, vote_granted: true }} }});
        let _ = leader.step(Envelope {{ from: 2, to: 0, rpc: Rpc::RequestVoteReply {{ term: {t4_new_term}, vote_granted: true }} }});
        let is_l = leader.role == Role::Leader;
        // Peers 1 and 2 acknowledge replicating index 1 (term {t4_old_term}) -> majority (3/5) have index 1,
        // BUT index 1 has term {t4_old_term} != current_term ({t4_new_term}) -> commit_index MUST STAY 0!
        let _ = leader.step(Envelope {{ from: 1, to: 0, rpc: Rpc::AppendEntriesReply {{ term: {t4_new_term}, success: true, match_index: 1 }} }});
        let _ = leader.step(Envelope {{ from: 2, to: 0, rpc: Rpc::AppendEntriesReply {{ term: {t4_new_term}, success: true, match_index: 1 }} }});
        let no_fig8_commit = leader.commit_index == 0;
        // Now propose a NEW entry in current_term {t4_new_term} (index 2) and get majority -> BOTH index 1 AND 2 commit!
        let _ = leader.propose({t4_new_cmd}).unwrap();
        let _ = leader.step(Envelope {{ from: 1, to: 0, rpc: Rpc::AppendEntriesReply {{ term: {t4_new_term}, success: true, match_index: 2 }} }});
        let _ = leader.step(Envelope {{ from: 2, to: 0, rpc: Rpc::AppendEntriesReply {{ term: {t4_new_term}, success: true, match_index: 2 }} }});
        check(is_l && no_fig8_commit && leader.commit_index == 2 && leader.committed_cmds() == vec![{t4_old_cmd}, {t4_new_cmd}],
              "figure8_commit_rule");
    }}

    // 5. Log divergence repair after partition heal (leader decrements next_index & overwrites conflicting follower tail!)
    {{
        let mut nodes: Vec<RaftNode> = (0..5).map(|i| RaftNode::new(i, (0..5).filter(|&p| p != i).collect())).collect();
        // Partition: {{0, 1}} isolated from {{2, 3, 4}}
        // Node 0 had uncommitted divergent entries in term 1
        nodes[0].current_term = 1;
        nodes[0].log.append_local(1, {t5_bad[0]});
        nodes[0].log.append_local(1, {t5_bad[1]});
        nodes[0].log.append_local(1, {t5_bad[2]});

        // Majority {{2, 3, 4}} elects node 2 in term 2 and commits [{t5_good[0]}, {t5_good[1]}]
        nodes[2].current_term = 1;
        let maj = [false, false, true, true, true];
        let mut q: VecDeque<Envelope> = nodes[2].start_election().into();
        deliver_all(&mut nodes, &mut q, &maj);
        let (_, m1) = nodes[2].propose({t5_good[0]}).unwrap(); q.extend(m1);
        deliver_all(&mut nodes, &mut q, &maj);
        let (_, m2) = nodes[2].propose({t5_good[1]}).unwrap(); q.extend(m2);
        deliver_all(&mut nodes, &mut q, &maj);

        // Heal partition! Broadcast heartbeats from leader 2 -> node 0 MUST overwrite divergent tail with [{t5_good[0]}, {t5_good[1]}]!
        let all = [true; 5];
        for _ in 0..8 {{
            q.extend(nodes[2].broadcast_append_entries());
            deliver_all(&mut nodes, &mut q, &all);
        }}
        let ok = nodes.iter().all(|n| n.committed_cmds() == vec![{t5_good[0]}, {t5_good[1]}] && n.log.last_index() == 2);
        check(ok, "divergent_follower_catchup");
    }}

    // 6. Stale AppendEntriesReply from older term & out-of-order lower match_index ignored!
    {{
        let mut leader = RaftNode::new(0, vec![1, 2]);
        let _ = leader.start_election(); // term 1
        let _ = leader.step(Envelope {{ from: 1, to: 0, rpc: Rpc::RequestVoteReply {{ term: 1, vote_granted: true }} }});
        let _ = leader.propose({t6_c1}).unwrap();
        let _ = leader.propose({t6_c2}).unwrap();
        let _ = leader.step(Envelope {{ from: 1, to: 0, rpc: Rpc::AppendEntriesReply {{ term: 1, success: true, match_index: 2 }} }});
        // Delayed older reply with match_index=1 must NOT regress match_index[1] or next_index[1]!
        let _ = leader.step(Envelope {{ from: 1, to: 0, rpc: Rpc::AppendEntriesReply {{ term: 1, success: true, match_index: 1 }} }});
        // Stale failure from term 0 must NOT decrement next_index!
        let _ = leader.step(Envelope {{ from: 1, to: 0, rpc: Rpc::AppendEntriesReply {{ term: 0, success: false, match_index: 0 }} }});
        check(*leader.match_index.get(&1).unwrap_or(&0) == 2 && *leader.next_index.get(&1).unwrap_or(&0) == 3,
              "monotonic_match_and_stale_reply_guard");
    }}

    // 7. 5-Node Deterministic Chaos Simulation (message drops, duplicates, reordering, leader failover & heal!)
    {{
        let mut nodes: Vec<RaftNode> = (0..5).map(|i| RaftNode::new(i, (0..5).filter(|&p| p != i).collect())).collect();
        let mut rng: u64 = {t7_seed};
        let mut nxt = || -> u64 {{ rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27; rng.wrapping_mul(2685821657736338717) }};
        let mut net: Vec<Envelope> = Vec::new();
        let mut safety_ok = true;

        // Round 1: node {t7_init} elected, proposes {t7_cmd_lo}..={t7_cmd_hi} under drops/dups/reorders
        net.extend(nodes[{t7_init}].start_election());
        for round in 0..80 {{
            if round == 20 {{
                if let Some(l) = nodes.iter_mut().find(|n| n.role == Role::Leader) {{
                    for cmd in {t7_cmd_lo}..={t7_cmd_hi} {{
                        if let Ok((_, ms)) = l.propose(cmd) {{ net.extend(ms); }}
                    }}
                }}
            }}
            if round == 45 {{
                // Trigger new leader election on node {t7_failover}!
                net.extend(nodes[{t7_failover}].start_election());
            }}
            if round == 60 {{
                if let Some(l) = nodes.iter_mut().find(|n| n.role == Role::Leader) {{
                    if let Ok((_, ms)) = l.propose({t7_final_cmd}) {{ net.extend(ms); }}
                }}
            }}
            if round % 8 == 0 {{
                for i in 0..5 {{
                    if nodes[i].role == Role::Leader {{
                        net.extend(nodes[i].broadcast_append_entries());
                    }}
                }}
            }}
            // Deliver random subset with duplicates & reordering (drop 15%, dup 20%)
            let n_del = net.len().min(12);
            for _ in 0..n_del {{
                if net.is_empty() {{ break; }}
                let idx = (nxt() as usize) % net.len();
                let env = net.swap_remove(idx);
                let r = nxt() % 100;
                if r < 15 {{ continue; }} // drop!
                if r < 35 {{ net.push(env.clone()); }} // duplicate!
                let replies = nodes[env.to].step(env);
                net.extend(replies);
            }}
            // Check Election Safety: at most ONE leader per term!
            for a in 0..5 {{
                for b in (a + 1)..5 {{
                    if nodes[a].role == Role::Leader && nodes[b].role == Role::Leader
                        && nodes[a].current_term == nodes[b].current_term {{
                        safety_ok = false;
                    }}
                }}
            }}
            // Check State Machine Safety: every pair of committed prefixes is prefix-consistent!
            for a in 0..5 {{
                let ca = nodes[a].committed_cmds();
                for b in (a + 1)..5 {{
                    let cb = nodes[b].committed_cmds();
                    let m = ca.len().min(cb.len());
                    if ca[..m] != cb[..m] {{ safety_ok = false; }}
                }}
            }}
        }}
        // Final quiet flush so all nodes converge
        let mut q: VecDeque<Envelope> = net.into();
        let all = [true; 5];
        for _ in 0..6 {{
            for i in 0..5 {{
                if nodes[i].role == Role::Leader {{
                    q.extend(nodes[i].broadcast_append_entries());
                }}
            }}
            deliver_all(&mut nodes, &mut q, &all);
        }}
        let max_c = nodes.iter().map(|n| n.committed_cmds()).max_by_key(|v| v.len()).unwrap_or_default();
        let converged = !max_c.is_empty() && nodes.iter().all(|n| n.committed_cmds() == max_c);
        check(safety_ok && converged, "chaos_5node_safety_and_convergence");
    }}

    println!("{{{{\\"ok\\":{{}},\\"passed\\":{{}},\\"total\\":{{}},\\"error\\":\\"{{}}\\"}}}}",
             passed == total, passed, total, err);
}}
'''
    prompt = (
        f"You are auditing and debugging a **4-file safe Rust Raft-Lite Consensus Engine** (`types.rs`, `log.rs`, `election.rs`, `node.rs`; crate `{crate_tag}`) "
        "compiled with `rustc --edition 2021 -O -D warnings` and `#![forbid(unsafe_code)]`.\n"
        "Use `list_files`, `read_file`, `write_file`, and `run_check` to inspect ALL 4 files.\n"
        "Note: `run_check` runs only a happy-path 3-node smoke test; hidden tests run a 5-node fault-injecting network simulator with partitions, "
        "leader failovers, message drops, duplicates, and reordering, verifying full Raft Figure 2 safety and liveness invariants.\n"
        "Audit all 4 files against the Raft specification and fix all safety and liveness bugs cleanly before calling `submit`."
    )
    return dict(
        kind="agent_repo", prompt=prompt, gold=None,
        spec={
            "lang": "rust",
            "solution_file": "node.rs",
            "files": {
                "types.rs": buggy_types,
                "log.rs": buggy_log,
                "election.rs": buggy_election,
                "node.rs": buggy_node,
            },
            "editable": ["types.rs", "log.rs", "election.rs", "node.rs"],
            "visible_harness": vis_harness,
            "hidden_harness": hid_harness,
            "visible_tests": 2,
            "total_tests": 7,
            "forbid_unsafe": True,
            "max_agent_turns": 8,
        },
    )


def _rust_repo_decoder_case(cal=False):
    magic_hi = "0xCA" if cal else "0xAB"
    magic_lo = "0xFE" if cal else "0xCD"
    buggy_dec = f'''#[derive(Debug, PartialEq, Eq)]
pub enum DecodeError {{
    BadMagic,
    BadChecksum,
    FrameTooLarge,
}}

#[derive(Debug, PartialEq, Eq)]
pub struct Packet {{
    pub kind: u8,
    pub payload: Vec<u8>,
}}

/// Streaming frame format:
/// [magic_hi={magic_hi}, magic_lo={magic_lo}, kind: u8, len_hi: u8, len_lo: u8, payload[len], xor_crc: u8]
/// where `xor_crc` is XOR of `[kind, len_hi, len_lo, payload...]` and `len <= max_payload`.
pub struct StreamDecoder {{
    buf: Vec<u8>,
    max_payload: usize,
}}

impl StreamDecoder {{
    pub fn new(max_payload: usize) -> Self {{
        Self {{ buf: Vec::new(), max_payload }}
    }}

    pub fn push(&mut self, chunk: &[u8]) {{
        self.buf.extend_from_slice(chunk);
    }}

    pub fn pending_bytes(&self) -> usize {{
        self.buf.len()
    }}

    pub fn next_packet(&mut self) -> Result<Option<Packet>, DecodeError> {{
        if self.buf.len() < 6 {{
            return Ok(None);
        }}
        if self.buf[0] != {magic_hi} || self.buf[1] != {magic_lo} {{
            return Err(DecodeError::BadMagic);
        }}
        let kind = self.buf[2];
        let len = ((self.buf[3] as usize) << 8) | (self.buf[4] as usize);
        if len > self.max_payload {{
            return Err(DecodeError::FrameTooLarge);
        }}
        if self.buf.len() < 5 + len {{
            return Ok(None);
        }}
        let payload = self.buf[5..5 + len].to_vec();
        let crc = self.buf[5 + len];
        let mut calc = kind ^ self.buf[3] ^ self.buf[4];
        for &b in &payload {{
            calc ^= b;
        }}
        self.buf.drain(..5 + len);
        if calc != crc {{
            return Err(DecodeError::BadChecksum);
        }}
        Ok(Some(Packet {{ kind, payload }}))
    }}
}}
'''
    vis_harness = f'''
mod decoder;
use decoder::{{Packet, StreamDecoder}};

fn encode(kind: u8, payload: &[u8]) -> Vec<u8> {{
    let mut out = vec![{magic_hi}, {magic_lo}, kind, (payload.len() >> 8) as u8, (payload.len() & 0xFF) as u8];
    out.extend_from_slice(payload);
    let mut crc = kind ^ out[3] ^ out[4];
    for &b in payload {{ crc ^= b; }}
    out.push(crc);
    out
}}

fn main() {{
    let mut passed = 0usize;
    let total = 2usize;
    let mut err = String::new();
    let mut check = |c: bool, n: &str| {{ if c {{ passed += 1; }} else if err.is_empty() {{ err = n.into(); }} }};

    let mut d = StreamDecoder::new(64);
    let mut wire = encode(1, b"hi");
    wire.extend_from_slice(&encode(2, b"world"));
    d.push(&wire);
    let p1 = d.next_packet();
    let p2 = d.next_packet();
    check(p1 == Ok(Some(Packet {{ kind: 1, payload: b"hi".to_vec() }}))
        && p2 == Ok(Some(Packet {{ kind: 2, payload: b"world".to_vec() }}))
        && d.pending_bytes() == 0, "basic_two_frames");
    let mut d2 = StreamDecoder::new(64);
    d2.push(&encode(3, b"x")[..3]);
    check(d2.next_packet() == Ok(None), "basic_partial");

    println!("{{{{\\"ok\\":{{}},\\"passed\\":{{}},\\"total\\":{{}},\\"error\\":\\"{{}}\\"}}}}",
             passed == total, passed, total, err);
}}
'''
    hid_harness = f'''
mod decoder;
use decoder::{{DecodeError, Packet, StreamDecoder}};

fn encode(kind: u8, payload: &[u8]) -> Vec<u8> {{
    let mut out = vec![{magic_hi}, {magic_lo}, kind, (payload.len() >> 8) as u8, (payload.len() & 0xFF) as u8];
    out.extend_from_slice(payload);
    let mut crc = kind ^ out[3] ^ out[4];
    for &b in payload {{ crc ^= b; }}
    out.push(crc);
    out
}}

fn main() {{
    let mut passed = 0usize;
    let total = 6usize;
    let mut err = String::new();
    let mut check = |c: bool, n: &str| {{ if c {{ passed += 1; }} else if err.is_empty() {{ err = n.into(); }} }};

    let mut d = StreamDecoder::new(128);
    let mut wire = encode(7, b"");
    wire.extend_from_slice(&encode(8, b"alpha"));
    wire.extend_from_slice(&encode(9, &[0, 255, 128, 1]));
    let mut got = Vec::new();
    for &b in &wire {{
        d.push(&[b]);
        while let Some(pkt) = d.next_packet().unwrap() {{
            got.push(pkt);
        }}
    }}
    check(got.len() == 3 && got[0].payload.is_empty() && got[1].payload == b"alpha"
        && got[2].payload == vec![0, 255, 128, 1] && d.pending_bytes() == 0, "byte_by_byte");

    let mut d2 = StreamDecoder::new(64);
    d2.push(&[{magic_hi}, 0x99]);
    check(d2.next_packet() == Err(DecodeError::BadMagic), "early_bad_magic_2b");

    let mut d3 = StreamDecoder::new(8);
    d3.push(&[{magic_hi}, {magic_lo}, 1, 0, 9]);
    check(d3.next_packet() == Err(DecodeError::FrameTooLarge), "early_too_large_5b");

    let mut d4 = StreamDecoder::new(64);
    let mut bad = encode(1, b"abc");
    *bad.last_mut().unwrap() ^= 0xFF;
    bad.extend_from_slice(&encode(2, b"ok"));
    d4.push(&bad);
    let r_bad = d4.next_packet();
    let r_next = d4.next_packet();
    check(r_bad == Err(DecodeError::BadChecksum)
        && r_next == Ok(Some(Packet {{ kind: 2, payload: b"ok".to_vec() }}))
        && d4.pending_bytes() == 0, "bad_crc_recovery");

    let mut d5 = StreamDecoder::new(64);
    d5.push(&[{magic_hi}]);
    check(d5.next_packet() == Ok(None), "one_byte_partial");

    let mut d6 = StreamDecoder::new(10);
    d6.push(&encode(5, &[42u8; 10]));
    check(d6.next_packet() == Ok(Some(Packet {{ kind: 5, payload: vec![42u8; 10] }})), "exact_max_payload");

    println!("{{{{\\"ok\\":{{}},\\"passed\\":{{}},\\"total\\":{{}},\\"error\\":\\"{{}}\\"}}}}",
             passed == total, passed, total, err);
}}
'''
    prompt = (
        f"You are auditing and debugging a safe Rust streaming binary protocol decoder (`decoder.rs`, magic `[{magic_hi}, {magic_lo}]`) "
        "compiled with `rustc --edition 2021 -O -D warnings` and `#![forbid(unsafe_code)]`.\n"
        "Contract: Validate headers eagerly as soon as enough bytes exist (`BadMagic` once 2 bytes arrive, `FrameTooLarge` once 5-byte header arrives), "
        "wait cleanly for incomplete frames without panicking, and always drain complete frames (including corrupted-CRC frames) cleanly so subsequent frames parse.\n"
        "Note: `run_check` runs only a basic smoke check — audit all streaming boundary & error-recovery cases before calling `submit`."
    )
    return dict(
        kind="agent_repo", prompt=prompt, gold=None,
        spec={
            "lang": "rust",
            "solution_file": "decoder.rs",
            "files": {"decoder.rs": buggy_dec},
            "editable": ["decoder.rs"],
            "visible_harness": vis_harness,
            "hidden_harness": hid_harness,
            "visible_tests": 2,
            "total_tests": 6,
            "forbid_unsafe": True,
            "max_agent_turns": 5,
        },
    )


@_reg("extreme", "rust_repo_debug", "cpp_rust_systems", "coding_exec", "rust")
def rust_repo_debug(r, b, d):
    return _rust_repo_raft_case(cal=False) if b == 0 else _rust_repo_decoder_case(cal=False)


@_reg("extreme_cal", "cal_rust_repo_debug", "cpp_rust_systems", "coding_exec", "rust")
def cal_rust_repo_debug(r, b, d):
    return _rust_repo_raft_case(cal=True) if b == 0 else _rust_repo_decoder_case(cal=True)
