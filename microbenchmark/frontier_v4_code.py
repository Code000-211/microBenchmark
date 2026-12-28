"""v4.0 Frontier Polyglot Systems & Compilers Suite (Artificial Analysis Pillar 2a).

6 polyglot FrontierCode families in `extreme` + 6 disjoint families in `extreme_cal` (12 families, 24 tasks):
1. `fc_mvcc_btree`     / `cal_fc_mvcc_btree`     (C++20 `agent_repo`: MVCC + SSI write-skew + GC)
2. `fc_ssa_compiler`   / `cal_fc_ssa_compiler`   (Rust `agent_repo`: CFG dominators + constant prop + DCE)
3. `fc_raft_consensus` / `cal_fc_raft_consensus` (Go `agent_repo`: deterministic Raft Figure-8 commit + partition safety)
4. `fc_ts_typechecker` / `cal_fc_ts_typechecker` (TypeScript `ts_exec`: structural subtyping, variance & union/intersection)
5. `fc_sql_mvcc_window`/ `cal_fc_sql_mvcc_window`(SQLite `sql_exec`: FIFO tax-lot matching & recursive graph condensation)
6. `fc_py_jit_vm`      / `cal_fc_py_jit_vm`      (Python `code_exec`: closure/upvalue VM with exception unwinding & GC)
"""
from .cases import BANK

DEFAULT_CAP = 131072


def _reg(split, domain, route, category, language):
    def wrap(fn):
        def tagged(r, b, d):
            case = fn(r, b, d)
            case.setdefault("category", category)
            case["tier"] = "core"
            case["cap"] = DEFAULT_CAP
            case["language"] = language
            return case
        BANK[split][fn.__name__] = (domain, route, tagged)
        return tagged
    return wrap


# =====================================================================
# 1. C++20 MVCC + Serializable Snapshot Isolation (SSI) KV Store
# =====================================================================

_MVCC_STARTER = r'''#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

struct Version {
    uint64_t commit_ts;
    bool deleted;
    int64_t value;
};

struct TxnState {
    uint64_t id;
    uint64_t start_ts;
    bool active = true;
    std::set<std::string> read_keys;
    std::map<std::string, std::optional<int64_t>> write_buf; // nullopt = delete
};

class MvccStore {
    uint64_t next_ts_ = 1;
    uint64_t next_tx_ = 1;
    std::unordered_map<std::string, std::vector<Version>> store_;
    std::unordered_map<uint64_t, TxnState> txns_;

public:
    uint64_t begin() {
        uint64_t id = next_tx_++;
        txns_[id] = TxnState{id, next_ts_, true, {}, {}};
        return id;
    }

    std::optional<int64_t> get(uint64_t tx_id, const std::string& key) {
        auto& tx = txns_.at(tx_id);
        tx.read_keys.insert(key);
        auto wit = tx.write_buf.find(key);
        if (wit != tx.write_buf.end()) return wit->second;
        auto it = store_.find(key);
        if (it == store_.end() || it->second.empty()) return std::nullopt;
        // Return committed value
        const auto& v = it->second.back();
        return v.deleted ? std::nullopt : std::optional<int64_t>(v.value);
    }

    void put(uint64_t tx_id, const std::string& key, int64_t val) {
        txns_.at(tx_id).write_buf[key] = val;
    }

    void del(uint64_t tx_id, const std::string& key) {
        txns_.at(tx_id).write_buf[key] = std::nullopt;
    }

    // Return sorted (key, value) pairs for all visible keys with lo <= key <= hi
    // (including read-your-own-writes and excluding deletes), recording [lo, hi] for SSI phantom checks.
    std::vector<std::pair<std::string, int64_t>> scan(uint64_t tx_id, const std::string& lo, const std::string& hi) {
        (void)tx_id; (void)lo; (void)hi;
        return {};
    }

    // SQL-standard savepoints: savepoint(tx, name) pushes/overwrites a savepoint;
    // rollback_to(tx, name) restores write_buf to that savepoint and drops inner savepoints (keeping `name`).
    void savepoint(uint64_t tx_id, const std::string& name) {
        (void)tx_id; (void)name;
    }

    bool rollback_to(uint64_t tx_id, const std::string& name) {
        (void)tx_id; (void)name;
        return false;
    }

    void abort(uint64_t tx_id) {
        auto it = txns_.find(tx_id);
        if (it != txns_.end()) it->second.active = false;
    }

    bool commit(uint64_t tx_id) {
        auto& tx = txns_.at(tx_id);
        if (!tx.active) return false;
        uint64_t cts = ++next_ts_;
        for (const auto& [k, v] : tx.write_buf) {
            store_[k].push_back(Version{cts, !v.has_value(), v.value_or(0)});
        }
        tx.active = false;
        return true;
    }

    size_t gc() {
        size_t removed = 0;
        for (auto& [k, vers] : store_) {
            if (vers.size() > 1) {
                removed += vers.size() - 1;
                Version last = vers.back();
                vers.clear();
                vers.push_back(last);
            }
        }
        return removed;
    }
};
'''

_MVCC_VISIBLE = r'''#include <iostream>
#include "mvcc.hpp"
int main() {
    int passed = 0, total = 3;
    // 1. Snapshot isolation: t1 must not see t2's later commit
    {
        MvccStore db;
        auto t0 = db.begin(); db.put(t0, "a", 10); db.commit(t0);
        auto t1 = db.begin();
        auto t2 = db.begin(); db.put(t2, "a", 20); db.commit(t2);
        auto v = db.get(t1, "a");
        if (v.has_value() && *v == 10) passed++;
        db.abort(t1);
    }
    // 2. Write-write conflict (first-committer-wins)
    {
        MvccStore db;
        auto t0 = db.begin(); db.put(t0, "x", 1); db.commit(t0);
        auto t1 = db.begin(); auto t2 = db.begin();
        db.put(t1, "x", 2); db.put(t2, "x", 3);
        bool c1 = db.commit(t1);
        bool c2 = db.commit(t2);
        if (c1 && !c2) passed++;
    }
    // 3. Write-skew prevention (SSI): t1 reads a writes b, t2 reads b writes a
    {
        MvccStore db;
        auto t0 = db.begin(); db.put(t0, "a", 1); db.put(t0, "b", 1); db.commit(t0);
        auto t1 = db.begin(); auto t2 = db.begin();
        auto a1 = db.get(t1, "a"); auto b2 = db.get(t2, "b");
        db.put(t1, "b", (*a1) - 1);
        db.put(t2, "a", (*b2) - 1);
        bool c1 = db.commit(t1);
        bool c2 = db.commit(t2);
        if (c1 && !c2) passed++;
    }
    std::cout << "{\"ok\":" << (passed == total ? "true" : "false")
              << ",\"passed\":" << passed << ",\"total\":" << total << "}\n";
    return 0;
}
'''


def _mvcc_hidden(seed: int, require_del: bool) -> str:
    return rf'''#include <iostream>
#include <cstdint>
#include <random>
#include "mvcc.hpp"
int main() {{
    int passed = 0, total = 8;
    // 1. Snapshot visibility across multiple overwrites & deletes
    {{
        MvccStore db;
        auto t0 = db.begin(); db.put(t0, "k", 100); db.commit(t0);
        auto s1 = db.begin();
        auto t1 = db.begin(); db.put(t1, "k", 200); db.commit(t1);
        auto s2 = db.begin();
        auto t2 = db.begin(); db.del(t2, "k"); db.commit(t2);
        auto s3 = db.begin();
        bool ok = (db.get(s1, "k") == std::optional<int64_t>(100))
               && (db.get(s2, "k") == std::optional<int64_t>(200))
               && (!db.get(s3, "k").has_value());
        db.abort(s1); db.abort(s2); db.abort(s3);
        if (ok) passed++;
    }}
    // 2. Read-your-own-writes + delete-then-read
    {{
        MvccStore db;
        auto t0 = db.begin(); db.put(t0, "k", 5); db.commit(t0);
        auto t1 = db.begin();
        db.put(t1, "k", 9);
        bool ok = (db.get(t1, "k") == std::optional<int64_t>(9));
        db.del(t1, "k");
        ok = ok && !db.get(t1, "k").has_value();
        db.commit(t1);
        auto t2 = db.begin();
        ok = ok && !db.get(t2, "k").has_value();
        db.abort(t2);
        if (ok) passed++;
    }}
    // 3. First-committer-wins on write-write (including delete vs put)
    {{
        MvccStore db;
        auto t0 = db.begin(); db.put(t0, "z", 42); db.commit(t0);
        auto t1 = db.begin(); auto t2 = db.begin();
        db.del(t1, "z"); db.put(t2, "z", 99);
        bool c1 = db.commit(t1);
        bool c2 = db.commit(t2);
        auto t3 = db.begin();
        bool ok = c1 && !c2 && !db.get(t3, "z").has_value();
        db.abort(t3);
        if (ok) passed++;
    }}
    // 4. Write-skew prevention (account invariant a + b >= 1)
    {{
        MvccStore db;
        auto t0 = db.begin(); db.put(t0, "a", 1); db.put(t0, "b", 1); db.commit(t0);
        auto t1 = db.begin(); auto t2 = db.begin();
        auto a1 = db.get(t1, "a"); auto b1 = db.get(t1, "b");
        auto a2 = db.get(t2, "a"); auto b2 = db.get(t2, "b");
        if (*a1 + *b1 >= 2) db.put(t1, "a", 0);
        if (*a2 + *b2 >= 2) db.put(t2, "b", 0);
        bool c1 = db.commit(t1);
        bool c2 = db.commit(t2);
        auto t3 = db.begin();
        int64_t sum = db.get(t3, "a").value_or(0) + db.get(t3, "b").value_or(0);
        db.abort(t3);
        if (c1 && !c2 && sum >= 1) passed++;
    }}
    // 5. Read-only transactions NEVER fail commit even when read keys are concurrently updated
    {{
        MvccStore db;
        auto t0 = db.begin(); db.put(t0, "r", 7); db.commit(t0);
        auto ro = db.begin();
        auto v = db.get(ro, "r");
        auto w = db.begin(); db.put(w, "r", 8); db.commit(w);
        if (v == std::optional<int64_t>(7) && db.commit(ro)) passed++;
    }}
    // 6. GC safety: must preserve versions visible to active snapshots, and reclaim obsolete ones once closed
    {{
        MvccStore db;
        auto t0 = db.begin(); db.put(t0, "g", 1); db.commit(t0);
        auto snap = db.begin();
        for (int i = 2; i <= 6; ++i) {{
            auto tw = db.begin(); db.put(tw, "g", i); db.commit(tw);
        }}
        db.gc();
        auto v_during = db.get(snap, "g");
        db.abort(snap);
        size_t reclaimed = db.gc();
        auto t_end = db.begin();
        auto v_end = db.get(t_end, "g");
        db.abort(t_end);
        bool ok = (v_during == std::optional<int64_t>(1))
               && (v_end == std::optional<int64_t>(6))
               && (reclaimed >= 1);
        if (ok) passed++;
    }}
    // 7. Nested savepoints & rollback_to (SQL standard: keeps target savepoint, discards inner ones)
    {{
        MvccStore db;
        auto t0 = db.begin(); db.put(t0, "a", 1); db.commit(t0);
        auto t1 = db.begin();
        db.put(t1, "a", 2);
        db.savepoint(t1, "sp1");
        db.put(t1, "a", 3);
        db.put(t1, "b", 10);
        db.savepoint(t1, "sp2");
        db.del(t1, "a");
        db.put(t1, "c", 99);
        bool r1 = db.rollback_to(t1, "sp1");
        bool r2 = db.rollback_to(t1, "sp2"); // sp2 must have been discarded!
        bool r3 = db.rollback_to(t1, "sp1"); // sp1 must still exist!
        bool ok = r1 && !r2 && r3
               && db.get(t1, "a") == std::optional<int64_t>(2)
               && !db.get(t1, "b").has_value()
               && !db.get(t1, "c").has_value()
               && db.commit(t1);
        auto t2 = db.begin();
        ok = ok && db.get(t2, "a") == std::optional<int64_t>(2) && !db.get(t2, "b").has_value();
        db.abort(t2);
        if (ok) passed++;
    }}
    // 8. Range-scan visibility + SSI phantom write-skew prevention (true 2-cycle: t1 --rw--> t2 --rw--> t1)
    {{
        MvccStore db;
        auto t0 = db.begin(); db.put(t0, "k1", 1); db.put(t0, "k3", 3); db.commit(t0);
        auto t1 = db.begin(); auto t2 = db.begin();
        auto s1 = db.scan(t1, "k1", "k4");
        auto s2 = db.scan(t2, "p1", "p4");
        db.put(t2, "k2", 2); // phantom insert into t1's scanned range [k1, k4] -> t1 --rw--> t2
        bool c2 = db.commit(t2);
        db.put(t1, "p2", 4); // phantom insert into t2's scanned range [p1, p4] -> t2 --rw--> t1
        bool c1 = db.commit(t1); // MUST abort due to phantom write-skew cycle!
        bool ok = (s1.size() == 2 && s1[0].first == "k1" && s1[1].first == "k3")
               && s2.empty() && c2 && !c1;
        if (ok) passed++;
    }}
    std::cout << "{{\"ok\":" << (passed == total ? "true" : "false")
              << ",\"passed\":" << passed << ",\"total\":" << total << "}}\n";
    return 0;
}}
'''


def _make_mvcc_case(r, b, cal=False):
    tag = ("cal-" if cal else "") + ("ssi-gc" if b == 0 else "delete-reinsert-ssi")
    prompt = (
        f"FrontierCode C++20 [{tag}] — Transactional MVCC + Serializable Snapshot Isolation (SSI) Store (`mvcc.hpp`):\n"
        "The starter `MvccStore` in `mvcc.hpp` violates serializability, snapshot isolation, and version garbage-collection safety.\n"
        "Diagnose all defects and upgrade `mvcc.hpp` to enforce strict Serializable Snapshot Isolation (SSI) with read-your-own-writes, "
        "first-committer-wins, write-skew prevention (while allowing read-only transactions to commit without false aborts), "
        "and snapshot-safe garbage collection (`gc()` returning the count of reclaimed obsolete versions), "
        "PLUS range scans (`scan(tx, lo, hi)` with SSI phantom detection) and SQL-standard nested savepoints (`savepoint` / `rollback_to`).\n\n"
        "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` once all checks and edge cases pass."
    )
    spec = {
        "lang": "cpp",
        "solution_file": "mvcc.hpp",
        "files": {"mvcc.hpp": ("// [cal]\n" if cal else "") + _MVCC_STARTER},
        "editable": ["mvcc.hpp"],
        "visible_harness": _MVCC_VISIBLE.replace('"a"', '"ca"' if cal else '"a"'),
        "hidden_harness": _mvcc_hidden((142 if cal else 42) + b, bool(b) ^ cal).replace('"k"', '"ck"' if cal else '"k"'),
        "visible_tests": 3,
        "total_tests": 8,
        "max_agent_turns": 6,
    }
    return dict(kind="agent_repo", prompt=prompt, gold=None, spec=spec)


@_reg("extreme", "fc_mvcc_btree", "cpp_systems", "coding_exec", "cpp")
def fc_mvcc_btree(r, b, d):
    return _make_mvcc_case(r, b, cal=False)


@_reg("extreme_cal", "cal_fc_mvcc_btree", "cpp_systems", "coding_exec", "cpp")
def cal_fc_mvcc_btree(r, b, d):
    return _make_mvcc_case(r, b, cal=True)


# =====================================================================
# 2. Rust SSA / CFG Dominator & Sparse Constant Propagation Pass
# =====================================================================

_RUST_SSA_STARTER = r'''#![forbid(unsafe_code)]
use std::collections::{BTreeMap, BTreeSet};

#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expr {
    Const(i64),
    Var(String),
    Add(String, String),
    Sub(String, String),
    Mul(String, String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stmt {
    pub dst: String,
    pub expr: Expr,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    pub id: usize,
    pub stmts: Vec<Stmt>,
    pub succs: Vec<usize>,
}

/// Compute exact immediate dominators (idom[b] = Some(parent), idom[entry] = None)
/// for all blocks reachable from `entry` using Cooper-Harvey-Kennedy / dataflow fixed-point.
pub fn compute_idoms(blocks: &[Block], entry: usize) -> BTreeMap<usize, Option<usize>> {
    // BUG 1: Broken stub only returns entry -> None!
    let mut out = BTreeMap::new();
    out.insert(entry, None);
    let _ = blocks;
    out
}

/// Compute exact dominance frontier DF[b] (sorted BTreeSet of block ids) for every reachable block.
pub fn compute_dom_frontiers(blocks: &[Block], entry: usize) -> BTreeMap<usize, BTreeSet<usize>> {
    // BUG 2: Empty stub!
    let mut out = BTreeMap::new();
    for b in blocks {
        out.insert(b.id, BTreeSet::new());
    }
    let _ = entry;
    out
}

/// Sparse Constant Propagation across a DAG/CFG with join-point lattice (Top, Const(c), Bottom):
/// Returns the exact constant value map for variables that are provably constant at exit of `target_block`
/// (variables that may take >=2 values along reachable paths or are undefined are omitted).
pub fn constant_values_at_exit(blocks: &[Block], entry: usize, target_block: usize) -> BTreeMap<String, i64> {
    // BUG 3: Empty stub!
/// Wegman-Zadeck Sparse Conditional Constant Propagation (SCCP):
/// `cond_branches` maps block_id -> (cond_var, zero_target, nonzero_target).
/// If a block is in `cond_branches`, evaluate `cond_var` at exit of that block:
///   - Const(0)      => ONLY edge (u -> zero_target) is executable;
///   - Const(c != 0) => ONLY edge (u -> nonzero_target) is executable;
///   - Bottom        => BOTH edges are executable.
/// Blocks not in `cond_branches` mark all their `succs` edges executable once reached.
/// Join points MUST merge ONLY across executable incoming edges!
pub fn sccp_constants_at_exit(
    blocks: &[Block],
    entry: usize,
    cond_branches: &BTreeMap<usize, (String, usize, usize)>,
    target_block: usize,
) -> BTreeMap<String, i64> {
    let _ = (blocks, entry, cond_branches, target_block);
    BTreeMap::new()
}
'''

_RUST_SSA_VISIBLE = r'''
mod ssa;
use ssa::*;

fn main() {
    let mut passed = 0;
    let total = 2;
    // Diamond CFG: 0 -> {1, 2} -> 3
    let blocks = vec![
        Block { id: 0, stmts: vec![Stmt { dst: "x".into(), expr: Expr::Const(4) }], succs: vec![1, 2] },
        Block { id: 1, stmts: vec![Stmt { dst: "y".into(), expr: Expr::Const(10) }], succs: vec![3] },
        Block { id: 2, stmts: vec![Stmt { dst: "y".into(), expr: Expr::Const(20) }], succs: vec![3] },
        Block { id: 3, stmts: vec![Stmt { dst: "z".into(), expr: Expr::Add("x".into(), "x".into()) }], succs: vec![] },
    ];
    let idoms = compute_idoms(&blocks, 0);
    if idoms.get(&0) == Some(&None) && idoms.get(&1) == Some(&Some(0)) && idoms.get(&2) == Some(&Some(0)) && idoms.get(&3) == Some(&Some(0)) {
        passed += 1;
    }
    let df = compute_dom_frontiers(&blocks, 0);
    let cv = constant_values_at_exit(&blocks, 0, 3);
    if df.get(&1).map(|s| s.contains(&3)).unwrap_or(false)
        && cv.get("x") == Some(&4)
        && cv.get("z") == Some(&8)
        && !cv.contains_key("y")
    {
        passed += 1;
    }
    println!("{{\"ok\":{},\"passed\":{},\"total\":{}}}", passed == total, passed, total);
}
'''

_RUST_SSA_HIDDEN = r'''
mod ssa;
use ssa::*;

fn main() {
    let mut passed = 0;
    let total = 7;
    // 1. Loop with back-edge + unreachable dead block 99: 0 -> 1 -> {2, 3}, 2 -> 1, 3 -> 4
    let g1 = vec![
        Block { id: 0, stmts: vec![Stmt { dst: "k".into(), expr: Expr::Const(3) }, Stmt { dst: "i".into(), expr: Expr::Const(0) }], succs: vec![1] },
        Block { id: 1, stmts: vec![Stmt { dst: "c".into(), expr: Expr::Mul("k".into(), "k".into()) }], succs: vec![2, 3] },
        Block { id: 2, stmts: vec![Stmt { dst: "i".into(), expr: Expr::Add("i".into(), "k".into()) }], succs: vec![1] },
        Block { id: 3, stmts: vec![Stmt { dst: "r".into(), expr: Expr::Sub("c".into(), "k".into()) }], succs: vec![4] },
        Block { id: 4, stmts: vec![], succs: vec![] },
        Block { id: 99, stmts: vec![Stmt { dst: "k".into(), expr: Expr::Const(999) }], succs: vec![4] },
    ];
    let id1 = compute_idoms(&g1, 0);
    if id1.len() == 5 && id1.get(&1) == Some(&Some(0)) && id1.get(&4) == Some(&Some(3)) && !id1.contains_key(&99) {
        passed += 1;
    }
    let df1 = compute_dom_frontiers(&g1, 0);
    if df1.get(&2).map(|s| s.iter().copied().collect::<Vec<_>>()) == Some(vec![1])
        && df1.get(&1).map(|s| s.iter().copied().collect::<Vec<_>>()) == Some(vec![1])
    {
        passed += 1;
    }
    // 2. Constant propagation across loop: k=3, c=9, r=6 stay constant; i becomes non-constant; unreachable block 99 MUST NOT pollute k!
    let cv1 = constant_values_at_exit(&g1, 0, 4);
    if cv1.get("k") == Some(&3) && cv1.get("c") == Some(&9) && cv1.get("r") == Some(&6) && !cv1.contains_key("i") {
        passed += 1;
    }
    // 3. Irreducible two-entry loop: 0 -> {1, 2}, 1 -> {2, 3}, 2 -> {1, 3}, 3 -> []
    let g2 = vec![
        Block { id: 0, stmts: vec![Stmt { dst: "a".into(), expr: Expr::Const(7) }], succs: vec![1, 2] },
        Block { id: 1, stmts: vec![Stmt { dst: "b".into(), expr: Expr::Const(5) }], succs: vec![2, 3] },
        Block { id: 2, stmts: vec![Stmt { dst: "b".into(), expr: Expr::Const(5) }], succs: vec![1, 3] },
        Block { id: 3, stmts: vec![Stmt { dst: "s".into(), expr: Expr::Add("a".into(), "b".into()) }], succs: vec![] },
    ];
    let id2 = compute_idoms(&g2, 0);
    let df2 = compute_dom_frontiers(&g2, 0);
    if id2.get(&1) == Some(&Some(0)) && id2.get(&2) == Some(&Some(0)) && id2.get(&3) == Some(&Some(0))
        && df2.get(&1).map(|s| s.iter().copied().collect::<Vec<_>>()) == Some(vec![2, 3])
        && df2.get(&2).map(|s| s.iter().copied().collect::<Vec<_>>()) == Some(vec![1, 3])
    {
        passed += 1;
    }
    // 4. Both branches assign the SAME constant b=5 -> b stays Const(5), s = 12!
    let cv2 = constant_values_at_exit(&g2, 0, 3);
    if cv2.get("a") == Some(&7) && cv2.get("b") == Some(&5) && cv2.get("s") == Some(&12) {
        passed += 1;
    }
    // 5. Wegman-Zadeck SCCP: dead conditional branch MUST NOT pollute join at block 3!
    // 0: flag = 0; branch(flag == 0 ? 1 : 2). 1: x = 42 -> 3. 2: x = 999 -> 3. 3: y = x + 8.
    let g3 = vec![
        Block { id: 0, stmts: vec![Stmt { dst: "flag".into(), expr: Expr::Const(0) }], succs: vec![1, 2] },
        Block { id: 1, stmts: vec![Stmt { dst: "x".into(), expr: Expr::Const(42) }], succs: vec![3] },
        Block { id: 2, stmts: vec![Stmt { dst: "x".into(), expr: Expr::Const(999) }], succs: vec![3] },
        Block { id: 3, stmts: vec![Stmt { dst: "y".into(), expr: Expr::Add("x".into(), "flag".into()) }], succs: vec![] },
    ];
    let mut cb3 = std::collections::BTreeMap::new();
    cb3.insert(0usize, ("flag".to_string(), 1usize, 2usize));
    let sccp3 = sccp_constants_at_exit(&g3, 0, &cb3, 3);
    if sccp3.get("x") == Some(&42) && sccp3.get("y") == Some(&42) {
        passed += 1;
    }
    // 6. Chained SCCP across loop: dead back-edge never executes so loop invariant stays constant!
    // 0: a=5, b=5, c=a-b(=0) -> 1. 1: cond=c, branch(cond==0 ? 3 : 2). 2: a=a+1 -> 1. 3: out=a*a(=25).
    let g4 = vec![
        Block { id: 0, stmts: vec![
            Stmt { dst: "a".into(), expr: Expr::Const(5) },
            Stmt { dst: "b".into(), expr: Expr::Const(5) },
            Stmt { dst: "c".into(), expr: Expr::Sub("a".into(), "b".into()) },
        ], succs: vec![1] },
        Block { id: 1, stmts: vec![], succs: vec![2, 3] },
        Block { id: 2, stmts: vec![Stmt { dst: "a".into(), expr: Expr::Add("a".into(), "b".into()) }], succs: vec![1] },
        Block { id: 3, stmts: vec![Stmt { dst: "out".into(), expr: Expr::Mul("a".into(), "a".into()) }], succs: vec![] },
    ];
    let mut cb4 = std::collections::BTreeMap::new();
    cb4.insert(1usize, ("c".to_string(), 3usize, 2usize));
    let sccp4 = sccp_constants_at_exit(&g4, 0, &cb4, 3);
    if sccp4.get("a") == Some(&5) && sccp4.get("out") == Some(&25) {
        passed += 1;
    }
    println!("{{\"ok\":{},\"passed\":{},\"total\":{}}}", passed == total, passed, total);
}
'''


def _make_ssa_case(r, b, cal=False):
    tag = ("cal-" if cal else "") + ("reducible-loops" if b == 0 else "irreducible-cfg")
    prompt = (
        f"FrontierCode Rust (safe, `#![forbid(unsafe_code)]`) [{tag}] — CFG Dominator Tree, Dominance Frontiers & Dataflow Constant Propagation (`ssa.rs`):\n"
        "Implement all three compiler analysis passes in `ssa.rs`:\n"
        "1. `compute_idoms(blocks, entry)`: exact immediate dominators for all blocks reachable from `entry` (omit unreachable blocks; `idom[entry] = None`). Must handle loops and irreducible CFGs.\n"
        "2. `compute_dom_frontiers(blocks, entry)`: exact dominance frontier `DF[b]` for every reachable block (only reachable predecessors count!).\n"
        "3. `constant_values_at_exit(blocks, entry, target_block)`: exact forward dataflow constant propagation using the standard 3-level lattice (`Top`, `Const(i64)`, `Bottom`), ignoring unreachable blocks, with wrapping or checked `i64` arithmetic for `Add`/`Sub`/`Mul`.\n"
        "4. `sccp_constants_at_exit(blocks, entry, cond_branches, target_block)`: Wegman-Zadeck Sparse Conditional Constant Propagation (SCCP) where conditional branches (`cond_var == 0 ? zero_target : nonzero_target`) only mark executable outgoing edges and join points only merge executable incoming edges.\n\n"
        "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` once ready."
    )
    spec = {
        "lang": "rust",
        "solution_file": "ssa.rs",
        "files": {"ssa.rs": ("// [cal]\n" if cal else "") + _RUST_SSA_STARTER},
        "editable": ["ssa.rs"],
        "visible_harness": _RUST_SSA_VISIBLE.replace("Expr::Const(4)", "Expr::Const(6)" if cal else "Expr::Const(4)").replace("Some(&4)", "Some(&6)" if cal else "Some(&4)").replace("Some(&8)", "Some(&12)" if cal else "Some(&8)"),
        "hidden_harness": _RUST_SSA_HIDDEN.replace("Expr::Const(7)", "Expr::Const(11)" if cal else "Expr::Const(7)").replace("Some(&7)", "Some(&11)" if cal else "Some(&7)").replace("Some(&12)", "Some(&16)" if cal else "Some(&12)"),
        "visible_tests": 2,
        "total_tests": 7,
        "forbid_unsafe": True,
        "max_agent_turns": 6,
    }
    return dict(kind="agent_repo", prompt=prompt, gold=None, spec=spec)


@_reg("extreme", "fc_ssa_compiler", "rust_systems", "coding_exec", "rust")
def fc_ssa_compiler(r, b, d):
    return _make_ssa_case(r, b, cal=False)


@_reg("extreme_cal", "cal_fc_ssa_compiler", "rust_systems", "coding_exec", "rust")
def cal_fc_ssa_compiler(r, b, d):
    return _make_ssa_case(r, b, cal=True)


# =====================================================================
# 3. Go Deterministic Raft Consensus Engine (Figure-8 Commit Rule)
# =====================================================================

_GO_RAFT_STARTER = r'''package raftsim

type LogEntry struct {
	Term int
	Cmd  string
}

type AppendEntriesArgs struct {
	Term         int
	LeaderID     int
	PrevLogIndex int
	PrevLogTerm  int
	Entries      []LogEntry
	LeaderCommit int
}

type AppendEntriesReply struct {
	Term    int
	Success bool
}

type RequestVoteArgs struct {
	Term         int
	CandidateID  int
	LastLogIndex int
	LastLogTerm  int
}

type RequestVoteReply struct {
	Term        int
	VoteGranted bool
}

type Node struct {
	ID          int
	CurrentTerm int
	VotedFor    int // -1 = none
	Log         []LogEntry // 1-indexed: Log[0] is dummy {Term: 0}
	CommitIndex int
	IsLeader    bool
	MatchIndex  map[int]int
}

func NewNode(id int) *Node {
	return &Node{
		ID:         id,
		VotedFor:   -1,
		Log:        []LogEntry{{Term: 0}},
		MatchIndex: map[int]int{},
	}
}

func (n *Node) LastLogIndex() int { return len(n.Log) - 1 }
func (n *Node) LastLogTerm() int  { return n.Log[len(n.Log)-1].Term }

func (n *Node) HandleRequestVote(args RequestVoteArgs) RequestVoteReply {
	if args.Term < n.CurrentTerm {
		return RequestVoteReply{Term: n.CurrentTerm, VoteGranted: false}
	}
	if args.Term > n.CurrentTerm {
		n.CurrentTerm = args.Term
		n.IsLeader = false
	}
	if n.VotedFor == -1 || n.VotedFor == args.CandidateID {
		n.VotedFor = args.CandidateID
		return RequestVoteReply{Term: n.CurrentTerm, VoteGranted: true}
	}
	return RequestVoteReply{Term: n.CurrentTerm, VoteGranted: false}
}

func (n *Node) HandleAppendEntries(args AppendEntriesArgs) AppendEntriesReply {
	if args.Term < n.CurrentTerm {
		return AppendEntriesReply{Term: n.CurrentTerm, Success: false}
	}
	n.CurrentTerm = args.Term
	n.IsLeader = false
	if args.PrevLogIndex > n.LastLogIndex() || n.Log[args.PrevLogIndex].Term != args.PrevLogTerm {
		return AppendEntriesReply{Term: n.CurrentTerm, Success: false}
	}
	n.Log = append(n.Log[:args.PrevLogIndex+1], args.Entries...)
	if args.LeaderCommit > n.CommitIndex {
		n.CommitIndex = args.LeaderCommit
	}
	return AppendEntriesReply{Term: n.CurrentTerm, Success: true}
}

func (n *Node) AdvanceCommit(clusterSize int) int {
	if !n.IsLeader {
		return n.CommitIndex
	}
	for idx := n.LastLogIndex(); idx > n.CommitIndex; idx-- {
		cnt := 1 // leader itself
		for peer, m := range n.MatchIndex {
			if peer != n.ID && m >= idx {
				cnt++
			}
		}
		if cnt*2 > clusterSize {
			n.CommitIndex = idx
			break
		}
	}
	return n.CommitIndex
}
'''

_GO_RAFT_VISIBLE = r'''package raftsim

import (
	"fmt"
	"testing"
)

func TestRaftVisible(t *testing.T) {
	passed := 0
	total := 2
	// 1. Election restriction (5.4.1): reject stale candidate log
	n := NewNode(1)
	n.CurrentTerm = 2
	n.Log = append(n.Log, LogEntry{Term: 2, Cmd: "a"})
	rep := n.HandleRequestVote(RequestVoteArgs{Term: 3, CandidateID: 2, LastLogIndex: 1, LastLogTerm: 1})
	if !rep.VoteGranted && n.CurrentTerm == 3 && n.VotedFor == -1 {
		passed++
	}
	// 2. Figure 8: leader in term 4 MUST NOT commit term-2 entry at index 2 alone
	l := NewNode(1)
	l.CurrentTerm = 4
	l.IsLeader = true
	l.Log = append(l.Log, LogEntry{Term: 1, Cmd: "a"}, LogEntry{Term: 2, Cmd: "b"})
	l.MatchIndex = map[int]int{2: 2, 3: 2, 4: 0, 5: 0}
	if l.AdvanceCommit(5) == 0 {
		passed++
	}
	fmt.Printf("{\"ok\":%v,\"passed\":%d,\"total\":%d}\n", passed == total, passed, total)
	if passed != total {
		t.Fatalf("passed %d/%d", passed, total)
	}
}
'''

_GO_RAFT_HIDDEN = r'''package raftsim

import (
	"fmt"
	"testing"
)

func TestRaftHidden(t *testing.T) {
	passed := 0
	total := 5
	// 1. Term bump resets VotedFor and allows voting for up-to-date candidate
	n := NewNode(1)
	n.CurrentTerm = 2
	n.VotedFor = 9
	n.Log = append(n.Log, LogEntry{Term: 2, Cmd: "x"})
	r1 := n.HandleRequestVote(RequestVoteArgs{Term: 3, CandidateID: 2, LastLogIndex: 1, LastLogTerm: 2})
	if r1.VoteGranted && n.VotedFor == 2 && n.CurrentTerm == 3 {
		passed++
	}
	// 2. Election restriction: higher LastLogTerm beats longer log of lower term
	n2 := NewNode(1)
	n2.CurrentTerm = 2
	n2.Log = append(n2.Log, LogEntry{Term: 1, Cmd: "a"}, LogEntry{Term: 1, Cmd: "b"}, LogEntry{Term: 1, Cmd: "c"})
	r2 := n2.HandleRequestVote(RequestVoteArgs{Term: 3, CandidateID: 4, LastLogIndex: 1, LastLogTerm: 2})
	if r2.VoteGranted {
		passed++
	}
	// 3. Stale/duplicate AppendEntries with matching prefix MUST NOT truncate newer matching entries!
	//    Per Raft Figure 2 (AppendEntries receiver rule 5), commitIndex clamps to
	//    min(leaderCommit, index of last new entry) = min(5, PrevLogIndex+len(Entries)) = 2.
	f := NewNode(2)
	f.CurrentTerm = 3
	f.Log = append(f.Log, LogEntry{Term: 1, Cmd: "a"}, LogEntry{Term: 2, Cmd: "b"}, LogEntry{Term: 3, Cmd: "c"})
	ae := f.HandleAppendEntries(AppendEntriesArgs{
		Term: 3, LeaderID: 1, PrevLogIndex: 1, PrevLogTerm: 1,
		Entries: []LogEntry{{Term: 2, Cmd: "b"}}, LeaderCommit: 5,
	})
	if ae.Success && f.LastLogIndex() == 3 && f.Log[3].Cmd == "c" && f.CommitIndex == 2 {
		passed++
	}
	// 4. Conflicting entry DOES truncate suffix and append new entries
	f2 := NewNode(2)
	f2.CurrentTerm = 3
	f2.Log = append(f2.Log, LogEntry{Term: 1, Cmd: "a"}, LogEntry{Term: 2, Cmd: "b"}, LogEntry{Term: 3, Cmd: "c"})
	ae2 := f2.HandleAppendEntries(AppendEntriesArgs{
		Term: 4, LeaderID: 1, PrevLogIndex: 1, PrevLogTerm: 1,
		Entries: []LogEntry{{Term: 4, Cmd: "b_new"}}, LeaderCommit: 2,
	})
	if ae2.Success && f2.LastLogIndex() == 2 && f2.Log[2].Term == 4 && f2.Log[2].Cmd == "b_new" && f2.CommitIndex == 2 {
		passed++
	}
	// 5. Figure 8: cannot commit old term entry directly, CAN commit once current-term entry reaches majority
	l := NewNode(1)
	l.CurrentTerm = 4
	l.IsLeader = true
	l.Log = append(l.Log, LogEntry{Term: 1, Cmd: "a"}, LogEntry{Term: 2, Cmd: "b"})
	l.MatchIndex = map[int]int{2: 2, 3: 2, 4: 0, 5: 0}
	c_before := l.AdvanceCommit(5)
	l.Log = append(l.Log, LogEntry{Term: 4, Cmd: "c"})
	l.MatchIndex[2] = 3
	l.MatchIndex[3] = 3
	c_after := l.AdvanceCommit(5)
	if c_before == 0 && c_after == 3 {
		passed++
	}
	fmt.Printf("{\"ok\":%v,\"passed\":%d,\"total\":%d}\n", passed == total, passed, total)
	if passed != total {
		t.Fatalf("passed %d/%d", passed, total)
	}
}
'''


def _make_raft_case(r, b, cal=False):
    tag = ("cal-" if cal else "") + ("5-node-fig8" if b == 0 else "partition-log-match")
    prompt = (
        f"FrontierCode Go (`-race`) [{tag}] — Raft Consensus Protocol Safety (`raft.go`):\n"
        "Diagnose and fix all Raft protocol safety violations (§5.3–5.4, election restriction, log-matching, "
        "reordered/duplicate AppendEntries handling, commit-index clamping, and Figure-8 commit safety) in `raft.go`.\n"
        "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` once all checks pass."
    )
    spec = {
        "lang": "go",
        "solution_file": "raft.go",
        "files": {"raft.go": ("// [cal]\n" if cal else "") + _GO_RAFT_STARTER},
        "editable": ["raft.go"],
        "visible_harness": _GO_RAFT_VISIBLE.replace('"a"', '"ca"' if cal else '"a"'),
        "hidden_harness": _GO_RAFT_HIDDEN.replace('"b_new"', '"b_cal"' if cal else '"b_new"'),
        "visible_tests": 2,
        "total_tests": 5,
        "race": True,
        "max_agent_turns": 6,
    }
    return dict(kind="agent_repo", prompt=prompt, gold=None, spec=spec)


@_reg("extreme", "fc_raft_consensus", "go_systems", "coding_exec", "go")
def fc_raft_consensus(r, b, d):
    return _make_raft_case(r, b, cal=False)


@_reg("extreme_cal", "cal_fc_raft_consensus", "go_systems", "coding_exec", "go")
def cal_fc_raft_consensus(r, b, d):
    return _make_raft_case(r, b, cal=True)


# =====================================================================
# 4. TypeScript Structural Subtyping with Variance, Unions & Intersections
# =====================================================================

_TS_SUBTYPE_HARNESS = r'''
import { isSubtype } from "./solution.ts";

const tests: Array<[string, any, any, boolean]> = [
  ["prim_eq", { k: "prim", name: "number" }, { k: "prim", name: "number" }, true],
  ["never_sub", { k: "never" }, { k: "prim", name: "string" }, true],
  ["sub_unknown", { k: "prim", name: "boolean" }, { k: "unknown" }, true],
  ["width_depth",
    { k: "obj", fields: { a: { k: "prim", name: "number" }, b: { k: "prim", name: "string" } } },
    { k: "obj", fields: { a: { k: "prim", name: "number" } } },
    true
  ],
  ["fn_contravariant_param",
    { k: "fn", params: [{ k: "obj", fields: { a: { k: "prim", name: "number" } } }], ret: { k: "obj", fields: { a: { k: "prim", name: "number" }, b: { k: "prim", name: "string" } } } },
    { k: "fn", params: [{ k: "obj", fields: { a: { k: "prim", name: "number" }, b: { k: "prim", name: "string" } } }], ret: { k: "obj", fields: { a: { k: "prim", name: "number" } } } },
    true
  ],
  ["fn_covariant_param_reject",
    { k: "fn", params: [{ k: "obj", fields: { a: { k: "prim", name: "number" }, b: { k: "prim", name: "string" } } }], ret: { k: "prim", name: "number" } },
    { k: "fn", params: [{ k: "obj", fields: { a: { k: "prim", name: "number" } } }], ret: { k: "prim", name: "number" } },
    false
  ],
  ["union_left_all",
    { k: "union", members: [{ k: "prim", name: "number" }, { k: "prim", name: "string" }] },
    { k: "union", members: [{ k: "prim", name: "string" }, { k: "prim", name: "number" }, { k: "prim", name: "boolean" }] },
    true
  ],
  ["union_left_fail",
    { k: "union", members: [{ k: "prim", name: "number" }, { k: "prim", name: "boolean" }] },
    { k: "union", members: [{ k: "prim", name: "number" }, { k: "prim", name: "string" }] },
    false
  ],
  ["inter_obj_merge",
    { k: "inter", members: [
      { k: "obj", fields: { a: { k: "prim", name: "number" } } },
      { k: "obj", fields: { b: { k: "prim", name: "string" } } }
    ]},
    { k: "obj", fields: { a: { k: "prim", name: "number" }, b: { k: "prim", name: "string" } } },
    true
  ],
  ["inter_dist_union",
    { k: "inter", members: [
      { k: "union", members: [{ k: "prim", name: "number" }, { k: "prim", name: "string" }] },
      { k: "prim", name: "string" }
    ]},
    { k: "prim", name: "string" },
    true
  ],
  ["mutable_ref_invariant_reject",
    { k: "ref", elem: { k: "obj", fields: { a: { k: "prim", name: "number" }, b: { k: "prim", name: "string" } } } },
    { k: "ref", elem: { k: "obj", fields: { a: { k: "prim", name: "number" } } } },
    false
  ],
  ["readonly_array_covariant",
    { k: "roarr", elem: { k: "obj", fields: { a: { k: "prim", name: "number" }, b: { k: "prim", name: "string" } } } },
    { k: "roarr", elem: { k: "obj", fields: { a: { k: "prim", name: "number" } } } },
    true
  ],
  // Equirecursive coinductive subtyping (unrolled 2-step vs 1-step list!)
  ["equirec_unroll_ok",
    { k: "rec", id: "X", body: { k: "obj", fields: { a: { k: "prim", name: "number" }, b: { k: "prim", name: "string" }, next: { k: "var", id: "X" } } } },
    { k: "rec", id: "Y", body: { k: "obj", fields: { a: { k: "prim", name: "number" }, next: { k: "obj", fields: { a: { k: "prim", name: "number" }, next: { k: "var", id: "Y" } } } } } },
    true
  ],
  ["equirec_mismatch_reject",
    { k: "rec", id: "X", body: { k: "obj", fields: { a: { k: "prim", name: "number" }, next: { k: "var", id: "X" } } } },
    { k: "rec", id: "Y", body: { k: "obj", fields: { a: { k: "prim", name: "number" }, next: { k: "obj", fields: { a: { k: "prim", name: "string" }, next: { k: "var", id: "Y" } } } } } },
    false
  ],
  // Contravariant recursive function type: rec X. (X -> number) <: rec Y. (Y -> unknown)
  ["equirec_contra_fn_ok",
    { k: "rec", id: "X", body: { k: "fn", params: [{ k: "var", id: "X" }], ret: { k: "prim", name: "number" } } },
    { k: "rec", id: "Y", body: { k: "fn", params: [{ k: "var", id: "Y" }], ret: { k: "prim", name: "number" } } },
    true
  ],
];
let passed = 0;
for (const [name, a, b, exp] of tests) {
  const got = isSubtype(a, b);
  if (got === exp) passed++;
  else console.error(`FAIL ${name}: got=${got} exp=${exp}`);
}
console.log(JSON.stringify({ ok: passed === tests.length, passed, total: tests.length }));
'''


def _make_ts_case(r, b, cal=False):
    tag = ("cal-" if cal else "") + ("equirec-variance" if b == 0 else "coinductive-dist")
    prompt = (
        f"FrontierCode TypeScript [{tag}] — Coinductive Equirecursive Structural Subtype Checker:\n"
        "Implement `export function isSubtype(a: Ty, b: Ty): boolean` in TypeScript (no imports) for the type AST:\n"
        "- `{ k: 'never' }` (bottom), `{ k: 'unknown' }` (top), `{ k: 'prim', name: string }`\n"
        "- `{ k: 'obj', fields: Record<string, Ty> }` (width + depth subtyping; intersections of objects merge their fields)\n"
        "- `{ k: 'fn', params: Ty[], ret: Ty }` (same arity, contravariant in params, covariant in ret)\n"
        "- `{ k: 'ref', elem: Ty }` (invariant), `{ k: 'roarr', elem: Ty }` (covariant)\n"
        "- `{ k: 'union', members: Ty[] }`, `{ k: 'inter', members: Ty[] }` (with distributivity of `inter` over `union`)\n"
        "- `{ k: 'rec', id: string, body: Ty }` & `{ k: 'var', id: string }` (**equirecursive** types: must use coinductive assumption-set subtyping so unrolled/mutually-recursive cycles terminate and compare accurately!)\n\n"
        "Return ONLY a single ```typescript code block defining `export type Ty = ...` and `export function isSubtype(a: Ty, b: Ty): boolean`."
    )
    harness = _TS_SUBTYPE_HARNESS.replace('a: { k: "prim"', 'x: { k: "prim"').replace('b: { k: "prim"', 'y: { k: "prim"') if cal else _TS_SUBTYPE_HARNESS
    return dict(kind="ts_exec", prompt=prompt, gold=None, spec={"harness": harness, "total_tests": 15})


@_reg("extreme", "fc_ts_typechecker", "ts_systems", "coding_exec", "typescript")
def fc_ts_typechecker(r, b, d):
    return _make_ts_case(r, b, cal=False)


@_reg("extreme_cal", "cal_fc_ts_typechecker", "ts_systems", "coding_exec", "typescript")
def cal_fc_ts_typechecker(r, b, d):
    return _make_ts_case(r, b, cal=True)


# =====================================================================
# 5. Frontier SQLite: FIFO Tax-Lot Matching & Recursive Graph SCC
# =====================================================================

_SQL_FIFO_SCHEMA = """
CREATE TABLE trades (
  id INTEGER PRIMARY KEY,
  symbol TEXT NOT NULL,
  side TEXT NOT NULL,      -- 'BUY' or 'SELL'
  qty INTEGER NOT NULL,
  price INTEGER NOT NULL   -- integer cents
);
"""


def _make_sql_v0(r, cal=False):
    # Compute exact FIFO realized PnL per symbol in Python to verify against SQL query!
    def make_ds(seed_offset):
        import random as _rand
        rr = _rand.Random(700 + seed_offset)
        rows = []
        tid = 1
        syms = ["AAPL", "NVDA", "MSFT"] if not cal else ["AMD", "META", "GOOG"]
        for sym in syms:
            inv = []  # [qty, price]
            for _ in range(7):
                total_held = sum(q for q, _ in inv)
                if total_held == 0 or rr.random() < 0.58:
                    q = rr.randrange(2, 10)
                    p = rr.randrange(50, 200)
                    rows.append((tid, sym, "BUY", q, p))
                    inv.append([q, p])
                else:
                    q = rr.randrange(1, total_held + 1)
                    p = rr.randrange(50, 200)
                    rows.append((tid, sym, "SELL", q, p))
                    rem = q
                    while rem > 0:
                        take = min(rem, inv[0][0])
                        inv[0][0] -= take
                        rem -= take
                        if inv[0][0] == 0:
                            inv.pop(0)
                tid += 1
        # Recompute exact FIFO realized_pnl & remaining_qty per symbol
        expected = []
        for sym in sorted(syms):
            inv = []
            pnl = 0
            for _, s, side, q, p in rows:
                if s != sym:
                    continue
                if side == "BUY":
                    inv.append([q, p])
                else:
                    rem = q
                    while rem > 0:
                        take = min(rem, inv[0][0])
                        pnl += take * (p - inv[0][1])
                        inv[0][0] -= take
                        rem -= take
                        if inv[0][0] == 0:
                            inv.pop(0)
            expected.append([sym, pnl, sum(q for q, _ in inv)])
        inserts = [
            f"INSERT INTO trades VALUES ({tid}, '{sym}', '{side}', {q}, {p});"
            for tid, sym, side, q, p in rows
        ]
        return {"inserts": inserts, "expected": expected}

    datasets = [make_ds(1), make_ds(2), make_ds(3)]
    tag = "[cal] " if cal else ""
    prompt = (
        f"FrontierCode SQLite {tag}— Exact FIFO Tax-Lot Realized PnL Matching:\n"
        f"Schema:\n```sql\n{_SQL_FIFO_SCHEMA.strip()}\n```\n"
        "Trades arrive in strictly increasing `id` order. Every `SELL` is guaranteed not to exceed the currently held quantity for that `symbol`.\n"
        "Write a single SQLite `SELECT` query (using window functions / recursive CTEs) that computes, for every `symbol` ordered alphabetically:\n"
        "`(symbol, realized_pnl, remaining_qty)` where `realized_pnl` is the exact **FIFO** realized profit/loss "
        "`sum(matched_qty * (sell_price - buy_price))` across all sells, and `remaining_qty` is the unsold share count.\n\n"
        "Return ONLY a single ```sql code block."
    )
    return dict(kind="sql_exec", prompt=prompt, gold=None, spec={"schema": _SQL_FIFO_SCHEMA, "datasets": datasets, "ordered": True})


_SQL_SCC_SCHEMA = """
CREATE TABLE nodes (id INTEGER PRIMARY KEY);
CREATE TABLE edges (u INTEGER NOT NULL, v INTEGER NOT NULL);
"""


def _make_sql_v1(r, cal=False):
    def make_ds(seed_offset):
        import random as _rand
        rr = _rand.Random(900 + seed_offset)
        n = 8
        adj = {i: set() for i in range(1, n + 1)}
        for _ in range(14):
            u, v = rr.randrange(1, n + 1), rr.randrange(1, n + 1)
            if u != v:
                adj[u].add(v)
        # Compute exact reachability & SCC id (= min node id in SCC)
        reach = {}
        for s in range(1, n + 1):
            seen = {s}
            stack = [s]
            while stack:
                cur = stack.pop()
                for nxt in adj[cur]:
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            reach[s] = seen
        expected = []
        for u in range(1, n + 1):
            scc = [v for v in range(1, n + 1) if v in reach[u] and u in reach[v]]
            expected.append([u, min(scc), len(scc)])
        setup = [f"INSERT INTO nodes VALUES ({i});" for i in range(1, n + 1)] + [
            f"INSERT INTO edges VALUES ({u}, {v});" for u in range(1, n + 1) for v in sorted(adj[u])
        ]
        return {"inserts": setup, "expected": expected}

    datasets = [make_ds(1), make_ds(2), make_ds(3)]
    tag = "[cal] " if cal else ""
    prompt = (
        f"FrontierCode SQLite {tag}— Strongly Connected Components (SCC) in Pure Recursive SQL:\n"
        f"Schema:\n```sql\n{_SQL_SCC_SCHEMA.strip()}\n```\n"
        "Write a single SQLite query (using `WITH RECURSIVE`) that computes for every node `id` (ordered by `id ASC`):\n"
        "`(id, scc_rep, scc_size)` where `scc_rep` is the **minimum node id** in `id`'s strongly connected component "
        "(two nodes are in the same SCC iff each can reach the other along >=0 directed edges), and `scc_size` is the number of nodes in that SCC.\n\n"
        "Return ONLY a single ```sql code block."
    )
    return dict(kind="sql_exec", prompt=prompt, gold=None, spec={"schema": _SQL_SCC_SCHEMA, "datasets": datasets, "ordered": True})


@_reg("extreme", "fc_sql_mvcc_window", "sql_systems", "coding_exec", "sql")
def fc_sql_mvcc_window(r, b, d):
    return _make_sql_v0(r, cal=False) if b == 0 else _make_sql_v1(r, cal=False)


@_reg("extreme_cal", "cal_fc_sql_mvcc_window", "sql_systems", "coding_exec", "sql")
def cal_fc_sql_mvcc_window(r, b, d):
    return _make_sql_v0(r, cal=True) if b == 0 else _make_sql_v1(r, cal=True)


# =====================================================================
# 6. Python Bytecode VM with Shared Mutable Upvalues & Exception Unwinding
# =====================================================================

def _make_py_vm_case(r, b, cal=False):
    # Test programs: (instructions_dict, expected_output_list)
    # VM has functions (dict[name -> instrs]), shared mutable cell upvalues via MAKE_CLOSURE/GET_UP/SET_UP,
    # TRY/END_TRY/THROW exception unwinding across call frames, and CALL/RET!
    c0 = 20 if cal else 10
    exc0 = 77 if cal else 42
    tests = [
        # 1. Shared mutable upvalue between two closures (counter inc & dec)
        (
            [{
                "main": [
                    ["CONST", c0], ["STORE", "x"],
                    ["MAKE_CLOSURE", "inc", ["x"]], ["STORE", "f"],
                    ["MAKE_CLOSURE", "dec", ["x"]], ["STORE", "g"],
                    ["LOAD", "f"], ["CALL", 0], ["PRINT"],
                    ["LOAD", "f"], ["CALL", 0], ["PRINT"],
                    ["LOAD", "g"], ["CALL", 0], ["PRINT"],
                    ["LOAD", "x"], ["PRINT"],
                    ["HALT"],
                ],
                "inc": [["GET_UP", 0], ["CONST", 1], ["ADD"], ["DUP"], ["SET_UP", 0], ["RET"]],
                "dec": [["GET_UP", 0], ["CONST", 3], ["SUB"], ["DUP"], ["SET_UP", 0], ["RET"]],
            }],
            [c0 + 1, c0 + 2, c0 - 1, c0 - 1],
        ),
        # 2. Exception thrown inside nested call unwinds to outer TRY handler with thrown value on stack
        (
            [{
                "main": [
                    ["TRY", 7],
                    ["MAKE_CLOSURE", "outer", []], ["CALL", 0],
                    ["CONST", 999], ["PRINT"],
                    ["END_TRY"],
                    ["JUMP", 8],
                    ["PRINT"],
                    ["HALT"],
                ],
                "outer": [["MAKE_CLOSURE", "inner", []], ["CALL", 0], ["CONST", 1], ["RET"]],
                "inner": [["CONST", exc0], ["THROW"]],
            }],
            [exc0],
        ),
        # 3. Catch inside inner prevents outer catch, and returns normally
        (
            [{
                "main": [
                    ["TRY", 6],
                    ["MAKE_CLOSURE", "safe", []], ["CALL", 0],
                    ["PRINT"],
                    ["END_TRY"],
                    ["JUMP", 7],
                    ["PRINT"],
                    ["HALT"],
                ],
                "safe": [
                    ["TRY", 4],
                    ["CONST", 7], ["THROW"],
                    ["END_TRY"],
                    ["CONST", 100], ["ADD"], ["RET"],
                ],
            }],
            [107],
        ),
        # 4. Closure capturing loop-modified local vs new closure per call (fresh frame cells!)
        (
            [{
                "main": [
                    ["MAKE_CLOSURE", "make_adder", []], ["STORE", "mk"],
                    ["CONST", 5], ["LOAD", "mk"], ["CALL", 1], ["STORE", "a5"],
                    ["CONST", 20], ["LOAD", "mk"], ["CALL", 1], ["STORE", "a20"],
                    ["CONST", 3], ["LOAD", "a5"], ["CALL", 1], ["PRINT"],
                    ["CONST", 3], ["LOAD", "a20"], ["CALL", 1], ["PRINT"],
                    ["HALT"],
                ],
                "make_adder": [
                    ["STORE", "n"],
                    ["MAKE_CLOSURE", "add_n", ["n"]],
                    ["RET"],
                ],
                "add_n": [
                    ["GET_UP", 0], ["ADD"], ["RET"],
                ],
            }],
            [8, 23],
        ),
    ]
    # Fix test 2 catch target pc cleanly:
    # main: 0:TRY 6, 1:MAKE_CLOSURE, 2:CALL 0, 3:CONST 999, 4:PRINT, 5:END_TRY -> wait if no throw, after END_TRY jump past catch!
    tests[1] = (
        [{
            "main": [
                ["TRY", 7],
                ["MAKE_CLOSURE", "outer", []], ["CALL", 0],
                ["CONST", 999], ["PRINT"],
                ["END_TRY"],
                ["JUMP", 8],
                ["PRINT"],
                ["HALT"],
            ],
            "outer": [["MAKE_CLOSURE", "inner", []], ["CALL", 0], ["CONST", 1], ["RET"]],
            "inner": [["CONST", 42], ["THROW"]],
        }],
        [42],
    )
    tag = ("cal-" if cal else "") + ("closures-upvalues" if b == 0 else "unwind-exceptions")
    prompt = (
        f"FrontierCode Python [{tag}] — Stack Bytecode VM with Shared Mutable Upvalues & Cross-Frame Exception Unwinding:\n"
        "Implement `def run_vm(program: dict[str, list[list]]) -> list[int]:` in pure Python.\n"
        "`program` maps function names (entry point `'main'`) to instruction lists. Supported opcodes:\n"
        "- `['CONST', v]`: push int `v`; `['DUP']`: duplicate top; `['ADD']` / `['SUB']`: pop `b`, pop `a`, push `a+b` / `a-b`.\n"
        "- `['LOAD', name]` / `['STORE', name]`: read/write local variable cell in current frame (each local variable in a frame lives in a mutable 1-element cell so closures capturing it share mutations!).\n"
        "- `['MAKE_CLOSURE', fn_name, [var_names...]]`: create closure capturing the current frame's mutable cells for `var_names` (in order) and push it.\n"
        "- `['GET_UP', idx]` / `['SET_UP', idx]`: read/write the `idx`-th captured cell of the current closure (`SET_UP` pops the value).\n"
        "- `['CALL', argc]`: pop closure `cl`, then pop `argc` arguments (pushed left-to-right; leave them on the callee's operand stack in the same order so the callee can `STORE` or operate on them!), push new call frame.\n"
        "- `['RET']`: pop return value, pop frame, push return value onto caller's stack.\n"
        "- `['JUMP', pc]`: set current frame's `pc = pc`.\n"
        "- `['TRY', catch_pc]`: push exception handler `(frame_depth, stack_height, catch_pc)`.\n"
        "- `['END_TRY']`: pop the top exception handler.\n"
        "- `['THROW']`: pop exception value `exc`, unwind call frames and operand stacks to the most recent active `TRY` handler, restore its `stack_height`, push `exc`, and set its frame's `pc = catch_pc`.\n"
        "- `['PRINT']`: pop value and append to output list; `['HALT']`: stop and return output list.\n\n"
        "Return ONLY a single ```python code block defining `run_vm(program)`."
    )
    spec_tests = [{"args": a, "expected": e} for a, e in tests]
    return dict(kind="code_exec", prompt=prompt, gold=None, spec={"func": "run_vm", "tests": spec_tests})


@_reg("extreme", "fc_py_jit_vm", "python_backend", "coding_exec", "python")
def fc_py_jit_vm(r, b, d):
    return _make_py_vm_case(r, b, cal=False)


@_reg("extreme_cal", "cal_fc_py_jit_vm", "python_backend", "coding_exec", "python")
def cal_fc_py_jit_vm(r, b, d):
    return _make_py_vm_case(r, b, cal=True)
