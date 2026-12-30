"""Comprehensive reference-solution, starter-failure, and parity tests for v4.0 Frontier Suite."""
import json
import unittest

from microbenchmark.agent_harness import AgentWorkspace
from microbenchmark.cases import grade, grade_dag_tool_turn
from microbenchmark.code_exec import evaluate_code
from microbenchmark.dataset import generate


_REF_MVCC = r'''#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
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
    std::vector<std::pair<std::string, std::string>> scan_ranges;
    std::map<std::string, std::optional<int64_t>> write_buf;
    std::vector<std::pair<std::string, std::map<std::string, std::optional<int64_t>>>> savepoints;
};

class MvccStore {
    uint64_t next_ts_ = 1;
    uint64_t next_tx_ = 1;
    std::unordered_map<std::string, std::vector<Version>> store_;
    std::unordered_map<uint64_t, TxnState> txns_;

public:
    uint64_t begin() {
        uint64_t id = next_tx_++;
        txns_[id] = TxnState{id, next_ts_, true, {}, {}, {}, {}};
        return id;
    }

    std::optional<int64_t> get(uint64_t tx_id, const std::string& key) {
        auto& tx = txns_.at(tx_id);
        tx.read_keys.insert(key);
        auto wit = tx.write_buf.find(key);
        if (wit != tx.write_buf.end()) return wit->second;
        auto it = store_.find(key);
        if (it == store_.end()) return std::nullopt;
        const auto& vers = it->second;
        for (auto rit = vers.rbegin(); rit != vers.rend(); ++rit) {
            if (rit->commit_ts <= tx.start_ts) {
                return rit->deleted ? std::nullopt : std::optional<int64_t>(rit->value);
            }
        }
        return std::nullopt;
    }

    void put(uint64_t tx_id, const std::string& key, int64_t val) {
        txns_.at(tx_id).write_buf[key] = val;
    }

    void del(uint64_t tx_id, const std::string& key) {
        txns_.at(tx_id).write_buf[key] = std::nullopt;
    }

    std::vector<std::pair<std::string, int64_t>> scan(uint64_t tx_id, const std::string& lo, const std::string& hi) {
        auto& tx = txns_.at(tx_id);
        tx.scan_ranges.emplace_back(lo, hi);
        std::map<std::string, int64_t> out;
        for (const auto& [k, vers] : store_) {
            if (k < lo || k > hi) continue;
            for (auto rit = vers.rbegin(); rit != vers.rend(); ++rit) {
                if (rit->commit_ts <= tx.start_ts) {
                    if (!rit->deleted) out[k] = rit->value;
                    break;
                }
            }
        }
        for (const auto& [k, v] : tx.write_buf) {
            if (k < lo || k > hi) continue;
            if (v.has_value()) out[k] = *v;
            else out.erase(k);
        }
        return std::vector<std::pair<std::string, int64_t>>(out.begin(), out.end());
    }

    void savepoint(uint64_t tx_id, const std::string& name) {
        auto& tx = txns_.at(tx_id);
        for (auto it = tx.savepoints.begin(); it != tx.savepoints.end(); ++it) {
            if (it->first == name) {
                tx.savepoints.erase(it);
                break;
            }
        }
        tx.savepoints.emplace_back(name, tx.write_buf);
    }

    bool rollback_to(uint64_t tx_id, const std::string& name) {
        auto& tx = txns_.at(tx_id);
        for (size_t i = tx.savepoints.size(); i-- > 0; ) {
            if (tx.savepoints[i].first == name) {
                tx.write_buf = tx.savepoints[i].second;
                tx.savepoints.resize(i + 1);
                return true;
            }
        }
        return false;
    }

    void abort(uint64_t tx_id) {
        auto it = txns_.find(tx_id);
        if (it != txns_.end()) it->second.active = false;
    }

    bool commit(uint64_t tx_id) {
        auto& tx = txns_.at(tx_id);
        if (!tx.active) return false;
        if (!tx.write_buf.empty()) {
            for (const auto& [k, _] : tx.write_buf) {
                auto it = store_.find(k);
                if (it != store_.end() && !it->second.empty() && it->second.back().commit_ts > tx.start_ts) {
                    tx.active = false;
                    return false;
                }
            }
            for (const auto& k : tx.read_keys) {
                auto it = store_.find(k);
                if (it != store_.end() && !it->second.empty() && it->second.back().commit_ts > tx.start_ts) {
                    tx.active = false;
                    return false;
                }
            }
            for (const auto& [lo, hi] : tx.scan_ranges) {
                for (const auto& [k, vers] : store_) {
                    if (k >= lo && k <= hi && !vers.empty() && vers.back().commit_ts > tx.start_ts) {
                        tx.active = false;
                        return false;
                    }
                }
            }
            uint64_t cts = ++next_ts_;
            for (const auto& [k, v] : tx.write_buf) {
                store_[k].push_back(Version{cts, !v.has_value(), v.value_or(0)});
            }
        }
        tx.active = false;
        return true;
    }

    size_t gc() {
        uint64_t min_ts = std::numeric_limits<uint64_t>::max();
        for (const auto& [_, tx] : txns_) {
            if (tx.active && tx.start_ts < min_ts) min_ts = tx.start_ts;
        }
        size_t removed = 0;
        for (auto& [k, vers] : store_) {
            if (vers.size() <= 1) continue;
            std::vector<Version> kept;
            if (min_ts == std::numeric_limits<uint64_t>::max()) {
                removed += vers.size() - 1;
                kept.push_back(vers.back());
            } else {
                // Keep latest version <= min_ts (if any) plus all versions > min_ts
                int last_le = -1;
                for (int i = 0; i < (int)vers.size(); ++i) {
                    if (vers[i].commit_ts <= min_ts) last_le = i;
                }
                for (int i = 0; i < (int)vers.size(); ++i) {
                    if (i == last_le || vers[i].commit_ts > min_ts) kept.push_back(vers[i]);
                    else removed++;
                }
            }
            vers.swap(kept);
        }
        return removed;
    }
};
'''

_REF_RUST_SSA = r'''#![forbid(unsafe_code)]
use std::collections::{BTreeMap, BTreeSet, VecDeque};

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

fn reachable_graph(blocks: &[Block], entry: usize) -> (BTreeMap<usize, &Block>, BTreeMap<usize, Vec<usize>>) {
    let by_id: BTreeMap<usize, &Block> = blocks.iter().map(|b| (b.id, b)).collect();
    let mut seen = BTreeSet::new();
    let mut q = VecDeque::new();
    if by_id.contains_key(&entry) {
        seen.insert(entry);
        q.push_back(entry);
    }
    while let Some(u) = q.pop_front() {
        for &v in &by_id[&u].succs {
            if by_id.contains_key(&v) && seen.insert(v) {
                q.push_back(v);
            }
        }
    }
    let mut reach = BTreeMap::new();
    let mut preds: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &u in &seen {
        reach.insert(u, by_id[&u]);
        preds.entry(u).or_default();
    }
    for &u in &seen {
        for &v in &by_id[&u].succs {
            if seen.contains(&v) {
                preds.entry(v).or_default().push(u);
            }
        }
    }
    (reach, preds)
}

fn compute_dom_sets(blocks: &[Block], entry: usize) -> BTreeMap<usize, BTreeSet<usize>> {
    let (reach, preds) = reachable_graph(blocks, entry);
    let all: BTreeSet<usize> = reach.keys().copied().collect();
    let mut dom: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for &u in &all {
        if u == entry {
            let mut s = BTreeSet::new();
            s.insert(entry);
            dom.insert(u, s);
        } else {
            dom.insert(u, all.clone());
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &u in &all {
            if u == entry { continue; }
            let ps = &preds[&u];
            if ps.is_empty() { continue; }
            let mut inter = dom[&ps[0]].clone();
            for &p in &ps[1..] {
                inter = inter.intersection(&dom[&p]).copied().collect();
            }
            inter.insert(u);
            if inter != dom[&u] {
                dom.insert(u, inter);
                changed = true;
            }
        }
    }
    dom
}

pub fn compute_idoms(blocks: &[Block], entry: usize) -> BTreeMap<usize, Option<usize>> {
    let dom = compute_dom_sets(blocks, entry);
    let mut out = BTreeMap::new();
    for (&u, dset) in &dom {
        if u == entry {
            out.insert(u, None);
            continue;
        }
        let mut best = None;
        for &cand in dset {
            if cand == u { continue; }
            if dom[&cand].len() + 1 == dset.len() {
                best = Some(cand);
                break;
            }
        }
        out.insert(u, best);
    }
    out
}

pub fn compute_dom_frontiers(blocks: &[Block], entry: usize) -> BTreeMap<usize, BTreeSet<usize>> {
    let (reach, preds) = reachable_graph(blocks, entry);
    let idoms = compute_idoms(blocks, entry);
    let mut df: BTreeMap<usize, BTreeSet<usize>> = reach.keys().map(|&u| (u, BTreeSet::new())).collect();
    for (&b, ps) in &preds {
        if ps.len() >= 2 {
            for &p in ps {
                let mut runner = Some(p);
                while let Some(r) = runner {
                    if Some(r) == idoms[&b] { break; }
                    df.get_mut(&r).unwrap().insert(b);
                    runner = idoms[&r];
                }
            }
        }
    }
    df
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lat { Top, Const(i64), Bot }

fn meet(a: Lat, b: Lat) -> Lat {
    match (a, b) {
        (Lat::Top, x) | (x, Lat::Top) => x,
        (Lat::Const(x), Lat::Const(y)) if x == y => Lat::Const(x),
        _ => Lat::Bot,
    }
}

pub fn constant_values_at_exit(blocks: &[Block], entry: usize, target_block: usize) -> BTreeMap<String, i64> {
    let (reach, preds) = reachable_graph(blocks, entry);
    if !reach.contains_key(&target_block) { return BTreeMap::new(); }
    let mut out_state: BTreeMap<usize, BTreeMap<String, Lat>> = reach.keys().map(|&u| (u, BTreeMap::new())).collect();
    let mut visited: BTreeSet<usize> = BTreeSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for (&u, blk) in &reach {
            let mut st: BTreeMap<String, Lat> = BTreeMap::new();
            if u != entry {
                let mut any_pred = false;
                for &p in &preds[&u] {
                    if !visited.contains(&p) { continue; }
                    any_pred = true;
                    for (k, &v) in &out_state[&p] {
                        let cur = st.get(k).copied().unwrap_or(Lat::Top);
                        st.insert(k.clone(), meet(cur, v));
                    }
                }
                if !any_pred { continue; }
            }
            visited.insert(u);
            for s in &blk.stmts {
                let val = match &s.expr {
                    Expr::Const(c) => Lat::Const(*c),
                    Expr::Var(v) => st.get(v).copied().unwrap_or(Lat::Bot),
                    Expr::Add(a, b) => match (st.get(a).copied().unwrap_or(Lat::Bot), st.get(b).copied().unwrap_or(Lat::Bot)) {
                        (Lat::Const(x), Lat::Const(y)) => Lat::Const(x.wrapping_add(y)),
                        _ => Lat::Bot,
                    },
                    Expr::Sub(a, b) => match (st.get(a).copied().unwrap_or(Lat::Bot), st.get(b).copied().unwrap_or(Lat::Bot)) {
                        (Lat::Const(x), Lat::Const(y)) => Lat::Const(x.wrapping_sub(y)),
                        _ => Lat::Bot,
                    },
                    Expr::Mul(a, b) => match (st.get(a).copied().unwrap_or(Lat::Bot), st.get(b).copied().unwrap_or(Lat::Bot)) {
                        (Lat::Const(x), Lat::Const(y)) => Lat::Const(x.wrapping_mul(y)),
                        _ => Lat::Bot,
                    },
                };
                st.insert(s.dst.clone(), val);
            }
            if st != out_state[&u] {
                out_state.insert(u, st);
                changed = true;
            }
        }
    }
    out_state[&target_block].iter().filter_map(|(k, &v)| if let Lat::Const(c) = v { Some((k.clone(), c)) } else { None }).collect()
}

pub fn sccp_constants_at_exit(
    blocks: &[Block],
    entry: usize,
    cond_branches: &BTreeMap<usize, (String, usize, usize)>,
    target_block: usize,
) -> BTreeMap<String, i64> {
    let by_id: BTreeMap<usize, &Block> = blocks.iter().map(|b| (b.id, b)).collect();
    if !by_id.contains_key(&entry) || !by_id.contains_key(&target_block) {
        return BTreeMap::new();
    }
    let mut exec_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut exec_blocks: BTreeSet<usize> = BTreeSet::new();
    exec_blocks.insert(entry);
    let mut out_state: BTreeMap<usize, BTreeMap<String, Lat>> = BTreeMap::new();
    let mut changed = true;
    while changed {
        changed = false;
        let cur_blocks: Vec<usize> = exec_blocks.iter().copied().collect();
        for u in cur_blocks {
            let blk = by_id[&u];
            let mut st: BTreeMap<String, Lat> = BTreeMap::new();
            if u != entry {
                let mut any_in = false;
                for &(p, dst) in &exec_edges {
                    if dst != u { continue; }
                    if let Some(pst) = out_state.get(&p) {
                        any_in = true;
                        for (k, &v) in pst {
                            let cur = st.get(k).copied().unwrap_or(Lat::Top);
                            st.insert(k.clone(), meet(cur, v));
                        }
                    }
                }
                if !any_in { continue; }
            }
            for s in &blk.stmts {
                let val = match &s.expr {
                    Expr::Const(c) => Lat::Const(*c),
                    Expr::Var(v) => st.get(v).copied().unwrap_or(Lat::Bot),
                    Expr::Add(a, b) => match (st.get(a).copied().unwrap_or(Lat::Bot), st.get(b).copied().unwrap_or(Lat::Bot)) {
                        (Lat::Const(x), Lat::Const(y)) => Lat::Const(x.wrapping_add(y)),
                        _ => Lat::Bot,
                    },
                    Expr::Sub(a, b) => match (st.get(a).copied().unwrap_or(Lat::Bot), st.get(b).copied().unwrap_or(Lat::Bot)) {
                        (Lat::Const(x), Lat::Const(y)) => Lat::Const(x.wrapping_sub(y)),
                        _ => Lat::Bot,
                    },
                    Expr::Mul(a, b) => match (st.get(a).copied().unwrap_or(Lat::Bot), st.get(b).copied().unwrap_or(Lat::Bot)) {
                        (Lat::Const(x), Lat::Const(y)) => Lat::Const(x.wrapping_mul(y)),
                        _ => Lat::Bot,
                    },
                };
                st.insert(s.dst.clone(), val);
            }
            if out_state.get(&u) != Some(&st) {
                out_state.insert(u, st.clone());
                changed = true;
            }
            if let Some((cvar, zt, nzt)) = cond_branches.get(&u) {
                match st.get(cvar).copied().unwrap_or(Lat::Bot) {
                    Lat::Const(0) => {
                        if exec_edges.insert((u, *zt)) { changed = true; }
                        if exec_blocks.insert(*zt) { changed = true; }
                    }
                    Lat::Const(_) => {
                        if exec_edges.insert((u, *nzt)) { changed = true; }
                        if exec_blocks.insert(*nzt) { changed = true; }
                    }
                    Lat::Bot => {
                        for &t in &[*zt, *nzt] {
                            if exec_edges.insert((u, t)) { changed = true; }
                            if exec_blocks.insert(t) { changed = true; }
                        }
                    }
                    Lat::Top => {}
                }
            } else {
                for &v in &blk.succs {
                    if by_id.contains_key(&v) {
                        if exec_edges.insert((u, v)) { changed = true; }
                        if exec_blocks.insert(v) { changed = true; }
                    }
                }
            }
        }
    }
    out_state.get(&target_block)
        .map(|m| m.iter().filter_map(|(k, &v)| if let Lat::Const(c) = v { Some((k.clone(), c)) } else { None }).collect())
        .unwrap_or_default()
}
'''

_REF_GO_RAFT = r'''package raftsim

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
	VotedFor    int
	Log         []LogEntry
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
		n.VotedFor = -1
	}
	upToDate := args.LastLogTerm > n.LastLogTerm() ||
		(args.LastLogTerm == n.LastLogTerm() && args.LastLogIndex >= n.LastLogIndex())
	if (n.VotedFor == -1 || n.VotedFor == args.CandidateID) && upToDate {
		n.VotedFor = args.CandidateID
		return RequestVoteReply{Term: n.CurrentTerm, VoteGranted: true}
	}
	return RequestVoteReply{Term: n.CurrentTerm, VoteGranted: false}
}

func (n *Node) HandleAppendEntries(args AppendEntriesArgs) AppendEntriesReply {
	if args.Term < n.CurrentTerm {
		return AppendEntriesReply{Term: n.CurrentTerm, Success: false}
	}
	if args.Term > n.CurrentTerm {
		n.CurrentTerm = args.Term
		n.VotedFor = -1
	}
	n.IsLeader = false
	if args.PrevLogIndex < 0 || args.PrevLogIndex > n.LastLogIndex() || n.Log[args.PrevLogIndex].Term != args.PrevLogTerm {
		return AppendEntriesReply{Term: n.CurrentTerm, Success: false}
	}
	for i, e := range args.Entries {
		idx := args.PrevLogIndex + 1 + i
		if idx <= n.LastLogIndex() {
			if n.Log[idx].Term != e.Term {
				n.Log = append(n.Log[:idx], args.Entries[i:]...)
				break
			}
		} else {
			n.Log = append(n.Log, args.Entries[i:]...)
			break
		}
	}
	if args.LeaderCommit > n.CommitIndex {
		lastNew := args.PrevLogIndex + len(args.Entries)
		nc := args.LeaderCommit
		if nc > lastNew {
			nc = lastNew
		}
		if nc > n.CommitIndex {
			n.CommitIndex = nc
		}
	}
	return AppendEntriesReply{Term: n.CurrentTerm, Success: true}
}

func (n *Node) AdvanceCommit(clusterSize int) int {
	if !n.IsLeader {
		return n.CommitIndex
	}
	for idx := n.LastLogIndex(); idx > n.CommitIndex; idx-- {
		if n.Log[idx].Term != n.CurrentTerm {
			continue
		}
		cnt := 1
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

_REF_TS_SUBTYPE = r'''```typescript
export type Ty =
  | { k: "never" }
  | { k: "unknown" }
  | { k: "prim"; name: string }
  | { k: "obj"; fields: Record<string, Ty> }
  | { k: "fn"; params: Ty[]; ret: Ty }
  | { k: "ref"; elem: Ty }
  | { k: "roarr"; elem: Ty }
  | { k: "union"; members: Ty[] }
  | { k: "inter"; members: Ty[] }
  | { k: "rec"; id: string; body: Ty }
  | { k: "var"; id: string };

function subst(t: Ty, id: string, rep: Ty): Ty {
  switch (t.k) {
    case "never": case "unknown": case "prim": return t;
    case "var": return t.id === id ? rep : t;
    case "rec": return t.id === id ? t : { k: "rec", id: t.id, body: subst(t.body, id, rep) };
    case "obj": {
      const nf: Record<string, Ty> = {};
      for (const [k, v] of Object.entries(t.fields)) nf[k] = subst(v, id, rep);
      return { k: "obj", fields: nf };
    }
    case "fn": return { k: "fn", params: t.params.map((p) => subst(p, id, rep)), ret: subst(t.ret, id, rep) };
    case "ref": return { k: "ref", elem: subst(t.elem, id, rep) };
    case "roarr": return { k: "roarr", elem: subst(t.elem, id, rep) };
    case "union": return { k: "union", members: t.members.map((m) => subst(m, id, rep)) };
    case "inter": return { k: "inter", members: t.members.map((m) => subst(m, id, rep)) };
  }
}

function unfold(t: Ty): Ty {
  return t.k === "rec" ? subst(t.body, t.id, t) : t;
}

function expandUnion(t: Ty): Ty[] {
  if (t.k === "union") return t.members.flatMap(expandUnion);
  if (t.k === "inter") {
    let acc: Ty[][] = [[]];
    for (const m of t.members) {
      const alts = expandUnion(m);
      const next: Ty[][] = [];
      for (const prev of acc) for (const a of alts) next.push([...prev, a]);
      acc = next;
    }
    return acc.map((ms) => (ms.length === 1 ? ms[0] : { k: "inter", members: ms }));
  }
  return [t];
}

function sub(a: Ty, b: Ty, seen: Set<string>): boolean {
  const key = JSON.stringify([a, b]);
  if (seen.has(key)) return true;
  if (a.k === "rec" || b.k === "rec") {
    const nextSeen = new Set(seen);
    nextSeen.add(key);
    return sub(a.k === "rec" ? unfold(a) : a, b.k === "rec" ? unfold(b) : b, nextSeen);
  }
  if (a.k === "never" || b.k === "unknown") return true;
  if (a.k === "union") return a.members.every((m) => sub(m, b, seen));
  if (b.k === "inter") return b.members.every((m) => sub(a, m, seen));
  if (a.k === "inter") {
    const expanded = expandUnion(a);
    if (expanded.length > 1) return expanded.every((m) => sub(m, b, seen));
    if (a.members.some((m) => sub(m, b, seen))) return true;
    if (b.k === "obj") {
      const merged: Record<string, Ty[]> = {};
      for (const m of a.members) {
        if (m.k === "obj") {
          for (const [fk, fv] of Object.entries(m.fields)) (merged[fk] ||= []).push(fv);
        }
      }
      return Object.entries(b.fields).every(([fk, fv]) => {
        const list = merged[fk];
        if (!list) return false;
        const left: Ty = list.length === 1 ? list[0] : { k: "inter", members: list };
        return sub(left, fv, seen);
      });
    }
  }
  if (b.k === "union") return b.members.some((m) => sub(a, m, seen));
  if (a.k === "prim" && b.k === "prim") return a.name === b.name;
  if (a.k === "obj" && b.k === "obj") {
    return Object.entries(b.fields).every(([fk, fv]) => fk in a.fields && sub(a.fields[fk], fv, seen));
  }
  if (a.k === "fn" && b.k === "fn") {
    return (
      a.params.length === b.params.length &&
      a.params.every((p, i) => sub(b.params[i], p, seen)) &&
      sub(a.ret, b.ret, seen)
    );
  }
  if (a.k === "ref" && b.k === "ref") return sub(a.elem, b.elem, seen) && sub(b.elem, a.elem, seen);
  if (a.k === "roarr" && b.k === "roarr") return sub(a.elem, b.elem, seen);
  return false;
}

export function isSubtype(a: Ty, b: Ty): boolean {
  return sub(a, b, new Set());
}
```'''

_REF_SQL_FIFO = r'''```sql
WITH RECURSIVE
splits AS (
  SELECT symbol, id, qty,
         ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY id DESC) AS rn
  FROM events
  WHERE kind = 'SPLIT'
),
split_prod(symbol, id, rn, mult) AS (
  SELECT symbol, id, rn, qty FROM splits WHERE rn = 1
  UNION ALL
  SELECT s.symbol, s.id, s.rn, sp.mult * s.qty
  FROM splits s
  JOIN split_prod sp ON s.symbol = sp.symbol AND s.rn = sp.rn + 1
),
ev_adj AS (
  SELECT e.id, e.symbol, e.kind,
         e.qty * COALESCE(
           (SELECT sp.mult FROM split_prod sp
            WHERE sp.symbol = e.symbol AND sp.id > e.id
            ORDER BY sp.id ASC LIMIT 1),
           1
         ) AS adj_qty,
         e.price / COALESCE(
           (SELECT sp.mult FROM split_prod sp
            WHERE sp.symbol = e.symbol AND sp.id > e.id
            ORDER BY sp.id ASC LIMIT 1),
           1
         ) AS adj_price
  FROM events e
  WHERE e.kind IN ('BUY', 'SELL')
),
buys AS (
  SELECT symbol, id, adj_qty, adj_price,
         SUM(adj_qty) OVER (PARTITION BY symbol ORDER BY id) - adj_qty AS b_lo,
         SUM(adj_qty) OVER (PARTITION BY symbol ORDER BY id) AS b_hi
  FROM ev_adj WHERE kind = 'BUY'
),
sells AS (
  SELECT symbol, id, adj_qty, adj_price,
         SUM(adj_qty) OVER (PARTITION BY symbol ORDER BY id) - adj_qty AS s_lo,
         SUM(adj_qty) OVER (PARTITION BY symbol ORDER BY id) AS s_hi
  FROM ev_adj WHERE kind = 'SELL'
),
matched AS (
  SELECT b.symbol,
         SUM((MIN(b.b_hi, s.s_hi) - MAX(b.b_lo, s.s_lo)) * (s.adj_price - b.adj_price)) AS pnl
  FROM buys b
  JOIN sells s ON b.symbol = s.symbol AND b.b_lo < s.s_hi AND s.s_lo < b.b_hi
  GROUP BY b.symbol
),
sold_totals AS (
  SELECT symbol, COALESCE(SUM(adj_qty), 0) AS total_sold
  FROM sells
  GROUP BY symbol
),
rem_lots AS (
  SELECT b.symbol,
         SUM(MAX(0, b.b_hi - MAX(b.b_lo, COALESCE(st.total_sold, 0)))) AS rem_qty,
         SUM(MAX(0, b.b_hi - MAX(b.b_lo, COALESCE(st.total_sold, 0))) * b.adj_price) AS rem_basis
  FROM buys b
  LEFT JOIN sold_totals st ON st.symbol = b.symbol
  GROUP BY b.symbol
)
SELECT r.symbol,
       COALESCE(m.pnl, 0) AS realized_pnl,
       r.rem_qty AS remaining_qty,
       r.rem_basis AS remaining_cost_basis
FROM rem_lots r
LEFT JOIN matched m ON m.symbol = r.symbol
ORDER BY r.symbol ASC;
```'''

_REF_SQL_SCC = r'''```sql
WITH RECURSIVE
reach(u, v) AS (
  SELECT id, id FROM nodes
  UNION
  SELECT r.u, e.v FROM reach r JOIN edges e ON r.v = e.u
),
scc_map AS (
  SELECT a.u AS id, MIN(a.v) AS scc_rep
  FROM reach a
  JOIN reach b ON a.u = b.v AND a.v = b.u
  GROUP BY a.u
),
scc_weights AS (
  SELECT m.scc_rep, SUM(n.weight) AS scc_w
  FROM scc_map m
  JOIN nodes n ON n.id = m.id
  GROUP BY m.scc_rep
),
dag_edges AS (
  SELECT DISTINCT m1.scc_rep AS src, m2.scc_rep AS dst
  FROM edges e
  JOIN scc_map m1 ON m1.id = e.u
  JOIN scc_map m2 ON m2.id = e.v
  WHERE m1.scc_rep != m2.scc_rep
),
paths(node, total_w) AS (
  SELECT scc_rep, scc_w FROM scc_weights
  UNION
  SELECT d.dst, p.total_w + w.scc_w
  FROM paths p
  JOIN dag_edges d ON d.src = p.node
  JOIN scc_weights w ON w.scc_rep = d.dst
),
best_w AS (
  SELECT node AS scc_rep, MAX(total_w) AS max_chain_weight
  FROM paths
  GROUP BY node
)
SELECT m.id, m.scc_rep, b.max_chain_weight
FROM scc_map m
JOIN best_w b ON b.scc_rep = m.scc_rep
ORDER BY m.id ASC;
```'''

_REF_PY_VM = r'''```python
def run_vm(program):
    out = []
    frames = [{"fn": "main", "pc": 0, "locals": {}, "upvals": [], "stack": []}]
    handlers = []

    def get_cell(frame, name):
        if name not in frame["locals"]:
            frame["locals"][name] = [0]
        return frame["locals"][name]

    def do_ret(val):
        cur_depth = len(frames)
        while handlers and handlers[-1]["depth"] == cur_depth:
            h = handlers[-1]
            if h["state"] == "finally" or h["finally_pc"] is None:
                handlers.pop()
                continue
            fr = frames[-1]
            del fr["stack"][h["sh"]:]
            h["state"] = "finally"
            h["pending"] = ("ret", val)
            fr["pc"] = h["finally_pc"]
            return
        frames.pop()
        if frames:
            frames[-1]["stack"].append(val)

    def do_throw(exc):
        while handlers:
            h = handlers[-1]
            if h["state"] == "finally":
                handlers.pop()
                continue
            if h["state"] == "try" and h["catch_pc"] is not None:
                while len(frames) > h["depth"]:
                    frames.pop()
                fr = frames[-1]
                del fr["stack"][h["sh"]:]
                fr["stack"].append(exc)
                fr["pc"] = h["catch_pc"]
                if h["finally_pc"] is not None:
                    h["state"] = "catch"
                else:
                    handlers.pop()
                return
            if h["finally_pc"] is not None:
                while len(frames) > h["depth"]:
                    frames.pop()
                fr = frames[-1]
                del fr["stack"][h["sh"]:]
                h["state"] = "finally"
                h["pending"] = ("throw", exc)
                fr["pc"] = h["finally_pc"]
                return
            handlers.pop()
        raise RuntimeError(f"unhandled VM exception: {exc}")

    while frames:
        fr = frames[-1]
        ins = program[fr["fn"]][fr["pc"]]
        fr["pc"] += 1
        op = ins[0]
        st = fr["stack"]
        if op == "CONST":
            st.append(ins[1])
        elif op == "DUP":
            st.append(st[-1])
        elif op == "POP":
            st.pop()
        elif op == "ADD":
            b, a = st.pop(), st.pop()
            st.append(a + b)
        elif op == "SUB":
            b, a = st.pop(), st.pop()
            st.append(a - b)
        elif op == "LT":
            b, a = st.pop(), st.pop()
            st.append(1 if a < b else 0)
        elif op == "LOAD":
            st.append(get_cell(fr, ins[1])[0])
        elif op == "STORE":
            get_cell(fr, ins[1])[0] = st.pop()
        elif op == "MAKE_CLOSURE":
            cells = []
            for kind, ref in ins[2]:
                if kind == "local":
                    cells.append(get_cell(fr, ref))
                else:
                    cells.append(fr["upvals"][ref])
            st.append({"fn": ins[1], "upvals": cells})
        elif op == "GET_UP":
            st.append(fr["upvals"][ins[1]][0])
        elif op == "SET_UP":
            fr["upvals"][ins[1]][0] = st.pop()
        elif op == "CALL":
            argc = ins[1]
            cl = st.pop()
            args = [st.pop() for _ in range(argc)][::-1]
            frames.append({"fn": cl["fn"], "pc": 0, "locals": {}, "upvals": cl["upvals"], "stack": args})
        elif op == "RET":
            do_ret(st.pop())
        elif op == "JUMP":
            fr["pc"] = ins[1]
        elif op == "JZ":
            if st.pop() == 0:
                fr["pc"] = ins[1]
        elif op == "TRY":
            handlers.append({
                "depth": len(frames),
                "sh": len(st),
                "catch_pc": ins[1],
                "finally_pc": ins[2],
                "state": "try",
                "pending": None,
            })
        elif op == "END_TRY":
            h = handlers[-1]
            if h["finally_pc"] is not None:
                h["state"] = "finally"
                h["pending"] = ("normal", fr["pc"])
                fr["pc"] = h["finally_pc"]
            else:
                handlers.pop()
        elif op == "END_FINALLY":
            h = handlers.pop()
            kind, arg = h["pending"]
            if kind == "normal":
                fr["pc"] = arg
            elif kind == "ret":
                do_ret(arg)
            elif kind == "throw":
                do_throw(arg)
        elif op == "THROW":
            do_throw(st.pop())
        elif op == "PRINT":
            out.append(st.pop())
        elif op == "HALT":
            return out
    return out
```'''

_REF_SAGA_WAL = r'''import json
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


def _format_record(seq: int, record: dict) -> str:
    payload_json = json.dumps(record, sort_keys=True, separators=(",", ":"))
    crc = _crc32_hex(seq, payload_json)
    return f"{seq}|{crc}|{payload_json}\n"


class WriteAheadLog:
    def __init__(self, storage: DiskBuffer):
        self.storage = storage
        self.next_seq = 1

    def append(self, record: dict) -> int:
        seq = self.next_seq
        line = _format_record(seq, record)
        self.storage.append(line)
        self.next_seq = seq + 1
        return seq

    def read_records(self) -> list[tuple[int, dict]]:
        raw = self.storage.read()
        if not raw:
            self.next_seq = max(self.next_seq, 1)
            return []
        lines = raw.splitlines(keepends=True)
        valid_lines = []
        out = []
        prev_seq = 0
        for idx, raw_line in enumerate(lines):
            is_last = idx == len(lines) - 1
            ok = False
            seq = 0
            rec = None
            if raw_line.endswith("\n"):
                body = raw_line[:-1]
                parts = body.split("|", 2)
                if len(parts) == 3:
                    seq_s, crc_s, payload_s = parts
                    try:
                        seq = int(seq_s)
                        if seq >= 1 and seq > prev_seq and crc_s == _crc32_hex(seq, payload_s):
                            parsed = json.loads(payload_s)
                            if isinstance(parsed, dict):
                                rec = parsed
                                ok = True
                    except Exception:
                        ok = False
            if not ok:
                if is_last:
                    self.storage.data = "".join(valid_lines)
                    break
                raise WalCorruptionError(f"corrupt WAL record at line {idx}")
            valid_lines.append(raw_line)
            out.append((seq, rec))
            prev_seq = seq
        self.next_seq = max(self.next_seq, prev_seq + 1)
        return out

    def checkpoint(self, snapshot: dict, active_records: list[dict]) -> int:
        existing = self.read_records()
        last_seq = existing[-1][0] if existing else 0
        ckpt_seq = max(self.next_seq, last_seq + 1)
        lines = [_format_record(ckpt_seq, {"type": "CHECKPOINT", "snapshot": snapshot})]
        cur_seq = ckpt_seq + 1
        for rec in active_records:
            lines.append(_format_record(cur_seq, rec))
            cur_seq += 1
        self.storage.replace("".join(lines))
        self.next_seq = cur_seq
        return ckpt_seq
'''

_REF_SAGA_LEDGER = r'''import copy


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
        if account not in self.balances or amount <= 0:
            raise LedgerError("invalid reserve")
        if op_id in self.holds:
            prev = self.holds[op_id]
            if prev["account"] == account and prev["amount"] == amount:
                return
            raise LedgerError("conflicting op_id for reserve")
        if self.available(account) < amount:
            raise LedgerError("insufficient available funds")
        self.holds[op_id] = {"account": account, "amount": amount, "status": "ACTIVE"}

    def commit_hold(self, op_id: str) -> None:
        if op_id not in self.holds:
            raise LedgerError("unknown hold")
        h = self.holds[op_id]
        if h["status"] == "COMMITTED":
            return
        if h["status"] == "RELEASED":
            raise LedgerError("hold already released")
        self.balances[h["account"]] -= h["amount"]
        h["status"] = "COMMITTED"

    def release_hold(self, op_id: str) -> None:
        if op_id not in self.holds:
            raise LedgerError("unknown hold")
        h = self.holds[op_id]
        if h["status"] == "RELEASED":
            return
        if h["status"] == "COMMITTED":
            raise LedgerError("hold already committed")
        h["status"] = "RELEASED"

    def credit(self, account: str, amount: int, op_id: str) -> None:
        if account not in self.balances or amount <= 0:
            raise LedgerError("invalid credit")
        if op_id in self.credits:
            prev = self.credits[op_id]
            if prev["account"] == account and prev["amount"] == amount:
                return
            raise LedgerError("conflicting op_id for credit")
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

_REF_SAGA_SM = r'''class InvalidTransitionError(Exception):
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
        if new_status == self.status:
            return
        if new_status not in VALID_TRANSITIONS.get(self.status, set()):
            raise InvalidTransitionError(f"illegal transition {self.status} -> {new_status}")
        self.status = new_status

    def record_step(self, step_id: str, op_id: str, action: dict) -> None:
        if not any(s["step_id"] == step_id for s in self.completed_steps):
            self.completed_steps.append({"step_id": step_id, "op_id": op_id, "action": dict(action)})

    def steps_to_compensate(self) -> list[dict]:
        return [s for s in reversed(self.completed_steps) if s["step_id"] not in self.compensated_steps]

    def mark_compensated(self, step_id: str) -> None:
        if step_id not in self.compensated_steps:
            self.compensated_steps.append(step_id)
'''

_REF_SAGA_COORD = r'''from ledger import Ledger, LedgerError
from state_machine import SagaState
from wal import WriteAheadLog


class SagaCoordinator:
    def __init__(self, initial_balances: dict[str, int], wal: WriteAheadLog):
        self.initial_balances = dict(initial_balances)
        self.wal = wal
        self.ledger = Ledger(initial_balances)
        self.sagas: dict[str, SagaState] = {}
        self.compensation_log: list[tuple[str, str]] = []

    def _compensate(self, st: SagaState, err_msg: str) -> None:
        if st.status != "COMPENSATING":
            self.wal.append({"type": "SAGA_COMPENSATING", "saga_id": st.saga_id, "error": err_msg})
            st.transition("COMPENSATING")
        st.error = st.error or err_msg
        for done in st.steps_to_compensate():
            self.wal.append({
                "type": "STEP_COMPENSATED",
                "saga_id": st.saga_id,
                "step_id": done["step_id"],
                "op_id": done["op_id"],
            })
            self.ledger.release_hold(done["op_id"])
            st.mark_compensated(done["step_id"])
            self.compensation_log.append((st.saga_id, done["step_id"]))
        self.wal.append({"type": "SAGA_ABORTED", "saga_id": st.saga_id, "error": st.error})
        st.transition("ABORTED")

    def execute_saga(self, saga_id: str, steps: list[dict], fail_on_step: str | None = None) -> dict:
        if saga_id in self.sagas and self.sagas[saga_id].status in ("COMMITTED", "ABORTED"):
            st = self.sagas[saga_id]
            return {"saga_id": saga_id, "status": st.status, "error": st.error}
        st = SagaState(saga_id)
        self.sagas[saga_id] = st
        self.wal.append({"type": "SAGA_BEGIN", "saga_id": saga_id, "steps": steps})
        st.transition("RUNNING")

        err_msg = None
        for step in steps:
            if fail_on_step == step["step_id"]:
                err_msg = f"injected failure at {step['step_id']}"
                break
            if (step["from"] not in self.ledger.balances
                    or step["to"] not in self.ledger.balances
                    or step["amount"] <= 0
                    or self.ledger.available(step["from"]) < step["amount"]):
                err_msg = f"insufficient available funds at {step['step_id']}"
                break
            hold_op = f"{saga_id}:{step['step_id']}:hold"
            self.wal.append({
                "type": "STEP_RESERVED",
                "saga_id": saga_id,
                "step_id": step["step_id"],
                "op_id": hold_op,
                "step": step,
            })
            self.ledger.reserve(step["from"], step["amount"], hold_op)
            st.record_step(step["step_id"], hold_op, step)

        if err_msg is not None:
            self._compensate(st, err_msg)
            return {"saga_id": saga_id, "status": "ABORTED", "error": st.error}

        self.wal.append({"type": "SAGA_COMMIT_DECISION", "saga_id": saga_id})
        st.transition("COMMIT_DECIDED")
        for done in st.completed_steps:
            step = done["action"]
            credit_op = f"{saga_id}:{done['step_id']}:credit"
            self.wal.append({
                "type": "STEP_COMMITTED",
                "saga_id": saga_id,
                "step_id": done["step_id"],
                "hold_op": done["op_id"],
                "credit_op": credit_op,
                "to": step["to"],
                "amount": step["amount"],
            })
            self.ledger.commit_hold(done["op_id"])
            self.ledger.credit(step["to"], step["amount"], credit_op)
        self.wal.append({"type": "SAGA_COMMITTED", "saga_id": saga_id})
        st.transition("COMMITTED")
        return {"saga_id": saga_id, "status": "COMMITTED", "error": None}

    def recover(self) -> dict:
        self.ledger = Ledger(self.initial_balances)
        self.sagas = {}
        self.compensation_log = []
        records = self.wal.read_records()
        committed_steps: dict[str, set[str]] = {}
        for _, rec in records:
            rtype = rec.get("type")
            if rtype == "CHECKPOINT":
                snap = rec["snapshot"]
                self.ledger.load_snapshot(snap["ledger"])
                for sid, info in snap.get("finalized_sagas", {}).items():
                    self.sagas[sid] = SagaState(sid, status=info["status"], error=info.get("error"))
            elif rtype == "SAGA_BEGIN":
                sid = rec["saga_id"]
                st = SagaState(sid)
                st.transition("RUNNING")
                self.sagas[sid] = st
            elif rtype == "STEP_RESERVED":
                sid = rec["saga_id"]
                st = self.sagas[sid]
                step = rec["step"]
                self.ledger.reserve(step["from"], step["amount"], rec["op_id"])
                st.record_step(rec["step_id"], rec["op_id"], step)
            elif rtype == "SAGA_COMPENSATING":
                st = self.sagas[rec["saga_id"]]
                st.transition("COMPENSATING")
                st.error = rec.get("error")
            elif rtype == "STEP_COMPENSATED":
                st = self.sagas[rec["saga_id"]]
                self.ledger.release_hold(rec["op_id"])
                st.mark_compensated(rec["step_id"])
            elif rtype == "SAGA_ABORTED":
                st = self.sagas[rec["saga_id"]]
                st.transition("ABORTED")
                st.error = rec.get("error")
            elif rtype == "SAGA_COMMIT_DECISION":
                st = self.sagas[rec["saga_id"]]
                st.transition("COMMIT_DECIDED")
            elif rtype == "STEP_COMMITTED":
                sid = rec["saga_id"]
                self.ledger.commit_hold(rec["hold_op"])
                self.ledger.credit(rec["to"], rec["amount"], rec["credit_op"])
                committed_steps.setdefault(sid, set()).add(rec["step_id"])
            elif rtype == "SAGA_COMMITTED":
                st = self.sagas[rec["saga_id"]]
                st.transition("COMMITTED")

        rolled_forward = 0
        aborted = 0
        for sid in sorted(self.sagas):
            st = self.sagas[sid]
            if st.status == "COMMIT_DECIDED":
                done_set = committed_steps.get(sid, set())
                for done in st.completed_steps:
                    if done["step_id"] in done_set:
                        continue
                    step = done["action"]
                    credit_op = f"{sid}:{done['step_id']}:credit"
                    self.wal.append({
                        "type": "STEP_COMMITTED",
                        "saga_id": sid,
                        "step_id": done["step_id"],
                        "hold_op": done["op_id"],
                        "credit_op": credit_op,
                        "to": step["to"],
                        "amount": step["amount"],
                    })
                    self.ledger.commit_hold(done["op_id"])
                    self.ledger.credit(step["to"], step["amount"], credit_op)
                self.wal.append({"type": "SAGA_COMMITTED", "saga_id": sid})
                st.transition("COMMITTED")
                rolled_forward += 1
            elif st.status in ("RUNNING", "COMPENSATING"):
                self._compensate(st, st.error or "presumed_abort_recovery")
                aborted += 1

        committed_total = sum(1 for st in self.sagas.values() if st.status == "COMMITTED")
        aborted_total = sum(1 for st in self.sagas.values() if st.status == "ABORTED")
        return {
            "rolled_forward": rolled_forward,
            "aborted": aborted,
            "committed_total": committed_total,
            "aborted_total": aborted_total,
        }

    def checkpoint(self) -> int:
        finalized = {
            sid: {"status": st.status, "error": st.error}
            for sid, st in self.sagas.items()
            if st.status in ("COMMITTED", "ABORTED")
        }
        active_sids = {
            sid for sid, st in self.sagas.items()
            if st.status not in ("COMMITTED", "ABORTED")
        }
        active_records = [
            rec for _, rec in self.wal.read_records()
            if rec.get("saga_id") in active_sids
        ]
        snap = {"ledger": self.ledger.snapshot(), "finalized_sagas": finalized}
        return self.wal.checkpoint(snap, active_records)
'''

_REF_TB_RECON = r'''import json
from datetime import datetime, timezone

def _parse_utc(ts: str) -> datetime:
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    return datetime.fromisoformat(ts).astimezone(timezone.utc)

def reconcile(files: dict) -> dict:
    cfg = json.loads(files["config.json"].lstrip("\ufeff"))
    fx = json.loads(files["fx_rates.json"].lstrip("\ufeff"))
    t_lo = _parse_utc(cfg["window_start_utc"])
    t_hi = _parse_utc(cfg["window_end_utc"])
    voids = set()
    if "voids.txt" in files:
        for ln in files["voids.txt"].lstrip("\ufeff").splitlines():
            s = ln.strip()
            if s and not s.startswith("#"):
                voids.add(s)
    seen = set()
    net = 0
    valid = 0
    deduped = 0
    for name in sorted(files):
        if not (name.startswith("events_") and name.endswith(".ndjson")):
            continue
        for ln in files[name].lstrip("\ufeff").splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            row = json.loads(s)
            ts = _parse_utc(row["ts"])
            if not (t_lo <= ts < t_hi):
                continue
            if row["charge_id"] in voids:
                continue
            ik = row["idem_key"]
            if ik in seen:
                deduped += 1
                continue
            seen.add(ik)
            usd = int(round(int(row["amount_minor"]) * float(fx[row["currency"]])))
            net += usd if row["kind"] == "CHARGE" else -usd
            valid += 1
    return {"net_usd_cents": net, "valid_events": valid, "deduped": deduped}
'''

_REF_WIRE = r'''#pragma once
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

inline uint64_t compute_mac(const std::string& key, const uint8_t* hdr, const uint8_t* payload, size_t len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (unsigned char b : key) { h ^= b; h *= 0x100000001b3ULL; }
    h ^= 0xFF; h *= 0x100000001b3ULL;
    for (size_t i = 0; i < 6; ++i) { h ^= hdr[i]; h *= 0x100000001b3ULL; }
    for (size_t i = 0; i < len; ++i) { h ^= payload[i]; h *= 0x100000001b3ULL; }
    return h;
}

inline std::vector<uint8_t> encode_frame(const std::string& key, const std::vector<uint8_t>& payload) {
    std::vector<uint8_t> out;
    if (payload.size() > 65536) return out;
    out.reserve(14 + payload.size());
    out.push_back(0xCA); out.push_back(0xFE);
    uint32_t len = static_cast<uint32_t>(payload.size());
    for (int i = 3; i >= 0; --i) out.push_back(static_cast<uint8_t>((len >> (8 * i)) & 0xFF));
    out.insert(out.end(), payload.begin(), payload.end());
    uint64_t tag = compute_mac(key, out.data(), payload.data(), payload.size());
    for (int i = 7; i >= 0; --i) out.push_back(static_cast<uint8_t>((tag >> (8 * i)) & 0xFF));
    return out;
}

inline std::optional<std::vector<uint8_t>> decode_frame(const std::string& key, const std::vector<uint8_t>& buf) {
    if (buf.size() < 14) return std::nullopt;
    if (buf[0] != 0xCA || buf[1] != 0xFE) return std::nullopt;
    uint32_t len = (uint32_t(buf[2]) << 24) | (uint32_t(buf[3]) << 16) | (uint32_t(buf[4]) << 8) | uint32_t(buf[5]);
    if (len > 65536) return std::nullopt;
    if (buf.size() != static_cast<size_t>(len) + 14) return std::nullopt;
    uint64_t exp_tag = compute_mac(key, buf.data(), buf.data() + 6, len);
    uint8_t diff = 0;
    for (int i = 0; i < 8; ++i) {
        uint8_t exp_b = static_cast<uint8_t>((exp_tag >> (56 - 8 * i)) & 0xFF);
        diff |= static_cast<uint8_t>(buf[6 + len + i] ^ exp_b);
    }
    if (diff != 0) return std::nullopt;
    return std::vector<uint8_t>(buf.begin() + 6, buf.begin() + 6 + len);
}

class ReplayGuard {
    bool initialized_ = false;
    uint64_t max_seq_ = 0;
    uint64_t bitmap_ = 0;
public:
    bool check_and_record(uint64_t seq) {
        if (seq == 0) return false;
        if (!initialized_) {
            initialized_ = true;
            max_seq_ = seq;
            bitmap_ = 1ULL;
            return true;
        }
        if (seq > max_seq_) {
            uint64_t shift = seq - max_seq_;
            bitmap_ = (shift >= 64) ? 1ULL : ((bitmap_ << shift) | 1ULL);
            max_seq_ = seq;
            return true;
        }
        uint64_t diff = max_seq_ - seq;
        if (diff >= 64) return false;
        uint64_t mask = 1ULL << diff;
        if (bitmap_ & mask) return false;
        bitmap_ |= mask;
        return true;
    }
};

class StreamDecoder {
    std::vector<uint8_t> buf_;
public:
    std::optional<std::vector<std::vector<uint8_t>>> feed(const std::string& key, const std::vector<uint8_t>& chunk) {
        buf_.insert(buf_.end(), chunk.begin(), chunk.end());
        std::vector<std::vector<uint8_t>> out;
        while (buf_.size() >= 2) {
            if (buf_[0] != 0xCA || buf_[1] != 0xFE) { buf_.clear(); return std::nullopt; }
            if (buf_.size() < 6) break;
            uint32_t len = (uint32_t(buf_[2]) << 24) | (uint32_t(buf_[3]) << 16) | (uint32_t(buf_[4]) << 8) | uint32_t(buf_[5]);
            if (len > 65536) { buf_.clear(); return std::nullopt; }
            size_t total = static_cast<size_t>(len) + 14;
            if (buf_.size() < total) break;
            std::vector<uint8_t> frame(buf_.begin(), buf_.begin() + total);
            auto dec = decode_frame(key, frame);
            if (!dec.has_value()) { buf_.clear(); return std::nullopt; }
            out.push_back(std::move(*dec));
            buf_.erase(buf_.begin(), buf_.begin() + total);
        }
        return out;
    }
};
'''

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
    const float ln2_inv = 1.4426950408889634f;
    float kf = std::floor(x * ln2_inv + 0.5f);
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
            scores[j + 0] = a0; scores[j + 1] = a1; scores[j + 2] = a2; scores[j + 3] = a3;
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
        for (int d = 0; d < D; d += 8) {
            _mm256_storeu_ps(oi + d, _mm256_mul_ps(_mm256_loadu_ps(acc + d), inv));
        }
    }
}
'''

_REF_LORA_V0 = r'''import math

def _solve_wls(Phi, y, w, reg=1e-4):
    n, p = len(Phi), len(Phi[0])
    A = [[0.0] * p for _ in range(p)]
    b = [0.0] * p
    for i in range(n):
        wi = w[i]
        row = Phi[i]
        yi = y[i] * wi
        for a in range(p):
            wa = wi * row[a]
            b[a] += yi * row[a]
            Aa = A[a]
            for c in range(a, p):
                Aa[c] += wa * row[c]
    for a in range(p):
        A[a][a] += reg
        for c in range(a):
            A[a][c] = A[c][a]
    # Gaussian elimination with partial pivoting
    M = [A[i][:] + [b[i]] for i in range(p)]
    for i in range(p):
        piv = max(range(i, p), key=lambda r: abs(M[r][i]))
        M[i], M[piv] = M[piv], M[i]
        pv = M[i][i]
        if abs(pv) < 1e-12:
            continue
        inv = 1.0 / pv
        for c in range(i, p + 1):
            M[i][c] *= inv
        for r in range(p):
            if r != i:
                f = M[r][i]
                if f != 0.0:
                    for c in range(i, p + 1):
                        M[r][c] -= f * M[i][c]
    return [M[i][p] for i in range(p)]

def fit_and_predict(X_train, y_train, X_test):
    n, D = len(X_train), len(X_train[0])
    # Build rich candidate dictionary: linear, sin(2*x_i)*x_j, abs(x_i-x_j), max(0,x_i)*x_j
    def make_cand_cols(X):
        cols = []
        for i in range(D):
            cols.append([row[i] for row in X])
        for i in range(D):
            si = [math.sin(2.0 * row[i]) for row in X]
            hi = [max(0.0, row[i]) for row in X]
            for j in range(D):
                if i == j:
                    continue
                cols.append([si[k] * X[k][j] for k in range(len(X))])
                cols.append([hi[k] * X[k][j] for k in range(len(X))])
        for i in range(D):
            for j in range(i + 1, D):
                cols.append([abs(X[k][i] - X[k][j]) for k in range(len(X))])
        return cols

    cols_tr = make_cand_cols(X_train)
    cols_te = make_cand_cols(X_test)
    # Robust initial residual via clipped y (median +- 3*MAD)
    ys = sorted(y_train)
    med = ys[n // 2]
    mad = sorted(abs(v - med) for v in y_train)[n // 2] * 1.4826 + 1e-6
    inliers = [i for i in range(n) if abs(y_train[i] - med) <= 3.5 * mad]
    res = [y_train[i] - med for i in range(n)]
    selected = []
    w = [1.0 if i in inliers else 0.01 for i in range(n)]
    for step in range(7):
        # Greedy forward selection by robust weighted correlation with residual
        best_c, best_sc = -1, -1.0
        for ci, col in enumerate(cols_tr):
            if ci in selected:
                continue
            num = sum(w[i] * col[i] * res[i] for i in range(n))
            den = math.sqrt(sum(w[i] * col[i] * col[i] for i in range(n)) + 1e-9)
            sc = abs(num) / den
            if sc > best_sc:
                best_sc = sc
                best_c = ci
        selected.append(best_c)
        # IRLS Huber refit on selected + intercept
        Phi = [[1.0] + [cols_tr[c][i] for c in selected] for i in range(n)]
        for _ in range(5):
            coef = _solve_wls(Phi, y_train, w, reg=1e-4)
            res = [y_train[i] - sum(coef[k] * Phi[i][k] for k in range(len(coef))) for i in range(n)]
            ares = sorted(abs(v) for v in res)
            sig = max(0.25, ares[int(0.75 * n)] * 1.4826)
            w = [1.0 if abs(r) <= 1.5 * sig else (1.5 * sig / abs(r)) ** 2 for r in res]
    Phi_te = [[1.0] + [cols_te[c][i] for c in selected] for i in range(len(X_test))]
    return [sum(coef[k] * Phi_te[i][k] for k in range(len(coef))) for i in range(len(X_test))]
'''

_REF_LORA_V1 = r'''import math

def _fit_harm(ts, ys, w_freq):
    # Fit a + b*t + c1*sin(w*t) + d1*cos(w*t) + c2*sin(2*w*t) + d2*cos(2*w*t)
    p = 6
    A = [[0.0] * p for _ in range(p)]
    b = [0.0] * p
    for t, y in zip(ts, ys):
        wt = w_freq * t
        row = [1.0, float(t), math.sin(wt), math.cos(wt), math.sin(2.0 * wt), math.cos(2.0 * wt)]
        for i in range(p):
            b[i] += row[i] * y
            for j in range(i, p):
                A[i][j] += row[i] * row[j]
    for i in range(p):
        A[i][i] += 1e-6
        for j in range(i):
            A[i][j] = A[j][i]
    M = [A[i][:] + [b[i]] for i in range(p)]
    for i in range(p):
        piv = max(range(i, p), key=lambda r: abs(M[r][i]))
        M[i], M[piv] = M[piv], M[i]
        pv = M[i][i]
        inv = 1.0 / pv
        for c in range(i, p + 1): M[i][c] *= inv
        for r in range(p):
            if r != i:
                f = M[r][i]
                for c in range(i, p + 1): M[r][c] -= f * M[i][c]
    coef = [M[i][p] for i in range(p)]
    mse = 0.0
    for t, y in zip(ts, ys):
        wt = w_freq * t
        pred = coef[0] + coef[1] * t + coef[2] * math.sin(wt) + coef[3] * math.cos(wt) + coef[4] * math.sin(2.0 * wt) + coef[5] * math.cos(2.0 * wt)
        mse += (y - pred) ** 2
    return mse / len(ts), coef

def forecast(y_hist, horizon=30):
    n = len(y_hist)
    # 1. Iterative despike: use neighbor interpolation residual |y[i] - 0.5*(y[i-1]+y[i+1])|
    diffs = []
    for i in range(1, n - 1):
        diffs.append(abs(y_hist[i] - 0.5 * (y_hist[i - 1] + y_hist[i + 1])))
    mad_d = sorted(diffs)[len(diffs) // 2] + 0.1
    clean_t, clean_y = [], []
    for i in range(n):
        if i == 0:
            ok = abs(y_hist[0] - y_hist[1]) <= 6.0 * mad_d
        elif i == n - 1:
            ok = abs(y_hist[-1] - y_hist[-2]) <= 6.0 * mad_d
        else:
            ok = abs(y_hist[i] - 0.5 * (y_hist[i - 1] + y_hist[i + 1])) <= 6.0 * mad_d
        if ok:
            clean_t.append(i)
            clean_y.append(y_hist[i])
    # 2. Search harmonic frequency w in [0.28, 0.56] on post-break tail (t >= n - 55)
    tail = [(t, y) for t, y in zip(clean_t, clean_y) if t >= n - 55]
    ts = [t for t, _ in tail]
    ys = [y for _, y in tail]
    best_mse, best_w, best_coef = 1e30, 0.4, None
    for k in range(140):
        w = 0.28 + k * 0.002
        mse, coef = _fit_harm(ts, ys, w)
        if mse < best_mse:
            best_mse, best_w, best_coef = mse, w, coef
    w0 = best_w
    for k in range(-20, 21):
        w = w0 + k * 0.0002
        mse, coef = _fit_harm(ts, ys, w)
        if mse < best_mse:
            best_mse, best_w, best_coef = mse, w, coef
    # Refine on expanded post-break segment
    best_start = n - 55
    for start in range(n - 60, 70, -5):
        sub = [(t, y) for t, y in zip(clean_t, clean_y) if t >= start]
        mse, _ = _fit_harm([t for t, _ in sub], [y for _, y in sub], best_w)
        if mse < best_mse * 2.5 + 0.05:
            best_start = start
        else:
            break
    sub = [(t, y) for t, y in zip(clean_t, clean_y) if t >= best_start]
    ts, ys = [t for t, _ in sub], [y for _, y in sub]
    w0 = best_w
    best_mse = 1e30
    for k in range(-25, 26):
        w = w0 + k * 0.0001
        mse, coef = _fit_harm(ts, ys, w)
        if mse < best_mse:
            best_mse, best_w, best_coef = mse, w, coef
    c = best_coef
    out = []
    for t in range(n, n + horizon):
        wt = best_w * t
        out.append(c[0] + c[1] * t + c[2] * math.sin(wt) + c[3] * math.cos(wt) + c[4] * math.sin(2.0 * wt) + c[5] * math.cos(2.0 * wt))
    return out
'''


@unittest.skip("Retired v4.0 binary families; active v5.0 continuous optimization suite is tested in tests/test_v5_opt_suite.py")
class TestV4FrontierSuite(unittest.TestCase):
    def test_v5_suite_parity_and_56_tasks(self):
        ext = list(generate("extreme", seed=42, pairs=1))
        cal = list(generate("extreme-cal", seed=42, pairs=1))
        self.assertEqual(len(ext), 56)
        self.assertEqual(len(cal), 56)
        self.assertEqual(len({c["domain"] for c in ext}), 28)
        self.assertEqual(len({c["domain"] for c in cal}), 28)
        self.assertFalse({c["domain"] for c in ext} & {c["domain"] for c in cal})

    def test_v4_pillar1_science_and_pillar4_vision_golds(self):
        ext = list(generate("extreme", seed=42, pairs=1))
        for c in ext:
            if c["kind"] == "json":
                self.assertTrue(grade(c, json.dumps(c["gold"])), f"gold failed for {c['domain']} v{c['variant']}")
                self.assertFalse(grade(c, "{}"), f"empty dict passed for {c['domain']}")
            if c["category"] == "multimodal":
                self.assertTrue(c.get("images") and c["images"][0].startswith("data:image/png;base64,iVBORw0KGgo"))

    def test_v4_pillar2_agent_repos_starters_fail_and_references_pass(self):
        ext = list(generate("extreme", seed=42, pairs=1))
        refs = {
            ("fc_mvcc_btree", 0): {"mvcc.hpp": _REF_MVCC},
            ("fc_ssa_compiler", 0): {"ssa.rs": _REF_RUST_SSA},
            ("fc_raft_consensus", 0): {"raft.go": _REF_GO_RAFT},
            ("tb_distributed_saga", 0): {
                "wal.py": _REF_SAGA_WAL,
                "ledger.py": _REF_SAGA_LEDGER,
                "state_machine.py": _REF_SAGA_SM,
                "coordinator.py": _REF_SAGA_COORD,
            },
            ("tb_distributed_saga", 1): {
                "wal.py": _REF_SAGA_WAL,
                "ledger.py": _REF_SAGA_LEDGER,
                "state_machine.py": _REF_SAGA_SM,
                "coordinator.py": _REF_SAGA_COORD,
            },
            ("ml_flash_attn_cpp", 0): {"attn.hpp": _REF_FLASH_ATTN},
            ("ml_lora_svd_opt", 0): {"opt.py": _REF_LORA_V0},
            ("ml_lora_svd_opt", 1): {"opt.py": _REF_LORA_V1},
        }
        for (dom, var), file_map in refs.items():
            case = [c for c in ext if c["domain"] == dom and c["variant"] == var][0]
            ws_bad = AgentWorkspace(case["spec"])
            res_bad = ws_bad.grade_final()
            self.assertFalse(res_bad.get("ok"), f"starter unexpectedly passed for {dom}[{var}]: {res_bad}")
            ws_ok = AgentWorkspace(case["spec"])
            for fname, code in file_map.items():
                wr = ws_ok.dispatch("write_file", {"path": fname, "content": code})
                self.assertTrue(wr.get("ok"), f"write_file failed for {dom}[{var}] {fname}: {wr}")
            vis_ok = ws_ok.dispatch("run_check", {})
            self.assertTrue(vis_ok.get("ok"), f"visible check failed for {dom}[{var}]: {vis_ok}")
            res_ok = ws_ok.grade_final()
            self.assertTrue(res_ok.get("ok"), f"reference failed for {dom}[{var}]: {res_ok}")

    def test_v4_pillar2_single_turn_polyglot_references(self):
        ext = list(generate("extreme", seed=42, pairs=1))
        for dom, var, ref in (
            ("fc_ts_typechecker", 0, _REF_TS_SUBTYPE),
            ("fc_sql_mvcc_window", 0, _REF_SQL_FIFO),
            ("fc_sql_mvcc_window", 1, _REF_SQL_SCC),
            ("fc_py_jit_vm", 0, _REF_PY_VM),
            ("fc_py_jit_vm", 1, _REF_PY_VM),
        ):
            case = [c for c in ext if c["domain"] == dom and c["variant"] == var][0]
            res = evaluate_code(case, ref)
            self.assertTrue(res.get("ok"), f"reference failed for {dom}[{var}]: {res}")

    def test_v5_hardened_briefcase_and_omniscience(self):
        ext = list(generate("extreme", seed=42, pairs=1))
        cal = list(generate("extreme-cal", seed=42, pairs=1))
        for cases, pref in ((ext, ""), (cal, "cal_")):
            for dom in (pref + "aa_briefcase_audit", pref + "aa_omniscience_cal"):
                pair = [x for x in cases if x["domain"] == dom]
                for c in pair:
                    self.assertTrue(grade(c, json.dumps(c["gold"])), f"gold failed for {dom}[{c['variant']}]")
                    if "briefcase" in dom:
                        self.assertEqual(len(c["gold"]["final_usd"]), 5)
                        self.assertEqual(len(c["gold"]["contradiction_pairs"]), 3)
                        self.assertEqual(c["gold"]["total_usd"], sum(c["gold"]["final_usd"].values()))
                    else:
                        self.assertEqual(len(c["gold"]), 16)
                        self.assertEqual(sum(1 for v in c["gold"].values() if v == "ABSTAIN"), 8)
                        self.assertEqual(sum(1 for v in c["gold"].values() if isinstance(v, int)), 8)
                # Ensure v0 and v1 do not couple onto the same RNG stream
                if "briefcase" in dom:
                    self.assertNotEqual(pair[0]["gold"]["total_usd"], pair[1]["gold"]["total_usd"])
                else:
                    self.assertNotEqual(pair[0]["gold"], pair[1]["gold"])


if __name__ == "__main__":
    unittest.main()
