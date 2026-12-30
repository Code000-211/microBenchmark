"""v5.0 Pure Continuous-Quality Optimization Suite — Part 2: Compression, Algorithms, Compilers & Systems.

6 families (12 tasks = 1,200 max points) in `extreme` + 6 disjoint mirror families in `extreme_cal`:
5. `opt_lossless_codec`  / `cal_opt_lossless_codec`  (systems, Python `agent_repo`: Zero-dep Lossless Compression)
6. `opt_combinatorial`   / `cal_opt_combinatorial`   (algorithms, Python `agent_repo`: CVRPTW + MoE GPU Placement)
7. `opt_rust_graph_sat`  / `cal_opt_rust_graph_sat`  (algorithms, Rust `agent_repo`: Max-3SAT + Balanced Min-Bisection)
8. `opt_go_scheduler`    / `cal_opt_go_scheduler`    (systems, Go `agent_repo`: LLM Batch + Prefix-Cache Scheduler)
9. `opt_vm_superopt`     / `cal_opt_vm_superopt`     (compilers, Python `ml_eval` 1-turn: Register IR Cycle Superopt)
10. `opt_ts_ast_opt`     / `cal_opt_ts_ast_opt`      (compilers, TypeScript `ts_exec` 1-turn: Expression AST Optimizer)

All 6 families (12 tasks) are 100% HARDWARE-INDEPENDENT & DETERMINISTIC!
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
# 5. Zero-Dependency Lossless Codec (`systems`, Python, 100% HW-independent!)
# =====================================================================

_CODEC_STARTER = r'''"""Starter raw passthrough codec (ratio <= 1.0 -> 0.0 pts)."""

def compress(data: bytes) -> bytes:
    """Losslessly compress arbitrary bytes using pure Python stdlib (NO zlib/gzip/bz2/lzma)."""
    return b"\x00" + bytes(data)

def decompress(blob: bytes) -> bytes:
    """Exact inverse of compress(data)."""
    return bytes(blob[1:])
'''


def _codec_harness(seed: int, kind: int) -> str:
    return f"""import json, math, random, time
import codec

rng = random.Random({seed})
if {kind} == 0:
    # Realistic heterogeneous JSON-lines telemetry log (~22 KB): mixed event schemas,
    # hex trace IDs, varying float latencies, diverse error/metric payloads (not trivial 35x schema!)
    hosts = ["gpu-01", "gpu-02", "gpu-03", "gpu-04", "gpu-05", "gpu-06"]
    svcs = ["radiance-dec", "radiance-pf", "kv-router", "spec-draft", "sched-d", "metrics"]
    lvls = ["INFO", "INFO", "WARN", "DEBUG", "ERROR"]
    msgs = [
        "batch_commit", "kv_evict_lru", "spec_reject_tree", "prefill_chunk_split",
        "hip_graph_capture_ok", "hc_wire_sync", "queue_watermark_high", "cache_prefix_hit",
    ]
    hex_chars = "0123456789abcdef"
    lines = []
    ts = 1798500000123
    for i in range(155):
        ts += rng.randrange(3, 470)
        rid = "".join(rng.choice(hex_chars) for _ in range(8))
        ev_type = rng.randrange(4)
        rec = {{
            "ts": ts,
            "id": rid,
            "h": rng.choice(hosts),
            "s": rng.choice(svcs),
            "l": rng.choice(lvls),
        }}
        if ev_type == 0:
            rec["tps"] = round(rng.uniform(42.0, 218.0), 2)
            rec["lat_ms"] = round(rng.uniform(4.2, 88.9), 2)
            rec["b"] = rng.choice([1, 2, 4, 6, 8, 12, 16, 24])
        elif ev_type == 1:
            rec["kv_pct"] = round(rng.uniform(12.0, 98.5), 1)
            rec["evicted"] = rng.randrange(0, 512)
            rec["msg"] = rng.choice(msgs)
        elif ev_type == 2:
            rec["acc_len"] = round(rng.uniform(1.1, 4.9), 2)
            rec["draft_tok"] = rng.randrange(2, 16)
            rec["tag"] = f"r{{rng.randrange(10,99)}}-c{{rng.randrange(1,9)}}"
        else:
            rec["code"] = rng.choice([200, 200, 429, 503, 504])
            rec["msg"] = rng.choice(msgs) + ":" + "".join(rng.choice(hex_chars) for _ in range(4))
        lines.append(json.dumps(rec, separators=(",", ":")))
    data = ("\\n".join(lines) + "\\n").encode("utf-8")
else:
    # Markov-correlated quantized-weight + repeated-block bytecode stream (~20 KB)
    buf = bytearray()
    cur = 128
    templates = [bytes([rng.randrange(0, 16) for _ in range(16)]) for _ in range(12)]
    for i in range(1250):
        if rng.random() < 0.38:
            buf.extend(rng.choice(templates))
        else:
            for _ in range(16):
                cur = max(0, min(255, cur + rng.choice([-2, -1, -1, 0, 0, 0, 0, 1, 1, 2])))
                buf.append(cur)
    data = bytes(buf)

t0 = time.monotonic()
blob = codec.compress(data)
out = codec.decompress(blob) if isinstance(blob, (bytes, bytearray)) else None
dt = time.monotonic() - t0

if not isinstance(blob, (bytes, bytearray)) or out != data or dt > 2.5:
    err = f"roundtrip_or_timeout: exact={{out == data}}, sec={{round(dt, 3)}}"
    print(json.dumps({{"ok": False, "score": 0.0, "passed": 0, "total": 2, "error": err}}))
else:
    ratio = len(data) / max(1, len(blob))
    exp_p = 0.55 if {kind} == 0 else 0.70
    score = round(100.0 * (1.0 - ratio ** (-exp_p)), 2) if ratio > 1.01 else 0.0
    ok = score > 0.0
    print(json.dumps({{
        "ok": ok, "score": score, "passed": 2 if ok else 1, "total": 2,
        "raw_bytes": len(data), "comp_bytes": len(blob), "ratio": round(ratio, 3),
        "sec": round(dt, 3), "metric_name": "compression_x", "metric_value": round(ratio, 3),
    }}))
"""


def _make_opt_codec(r, b, cal=False):
    tag = ("cal-" if cal else "") + ("json-telemetry" if b == 0 else "markov-bytes")
    vis_seed = (2120 if cal else 2110) + b
    hid_seed = (2220 if cal else 2210) + b
    exp_txt = "0.55" if b == 0 else "0.70"
    prompt = (
        f"Continuous Optimization [0–100 pts] — Zero-Dependency Lossless Compression Codec (`codec.py`, {tag}, 100% HW-independent):\n"
        "Implement `compress(data: bytes) -> bytes` and `decompress(blob: bytes) -> bytes` in `codec.py` using pure Python stdlib (`zlib`, `gzip`, `bz2`, `lzma` are FORBIDDEN!).\n"
        "- **Hard gate:** Exact lossless roundtrip `decompress(compress(data)) == data` on unseen hidden ~20–22 KB streams within `2.5s` (else `0.0` pts).\n"
        f"- **Continuous Score (0–100 pts):** `100 * (1 - ratio^(-{exp_txt}))` where `ratio = len(data) / len(blob)`.\n"
        "- High-scoring ideas: fast hash-table LZ77/LZSS + Huffman / canonical prefix coding or rANS/range coder, BWT+MTF+RLE, delta/context preprocessing.\n"
        "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` (max 5 turns)."
    )
    spec = {
        "lang": "python", "mode": "ml_eval", "scoring": "points", "solution_file": "codec.py",
        "files": {"codec.py": ("# [cal]\n" if cal else "") + _CODEC_STARTER},
        "editable": ["codec.py"],
        "forbidden_modules": ("zlib", "gzip", "bz2", "lzma"),
        "visible_harness": _codec_harness(vis_seed, b),
        "hidden_harness": _codec_harness(hid_seed, b),
        "visible_tests": 2, "total_tests": 2, "max_agent_turns": 5,
    }
    return dict(kind="agent_repo", prompt=prompt, gold=None, spec=spec)


@_reg("extreme", "opt_lossless_codec", "python_backend", "systems", "python")
def opt_lossless_codec(r, b, d):
    return _make_opt_codec(r, b, cal=False)


@_reg("extreme_cal", "cal_opt_lossless_codec", "python_backend", "systems", "python")
def cal_opt_lossless_codec(r, b, d):
    return _make_opt_codec(r, b, cal=True)


# =====================================================================
# 6. NP-Hard Combinatorial Optimization (`algorithms`, Python, 100% HW-independent!)
# =====================================================================

_VRPTW_STARTER = r'''"""Starter nearest-neighbor greedy VRPTW solver (strong baseline -> scores 0.0 pts)."""
import math

def solve_vrptw(depot, customers, capacity, vehicle_cost):
    """Return list of routes, where each route is a list of customer indices (0..N-1).
    depot = (x, y); customers[i] = (x, y, demand, ready_time, due_time, service_time).
    Travel time == Euclidean distance. Waiting is allowed if arriving before ready_time.
    Must arrive at every customer <= due_time and respect sum(demand) <= capacity per route.
    Objective: minimize len(routes) * vehicle_cost + sum(route Euclidean distances returning to depot)."""
    unvisited = set(range(len(customers)))
    routes = []
    while unvisited:
        rt = []
        pos = depot
        t = 0.0
        load = 0
        while True:
            best = None
            best_score = 1e18
            for i in unvisited:
                x, y, dem, ready, due, svc = customers[i]
                if load + dem > capacity:
                    continue
                d = math.hypot(pos[0] - x, pos[1] - y)
                arr = max(t + d, ready)
                if arr <= due + 1e-9:
                    sc = d + 0.35 * max(0.0, ready - (t + d))
                    if sc < best_score:
                        best_score = sc
                        best = (i, x, y, dem, arr + svc)
            if best is None:
                break
            i, x, y, dem, nt = best
            rt.append(i)
            unvisited.remove(i)
            pos = (x, y)
            load += dem
            t = nt
        routes.append(rt)
    return routes
'''

_MOE_PLACE_STARTER = r'''"""Starter Greedy-LPT load-balanced MoE expert placement (scores 0.0 pts)."""

def place_experts(affinity, loads, num_gpus):
    """Assign each expert i in 0..E-1 to a GPU in 0..num_gpus-1 with EXACTLY E // num_gpus experts per GPU.
    Two-node GPU topology: GPUs 0..(G/2-1) on Node 0, GPUs (G/2)..(G-1) on Node 1.
      inter_mult(g1, g2) = 0.0 if g1 == g2 else (1.0 if same node else 2.5).
    Minimize: sum_{i<j} inter_mult(gpu[i], gpu[j]) * affinity[i][j]
            + 2.0 * sum_g (gpu_load[g] - mean_load)^2 / mean_load."""
    E = len(loads)
    per_gpu = E // num_gpus
    counts = [0] * num_gpus
    gloads = [0.0] * num_gpus
    assign = [0] * E
    for i in sorted(range(E), key=lambda k: (-loads[k], k)):
        g = min((x for x in range(num_gpus) if counts[x] < per_gpu), key=lambda x: (gloads[x], x))
        assign[i] = g
        counts[g] += 1
        gloads[g] += loads[i]
    return assign
'''


def _vrptw_harness(seed: int, N: int) -> str:
    return f"""import json, math, random, time
import solver

rng = random.Random({seed})
N = {N}
depot = (50.0, 50.0)
capacity = 65
vehicle_cost = 55.0
# Harder mixed clustered + scattered customers with tighter time windows
centers = [(rng.uniform(10, 90), rng.uniform(10, 90)) for _ in range(7)]
customers = []
for i in range(N):
    if i % 4 == 0:
        x, y = rng.uniform(4, 96), rng.uniform(4, 96)
    else:
        cx, cy = centers[i % len(centers)]
        x = max(0.0, min(100.0, cx + rng.gauss(0.0, 9.0)))
        y = max(0.0, min(100.0, cy + rng.gauss(0.0, 9.0)))
    dem = rng.randrange(6, 18)
    d0 = math.hypot(x - depot[0], y - depot[1])
    ready = round(d0 + rng.uniform(0.0, 155.0), 2)
    due = round(ready + rng.uniform(24.0, 65.0), 2)
    svc = 8.0
    customers.append((round(x, 2), round(y, 2), dem, ready, due, svc))

def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def eval_routes(routes):
    if not isinstance(routes, list):
        return None
    seen = set()
    total = 0.0
    for rt in routes:
        if not isinstance(rt, list) or not rt:
            return None
        load = 0
        t = 0.0
        pos = depot
        for idx in rt:
            if not isinstance(idx, int) or idx < 0 or idx >= N or idx in seen:
                return None
            seen.add(idx)
            x, y, dem, ready, due, svc = customers[idx]
            load += dem
            if load > capacity:
                return None
            d = dist(pos, (x, y))
            total += d
            t = max(t + d, ready)
            if t > due + 1e-6:
                return None
            t += svc
            pos = (x, y)
        total += dist(pos, depot)
        total += vehicle_cost
    if len(seen) != N:
        return None
    return total

def greedy_baseline():
    unvisited = set(range(N))
    routes = []
    while unvisited:
        rt = []
        pos = depot
        t = 0.0
        load = 0
        while True:
            best = None
            best_score = 1e18
            for i in unvisited:
                x, y, dem, ready, due, svc = customers[i]
                if load + dem > capacity:
                    continue
                d = dist(pos, (x, y))
                arr = max(t + d, ready)
                if arr <= due + 1e-9:
                    sc = d + 0.35 * max(0.0, ready - (t + d))
                    if sc < best_score:
                        best_score = sc
                        best = (i, x, y, dem, arr + svc)
            if best is None:
                break
            i, x, y, dem, nt = best
            rt.append(i)
            unvisited.remove(i)
            pos = (x, y)
            load += dem
            t = nt
        routes.append(rt)
    return routes

cost_starter = eval_routes(greedy_baseline())
min_veh = math.ceil(sum(c[2] for c in customers) / capacity)
pts = [depot] + [(c[0], c[1]) for c in customers]
nn_lb = 0.0
for i in range(1, N + 1):
    ds = sorted(dist(pts[i], pts[j]) for j in range(N + 1) if j != i)
    nn_lb += 0.5 * (ds[0] + ds[1])
cost_lb = min_veh * vehicle_cost + nn_lb

t0 = time.monotonic()
routes = solver.solve_vrptw(depot, list(customers), capacity, vehicle_cost)
dt = time.monotonic() - t0
cost = eval_routes(routes) if dt <= 2.0 else None
if cost is None:
    print(json.dumps({{"ok": False, "score": 0.0, "passed": 0, "total": 2, "error": f"infeasible_or_timeout: sec={{round(dt,3)}}"}}))
else:
    ratio = cost_starter / max(1e-6, cost)
    score = round(100.0 * (1.0 - ratio ** (-4.0)), 2) if ratio > 1.002 else 0.0
    ok = score > 0.0
    print(json.dumps({{
        "ok": ok, "score": score, "passed": 2 if ok else 1, "total": 2,
        "cost": round(cost, 2), "starter_cost": round(cost_starter, 2), "ratio": round(ratio, 3),
        "vehicles": len(routes), "sec": round(dt, 3), "metric_name": "vrptw_cost", "metric_value": round(cost, 2),
    }}))
"""


def _moe_place_harness(seed: int, E: int, G: int) -> str:
    return f"""import json, math, random, time
import solver

rng = random.Random({seed})
E, G = {E}, {G}
per_gpu = E // G
half_g = G // 2
# Hard overlapping 5-community co-activation affinity + 2-node NVLink (1.0x) vs InfiniBand (2.5x) penalty!
# No trivial 1-to-1 planted GPU clusters!
perm = list(range(E))
rng.shuffle(perm)
c1 = {{exp_id: (idx * 5) // E for idx, exp_id in enumerate(perm)}}
perm2 = list(range(E))
rng.shuffle(perm2)
c2 = {{exp_id: (idx * 4) // E for idx, exp_id in enumerate(perm2)}}
affinity = [[0.0] * E for _ in range(E)]
for i in range(E):
    for j in range(i + 1, E):
        w = 0.0
        if c1[i] == c1[j] and rng.random() < 0.55:
            w += rng.uniform(8.0, 18.0)
        if c2[i] == c2[j] and rng.random() < 0.35:
            w += rng.uniform(4.0, 10.0)
        if rng.random() < 0.14:
            w += rng.uniform(1.0, 4.0)
        w = round(w, 2)
        affinity[i][j] = affinity[j][i] = w
loads = [round(30.0 + (rng.random() ** 2.2) * 240.0, 2) for _ in range(E)]
mean_load = sum(loads) / G

def eval_assign(assign):
    if not isinstance(assign, list) or len(assign) != E:
        return None
    counts = [0] * G
    gloads = [0.0] * G
    for i, g in enumerate(assign):
        if not isinstance(g, int) or g < 0 or g >= G:
            return None
        counts[g] += 1
        gloads[g] += loads[i]
    if any(c != per_gpu for c in counts):
        return None
    comm = 0.0
    for i in range(E):
        gi = assign[i]
        ni = gi // half_g
        row = affinity[i]
        for j in range(i + 1, E):
            gj = assign[j]
            if gi != gj:
                w = row[j]
                if w > 0.0:
                    comm += w * (1.0 if ni == (gj // half_g) else 2.5)
    imb = sum((gl - mean_load) ** 2 for gl in gloads) / mean_load
    return comm + 2.0 * imb

# Strong Greedy-LPT load-balanced baseline (matches starter -> 0.0 pts!)
counts_b = [0] * G
gloads_b = [0.0] * G
base_assign = [0] * E
for i in sorted(range(E), key=lambda k: (-loads[k], k)):
    g = min((x for x in range(G) if counts_b[x] < per_gpu), key=lambda x: (gloads_b[x], x))
    base_assign[i] = g
    counts_b[g] += 1
    gloads_b[g] += loads[i]
cost_starter = eval_assign(base_assign)

t0 = time.monotonic()
assign = solver.place_experts([row[:] for row in affinity], list(loads), G)
dt = time.monotonic() - t0
cost = eval_assign(assign) if dt <= 2.0 else None
if cost is None:
    print(json.dumps({{"ok": False, "score": 0.0, "passed": 0, "total": 2, "error": f"invalid_or_timeout: sec={{round(dt,3)}}"}}))
else:
    ratio = cost_starter / max(1e-6, cost)
    score = round(100.0 * (1.0 - ratio ** (-1.6)), 2) if ratio > 1.005 else 0.0
    ok = score > 0.0
    print(json.dumps({{
        "ok": ok, "score": score, "passed": 2 if ok else 1, "total": 2,
        "cost": round(cost, 2), "starter_cost": round(cost_starter, 2), "ratio": round(ratio, 3),
        "sec": round(dt, 3), "metric_name": "moe_cost", "metric_value": round(cost, 2),
    }}))
"""


def _make_opt_combinatorial(r, b, cal=False):
    tag = ("cal-" if cal else "") + ("vrptw-60" if b == 0 else "moe-2node-80")
    if b == 0:
        N = 54 if cal else 60
        prompt = (
            f"Continuous Optimization [0–100 pts] — Capacitated Vehicle Routing with Time Windows (`solver.py`, {tag}, 100% HW-independent):\n"
            f"Implement `solve_vrptw(depot, customers, capacity, vehicle_cost) -> list[list[int]]` in `solver.py` for `{N}` mixed clustered/scattered customers with tight time windows (pure Python stdlib).\n"
            "- **Hard gate:** Visit every customer exactly once, respect capacity & `arrival <= due_time` (waiting allowed before `ready_time`), runtime `<= 2.0s`.\n"
            "- **Continuous Score (0–100 pts):** `100 * (1 - (cost_greedy / cost)^(-4.0))` above the **Nearest-Neighbor Greedy starter** (`0.0` pts; relocate/2-opt/swap ~40–58; ALNS / Ruin-and-Recreate / Or-opt / Guided Local Search ~65–82 pts).\n"
            "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` (max 5 turns)."
        )
        spec = {
            "lang": "python", "mode": "ml_eval", "scoring": "points", "solution_file": "solver.py",
            "files": {"solver.py": ("# [cal]\n" if cal else "") + _VRPTW_STARTER}, "editable": ["solver.py"],
            "visible_harness": _vrptw_harness(2320 if cal else 2310, 40),
            "hidden_harness": _vrptw_harness(2420 if cal else 2410, N),
            "visible_tests": 2, "total_tests": 2, "max_agent_turns": 5,
        }
    else:
        E, G = (72, 8) if cal else (80, 8)
        prompt = (
            f"Continuous Optimization [0–100 pts] — 2-Node Topology-Aware LLM MoE Expert-to-GPU Placement (`solver.py`, {tag}, 100% HW-independent):\n"
            f"Implement `place_experts(affinity, loads, num_gpus) -> list[int]` in `solver.py` assigning `{E}` experts evenly across `{G}` GPUs (`{E//G}`/GPU) arranged as **2 nodes of `{G//2}` GPUs**.\n"
            "- **2-Node Communication Cost:** Intra-node cross-GPU traffic (`g1 // (G/2) == g2 // (G/2)`) costs `1.0 × affinity[i][j]`; **inter-node** traffic costs **`2.5 × affinity[i][j]`**!\n"
            "- Minimize `topology_comm_cost + 2.0 * sum_g (gpu_load[g] - mean_load)^2 / mean_load`.\n"
            "- **Hard gate:** Exact balanced partition within `2.0s`.\n"
            "- **Continuous Score (0–100 pts):** `100 * (1 - (cost_LPT / cost)^(-1.6))` above the **Greedy-LPT starter** (`0.0` pts; hierarchical node-then-GPU Kernighan-Lin / Tabu / SA / 3-cycle swaps push `65–82+` pts).\n"
            "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` (max 5 turns)."
        )
        spec = {
            "lang": "python", "mode": "ml_eval", "scoring": "points", "solution_file": "solver.py",
            "files": {"solver.py": ("# [cal]\n" if cal else "") + _MOE_PLACE_STARTER}, "editable": ["solver.py"],
            "visible_harness": _moe_place_harness(2520 if cal else 2510, 48, 8),
            "hidden_harness": _moe_place_harness(2620 if cal else 2610, E, G),
            "visible_tests": 2, "total_tests": 2, "max_agent_turns": 5,
        }
    return dict(kind="agent_repo", prompt=prompt, gold=None, spec=spec)


@_reg("extreme", "opt_combinatorial", "python_backend", "algorithms", "python")
def opt_combinatorial(r, b, d):
    return _make_opt_combinatorial(r, b, cal=False)


@_reg("extreme_cal", "cal_opt_combinatorial", "python_backend", "algorithms", "python")
def cal_opt_combinatorial(r, b, d):
    return _make_opt_combinatorial(r, b, cal=True)


# =====================================================================
# 7. Safe Rust Max-3SAT & Balanced Graph Min-Bisection (`algorithms`, 100% HW-independent!)
# =====================================================================

_RUST_MAXSAT_STARTER = r'''#![forbid(unsafe_code)]

/// Weighted Max-3SAT Optimizer (Hard Overconstrained Phase-Transition Regime):
///   `n_vars`: number of Boolean variables (1-indexed literals: +v means x[v-1]=true, -v means x[v-1]=false).
///   `clauses`: slice of `(a, b, c, weight)` weighted 3-literal clauses.
/// Return `Vec<bool>` of length `n_vars` minimizing the total weight of UNSATISFIED clauses.
/// Starter (all false) = 0.0 pts; score = 100 * (1 - (unsat_base / max(1, unsat_cand))^(-0.65)).
pub fn solve_maxsat(n_vars: usize, clauses: &[(i32, i32, i32, u64)]) -> Vec<bool> {
    let _ = clauses;
    vec![false; n_vars]
}
'''


def _rust_maxsat_harness(seed: int, n_vars: int, n_clauses: int) -> str:
    return rf'''
mod opt;
use opt::solve_maxsat;

fn main() {{
    let mut st: u64 = {seed}u64;
    let mut nxt = || -> u64 {{
        st ^= st << 13; st ^= st >> 7; st ^= st << 17; st
    }};
    let n: usize = {n_vars};
    let mut clauses: Vec<(i32, i32, i32, u64)> = Vec::with_capacity({n_clauses});
    let mut total_w: u64 = 0;
    let mut base_unsat: u64 = 0;
    // Hard overconstrained random 3-SAT (M/N = 7.0, NO planted solution) with skewed Zipf-like weights
    for _ in 0..{n_clauses} {{
        let v1 = (nxt() as usize % n) + 1;
        let mut v2 = (nxt() as usize % n) + 1;
        while v2 == v1 {{ v2 = (nxt() as usize % n) + 1; }}
        let mut v3 = (nxt() as usize % n) + 1;
        while v3 == v1 || v3 == v2 {{ v3 = (nxt() as usize % n) + 1; }}
        let l1 = if (nxt() & 1) == 1 {{ v1 as i32 }} else {{ -(v1 as i32) }};
        let l2 = if (nxt() & 1) == 1 {{ v2 as i32 }} else {{ -(v2 as i32) }};
        let l3 = if (nxt() & 1) == 1 {{ v3 as i32 }} else {{ -(v3 as i32) }};
        let r = nxt() % 100;
        let w = if r < 10 {{ 30 + (nxt() % 70) }} else if r < 35 {{ 8 + (nxt() % 20) }} else {{ 1 + (nxt() % 6) }};
        total_w += w;
        // All-false starter leaves clause unsatisfied iff all 3 literals are positive
        if l1 > 0 && l2 > 0 && l3 > 0 {{ base_unsat += w; }}
        clauses.push((l1, l2, l3, w));
    }}
    let sol = solve_maxsat(n, &clauses);
    if sol.len() != n {{
        println!("{{{{\"ok\":false,\"score\":0.0,\"passed\":0,\"total\":2,\"error\":\"bad_len\"}}}}");
        return;
    }}
    let mut unsat_w: u64 = 0;
    for &(a, b, c, w) in &clauses {{
        let ev = |lit: i32| -> bool {{
            let idx = (lit.unsigned_abs() as usize) - 1;
            if lit > 0 {{ sol[idx] }} else {{ !sol[idx] }}
        }};
        if !(ev(a) || ev(b) || ev(c)) {{ unsat_w += w; }}
    }}
    let ratio = (base_unsat.max(1) as f64) / (unsat_w.max(1) as f64);
    let score = if ratio > 1.01 {{
        ((100.0 * (1.0 - ratio.powf(-0.45))) * 100.0).round() / 100.0
    }} else {{
        0.0
    }};
    let ok = score > 0.0;
    println!(
        "{{{{\"ok\":{{}},\"score\":{{:.2}},\"passed\":{{}},\"total\":2,\"unsat_w\":{{}},\"base_unsat\":{{}},\"total_w\":{{}},\"metric_name\":\"unsat_reduction_x\",\"metric_value\":{{:.3}}}}}}",
        ok, score, if ok {{ 2 }} else {{ 1 }}, unsat_w, base_unsat, total_w, ratio
    );
}}
'''


_RUST_MINCUT_STARTER = r'''#![forbid(unsafe_code)]

/// Balanced Graph Min-Bisection (Hard Multi-Community + Bridge Weighted Graph):
///   `n`: even number of vertices (0..n-1).
///   `edges`: weighted undirected edges `(u, v, weight)`.
/// Return `Vec<bool>` of length `n` with EXACTLY `n / 2` `true` and `n / 2` `false`,
/// minimizing the total weight of edges crossing between `true` and `false` partitions.
/// Starter (alternating split) = 0.0 pts; score = 100 * (1 - (base_cut / max(1, cut))^(-1.15)).
pub fn min_bisection(n: usize, edges: &[(usize, usize, u64)]) -> Vec<bool> {
    let _ = edges;
    (0..n).map(|i| i % 2 == 0).collect()
}
'''


def _rust_mincut_harness(seed: int, n_verts: int) -> str:
    return rf'''
mod opt;
use opt::min_bisection;

fn main() {{
    let mut st: u64 = {seed}u64;
    let mut nxt = || -> u64 {{
        st ^= st << 13; st ^= st >> 7; st ^= st << 17; st
    }};
    let n: usize = {n_verts};
    let mut perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {{
        let j = (nxt() as usize) % (i + 1);
        perm.swap(i, j);
    }}
    // 6 overlapping communities + inter-community bridges + random background edges (NO trivial 2-cluster cut!)
    let mut comm = vec![0usize; n];
    for i in 0..n {{ comm[perm[i]] = (i * 6) / n; }}

    let mut edges: Vec<(usize, usize, u64)> = Vec::new();
    let mut base_cut: u64 = 0;
    for u in 0..n {{
        for v in (u + 1)..n {{
            let cu = comm[u];
            let cv = comm[v];
            let p = nxt() % 1000;
            let w_opt = if cu == cv && p < 220 {{
                Some(5 + (nxt() % 16))
            }} else if ((cu + 1) % 6 == cv || (cv + 1) % 6 == cu) && p < 85 {{
                Some(3 + (nxt() % 10))
            }} else if p < 28 {{
                Some(1 + (nxt() % 6))
            }} else {{
                None
            }};
            if let Some(w) = w_opt {{
                edges.push((u, v, w));
                if (u % 2 == 0) != (v % 2 == 0) {{ base_cut += w; }}
            }}
        }}
    }}
    let sol = min_bisection(n, &edges);
    let trues = sol.iter().filter(|&&b| b).count();
    if sol.len() != n || trues != n / 2 {{
        println!("{{{{\"ok\":false,\"score\":0.0,\"passed\":0,\"total\":2,\"error\":\"unbalanced_or_bad_len\"}}}}");
        return;
    }}
    let mut cut: u64 = 0;
    for &(u, v, w) in &edges {{
        if sol[u] != sol[v] {{ cut += w; }}
    }}
    let ratio = (base_cut.max(1) as f64) / (cut.max(1) as f64);
    let score = if ratio > 1.01 {{
        ((100.0 * (1.0 - ratio.powf(-0.90))) * 100.0).round() / 100.0
    }} else {{
        0.0
    }};
    let ok = score > 0.0;
    println!(
        "{{{{\"ok\":{{}},\"score\":{{:.2}},\"passed\":{{}},\"total\":2,\"cut\":{{}},\"base_cut\":{{}},\"metric_name\":\"cut_reduction_x\",\"metric_value\":{{:.3}}}}}}",
        ok, score, if ok {{ 2 }} else {{ 1 }}, cut, base_cut, ratio
    );
}}
'''


def _make_opt_rust(r, b, cal=False):
    tag = ("cal-" if cal else "") + ("max-3sat" if b == 0 else "min-bisection")
    if b == 0:
        n_v, n_c = (216, 1512) if cal else (240, 1680)
        prompt = (
            f"Continuous Optimization [0–100 pts] — Safe Rust Weighted Max-3SAT (`opt.rs`, `#![forbid(unsafe_code)]`, {tag}, 100% HW-independent):\n"
            "Implement `pub fn solve_maxsat(n_vars: usize, clauses: &[(i32, i32, i32, u64)]) -> Vec<bool>` in `opt.rs`.\n"
            "- **Hard gate:** Safe Rust (`-D warnings`), returns `len == n_vars` within `1.5s`.\n"
            "- **Continuous Score (0–100 pts):** `100 * (1 - (unsat_base / max(1, unsat_cand))^(-0.45))` on a hard overconstrained random 3-SAT instance (`M/N = 7.0`, skewed clause weights; starter = `0` pts, ProbSAT / dynamic-clause-weighting / breakout Tabu pushes `65–82+` pts).\n"
            "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` (max 5 turns)."
        )
        spec = {
            "lang": "rust", "scoring": "points", "solution_file": "opt.rs",
            "files": {"opt.rs": ("// [cal]\n" if cal else "") + _RUST_MAXSAT_STARTER}, "editable": ["opt.rs"],
            "visible_harness": _rust_maxsat_harness(3120 if cal else 3110, 140, 980),
            "hidden_harness": _rust_maxsat_harness(3220 if cal else 3210, n_v, n_c),
            "visible_tests": 2, "total_tests": 2, "forbid_unsafe": True, "max_agent_turns": 5,
        }
    else:
        n_v = 216 if cal else 240
        prompt = (
            f"Continuous Optimization [0–100 pts] — Safe Rust Balanced Graph Min-Bisection (`opt.rs`, `#![forbid(unsafe_code)]`, {tag}, 100% HW-independent):\n"
            "Implement `pub fn min_bisection(n: usize, edges: &[(usize, usize, u64)]) -> Vec<bool>` in `opt.rs`.\n"
            "- **Hard gate:** Safe Rust (`-D warnings`), exact `n/2` true and `n/2` false vertices within `1.5s`.\n"
            "- **Continuous Score (0–100 pts):** `100 * (1 - (base_cut / max(1, cut))^(-0.90))` on a hard 6-community overlapping weighted graph (starter = `0` pts, multi-level Kernighan-Lin / Fiduccia-Mattheyses / Tabu + SA pushes `65–82+` pts).\n"
            "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` (max 5 turns)."
        )
        spec = {
            "lang": "rust", "scoring": "points", "solution_file": "opt.rs",
            "files": {"opt.rs": ("// [cal]\n" if cal else "") + _RUST_MINCUT_STARTER}, "editable": ["opt.rs"],
            "visible_harness": _rust_mincut_harness(3320 if cal else 3310, 144),
            "hidden_harness": _rust_mincut_harness(3420 if cal else 3410, n_v),
            "visible_tests": 2, "total_tests": 2, "forbid_unsafe": True, "max_agent_turns": 5,
        }
    return dict(kind="agent_repo", prompt=prompt, gold=None, spec=spec)


@_reg("extreme", "opt_rust_graph_sat", "rust_systems", "algorithms", "rust")
def opt_rust_graph_sat(r, b, d):
    return _make_opt_rust(r, b, cal=False)


@_reg("extreme_cal", "cal_opt_rust_graph_sat", "rust_systems", "algorithms", "rust")
def cal_opt_rust_graph_sat(r, b, d):
    return _make_opt_rust(r, b, cal=True)


# =====================================================================
# 8. Go Deterministic LLM Batch & Prefix-Cache Scheduler (`systems`, 100% HW-independent!)
# =====================================================================

_GO_SCHED_STARTER = r'''package schedsim

type Request struct {
	ID           int
	ArrivalTick  int
	PrefixID     int // shared system/document prompt prefix (0..7)
	PrefixBlocks int // KV blocks reusable if PrefixID is currently cached
	UniqueBlocks int // request-specific prompt KV blocks
	DecodeTicks  int // number of decode steps needed after prefill finishes
	Weight       int // SLA priority weight (1..5)
}

type Config struct {
	KVCapacity       int // max active KV blocks in GPU memory at once
	MaxPrefillBlocks int // max prefill blocks computed per tick across batch
	CacheSlots       int // number of PrefixIDs retained in LRU prefix cache
}

// Schedule returns the exact ordered list of request IDs in the admission order you choose.
// The discrete-event simulator admits requests in your returned order whenever:
//   (1) current tick >= req.ArrivalTick, and
//   (2) admitting req keeps total active KV blocks <= cfg.KVCapacity.
// Once admitted:
//   - If req.PrefixID is already in the LRU Prefix Cache (capacity cfg.CacheSlots), its PrefixBlocks
//     are a CACHE HIT (0 prefill compute cost, 0 extra shared KV blocks!). Otherwise it pays
//     PrefixBlocks + UniqueBlocks prefill compute and inserts PrefixID into the LRU cache.
//   - Each tick, admitted prefilling requests consume up to cfg.MaxPrefillBlocks total compute (in admission order),
//     and all prefill-complete requests advance 1 decode tick in parallel, freeing their unique KV blocks on finish.
//
// Objective: minimize weighted sum of (FinishTick - ArrivalTick) * Weight!
// Starter uses Smith's Rule WSPT (strong baseline -> scores 0.0 pts!).
func Schedule(reqs []Request, cfg Config) []int {
	_ = cfg
	cp := make([]Request, len(reqs))
	copy(cp, reqs)
	for i := 0; i < len(cp); i++ {
		for j := i + 1; j < len(cp); j++ {
			si := float64(cp[i].Weight) / float64(cp[i].UniqueBlocks+cp[i].DecodeTicks+1)
			sj := float64(cp[j].Weight) / float64(cp[j].UniqueBlocks+cp[j].DecodeTicks+1)
			if sj > si || (sj == si && cp[j].ID < cp[i].ID) {
				cp[i], cp[j] = cp[j], cp[i]
			}
		}
	}
	out := make([]int, len(cp))
	for i, r := range cp {
		out[i] = r.ID
	}
	return out
}
'''


def _go_sched_harness(seed: int, n_reqs: int, prefix_heavy: bool) -> str:
    kv_cap = 84 if prefix_heavy else 72
    max_pf = 18 if prefix_heavy else 24
    cache_slots = 2
    return rf'''package schedsim

import (
	"fmt"
	"math"
	"testing"
)

func simOrder(reqs []Request, order []int, cfg Config) (float64, bool) {{
	if len(order) != len(reqs) {{
		return 0, false
	}}
	byID := make(map[int]Request, len(reqs))
	for _, r := range reqs {{
		byID[r.ID] = r
	}}
	seen := make(map[int]bool, len(reqs))
	ordered := make([]Request, len(reqs))
	for i, id := range order {{
		r, ok := byID[id]
		if !ok || seen[id] {{
			return 0, false
		}}
		seen[id] = true
		ordered[i] = r
	}}

	type active struct {{
		req      Request
		remPf    int
		remDec   int
		kvUsed   int
	}}
	lru := make([]int, 0, cfg.CacheSlots)
	inCache := func(pid int) bool {{
		for i, x := range lru {{
			if x == pid {{
				lru = append(append(lru[:i], lru[i+1:]...), pid)
				return true
			}}
		}}
		return false
	}}
	touchCache := func(pid int) {{
		for i, x := range lru {{
			if x == pid {{
				lru = append(append(lru[:i], lru[i+1:]...), pid)
				return
			}}
		}}
		if cfg.CacheSlots > 0 {{
			if len(lru) >= cfg.CacheSlots {{
				lru = lru[1:]
			}}
			lru = append(lru, pid)
		}}
	}}

	nextIdx := 0
	running := make([]*active, 0)
	usedKV := 0
	tick := 0
	weightedJCT := 0.0
	done := 0
	for done < len(ordered) && tick < 50000 {{
		// Admit head of planned order if arrived and fits KV capacity
		for nextIdx < len(ordered) {{
			r := ordered[nextIdx]
			if r.ArrivalTick > tick {{
				break
			}}
			hit := inCache(r.PrefixID)
			needKV := r.UniqueBlocks
			pfCost := r.UniqueBlocks
			if !hit {{
				needKV += r.PrefixBlocks
				pfCost += r.PrefixBlocks
			}}
			if usedKV+needKV > cfg.KVCapacity && len(running) > 0 {{
				break
			}}
			touchCache(r.PrefixID)
			usedKV += needKV
			running = append(running, &active{{req: r, remPf: pfCost, remDec: r.DecodeTicks, kvUsed: needKV}})
			nextIdx++
		}}
		// Compute prefill budget
		budget := cfg.MaxPrefillBlocks
		for _, a := range running {{
			if a.remPf > 0 && budget > 0 {{
				take := a.remPf
				if take > budget {{
					take = budget
				}}
				a.remPf -= take
				budget -= take
			}}
		}}
		// Advance decode for prefill-complete requests
		kept := running[:0]
		for _, a := range running {{
			if a.remPf == 0 {{
				a.remDec--
			}}
			if a.remPf == 0 && a.remDec <= 0 {{
				usedKV -= a.kvUsed
				finish := tick + 1
				weightedJCT += float64((finish - a.req.ArrivalTick) * a.req.Weight)
				done++
			}} else {{
				kept = append(kept, a)
			}}
		}}
		running = kept
		tick++
	}}
	if done != len(ordered) {{
		return 0, false
	}}
	return weightedJCT, true
}}

func TestOptScheduler(t *testing.T) {{
	st := uint64({seed})
	nxt := func() uint64 {{
		st ^= st << 13
		st ^= st >> 7
		st ^= st << 17
		return st
	}}
	cfg := Config{{KVCapacity: {kv_cap}, MaxPrefillBlocks: {max_pf}, CacheSlots: {cache_slots}}}
	reqs := make([]Request, {n_reqs})
	for i := 0; i < {n_reqs}; i++ {{
		arr := int(nxt() % 18) // bursty arrivals creating real queueing & prefix-cache choices!
		pid := int(nxt() % 6)
		pblk := 20 + int(nxt()%18)
		ublk := 4 + int(nxt()%14)
		dec := 4 + int(nxt()%36)
		if {str(prefix_heavy).lower()} {{
			pblk = 28 + int(nxt()%22)
			dec = 4 + int(nxt()%16)
		}}
		w := 1 + int(nxt()%5)
		reqs[i] = Request{{ID: i + 1, ArrivalTick: arr, PrefixID: pid, PrefixBlocks: pblk, UniqueBlocks: ublk, DecodeTicks: dec, Weight: w}}
	}}
	// Sort by arrival tick for FCFS starter baseline
	for i := 0; i < len(reqs); i++ {{
		for j := i + 1; j < len(reqs); j++ {{
			if reqs[j].ArrivalTick < reqs[i].ArrivalTick || (reqs[j].ArrivalTick == reqs[i].ArrivalTick && reqs[j].ID < reqs[i].ID) {{
				reqs[i], reqs[j] = reqs[j], reqs[i]
			}}
		}}
	}}
	// Strong WSPT (Smith's Rule) starter baseline -> 0.0 pts!
	wspt := append([]Request(nil), reqs...)
	for i := 0; i < len(wspt); i++ {{
		for j := i + 1; j < len(wspt); j++ {{
			si := float64(wspt[i].Weight) / float64(wspt[i].UniqueBlocks+wspt[i].DecodeTicks+1)
			sj := float64(wspt[j].Weight) / float64(wspt[j].UniqueBlocks+wspt[j].DecodeTicks+1)
			if sj > si || (sj == si && wspt[j].ID < wspt[i].ID) {{
				wspt[i], wspt[j] = wspt[j], wspt[i]
			}}
		}}
	}}
	wsptOrder := make([]int, len(wspt))
	for i, r := range wspt {{
		wsptOrder[i] = r.ID
	}}
	baseCost, _ := simOrder(reqs, wsptOrder, cfg)
	// Tight theoretical lower bound: every request runs standalone with 100% cache hit
	lbCost := 0.0
	for _, r := range reqs {{
		minTicks := math.Ceil(float64(r.UniqueBlocks)/float64(cfg.MaxPrefillBlocks)) + float64(r.DecodeTicks)
		lbCost += minTicks * float64(r.Weight)
	}}
	candOrder := Schedule(append([]Request(nil), reqs...), cfg)
	candCost, valid := simOrder(reqs, candOrder, cfg)
	if !valid {{
		fmt.Printf("{{\"ok\":false,\"score\":0.0,\"passed\":0,\"total\":2,\"error\":\"invalid_schedule\"}}\n")
		return
	}}
	score := 0.0
	if candCost < baseCost-1e-6 {{
		frac := (baseCost - candCost) / math.Max(1.0, baseCost-lbCost)
		if frac > 1.0 {{
			frac = 1.0
		}}
		score = math.Round(frac*10000.0) / 100.0
	}}
	ok := score > 0.0
	passed := 1
	if ok {{
		passed = 2
	}}
	fmt.Printf("{{\"ok\":%v,\"score\":%.2f,\"passed\":%d,\"total\":2,\"cost\":%.1f,\"base_cost\":%.1f,\"lb\":%.1f,\"metric_name\":\"weighted_jct\",\"metric_value\":%.1f}}\n",
		ok, score, passed, candCost, baseCost, lbCost, candCost)
}}
'''


def _make_opt_go_sched(r, b, cal=False):
    tag = ("cal-" if cal else "") + ("weighted-srpt" if b == 0 else "prefix-affinity")
    n_req = (72 if cal else 80)
    prompt = (
        f"Continuous Optimization [0–100 pts] — Go LLM Continuous-Batching & Prefix-Cache Scheduler (`sched.go`, {tag}, 100% HW-independent):\n"
        "Optimize `Schedule(reqs []Request, cfg Config) []int` in `sched.go` (pure Go stdlib).\n"
        "- The deterministic discrete-event simulator admits requests in your returned order (subject to `ArrivalTick` and `KVCapacity`), applies LRU KV Prefix Caching (`CacheSlots=2`), allocates `MaxPrefillBlocks`/tick, and decodes in parallel.\n"
        "- **Hard gate:** Valid permutation of all request IDs completing all requests.\n"
        "- **Continuous Score (0–100 pts):** `100 * (cost_WSPT - cost) / (cost_WSPT - cost_LB)` minimizing weighted Job Completion Time `sum((finish - arrival) * Weight)` above the **Smith's Rule (WSPT) starter** (`0.0` pts!).\n"
        "- High-scoring ideas: prefix-wave batching to keep LRU cache hot, arrival-aware packing to avoid head-of-line KV blocking, exact internal discrete-event simulation + Simulated Annealing / swap/insert local search!\n"
        "Use `list_files`, `read_file`, `write_file`, `run_check`, and `submit` (max 5 turns)."
    )
    spec = {
        "lang": "go", "scoring": "points", "solution_file": "sched.go",
        "files": {"sched.go": ("// [cal]\n" if cal else "") + _GO_SCHED_STARTER}, "editable": ["sched.go"],
        "visible_harness": _go_sched_harness(4120 if cal else 4110, 48, prefix_heavy=(b == 1)),
        "hidden_harness": _go_sched_harness(4220 if cal else 4210, n_req, prefix_heavy=(b == 1)),
        "visible_tests": 2, "total_tests": 2, "race": False, "max_agent_turns": 5,
    }
    return dict(kind="agent_repo", prompt=prompt, gold=None, spec=spec)


@_reg("extreme", "opt_go_scheduler", "go_systems", "systems", "go")
def opt_go_scheduler(r, b, d):
    return _make_opt_go_sched(r, b, cal=False)


@_reg("extreme_cal", "cal_opt_go_scheduler", "go_systems", "systems", "go")
def cal_opt_go_scheduler(r, b, d):
    return _make_opt_go_sched(r, b, cal=True)


# =====================================================================
# 9. Python Deterministic Register IR Cycle Superoptimizer (`compilers`, 1-turn!)
# =====================================================================

def _vm_superopt_harness(seed: int, variant: int) -> str:
    return f"""import json, math, random, time
import vmopt

COSTS = {{
    "ARG": 1, "CONST": 1, "MOV": 1, "ADD": 1, "SUB": 1,
    "AND": 1, "XOR": 1, "SHL": 1, "SHR": 1, "CMP_LT": 1,
    "JMP": 2, "JZ": 2, "MUL": 5, "DIV": 12, "RET": 1,
}}

def run_ir(ir, args, max_steps=20000):
    if not isinstance(ir, list) or not ir or len(ir) > 512:
        return None, 0
    regs = {{}}
    pc = 0
    cycles = 0
    steps = 0
    n = len(ir)
    while 0 <= pc < n:
        steps += 1
        if steps > max_steps:
            return None, 0
        ins = ir[pc]
        if not isinstance(ins, list) or not ins:
            return None, 0
        op = ins[0]
        if op not in COSTS:
            return None, 0
        cycles += COSTS[op]
        pc += 1
        if op == "ARG":
            regs[ins[1]] = int(args[ins[2]])
        elif op == "CONST":
            regs[ins[1]] = int(ins[2])
        elif op == "MOV":
            regs[ins[1]] = regs[ins[2]]
        elif op == "ADD":
            regs[ins[1]] = regs[ins[2]] + regs[ins[3]]
        elif op == "SUB":
            regs[ins[1]] = regs[ins[2]] - regs[ins[3]]
        elif op == "MUL":
            regs[ins[1]] = regs[ins[2]] * regs[ins[3]]
        elif op == "DIV":
            b = regs[ins[3]]
            if b == 0:
                return None, 0
            a = regs[ins[2]]
            regs[ins[1]] = int(a / b)  # trunc toward zero
        elif op == "AND":
            regs[ins[1]] = regs[ins[2]] & regs[ins[3]]
        elif op == "XOR":
            regs[ins[1]] = regs[ins[2]] ^ regs[ins[3]]
        elif op == "SHL":
            sh = regs[ins[3]]
            if sh < 0 or sh > 60:
                return None, 0
            regs[ins[1]] = regs[ins[2]] << sh
        elif op == "SHR":
            sh = regs[ins[3]]
            if sh < 0 or sh > 60:
                return None, 0
            regs[ins[1]] = regs[ins[2]] >> sh
        elif op == "CMP_LT":
            regs[ins[1]] = 1 if regs[ins[2]] < regs[ins[3]] else 0
        elif op == "JMP":
            pc = int(ins[1])
        elif op == "JZ":
            if regs[ins[1]] == 0:
                pc = int(ins[2])
        elif op == "RET":
            return regs[ins[1]], cycles
    return None, 0

rng = random.Random({seed})
c1 = rng.randrange(3, 9)
c2 = rng.randrange(2, 7)

if {variant} == 0:
    # Program 1: Loop with loop-invariant MUL/DIV, strength reduction (*8, *1, +0), CSE & dead code
    p1 = [
        ["ARG", "n", 0], ["ARG", "x", 1], ["ARG", "y", 2],
        ["CONST", "acc", 0], ["CONST", "i", 0],
        ["CONST", "k8", 8], ["CONST", "k4", 4], ["CONST", "k1", 1], ["CONST", "k0", 0],
        ["CONST", "kc1", c1], ["CONST", "kc2", c2],
        # Loop header at pc=11:
        ["CMP_LT", "cond", "i", "n"],
        ["JZ", "cond", 31],
        ["MUL", "inv1", "x", "k8"],
        ["MUL", "inv2", "y", "kc1"],
        ["ADD", "inv3", "inv1", "inv2"],
        ["DIV", "inv4", "inv3", "k4"],
        ["MUL", "dead1", "x", "y"],
        ["MUL", "dead2", "dead1", "kc2"],
        ["MUL", "t1", "i", "k8"],
        ["MUL", "t2", "t1", "k1"],
        ["ADD", "t3", "t2", "k0"],
        ["ADD", "t4", "t3", "inv4"],
        ["MUL", "dup1", "x", "k8"],
        ["MUL", "dup2", "y", "kc1"],
        ["ADD", "dup3", "dup1", "dup2"],
        ["DIV", "dup4", "dup3", "k4"],
        ["ADD", "t5", "t4", "dup4"],
        ["ADD", "acc", "acc", "t5"],
        ["ADD", "i", "i", "k1"],
        ["JMP", 11],
        ["MOV", "out", "acc"],
        ["RET", "out"],
    ]
    # Program 2: Heavy algebraic redundancy + constant folding + repeated multiplies by powers of 2
    p2 = [
        ["ARG", "a", 0], ["ARG", "b", 1], ["ARG", "c", 2],
        ["CONST", "k0", 0], ["CONST", "k1", 1], ["CONST", "k2", 2], ["CONST", "k16", 16], ["CONST", "k3", c1],
        ["MUL", "z", "a", "k0"],
        ["ADD", "a1", "a", "z"],
        ["MUL", "a2", "a1", "k1"],
        ["MUL", "m1", "a2", "k16"],
        ["MUL", "m2", "a2", "k16"],
        ["ADD", "s1", "m1", "m2"],
        ["SUB", "zero1", "b", "b"],
        ["MUL", "dead", "c", "b"],
        ["DIV", "d1", "m1", "k2"],
        ["ADD", "r1", "s1", "d1"],
        ["ADD", "r2", "r1", "zero1"],
        ["MUL", "ck", "k3", "k16"],
        ["ADD", "r3", "r2", "ck"],
        ["MUL", "m3", "c", "k2"],
        ["ADD", "res", "r3", "m3"],
        ["RET", "res"],
    ]
    # Program 3: Non-linear bitwise/arithmetic loop recurrence (cannot collapse to O(1) closed form!)
    p3 = [
        ["ARG", "n", 0], ["ARG", "x", 1], ["ARG", "y", 2],
        ["CONST", "acc", 7], ["CONST", "i", 0],
        ["CONST", "k1", 1], ["CONST", "k4", 4], ["CONST", "k8", 8],
        ["CONST", "km", 255], ["CONST", "kc", c1],
        ["CMP_LT", "cond", "i", "n"],
        ["JZ", "cond", 28],
        ["MUL", "inv1", "x", "k8"],
        ["DIV", "inv2", "inv1", "k4"],
        ["MUL", "inv3", "y", "kc"],
        ["ADD", "inv4", "inv2", "inv3"],
        ["MUL", "dead1", "x", "y"],
        ["DIV", "dead2", "dead1", "k4"],
        ["MUL", "m1", "i", "k4"],
        ["ADD", "mix1", "acc", "m1"],
        ["XOR", "mix2", "mix1", "inv4"],
        ["AND", "mix3", "mix2", "km"],
        ["MUL", "dup1", "x", "k8"],
        ["DIV", "dup2", "dup1", "k4"],
        ["ADD", "step", "mix3", "dup2"],
        ["ADD", "acc", "acc", "step"],
        ["ADD", "i", "i", "k1"],
        ["JMP", 10],
        ["RET", "acc"],
    ]
    progs = [p1, p2, p3]
    inputs_list = [
        [(rng.randrange(8, 22), rng.randrange(4, 40), rng.randrange(4, 40)) for _ in range(12)],
        [(rng.randrange(1, 50), rng.randrange(1, 50), rng.randrange(1, 50)) for _ in range(12)],
        [(rng.randrange(12, 28), rng.randrange(4, 40), rng.randrange(4, 40)) for _ in range(12)],
    ]
else:
    # Variant 1: Branchy constant-predicated dead branches + loop invariant + div/mul by pow2 + non-linear recurrence
    p1 = [
        ["ARG", "n", 0], ["ARG", "a", 1], ["ARG", "b", 2],
        ["CONST", "k0", 0], ["CONST", "k1", 1], ["CONST", "k2", 2], ["CONST", "k4", 4], ["CONST", "k8", 8],
        ["CONST", "cA", c1], ["CONST", "cB", c1 + 5],
        ["CMP_LT", "always_true", "cA", "cB"],
        ["JZ", "always_true", 20],
        ["MUL", "t1", "a", "k4"],
        ["MUL", "t2", "b", "k8"],
        ["ADD", "base", "t1", "t2"],
        ["DIV", "q1", "base", "k2"],
        ["MUL", "waste", "a", "b"],
        ["DIV", "waste2", "waste", "k4"],
        ["MOV", "res0", "q1"],
        ["JMP", 23],
        ["MUL", "dead_br", "a", "b"],
        ["DIV", "dead_br2", "dead_br", "cB"],
        ["MOV", "res0", "dead_br2"],
        ["CONST", "acc", 0], ["CONST", "i", 0],
        # loop at pc=25
        ["CMP_LT", "lc", "i", "n"],
        ["JZ", "lc", 35],
        ["MUL", "li1", "res0", "k4"],
        ["DIV", "li2", "li1", "k2"],
        ["MUL", "stepv", "i", "k2"],
        ["ADD", "sumv", "li2", "stepv"],
        ["ADD", "acc", "acc", "sumv"],
        ["MUL", "deadl", "a", "cB"],
        ["ADD", "i", "i", "k1"],
        ["JMP", 25],
        ["RET", "acc"],
    ]
    p2 = [
        ["ARG", "x", 0], ["ARG", "y", 1], ["ARG", "z", 2],
        ["CONST", "k8", 8], ["CONST", "k4", 4], ["CONST", "k1", 1], ["CONST", "k0", 0],
        ["XOR", "z1", "x", "x"],
        ["ADD", "x1", "x", "z1"],
        ["MUL", "p1", "x1", "k8"],
        ["MUL", "p2", "y", "k8"],
        ["ADD", "s1", "p1", "p2"],
        ["DIV", "d1", "s1", "k4"],
        ["MUL", "p3", "x1", "k8"],
        ["MUL", "p4", "y", "k8"],
        ["ADD", "s2", "p3", "p4"],
        ["DIV", "d2", "s2", "k4"],
        ["ADD", "s3", "d1", "d2"],
        ["MUL", "z2", "z", "k1"],
        ["ADD", "out", "s3", "z2"],
        ["RET", "out"],
    ]
    p3 = [
        ["ARG", "n", 0], ["ARG", "x", 1], ["ARG", "y", 2],
        ["CONST", "acc", 11], ["CONST", "i", 0],
        ["CONST", "k1", 1], ["CONST", "k4", 4], ["CONST", "k8", 8],
        ["CONST", "km", 127], ["CONST", "kc", c2 + 2],
        ["CMP_LT", "cond", "i", "n"],
        ["JZ", "cond", 28],
        ["MUL", "inv1", "x", "k8"],
        ["DIV", "inv2", "inv1", "k4"],
        ["MUL", "inv3", "y", "kc"],
        ["ADD", "inv4", "inv2", "inv3"],
        ["MUL", "dead1", "x", "y"],
        ["DIV", "dead2", "dead1", "k4"],
        ["MUL", "m1", "i", "k4"],
        ["ADD", "mix1", "acc", "m1"],
        ["XOR", "mix2", "mix1", "inv4"],
        ["AND", "mix3", "mix2", "km"],
        ["MUL", "dup1", "x", "k8"],
        ["DIV", "dup2", "dup1", "k4"],
        ["ADD", "step", "mix3", "dup2"],
        ["ADD", "acc", "acc", "step"],
        ["ADD", "i", "i", "k1"],
        ["JMP", 10],
        ["RET", "acc"],
    ]
    progs = [p1, p2, p3]
    inputs_list = [
        [(rng.randrange(8, 22), rng.randrange(2, 40), rng.randrange(2, 40)) for _ in range(12)],
        [(rng.randrange(2, 50), rng.randrange(2, 50), rng.randrange(2, 50)) for _ in range(12)],
        [(rng.randrange(12, 28), rng.randrange(2, 40), rng.randrange(2, 40)) for _ in range(12)],
    ]

t0 = time.monotonic()
orig_cycles = 0
opt_cycles = 0
ok_all = True
err_msg = ""
for pi, (prog, inps) in enumerate(zip(progs, inputs_list)):
    opt_prog = vmopt.optimize([list(ins) for ins in prog])
    for inp in inps:
        v0, c0 = run_ir(prog, inp)
        v1, c1 = run_ir(opt_prog, inp)
        if v1 is None or v1 != v0:
            ok_all = False
            err_msg = f"mismatch prog {{pi}} inp={{inp}} got={{v1}} exp={{v0}}"
            break
        orig_cycles += c0
        opt_cycles += c1
    if not ok_all:
        break
dt = time.monotonic() - t0
if not ok_all or dt > 2.0 or opt_cycles <= 0:
    print(json.dumps({{"ok": False, "score": 0.0, "passed": 0, "total": 2, "error": err_msg or "timeout"}}))
else:
    ratio = orig_cycles / float(opt_cycles)
    score = round(100.0 * (1.0 - ratio ** (-0.65)), 2) if ratio > 1.01 else 0.0
    ok = score > 0.0
    print(json.dumps({{
        "ok": ok, "score": score, "passed": 2 if ok else 1, "total": 2,
        "orig_cycles": orig_cycles, "opt_cycles": opt_cycles, "ratio": round(ratio, 3),
        "sec": round(dt, 3), "metric_name": "cycle_speedup_x", "metric_value": round(ratio, 3),
    }}))
"""


def _make_opt_vm_superopt(r, b, cal=False):
    seed = (5120 if cal else 5110) + b
    tag = ("cal-" if cal else "") + ("loop-licm-cse" if b == 0 else "branch-dce-strength")
    prompt = (
        f"Continuous Optimization [0–100 pts] — Deterministic Register IR Cycle Superoptimizer (`vmopt.py`, {tag}, 100% HW-independent):\n"
        "Implement `def optimize(ir: list[list]) -> list[list]:` in pure Python.\n"
        "IR instruction set & exact cycle costs:\n"
        "- `['ARG', dst, idx]` (1), `['CONST', dst, val]` (1), `['MOV', dst, src]` (1)\n"
        "- `['ADD'|'SUB'|'AND'|'XOR'|'SHL'|'SHR'|'CMP_LT', dst, a, b]` (1 cycle each)\n"
        "- `['JMP', target_pc]` (2), `['JZ', reg, target_pc]` (2 — jump if `reg == 0`)\n"
        "- `['MUL', dst, a, b]` (5 cycles), `['DIV', dst, a, b]` (12 cycles, trunc toward 0), `['RET', reg]` (1)\n"
        "- NOTE: Inputs are non-negative integers in hidden tests (for `SHR`, shifting positive integers matches exact integer division by `2^k`; watch signedness if general!).\n"
        "- **Hard gate:** Semantically identical `RET` value on ALL hidden test inputs (with valid jump targets after any instruction removal/reordering!).\n"
        "- **Continuous Score (0–100 pts):** `100 * (1 - (orig_cycles / opt_cycles)^(-0.65))` (identity = `0` pts; constant folding + DCE + copy prop + CSE + strength reduction (`*2^k -> SHL`, `/2^k -> SHR` on non-neg) + LICM + dead-branch elimination + loop optimization pushes `65–84` pts!).\n\n"
        "Return ONLY a single ```python code block defining `optimize(ir)`."
    )
    spec = {
        "lang": "python", "mode": "ml_eval", "scoring": "points",
        "solution_file": "vmopt.py",
        "files": {"vmopt.py": ("# [cal]\n" if cal else "") + "def optimize(ir):\n    return ir\n"},
        "editable": ["vmopt.py"],
        "hidden_harness": _vm_superopt_harness(seed, b),
        "total_tests": 2,
    }
    return dict(kind="ml_eval", prompt=prompt, gold=None, spec=spec)


@_reg("extreme", "opt_vm_superopt", "python_backend", "compilers", "python")
def opt_vm_superopt(r, b, d):
    return _make_opt_vm_superopt(r, b, cal=False)


@_reg("extreme_cal", "cal_opt_vm_superopt", "python_backend", "compilers", "python")
def cal_opt_vm_superopt(r, b, d):
    return _make_opt_vm_superopt(r, b, cal=True)


# =====================================================================
# 10. TypeScript Expression/Let/If AST Optimizer (`compilers`, 1-turn, 100% HW-independent!)
# =====================================================================

def _ts_ast_harness(seed: int, variant: int) -> str:
    return rf'''import {{ optimizeAst }} from "./solution.ts";
import type {{ AstNode }} from "./solution.ts";

function evalAst(node: AstNode, env: Record<string, number>): {{ val: number; cost: number }} {{
  if (!node || typeof node !== "object") throw new Error("invalid node");
  switch (node.k) {{
    case "num": return {{ val: Math.trunc(node.v), cost: 0 }};
    case "var": {{
      if (!(node.name in env)) throw new Error("unbound var: " + node.name);
      return {{ val: env[node.name], cost: 0 }};
    }}
    case "neg": {{
      const a = evalAst(node.e, env);
      return {{ val: -a.val, cost: a.cost + 1 }};
    }}
    case "add": {{
      const a = evalAst(node.l, env), b = evalAst(node.r, env);
      return {{ val: a.val + b.val, cost: a.cost + b.cost + 1 }};
    }}
    case "sub": {{
      const a = evalAst(node.l, env), b = evalAst(node.r, env);
      return {{ val: a.val - b.val, cost: a.cost + b.cost + 1 }};
    }}
    case "mul": {{
      const a = evalAst(node.l, env), b = evalAst(node.r, env);
      return {{ val: a.val * b.val, cost: a.cost + b.cost + 3 }};
    }}
    case "div": {{
      const a = evalAst(node.l, env), b = evalAst(node.r, env);
      if (b.val === 0) throw new Error("div by zero");
      return {{ val: Math.trunc(a.val / b.val), cost: a.cost + b.cost + 8 }};
    }}
    case "let": {{
      const v = evalAst(node.val, env);
      const nextEnv = {{ ...env, [node.name]: v.val }};
      const b = evalAst(node.body, nextEnv);
      return {{ val: b.val, cost: v.cost + b.cost + 1 }};
    }}
    case "if": {{
      const c = evalAst(node.cond, env);
      const br = c.val !== 0 ? evalAst(node.then, env) : evalAst(node.els, env);
      return {{ val: br.val, cost: c.cost + br.cost + 2 }};
    }}
    default:
      throw new Error("unknown kind");
  }}
}}

const N = (v: number): AstNode => ({{ k: "num", v }});
const V = (name: string): AstNode => ({{ k: "var", name }});
const Add = (l: AstNode, r: AstNode): AstNode => ({{ k: "add", l, r }});
const Sub = (l: AstNode, r: AstNode): AstNode => ({{ k: "sub", l, r }});
const Mul = (l: AstNode, r: AstNode): AstNode => ({{ k: "mul", l, r }});
const Div = (l: AstNode, r: AstNode): AstNode => ({{ k: "div", l, r }});
const If = (cond: AstNode, then: AstNode, els: AstNode): AstNode => ({{ k: "if", cond, then, els }});
const Let = (name: string, val: AstNode, body: AstNode): AstNode => ({{ k: "let", name, val, body }});

let st = {seed}n;
const nxt = () => {{
  st = (st ^ (st << 13n)) & 0xFFFFFFFFFFFFFFFFn;
  st = (st ^ (st >> 7n)) & 0xFFFFFFFFFFFFFFFFn;
  st = (st ^ (st << 17n)) & 0xFFFFFFFFFFFFFFFFn;
  return Number(st % 40n) + 2;
}};

const c1 = nxt(), c2 = nxt();
const heavySub = (): AstNode => Div(Add(Mul(V("x"), V("y")), Mul(V("x"), N(c1))), Add(V("z"), N(3)));

const asts: AstNode[] = {variant} === 0 ? [
  // AST 1: 4x repeated expensive div/mul subtree (huge CSE/let hoisting win!) + algebraic identities
  Add(
    Add(Mul(heavySub(), N(2)), Sub(heavySub(), Mul(V("y"), N(0)))),
    Add(Mul(heavySub(), N(1)), Add(heavySub(), Sub(V("z"), V("z"))))
  ),
  // AST 2: Distributive factoring + constant folding + dead branch elimination
  If(
    Sub(Add(N(c1), N(c2)), N(c1 + c2)),
    Div(Mul(V("x"), V("y")), V("z")),
    Add(Add(Mul(V("x"), V("y")), Mul(V("x"), V("z"))), Mul(V("x"), N(c1)))
  ),
  // AST 3: Shadowed let + dynamic branch sharing expensive subexpression
  Let("x", Add(V("x"), N(1)),
    If(
      Sub(V("x"), V("y")),
      Add(Mul(heavySub(), N(3)), Add(heavySub(), Mul(V("y"), V("z")))),
      Sub(Mul(heavySub(), N(2)), Mul(V("z"), V("y")))
    )
  ),
] : [
  // AST 1: Nested let propagation + dead let + repeated expensive subexpr
  Let("unused", Div(Mul(V("x"), V("y")), Add(V("z"), N(1))),
    Let("k", Add(N(c1), N(c2)),
      Add(
        Mul(heavySub(), Add(V("k"), N(0))),
        Sub(Mul(heavySub(), V("k")), Mul(V("x"), N(0)))
      )
    )
  ),
  // AST 2: Constant-folded condition + nested distributive + self-cancellation
  Add(
    If(Add(N(1), N(c1)),
       Add(Mul(Add(V("x"), V("y")), V("z")), Mul(Add(V("x"), V("y")), N(c2))),
       Div(V("x"), V("y"))),
    Sub(Mul(V("z"), V("y")), Mul(V("y"), V("z")))
  ),
  // AST 3: Shadowed variable inside nested let + repeated subexpr under non-trivial if
  Let("y", Add(V("y"), N(2)),
    If(
      Sub(V("z"), N(c2)),
      Add(Mul(heavySub(), V("x")), Mul(heavySub(), V("z"))),
      Add(heavySub(), Mul(V("x"), N(0)))
    )
  ),
];

const envs: Record<string, number>[] = [];
for (let i = 0; i < 20; i++) {{
  envs.push({{ x: nxt(), y: nxt(), z: nxt() }});
}}

let okAll = true;
let origCost = 0, optCost = 0;
let errMsg = "";
for (let i = 0; i < asts.length; i++) {{
  let opt: AstNode;
  try {{
    opt = optimizeAst(structuredClone(asts[i]));
  }} catch (e: unknown) {{
    okAll = false;
    errMsg = String(e);
    break;
  }}
  for (const env of envs) {{
    const r0 = evalAst(asts[i], env);
    let r1: {{ val: number; cost: number }};
    try {{
      r1 = evalAst(opt, env);
    }} catch (e: unknown) {{
      okAll = false;
      errMsg = String(e);
      break;
    }}
    if (r1.val !== r0.val) {{
      okAll = false;
      errMsg = `mismatch ast=${{i}} got=${{r1.val}} exp=${{r0.val}}`;
      break;
    }}
    origCost += r0.cost;
    optCost += r1.cost;
  }}
  if (!okAll) break;
}}

let score = 0.0;
let ratio = 1.0;
if (okAll && optCost > 0) {{
  ratio = origCost / optCost;
  if (ratio > 1.01) score = Math.round(10000 * (1 - Math.pow(ratio, -0.75))) / 100;
}}
const ok = okAll && score > 0;
console.log(JSON.stringify({{ ok: ok, score, passed: ok ? 2 : (okAll ? 1 : 0), total: 2, origCost, optCost, ratio: Number(ratio.toFixed(3)), metric_name: "ast_cost_x", metric_value: Number(ratio.toFixed(3)), error: errMsg }}));
'''


def _make_opt_ts_ast(r, b, cal=False):
    seed = (6120 if cal else 6110) + b
    tag = ("cal-" if cal else "") + ("cse-identities" if b == 0 else "let-branch-factor")
    prompt = (
        f"Continuous Optimization [0–100 pts] — TypeScript Expression/Let/If AST Optimizer ({tag}, 100% HW-independent):\n"
        "Implement and export `optimizeAst(node: AstNode): AstNode` in TypeScript.\n"
        "AST type definition (export `AstNode` too):\n"
        "```typescript\n"
        "export type AstNode =\n"
        "  | { k: \"num\"; v: number }\n"
        "  | { k: \"var\"; name: string }\n"
        "  | { k: \"neg\"; e: AstNode }\n"
        "  | { k: \"add\" | \"sub\" | \"mul\" | \"div\"; l: AstNode; r: AstNode }\n"
        "  | { k: \"let\"; name: string; val: AstNode; body: AstNode }\n"
        "  | { k: \"if\"; cond: AstNode; then: AstNode; els: AstNode };\n"
        "```\n"
        "Exact dynamic evaluation cost model (summed across 20 hidden integer environments):\n"
        "- `num`, `var`: `0`; `add`, `sub`, `neg`, `let`: `1`; `if`: `2` (+ taken branch only); `mul`: `3`; `div` (`Math.trunc(l / r)`): `8`.\n"
        "- **Hard gate:** Exact identical integer result on all hidden environments (no div-by-zero, no unbound vars).\n"
        "- **Continuous Score (0–100 pts):** `100 * (1 - (origCost / optCost)^(-0.75))` (identity = `0` pts; constant folding + dead `let`/branch pruning + scope-safe CSE hoisting + algebraic identities (`x*0`, `x*1`, `x-x`, `a*b - b*a`) + distributive factoring (`a*b + a*c -> a*(b+c)`) pushes `60–82` pts!).\n\n"
        "Return ONLY a single ```typescript code block exporting `AstNode` and `optimizeAst`."
    )
    spec = {
        "solution_file": "solution.ts",
        "scoring": "points",
        "harness": _ts_ast_harness(seed, b),
        "total_tests": 2,
    }
    return dict(kind="ts_exec", prompt=prompt, gold=None, spec=spec)


@_reg("extreme", "opt_ts_ast_opt", "ts_frontend", "compilers", "typescript")
def opt_ts_ast_opt(r, b, d):
    return _make_opt_ts_ast(r, b, cal=False)


@_reg("extreme_cal", "cal_opt_ts_ast_opt", "ts_frontend", "compilers", "typescript")
def cal_opt_ts_ast_opt(r, b, d):
    return _make_opt_ts_ast(r, b, cal=True)
