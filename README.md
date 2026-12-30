# microBenchmark (`v5.0` — Continuous-Quality Optimization Suite)

**[Live Leaderboard (`v5.0` · 2,000 Max Points)](https://code000-211.github.io/microBenchmark/)** · **[Legacy `v4.0`](https://code000-211.github.io/microBenchmark/legacy-v4.0.html)** · **[Legacy `v3.2`](https://code000-211.github.io/microBenchmark/legacy-v3.2.html)** · **[Legacy `v3.1`](https://code000-211.github.io/microBenchmark/legacy-v3.1.html)** · **[Legacy `v2`](https://code000-211.github.io/microBenchmark/legacy-v2.html)** · **[Legacy `v1`](https://code000-211.github.io/microBenchmark/legacy-v1.html)** · **[Latest Report](https://code000-211.github.io/microBenchmark/report.html)** · **[Submit a Result](CONTRIBUTING.md)**

A zero-dependency, contamination-free **pure continuous-quality** benchmark suite where **every single task awards `0.00–100.00` points** based on how good your solution is — eliminating binary pass/fail saturation while staying fast to run!

1. **No binary saturation:** Every task enforces a hard correctness/feasibility gate (`0.0` pts on failure/timeout/cutoff) and a smooth continuous quality curve from **`0.0` (naive starter)** up to **`100.0` (asymptotic / theoretical bound)** — summing to **`Total Points` out of `2,000`**.
2. **80% hardware-independent & super fast:** 16 of 20 tasks (80%) score purely on deterministic mathematical / algorithmic / compiler metrics (`SQNR dB`, `R²`, `NRMSE`, compression ratio, VRPTW/MoE cost, MaxSAT/MinCut weight, VM cycle speedup, AST op cost, discrete-event JCT) with zero CPU speed variance; the 4 C++20 LLM kernel tasks use interleaved ABBA A/B timing (`-O2`, zero-noise `1.25×` floor). Every evaluation finishes in `< 1.6s` with `max_agent_turns = 5`.
3. **5 balanced categories & 5 programming languages:** `C++20`, `Python`, `Rust` (`#![forbid(unsafe_code)]`), `Go`, and `TypeScript`.

Every task is generated deterministically in pure Python stdlib and evaluated in isolated temporary sandboxes (`g++`, `rustc`, `go`, Node 22 native TypeScript, `python -I`). No external pip packages, no LLM-as-judge.

## What's new in `v5.0` (Pure Continuous-Quality `2,000`-Point Suite)

- **20 pure continuous-quality tasks (`10 families × 2 paired variants = 2,000 max points`)** in `extreme`, plus `extreme-cal` — a 100% disjoint 20-task (`2,000`-point) calibration mirror enforced by `audit`. All 50 `v4.0` submissions (plus `v3.2`, `v3.1`, `v3.0`, `v2`, and `v1`) remain preserved in the Legacy dropdown.
- **5 balanced categories (4 tasks / 400 pts each):**
  1. **`llm_kernels` (400 pts, C++20, `agent_repo`, 5 turns):**
     - `opt_flash_attn_cpp` — Causal RoPE FlashAttention speedup above a pre-allocated recurrence-RoPE baseline (`max_err < 1e-3`, `100·(1 - (speedup/1.25)^-0.42)`).
     - `opt_int4_gemv_cpp` — Fused Sliding-Window + Sink + Softcap GQA (v0) & Group-32 INT4 Dual-Matrix SwiGLU GEMV (v1).
  2. **`ml_opt` (400 pts, Python, `agent_repo`, 5 turns, 100% HW-independent):**
     - `opt_llm_quantizer` — Ultra-low-bit outlier-aware LLM weight quantizer (`<= 2.875 / 2.375 bpw` incl. headers/scales, 12 correlated outlier channels, full-rank heavy tails, `zlib` forbidden), scored above a **per-row 2-bit RTN** baseline on activation-weighted SQNR (dB).
     - `opt_scientific_ml` — 16D sparse non-linear outlier regression (`12%` outliers, `R²`, v0) & 2-break dual-frequency harmonic time-series forecasting (`NRMSE`, v1).
  3. **`algorithms` (400 pts, Python + Rust, `agent_repo`, 5 turns, 100% HW-independent):**
     - `opt_combinatorial` — Tight-window Capacitated VRPTW (`N=60`, above **Nearest-Neighbor Greedy**, v0) & 2-Node NVLink/IB Topology-Aware MoE Expert-to-GPU Placement (`E=80, G=8`, above **Greedy-LPT**, v1).
     - `opt_rust_graph_sat` — Safe Rust (`#![forbid(unsafe_code)]`) overconstrained random Weighted Max-3SAT (`N=240, M=1680`, v0) & community-free sparse random weighted Balanced Graph Min-Bisection (`N=280`, v1).
  4. **`compilers` (400 pts, Python + TypeScript, 1-turn, 100% HW-independent):**
     - `opt_vm_superopt` — Register IR exact cycle superoptimizer (`100·(1 - (orig_cycles/opt_cycles)^-0.65)`, 3 programs incl. non-linear bitwise loop recurrence).
     - `opt_ts_ast_opt` — Expression / shadowed `let` / `if` AST dynamic weighted op-cost optimizer (`div=8, mul=3, if=2`, `100·(1 - ratio^-0.75)`).
  5. **`systems` (400 pts, Python + Go, `agent_repo`, 5 turns, 100% HW-independent):**
     - `opt_lossless_codec` — Pure-Python lossless compressor (`zlib`/`gzip`/`bz2`/`lzma` forbidden) on heterogeneous JSON telemetry (v0) & Markov binary streams (v1).
     - `opt_go_scheduler` — Go discrete-event LLM continuous-batching & LRU KV prefix-cache scheduler (`N=80`, `CacheSlots=2`) minimizing weighted JCT above a **Smith's Rule (WSPT)** baseline.
- **Total Points Leaderboard:** The `v5.0` leaderboard headlines **`Total Points` (`X / 2,000`)**, Pareto frontier (`Total Points` vs. Mean Output Tokens), per-family `0–100 pts` Benchmark Bars, and token efficiency (`Mean Points / (1 + mean_tokens / 1024)`), while legacy `v4.0`–`v1` tabs remain in classic `%` accuracy mode.

## Quick start

```bash
# Check installed local compilers/runtimes (g++, rustc, go, node 22+, python3)
python3 -m microbenchmark check-env
python3 -m microbenchmark list

# Generate the full 20-task 'extreme' v5.0 manifest (2,000 max points)
python3 -m microbenchmark generate extreme tasks.jsonl --seed 42

# Run against any OpenAI-compatible endpoint (--allow-exec required)
python3 -m microbenchmark run tasks.jsonl stock.jsonl \
  --base-url http://127.0.0.1:8098/v1 --model your-model --label stock --allow-exec

# Single-run HTML + JSON report (optionally embed Radiance YAML / Saber TOML / Xenithium .env)
python3 -m microbenchmark report stock.jsonl --json-out report.json --html-out report.html --config server.yaml

# A/B compare (2-column CLI table, JSON, and standalone HTML)
python3 -m microbenchmark compare stock.jsonl cand.jsonl --table
python3 -m microbenchmark compare stock.jsonl cand.jsonl --json-out cmp.json --html-out cmp.html

# Rebuild docs/ from results/*.json
python3 scripts/build_site.py
```

## Running Specific Tasks, Categories, or Languages

```bash
# 1. Filter by category (--categories)
# Available: llm_kernels ml_opt algorithms compilers systems
python3 -m microbenchmark generate extreme kernels_ml.jsonl \
  --categories llm_kernels ml_opt --seed 42

# 2. Filter by programming language (--languages)
# Available: cpp rust go typescript python
python3 -m microbenchmark generate extreme systems_langs.jsonl \
  --languages cpp rust go --seed 42

# 3. Pick exact task families (--families)
python3 -m microbenchmark generate extreme subset.jsonl \
  --families opt_llm_quantizer opt_lossless_codec opt_rust_graph_sat --seed 42
```

*(Filtered manifests are for fast local testing — official leaderboard PR submissions require the full 20-task `extreme` manifest.)*

## Design choices

- **Continuous scoring (`0–100 pts/task`):** `total_points = sum(mean_task_score)` out of `2,000` (`mean_points = overall_score = total_points / 20`).
- **Pareto token efficiency:** `token_efficiency_score = overall_score / (1 + mean_completion_tokens / 1024)`.
- **Backend config auditing:** pass `--config` on `report` to embed a **Radiance YAML**, **Saber TOML**, or **Xenithium `.env`** config directly into the HTML report and flag lossy settings automatically.
- **Self-contained offline HTML + JSON:** `docs/index.html` renders the leaderboard and Pareto frontier; `docs/report.html` renders single runs and A/B comparisons. No CDNs, no build step.

## Leaderboard submissions

- **Current (`v5.0` · 20 tasks · 2,000 max pts):** https://code000-211.github.io/microBenchmark/ (`results/*.json`)
- **Legacy (`v4.0`, `v3.2`, `v3.1`, `v3.0`, `v2`, `v1`):** accessible via the Legacy dropdown (`results/legacy-v4.0/`, `results/legacy-v3.2/`, `results/legacy-v3.1/`, `results/legacy-v3/`, `results/legacy-v2/`, `results/legacy/`)

Open a PR adding one summary JSON to `results/` (see [CONTRIBUTING.md](CONTRIBUTING.md), [results/SCHEMA.md](results/SCHEMA.md), and [AGENTS.md](AGENTS.md)).

## Tests

```bash
python3 -m unittest discover -s tests -v
```

Apache-2.0.
