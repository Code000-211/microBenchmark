# microBenchmark (`v5.0` & `v4.0` — Live Dual-Suite LLM Benchmark)

**[Live `v5.0` Leaderboard (30 Opt Tasks · 3,000 Pts)](https://code000-211.github.io/microBenchmark/)** · **[Live `v4.0` Leaderboard (64 Tasks)](https://code000-211.github.io/microBenchmark/v4.html)** · **[Legacy `v3.2`](https://code000-211.github.io/microBenchmark/legacy-v3.2.html)** · **[Legacy `v3.1`](https://code000-211.github.io/microBenchmark/legacy-v3.1.html)** · **[Legacy `v2`](https://code000-211.github.io/microBenchmark/legacy-v2.html)** · **[Legacy `v1`](https://code000-211.github.io/microBenchmark/legacy-v1.html)** · **[Latest Report](https://code000-211.github.io/microBenchmark/report.html)** · **[Submit a Result](CONTRIBUTING.md)**

A zero-dependency, contamination-free LLM benchmark shipping **two complementary live suites side-by-side** in the CLI and on the leaderboard:

- **`--suite v5` (`v5.0` · 30 tasks · `3,000` Max Points):** Pure continuous-quality optimization benchmark where **every task awards `0.00–100.00` points** above a non-trivial passing starter (`0.0` on failure/timeout/cutoff). Covers **10 categories** and **all 6 languages** (`C++20`, `Python`, `Rust`, `Go`, `TypeScript`, `SQL`). 26/30 tasks (87%) are **100% hardware-independent & deterministic**, and every eval finishes in `< 1.5s`.
- **`--suite v4` (alias `extreme` · `v4.0` · 64 tasks · `0–100%` Strict Accuracy):** Full-spectrum frontier suite covering Reasoning, Formal Logic, Crypto/Math, 6-Language Systems Debugging, Agentic Tool Safety, DE↔EN Legal, Formal Prose, Refusals, and Multimodal Vision (with 50+ live community runs!).

Every task is generated deterministically in pure Python stdlib and evaluated in isolated temporary sandboxes (`g++`, `rustc`, `go`, Node 22 native TypeScript, SQLite 3, `python -I`). No external pip packages, no LLM-as-judge.

## `v5.0` Suite (`--suite v5` · 30 Tasks · 3,000 Max Points · 10 Categories)

Disjoint 30-task calibration mirror available via `--suite v5-cal` (enforced zero leakage by `audit`).

| Category | Max Pts | Families (2 variants each) | Lang | Scoring Metric (all `0–100` above starter = `0.0`) |
|---|---:|---|---:|---|
| **`llm_kernels`** | 400 | `opt_flash_attn_cpp`, `opt_int4_gemv_cpp` | C++20 | Interleaved ABBA `-O3` A/B speedup (`1.25×` floor) |
| **`ml_opt`** | 400 | `opt_llm_quantizer`, `opt_scientific_ml` | Python | Outlier-aware quantization SQNR (dB), sparse 16D `R²` & break-forecast `NRMSE` |
| **`algorithms`** | 400 | `opt_combinatorial`, `opt_rust_graph_sat` | Python, Rust | VRPTW-60, 2-Node MoE GPU placement, Max-3SAT & Spin-Glass Min-Bisection |
| **`compilers`** | 400 | `opt_vm_superopt`, `opt_ts_ast_opt` | Python, TS | Exact Register-IR cycle speedup & dynamic weighted AST op-cost |
| **`systems`** | 400 | `opt_lossless_codec`, `opt_go_scheduler` | Python, Go | Zero-dep lossless ratio & discrete-event LLM batch/KV-cache JCT |
| **`databases`** | 200 | `opt_sql_query_plan` | SQL | SQLite VM instructions across 20 unseen parameterized queries (max 2 indexes) |
| **`physics_control`** | 200 | `opt_physics_control` | Python | 2D powered rocket soft-landing fuel+pad cost & nonlinear heat PDE adjoint loss |
| **`decision_reasoning`** | 200 | `opt_decision_bayes` | Python | Online Bayesian regime excess-KL (proper log-score) & active experiment design |
| **`agentic_planning`** | 200 | `opt_agentic_ops` | Python | Multi-region cloud incident autoscaler & perishable supply-chain dispatch |
| **`retrieval_infra`** | 200 | `opt_vector_ann` | Rust | Byte-budgeted & probe-budgeted dense ANN (`Recall@10`) & hybrid BM25 (`NDCG@10`) |

## Quick start

```bash
# Check installed local compilers/runtimes (g++, rustc, go, node >= 22.18 LTS [min 22.6], python3)
# Note: Ubuntu 24.04 `apt install nodejs` ships Node v18, which cannot run .ts files natively;
# `check-env` and `run --allow-exec` now automatically verify TypeScript support and fail fast.
python3 -m microbenchmark check-env
python3 -m microbenchmark list

# Generate v5 (30 tasks, 3,000 max points) OR v4 (64 tasks, frontier + vision)
python3 -m microbenchmark generate v5 v5_tasks.jsonl --seed 42
python3 -m microbenchmark generate v4 v4_tasks.jsonl --seed 42

# Run against any OpenAI-compatible endpoint (--allow-exec required)
python3 -m microbenchmark run v5_tasks.jsonl stock.jsonl \
  --base-url http://127.0.0.1:8098/v1 --model your-model --label stock --allow-exec

# Single-run HTML + JSON report (auto-records reasoning_effort & sampling from --extra / --config, or override via --reasoning-effort)
python3 -m microbenchmark report stock.jsonl \
  --json-out report.json --html-out report.html --suite v5 --config server.yaml --reasoning-effort high

# A/B compare (2-column CLI table, JSON, and standalone HTML)
python3 -m microbenchmark compare stock.jsonl cand.jsonl --table
python3 -m microbenchmark compare stock.jsonl cand.jsonl --json-out cmp.json --html-out cmp.html

# Rebuild docs/ from results/*.json (builds live v5.0 index.html and live v4.0 v4.html)
python3 scripts/build_site.py
```

## Filtering by Category, Language, or Family

```bash
# Filter v5 by category (--categories)
python3 -m microbenchmark generate v5 subset.jsonl \
  --categories databases physics_control decision_reasoning agentic_planning retrieval_infra --seed 42

# Filter v5 or v4 by language (--languages: cpp rust go typescript python sql)
python3 -m microbenchmark generate v5 rust_sql.jsonl --languages rust sql --seed 42
python3 -m microbenchmark generate v4 v4_text.jsonl --text-only --seed 42

# Pick exact families (--families)
python3 -m microbenchmark generate v5 subset.jsonl \
  --families opt_sql_query_plan opt_vector_ann opt_physics_control --seed 42
```

*(Filtered manifests are for fast local testing — official PR submissions require the full 30-task `v5` or 64-task `v4` manifest.)*

## Leaderboard submissions

Both live tracks live in `results/*.json` and are routed automatically by `scripts/build_site.py`:
- **Live `v5.0` (30 tasks · 3,000 max pts):** https://code000-211.github.io/microBenchmark/ (`suite: "v5"`, `scoring_mode: "points"`)
- **Live `v4.0` (64 tasks · Frontier + Vision):** https://code000-211.github.io/microBenchmark/v4.html (`suite: "v4"` or `"extreme"`)
- **Legacy (`v3.2`, `v3.1`, `v3.0`, `v2`, `v1`):** accessible via the Legacy dropdown (`results/legacy-v3.2/`, `results/legacy-v3.1/`, `results/legacy-v3/`, `results/legacy-v2/`, `results/legacy/`)

Open a PR adding one summary JSON to `results/` (see [CONTRIBUTING.md](CONTRIBUTING.md), [results/SCHEMA.md](results/SCHEMA.md), and [AGENTS.md](AGENTS.md)).

## Tests

```bash
python3 -m unittest discover -s tests -v
```

Apache-2.0.
