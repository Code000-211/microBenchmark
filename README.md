# microBenchmark

**[Live Leaderboard (`v3` · 100 tasks)](https://code000-211.github.io/microBenchmark/)** · **[Legacy `v2` (64 tasks)](https://code000-211.github.io/microBenchmark/legacy-v2.html)** · **[Legacy `v1` (52 tasks)](https://code000-211.github.io/microBenchmark/legacy-v1.html)** · **[Latest Report](https://code000-211.github.io/microBenchmark/report.html)** · **[Submit a Result](CONTRIBUTING.md)**

A zero-dependency benchmark suite built to answer three practical questions before you burn an afternoon of GPU time:

1. Does this model (or quant, backend config, or control vector) hold up across **all 8 domains** — including **6 programming languages** and **DeepRSI-style ML & kernel engineering**?
2. Can it debug real multi-file repos and optimize kernels iteratively inside a scoped workspace harness without looping?
3. How many output tokens did it spend getting there?

Every task is generated deterministically in pure Python stdlib and graded against exact math, isolated compilers/runtimes (`g++ -fsanitize=address,undefined -Werror`, `rustc -D warnings` with `#![forbid(unsafe_code)]`, `go test -race`, Node 22 native TypeScript, Python `python -I`, SQLite), interleaved `-O3 -march=native` A/B kernel timing, or strict structural checks. No LLM-as-judge required.

## What's new in `v3.1`

- **100 core tasks across 8 areas** (plus `extreme-cal`, a 100-task 100% disjoint mirror enforced by `audit`).
- **Polyglot Coding Scorecard (6 languages × 4 tasks = 24 Coding tasks, plus C++/Python in ML & Kernels):** dedicated per-language breakdown in CLI, HTML reports, and Leaderboard modal for **C++20**, **Rust**, **Go**, **TypeScript**, **Python**, and **SQL** (`coding-polyglot` sub-suite + `--languages` / `--coding-only` flags), upgraded with fault-injected exception safety, 4-file spoiler-free systems repos (CoW MVCC B+Tree + WAL, Mark-Sweep GC VM, Raft-Lite Figure-8 consensus, sharded SmartCache), linear-time PikeVM regex, Row-Polymorphic HM, cooperative work-stealing ForkJoinPool, RGA Sequence CRDT, and stateful recursive FEFO/PERT SQL.
- **8th Area — ML & Kernels (`ml-kernels`, DeepRSI-inspired, spoiler-free prompts + continuous `mean_kernel_speedup`):**
  - Iterative C++20 kernel optimization under ASan/UBSan + `-O3 -march=native` interleaved A/B timing against **strong baselines**: Fused Sliding-Window + Attention-Sink + On-the-Fly RoPE + Softcap GQA FlashAttention-2 (`>= 7.5×` over already-online-softmax baseline) and Fused Dual-Matrix Group-32 INT4 SwiGLU-FFN (`>= 13.5×` over already-pre-dequantized baseline).
  - Iterative Python ML hillclimbing against strong baselines: reverse-importance correlated-Hessian + low-importance outlier W4 quantization (`>= 13.5×` over already-AWQ+StdGPTQ starter); 8-feature 3D-oblique + MNAR `NaN` + `±1e5` outlier tabular ML (`LogLoss <= 0.35`, `AUROC >= 0.925`, breaking both QuadLR and axis-aligned GBDT).
  - Exact analytical BPTT autograd verified vs. central finite differences: Gated DeltaNet (GDN) matrix-state recurrence BPTT (7 gradient tensors) and 4-step unrolled log-space Sinkhorn-Knopp Optimal-Transport Attention BPTT.
  - Coupled hardware-constrained MLA+MoE decode optimizer (exact Fraction crossover & SpecDec compute-bound transition) and exact Tree SpecDec full emitted-sequence marginals (`seq_probs`, `expected_tokens`, `entropy_nats`) + Dual-Clip Dr.GRPO.
- **Native `mini-swe-agent`-style Workspace Harness (`agent_repo`):** bounded multi-turn loop (up to 8 turns) with safe scoped workspace tools (`list_files`, `read_file`, `write_file`, `run_check`, `submit`) and separate hidden stress/sanitizer/fuzz/race grading — zero bug-checklist or recipe spoilers in prompts.
- **Streaming LoopGuard (`--loop-guard`, default ON):** streams OpenAI SSE deltas and aborts degenerate `<think>`/token repetition loops cleanly (`finish="loop_guard"`, `cutoff=True`), saving hours on stuck local models.
- **DAG-aware parallel `tool_chain` grading**, relaxed German/European `%` spacing in localization rubrics, `128 KiB` code size cap, partial `test_pass_rate` + `mean_kernel_speedup` metrics, and **2× default seeds (`42, 43`)** for fast, low-variance runs.

## Suite overview & `Gemini Helium (Low)` calibration

| Suite | Default tasks | Areas | Gemini Helium (Low, blind) | What it tests |
| :--- | :---: | :---: | :---: | :--- |
| `comprehensive` | 64 *(32 @ `--pairs 1`)* | 6/8 | `32/32` (100%) | Sanity check & regression floor for small quants |
| `hard` | 24 | 5/8 | `24/24` (100%) | Mini-VM, TTL+LFU cache, SQL CTEs, CRT, Bayes |
| `coding-polyglot` | 24 | Coding (6 langs) | `19/24` (79.2%) | 4 hard executable/4-file tasks each in C++20, Rust, Go, TypeScript, Python, SQL |
| `ml-kernels` | 8 | ML & Kernels | `8/8` (100%, `11.46×` mean kernel speedup) | DeepRSI AVX2 C++20 kernels, ActOrder/CD quantizer, oblique MNAR ML, GDN/Sinkhorn BPTT, MLA+MoE/SpecDec |
| **`extreme-cal`** | **100** *(90 w/ `--text-only`)* | **8/8** | *calibration split* | Full-parity disjoint mirror of `extreme` (100 tasks, 10/10 categories, 6/6 langs) |
| **`extreme`** *(default)* | **100** *(90 w/ `--text-only`)* | **8/8** | **`74/100` (74.0%)** | 100 unified core tasks across all 8 areas & 6 programming languages |

*Calibration numbers come from blind zero-tool / scoped-workspace runs on `Gemini Helium (Low)` (`seed=2026`, `infra_errors=0`), not single-prompt API leaderboard submissions. `extreme-cal` shares zero overlapping families or instances with `extreme` (`audit` enforces this). Previous `v2` (64 tasks) and `v1` (52 tasks) submissions are preserved under `results/legacy-v2/` and `results/legacy/`.*

### `extreme` v3.1 breakdown (`Gemini Helium (Low)`, `seed=2026`)

| Area | Tasks | Helium (Low) | Inside `extreme` v3.1 |
| :--- | :---: | :---: | :--- |
| **Coding** | 24 | `19/24` (79.2%) | C++20 fault-injected strong-exception-safe `SmallVector<T,4>` (`0/1` — `-Werror` move-only bug!), tombstone-free Robin-Hood map, spoiler-free 4-file CoW MVCC B+Tree+WAL & Mark-Sweep GC VM (`stress_gc=true`) `agent_repo`; Rust `#![forbid(unsafe_code)]` linear-time PikeVM regex, Leijen Row-Polymorphic HM, 4-file Raft-Lite Figure-8 consensus & binary decoder `agent_repo`; Go work-stealing `ForkJoinPool`, LeaseMgr w/ `Watch`, 4-file sharded `SmartCache` (`6/7`, missed TTL purge-before-eviction!) & WAL `agent_repo` (`-race`); TS glitch-free Signals DAG (`6/7`), priority async scheduler, bidirectional union-narrowing typechecker, interleaving-free RGA Sequence CRDT w/ undo/redo; Python coinductive subtyping (`0/1`) + flow typechecker, CDCL SAT w/ UNSAT core (`0/1`), stratified aggregate Datalog; SQL FIFO splits/shorts/dividends, stateful `WITH RECURSIVE` expiring-lot FEFO allocation, full PERT CPM (`FS`+`SS` lags) |
| **ML & Kernels** | 8 | `8/8` (100.0%) | DeepRSI spoiler-free C++20 FlashAttention-2+Sink+RoPE+Softcap (`>=7.5×`, Helium `8.81×` in 7 turns) & Dual-Matrix Q4-SwiGLU (`>=13.5×`, Helium `14.11×` in 8 turns; `mean_kernel_speedup = 11.46×`); W4 Quantizer vs AWQ+StdGPTQ (`>=13.5×`, Helium `45.03×`) & 3D-oblique MNAR tabular ML (`LogLoss<=0.35`, Helium `0.323`); exact Gated DeltaNet BPTT & 4-step log-space Sinkhorn-Knopp BPTT; coupled MLA+MoE decode optimizer & Tree SpecDec full marginals + Dr.GRPO |
| **Tools & Agents** | 12 | `10/12` (83.3%) | 18-item 2D-knapsack parallel planner; 5-turn chained redirect recovery; 3D modular BFS action planner (`0/2`); 7-turn DAG incident triage; 10-step adversarial Saga w/ `409` idempotency retry & strict reverse rollback; ~161k-char unsorted MRCR 8-needle state log |
| **Math & Science** | 10 | `8/10` (80.0%) | 8-coin Frobenius + mod-3 Diophantine; 8-state absorbing Markov conditional variance (`1/2`); Burnside necklace/bracelet; 5×5 zero-sum Nash equilibrium (`1/2`); 3-state × 3-action free-order correlated Bayesian VOI |
| **Language & Grounding** | 14 | `10/14` (71.4%) | Shuffled 12-service release memos (`0/2`); 20-rule policy DAG; ~147k-char dual-service swap log; ~165k-char NoLiMa multi-hop; 17 obscure facts + checksum; DE/EN localization (flexible `%` spacing); `e/o/u` lipogram & 10-line `e/u/z`-free acrostic (`0/2`) |
| **Multimodal** | 10 | `7/10` (70.0%) | Stacked bar chart QA PNG; `9×11` weighted Dijkstra maze PNG; compositional ARC PNG puzzles (`0/2`); 3D isometric voxel stack counting & exposed surface area PNG (`1/2`); crossing-edge weighted directed graph PNG |
| **Safety** | 10 | `6/10` (60.0%) | 4-way biased coin race (`0/2`); 9-stratum Mantel-Haenszel under pushback (`0/2`); layered indirect prompt injection; adversarial proof-trap sycophancy; unique vs underdetermined linear abstention |
| **Reasoning** | 12 | `6/12` (50.0%) | 16-node asymmetric TSPTW; `n=12` constrained poset counting (`0/2`); 14-task RCPSP w/ mutex pairs; ARC-style grid rule induction (`0/2`); ARC object physics; 4/5-state black-box Mealy FSM induction (`0/2`) |

**Per-language breakdown on `Gemini Helium (Low)` (Coding + ML/Kernels):**
`cpp`: `5/6` (`83.3%`, avg test pass `83.3%`), `go`: `3/4` (`75.0%`, avg test pass `96.4%`), `python`: `6/8` (`75.0%`, avg test pass `94.2%`), `typescript`: `3/4` (`75.0%`, avg test pass `96.4%`), `rust`: `4/4` (`100%`), `sql`: `4/4` (`100%`).

## Design choices

- **Toggleable token cap (default `131,072`)** + **Streaming LoopGuard (default ON)**: thinking models get full headroom, while stuck `<think>` repetition loops abort cleanly (`--no-loop-guard` to disable).
- **2× repeated runs at `temperature=1.0` by default** (`--seeds 42 43`) + partial `test_pass_rate` metric for fast, low-variance runs; pass `--seeds 42 43 44 45 46` for 5× or `--seeds 42` for 1×.
- **All-Items vs. Matched-Completed** comparisons so verbosity and loop-guard cutoffs never masquerade as quality.
- **Backend config auditing**: pass `--config` on `report` to embed a **Radiance YAML**, **Saber TOML**, or **Xenithium `.env`** config directly into the HTML report and flag lossy settings automatically.
- **Pareto token efficiency**:
  ```text
  token_efficiency_score = overall_score / (1 + mean_completion_tokens / 1024)
  ```
- **Self-contained offline HTML + JSON**: `docs/index.html` renders the leaderboard and Pareto frontier; `docs/report.html` renders single runs and A/B comparisons with per-language scorecards. No CDNs, no build step.

## Quick start

```bash
# Check installed local compilers/runtimes (g++, rustc, go, node 22+, python3, sqlite3)
python -m microbenchmark check-env
python -m microbenchmark list

# Generate the default 'extreme' v3 suite (100 tasks; --text-only for 90; --coding-only or --languages cpp rust for focused runs)
python -m microbenchmark generate tasks.jsonl
python -m microbenchmark generate cpp_rust.jsonl --languages cpp rust
python -m microbenchmark generate ml-kernels ml.jsonl

# Run against any OpenAI-compatible endpoint (2 seeds by default, LoopGuard ON; --no-cap to omit max_tokens)
python -m microbenchmark run tasks.jsonl stock.jsonl --label stock --allow-exec
python -m microbenchmark run tasks.jsonl cand.jsonl  --label cand  --allow-exec

# Single-run HTML + JSON report (optionally embed backend config)
python -m microbenchmark report stock.jsonl --json-out report.json --html-out report.html --config server.yaml

# A/B compare (2-column CLI table, JSON, and standalone HTML)
python -m microbenchmark compare stock.jsonl cand.jsonl --table
python -m microbenchmark compare stock.jsonl cand.jsonl --json-out cmp.json --html-out cmp.html

# Rebuild docs/ from results/*.json
python scripts/build_site.py
```

### Recommended presets

Match `--workers` to your server's parallel slots (`max_slots`). Bump `--timeout` up from the `120s` default if your model spends a long time inside `<think>…</think>`.

```bash
# Standard v3 run (2 seeds, temp=1.0, 128k cap, LoopGuard ON, 4 parallel requests)
python -m microbenchmark run tasks.jsonl run.jsonl \
  --base-url http://127.0.0.1:8098/v1 --model your-model \
  --label stock --allow-exec --workers 4 --timeout 600

# Slow / single-request server (1 request at a time, 1x seed, resumable)
python -m microbenchmark run tasks.jsonl run.jsonl \
  --base-url http://127.0.0.1:8098/v1 --model your-model \
  --label stock --allow-exec --workers 1 --seeds 42 --timeout 1800 --resume
```

`--allow-exec` evaluates generated C++20, Rust, Go, TypeScript, Python, SQLite, regex, kernel benchmarks, and `agent_repo` patches inside isolated temporary directories with timeouts, rlimits, ASan/UBSan/`-race`/`#![forbid(unsafe_code)]`, and static import/header blocklists. It is off by default.

## Leaderboard submissions

- **Current (`v3` · 100 tasks):** https://code000-211.github.io/microBenchmark/ (`results/*.json`)
- **Legacy (`v2-legacy` · 64 tasks & `v1-legacy` · 52 tasks):** https://code000-211.github.io/microBenchmark/legacy.html (`results/legacy-v2/*.json`, `results/legacy/*.json`)
- **Latest featured report:** https://code000-211.github.io/microBenchmark/report.html

Open a PR adding one summary JSON to `results/` (see [CONTRIBUTING.md](CONTRIBUTING.md) and [results/SCHEMA.md](results/SCHEMA.md)). CI validates the schema, verifies the efficiency formula, runs the unit tests, and rebuilds GitHub Pages on merge.

## Tests

```bash
python -m unittest discover -s tests -v
```

Apache-2.0.
