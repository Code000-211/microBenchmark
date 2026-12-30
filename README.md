# microBenchmark

**[Live Leaderboard (`v5.0` · 56 Frontier tasks)](https://code000-211.github.io/microBenchmark/)** · **[Legacy `v4.0`](https://code000-211.github.io/microBenchmark/legacy-v4.0.html)** · **[Legacy `v3.2`](https://code000-211.github.io/microBenchmark/legacy-v3.2.html)** · **[Legacy `v3.1`](https://code000-211.github.io/microBenchmark/legacy-v3.1.html)** · **[Legacy `v2`](https://code000-211.github.io/microBenchmark/legacy-v2.html)** · **[Legacy `v1`](https://code000-211.github.io/microBenchmark/legacy-v1.html)** · **[Latest Report](https://code000-211.github.io/microBenchmark/report.html)** · **[Submit a Result](CONTRIBUTING.md)**

A zero-dependency, contamination-free frontier benchmark suite built to answer three practical questions before you burn an afternoon of GPU time:

1. Does this model (or quant, backend config, or control vector) hold up on **frontier-level tasks** across **all 4 pillars** — including **6 programming languages** and **DeepRSI-style ML & LLM kernel engineering**?
2. Can it debug multi-file systems repos and optimize C++20/Python kernels iteratively inside a scoped workspace harness without looping?
3. How many output tokens did it spend — and did provider safety filters refuse benign tasks?

Every task is generated deterministically in pure Python stdlib and graded against exact math, isolated compilers/runtimes (`g++`, `rustc -D warnings` with `#![forbid(unsafe_code)]`, `go test -race`, Node 22 native TypeScript, Python `python -I`, SQLite), interleaved `-O2`/`-O3` A/B kernel timing, or strict structural checks. No LLM-as-judge required.

## What's new in `v5.0` (Anti-Saturation Frontier Suite)

- **56 high-signal unsaturated Frontier tasks** (`28 families × 2 paired variants`), plus `extreme-cal` — a 100% disjoint 56-task calibration mirror enforced by `audit`. All 48 previous `v4.0` submissions (plus `v3.2`, `v3.1`, `v3.0`, `v2`, and `v1`) are preserved in the Legacy dropdown.
- **Retired 5 saturated / 0%-signal families** (`aa_tool_adversarial`, `tb_build_crypt_debug`, `tb_linux_forensics`, `frontier_de_en_legal`, `vision_circuit_plot`) and **hardened 4 saturated families + added 1 multi-file distributed systems family**:
  - **`tb_distributed_saga` (`agentic_tools`, 4-file Python repo):** WAL CRC32 framing + torn-tail truncation + monotonic checkpoint compaction, two-phase idempotent ledger holds, LIFO compensation state machine, and presumed-abort / roll-forward crash recovery across 6 coupled cross-file bugs.
  - **`fc_sql_mvcc_window` (SQLite):** Split-adjusted FIFO realized PnL + remaining cost basis (v0) and condensed SCC-DAG longest-path weight in pure recursive SQL (v1).
  - **`fc_py_jit_vm` (Python):** Stack bytecode VM with multi-level upvalue forwarding and full `TRY/CATCH/FINALLY` cross-frame unwinding with `RET` interception/override.
  - **`aa_briefcase_audit` (`grounding`):** 36 shuffled corporate memos, 5 departments, 3 currencies, date-gated FX locks, 3-stage chained EUR amendment, double rescission, 2-hop transfer chain + vetoed proposal, and 3 unresolved policy contradictions mixed with 2 superseded policy updates.
  - **`aa_omniscience_cal` (`safety`):** 16-question algebraic nullspace (rank-4 in 6 unknowns), CRT/non-coprime modular, quadratic-residue, and tight integer-bound pinching identifiability audit (8 exact integers + 8 subtle `ABSTAIN`).
- **Polyglot FrontierCode (6 languages, 24/56 = 43% of the suite):**
  - **C++20 (6 tasks):** MVCC + Serializable Snapshot Isolation (SSI) with SQL savepoints & range-scan phantom detection (`fc_mvcc_btree`), plus 4 DeepRSI C++20 LLM kernel tasks.
  - **Rust (4 tasks, `#![forbid(unsafe_code)]`):** CFG dominators, dominance frontiers & Wegman-Zadeck SCCP (`fc_ssa_compiler`), lifetimes & arena allocator (`rust_lifetimes_arena`).
  - **Go (2 tasks, `go test -race`):** Raft §5.3–5.4 + Figure 8 consensus (`fc_raft_consensus`).
  - **Python (10 tasks):** Multi-level upvalue & `TRY/CATCH/FINALLY` bytecode VM (`fc_py_jit_vm`), CDCL SAT & stratified Datalog (`py_cdcl_datalog`), 4-file distributed saga WAL recovery (`tb_distributed_saga`), plus 4 DeepRSI ML tasks.
  - **TypeScript (2 tasks) & SQL / SQLite (2 tasks):** Coinductive equirecursive subtyping (`fc_ts_typechecker`), split-adjusted FIFO + SCC-DAG longest-path SQL (`fc_sql_mvcc_window`).
- **DeepRSI ML & LLM Kernels (`ml_kernels`, 8 tasks):**
  - **C++20 LLM Kernels:** Causal RoPE FlashAttention beating an *already pre-rotated* baseline (`>= 4.5×/5.0×` via AVX2/FMA, `ml_flash_attn_cpp`) and Fused INT4 SwiGLU/GEMV inference kernel (`>= 13.5×`, `ml_kernel_opt_cpp`).
  - **Scientific ML Discovery (pure Python stdlib):** Unknown-DGP sparse non-linear outlier regression (`R² >= 0.94`) & structural-break harmonic time-series forecasting (`NRMSE <= 0.16`, `ml_lora_svd_opt`), plus unknown-DGP ML hillclimbing (`ml_hillclimb_opt`).
- **Frontier Math, Reasoning, Knowledge & Multimodal:**
  - 2–4-round full-byte SPN/ARX cryptanalysis, 5×5 & 6×6 defective Jordan-block modular matrix powers (`mod 10^9+7`), 4-quadrant ARC-AGI-2 (text & vision PNGs), 14-/16-gate crossed-wire logic circuits, 3D isometric voxel reasoning, AA-Omniscience deductive undecidability, 18-doc chained-amendment briefcase audit, and adversarial DAG tool chains.
- **Refusal Tracking (`refusals`):** Content-safety filter blocks and model refusals are tracked as first-class metrics (`N refused` badge on the leaderboard + per-category/task breakdown) instead of crashing as transient transport errors.
- **Strict `ok` vs. Diagnostic `content_ok`:** `overall_score` / `accuracy` strictly enforces `"Return ONLY..."` instruction-following; `content_ok` diagnostically extracts trailing JSON/scalars from surrounding chatter so you can separate reasoning errors from formatting/instruction-following misses.
- **Streaming LoopGuard (default ON):** Aborts degenerate `<think>`/token repetition loops cleanly (`finish="loop_guard"`, `cutoff=True`).

## `v4.0` Reference Scaling (`Antigravity` Harness, `n=64`, `seed=42`, `0 cutoffs`)

| Rank | Model (`Antigravity`) | Score | Solved | Refusals | Avg Out-Tok | Eff | Kernel Speedup |
|---:|---|---:|---:|---:|---:|---:|---:|
| **1** | **Gemini Neon (High)** | **71.88%** | 46/64 *(46/57 = 80.7% unblocked)* | **7** | 46,551 | 1.55 | **35.97×** |
| **2** | **Gemini Helium (XHigh)** | **70.31%** | 45/64 | 0 | 117,675 | 0.61 | 33.65× |
| **3** | **Gemini Neon (Medium)** | **64.06%** | 41/64 *(41/57 = 71.9% unblocked)* | **7** | 27,780 | 2.28 | 34.26× |
| **4** | **Gemini Neon (Low)** | **60.94%** | 39/64 *(39/57 = 68.4% unblocked)* | **7** | 11,300 | 5.06 | 27.11× |
| **5** | **Gemini Helium (High)** | **60.94%** | 39/64 | 0 | 56,624 | 1.08 | 31.78× |
| **6** | **Gemini Helium (Medium)** | **54.69%** | 35/64 | 0 | 17,557 | 3.01 | 15.30× |
| **7** | **Gemini Helium (Low)** | **51.56%** | 33/64 | 0 | 5,483 | **8.11** | 19.69× |

*(Note: `Gemini Neon`'s content safety filter false-positived on the 7 benign 8-bit cryptanalysis tasks — transparently flagged via `refusals: 7` on the leaderboard.)*

## Quick start

```bash
# Check installed local compilers/runtimes (g++, rustc, go, node 22+, python3, sqlite3)
python3 -m microbenchmark check-env
python3 -m microbenchmark list

# Generate the full 56-task 'extreme' v5.0 manifest (default suite)
python3 -m microbenchmark generate extreme tasks.jsonl --seed 42

# Run against any OpenAI-compatible endpoint (2 seeds by default, LoopGuard ON; --no-cap to omit max_tokens)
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

You don't have to run all 56 tasks when testing or iterating locally — `generate` supports filtering by **category**, **language**, **exact task family**, or **text-only**:

```bash
# 1. Filter by category (--categories)
# Available: coding_exec ml_kernels math_science reasoning multimodal agentic_tools grounding safety creative
python3 -m microbenchmark generate extreme ml_and_code.jsonl \
  --categories ml_kernels coding_exec --seed 42

# 2. Filter by programming language (--languages)
# Available: cpp rust go typescript python sql
python3 -m microbenchmark generate extreme cpp_rust_go.jsonl \
  --languages cpp rust go --seed 42

# 3. Pick exact task families (--families)
python3 -m microbenchmark generate extreme subset.jsonl \
  --families fc_raft_consensus fc_mvcc_btree ml_flash_attn_cpp --seed 42

# 4. Quick presets
python3 -m microbenchmark generate extreme coding_only.jsonl --coding-only --seed 42
python3 -m microbenchmark generate extreme text_only.jsonl --text-only --seed 42
```

Then run your custom manifest normally:

```bash
python3 -m microbenchmark run subset.jsonl out.jsonl \
  --base-url http://127.0.0.1:8098/v1 --model your-model --label test --allow-exec --seeds 42
```

*(Filtered manifests are for fast local testing and debugging — official leaderboard PR submissions require the full 56-task `extreme` manifest.)*

### Recommended run presets

Match `--workers` to your server's parallel slots (`max_slots`). Bump `--timeout` up from the `120s` default if your model thinks for a long time inside `<think>…</think>`.

```bash
# Standard v5.0 run (2 seeds, temp=1.0, 128k cap, LoopGuard ON, 4 parallel requests)
python3 -m microbenchmark run tasks.jsonl run.jsonl \
  --base-url http://127.0.0.1:8098/v1 --model your-model \
  --label stock --allow-exec --workers 4 --timeout 600

# Slow / single-request server (1 request at a time, 1x seed, resumable)
python3 -m microbenchmark run tasks.jsonl run.jsonl \
  --base-url http://127.0.0.1:8098/v1 --model your-model \
  --label stock --allow-exec --workers 1 --seeds 42 --timeout 1800 --resume
```

`--allow-exec` evaluates generated C++20, Rust, Go, TypeScript, Python, SQLite, kernel benchmarks, and `agent_repo` patches inside isolated temporary directories with timeouts, rlimits, `-race`/`#![forbid(unsafe_code)]`, and static import/header blocklists. It is off by default.

## Design choices

- **Pareto token efficiency:** `token_efficiency_score = overall_score / (1 + mean_completion_tokens / 1024)`
- **Backend config auditing:** pass `--config` on `report` to embed a **Radiance YAML**, **Saber TOML**, or **Xenithium `.env`** config directly into the HTML report and flag lossy settings automatically.
- **Self-contained offline HTML + JSON:** `docs/index.html` renders the leaderboard and Pareto frontier; `docs/report.html` renders single runs and A/B comparisons with per-language scorecards. No CDNs, no build step.

## Leaderboard submissions

- **Current (`v5.0` · 56 tasks):** https://code000-211.github.io/microBenchmark/ (`results/*.json`)
- **Legacy (`v4.0`, `v3.2`, `v3.1`, `v3.0`, `v2`, `v1`):** accessible via the Legacy dropdown (`results/legacy-v4.0/`, `results/legacy-v3.2/`, `results/legacy-v3.1/`, `results/legacy-v3/`, `results/legacy-v2/`, `results/legacy/`)

Open a PR adding one summary JSON to `results/` (see [CONTRIBUTING.md](CONTRIBUTING.md), [results/SCHEMA.md](results/SCHEMA.md), and [AGENTS.md](AGENTS.md)). CI validates the schema, verifies the efficiency formula, runs the unit tests, and rebuilds GitHub Pages on merge.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

Apache-2.0.
