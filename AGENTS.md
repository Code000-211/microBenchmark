# AGENTS.md — Agent Guide for `microBenchmark`

This file gives coding and evaluation agents the exact layout, commands, invariants, and submission rules for **microBenchmark** (dual live suites: **`v5`** 30-task continuous optimization & **`v4`** 64-task frontier benchmark).

## 1. Repository Layout

- `microbenchmark/` — Core pure-Python stdlib package (no external pip dependencies):
  - `__main__.py` — CLI entry point (`python3 -m microbenchmark <list|check-env|generate|run|report|compare|audit>`).
  - `dataset.py` — Suite registry:
    - `v5` (`BANK["v5"]`, default): 30 continuous-quality `0–100`-pt tasks (`3,000` max pts) across 10 categories & 6 languages; `v5-cal` (`BANK["v5_cal"]`) is the 100% disjoint 30-task mirror.
    - `v4` / `extreme` (`BANK["extreme"]`): 64 binary strict `v4.0` frontier tasks (incl. Vision, Refusals, Reasoning, Legal, Safety, Coding & Kernels); `v4-cal` / `extreme-cal` (`BANK["extreme_cal"]`) is its disjoint 64-task mirror.
  - `frontier_v5_kernels_ml.py` — `v5` LLM Kernels & ML Optimization (`opt_flash_attn_cpp`, `opt_int4_gemv_cpp`, `opt_llm_quantizer`, `opt_scientific_ml` + `cal_*`).
  - `frontier_v5_algo_sys.py` — `v5` Compression, Combinatorial, Safe Rust, Go Scheduler & Compilers (`opt_lossless_codec`, `opt_combinatorial`, `opt_rust_graph_sat`, `opt_go_scheduler`, `opt_vm_superopt`, `opt_ts_ast_opt` + `cal_*`).
  - `frontier_v5_extended.py` — `v5` SQLite Query/Index Optimization, Physics/Optimal Control, Bayesian Calibration/Experiment Design, Agentic Ops Planning & Rust Vector ANN/Hybrid Retrieval (`opt_sql_query_plan`, `opt_physics_control`, `opt_decision_bayes`, `opt_agentic_ops`, `opt_vector_ann` + `cal_*`).
  - `frontier_v4_{science,code,systems,knowledge,vision}.py` — `v4.0` frontier pillars (preserved verbatim for apples-to-apples live `v4.0` comparability).
  - `code_exec.py` & `polyglot_exec.py` — Sandboxed Python/C++20/Rust/Go/TS/SQL evaluators forwarding continuous `score` (`0..100`), `metric_name`, `metric_value`, and `speedup`.
  - `agent_harness.py` — Multi-turn scoped workspace (`list_files`, `read_file`, `write_file`, `run_check`, `submit`; `max_agent_turns = 5` in `v5`).
  - `leaderboard.py` & `html_report.py` — Submission builder/validator (`CURRENT_SUITE_VERSION = "v5.0"`, `LIVE_V4_VERSION = "v4.0"`, `is_v5_entry()`) and offline HTML generator.
- `scripts/build_site.py` — Rebuilds all `docs/*.html` pages from `results/` (`docs/index.html` = live `v5.0`, `docs/v4.html` = live `v4.0`, plus `legacy-v3.2..v1.html` and `report.html`).
- `results/` — Official leaderboard JSON submissions:
  - `results/*.json` — **BOTH live `v5.0` (`suite: "v5"`, `scoring_mode: "points"`, 30 tasks / 3,000 pts) AND live `v4.0` (`suite: "v4"` or `"extreme"`, 64 tasks).** Routed automatically via `is_v5_entry()`. Submissions automatically record optional `reasoning_effort` (CLI `--reasoning-effort` / `--thinking-level`, `--extra`, or engine config) and `sampling` (`temperature`, `top_p`, `top_k`).
  - `results/legacy-v3.2/`, `legacy-v3.1/`, `legacy-v3/`, `legacy-v2/`, `legacy/` — Archived older snapshots.
- `tests/` — Unit, parity, security, and reference-solution tests (`test_v5_opt_suite.py` for all 30 `v5` tasks, `test_v4_frontier.py`, `test_extreme_suite.py`, `test_extreme_cal_suite.py`, `test_leaderboard.py`, etc.).

## 2. Common Commands

```bash
# 1. Verify local toolchains (g++, rustc, go, node >= 22.18 LTS [min 22.6 — Ubuntu 24.04 apt nodejs v18 will fail preflight], python3)
python3 -m microbenchmark check-env

# 2. Generate v5 (30 tasks, 3,000 pts) or v4 (64 tasks) manifests
python3 -m microbenchmark generate v5 v5_tasks.jsonl --seed 42
python3 -m microbenchmark generate v4 v4_tasks.jsonl --seed 42

# 3. Filtered subsets for fast local iteration
python3 -m microbenchmark generate v5 subset.jsonl --categories databases retrieval_infra --seed 42
python3 -m microbenchmark generate v5 subset.jsonl --languages rust sql --seed 42
python3 -m microbenchmark generate v4 v4_text.jsonl --text-only --seed 42

# 4. Run against an OpenAI-compatible server (--allow-exec required)
python3 -m microbenchmark run v5_tasks.jsonl run.jsonl \
  --base-url http://127.0.0.1:8098/v1 --model <model> --label <label> \
  --allow-exec --workers 4 --timeout 600 --resume

# 5. Generate report + validated PR submission JSON (--suite v5 or --suite v4)
python3 -m microbenchmark report run.jsonl \
  --json-out report.json --html-out report.html \
  --submission-out results/<submitter>__<model>__<quant>__v5__<label>__YYYY-MM-DD.json \
  --model "<Model>" --quantization "<Quant>" --suite v5 \
  --backend "<backend>" --hardware "<hardware>" --submitter "<handle>" \
  --config path/to/config.yaml

# 6. Rebuild GitHub Pages docs/ (required after adding/moving any results JSON)
python3 scripts/build_site.py

# 7. Run the full test suite
python3 -m unittest discover -s tests -v
```

## 3. Rules & Invariants for Agents

### Submitting Benchmark Results (PRs)
1. **Live suites (`results/`):**
   - `v5` (30 tasks, `3,000` max pts): place in `results/` with `"suite": "v5"`, `"suite_version": "v5.0"`, and `overall.scoring_mode: "points"`.
   - `v4` (64 tasks, frontier + vision): place in `results/` with `"suite": "v4"` (or `"extreme"`) and `"suite_version": "v4.0"`.
2. **Legacy snapshots:** Place only `v3.2`–`v1` runs in `results/legacy-v3.2/` .. `results/legacy/`.
3. **Always use `report --submission-out` (or `build_submission()` + `validate_submission()`):** Never hand-calculate `total_points`, `overall_score`, or `token_efficiency_score`.
4. **Never edit `docs/*.html` by hand:** Always regenerate via `python3 scripts/build_site.py` and verify inline JS with `node --check`.
5. **Non-standard harnesses:** If run outside `microbenchmark run` (e.g. via an agent IDE harness), label the model explicitly (e.g. `(Antigravity)`) and document it in `notes`.

### Modifying or Adding Tasks
1. **Keep `v4` (`BANK["extreme"]`) frozen** for apples-to-apples comparability with all 50+ live `v4.0` community submissions.
2. **Strict `v5` ↔ `v5-cal` parity & zero leakage:** Every `opt_*` family MUST have a disjoint `cal_opt_*` mirror in `v5_cal` with zero overlapping instances, harnesses, or starter files.
3. **Starter MUST score `0.0` pts, reference MUST score high:** Every `v5` task MUST have a verified `0.0`-point starter and calibrated reference solution in `tests/test_v5_opt_suite.py`.
4. **Nonce injection contracts (`polyglot_exec.py`):** C++/Go harnesses must print literal `{\"ok\":`, Rust harnesses `{{\\"ok\\":`, TypeScript harnesses `JSON.stringify({ ok:`, and Python/SQL harnesses `print(json.dumps(...))`.
5. **Sandbox safety:** Never weaken static safety blocklists in `polyglot_exec.py` or `code_exec.py` (SQL opt allows only `<= max_indexes` `CREATE [UNIQUE] INDEX` + 1 final `SELECT`/`WITH`).

## 4. Pre-Commit Checklist

```bash
python3 scripts/build_site.py
python3 -m unittest discover -s tests
```
All tests must pass with 0 failures and 0 errors.
