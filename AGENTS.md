# AGENTS.md — Agent Guide for `microBenchmark`

This file gives coding and evaluation agents the exact layout, commands, invariants, and submission rules for **microBenchmark (`v5.0` Pure Continuous-Quality Suite)**.

## 1. Repository Layout

- `microbenchmark/` — Core pure-Python stdlib package (no external pip dependencies):
  - `__main__.py` — CLI entry point (`python3 -m microbenchmark <list|check-env|generate|run|report|compare|audit>`).
  - `dataset.py` — Suite registry (`extreme` = 20 active continuous-quality `v5.0` tasks = 2,000 max points; `extreme-cal` = 20 disjoint mirror tasks = 2,000 max points), filtering (`--categories`, `--languages`, `--families`, `--coding-only`).
  - `frontier_v5_kernels_ml.py` — LLM Kernels & ML Optimization (`opt_flash_attn_cpp`, `opt_int4_gemv_cpp`, `opt_llm_quantizer`, `opt_scientific_ml` + `cal_*` mirrors).
  - `frontier_v5_algo_sys.py` — Compression, Combinatorial, Safe Rust, Go Scheduler & Compilers (`opt_lossless_codec`, `opt_combinatorial`, `opt_rust_graph_sat`, `opt_go_scheduler`, `opt_vm_superopt`, `opt_ts_ast_opt` + `cal_*` mirrors).
  - `code_exec.py` & `polyglot_exec.py` — Sandboxed Python/C++20/Rust/Go/TS evaluators forwarding continuous `score` (`0..100`), `metric_name`, `metric_value`, and `speedup`.
  - `agent_harness.py` — Multi-turn scoped workspace (`list_files`, `read_file`, `write_file`, `run_check`, `submit`; `max_agent_turns = 4` in `v5.0`) propagating continuous `score`.
  - `runner.py` — OpenAI-compatible runner, Streaming LoopGuard, `is_refusal_row()`, continuous `row["score"]` clamping (`0.0` on error/cutoff).
  - `metrics.py` — `report()`, `compare()`, `scoring_mode="points"`, `total_points`, `max_points`, `mean_points` (`overall_score`), `token_efficiency_score`, `refusals`, `loop_guards`, `mean_kernel_speedup`.
  - `leaderboard.py` & `html_report.py` — Submission builder/validator (`CURRENT_SUITE_VERSION = "v5.0"`) and offline HTML site generator (points mode for `v5.0`, `%` mode for legacy `v4.0`–`v1`).
- `scripts/build_site.py` — Rebuilds all `docs/*.html` pages from `results/`.
- `results/` — Official leaderboard JSON submissions:
  - `results/*.json` — **Current `v5.0` (`suite_version: "v5.0"`, 20 tasks, `scoring_mode: "points"`, `max_points: 2000`) ONLY.**
  - `results/legacy-v4.0/` — Archived `v4.0` (`suite_version: "v4.0-legacy"`, 64 tasks).
  - `results/legacy-v3.2/` — Archived `v3.2` (`suite_version: "v3.2-legacy"`, 64 tasks).
  - `results/legacy-v3.1/` — Archived `v3.1` (`suite_version: "v3.1-legacy"`, 100 tasks).
  - `results/legacy-v3/` — Archived `v3.0` (`suite_version: "v3-legacy"`, 100 tasks).
  - `results/legacy-v2/` — Archived `v2` (`suite_version: "v2-legacy"`, 64 tasks).
  - `results/legacy/` — Archived `v1` (`suite_version: "v1-legacy"`, 52 tasks).
- `tests/` — Unit, parity, security, and reference-solution tests (`test_v5_opt_suite.py` covers all 20 continuous-quality tasks, starters=0.0, reference scores, and points-leaderboard rendering; `test_leaderboard.py`, `test_extreme_suite.py`, `test_extreme_cal_suite.py`, etc.).

## 2. Common Commands

```bash
# 1. Verify local toolchains (g++, rustc, go, node 22+, python3)
python3 -m microbenchmark check-env

# 2. Generate a manifest (full v5.0 extreme = 20 tasks, 2,000 max points)
python3 -m microbenchmark generate extreme tasks.jsonl --seed 42

# 3. Generate a filtered subset for fast local iteration
python3 -m microbenchmark generate extreme subset.jsonl --categories llm_kernels ml_opt --seed 42
python3 -m microbenchmark generate extreme subset.jsonl --languages cpp rust go --seed 42
python3 -m microbenchmark generate extreme subset.jsonl --families opt_llm_quantizer opt_lossless_codec --seed 42

# 4. Run against an OpenAI-compatible server (--allow-exec required)
python3 -m microbenchmark run tasks.jsonl run.jsonl \
  --base-url http://127.0.0.1:8098/v1 --model <model> --label <label> \
  --allow-exec --workers 4 --timeout 600 --resume

# 5. Generate report + validated PR submission JSON
python3 -m microbenchmark report run.jsonl \
  --json-out report.json --html-out report.html \
  --submission-out results/<submitter>__<model>__<quant>__extreme__<label>__YYYY-MM-DD.json \
  --model "<Model>" --quantization "<Quant>" --suite extreme \
  --backend "<backend>" --hardware "<hardware>" --submitter "<handle>" \
  --config path/to/config.yaml

# 6. Rebuild GitHub Pages docs/ (required after adding/moving any results JSON)
python3 scripts/build_site.py

# 7. Run the full test suite
python3 -m unittest discover -s tests -v
```

## 3. Rules & Invariants for Agents

### Submitting Benchmark Results (PRs)
1. **Match the exact suite version:**
   - `v5.0` (20 tasks, `2,000` max points, current): place in `results/` with `"suite_version": "v5.0"` and `scoring_mode: "points"`.
   - `v4.0` (64 tasks): place in `results/legacy-v4.0/` with `"suite_version": "v4.0-legacy"`.
   - `v3.2` (64 tasks): place in `results/legacy-v3.2/` with `"suite_version": "v3.2-legacy"`.
   - `v3.1` (100 tasks): place in `results/legacy-v3.1/` with `"suite_version": "v3.1-legacy"`.
2. **Always use `report --submission-out` (or `build_submission()` + `validate_submission()`):** Never hand-calculate `total_points`, `overall_score`, or `token_efficiency_score`.
3. **Never edit `docs/*.html` by hand:** Always regenerate via `python3 scripts/build_site.py` and verify inline JS with `node --check`.
4. **Embed or link server configs cleanly:** Ensure `config_path` matches the exact relative path in `results/configs/`.
5. **Non-standard harnesses:** If run outside `microbenchmark run` (e.g. via an agent IDE harness), label the model explicitly (e.g. `(Antigravity)`) and document it in `notes`.

### Modifying or Adding Tasks
1. **Strict `extreme` ↔ `extreme-cal` parity & zero leakage:** Every `opt_*` family MUST have a disjoint `cal_opt_*` mirror in `extreme-cal` with zero overlapping instances, harnesses, or starter files.
2. **Starter MUST score `0.0` pts, reference MUST score high:** Every task MUST have a verified `0.0`-point starter and high-scoring reference solution in `tests/test_v5_opt_suite.py`.
3. **Nonce injection contracts (`polyglot_exec.py`):** C++/Go harnesses must print literal `{\"ok\":`, Rust harnesses `{{\\"ok\\":`, TypeScript harnesses `JSON.stringify({ ok:`, and Python harnesses `print(json.dumps(...))`.
4. **Sandbox safety:** Never weaken static safety blocklists in `polyglot_exec.py` or `code_exec.py` (`zlib`/`gzip`/`bz2`/`lzma` remain blocked on `opt_llm_quantizer` and `opt_lossless_codec`).
5. **Hardware fairness:** C++20 kernel harnesses must use `__attribute__((noinline))` wrappers + `volatile` dimensions + symmetric ABBA median timing with a `1.25×` noise floor so unmodified starters reliably score `0.0` pts.

## 4. Pre-Commit Checklist

Before committing or opening a PR, run:
```bash
python3 scripts/build_site.py
python3 -m unittest discover -s tests
```
All tests must pass with 0 failures and 0 errors.
