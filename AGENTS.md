# AGENTS.md — Agent Guide for `microBenchmark`

This file gives coding and evaluation agents the exact layout, commands, invariants, and submission rules for **microBenchmark (`v5.0`)**.

## 1. Repository Layout

- `microbenchmark/` — Core pure-Python stdlib package (no external pip dependencies):
  - `__main__.py` — CLI entry point (`python3 -m microbenchmark <list|check-env|generate|run|report|compare|audit>`).
  - `dataset.py` — Suite registry (`extreme` = 56 active `v5.0` tasks, `extreme-cal` = 56 disjoint mirror tasks), filtering (`--categories`, `--languages`, `--families`, `--coding-only`, `--text-only`), and retired-family list.
  - `frontier_v4_science.py` — Pillar 1: SPN/ARX cryptanalysis, 5×5 & 6×6 defective Jordan-block modular matrix powers, 4-quadrant ARC-AGI-2 text induction.
  - `frontier_v4_code.py` — Pillar 2a: 6-language FrontierCode (`fc_mvcc_btree` C++20, `fc_ssa_compiler` Rust, `fc_raft_consensus` Go, `fc_ts_typechecker` TypeScript, `fc_sql_mvcc_window` SQLite split-FIFO & SCC-DAG longest-path, `fc_py_jit_vm` Python multi-level upvalue & TRY/CATCH/FINALLY VM).
  - `frontier_v4_systems.py` — Pillar 2b: Terminal-Bench (`tb_distributed_saga` 4-file WAL/Saga crash recovery) and DeepRSI (`ml_flash_attn_cpp`, `ml_lora_svd_opt`).
  - `frontier_v4_knowledge.py` — Pillar 3: AA-Omniscience 16-Q algebraic/CRT/pinching audit (`aa_omniscience_cal`), 36-doc Briefcase (`aa_briefcase_audit`), formal prose (`frontier_formal_prose`).
  - `frontier_v4_vision.py` — Pillar 4: 4-quadrant visual ARC-AGI-2 PNGs (`vision_arc2_hard`), 16-gate crossed-wire logic circuits (`vision_cad_3view`).
  - `cases.py` — Strict grading (`grade`), diagnostic grading (`diagnose`, `_extract_json_relaxed`), and rubric checks.
  - `runner.py` — OpenAI-compatible runner, Streaming LoopGuard, `is_refusal_row()`, and `load_runs()`.
  - `metrics.py` — `report()`, `compare()`, `overall_score`, `token_efficiency_score`, `refusals`, `loop_guards`, `mean_kernel_speedup`.
  - `leaderboard.py` & `html_report.py` — Submission builder/validator (`CURRENT_SUITE_VERSION = "v5.0"`) and offline HTML site generator.
- `scripts/build_site.py` — Rebuilds all `docs/*.html` pages from `results/`.
- `results/` — Official leaderboard JSON submissions:
  - `results/*.json` — **Current `v5.0` (`suite_version: "v5.0"`, 56 tasks) ONLY.**
  - `results/legacy-v4.0/` — Archived `v4.0` (`suite_version: "v4.0-legacy"`, 64 tasks).
  - `results/legacy-v3.2/` — Archived `v3.2` (`suite_version: "v3.2-legacy"`, 64 tasks).
  - `results/legacy-v3.1/` — Archived `v3.1` (`suite_version: "v3.1-legacy"`, 100 tasks).
  - `results/legacy-v3/` — Archived `v3.0` (`suite_version: "v3-legacy"`, 100 tasks).
  - `results/legacy-v2/` — Archived `v2` (`suite_version: "v2-legacy"`, 64 tasks).
  - `results/legacy/` — Archived `v1` (`suite_version: "v1-legacy"`, 52 tasks).
- `tests/` — Unit, parity, security, and reference-solution tests (`test_v4_frontier.py`, `test_leaderboard.py`, `test_extreme_suite.py`, `test_extreme_cal_suite.py`, `test_opencast_bench.py`, etc.).

## 2. Common Commands

```bash
# 1. Verify local toolchains (g++, rustc, go, node 22+, python3, sqlite3)
python3 -m microbenchmark check-env

# 2. Generate a manifest (full v5.0 extreme = 56 tasks)
python3 -m microbenchmark generate extreme tasks.jsonl --seed 42

# 3. Generate a filtered subset for fast local iteration
python3 -m microbenchmark generate extreme subset.jsonl --categories ml_kernels coding_exec --seed 42
python3 -m microbenchmark generate extreme subset.jsonl --languages cpp rust go --seed 42
python3 -m microbenchmark generate extreme subset.jsonl --families fc_raft_consensus ml_flash_attn_cpp --seed 42
python3 -m microbenchmark generate extreme subset.jsonl --coding-only --seed 42
python3 -m microbenchmark generate extreme subset.jsonl --text-only --seed 42

# 4. Run against an OpenAI-compatible server (--allow-exec required for coding/kernel tasks)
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
1. **Match the exact suite version:** Check which commit/version the run was executed on!
   - `v5.0` (56 tasks, current): place in `results/` with `"suite_version": "v5.0"`.
   - `v4.0` (64 tasks): place in `results/legacy-v4.0/` with `"suite_version": "v4.0-legacy"`.
   - `v3.2` (64 tasks): place in `results/legacy-v3.2/` with `"suite_version": "v3.2-legacy"`.
   - `v3.1` (100 tasks): place in `results/legacy-v3.1/` with `"suite_version": "v3.1-legacy"`.
   - **Never** put a `v3.1` run into `results/legacy-v3/` or `results/`.
2. **Always use `report --submission-out` (or `build_submission()` + `validate_submission()`):** Never hand-calculate `overall_score` or `token_efficiency_score`.
3. **Never edit `docs/*.html` by hand:** Always regenerate via `python3 scripts/build_site.py` and verify inline JS with `node --check`.
4. **Embed or link server configs cleanly:** When placing a config file in `results/configs/` (or `results/legacy-*/configs/`), ensure `config_path` in the JSON matches its exact relative path.
5. **Non-standard harnesses:** If a run was executed outside `microbenchmark run` (e.g., via an agent IDE harness), label the model explicitly (e.g. `(Antigravity)`) and document it in `notes`.

### Modifying or Adding Tasks
1. **Strict `extreme` ↔ `extreme-cal` parity & zero leakage:** Every family added to `extreme` MUST have a disjoint `cal_*` counterpart in `extreme-cal` with zero overlapping instances, harnesses, or starter files. Verify with `tests/test_extreme_cal_suite.py`.
2. **Starter MUST fail, reference MUST pass:** Every `agent_repo`, `code_exec`, `rust_exec`, `ts_exec`, and `sql_exec` task MUST have a verified failing starter and passing reference solution in `tests/test_v4_frontier.py`.
3. **Strict `ok` vs. diagnostic `content_ok`:** Never relax `grade()` (`ok`) to accept prose chatter around JSON outputs. Diagnostic extraction belongs strictly in `_extract_json_relaxed()` (`content_ok`).
4. **Sandbox safety:** Never weaken static safety blocklists in `polyglot_exec.py` or `code_exec.py`. Avoid naming C++ methods after blocked libc/POSIX syscalls (e.g., `accept`, `open`, `system`).
5. **Refusals:** Content-safety filter blocks are detected by `is_refusal_row()` in `runner.py` and counted under `refusals` (not treated as retryable transport errors).

## 4. Pre-Commit Checklist

Before committing or opening a PR, run:
```bash
python3 scripts/build_site.py
python3 -m unittest discover -s tests
```
All tests must pass with 0 failures and 0 errors.
