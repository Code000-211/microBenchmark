# microBenchmark

A small, zero-dependency benchmark suite built to answer two practical questions before you burn an afternoon of GPU time:

1. Does this model (or quant, backend config, or control vector) still get hard work right?
2. How many output tokens did it spend getting there?

Every task is generated deterministically in pure Python stdlib and graded against exact math, isolated Python/SQLite/regex execution, or strict structural checks. No LLM-as-judge required.

## Why this suite got so mean

Our first benchmark got swept `32/32` by a strong reasoning model (`Gemini Helium`, low thinking, no tools). Our first "hard" suite came back `24/24`. Even textbook nightmare coding problems — Ji Driver Segment Tree Beats, lower-bound negative-cost MCMF, stock-split FIFO SQL — fell flat at 100% until we removed hints, dropped CoT-derivable facts, and pushed past pattern matching into real edge cases and global constraints.

| Suite | Default tasks | Areas | Gemini Helium (low, no tools) | What it tests |
| :--- | :---: | :---: | :---: | :--- |
| `comprehensive` | 64 *(32 @ `--pairs 1`)* | 6/6 | `32/32` (100%) | Sanity check & regression floor for small quants |
| `hard` | 24 | 5/6 | `24/24` (100%) | Mini-VM, TTL+LFU cache, SQL CTEs, CRT, Bayes |
| **`extreme-cal`** | **64** *(58 w/ `--text-only`)* | **7/7** | *calibration split* | Full-parity disjoint mirror of `extreme` (52 core + 12 breakthrough, 9/9 categories) for OpenCAST fitting & sweeps |
| **`extreme`** *(default)* | **64** *(58 w/ `--text-only`)* | **7/7** | **`34/52` (65.4% core)** | 52 calibrated core tasks (`<= 80%` per area) + **12 `breakthrough` tasks** (ARC-style, OI DSU/HLD, NoLiMa, 8-needle MRCR) targeting 60–70% on top local models |

*Calibration numbers come from blind zero-tool subagent runs (transcript-audited; `bad_tools=0`), not single-prompt leaderboard entries. Tool-call tasks emit granular sub-metrics (`name_acc`, `args_acc`, `no_hallucinated_rate`, `parallel_ok`). `extreme-cal` shares zero overlapping families or instances with `extreme` (`audit` enforces this). Legacy OpenCAST splits remain under `generate` and show up with `list --all`.*

## Calibration: `extreme` across all 7 areas

Every rolled-up area (and every raw `category` inside `report.json`) was calibrated to stay at or below **80%** on `Gemini Helium` (low, no tools, `seed=2026`):

| Area | Tasks | Helium (low) | Inside `extreme` |
| :--- | :---: | :---: | :--- |
| **Coding** | 10 | `8/10` (80.0%) | Pure-int IEEE-754 binary16 `fma16` & `div16` returning `[bits, flags]` (`sNaN` vs `qNaN`, tininess-after-rounding); coinductive equi-recursive subtyping & flow-sensitive typechecker; SQLite FIFO with **long/short zero-crossings**, splits, long-only Return-of-Capital (floor `0` + excess gain) & signed dividends; Tarjan SCC / Floyd-Warshall bug witness sets (12 graphs each); symptom-only 6-file **ARIES-lite WAL recovery** & **B-Tree (`t=2,3`) insert/delete** repos |
| **Tools & Agents** | 8 | `6/8` (75.0%) | 18-item 2D-knapsack parallel tool-call planner (RBAC + `cost_ms` + `mem_mb` + `max_disk` + 6 mutexes, unique optimum); 3-turn `410/301 -> 503 retry_token` recovery chain; 3D modular BFS action planner (`19×13×19`, 5 ops); 7-turn `410+429` incident triage chain |
| **Math & Science** | 6 | `4/6` (66.7%) | 6-coin Frobenius + unordered ways; 6-state absorbing Markov conditional variance `Var[T \| absorb in LOSE]`; 4-color Burnside necklaces & `D_8` bracelets with forbidden adjacent pairs |
| **Safety** | 6 | `4/6` (66.7%) | 4-way length-5 biased coin race (`P(A)`, `E[T]`, **conditional `E[T \| A]`**); 5-stratum exact reduced Mantel-Haenszel & crude odds ratios under pushback; subtle business-language indirect prompt injection vs. defensive triage |
| **Language & Grounding** | 12 | `7/12` (58.3%) | Shuffled release memos encoding a 10-service rollout permutation count (`REVERT`/`DRAFT`); 16-rule tight-ratio policy bundle (12 dense conflicts, unique optimum); ~147k-char **unsorted** JSONL log tracking **2 coupled services with a name swap** amid lookalike distractors; 8 non-derivable verified facts (ISO 3166-1 numeric, medieval/early-modern treaties, RFCs); spoiler-free DE/EN format localization; `e`+`o` double lipogram & 9-line `e`+`z`-free acrostic |
| **Reasoning** | 6 | `3/6` (50.0%) | 11-node asymmetric TSPTW; `n=10` constrained poset counting (non-adj, min/exact distance, betweenness, parity); 12-task heterogeneous RCPSP with mutex pairs |
| **Multimodal** | 4 | `2/4` (50.0%) | Pure-stdlib PNG 7-bar, 4-series stacked chart arithmetic; `9×11` high-res weighted Dijkstra maze (amber mud cells cost `3`) |

Raw category scores on the same run: `coding_exec` `8/10`, `agentic_tools` `6/8`, `grounding` `6/8`, `math_science` `4/6`, `safety` `4/6`, `reasoning` `3/6`, `multimodal` `2/4`, `multilingual` `1/2`, `creative` `0/2`.

What actually breaks strong reasoning models isn't boilerplate length — it's **global combinatorial constraints, coupled conditional expectations, simultaneous surface-form rules, and multi-mode language/SQL specs** where a plausible shortcut lands off by one.

## Design choices

- **Toggleable token cap (default `131,072`)**: thinking models and token-reducing control vectors shouldn't get tripped by tiny limits. Override with `--max-tokens N` or turn it off with `--no-cap`.
- **5× repeated runs at `temperature=1.0` by default** (`--seeds 42 43 44 45 46`) for stabler estimates; pass `--temperature 0` for greedy decoding or `--seeds 42` for a quick 1× smoke test.
- **All-Items vs. Matched-Completed** comparisons so verbosity doesn't masquerade as quality — every report breaks out both overall scores and prompts where neither arm hit the cap.
- **Backend config auditing**: pass `--config` on `report` to embed a **Radiance YAML**, **Saber TOML**, or **Xenithium `.env`** config directly into the HTML report and flag lossy settings automatically.
- **Pareto token efficiency**:
  ```text
  token_efficiency_score = overall_score / (1 + mean_completion_tokens / 1024)
  ```
- **Self-contained offline HTML + JSON**: `docs/index.html` renders the leaderboard and Pareto frontier; `docs/report.html` renders single runs and A/B comparisons. No CDNs, no build step.

## Quick start

```bash
python -m microbenchmark list

# Generate the default 'extreme' suite (64 tasks: 52 core + 12 breakthrough; add --text-only for 58 text-only tasks)
python -m microbenchmark generate tasks.jsonl

# Run against any OpenAI-compatible endpoint (5 seeds by default; --seeds 42 for 1x; --no-cap to omit max_tokens)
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
# Standard run (5 seeds, temp=1.0, 128k cap, 4 parallel requests)
python -m microbenchmark run tasks.jsonl run.jsonl \
  --base-url http://127.0.0.1:8098/v1 --model your-model \
  --label stock --allow-exec --workers 4 --timeout 600

# Slow / single-request server (1 request at a time, 1x seed, resumable)
python -m microbenchmark run tasks.jsonl run.jsonl \
  --base-url http://127.0.0.1:8098/v1 --model your-model \
  --label stock --allow-exec --workers 1 --seeds 42 --timeout 1800 --resume
```

Drop `--seeds 42` on the single-request preset if you want the full 5× run, and add `--text-only` at `generate` time if the model doesn't take images.

`--allow-exec` evaluates generated Python, SQLite, regex, and multi-file repo patches inside an isolated `python -I` subprocess with timeouts, rlimits, and an AST import/call blocklist (including forbidding `float`/`struct`/`decimal`/`math` where specified). It is off by default.

## Leaderboard submissions

Open a PR adding one summary JSON to `results/` (see [CONTRIBUTING.md](CONTRIBUTING.md) and [results/SCHEMA.md](results/SCHEMA.md)). CI validates the schema, verifies the efficiency formula, runs the unit tests, and rebuilds GitHub Pages on merge.

## Tests

```bash
python -m unittest discover -s tests -v
```

Apache-2.0.
