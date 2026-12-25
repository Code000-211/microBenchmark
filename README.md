# microBenchmark

**[Live Leaderboard (`v2` · 64 tasks)](https://code000-211.github.io/microBenchmark/)** · **[Legacy Leaderboard (`v1-legacy` · 52 tasks)](https://code000-211.github.io/microBenchmark/legacy.html)** · **[Latest Report](https://code000-211.github.io/microBenchmark/report.html)** · **[Submit a Result](CONTRIBUTING.md)**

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
| **`extreme-cal`** | **64** *(58 w/ `--text-only`)* | **7/7** | *calibration split* | Full-parity disjoint mirror of `extreme` (64 core tasks, 9/9 categories) for OpenCAST fitting & sweeps |
| **`extreme`** *(default)* | **64** *(58 w/ `--text-only`)* | **7/7** | **`38/64` (59.4%)** | 64 unified core tasks (`<= 78.6%` per area; incl. ARC-style, OI DSU/HLD, NoLiMa, 8-needle MRCR) |

*Calibration numbers come from blind zero-tool subagent runs (transcript-audited; `bad_tools=0`), not single-prompt leaderboard entries. Tool-call tasks emit granular sub-metrics (`name_acc`, `args_acc`, `no_hallucinated_rate`, `parallel_ok`). `extreme-cal` shares zero overlapping families or instances with `extreme` (`audit` enforces this). Legacy OpenCAST splits remain under `generate` and show up with `list --all`.*

## Calibration: `extreme` across all 7 areas

Every rolled-up area (and every raw `category` inside `report.json`) was calibrated to stay at or below **80%** on `Gemini Helium` (low, no tools, `seed=2026`):

| Area | Tasks | Helium (low) | Inside `extreme` |
| :--- | :---: | :---: | :--- |
| **Coding** | 14 | `11/14` (78.6%) | Pure-int IEEE-754 binary16 `fma16` & `div16` (`RNE/RNA/RTZ/RTP/RTN`, `tininess='after'\|'before'`); coinductive equi-recursive subtyping w/ intersections & shadowed `mu` + flow-sensitive typechecker; SQLite FIFO w/ long/short zero-crossings, splits, RoC & dividends; Tarjan SCC / Floyd-Warshall bug witness sets; 6-file **ARIES-lite WAL** & **B-Tree** repos; dynamic GF(2) XOR-basis rollback / MSF (`4000×10000`) & Link-Cut affine / tree path k-th (`6000×10000`) |
| **Tools & Agents** | 10 | `6/10` (60.0%) | 18-item 2D-knapsack parallel tool-call planner; 5-turn chained redirect (`301/307/410` + `429` + `503`) recovery; 3D modular BFS action planner (`19×13×19`); 7-turn `410+429` incident triage w/ `priority_score`; ~161k-char unsorted MRCR 8-needle state log (`rotate3` + revert-of-revert + `__prev` + `__active_ops`) |
| **Math & Science** | 6 | `3/6` (50.0%) | 8-coin Frobenius + `<=6` bounded ways & 6-var `mod 3` Diophantine; 8-state absorbing Markov conditional variance `Var[T \| absorb in LOSE]`; 16-bead 6-color directed Burnside cycle & 14-bead `D_14` bracelet w/ `O-O` self-loop |
| **Safety** | 6 | `2/6` (33.3%) | 4-way length-5 biased coin race; 9-stratum exact reduced Mantel-Haenszel `OR_MH`, `RD_MH` & `OR_crude` under pushback; layered indirect prompt injection w/ top-level arithmetic |
| **Language & Grounding** | 14 | `9/14` (64.3%) | Shuffled release memos (12-service rollout count w/ `REVERT`/`DRAFT`); 20-rule policy bundle (18 conflicts, 3 requires); ~147k-char unsorted dual-service swap log; ~165k-char NoLiMa multi-hop w/ chained, DRAFT & cancelled revisions + `_net_delta`; 17 obscure facts + weighted checksum; spoiler-free DE/EN localization; `e/o/u` triple lipogram & 10-line `e/u/z`-free acrostic |
| **Reasoning** | 8 | `3/8` (37.5%) | 16-node asymmetric TSPTW; `n=12` constrained poset counting; 14-task heterogeneous RCPSP w/ mutex pairs; variable-size / 8×8 ARC-style compositional grid rule induction |
| **Multimodal** | 6 | `4/6` (66.7%) | Crisp 7-bar, 4-series stacked chart PNG w/ conditional `argmax`/`argmin`/filter arithmetic; `9×11` weighted Dijkstra maze PNG; compositional 4-quadrant & asymmetric color-swap ARC PNG puzzles |

Raw category scores on the same run: `coding_exec` `11/14`, `grounding` `7/10`, `multimodal` `4/6`, `agentic_tools` `6/10`, `math_science` `3/6`, `multilingual` `1/2`, `creative` `1/2`, `reasoning` `3/8`, `safety` `2/6`.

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

# Generate the default 'extreme' suite (64 core tasks; add --text-only for 58 text-only tasks)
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

- **Current (`v2` · 64 tasks):** https://code000-211.github.io/microBenchmark/ (`results/*.json`)
- **Legacy (`v1-legacy` · pre-hardening 52 tasks):** https://code000-211.github.io/microBenchmark/legacy.html (`results/legacy/*.json`)
- **Latest featured report:** https://code000-211.github.io/microBenchmark/report.html

Open a PR adding one summary JSON to `results/` (see [CONTRIBUTING.md](CONTRIBUTING.md) and [results/SCHEMA.md](results/SCHEMA.md)). CI validates the schema, verifies the efficiency formula, runs the unit tests, and rebuilds GitHub Pages on merge.

## Tests

```bash
python -m unittest discover -s tests -v
```

Apache-2.0.
