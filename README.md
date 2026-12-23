# microBenchmark

Small, sharp, zero-dependency benchmarks for LLMs — built to answer two questions without burning an afternoon of GPU time:

1. Does this model (or quant, or control vector) actually get hard things right?
2. How many tokens did it have to spend to get there?

Every task is generated deterministically in pure Python stdlib and graded against exact math, isolated Python/SQLite/regex execution, or strict structural checks. No LLM-as-judge required.

## Why three tiers?

When we tested our original suite against a strong reasoning model (`Gemini Helium`, low thinking, zero tools), it swept it at `32/32`. Even our first "hard" suite came back `24/24`. So instead of piling on trivia, we kept climbing until things actually broke:

| Suite | Default tasks | Areas covered | Gemini Helium (low, no tools) | Output tokens | What breaks |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `comprehensive` | 64 *(32 @ `--pairs 1`)* | 6/6 | `32/32` (100%) | — | Good sanity check / regression floor for 4B–30B quants |
| `hard` | 24 | 5/6 | `24/24` (100%) | ~12.0k (~501/task) | Custom mini-VM, pinned TTL+LFU cache, SQL CTEs, CRT, Bayes |
| **`extreme-cal`** | **28** | **6/6 (4–6 each)** | *calibration split* | — | Disjoint mirror of `extreme` (incl. 4-turn tool chain & agentic long context) for tuning without overfitting |
| **`extreme`** | **52** *(48 w/ `--text-only`)* | **7/7** | **`15/24` (62.5% on core 12)** | **~34.8k (~1,448/task)** | `n=8` poset, RCPSP, 9-node TSPTW, conditional Markov variance, 3-way biased race, Burnside, 5-turn incident tool chain, ~93k-char agentic long context, 4-file repo debugging, hard world knowledge, lipogram/acrostic creative writing, pure-stdlib PNG bar-chart & maze vision |

*Tool-call steps automatically emit granular sub-metrics (`name_acc`, `args_acc`, `no_hallucinated_rate`, `parallel_ok`) in JSON and HTML reports. `extreme-cal` shares the same 6 areas and grading mechanics as `extreme`, with zero overlapping families or instances (`audit` enforces this). Legacy OpenCAST training/eval splits and category aliases still work under `generate`, and are hidden from `list` unless you pass `list --all`. Token counts above come from batched zero-tool subagent runs; they're here to calibrate difficulty, not submitted as single-prompt leaderboard entries.*

The pattern surprised us a bit: even textbook nightmare coding problems (full Ji Driver Segment Tree Beats, lower-bound negative-cost MCMF, stock-split FIFO SQL) still came back `8/8` — just at ~1,841 tokens per task. What actually breaks strong models are **exact global optimization, constrained counting, and multi-step probability** where a plausible heuristic lands one or two off.

## What's inside

- **Toggleable token cap (default 32,768)** so reasoning models and token-reducing control vectors aren't confounded by artificial cutoffs — override with `--max-tokens N` or disable completely with `--no-cap`.
- **5× repeated runs by default** (`--seeds 42 43 44 45 46`) for stabler estimates; pass `--seeds 42` for a quick 1× smoke test.
- **All-Items vs. Matched-Completed** comparisons: scores are reported both overall *and* restricted to prompts where neither arm hit the token cap.
- **Seven rolled-up areas**: *Coding* (incl. 4-file repo debugging), *Math & Science*, *Reasoning*, *Tools & Agents*, *Language & Grounding* (incl. verified world knowledge & constrained creative writing), *Safety*, and *Multimodal* (pure-stdlib PNG chart & grid-path tasks; pass `--text-only` on `generate` to skip them).
- **Pareto token efficiency**:
  ```text
  token_efficiency_score = overall_score / (1 + mean_completion_tokens / 1024)
  ```
- **Offline HTML + JSON everywhere**: `docs/index.html` is the public leaderboard (model, quantization, backend, score, efficiency, Pareto frontier) and `docs/report.html` breaks down a single run or A/B compare. No CDNs, no build step.

## Quick start

```bash
python -m opencast_bench list

# Generate the default 'extreme' suite (52 tasks, 26 domains; add --text-only for text-only models)
python -m opencast_bench generate tasks.jsonl

# Run against any OpenAI-compatible endpoint (5 seeds by default; add --no-cap to omit max_tokens, or --seeds 42 for 1x)
python -m opencast_bench run tasks.jsonl stock.jsonl --label stock --allow-exec --workers 16
python -m opencast_bench run tasks.jsonl cand.jsonl  --label cand  --allow-exec --workers 16

# Compare (2-column CLI table, JSON, and standalone HTML)
python -m opencast_bench compare stock.jsonl cand.jsonl --table
python -m opencast_bench compare stock.jsonl cand.jsonl --json-out cmp.json --html-out cmp.html

# Rebuild docs/ from results/*.json
python scripts/build_site.py
```

`--allow-exec` runs generated Python, SQLite, and regex answers inside an isolated `python -I` subprocess with timeouts, rlimits, and an AST import/builtin blocklist. It is off by default.

## Leaderboard submissions

Open a PR adding one summary JSON to `results/` (see [CONTRIBUTING.md](CONTRIBUTING.md) and [results/SCHEMA.md](results/SCHEMA.md)). CI checks the schema, verifies the efficiency formula, runs the test suite, and rebuilds GitHub Pages on merge.

## Tests

```bash
python -m unittest discover -s tests -v
```

Apache-2.0.
