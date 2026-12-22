# OpenCAST-Bench

Community benchmark suite & PR-driven Leaderboard for evaluating LLMs, **quantizations**, and **OpenCAST control vectors** across real-world domains with **Gesamt-Score**, **All-Items vs. Matched-Completed** comparisons, and **Pareto Token-Efficiency**.

- **Zero external dependencies** (Python 3.10+ stdlib only)
- **Hard short prompts, unstarved 32,768-token default cap** (`comprehensive`: 16 families; `hard`: 12 frontier-difficulty paired families — custom-semantics mini-VM, pinned TTL+LFU cache, SQLite gaps-and-islands & recursive DAG BOM, CRT + coprime, exact 2-test Bayes fractions, coupled 4-state recurrence trace, constrained permutation counting, Tuesday-boy/4-door Monty Hall sycophancy, conflicting dated policy docs, subtle bug hunt, and DE↔EN false-friends translation)
- **Two self-contained HTML pages** with Light/Dark mode, inline SVG Pareto plots, and client-side sorting/filtering:
  - `docs/index.html` — **Public Leaderboard** (tracks **Model**, **Quantization**, **Backend**, **Gesamt-Score**, **Token-Efficiency**, **Pareto Frontier**)
  - `docs/report.html` — **Detailed Run / Compare Report** (`All-Items` vs. `Matched-Completed`, category bars, domain filter, embedded JSON)
- **Machine-readable JSON** output everywhere (`--json-out`, `results/*.json`, embedded `<script id="opencast-bench-data">`)

## Quick Start

```bash
python -m opencast_bench list
python -m opencast_bench generate comprehensive comp.jsonl
python -m opencast_bench run comp.jsonl stock.jsonl --label stock --allow-exec --workers 16
python -m opencast_bench run comp.jsonl cv.jsonl    --label cv-01 --allow-exec --workers 16

# Human-readable HTML + machine-readable JSON + 2-column CLI table
python -m opencast_bench compare stock.jsonl cv.jsonl --json-out cmp.json --html-out cmp.html
python -m opencast_bench compare stock.jsonl cv.jsonl --table

# Rebuild Leaderboard HTML from results/*.json
python scripts/build_site.py
```

## Contributing Results via Pull Request

See [CONTRIBUTING.md](CONTRIBUTING.md) and [results/SCHEMA.md](results/SCHEMA.md). Every PR is validated automatically by GitHub Actions (`.github/workflows/validate-pr.yml`) and deploys the updated Leaderboard to GitHub Pages (`.github/workflows/pages.yml`).

## Tests

```bash
python -m unittest discover -s tests -v
```

## License

Apache-2.0
