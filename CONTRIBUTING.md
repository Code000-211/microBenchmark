# Contributing Benchmark Results

Submit verified microBenchmark runs via Pull Request so we keep an open, reproducible log of **Model × Quantization × Control-Vector** scores and token efficiency.

## 3-Step Submission

1. **Run the benchmark** (use `--allow-exec` for `comprehensive` / `hard` / `extreme` so Python/SQL/Regex tasks run in the isolated evaluator):
   ```bash
   python -m opencast_bench generate comprehensive comp.jsonl
   python -m opencast_bench run comp.jsonl run.jsonl --label stock --allow-exec --workers 16
   python -m opencast_bench report run.jsonl --json-out rep.json --html-out rep.html
   ```
2. **Add one JSON file under `results/`** following `results/SCHEMA.md`, named:
   ```text
   results/<github-user>__<model>__<quant>__<suite>__<label>__<YYYY-MM-DD>.json
   ```
3. **Open a Pull Request.** GitHub Actions automatically validates the JSON schema, checks that `token_efficiency_score` matches the exact formula, runs unit tests, and rebuilds the static Leaderboard (`docs/index.html`) on merge.

## Rules

- Always include exact **`model`** and **`quantization`** (e.g. `BF16`, `FP8`, `IQ4R`, `Q4_K_M`, `AWQ-4bit`, `EXL2-4.5bpw`).
- Never mix results from different `suite` or `max_tokens` caps without labeling them clearly.
- Keep raw model weights and private prompts out of PRs — commit only the summary JSON in `results/`.
