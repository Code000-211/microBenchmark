# Contributing Benchmark Results

Submit verified microBenchmark runs via Pull Request so we keep an open, reproducible log of **Model × Quantization × Control-Vector** scores and token efficiency.

## 3-Step Submission

1. **Run the benchmark** (use `--allow-exec` for `comprehensive` / `hard` / `extreme` so C++20/Rust/Go/TypeScript/Python/SQL/Kernel tasks run in isolated evaluators; check compilers with `python -m microbenchmark check-env`):
   ```bash
   python -m microbenchmark generate tasks.jsonl            # defaults to 'extreme' v3 (100 tasks, 8 areas, 6 languages; add --text-only for 90 text-only tasks)
   python -m microbenchmark run tasks.jsonl run.jsonl --label stock --allow-exec
   python -m microbenchmark report run.jsonl --json-out rep.json --html-out rep.html --config your-run.yaml
   ```
2. **Generate a submission JSON under `results/`** following `results/SCHEMA.md` (either click **Submit Result (PR)** inside the generated `rep.html` to fill, preview, download, or open the pre-filled GitHub editor directly — or run):
   ```bash
   python -m microbenchmark report run.jsonl \
     --submission-out results/<github-user>__<model>__<quant>__<suite>__<label>__<YYYY-MM-DD>.json \
     --model <model> --quant <quant> --suite extreme --backend radiance \
     --hardware "<gpu>" --submitter <github-user> --config your-run.yaml
   ```
   *(Recommended)* Also attach your exact serving/build config under `results/configs/<same-stem>.<yaml|toml|env>` (**Radiance** YAML, **Saber** TOML, or **Xenithium** `.env`) and set `"config_path": "results/configs/<same-stem>.<ext>"` (or embed it inline via `"config"`, which `--submission-out --config ...` does automatically). CI verifies its optional SHA-256, auto-detects `model` / `quantization` when omitted, and inspects it for lossy KV/wire/attention/quant flags so reviewers can confirm whether the build was lossless.
3. **Open a Pull Request.** GitHub Actions automatically validates the JSON schema, checks that `token_efficiency_score` matches the exact formula, checks any attached engine config (YAML / TOML / ENV) for lossless consistency, runs unit tests, and rebuilds the static Leaderboard (`docs/index.html`) on merge.

## Rules

- Include exact **`model`** and **`quantization`** (e.g. `BF16`, `FP8`, `IQ4R`, `W4A16`, `Q4_K_M`, `AWQ-4bit`, `EXL2-4.5bpw`), or attach a config file that lets CI auto-detect them.
- Attach your **engine config** (`config_path` or `config`) whenever running on Radiance, Saber, or Xenithium so others can verify exact lossless/lossy settings.
- Never mix results from different `suite` or `max_tokens` caps without labeling them clearly.
- Keep raw model weights and private prompts out of PRs — commit only the summary JSON in `results/` (and optional config YAML in `results/configs/`).
