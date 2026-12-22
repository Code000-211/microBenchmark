# Submission Schema (`schema_version: 1`)

Each file in `results/*.json` describes one benchmark run. All fields below are validated automatically in CI by `opencast_bench.leaderboard.validate_submission()`.

```json
{
  "schema_version": 1,
  "model": "Muse-Glimmer-1.5-30B",
  "quantization": "IQ4R",
  "suite": "comprehensive",
  "max_tokens": 32768,
  "label": "stock",
  "backend": "radiance",
  "hardware": "1x Radeon AI PRO R9700 32GB",
  "date": "2026-12-23",
  "submitter": "your-github-handle",
  "notes": "Optional sampling / KV cache / control vector details.",
  "overall": {
    "n": 64,
    "accuracy": 0.75,
    "overall_score": 75.0,
    "token_efficiency_score": 48.21,
    "mean_completion_tokens": 569.1,
    "cutoffs": 0
  },
  "categories": {},
  "domains": {}
}
```

### Formula checked by CI

```text
token_efficiency_score = overall_score / (1 + mean_completion_tokens / 1024)
```

Submissions whose `token_efficiency_score` deviates by more than `0.15` from the formula are rejected by `validate-pr.yml`.
