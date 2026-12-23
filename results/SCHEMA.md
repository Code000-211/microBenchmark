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
  "radiance_config_path": "results/configs/your-run.yaml",
  "radiance_config_sha256": "<optional sha256 hex of the YAML>",
  "lossless": true,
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

### Optional Radiance YAML config (lossless verification)

Attach the exact serving/build YAML config using **either** field (not both):

- `radiance_config_path`: relative path to a committed `.yaml` / `.yml` file inside `results/configs/` (must stay under `results/`, no `..` traversal, max 64 KiB).
- `radiance_config`: inline YAML string (max 64 KiB).

Optional companion fields:

- `radiance_config_sha256`: expected 64-character lowercase SHA-256 hex digest of the exact YAML text (verified in CI).
- `lossless`: optional boolean claim (`true` / `false`).

CI inspects the YAML with a stdlib-only checker (`analyze_radiance_config`) and flags common lossy settings (such as quantized KV cache `fp8`/`int8`/`q4`/`q8`, quantized weights, `fp8_gemm`/`fp8_kv`, sparsity/pruning, or `lossless: false`).

- If `lossless: true` is claimed in JSON while the YAML contains lossy flags, validation **fails**.
- The leaderboard displays a **Config** badge (`LOSSLESS`, `LOSSY`, `YAML`, or `no cfg`), a Config filter, and an expandable YAML viewer with SHA-256 hash.

### Formula checked by CI

```text
token_efficiency_score = overall_score / (1 + mean_completion_tokens / 1024)
```

Submissions whose `token_efficiency_score` deviates by more than `0.15` from the formula are rejected by `validate-pr.yml`.
