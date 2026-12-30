# Submission Schema (`schema_version: 1`)

Each file in `results/*.json` describes one benchmark run. All fields below are validated automatically in CI by `microbenchmark.leaderboard.validate_submission()`.

```json
{
  "schema_version": 1,
  "model": "Muse-Glimmer-1.5-30B",
  "quantization": "IQ4R",
  "suite": "extreme",
  "max_tokens": 131072,
  "label": "stock",
  "backend": "radiance",
  "hardware": "1x Radeon AI PRO R9700 32GB",
  "date": "2026-12-26",
  "submitter": "your-github-handle",
  "notes": "Optional sampling / KV cache / control vector details.",
  "config_path": "results/configs/your-run.yaml",
  "config_sha256": "<optional sha256 hex of the config>",
  "lossless": true,
  "overall": {
    "n": 20,
    "scoring_mode": "points",
    "total_points": 1544.7,
    "max_points": 2000,
    "mean_points": 77.23,
    "accuracy": 0.95,
    "overall_score": 77.23,
    "token_efficiency_score": 12.87,
    "mean_completion_tokens": 5120.0,
    "cutoffs": 0,
    "loop_guards": 0,
    "mean_kernel_speedup": 10.70
  },
  "languages": {},
  "categories": {},
  "domains": {}
}
```

### Optional engine config (Radiance YAML, Saber TOML, or Xenithium `.env` — lossless check + auto model/quant)

Attach the exact serving/build config using **either** field (not both; `config*` and legacy `radiance_config*` are both accepted):

- `config_path` / `radiance_config_path`: relative path to a committed `.yaml`, `.yml`, `.toml`, or `.env` file inside `results/configs/` (no `..` traversal, max 64 KiB).
- `config` / `radiance_config`: inline YAML, TOML, or `.env` string (max 64 KiB).

Optional companion fields:

- `suite_version`: optional version tag (e.g. `"v5.0"` for the current 20-task / `2,000`-point continuous-quality suite, `"v4.0-legacy"` for archived 64-task runs under `results/legacy-v4.0/`, `"v3.2-legacy"`, `"v3.1-legacy"`, `"v3-legacy"`, `"v2-legacy"`, `"v1-legacy"`). Defaults to `"v5.0"` in `results/`.
- `overall.scoring_mode` / `total_points` / `max_points` / `mean_points`: emitted automatically by `microbenchmark report` for `v5.0` points-based runs (`0–100` pts per task, `total_points` out of `2,000`, `overall_score == mean_points`). Per-category, per-language, and per-domain entries also include `total_points`, `max_points`, and `mean_points`.
- `languages`: optional per-programming-language scorecard (`cpp`, `python`, `rust`, `go`, `typescript`; `sql` on legacy suites).
- `config_sha256` / `radiance_config_sha256`: expected 64-character lowercase SHA-256 hex digest of the exact config text (verified in CI).
- `lossless`: optional boolean claim (`true` / `false`).
- `model` / `quantization`: may be omitted or set to `"auto"` when an attached config allows auto-detection.
- `max_tokens`: positive integer for capped runs, or `null` for `--no-cap` runs (displayed as `no cap`).

CI inspects the config with a stdlib-only checker (`analyze_engine_config`) supporting **Radiance YAML**, **Saber (`saber-engine`) TOML/YAML**, and **Xenithium `.env`**, automatically inferring `engine`, `model`, and `quantization`, and flagging common lossy settings:

- **Radiance (YAML):**
  - All-reduce / TP wire: `tp-wire: wht6` / `ti8` / `i8` / `fp8` (and nested `all-reduce.wire`)
  - Hyper-connection quantization: `RADIANCE_HC_QUANT_E4M3: 1`, `hc-quant` / `hc-dtype`, nested `hyper-connection: { quant: e4m3 }` (`RADIANCE_HC_WRITE_READ` is recorded as a note)
  - KV & recurrent state caches: `kv-cache-dtype: i8` / `i6r` / `i4r` / `fp8`, `state-cache-dtype: f16` / `bf16` (anything other than `f32`/`auto`)
  - Plugin options & mixed quant: `plugin-options.exl3i.int8-verify: "on"`, `handoff-mixed-quant: true`, `fp8_gemm`/`fp8_kv`, sparsity/pruning, or `lossless: false`
- **Saber (`saber-engine` TOML / YAML):**
  - P2P / all-reduce: `SABER_P2P_MODE=band` (permits WHT6), `saber_ar_wht` plugin without `--ar-exact` / `--fn-ar-exact` / `SABER_P2P_MODE=exact|sdma`
  - Attention / LM head / GDN / HC: `SABER_ATTN_FP8=1`, `SABER_NVFP4_LMHEAD=1`, `--fn-hc-backend` non-BF16/FP32, `--kv-dtype` (`i8`/`fp8`/`i6r`/`i4r`), `--gdn-fp16` / `gdn_state: fp16`
  - (`SABER_QW4_BF16_DU` and `SABER_QW4_HC_DU` are byte-identical BF16 fusions and logged as notes, not lossy flags.)
- **Xenithium (`.env`):**
  - KV / wire / GDN / LM head: `XEN_KV=int8|int8-v4`, `XEN_WIRE=int8`, `XEN_GDN_W4=int4|int4-qkvz`, `XEN_LM_HEAD=int4` (`int4-rescore` and `XEN_GDN_W4=int8` are logged as notes)
  - Quantized compute paths: `XEN_DECODE_W4=a8`, `XEN_PREFILL_W4=a8`, `XEN_PREFILL_MOE=w4a8|w4a16-fast`, `XEN_DECODE_MOE=w4a8`, `XEN_PREFILL_DENSE=w8a8|w8a8-row`, `XEN_DECODE_ATTN=int8|int8-fast`, `XEN_PREFILL_ATTN=int8|int8-fast`, `XEN_QSA_PREFILL=xmx`
  - Sparse page selection: `XEN_ATTN_SELECT>0`, `XEN_PREFILL_SELECT>0`, `XEN_TRAINED_QSA_DELTA_DIR`, `XEN_TRAINED_QSA_PREFILL_XMX=1`
  - (`XEN_DRAFTER_INT4` and `XEN_DRAFT_HEAD` are output-identical speculative-drafter settings and logged as notes, not lossy flags.)

- If `lossless: true` is claimed in JSON while the config contains lossy flags, validation **fails**.
- If JSON `quantization` differs from the auto-detected config quantization, a transparent `quant mismatch` note is shown in the leaderboard.
- The leaderboard displays an **Engine** tag (`[radiance]` / `[saber]` / `[xenithium]`), a **Config** badge (`LOSSLESS`, `LOSSY`, `CFG`, or `no cfg`), auto-detected `model` + `quant`, a Config filter, and an expandable YAML/TOML/ENV viewer with SHA-256 hash.

### Formula checked by CI

```text
token_efficiency_score = overall_score / (1 + mean_completion_tokens / 1024)
```

Submissions whose `token_efficiency_score` deviates by more than `0.15` from the formula are rejected by `validate-pr.yml`.
