"""Run with python -m microbenchmark."""
import argparse
import json
import math
import sys

from .dataset import DEFAULT_SUITE, SUITES, audit, catalog, generate, write
from .html_report import render_compare_html, render_report_html
from .metrics import compare, export_sft, format_compare_table, matrix, mine, report, select
from .runner import DEFAULT_SEEDS, run


def positive(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


PRIMARY_SUITES = ("v5", "v5-cal", "v4", "v4-cal", "coding-polyglot", "ml-kernels", "hard", "comprehensive")


def main():
    parser = argparse.ArgumentParser(description="microBenchmark: compact, deterministic LLM benchmarks")
    commands = parser.add_subparsers(dest="action", required=True)
    p_list = commands.add_parser("list", help="show primary benchmark suites (use --all for legacy splits)")
    p_list.add_argument("--all", action="store_true", help="include legacy OpenCAST training/eval splits and aliases")
    commands.add_parser("check-env", help="check installed compilers/runtimes for polyglot coding & kernel tasks")
    p = commands.add_parser("generate", help="create a frozen task manifest (suites: v5, v4, v5-cal, v4-cal; default: v5)")
    p.add_argument("suite_or_output", help="suite name ('v5' for 30-task 3,000-pt optimization, 'v4' for 64-task frontier), or output path for default 'v5'")
    p.add_argument("output", nargs="?", help="output path when a suite name is given explicitly")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pairs", type=positive, help="number of pairs per family")
    p.add_argument("--difficulty", type=int, choices=[1, 2, 3], default=2)
    p.add_argument("--turns", type=positive, default=16)
    p.add_argument("--records", type=positive, default=0, help="number of unique IDs, three revisions each")
    p.add_argument("--families", nargs="+", default=[])
    p.add_argument("--categories", nargs="+", default=[],
                   help="filter to specific category(ies) (v5: llm_kernels ml_opt algorithms compilers systems databases physics_control decision_reasoning agentic_planning retrieval_infra; v4: coding_exec ml_kernels math_science reasoning agentic_tools multimodal grounding multilingual creative safety)")
    p.add_argument("--languages", nargs="+", default=[],
                   help="filter to coding/kernel families for specific language(s): cpp rust go typescript python sql")
    p.add_argument("--coding-only", action="store_true",
                   help="include only executable coding & kernel language families")
    p.add_argument("--text-only", action="store_true",
                   help="exclude multimodal vision_* tasks (for text-only models)")
    commands.add_parser("audit").add_argument("paths", nargs="+")
    p = commands.add_parser("run", help="run a manifest against an OpenAI-compatible endpoint")
    p.add_argument("manifest")
    p.add_argument("output")
    p.add_argument("--base-url", default="http://127.0.0.1:8098/v1")
    p.add_argument("--model", default="target")
    p.add_argument("--label", required=True, help="unique model/bundle revision")
    p.add_argument("--workers", type=positive, default=4)
    p.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS),
                   help="sampling seeds per task (default: 2 seeds (42, 43) for fast, low-variance runs; pass --seeds 42 for 1x)")
    p.add_argument("--temperature", type=float, default=1.0,
                   help="sampling temperature (default: 1.0; pass 0 for greedy decoding)")
    p.add_argument("--extra", type=json.loads, help="JSON object of server-specific sampling fields")
    p.add_argument("--timeout", type=positive, default=120, help="per-request socket timeout in seconds")
    cap_grp = p.add_mutually_exclusive_group()
    cap_grp.add_argument("--max-tokens", type=positive, help="enable/override each turn's generated token cap")
    cap_grp.add_argument("--no-cap", action="store_true",
                         help="disable the per-turn max_tokens cap (omit max_tokens from API requests)")
    p.add_argument("--minutes", type=float, help="stop submitting new episodes after this many minutes")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--allow-exec", action="store_true",
                   help="enable isolated subprocess evaluation for code/polyglot/kernel/agent_repo tasks")
    p.add_argument("--no-loop-guard", action="store_true",
                   help="disable streaming repetition loop guard (reverts to non-streaming requests)")
    p.add_argument("--judge-url", help="optional OpenAI-compatible judge endpoint for prose/rubric scoring")
    p.add_argument("--judge-model", help="model name for --judge-url")
    p = commands.add_parser("report")
    p.add_argument("path")
    p.add_argument("--json-out", help="write machine-readable JSON report to path")
    p.add_argument("--html-out", help="write self-contained human-readable HTML report to path")
    p.add_argument("--submission-out", help="write validated schema_version=1 PR submission JSON for results/")
    p.add_argument("--config", help="optional Radiance YAML / Saber TOML / Xenithium .env config to embed")
    p.add_argument("--config-path", help="repo-relative results/configs/... path to reference in submission JSON")
    p.add_argument("--no-embed-config", action="store_true",
                   help="do not embed --config inline in --submission-out JSON")
    p.add_argument("--model", help="model name for HTML report / submission JSON (auto-detected from --config if omitted)")
    p.add_argument("--quant", "--quantization", dest="quantization",
                   help="quantization tag (e.g. BF16, FP8, IQ4R; auto-detected from --config if omitted)")
    p.add_argument("--suite", help="benchmark suite name (e.g. extreme, hard, comprehensive)")
    p.add_argument("--backend", help="serving engine/backend (e.g. radiance, vllm, saber, xenithium)")
    p.add_argument("--hardware", help="hardware description (e.g. '2x R9700 32GB')")
    p.add_argument("--label", help="override run label in submission JSON")
    p.add_argument("--submitter", help="GitHub handle for submission JSON")
    p.add_argument("--reasoning-effort", "--thinking-level", dest="reasoning_effort",
                   help="thinking / reasoning effort level (e.g. off, low, medium, high, xhigh, max; auto-detected from --extra / --config if omitted)")
    p.add_argument("--notes", help="optional notes for HTML report / submission JSON")
    p.add_argument("--date", dest="run_date", help="run date YYYY-MM-DD (default: today)")
    loss_grp = p.add_mutually_exclusive_group()
    loss_grp.add_argument("--lossless", action="store_true", help="set lossless=true in submission JSON")
    loss_grp.add_argument("--lossy", action="store_true", help="set lossless=false in submission JSON")
    p = commands.add_parser("matrix", help="compare multiple control-vector runs by domain")
    p.add_argument("baseline")
    p.add_argument("candidates", nargs="+")
    p = commands.add_parser("compare")
    p.add_argument("baseline")
    p.add_argument("candidate")
    p.add_argument("--table", action="store_true",
                   help="print side-by-side All-Items vs. Matched-Completed table")
    p.add_argument("--json-out", help="write machine-readable JSON comparison to path")
    p.add_argument("--html-out", help="write self-contained human-readable HTML report to path")
    p = commands.add_parser("select", help="choose development pairs by empirical baseline difficulty")
    p.add_argument("manifest")
    p.add_argument("traces")
    p.add_argument("output")
    p.add_argument("--pairs", type=positive, default=2)
    p.add_argument("--controls", type=int, default=0, help="reserve this many easier pairs per family")
    p.add_argument("--target", type=float, default=0.55)
    for action in ("mine", "sft"):
        p = commands.add_parser(action)
        p.add_argument("manifest")
        if action == "mine":
            p.add_argument("traces")
            p.add_argument("--include-cutoffs", action="store_true",
                           help="also emit chosen(ok) vs rejected(length cutoff) anti-overthinking pairs")
            p.add_argument("--min-length-ratio", type=float, default=None,
                           help="emit length pairs when longest ok >= ratio * shortest ok (e.g. 1.5)")
        p.add_argument("output")
    args = vars(parser.parse_args())
    action = args.pop("action")
    try:
        if action == "generate":
            first = args.pop("suite_or_output")
            second = args.pop("output")
            if second is None:
                suite, output = DEFAULT_SUITE, first
            else:
                if first not in SUITES:
                    parser.error(f"unknown suite {first!r}; choose from {', '.join(SUITES)}")
                suite, output = first, second
            text_only = args.pop("text_only")
            items = list(generate(suite=suite, include_vision=not text_only, **args))
            write(output, items)
            result = dict(path=output, suite=suite, tasks=len(items), requests=sum(c.get("turns", 1) for c in items),
                          max_generated_tokens=sum(c.get("turns", 1)*c["cap"] for c in items))
        elif action == "check-env":
            from .polyglot_exec import check_env
            result = check_env()
        elif action == "list":
            show_all = args.pop("all")
            names = SUITES if show_all else {k: SUITES[k] for k in PRIMARY_SUITES}
            result = {
                name: {
                    "tasks": len(catalog(name)) * 2 * default_pairs,
                    "families": list(catalog(name)),
                }
                for name, (_, default_pairs) in names.items()
            }
        elif action == "report":
            json_out = args.pop("json_out")
            html_out = args.pop("html_out")
            sub_out = args.pop("submission_out")
            cfg_path = args.pop("config")
            cfg_rel_path = args.pop("config_path")
            no_embed_cfg = args.pop("no_embed_config")
            meta_model = args.pop("model")
            meta_quant = args.pop("quantization")
            meta_suite = args.pop("suite")
            meta_backend = args.pop("backend")
            meta_hardware = args.pop("hardware")
            meta_label = args.pop("label")
            meta_submitter = args.pop("submitter")
            meta_effort = args.pop("reasoning_effort")
            meta_notes = args.pop("notes")
            meta_date = args.pop("run_date")
            lossless_true = args.pop("lossless")
            lossless_false = args.pop("lossy")
            lossless_claim = True if lossless_true else (False if lossless_false else None)
            result = report(**args)
            cfg_info, cfg_text = None, None
            if cfg_path:
                from pathlib import Path
                from .leaderboard import analyze_engine_config
                cp = Path(cfg_path)
                cfg_text = cp.read_text(encoding="utf-8")
                cfg_info = analyze_engine_config(cfg_text, filename=cp.name)
                cfg_info["path"] = cfg_path
            if json_out:
                with open(json_out, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
            if sub_out:
                from .leaderboard import build_submission
                sub_entry = build_submission(
                    result,
                    model=meta_model,
                    quantization=meta_quant,
                    suite=meta_suite,
                    backend=meta_backend,
                    hardware=meta_hardware,
                    label=meta_label,
                    submitter=meta_submitter,
                    reasoning_effort=meta_effort,
                    notes=meta_notes,
                    run_date=meta_date,
                    config_text=None if (no_embed_cfg and not cfg_rel_path) else cfg_text,
                    config_filename=cfg_path,
                    config_path=cfg_rel_path,
                    lossless=lossless_claim,
                )
                with open(sub_out, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(sub_entry, indent=2, ensure_ascii=False) + "\n")
            if html_out:
                meta = {
                    k: v for k, v in (
                        ("model", meta_model or (cfg_info or {}).get("inferred_model")),
                        ("quantization", meta_quant or (cfg_info or {}).get("inferred_quantization")),
                        ("suite", meta_suite),
                        ("backend", meta_backend),
                        ("hardware", meta_hardware),
                        ("submitter", meta_submitter),
                        ("reasoning_effort", meta_effort),
                        ("notes", meta_notes),
                        ("date", meta_date),
                    ) if v is not None
                }
                if meta_label:
                    meta["label"] = meta_label
                with open(html_out, "w", encoding="utf-8") as fh:
                    fh.write(render_report_html(
                        result,
                        model=meta.get("model"),
                        quantization=meta.get("quantization"),
                        meta=meta,
                        config_info=cfg_info,
                        config_text=cfg_text,
                    ))
            print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
            return 0
        elif action == "compare":
            want_table = args.pop("table")
            json_out = args.pop("json_out")
            html_out = args.pop("html_out")
            result = compare(**args)
            if json_out:
                with open(json_out, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
            if html_out:
                with open(html_out, "w", encoding="utf-8") as fh:
                    fh.write(render_compare_html(result))
            if want_table:
                print(format_compare_table(result))
            else:
                print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
            return 0
        else:
            if action == "run":
                args["loop_guard"] = not args.pop("no_loop_guard")
                if args["minutes"] is not None and not 0 < args["minutes"] < math.inf:
                    parser.error("minutes must be positive and finite")
                if not 0 <= args["temperature"] <= 2:
                    parser.error("temperature must be between 0 and 2")
                if bool(args["judge_url"]) != bool(args["judge_model"]):
                    parser.error("--judge-url and --judge-model must be provided together")
            result = {"audit": audit, "run": run, "report": report, "matrix": matrix, "compare": compare, "select": select,
                      "mine": mine, "sft": export_sft}[action](**args)
        print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
        return 0 if result.get("complete", True) else 2
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
