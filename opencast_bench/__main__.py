"""Run with python -m opencast.bench."""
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


PRIMARY_SUITES = ("extreme", "extreme-cal", "hard", "comprehensive")


def main():
    parser = argparse.ArgumentParser(description="microBenchmark: compact, deterministic LLM benchmarks")
    commands = parser.add_subparsers(dest="action", required=True)
    p_list = commands.add_parser("list", help="show primary benchmark suites (use --all for legacy splits)")
    p_list.add_argument("--all", action="store_true", help="include legacy OpenCAST training/eval splits and aliases")
    p = commands.add_parser("generate", help="create a frozen task manifest (default suite: extreme)")
    p.add_argument("suite_or_output", help="suite name, or output path to generate the default 'extreme' suite")
    p.add_argument("output", nargs="?", help="output path when a suite name is given explicitly")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pairs", type=positive, help="number of pairs per family")
    p.add_argument("--difficulty", type=int, choices=[1, 2, 3], default=2)
    p.add_argument("--turns", type=positive, default=16)
    p.add_argument("--records", type=positive, default=0, help="number of unique IDs, three revisions each")
    p.add_argument("--families", nargs="+", default=[])
    p.add_argument("--text-only", action="store_true",
                   help="exclude multimodal vision_* tasks (for text-only models)")
    commands.add_parser("audit").add_argument("paths", nargs="+")
    p = commands.add_parser("run", help="run a manifest against an OpenAI-compatible endpoint")
    p.add_argument("manifest")
    p.add_argument("output")
    p.add_argument("--base-url", default="http://127.0.0.1:8098/v1")
    p.add_argument("--model", default="target")
    p.add_argument("--label", required=True, help="unique model/bundle revision")
    p.add_argument("--workers", type=positive, default=8)
    p.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS),
                   help="sampling seeds per task (default: 5 seeds for stabler results; pass --seeds 42 for 1x)")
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
                   help="enable isolated subprocess evaluation for code_exec/sql_exec/regex_exec tasks")
    p.add_argument("--judge-url", help="optional OpenAI-compatible judge endpoint for prose/rubric scoring")
    p.add_argument("--judge-model", help="model name for --judge-url")
    p = commands.add_parser("report")
    p.add_argument("path")
    p.add_argument("--json-out", help="write machine-readable JSON report to path")
    p.add_argument("--html-out", help="write self-contained human-readable HTML report to path")
    p.add_argument("--config", help="optional Radiance YAML / Saber TOML / Xenithium .env config to embed in HTML report")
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
            cfg_path = args.pop("config")
            result = report(**args)
            if json_out:
                with open(json_out, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
            if html_out:
                cfg_info, cfg_text = None, None
                if cfg_path:
                    from pathlib import Path
                    from .leaderboard import analyze_engine_config
                    cp = Path(cfg_path)
                    cfg_text = cp.read_text(encoding="utf-8")
                    cfg_info = analyze_engine_config(cfg_text, filename=cp.name)
                    cfg_info["path"] = cfg_path
                with open(html_out, "w", encoding="utf-8") as fh:
                    fh.write(render_report_html(
                        result,
                        model=(cfg_info or {}).get("inferred_model"),
                        quantization=(cfg_info or {}).get("inferred_quantization"),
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
