"""Validate all PR submissions in results/ and build docs/ (Leaderboard + sample Report)."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from microbenchmark.html_report import render_report_html
from microbenchmark.leaderboard import load_legacy_results, load_results, render_leaderboard_html


def main():
    results_dir = ROOT / "results"
    docs_dir = ROOT / "docs"
    docs_dir.mkdir(exist_ok=True)
    entries = load_results(results_dir)
    legacy_entries = load_legacy_results(results_dir)
    print(f"Validated {len(entries)} current submission(s) and {len(legacy_entries)} legacy submission(s) from {results_dir}")

    # Page 2: Public Leaderboard (docs/index.html)
    lb_html = render_leaderboard_html(
        entries,
        report_href="report.html",
        is_legacy=False,
        legacy_href="legacy.html",
        current_href="index.html",
        current_count=len(entries),
        legacy_count=len(legacy_entries),
    )
    (docs_dir / "index.html").write_text(lb_html, encoding="utf-8")

    # Page 3: Legacy Archive Leaderboard (docs/legacy.html)
    leg_html = render_leaderboard_html(
        legacy_entries,
        report_href="report.html",
        is_legacy=True,
        legacy_href="legacy.html",
        current_href="index.html",
        current_count=len(entries),
        legacy_count=len(legacy_entries),
    )
    (docs_dir / "legacy.html").write_text(leg_html, encoding="utf-8")

    # Page 1: Latest featured run report (docs/report.html)
    if entries:
        top = max(
            entries,
            key=lambda e: (
                1 if e["suite"] == "extreme" else 0,
                e["overall"]["n"],
                e["overall"]["overall_score"],
                -e["overall"]["mean_completion_tokens"],
            ),
        )
        cap_txt = f"cap={top['max_tokens']}" if top["max_tokens"] else "no cap"
        rep_data = {
            "config": {
                "label": f"{top['label']} ({top['suite']}, {cap_txt})",
                "model": top["model"],
                "max_tokens": top["max_tokens"],
                "no_cap": top["max_tokens"] is None,
            },
            "overall": {
                "n": top["overall"]["n"],
                "accuracy": top["overall"]["accuracy"],
                "domain_macro": top["overall"]["overall_score"] / 100.0,
                "overall_score": top["overall"]["overall_score"],
                "token_efficiency_score": top["overall"]["token_efficiency_score"],
                "mean_completion_tokens": top["overall"]["mean_completion_tokens"],
                "completion_tokens": int(round(top["overall"]["mean_completion_tokens"] * top["overall"]["n"])),
                "cutoffs": top["overall"]["cutoffs"],
                "completed_n": top["overall"]["n"] - top["overall"]["cutoffs"],
                "completed_accuracy": top["overall"].get("completed_accuracy"),
                "content_accuracy": top["overall"].get("content_accuracy"),
                "format_accuracy": top["overall"].get("format_accuracy"),
                "pair_accuracy": top["overall"].get("pair_accuracy"),
                "test_pass_rate": top["overall"].get("test_pass_rate"),
                "mean_kernel_speedup": top["overall"].get("mean_kernel_speedup"),
                "loop_guards": top["overall"].get("loop_guards"),
                "mean_wall_s": top["overall"].get("mean_wall_s"),
                "tool_metrics": top["overall"].get("tool_metrics"),
            },
            "tiers": top.get("tiers") or None,
            "categories": top.get("categories") or None,
            "languages": top.get("languages") or None,
            "domains": top.get("domains") or {},
        }
        meta = {
            "model": top["model"],
            "quantization": top["quantization"],
            "backend": top.get("backend"),
            "hardware": top.get("hardware"),
            "suite": top.get("suite"),
            "max_tokens": top.get("max_tokens"),
            "date": top.get("date"),
            "submitter": top.get("submitter"),
            "notes": top.get("notes"),
        }
        (docs_dir / "report.html").write_text(
            render_report_html(
                rep_data,
                model=top["model"],
                quantization=top["quantization"],
                leaderboard_href="index.html",
                meta=meta,
                config_info=top.get("_config_info"),
                config_text=top.get("_config_yaml"),
            ),
            encoding="utf-8",
        )
    else:
        empty_html = (
            "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<title>microBenchmark — Latest Report</title>"
            "<style>body{margin:0;min-height:100vh;display:grid;place-items:center;"
            "background:#0d1117;color:#e6edf3;font-family:system-ui,-apple-system,sans-serif;padding:24px}"
            ".card{max-width:520px;background:#161b22;border:1px solid #30363d;border-radius:12px;padding:28px 32px;text-align:center}"
            "h1{margin:0 0 10px;font-size:20px}p{margin:0 0 18px;color:#8b949e;line-height:1.5}"
            "a{display:inline-block;padding:9px 16px;border-radius:8px;background:#238636;color:#fff;text-decoration:none;font-weight:600;font-size:14px}"
            "</style></head><body><div class='card'>"
            "<h1>No reports yet</h1>"
            "<p>The leaderboard was reset for the 100-task polyglot &amp; ML/kernel <code>v3</code> <code>extreme</code> suite. "
            "Submit a PR with a summary JSON in <code>results/</code> to appear here (previous <code>v2</code> and <code>v1</code> runs are archived under Legacy).</p>"
            "<a href='index.html'>Back to Leaderboard</a>"
            "</div></body></html>"
        )
        (docs_dir / "report.html").write_text(empty_html, encoding="utf-8")
    print(f"Built {docs_dir / 'index.html'} and {docs_dir / 'report.html'}")


if __name__ == "__main__":
    main()
