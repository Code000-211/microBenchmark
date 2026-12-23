"""Validate all PR submissions in results/ and build docs/ (Leaderboard + sample Report)."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from opencast_bench.html_report import render_report_html
from opencast_bench.leaderboard import load_results, render_leaderboard_html


def main():
    results_dir = ROOT / "results"
    docs_dir = ROOT / "docs"
    docs_dir.mkdir(exist_ok=True)
    entries = load_results(results_dir)
    print(f"Validated {len(entries)} submission(s) from {results_dir}")

    # Page 2: Public Leaderboard (docs/index.html)
    lb_html = render_leaderboard_html(entries, report_href="report.html")
    (docs_dir / "index.html").write_text(lb_html, encoding="utf-8")

    # Page 1: Latest featured run report (docs/report.html)
    if entries:
        top = max(entries, key=lambda e: (e["overall"]["n"], e["overall"]["overall_score"], -e["overall"]["mean_completion_tokens"]))
        rep_data = {
            "config": {
                "label": f"{top['label']} ({top['suite']}, cap={top['max_tokens']})",
                "model": top["model"],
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
                "mean_wall_s": top["overall"].get("mean_wall_s"),
            },
            "categories": top.get("categories") or None,
            "domains": top.get("domains") or {},
        }
        (docs_dir / "report.html").write_text(
            render_report_html(rep_data, model=top["model"], quantization=top["quantization"],
                               leaderboard_href="index.html"),
            encoding="utf-8",
        )
    print(f"Built {docs_dir / 'index.html'} and {docs_dir / 'report.html'}")


if __name__ == "__main__":
    main()
