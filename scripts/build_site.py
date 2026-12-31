"""Validate all PR submissions in results/ and build docs/ (Live v5 + Live v4.0 Leaderboards, Legacy archives & sample Report)."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from microbenchmark.html_report import render_report_html
from microbenchmark.leaderboard import (
    CURRENT_SUITE_VERSION,
    LIVE_V4_VERSION,
    is_v5_entry,
    load_legacy_v1_results,
    load_legacy_v2_results,
    load_legacy_v31_results,
    load_legacy_v32_results,
    load_legacy_v3_results,
    load_results,
    render_leaderboard_html,
)


def main():
    results_dir = ROOT / "results"
    docs_dir = ROOT / "docs"
    docs_dir.mkdir(exist_ok=True)
    all_entries = load_results(results_dir)
    v5_entries = [e for e in all_entries if is_v5_entry(e)]
    v4_entries = [e for e in all_entries if not is_v5_entry(e)]
    legacy_v32 = load_legacy_v32_results(results_dir)
    legacy_v31 = load_legacy_v31_results(results_dir)
    legacy_v3 = load_legacy_v3_results(results_dir)
    legacy_v2 = load_legacy_v2_results(results_dir)
    legacy_v1 = load_legacy_v1_results(results_dir)
    print(
        f"Validated {len(v5_entries)} live {CURRENT_SUITE_VERSION} submission(s), "
        f"{len(v4_entries)} live {LIVE_V4_VERSION} submission(s) "
        f"(total {len(all_entries)} in {results_dir}), "
        f"{len(legacy_v32)} legacy-v3.2 submission(s), "
        f"{len(legacy_v31)} legacy-v3.1 submission(s), "
        f"{len(legacy_v3)} legacy-v3.0 submission(s), "
        f"{len(legacy_v2)} legacy-v2 submission(s), and "
        f"{len(legacy_v1)} legacy-v1 submission(s) from {results_dir}"
    )

    # Dual live leaderboards side-by-side:
    # - docs/index.html -> live v5.0 (30 continuous-quality tasks, 3,000 pts — primary landing page)
    # - docs/v4.html    -> live v4.0 (64 tasks, 50+ community runs)
    nav_kw = dict(
        report_href="report.html",
        current_href="index.html",
        current_count=len(v5_entries),
        v4_href="v4.html",
        v4_count=len(v4_entries),
        legacy_v32_href="legacy-v3.2.html",
        legacy_v31_href="legacy-v3.1.html",
        legacy_v3_href="legacy-v3.html",
        legacy_v2_href="legacy-v2.html",
        legacy_v1_href="legacy-v1.html",
        legacy_v32_count=len(legacy_v32),
        legacy_v31_count=len(legacy_v31),
        legacy_v3_count=len(legacy_v3),
        legacy_v2_count=len(legacy_v2),
        legacy_v1_count=len(legacy_v1),
    )

    # Live v5.0 Leaderboard (docs/index.html) & Live v4.0 Leaderboard (docs/v4.html)
    (docs_dir / "index.html").write_text(
        render_leaderboard_html(v5_entries, is_legacy=False, active_tab="v5", **nav_kw),
        encoding="utf-8",
    )
    (docs_dir / "v4.html").write_text(
        render_leaderboard_html(v4_entries, is_legacy=False, active_tab="v4", **nav_kw),
        encoding="utf-8",
    )

    # Separated Legacy v3.2 / v3.1 / v3.0 / v2 / v1 Archive Leaderboards
    (docs_dir / "legacy-v3.2.html").write_text(
        render_leaderboard_html(legacy_v32, is_legacy=True, active_tab="v32_legacy", **nav_kw),
        encoding="utf-8",
    )
    (docs_dir / "legacy-v3.1.html").write_text(
        render_leaderboard_html(legacy_v31, is_legacy=True, active_tab="v31_legacy", **nav_kw),
        encoding="utf-8",
    )
    (docs_dir / "legacy-v3.html").write_text(
        render_leaderboard_html(legacy_v3, is_legacy=True, active_tab="v3_legacy", **nav_kw),
        encoding="utf-8",
    )
    (docs_dir / "legacy-v2.html").write_text(
        render_leaderboard_html(legacy_v2, is_legacy=True, active_tab="v2", **nav_kw),
        encoding="utf-8",
    )
    (docs_dir / "legacy-v1.html").write_text(
        render_leaderboard_html(legacy_v1, is_legacy=True, active_tab="v1", **nav_kw),
        encoding="utf-8",
    )

    # Backwards-compatible redirects: v5.html -> index.html (live v5.0), legacy-v4.0.html -> v4.html (live v4.0)
    v5_redirect = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta http-equiv='refresh' content='0; url=index.html'>"
        "<title>microBenchmark v5.0 Leaderboard</title></head>"
        "<body><p>Redirecting to <a href='index.html'>live v5.0 Leaderboard</a>…</p></body></html>\n"
    )
    (docs_dir / "v5.html").write_text(v5_redirect, encoding="utf-8")
    v4_redirect = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta http-equiv='refresh' content='0; url=v4.html'>"
        "<title>microBenchmark v4.0 Leaderboard</title></head>"
        "<body><p>Redirecting to <a href='v4.html'>live v4.0 Leaderboard</a>…</p></body></html>\n"
    )
    (docs_dir / "legacy-v4.0.html").write_text(v4_redirect, encoding="utf-8")

    # Keep docs/legacy.html as a backwards-compatible redirect to legacy-v3.2.html with links to all archives
    legacy_redirect = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<meta http-equiv='refresh' content='0; url=legacy-v3.2.html'>"
        "<title>microBenchmark — Legacy Archives</title>"
        "<style>body{margin:0;min-height:100vh;display:grid;place-items:center;"
        "background:#0d1117;color:#e6edf3;font-family:system-ui,-apple-system,sans-serif;padding:24px}"
        ".card{max-width:640px;background:#161b22;border:1px solid #30363d;border-radius:12px;padding:28px 32px;text-align:center}"
        "h1{margin:0 0 10px;font-size:20px}p{margin:0 0 18px;color:#8b949e;line-height:1.5}"
        ".btns{display:flex;gap:10px;justify-content:center;flex-wrap:wrap}"
        "a{display:inline-block;padding:9px 16px;border-radius:8px;background:#238636;color:#fff;text-decoration:none;font-weight:600;font-size:14px}"
        "a.sec{background:#21262d;border:1px solid #30363d}"
        "</style></head><body><div class='card'>"
        "<h1>Legacy Leaderboards Split by Version</h1>"
        "<p>Live benchmarks: <code>v5.0</code> (30 continuous-quality tasks, 3,000 pts) and <code>v4.0</code> (64 frontier tasks). Archived legacy snapshots: <code>v3.2</code>, <code>v3.1</code>, <code>v3.0</code>, <code>v2</code>, and <code>v1</code>.</p>"
        f"<div class='btns'><a href='index.html'>Live {CURRENT_SUITE_VERSION} ({len(v5_entries)})</a>"
        f"<a href='v4.html'>Live {LIVE_V4_VERSION} ({len(v4_entries)})</a>"
        f"<a class='sec' href='legacy-v3.2.html'>Legacy v3.2 ({len(legacy_v32)})</a>"
        f"<a class='sec' href='legacy-v3.1.html'>Legacy v3.1 ({len(legacy_v31)})</a>"
        f"<a class='sec' href='legacy-v3.html'>Legacy v3.0 ({len(legacy_v3)})</a>"
        f"<a class='sec' href='legacy-v2.html'>Legacy v2 ({len(legacy_v2)})</a>"
        f"<a class='sec' href='legacy-v1.html'>Legacy v1 ({len(legacy_v1)})</a></div>"
        "</div></body></html>\n"
    )
    (docs_dir / "legacy.html").write_text(legacy_redirect, encoding="utf-8")

    # Page 1: Latest featured run report (docs/report.html)
    featured_pool = v5_entries or v4_entries
    if featured_pool:
        top = max(
            featured_pool,
            key=lambda e: (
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
                "refusals": top["overall"].get("refusals"),
                "scoring_mode": top["overall"].get("scoring_mode"),
                "total_points": top["overall"].get("total_points"),
                "max_points": top["overall"].get("max_points"),
                "mean_points": top["overall"].get("mean_points"),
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
            "reasoning_effort": top.get("reasoning_effort"),
            "notes": top.get("notes"),
        }
        (docs_dir / "report.html").write_text(
            render_report_html(
                rep_data,
                model=top["model"],
                quantization=top["quantization"],
                leaderboard_href="index.html" if is_v5_entry(top) else "v4.html",
                meta=meta,
                config_info=top.get("_config_info"),
                config_text=top.get("_config_yaml"),
            ),
            encoding="utf-8",
        )
    else:
        empty_html = (
            "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<title>microBenchmark — Latest Report</title></head>"
            "<body><p>No submissions yet. See <a href='index.html'>v5.0 Leaderboard</a> or <a href='v4.html'>v4.0 Leaderboard</a>.</p></body></html>\n"
        )
        (docs_dir / "report.html").write_text(empty_html, encoding="utf-8")

    print(
        f"Built {docs_dir / 'index.html'} (live v5.0), {docs_dir / 'v4.html'} (live v4.0), "
        f"{docs_dir / 'legacy-v3.2.html'}, {docs_dir / 'legacy-v3.1.html'}, {docs_dir / 'legacy-v3.html'}, "
        f"{docs_dir / 'legacy-v2.html'}, {docs_dir / 'legacy-v1.html'}, {docs_dir / 'legacy.html'}, and {docs_dir / 'report.html'}"
    )


if __name__ == "__main__":
    main()
