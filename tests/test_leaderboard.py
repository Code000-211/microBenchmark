"""Tests for PR submission schema validation, Pareto leaderboard flags, and HTML output."""
from pathlib import Path
import unittest

from microbenchmark.leaderboard import (
    AA_PROVIDER_COLORS,
    _AA_DOMAIN_DESCRIPTIONS,
    _aa_domain_label,
    _aa_domain_metadata,
    compute_pareto_flags,
    load_results,
    render_leaderboard_html,
    validate_submission,
)
from microbenchmark.metrics import token_efficiency


def _sample(model="Test-Model", quant="IQ4R", suite="comprehensive", score=70.0, tok=500.0):
    return {
        "schema_version": 1,
        "model": model,
        "quantization": quant,
        "suite": suite,
        "max_tokens": 32768,
        "label": "stock",
        "backend": "radiance",
        "hardware": "1x R9700",
        "date": "2026-12-23",
        "overall": {
            "n": 64,
            "accuracy": score / 100.0,
            "overall_score": score,
            "token_efficiency_score": token_efficiency(score, tok),
            "mean_completion_tokens": tok,
            "cutoffs": 0,
        },
    }


class TestLeaderboard(unittest.TestCase):
    def test_validate_accepts_valid_and_rejects_bad_submissions(self):
        validate_submission(_sample())
        bad_quant = _sample(quant="")
        with self.assertRaisesRegex(ValueError, "quantization"):
            validate_submission(bad_quant)
        bad_eff = _sample()
        bad_eff["overall"]["token_efficiency_score"] = 99.9
        with self.assertRaisesRegex(ValueError, "formula"):
            validate_submission(bad_eff)
        bad_date = _sample()
        bad_date["date"] = "not-a-date"
        with self.assertRaisesRegex(ValueError, "YYYY-MM-DD"):
            validate_submission(bad_date)
        # Uncapped runs (max_tokens: null) are valid and rendered as "no cap"
        uncapped = _sample()
        uncapped["max_tokens"] = None
        validate_submission(uncapped)
        html_unc = render_leaderboard_html([uncapped])
        self.assertIn("(no cap)", html_unc)
        bad_mt = _sample()
        bad_mt["max_tokens"] = 0
        with self.assertRaisesRegex(ValueError, "max_tokens"):
            validate_submission(bad_mt)

    def test_pareto_flags_per_suite(self):
        entries = [
            _sample("A", "BF16", "comprehensive", 80.0, 400.0),   # Pareto
            _sample("B", "IQ4R", "comprehensive", 75.0, 600.0),   # dominated by A
            _sample("C", "Q4", "comprehensive", 65.0, 150.0),     # Pareto (faster!)
            _sample("D", "FP8", "other-suite", 20.0, 2000.0),     # Pareto in its own suite
            dict(_sample("E", "IQ4R", "comprehensive", 70.0, 800.0), suite_version="v1-legacy"),  # Pareto in v1-legacy!
        ]
        self.assertEqual(compute_pareto_flags(entries), [True, False, True, True, True])

    def test_leaderboard_html_and_xss_escaping(self):
        evil = _sample(model="<script>alert(1)</script>", quant="IQ4R")
        html = render_leaderboard_html([evil, _sample("SafeModel", "BF16")])
        self.assertIn("<!DOCTYPE html>", html)
        self.assertIn("<title>microBenchmark Leaderboard</title>", html)
        self.assertIn("IQ4R", html)
        self.assertIn("BF16", html)
        self.assertIn("Pareto Frontier", html)
        self.assertNotIn("Submit Result (PR)", html)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html)
        self.assertNotIn("<script>alert(1)</script>", html)
        # Detail modal wiring + XSS-safe config text embedding
        evil_cfg = _sample("CfgModel", "IQ8R")
        evil_cfg["_config_yaml"] = "note: </script><script>alert(2)</script>"
        evil_cfg["categories"] = {"coding_exec": {"n": 10, "accuracy": 0.6, "cutoffs": 1}}
        evil_cfg["domains"] = {
            "py_algo": {"n": 2, "accuracy": 0.5, "cutoffs": 0},
            "</script><script>alert(3)</script>": {"n": 2, "accuracy": 0.5, "cutoffs": 0},
        }
        evil_cfg["overall"]["format_accuracy"] = 0.875
        html_det = render_leaderboard_html([evil_cfg])
        self.assertIn('id="lb-detail-backdrop"', html_det)
        self.assertIn('class="lb-row-click" data-idx="0"', html_det)
        self.assertIn('class="lb-click" data-idx="', html_det)
        self.assertIn('value="fmt:-1"', html_det)
        self.assertIn('data-fmt="0.875"', html_det)
        self.assertIn("87.50%", html_det)
        self.assertIn('"_config_text": "note: <\\/script><script>alert(2)<\\/script>"', html_det)
        self.assertNotIn("</script><script>alert(2)", html_det)
        self.assertNotIn("</script><script>alert(3)", html_det)

    def test_aa_benchmark_bars_view(self):
        entries = []
        for model, quant, score, accuracy in (
            ("Gemini Neon (High) (Antigravity)", "API", 80.0, 0.5),
            ("DeepSeek-V4.1-Flash (Thinking OFF)", "API", 70.0, 1.0),
            ("Qwen4-35B-A3B", "IQ4R", 60.0, 0.0),
        ):
            entry = _sample(model, quant, "extreme", score)
            entry["domains"] = {
                "aa_briefcase_audit": {"n": 2, "accuracy": accuracy, "cutoffs": 0},
                "fc_raft_consensus": {"n": 2, "accuracy": 1.0 - accuracy, "cutoffs": 0},
            }
            entries.append(entry)
        html = render_leaderboard_html(entries)
        self.assertIn('data-view="aa"', html)
        self.assertIn("Benchmark Bars", html)
        self.assertIn('<p class="aa-eval-sub">Best overall run per model by default</p>', html)
        self.assertNotIn("each chart sorted best to worst", html)
        self.assertIn("function renderAAView", html)
        self.assertIn("function renderAARunGroups", html)
        self.assertIn("data-aa-run=", html)
        self.assertIn("let aaSelectionMode = 'best'", html)
        self.assertIn("function aaBestRunIds", html)
        self.assertIn("if (aaSelectionMode === 'best') return aaBestRunIds(items);", html)
        self.assertIn("aaSelectionMode = 'custom'", html)
        self.assertIn("(b.value - a.value)", html)
        self.assertIn("const value = Math.max(0, Math.min(scaleMax, displayValue));", html)
        self.assertIn("const valueY = Math.max(14, y - 8);", html)
        self.assertIn("const minSlot = 26", html)
        self.assertIn("Math.max(480, rows.length * minSlot + left + right)", html)
        self.assertIn('transform="rotate(-60 ', html)
        self.assertNotIn('transform="rotate(-45 ', html)
        self.assertNotIn("valueTier", html)
        self.assertNotIn("const valueY = top - 8;", html)
        self.assertIn("AA-Briefcase", html)
        self.assertIn("No visible runs for this benchmark.", html)
        self.assertNotIn("__AA_PROVIDER_COLORS__", html)
        self.assertNotIn("__AA_DOMAIN_META__", html)
        self.assertEqual(AA_PROVIDER_COLORS, {
            "nemotron": "#76B900",
            "deepseek": "#2243E6",
            "mistral": "#F32E02",
            "qwen": "#FF7018",
            "gemini": "#34A853",
            "muse": "#0089F4",
            "hy": "#5CB9FF",
            "claude": "#CC785C",
            "openai": "#1F1F1F",
            "other": "#4B5563",
        })
        for color in AA_PROVIDER_COLORS.values():
            self.assertIn(color, html)
        self.assertEqual(_aa_domain_label("cal_aa_briefcase_audit"), "Cal · AA-Briefcase")

    def test_compact_toolbar_and_default_benchmark_bars_view(self):
        repo_url = "https://github.com/example/microBenchmark"
        html = render_leaderboard_html([_sample()], repo_url=repo_url)
        self.assertIn(f'<a class="brand" href="{repo_url}" aria-label="microBenchmark on GitHub">', html)
        self.assertIn('<span class="nav-label-full">Latest Report</span><span class="nav-label-short">Report</span>', html)
        self.assertIn('<span class="nav-label-full">Leaderboard</span><span class="nav-label-short">v5.0</span>', html)
        self.assertIn("let currentView = 'aa';", html)
        self.assertIn('<button type="button" class="view-btn active" data-view="aa" aria-pressed="true">Benchmark Bars</button>', html)
        self.assertIn('<button type="button" class="view-btn" data-view="table" aria-pressed="false">Table</button>', html)
        self.assertIn(".topnav {\n  position: static;", html)
        self.assertIn(".topnav::after { display: none; }", html)
        self.assertIn(".brand, .navlink, .theme-btn {", html)
        self.assertIn(".nav-dd:not([open]) > .nav-dd-menu { display: none; }", html)
        self.assertIn("position: fixed; top: 49px;", html)

    def test_hero_and_champion_spotlight_are_removed(self):
        html = render_leaderboard_html([_sample()])
        self.assertNotIn('<header class="hero">', html)
        self.assertNotIn('id="lb-champion"', html)
        self.assertNotIn("const champBox", html)
        self.assertNotIn("Best Benchmark Results", html)
        self.assertIn('<div class="grid" id="lb-kpi-grid">', html)
        self.assertIn("Pareto Frontier", html)
        self.assertIn("Leaderboard Rankings", html)

    def test_benchmark_bars_filters_use_closed_standalone_container(self):
        html = render_leaderboard_html([_sample()])
        self.assertIn('<div class="filters filters-standalone">', html)
        self.assertIn(".filters.filters-standalone {", html)
        self.assertIn("border-bottom: 1px solid var(--border); border-radius: 12px; margin-bottom: 14px;", html)
        self.assertIn("filterBar.classList.toggle('filters-standalone', currentView === 'aa')", html)

    def test_aa_eval_titles_open_accessible_summary_modal(self):
        entry = _sample()
        entry["domains"] = {
            "aa_briefcase_audit": {"n": 2, "accuracy": 0.5, "cutoffs": 0},
        }
        html = render_leaderboard_html([entry])
        for needle in (
            'class="aa-chart-title-btn" data-aa-bench=',
            'aria-haspopup="dialog" aria-controls="lb-detail-dialog"',
            "openAABenchmarkDetail(benchButton.dataset.aaBench, benchButton)",
            "function aaBenchmarkSummary(bench)",
            "function openAABenchmarkDetail(key, trigger)",
            "Overall score ÷ (1 + mean completion tokens / 1,024).",
            "Strictly passing tasks ÷ total tasks × 100.",
            "Chart metric",
            "Scoring &amp; interpretation",
            "detailReturnFocus",
            'id="lb-detail-dialog" role="dialog"',
        ):
            self.assertIn(needle, html)
        self.assertNotIn('<span class="pill">Evaluation summary</span>', html)
        meta = _aa_domain_metadata("aa_briefcase_audit")
        self.assertEqual(meta["label"], "AA-Briefcase")
        self.assertIn("36", meta["description"])
        cal_meta = _aa_domain_metadata("cal_aa_briefcase_audit")
        self.assertEqual(cal_meta["label"], "Cal · AA-Briefcase")
        self.assertIn("disjoint", cal_meta["description"])
        self.assertTrue(_aa_domain_metadata("future_eval")["description"])

    def test_aa_chart_expand_buttons_only_show_for_horizontal_overflow(self):
        entry = _sample()
        entry["domains"] = {
            "aa_briefcase_audit": {"n": 2, "accuracy": 0.5, "cutoffs": 0},
        }
        html = render_leaderboard_html([entry])
        for needle in (
            'class="aa-chart-expand" data-aa-expand=',
            'aria-label="Expand chart: ',
            'title="Expand chart" hidden>',
            ".aa-chart-expand[hidden] { display: none; }",
            ".aa-chart-card.aa-has-overflow .aa-chart-head",
            "function syncAAChartExpanders()",
            "const overflows = scroller.scrollWidth > scroller.clientWidth;",
            "button.hidden = !overflows;",
            "card.classList.toggle('aa-has-overflow', overflows);",
            "window.addEventListener('resize', syncAAChartExpanders);",
            "openAAChartDetail(expandButton)",
            "function openAAChartDetail(trigger)",
            "const clone = source.cloneNode(true);",
            "showDetail(trigger, 'chart');",
            ".lb-detail-dialog.lb-chart-dialog { width: min(1180px, 100%); }",
            "[paretoBox, chartBox, tbody, dynPanel, dBody]",
        ):
            self.assertIn(needle, html)
        self.assertNotIn('<span class="pill">Expanded chart</span>', html)

    def test_current_eval_families_have_specific_summary_descriptions(self):
        from microbenchmark.cases import BANK
        results_dir = Path(__file__).resolve().parent.parent / "results"
        keys = set(BANK["extreme"]) | set(BANK["v5"]) | {
            key
            for entry in load_results(results_dir)
            for key in (entry.get("domains") or {})
        }
        self.assertTrue(keys)
        missing = {
            key for key in keys
            if (key[4:] if key.startswith("cal_") else key) not in _AA_DOMAIN_DESCRIPTIONS
        }
        self.assertEqual(missing, set())
        self.assertIn("no B-tree", _AA_DOMAIN_DESCRIPTIONS["fc_mvcc_btree"])
        self.assertIn("PikeVM", _AA_DOMAIN_DESCRIPTIONS["rust_lifetimes_arena"])
        self.assertIn("4-file", _AA_DOMAIN_DESCRIPTIONS["tb_distributed_saga"])

    def test_aa_nemochonk_uses_mistral_color(self):
        html = render_leaderboard_html([_sample("NemoChonk-Flash-422B", "IQ3R")])
        mistral = "['mistral', 'Mistral', /mistral|mixtral|nemochonk/i]"
        nemotron = "['nemotron', 'Nemotron', /nemotron/i]"
        self.assertIn(mistral, html)
        self.assertIn(nemotron, html)
        self.assertLess(html.index(mistral), html.index(nemotron))
        self.assertNotIn("/nemotron|nemochonk/i", html)

    def test_aa_simd_speedup_chart_and_single_unit_labels(self):
        import json
        import re

        entries = [
            _sample("Gemini Neon (High)", "API", "extreme", 80.0),
            _sample("DeepSeek-V4.1-Flash", "IQ4R", "extreme", 70.0),
            _sample("Missing-Speedup", "BF16", "extreme", 60.0),
        ]
        entries[0]["overall"]["mean_kernel_speedup"] = 35.972
        entries[1]["overall"]["mean_kernel_speedup"] = 11.46
        html = render_leaderboard_html(entries)
        for needle in (
            "label: 'SIMD Kernel Speedup'",
            "if (hasKernelSpeedup) benchmarks.push({",
            "raw = (e.overall || {}).mean_kernel_speedup;",
            "const scaleMax = hasAbsoluteScale ? aaAbsoluteScaleMax(allItems || items, bench) : 100;",
            "const unit = bench.kind === 'kernel' ? '×' : (bench.kind === 'efficiency' ? ' pts' : '%');",
            "const displayValue = Number(aaFormatValue(row.value));",
            "aaFormatValue(row.value) + unit",
            "'<text class=\"aa-chart-unit\"",
            "return Number(value).toFixed(1);",
            "return String(Number(aaFormatValue(value)));",
            "const fractions = scaleMax % 2 === 0 ? [0, 0.25, 0.5, 0.75, 1] : [0, 0.5, 1];",
        ):
            self.assertIn(needle, html)
        self.assertNotIn("Math.round(row.value)", html)
        self.assertNotIn("row.value.toFixed(2) + '%'", html)
        self.assertNotIn("displayValue + '%'</text>", html)
        match = re.search(
            r'<script type="application/json" id="opencast-leaderboard-data">(.*?)</script>',
            html,
            re.DOTALL,
        )
        self.assertIsNotNone(match)
        payload = json.loads(match.group(1))
        self.assertEqual(payload[0]["overall"]["mean_kernel_speedup"], 35.972)
        self.assertNotIn("mean_kernel_speedup", payload[2]["overall"])

    def test_aa_token_efficiency_chart_and_contextual_sort(self):
        html = render_leaderboard_html([
            _sample("Efficient-Model", "API", "extreme", 80.0, 1024.0),
            _sample("Inefficient-Model", "IQ4R", "extreme", 80.0, 10240.0),
        ])
        for needle in (
            "key: '__token_efficiency__', kind: 'efficiency', group: 'Overall'",
            "label: 'Token Efficiency'",
            "raw = (e.overall || {}).token_efficiency_score;",
            "if (bench.kind === 'efficiency') return 'Score ÷ (1 + mean tokens / 1,024) · higher is better';",
            "const hasAbsoluteScale = bench.kind === 'kernel' || bench.kind === 'efficiency';",
            "const unitLabel = unit.trim();",
            "if (fSort) fSort.style.display = currentView === 'aa' ? 'none' : '';",
            '<select id="lb-sort">',
        ):
            self.assertIn(needle, html)
        self.assertLess(html.index("label: 'Token Efficiency'"), html.index("label: 'SIMD Kernel Speedup'"))

    def test_repo_results_all_valid(self):
        from microbenchmark.leaderboard import (
            is_v5_entry,
            load_legacy_results,
            load_legacy_v1_results,
            load_legacy_v2_results,
            load_legacy_v32_results,
            load_legacy_v31_results,
            load_legacy_v3_results,
        )
        results_dir = Path(__file__).resolve().parent.parent / "results"
        entries = load_results(results_dir)
        self.assertIsInstance(entries, list)
        for e in entries:
            self.assertTrue(e["model"])
            self.assertTrue(e["quantization"])
        v4_live = [e for e in entries if not is_v5_entry(e)]
        v5_live = [e for e in entries if is_v5_entry(e)]
        self.assertGreaterEqual(len(v4_live), 48)
        self.assertTrue(all(e.get("suite_version") == "v4.0" for e in v4_live))
        self.assertTrue(all(e.get("suite_version") == "v5.0" for e in v5_live))
        v32 = load_legacy_v32_results(results_dir)
        v31 = load_legacy_v31_results(results_dir)
        v3 = load_legacy_v3_results(results_dir)
        v2 = load_legacy_v2_results(results_dir)
        v1 = load_legacy_v1_results(results_dir)
        self.assertGreaterEqual(len(v32), 7)
        self.assertGreaterEqual(len(v31), 2)
        self.assertGreaterEqual(len(v2), 14)
        self.assertGreaterEqual(len(v1), 7)
        self.assertTrue(all(e.get("suite_version") == "v3.2-legacy" for e in v32))
        self.assertTrue(all(e.get("suite_version") == "v3.1-legacy" for e in v31))
        self.assertTrue(all(e.get("suite_version") == "v3-legacy" for e in v3))
        self.assertTrue(all(e.get("suite_version") == "v2-legacy" for e in v2))
        self.assertTrue(all(e.get("suite_version") == "v1-legacy" for e in v1))
        legacy = load_legacy_results(results_dir)
        self.assertEqual(len(legacy), len(v32) + len(v31) + len(v3) + len(v2) + len(v1))
        html_v2 = render_leaderboard_html(
            v2,
            is_legacy=True,
            active_tab="v2",
            legacy_v2_href="legacy-v2.html",
            legacy_v1_href="legacy-v1.html",
            current_count=len(entries),
            legacy_v2_count=len(v2),
            legacy_v1_count=len(v1),
        )
        html_v1 = render_leaderboard_html(
            v1,
            is_legacy=True,
            active_tab="v1",
            legacy_v2_href="legacy-v2.html",
            legacy_v1_href="legacy-v1.html",
            current_count=len(entries),
            legacy_v2_count=len(v2),
            legacy_v1_count=len(v1),
        )
        self.assertIn("<title>microBenchmark Legacy v2 Leaderboard</title>", html_v2)
        self.assertIn('<a class="nav-dd-item active" href="legacy-v2.html">', html_v2)
        self.assertIn("<title>microBenchmark Legacy v1 Leaderboard</title>", html_v1)
        self.assertIn('<a class="nav-dd-item active" href="legacy-v1.html">', html_v1)
        # OpenCAST badges, stock delta, and 5 interactive layout views on legacy-v2
        self.assertNotIn('id="lb-champion"', html_v2)
        self.assertIn("⚡ OpenCAST v2.3", html_v2)
        self.assertIn("+7.81 vs Stock", html_v2)
        self.assertIn('id="lb-oc-only"', html_v2)
        self.assertIn('id="lb-pareto-zoom"', html_v2)
        for view_name in ("table", "cards", "bars", "matrix", "aa"):
            self.assertIn(f'data-view="{view_name}"', html_v2)

    def test_round2_audit_regressions(self):
        from microbenchmark.html_report import DOMAIN_GROUPS, group_of, render_compare_html
        from microbenchmark.leaderboard import _multi_pareto_svg
        import subprocess
        import sys

        # 1. Per-suite Pareto step-frontier paths: each suite draws its own frontier path (even for 1 point)
        cross = [
            _sample("A", "BF16", "suite-a", 90.0, 200.0),
            _sample("B", "BF16", "suite-b", 60.0, 800.0),
        ]
        cross_svg = _multi_pareto_svg(cross, compute_pareto_flags(cross))
        self.assertIn("suite-a frontier", cross_svg)
        self.assertIn("suite-b frontier", cross_svg)
        self.assertNotIn('stroke-dasharray="5 4"', cross_svg)
        same = [
            _sample("A", "BF16", "suite-a", 90.0, 800.0),
            _sample("B", "Q4", "suite-a", 75.0, 200.0),
        ]
        same_svg = _multi_pareto_svg(same, compute_pareto_flags(same))
        self.assertIn("<path", same_svg)
        self.assertIn('stroke-dasharray="5 4"', same_svg)
        self.assertIn("Solid step line = Pareto frontier", same_svg)

        # Clustered points zoom tightly around the data range (not 0..100 / 0..3000)
        clustered = [
            _sample("M1", "W4A16", "extreme", 79.1, 2060.0),
            _sample("M2", "IQ4R", "extreme", 79.8, 2290.0),
            _sample("M3", "BF16", "extreme", 83.4, 2480.0),
        ]
        cl_svg = _multi_pareto_svg(clustered, compute_pareto_flags(clustered))
        self.assertIn(">2000</text>", cl_svg)
        self.assertIn(">2600</text>", cl_svg)
        self.assertIn(">75</text>", cl_svg)
        self.assertIn(">85</text>", cl_svg)
        self.assertNotIn(">0</text>", cl_svg)

        # 2. Leaderboard JS reorders tbody rows, updates rank badges, and re-renders Pareto on filter
        html = render_leaderboard_html(same)
        self.assertIn("tbody.appendChild(tr)", html)
        self.assertIn("badge.textContent = String(rank)", html)
        self.assertIn("id=\"lb-pareto-box\"", html)
        self.assertIn("renderPareto(filtered)", html)

        # 3. DOMAIN_GROUPS has zero duplicates and maps sycophancy -> Safety, instruction -> Tools & Agents
        seen = {}
        for lbl, members in DOMAIN_GROUPS:
            for m in members:
                self.assertNotIn(m, seen, f"{m} duplicated in {seen.get(m)} and {lbl}")
                seen[m] = lbl
        self.assertEqual(group_of("sycophancy"), "Safety")
        self.assertEqual(group_of("instruction"), "Tools & Agents")

        # 4. render_compare_html handles minimal compare dicts without KeyError
        hc = render_compare_html({
            "baseline": "base",
            "candidate": "cand",
            "all_items": {
                "n": 2, "baseline": 0.5, "candidate": 1.0, "delta": 0.5,
                "gains": 1, "losses": 0, "cutoff_delta": 0,
                "baseline_overall_score": 50.0, "candidate_overall_score": 100.0, "overall_score_delta": 50.0,
                "baseline_token_efficiency": 25.0, "candidate_token_efficiency": 50.0, "token_efficiency_delta": 25.0,
            },
            "matched_completed": None,
            "domains": {},
            "baseline_metrics": {"n": 2, "accuracy": 0.5, "overall_score": 50.0, "mean_completion_tokens": 1000.0, "token_efficiency_score": 25.0},
            "candidate_metrics": {"n": 2, "accuracy": 1.0, "overall_score": 100.0, "mean_completion_tokens": 1000.0, "token_efficiency_score": 50.0},
        })
        self.assertIn("base", hc)

        # 5. CLI rejects --judge-url without --judge-model
        proc = subprocess.run(
            [sys.executable, "-m", "microbenchmark", "run", "m.jsonl", "o.jsonl",
             "--label", "t", "--judge-url", "http://127.0.0.1:9999/v1"],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--judge-url and --judge-model", proc.stderr)

        # 6. `generate <output>` defaults to `v5` (30 tasks, 3,000 pts) while `v4` / `extreme` runs 64 tasks
        import json as _json
        import tempfile as _tf
        from microbenchmark.dataset import DEFAULT_SUITE, generate
        self.assertEqual(DEFAULT_SUITE, "v5")
        self.assertEqual(len(list(generate())), 30)
        self.assertEqual(len(list(generate("v4"))), 64)
        self.assertEqual(len(list(generate("extreme"))), 64)
        with _tf.TemporaryDirectory() as tmp:
            out_mf = str(Path(tmp) / "default.jsonl")
            gp = subprocess.run(
                [sys.executable, "-m", "microbenchmark", "generate", out_mf],
                cwd=Path(__file__).resolve().parent.parent,
                capture_output=True, text=True,
            )
            self.assertEqual(gp.returncode, 0, gp.stderr)
            meta_out = _json.loads(gp.stdout)
            self.assertEqual(meta_out["suite"], "v5")
            self.assertEqual(meta_out["tasks"], 30)

    def test_radiance_yaml_config_and_lossless_checks(self):
        import hashlib
        import json
        import tempfile
        from microbenchmark.leaderboard import analyze_radiance_config

        lossless_yaml = "model: demo\ndtype: bf16\nkv-cache-dtype: bf16\nstate-cache-dtype: f32\ntp-wire: exact\n"
        lossy_yaml = "model: demo\nkv_cache_dtype: fp8_e4m3\nfp8_gemm: true\n"
        unknown_yaml = "model: demo\nmax_batch_size: 16\n"
        radiance_real_lossy = (
            "models:\n"
            "  qwen4:\n"
            "    tp: 2\n"
            "    tp-wire: wht6\n"
            "    kv-cache-dtype: i6r\n"
            "    state-cache-dtype: f16\n"
            "    checkpoint-dtype: bf16\n"
            "    hyper-connection:\n"
            "      quant: e4m3\n"
            "    all-reduce:\n"
            "      wire: wht6\n"
            "    handoff-mixed-quant: true\n"
            "env:\n"
            "  RADIANCE_HC_QUANT_E4M3: 1\n"
            "  RADIANCE_HC_WRITE_READ: 0\n"
            "plugin-options:\n"
            "  exl3i: { int8-verify: \"on\" }\n"
        )
        r_info = analyze_radiance_config(radiance_real_lossy)
        self.assertEqual(r_info["status"], "lossy")
        joined = " | ".join(r_info["flags"])
        for needle in ("tp_wire: wht6", "kv_cache_dtype: i6r", "state_cache_dtype: f16",
                       "hyper_connection.quant: e4m3", "all_reduce.wire: wht6",
                       "handoff_mixed_quant: true", "radiance_hc_quant_e4m3: 1",
                       "exl3i.int8_verify: on"):
            self.assertIn(needle, joined)
        self.assertTrue(any("checkpoint_dtype: bf16" in n for n in r_info["notes"]))
        self.assertTrue(any("radiance_hc_write_read: 0" in n for n in r_info["notes"]))
        # Also verify i8 / i4r KV cache tokens are caught
        self.assertEqual(analyze_radiance_config("kv-cache-dtype: i8\n")["status"], "lossy")
        self.assertEqual(analyze_radiance_config("kv-cache-dtype: i4r\n")["status"], "lossy")
        # Lossless tp-wire: exact + bf16 kv + f32 state passes
        self.assertEqual(analyze_radiance_config(lossless_yaml)["status"], "lossless")

        self.assertEqual(analyze_radiance_config(lossless_yaml)["status"], "lossless")
        la = analyze_radiance_config(lossy_yaml)
        self.assertEqual(la["status"], "lossy")
        self.assertTrue(any("kv_cache_dtype" in f for f in la["flags"]))
        self.assertTrue(any("fp8_gemm" in f for f in la["flags"]))
        self.assertEqual(analyze_radiance_config(unknown_yaml)["status"], "unknown")

        # Inline valid + SHA-256 verification
        sub_ok = _sample()
        sub_ok["radiance_config"] = lossless_yaml
        sub_ok["radiance_config_sha256"] = hashlib.sha256(lossless_yaml.encode("utf-8")).hexdigest()
        sub_ok["lossless"] = True
        validate_submission(sub_ok)

        # Mismatched SHA-256 fails
        sub_bad_sha = dict(sub_ok, radiance_config_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "sha256"):
            validate_submission(sub_bad_sha)

        # Claiming lossless=true with lossy flags fails
        sub_lie = _sample()
        sub_lie["radiance_config"] = lossy_yaml
        sub_lie["lossless"] = True
        with self.assertRaisesRegex(ValueError, "lossy flags"):
            validate_submission(sub_lie)

        # Providing both inline & path fails
        sub_both = _sample()
        sub_both["radiance_config"] = lossless_yaml
        sub_both["radiance_config_path"] = "results/configs/a.yaml"
        with self.assertRaisesRegex(ValueError, "not both"):
            validate_submission(sub_both)

        # Path traversal rejected
        sub_trav = _sample()
        sub_trav["radiance_config_path"] = "results/../secret.yaml"
        with self.assertRaisesRegex(ValueError, "inside results/"):
            validate_submission(sub_trav)

        # File-based config loading + HTML rendering + XSS escaping
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            res_dir = root / "results"
            cfg_dir = res_dir / "configs"
            cfg_dir.mkdir(parents=True)
            cfg_text = "model: demo\ndtype: bf16\nkv_cache_dtype: bf16\n# <script>alert(1)</script>\n"
            (cfg_dir / "demo.yaml").write_text(cfg_text, encoding="utf-8")
            rec = _sample("Demo", "BF16")
            rec["radiance_config_path"] = "results/configs/demo.yaml"
            rec["radiance_config_sha256"] = hashlib.sha256(cfg_text.encode("utf-8")).hexdigest()
            (res_dir / "demo.json").write_text(json.dumps(rec), encoding="utf-8")
            entries = load_results(res_dir)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["_config_info"]["status"], "lossless")
            html = render_leaderboard_html(entries)
            self.assertIn("LOSSLESS", html)
            self.assertIn("Engine Configs (YAML / TOML / ENV)", html)
            self.assertIn("lb-config", html)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html)
            self.assertNotIn("<script>alert(1)</script>", html)

    def test_saber_toml_and_auto_detect_model_quant(self):
        import hashlib
        import json
        import tempfile
        from microbenchmark.leaderboard import analyze_engine_config

        # Real-style Saber TOML manifest with saber_ar_wht and NO exact override -> lossy
        saber_lossy_toml = (
            '[model]\n'
            'path = "/mnt/nvme/models/Qwen3.8-27B-NVFP4"\n'
            'tier_id = "tier:qwen38-27b-nvfp4-mxfp4-dflash2-v22.3"\n'
            'engine_args = ["--kv-dtype=i8", "--fn-hc-backend=i8"]\n'
            '[device]\n'
            'target_gfx = "gfx1201"\n'
            'power_cap_w = 210\n'
            'tp = 2\n'
            '[[plugins]]\n'
            'name = "saber_ar_exact"\n'
            '[[plugins]]\n'
            'name = "saber_ar_wht"\n'
            '[env]\n'
            'SABER_P2P_MODE = "band"\n'
            'SABER_ATTN_FP8 = 1\n'
            'SABER_QW4_BF16_DU = 1\n'
        )
        s_info = analyze_engine_config(saber_lossy_toml, filename="qwen38.toml")
        self.assertEqual(s_info["engine"], "saber")
        self.assertEqual(s_info["status"], "lossy")
        self.assertEqual(s_info["inferred_quantization"], "NVFP4→MXFP4")
        self.assertIn("Qwen3.8-27B", s_info["inferred_model"])
        joined = " | ".join(s_info["flags"])
        for needle in ("saber_p2p_mode: band", "saber_attn_fp8: 1", "--kv-dtype: i8", "--fn-hc-backend: i8", "saber_ar_wht"):
            self.assertIn(needle, joined)
        # SABER_QW4_BF16_DU is byte-identical fusion, NOT lossy
        self.assertFalse(any("bf16_du" in f for f in s_info["flags"]))
        self.assertTrue(any("bf16_du" in n for n in s_info["notes"]))

        # Saber TOML with exact/sdma override and no lossy flags -> lossless
        saber_exact_toml = (
            '[model]\n'
            'path = "/models/Qwen3.8-27B-BF16"\n'
            'engine_args = ["--fn-ar-exact", "--fn-hc-backend=bf16"]\n'
            '[[plugins]]\n'
            'name = "saber_ar_exact"\n'
            '[[plugins]]\n'
            'name = "saber_ar_wht"\n'
            '[env]\n'
            'SABER_P2P_MODE = "sdma"\n'
        )
        se_info = analyze_engine_config(saber_exact_toml, filename="exact.toml")
        self.assertEqual(se_info["engine"], "saber")
        self.assertEqual(se_info["status"], "lossless")
        self.assertEqual(se_info["inferred_quantization"], "BF16")
        self.assertEqual(se_info["inferred_model"], "Qwen3.8-27B")

        # Radiance YAML auto-detection for model + quant (omitted in JSON!)
        rad_yaml = "models:\n  qwen4:\n    model: /models/qwen4-35b-a3b-iq4r-v4-df2.rad\n    kv-cache-dtype: bf16\n    tp-wire: exact\n"
        r_info = analyze_engine_config(rad_yaml, filename="qwen4.yaml")
        self.assertEqual(r_info["engine"], "radiance")
        self.assertEqual(r_info["status"], "lossless")
        self.assertEqual(r_info["inferred_quantization"], "IQ4R-V4")
        self.assertEqual(r_info["inferred_model"], "qwen4-35b-a3b")

        # Omit model & quantization in submission JSON -> auto-filled from .toml config!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            res_dir = root / "results"
            cfg_dir = res_dir / "configs"
            cfg_dir.mkdir(parents=True)
            (cfg_dir / "exact.toml").write_text(saber_exact_toml, encoding="utf-8")
            rec = _sample()
            del rec["model"]
            del rec["quantization"]
            rec["backend"] = "saber"
            rec["config_path"] = "results/configs/exact.toml"
            rec["config_sha256"] = hashlib.sha256(saber_exact_toml.encode("utf-8")).hexdigest()
            (res_dir / "saber.json").write_text(json.dumps(rec), encoding="utf-8")
            entries = load_results(res_dir)
            self.assertEqual(entries[0]["model"], "Qwen3.8-27B")
            self.assertEqual(entries[0]["quantization"], "BF16")
            html = render_leaderboard_html(entries)
            self.assertIn("[saber]", html)
            self.assertIn("Auto-detected: model=Qwen3.8-27B, quant=BF16", html)

        # Quant mismatch between JSON and config surfaces as transparent note
        sub_mm = _sample(quant="BF16")
        sub_mm["config"] = rad_yaml
        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp) / "results"
            res_dir.mkdir()
            (res_dir / "mm.json").write_text(json.dumps(sub_mm), encoding="utf-8")
            entries = load_results(res_dir)
            self.assertTrue(any("quant mismatch" in n for n in entries[0]["_config_info"]["notes"]))

    def test_xenithium_env_and_auto_detect(self):
        import hashlib
        import json
        import tempfile
        from microbenchmark.leaderboard import analyze_engine_config

        xen_lossy_env = (
            "# Preset-style Xenithium .env\n"
            "export XEN_MODEL=\"~/models/Qwen4-35B-A3B-Abliterated-W4A16-AutoRound\" # comment\n"
            "XEN_SERVED_NAME=qwen4-35b-a3b\n"
            "XEN_KV=int8-v4\n"
            "XEN_WIRE=bf16\n"
            "XEN_GDN_W4=int8\n"
            "XEN_PREFILL_MOE=w4a8\n"
            "XEN_PREFILL_DENSE=w8a8-row\n"
            "XEN_QSA_PREFILL=xmx\n"
            "XEN_DRAFTER_INT4=1\n"
            "XEN_PREFILL_SELECT=256\n"
            "XEN_YARN_TIERS=on\n"
        )
        x_info = analyze_engine_config(xen_lossy_env, filename="qwen4.env")
        self.assertEqual(x_info["engine"], "xenithium")
        self.assertEqual(x_info["status"], "lossy")
        self.assertEqual(x_info["inferred_model"], "Qwen4-35B-A3B-Abliterated")
        self.assertEqual(x_info["inferred_quantization"], "W4A16")
        joined = " | ".join(x_info["flags"])
        for needle in (
            "xen_kv: int8-v4",
            "xen_prefill_moe: w4a8",
            "xen_prefill_dense: w8a8-row",
            "xen_qsa_prefill: xmx",
            "xen_prefill_select: 256",
        ):
            self.assertIn(needle, joined)
        # XEN_DRAFTER_INT4 is output-identical speculative drafter, NOT lossy
        self.assertFalse(any("drafter_int4" in f for f in x_info["flags"]))
        self.assertTrue(any("drafter_int4" in n for n in x_info["notes"]))
        # XEN_GDN_W4=int8 is baseline default on qwen38, noted not flagged
        self.assertFalse(any("gdn_w4" in f for f in x_info["flags"]))
        self.assertTrue(any("gdn_w4" in n for n in x_info["notes"]))
        # XEN_GDN_W4=int4 and XEN_LM_HEAD=int4 and XEN_WIRE=int8 ARE flagged
        xen_more = analyze_engine_config(
            "XEN_GDN_W4=int4\nXEN_LM_HEAD=int4\nXEN_WIRE=int8\nXEN_DECODE_W4=a8\n"
            "XEN_PREFILL_W4=a8\nXEN_DECODE_ATTN=int8-fast\nXEN_TRAINED_QSA_DELTA_DIR=~/bank\n"
        )
        self.assertEqual(xen_more["engine"], "xenithium")
        self.assertEqual(xen_more["status"], "lossy")
        m_joined = " | ".join(xen_more["flags"])
        for needle in ("xen_gdn_w4: int4", "xen_lm_head: int4", "xen_wire: int8",
                       "xen_decode_w4: a8", "xen_prefill_w4: a8",
                       "xen_decode_attn: int8-fast", "xen_trained_qsa_delta_dir"):
            self.assertIn(needle, m_joined)

        # Lossless Xenithium .env (explicit full-precision / exact modes)
        xen_exact_env = (
            "XEN_MODEL=~/models/Qwen4-35B-A3B-BF16\n"
            "XEN_SERVED_NAME=xenithium\n"
            "XEN_KV=bf16\n"
            "XEN_WIRE=fp32\n"
            "XEN_PREFILL_WIRE=fp32\n"
            "XEN_PREFILL_DENSE=w8a16\n"
            "XEN_PREFILL_MOE=w4a16\n"
            "XEN_DECODE_MOE=w4a16\n"
            "XEN_DECODE_W4=exact\n"
            "XEN_PREFILL_W4=exact\n"
            "XEN_DECODE_ATTN=exact\n"
            "XEN_PREFILL_ATTN=exact\n"
            "XEN_QSA_PREFILL=simd\n"
            "XEN_LM_HEAD=int4-rescore\n"
            "XEN_ATTN_SELECT=0\n"
            "XEN_PREFILL_SELECT=0\n"
        )
        xe_info = analyze_engine_config(xen_exact_env, filename="exact.env")
        self.assertEqual(xe_info["engine"], "xenithium")
        self.assertEqual(xe_info["status"], "lossless")
        self.assertEqual(xe_info["flags"], [])
        self.assertEqual(xe_info["inferred_model"], "Qwen4-35B-A3B")
        self.assertEqual(xe_info["inferred_quantization"], "BF16")
        self.assertTrue(any("xen_lm_head: int4-rescore" in n for n in xe_info["notes"]))

        # File-based .env loading with omitted model & quantization -> auto-filled & [xenithium] tag in HTML
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            res_dir = root / "results"
            cfg_dir = res_dir / "configs"
            cfg_dir.mkdir(parents=True)
            (cfg_dir / "qwen4.env").write_text(xen_lossy_env, encoding="utf-8")
            rec = _sample()
            del rec["model"]
            del rec["quantization"]
            rec["backend"] = "xenithium"
            rec["config_path"] = "results/configs/qwen4.env"
            rec["config_sha256"] = hashlib.sha256(xen_lossy_env.encode("utf-8")).hexdigest()
            rec["lossless"] = False
            (res_dir / "xen.json").write_text(json.dumps(rec), encoding="utf-8")
            entries = load_results(res_dir)
            self.assertEqual(entries[0]["model"], "Qwen4-35B-A3B-Abliterated")
            self.assertEqual(entries[0]["quantization"], "W4A16")
            self.assertEqual(entries[0]["_config_info"]["engine"], "xenithium")
            self.assertEqual(entries[0]["_config_info"]["status"], "lossy")
            html = render_leaderboard_html(entries)
            self.assertIn("[xenithium]", html)
            self.assertIn("Auto-detected: model=Qwen4-35B-A3B-Abliterated, quant=W4A16", html)
            self.assertIn("Engine Configs (YAML / TOML / ENV)", html)

            # Claiming lossless=true with lossy .env fails validation
            bad = dict(rec, lossless=True)
            with self.assertRaisesRegex(ValueError, "xenithium config has lossy flags"):
                validate_submission(bad, base_dir=root)

            # Individual HTML report also shows run details, engine tag, flags, notes, and XSS-escaped config
            from microbenchmark.html_report import render_report_html
            rep_html = render_report_html(
                {
                    "config": {"label": "preset-tp2", "model": entries[0]["model"],
                               "seeds": [42, 43, 44, 45, 46], "temperature": 0.0,
                               "no_cap": True, "allow_exec": True},
                    "overall": {
                        "n": 42, "accuracy": 0.79, "domain_macro": 0.79,
                        "overall_score": 79.0, "token_efficiency_score": 26.2,
                        "mean_completion_tokens": 2060.0, "completion_tokens": 86520,
                        "cutoffs": 0, "completed_n": 42, "completed_accuracy": 0.79,
                    },
                    "domains": {"tsptw": {"n": 2, "accuracy": 0.5, "cutoffs": 0}},
                },
                model=entries[0]["model"],
                quantization=entries[0]["quantization"],
                meta={"backend": "xenithium", "hardware": "2x Arc Pro B70",
                      "suite": "extreme", "date": "2026-12-23", "notes": "5x run test"},
                config_info=entries[0]["_config_info"],
                config_text=entries[0]["_config_yaml"] + "\n# <script>x</script>\n",
            )
            self.assertIn("Run Details &amp; Engine Config", rep_html)
            self.assertIn("[xenithium]", rep_html)
            self.assertIn("LOSSY", rep_html)
            self.assertIn("xen_kv: int8-v4", rep_html)
            self.assertIn("no cap (max_tokens omitted)", rep_html)
            self.assertIn("5× [42, 43, 44, 45, 46]", rep_html)
            self.assertIn("2x Arc Pro B70", rep_html)
            self.assertIn("&lt;script&gt;x&lt;/script&gt;", rep_html)
            self.assertNotIn("<script>x</script>", rep_html)

    def test_build_submission_and_report_pr_modal(self):
        import json
        import subprocess
        import sys
        import tempfile
        from microbenchmark.html_report import render_report_html
        from microbenchmark.leaderboard import build_submission, submission_filename
        from microbenchmark.metrics import digest

        rep = {
            "config": {"label": "stock run", "model": "Muse-30B", "max_tokens": 32768},
            "overall": {
                "n": 4, "accuracy": 0.75, "domain_macro": 0.75,
                "overall_score": 75.0, "token_efficiency_score": 50.0,
                "mean_completion_tokens": 512.0, "completion_tokens": 2048,
                "cutoffs": 0, "completed_n": 4, "completed_accuracy": 0.75,
            },
            "categories": {"coding_exec": {"n": 2, "accuracy": 1.0, "cutoffs": 0, "content_accuracy": 1.0}},
            "domains": {"tsptw": {"n": 2, "accuracy": 0.5, "cutoffs": 0}},
        }
        rad_yaml = "model: /models/Muse-30B-IQ4R\nkv-cache-dtype: f16\ntp-wire: exact\n"
        sub = build_submission(
            rep,
            suite="extreme",
            hardware="2x R9700 32GB",
            submitter="Code000-211",
            notes="test </script><script>bad()</script>",
            run_date="2026-12-23",
            config_text=rad_yaml,
            config_filename="muse.yaml",
            lossless=True,
        )
        validate_submission(sub)
        self.assertEqual(sub["quantization"], "IQ4R")
        self.assertEqual(sub["backend"], "radiance")
        self.assertIn("config_sha256", sub)
        self.assertEqual(
            submission_filename(sub),
            "code000-211__muse-30b__iq4r__extreme__stock-run__2026-12-23.json",
        )

        # Reject missing required metadata and inconsistent lossless claim
        with self.assertRaisesRegex(ValueError, "hardware"):
            build_submission(rep, suite="extreme", quantization="BF16", backend="vllm", run_date="2026-12-23")
        with self.assertRaisesRegex(ValueError, "lossy"):
            build_submission(
                rep, suite="extreme", quantization="IQ4R", backend="radiance", hardware="1x R9700",
                run_date="2026-12-23", config_text="kv-cache-dtype: i8\n", config_filename="lossy.yaml",
                lossless=True,
            )

        # HTML report includes interactive PR modal, action buttons, and escaped JSON payload
        html = render_report_html(
            rep,
            model="Muse-30B",
            quantization="IQ4R",
            meta={"suite": "extreme", "backend": "radiance", "hardware": "2x R9700",
                  "submitter": "alice", "notes": "safe </script><script>evil()</script>",
                  "date": "2026-12-23"},
            config_info={"has_config": True, "engine": "radiance", "status": "lossless",
                         "sha256": sub["config_sha256"], "lines": 3, "flags": [], "notes": []},
            config_text=rad_yaml,
        )
        for token in (
            'id="oc-pr-btn"', "Submit Result (PR)", 'id="oc-pr-backdrop"',
            'id="oc-pr-github"', 'id="oc-pr-download"', 'id="oc-pr-copy"',
            'id="oc-pr-include-cfg"', 'id="opencast-pr-prefill"',
            "/new/main/results?filename=",
        ):
            self.assertIn(token, html)
        self.assertNotIn("<script>evil()</script>", html)
        self.assertIn(r"<\/script><script>evil()<\/script>", html)

        # End-to-end CLI `report --submission-out --html-out --config`
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            run_path = td / "run.jsonl"
            cfg_path = td / "muse.yaml"
            sub_out = td / "sub.json"
            html_out = td / "rep.html"
            cfg_path.write_text(rad_yaml, encoding="utf-8")
            cfg = {"manifest": "m1", "seeds": [42], "temperature": 1.0, "max_tokens": 32768,
                   "extra": {}, "model": "Muse-30B", "label": "cli-test", "total": 1, "version": 1}
            row = {
                "run_id": digest(cfg), "config": cfg, "id": "t1", "pair": "p1",
                "variant": 0, "family": "f1", "domain": "tsptw", "route": "eval",
                "split": "extreme", "kind": "exact", "category": "coding_exec",
                "sample_seed": 42, "turns": 1, "cutoff": False, "error": None,
                "ok": True, "content_ok": True, "format_ok": True,
                "wall_s": 1.2,
                "steps": [{"ok": True, "format_ok": True, "content_ok": True,
                           "finish": "stop", "usage": {"completion_tokens": 512}}],
            }
            run_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-m", "microbenchmark", "report", str(run_path),
                 "--submission-out", str(sub_out), "--html-out", str(html_out),
                 "--config", str(cfg_path), "--suite", "extreme",
                 "--hardware", "2x R9700", "--submitter", "tester", "--date", "2026-12-23"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            written = json.loads(sub_out.read_text(encoding="utf-8"))
            validate_submission(written)
            self.assertEqual(written["quantization"], "IQ4R")
            self.assertEqual(written["backend"], "radiance")
            self.assertEqual(written["config_sha256"], sub["config_sha256"])
            self.assertIn('id="oc-pr-btn"', html_out.read_text(encoding="utf-8"))

    def test_opencast_metas_isolated_by_suite_version(self):
        from microbenchmark.leaderboard import _compute_opencast_metas

        stock_v3 = _sample(model="Demo-95B", quant="KTQ-m382", score=76.0, tok=2000.0)
        stock_v3["suite_version"] = "v3"
        oc_v32 = _sample(model="Demo-95B", quant="KTQ-m382 OpenCAST v2.3", score=84.0, tok=1600.0)
        oc_v32["suite_version"] = "v3.2"
        # Cross-version: must NOT compute a delta between v3 stock and v3.2 OpenCAST
        metas_cross = _compute_opencast_metas([oc_v32, stock_v3])
        self.assertIsNone(metas_cross[0]["score_delta"])
        # Same-version: MUST compute exact delta (+8.0, -20.0% tokens)
        stock_v32 = dict(stock_v3, suite_version="v3.2")
        metas_same = _compute_opencast_metas([oc_v32, stock_v32])
        self.assertEqual(metas_same[0]["score_delta"], 8.0)
        self.assertEqual(metas_same[0]["tok_pct"], -20.0)

    def test_legacy_v3_archive_loads_and_renders(self):
        from microbenchmark.leaderboard import load_legacy_v31_results, load_legacy_v3_results, render_leaderboard_html

        root = Path(__file__).resolve().parent.parent / "results"
        v31 = load_legacy_v31_results(root)
        v3 = load_legacy_v3_results(root)
        self.assertGreaterEqual(len(v31), 2)
        nav = dict(
            legacy_v31_href="legacy-v3.1.html",
            legacy_v3_href="legacy-v3.html",
            legacy_v2_href="legacy-v2.html",
            legacy_v1_href="legacy-v1.html",
            current_count=0,
            legacy_v31_count=len(v31),
            legacy_v3_count=len(v3),
            legacy_v2_count=14,
            legacy_v1_count=7,
        )
        html_v31 = render_leaderboard_html(v31, is_legacy=True, active_tab="v31_legacy", **nav)
        self.assertIn("<title>microBenchmark Legacy v3.1 Leaderboard</title>", html_v31)
        self.assertIn(f"Legacy v3.1 ({len(v31)})", html_v31)
        self.assertIn(f"Legacy v3.0 ({len(v3)})", html_v31)
        self.assertIn("NemoChonk-Nano-95B", html_v31)
        html_v30 = render_leaderboard_html(v3, is_legacy=True, active_tab="v3_legacy", **nav)
        self.assertIn("<title>microBenchmark Legacy v3.0 Leaderboard</title>", html_v30)

    def test_v5_points_hero_dual_bar_chart(self):
        entry = _sample("Gemini Helium (Medium)", "API", "extreme", 66.98, 31997.0)
        entry["overall"]["scoring_mode"] = "points"
        entry["overall"]["total_points"] = 1339.7
        entry["overall"]["max_points"] = 2000
        entry["overall"]["mean_points"] = 66.98
        entry["categories"] = {
            "llm_kernels": {"n": 4, "accuracy": 0.777, "total_points": 310.9, "max_points": 400, "mean_points": 77.7, "cutoffs": 0},
        }
        html = render_leaderboard_html([entry])
        self.assertIn("Total Points &amp; Token Efficiency", html)
        self.assertIn('data-hero-sort="points"', html)
        self.assertIn('data-hero-sort="efficiency"', html)
        self.assertIn("function renderPointsHero", html)
        self.assertIn("v5-hatch-", html)
        self.assertNotIn("Pareto Frontier · Score vs. Mean Tokens", html)

    def test_reasoning_effort_and_sampling_auto_detection_and_rendering(self):
        from microbenchmark.leaderboard import (
            analyze_engine_config,
            build_submission,
            infer_reasoning_effort,
            normalize_reasoning_effort,
        )

        self.assertEqual(normalize_reasoning_effort("MAX"), "max")
        self.assertEqual(normalize_reasoning_effort("Thinking OFF"), "off")
        self.assertEqual(normalize_reasoning_effort(False), "off")
        self.assertEqual(normalize_reasoning_effort("extra-high"), "xhigh")

        # Must not false-match max-model-len in labels
        self.assertIsNone(infer_reasoning_effort(label="ds41-max-model-len-256k"))
        self.assertEqual(infer_reasoning_effort(extra={"reasoning_effort": "max"}), "max")
        self.assertEqual(infer_reasoning_effort(extra={"chat_template_kwargs": {"enable_thinking": False}}), "off")
        self.assertEqual(infer_reasoning_effort(notes="temp 1.0, reasoning_effort=high, --no-cap"), "high")

        yaml_cfg = (
            "models:\n"
            "  demo:\n"
            "    model: /models/ds41.rad\n"
            "    tp-wire: exact\n"
            "    kv-cache-dtype: bf16\n"
            "    reasoning-effort: high\n"
            "    temp: 1.0\n"
            "    top-p: 0.95\n"
            "    top-k: 20\n"
        )
        ci = analyze_engine_config(yaml_cfg, filename="demo.yaml")
        self.assertEqual(ci["inferred_reasoning_effort"], "high")
        self.assertEqual(ci["sampling"], {"temperature": 1.0, "top_p": 0.95, "top_k": 20})

        rep = {
            "config": {"label": "cloud-max", "model": "DeepSeek-V4.1", "temperature": 1.0, "extra": {"reasoning_effort": "max", "top_p": 0.95}},
            "overall": {"n": 30, "accuracy": 0.8, "overall_score": 50.0, "mean_completion_tokens": 10240.0, "token_efficiency_score": 4.55, "cutoffs": 0, "scoring_mode": "points", "max_points": 3000, "total_points": 1500.0, "mean_points": 50.0},
        }
        sub = build_submission(rep, model="DeepSeek-V4.1", quantization="API", suite="v5", backend="ollama", hardware="Cloud", run_date="2026-12-31")
        self.assertEqual(sub["reasoning_effort"], "max")
        self.assertEqual(sub["sampling"], {"temperature": 1.0, "top_p": 0.95})

        bad = dict(sub, reasoning_effort="")
        with self.assertRaises(ValueError):
            validate_submission(bad)

        html = render_leaderboard_html([sub])
        self.assertIn("Think: Max", html)
        self.assertIn('"_effort": "max"', html)
        self.assertIn("<strong>Thinking:</strong>", html)
        self.assertIn("<strong>Sampling:</strong>", html)

    def test_token_cap_badges_and_filter_rendering(self):
        uncapped = _sample("Uncapped-Model", "KTQ-m382", "v5", 50.0, 20000.0)
        uncapped["max_tokens"] = None
        uncapped["overall"]["scoring_mode"] = "points"
        uncapped["overall"]["total_points"] = 1500.0
        uncapped["overall"]["max_points"] = 3000
        tight_cap = _sample("Tight-Cap-Model", "KTQ-m545", "v5", 30.0, 15000.0)
        tight_cap["max_tokens"] = 32768
        tight_cap["overall"]["cutoffs"] = 4
        tight_cap["overall"]["scoring_mode"] = "points"
        tight_cap["overall"]["total_points"] = 900.0
        tight_cap["overall"]["max_points"] = 3000
        default_cap = _sample("Default-Cap-Model", "API", "v5", 60.0, 25000.0)
        default_cap["max_tokens"] = 131072
        default_cap["overall"]["scoring_mode"] = "points"
        default_cap["overall"]["total_points"] = 1800.0
        default_cap["overall"]["max_points"] = 3000

        html = render_leaderboard_html([uncapped, tight_cap, default_cap])
        self.assertIn('id="lb-cap"', html)
        self.assertIn('<span class="cap-pill cap-warn"', html)
        self.assertIn(">Cap: 32k</span>", html)
        self.assertIn('<span class="cap-pill"', html)
        self.assertIn(">Cap: 128k</span>", html)
        self.assertIn("Token cap active", html)
        self.assertIn("<strong>Token Cap:</strong>", html)


if __name__ == "__main__":
    unittest.main()
