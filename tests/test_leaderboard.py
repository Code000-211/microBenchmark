"""Tests for PR submission schema validation, Pareto leaderboard flags, and HTML output."""
from pathlib import Path
import unittest

from opencast_bench.leaderboard import (
    compute_pareto_flags,
    load_results,
    render_leaderboard_html,
    validate_submission,
)
from opencast_bench.metrics import token_efficiency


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

    def test_pareto_flags_per_suite(self):
        entries = [
            _sample("A", "BF16", "comprehensive", 80.0, 400.0),   # Pareto
            _sample("B", "IQ4R", "comprehensive", 75.0, 600.0),   # dominated by A
            _sample("C", "Q4", "comprehensive", 65.0, 150.0),     # Pareto (faster!)
            _sample("D", "FP8", "other-suite", 20.0, 2000.0),     # Pareto in its own suite
        ]
        self.assertEqual(compute_pareto_flags(entries), [True, False, True, True])

    def test_leaderboard_html_and_xss_escaping(self):
        evil = _sample(model="<script>alert(1)</script>", quant="IQ4R")
        html = render_leaderboard_html([evil, _sample("SafeModel", "BF16")])
        self.assertIn("<!DOCTYPE html>", html)
        self.assertIn("Best Benchmark Results", html)
        self.assertIn("IQ4R", html)
        self.assertIn("BF16", html)
        self.assertIn("Pareto Frontier", html)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html)
        self.assertNotIn("<script>alert(1)</script>", html)

    def test_repo_results_all_valid(self):
        results_dir = Path(__file__).resolve().parent.parent / "results"
        entries = load_results(results_dir)
        self.assertGreaterEqual(len(entries), 1)
        for e in entries:
            self.assertTrue(e["model"])
            self.assertTrue(e["quantization"])

    def test_round2_audit_regressions(self):
        from opencast_bench.html_report import DOMAIN_GROUPS, group_of, render_compare_html
        from opencast_bench.leaderboard import _multi_pareto_svg
        import subprocess
        import sys

        # 1. Per-suite Pareto polylines: 1 entry per suite must NOT connect across suites
        cross = [
            _sample("A", "BF16", "suite-a", 90.0, 200.0),
            _sample("B", "BF16", "suite-b", 60.0, 800.0),
        ]
        self.assertNotIn("<polyline", _multi_pareto_svg(cross, compute_pareto_flags(cross)))
        same = [
            _sample("A", "BF16", "suite-a", 90.0, 800.0),
            _sample("B", "Q4", "suite-a", 75.0, 200.0),
        ]
        self.assertIn("<polyline", _multi_pareto_svg(same, compute_pareto_flags(same)))

        # 2. Leaderboard JS reorders tbody rows & updates rank badges on sort
        html = render_leaderboard_html(same)
        self.assertIn("tbody.appendChild(tr)", html)
        self.assertIn("badge.textContent = String(rank)", html)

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
            [sys.executable, "-m", "opencast_bench", "run", "m.jsonl", "o.jsonl",
             "--label", "t", "--judge-url", "http://127.0.0.1:9999/v1"],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--judge-url and --judge-model", proc.stderr)


if __name__ == "__main__":
    unittest.main()
