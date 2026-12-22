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


if __name__ == "__main__":
    unittest.main()
