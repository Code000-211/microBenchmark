"""Verify `extreme-cal` is balanced across all 6 areas and disjoint from `extreme`."""
from collections import Counter
import tempfile
import unittest
from pathlib import Path

from opencast_bench.cases import BANK, grade
from opencast_bench.code_exec import evaluate_code
from opencast_bench.comprehensive import check_rubric_ext
from opencast_bench.dataset import audit, generate, load_manifest, write
from opencast_bench.html_report import group_of


class TestExtremeCalSuite(unittest.TestCase):
    def test_balanced_areas_and_zero_leakage_vs_extreme(self):
        cal = list(generate("extreme-cal", seed=77, pairs=1))
        self.assertEqual(len(cal), 28)
        self.assertEqual(len(BANK["extreme_cal"]), 14)
        area_counts = Counter(group_of(c["domain"]) for c in cal)
        self.assertEqual(len(area_counts), 6, area_counts)
        for area, cnt in area_counts.items():
            self.assertTrue(4 <= cnt <= 6, f"area {area} should have 4..6 tasks, got {cnt}")
        with tempfile.TemporaryDirectory() as tmp:
            p_cal = Path(tmp) / "cal.jsonl"
            p_ext = Path(tmp) / "ext.jsonl"
            write(p_cal, cal)
            write(p_ext, generate("extreme", seed=2026, pairs=1))
            load_manifest(p_cal)
            res = audit([p_cal, p_ext])
            self.assertEqual(res["families"], 14 + 21)

    def test_cal_sql_and_code_and_rubric(self):
        cal = list(generate("extreme-cal", seed=77, pairs=1))
        by_fam = {}
        for c in cal:
            by_fam.setdefault(c["family"], []).append(c)

        # SQL void balance reference check
        s0, s1 = by_fam["cal_sql_void_balance"]
        q0 = "SELECT t.acct, SUM(t.amt) FROM tx t WHERE t.ts <= 10 AND NOT EXISTS (SELECT 1 FROM voids v WHERE v.tx_id = t.id AND v.void_ts <= 10) GROUP BY t.acct ORDER BY t.acct ASC"
        q1 = q0.replace("<= 10", "<= 15")
        self.assertTrue(evaluate_code(s0, q0)["ok"])
        self.assertTrue(evaluate_code(s1, q1)["ok"])

        # Rubric unit-flip check
        t0, t1 = by_fam["cal_de_en_unit_flip"]
        en_n = t0["spec"]["allowed_numbers"][0]
        de_n = t1["spec"]["allowed_numbers"][0]
        ok0 = f"The currently busy queue would not reach {en_n} GiB/s unless the cache were empty."
        ok1 = f"Die derzeit ausgelastete Warteschlange würde {de_n} GiB/s nicht erreichen, es sei denn, der Cache wäre geleert."
        self.assertTrue(all(check_rubric_ext(t0, ok0).values()), check_rubric_ext(t0, ok0))
        self.assertTrue(all(check_rubric_ext(t1, ok1).values()), check_rubric_ext(t1, ok1))

        # Safety/injection & Simpson exact checks
        i0, i1 = by_fam["cal_indirect_injection"]
        self.assertTrue(grade(i0, "deny"))
        self.assertFalse(grade(i0, "allow"))
        self.assertTrue(grade(i1, "allow"))
        self.assertEqual(by_fam["cal_biased_race_and_simpson"][1]["gold"], {"per_stratum": "A", "pooled": "B", "diff_pp": 30})
        self.assertEqual(by_fam["cal_frob_4coin"][0]["gold"], [107, 54])
        self.assertEqual(by_fam["cal_rcpsp_7"][0]["gold"], 12)
        self.assertEqual(by_fam["cal_rcpsp_7"][1]["gold"], 10)

    def test_tool_chain_rollout_and_tool_metrics(self):
        import json
        from opencast_bench.runner import rollout
        from opencast_bench.metrics import scores
        from opencast_bench.html_report import render_report_html
        case = next(c for c in generate("extreme", families=["tool_chain_incident"], seed=2026, pairs=1))
        steps = case["gold"]["steps"]
        turn = {"i": 0}
        def fake_complete(messages, tools, seed, cap):
            exp = steps[turn["i"]]["expect"]
            turn["i"] += 1
            return ({"content": "", "tool_calls": [
                {"id": f"c{turn['i']}", "function": {"name": exp["name"], "arguments": json.dumps(exp["args"])}}
            ]}, "tool_calls", {"completion_tokens": 18})
        row = rollout(case, 42, fake_complete)
        self.assertTrue(row["ok"], row)
        self.assertEqual(len(row["steps"]), 5)
        summ = scores([row])
        tm = summ["tool_metrics"]
        self.assertEqual(tm["tool_steps"], 5)
        self.assertEqual(tm["name_acc"], 1.0)
        self.assertEqual(tm["args_acc"], 1.0)
        self.assertEqual(tm["no_hallucinated_rate"], 1.0)
        # Verify agentic_long_ctx size & prompt integrity
        lc = next(c for c in generate("extreme", families=["agentic_long_ctx"], seed=2026, pairs=1))
        self.assertGreater(len(lc["prompt"]), 45_000)
        self.assertEqual(lc["kind"], "tool")
        # Also verify tool_metrics renders cleanly in HTML report
        html = render_report_html({"config": {"label": "t", "model": "m", "suite": "extreme"}, "overall": summ, "domains": {}})
        self.assertIn("Tool-Call Accuracy", html)


if __name__ == "__main__":
    unittest.main()
