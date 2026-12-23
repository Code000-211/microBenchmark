"""Verify `extreme-cal` is balanced across all 6 areas and disjoint from `extreme`."""
from collections import Counter
import tempfile
import unittest
from pathlib import Path

from microbenchmark.cases import BANK, grade
from microbenchmark.code_exec import evaluate_code
from microbenchmark.comprehensive import check_rubric_ext
from microbenchmark.dataset import audit, generate, load_manifest, write
from microbenchmark.html_report import group_of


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
            self.assertEqual(res["families"], 14 + 26)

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
        ok1 = f"The busy queue would not reach {de_n} GiB/s unless the cache were flushed during maintenance."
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
        from microbenchmark.runner import rollout
        from microbenchmark.metrics import scores
        from microbenchmark.html_report import render_report_html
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
        self.assertEqual(len(row["steps"]), 7)
        summ = scores([row])
        tm = summ["tool_metrics"]
        self.assertEqual(tm["tool_steps"], 7)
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

    def test_mine_supports_extreme_cal_and_overthink_pairs(self):
        import json
        import tempfile
        from pathlib import Path
        from microbenchmark.cases import digest
        from microbenchmark.dataset import read
        from microbenchmark.metrics import mine

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cal_cases = list(generate("extreme-cal", seed=42, pairs=1,
                                      families=["cal_range_chmin", "cal_sql_void_balance"]))
            ext_cases = list(generate("extreme", seed=42, pairs=1, families=["tsptw_9"]))
            cal_mf = td / "cal.jsonl"
            ext_mf = td / "ext.jsonl"
            tr_path = td / "traces.jsonl"
            out_path = td / "pairs.jsonl"
            write(cal_mf, cal_cases)
            write(ext_mf, ext_cases)

            cfg = {"manifest": digest(cal_cases), "seeds": [1, 2], "temperature": 1.0,
                   "max_tokens": 32768, "extra": {}, "model": "m", "label": "stock",
                   "total": len(cal_cases) * 2, "version": 1}
            rid = digest(cfg)
            rows = []
            c0, c1, c2, c3 = cal_cases
            # c0: correctness pair (seed 1 ok, seed 2 wrong)
            for seed, ok, ans, tok in ((1, True, "good", 100), (2, False, "bad", 180)):
                rows.append({
                    "run_id": rid, "config": cfg, "id": c0["id"], "pair": c0["pair"],
                    "variant": c0["variant"], "family": c0["family"], "domain": c0["domain"],
                    "route": c0["route"], "split": c0["split"], "kind": c0["kind"],
                    "category": c0.get("category", "core"), "sample_seed": seed, "turns": 1,
                    "cutoff": False, "error": None, "ok": ok, "content_ok": ok, "format_ok": ok,
                    "wall_s": 0.1,
                    "steps": [{"user": c0["prompt"], "answer": ans, "calls": [], "finish": "stop",
                               "ok": ok, "content_ok": ok, "format_ok": ok,
                               "usage": {"completion_tokens": tok}}],
                })
            # c1: cutoff pair (seed 1 ok, seed 2 truncated)
            for seed, ok, fin, ans, tok in ((1, True, "stop", "concise", 200), (2, False, "length", "<think>loop", 32768)):
                rows.append({
                    "run_id": rid, "config": cfg, "id": c1["id"], "pair": c1["pair"],
                    "variant": c1["variant"], "family": c1["family"], "domain": c1["domain"],
                    "route": c1["route"], "split": c1["split"], "kind": c1["kind"],
                    "category": c1.get("category", "core"), "sample_seed": seed, "turns": 1,
                    "cutoff": fin == "length", "error": None, "ok": ok, "content_ok": ok, "format_ok": ok,
                    "wall_s": 0.2,
                    "steps": [{"user": c1["prompt"], "answer": ans, "calls": [], "finish": fin,
                               "ok": ok, "content_ok": ok, "format_ok": ok,
                               "usage": {"completion_tokens": tok}}],
                })
            # c2: length pair (both ok, 900 vs 200 tokens -> ratio 4.5 >= 1.5)
            for seed, ans, tok in ((1, "short ok", 200), (2, "very long ok", 900)):
                rows.append({
                    "run_id": rid, "config": cfg, "id": c2["id"], "pair": c2["pair"],
                    "variant": c2["variant"], "family": c2["family"], "domain": c2["domain"],
                    "route": c2["route"], "split": c2["split"], "kind": c2["kind"],
                    "category": c2.get("category", "core"), "sample_seed": seed, "turns": 1,
                    "cutoff": False, "error": None, "ok": True, "content_ok": True, "format_ok": True,
                    "wall_s": 0.3,
                    "steps": [{"user": c2["prompt"], "answer": ans, "calls": [], "finish": "stop",
                               "ok": True, "content_ok": True, "format_ok": True,
                               "usage": {"completion_tokens": tok}}],
                })
            # c3: both ok, equal length -> no pair emitted
            for seed in (1, 2):
                rows.append({
                    "run_id": rid, "config": cfg, "id": c3["id"], "pair": c3["pair"],
                    "variant": c3["variant"], "family": c3["family"], "domain": c3["domain"],
                    "route": c3["route"], "split": c3["split"], "kind": c3["kind"],
                    "category": c3.get("category", "core"), "sample_seed": seed, "turns": 1,
                    "cutoff": False, "error": None, "ok": True, "content_ok": True, "format_ok": True,
                    "wall_s": 0.1,
                    "steps": [{"user": c3["prompt"], "answer": "same", "calls": [], "finish": "stop",
                               "ok": True, "content_ok": True, "format_ok": True,
                               "usage": {"completion_tokens": 200}}],
                })
            tr_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            # Holdout `extreme` must remain strictly refused
            with self.assertRaisesRegex(ValueError, "restricted"):
                mine(ext_mf, tr_path, out_path)
            with self.assertRaisesRegex(ValueError, "min_length_ratio"):
                mine(cal_mf, tr_path, out_path, min_length_ratio=1.0)

            res = mine(cal_mf, tr_path, out_path, include_cutoffs=True, min_length_ratio=1.5)
            self.assertEqual(res["correctness_pairs"], 1)
            self.assertEqual(res["cutoff_pairs"], 1)
            self.assertEqual(res["length_pairs"], 1)
            self.assertEqual(res["verified_pairs"], 3)
            self.assertEqual(res["splits"], ["extreme_cal"])
            types = {r["pair_type"] for r in read(out_path)}
            self.assertEqual(types, {"correctness", "cutoff", "length"})


if __name__ == "__main__":
    unittest.main()
