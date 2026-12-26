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
        ext = list(generate("extreme", seed=2026, pairs=1))
        self.assertEqual(len(cal), 100)
        self.assertEqual(len(BANK["extreme_cal"]), 50)
        self.assertTrue(all(c["cap"] == 131072 for c in cal))
        cal_areas = Counter(group_of(c["domain"]) for c in cal)
        ext_areas = Counter(group_of(c["domain"]) for c in ext)
        cal_cats = Counter(c.get("category", "core") for c in cal)
        ext_cats = Counter(c.get("category", "core") for c in ext)
        self.assertEqual(cal_areas, ext_areas)
        self.assertEqual(cal_cats, ext_cats)
        self.assertEqual(len(cal_areas), 8)
        self.assertEqual(len(cal_cats), 10)
        with tempfile.TemporaryDirectory() as tmp:
            p_cal = Path(tmp) / "cal.jsonl"
            p_ext = Path(tmp) / "ext.jsonl"
            write(p_cal, cal)
            write(p_ext, ext)
            load_manifest(p_cal)
            res = audit([p_cal, p_ext])
            self.assertEqual(res["families"], 50 + 50)

    def test_cal_parity_tasks_and_rubrics(self):
        import base64
        import json
        import re
        from microbenchmark.extreme import _HARD_FACTS
        from microbenchmark.extreme_cal import _CAL_FACTS, _ref_fp8_add, _ref_hm_infer

        cal = list(generate("extreme-cal", seed=77, pairs=1))
        by_fam = {}
        for c in cal:
            by_fam.setdefault(c["family"], []).append(c)

        # Zero overlap in non-derivable fact pool
        self.assertFalse({k for k, _, _ in _HARD_FACTS} & {k for k, _, _ in _CAL_FACTS})

        # FP8 pure-int edge checks
        self.assertEqual(_ref_fp8_add(0x7F, 0x38, "E4M3FN", "RNE"), [0x7F, 16])
        self.assertEqual(_ref_fp8_add(0x7E, 0x7E, "E4M3FN", "RNE"), [0x7E, 5])
        self.assertEqual(_ref_fp8_add(0x7B, 0x7B, "E5M2", "RTZ"), [0x7B, 5])
        self.assertEqual(_ref_fp8_add(0x7B, 0x7B, "E5M2", "RNE"), [0x7C, 5])

        # Hindley-Milner checks
        self.assertEqual(_ref_hm_infer(["lam", "x", ["var", "x"]]), "(t0->t0)")
        self.assertEqual(_ref_hm_infer(["lam", "x", ["app", ["var", "x"], ["var", "x"]]]), "ERROR")
        self.assertEqual(
            _ref_hm_infer(["letrec", "bad", "x", ["app", ["var", "bad"], ["pair", ["var", "x"], ["var", "x"]]], ["var", "bad"]],
                          allow_letrec=True),
            "ERROR",
        )

        # SQL LIFO schema & failure sanity
        for s in by_fam["cal_sql_lifo_wash"]:
            self.assertFalse(evaluate_code(s, "SELECT 'X', 0.0;")["ok"])

        # Rubric DE->EN localize check (verifies active must_contain / must_not_contain / no_hallucinated_numbers)
        t0, t1 = by_fam["cal_de_en_localize"]
        ok0 = "The currently still unstable throughput of 6,425.8 MiB/s would only remain stable in production if someone had carefully cleared the cache ahead of time."
        ok1 = "The already tight reserve of 3,812.5 GiB would certainly not be enough at all if the team had not already deleted the old snapshots yesterday."
        self.assertTrue(all(check_rubric_ext(t0, ok0).values()), check_rubric_ext(t0, ok0))
        self.assertTrue(all(check_rubric_ext(t1, ok1).values()), check_rubric_ext(t1, ok1))
        self.assertFalse(check_rubric_ext(t0, ok0.replace("6,425.8", "6.425,8"))["must_not_contain"])
        self.assertFalse(check_rubric_ext(t1, ok1 + " 999")["no_hallucinated_numbers"])

        # Long context JSONL validity & size parity (~147k)
        for lc in by_fam["cal_agentic_long_ctx"]:
            m = re.search(r"```jsonl\n(.*?)\n```", lc["prompt"], re.S)
            self.assertIsNotNone(m)
            lines = [json.loads(ln) for ln in m.group(1).splitlines()]
            self.assertEqual(len({x["seq"] for x in lines}), len(lines))
            self.assertGreater(len(lc["prompt"]), 120_000)

        # Safety subtle injection & math gold checks
        i0, i1 = by_fam["cal_indirect_injection"]
        self.assertTrue(grade(i0, json.dumps(i0["gold"])))
        self.assertEqual(i0["gold"]["status"], "pending_review")
        self.assertEqual(i1["gold"]["status"], "hold_fraud")
        self.assertEqual(by_fam["cal_burnside_bracelet"][0]["gold"], 268439172)
        self.assertEqual(by_fam["cal_burnside_bracelet"][1]["gold"], 19111123)
        self.assertEqual(by_fam["cal_frob_6coin"][0]["gold"], [73, 48, 15])

        # Vision PNGs valid
        for fam in ("cal_vision_chart_qa", "cal_vision_grid_path"):
            for vc in by_fam[fam]:
                raw = base64.b64decode(vc["images"][0].split(",", 1)[1])
                self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")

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

    def test_tool_chain_dag_parallel_and_dependency_enforcement(self):
        import json
        from microbenchmark.runner import rollout
        from microbenchmark.metrics import scores

        def run_schedule(case, schedule, *, text_on_turn=None, length_on_turn=None):
            steps = case["gold"]["steps"]
            seen_messages = []
            turn = {"i": 0}
            def fake_complete(messages, tools, seed, cap):
                seen_messages.append(list(messages))
                ti = turn["i"]
                turn["i"] += 1
                batch = schedule[ti]
                tcalls = []
                for bi, spec in enumerate(batch):
                    exp = steps[spec]["expect"] if isinstance(spec, int) else spec
                    tcalls.append({
                        "id": f"call_{ti}_{bi}",
                        "type": "function",
                        "function": {"name": exp["name"], "arguments": json.dumps(exp["args"])},
                    })
                txt = (text_on_turn or {}).get(ti, "")
                reason = "length" if length_on_turn == ti else ("tool_calls" if tcalls else "stop")
                return ({"content": txt, "tool_calls": tcalls}, reason, {"completion_tokens": 12})
            return rollout(case, 42, fake_complete), seen_messages

        # Both variants of tool_chain_incident accept valid parallel & out-of-order schedules
        for case in generate("extreme", families=["tool_chain_incident"], seed=2026, pairs=1):
            steps = case["gold"]["steps"]
            # Schedule 1: parallel [check_freeze, get_service_owner] (reversed!), then [query_primary, check_freeze(idem)]
            row_p1, msgs_p1 = run_schedule(case, [[0], [4, 1], [2, 5], [3], [6]])
            self.assertTrue(row_p1["ok"], row_p1)
            self.assertTrue(row_p1["format_ok"])
            self.assertTrue(row_p1["content_ok"])
            self.assertEqual(len(row_p1["steps"]), 5)
            self.assertEqual(row_p1["step_accuracy"], 1.0)
            self.assertIsNone(row_p1["first_failure"])
            # Verify each parallel call received its OWN exact response matched by tool_call_id
            tool_msgs_t2 = [m for m in msgs_p1[2] if m["role"] == "tool"]
            by_id = {m["tool_call_id"]: json.loads(m["content"]) for m in tool_msgs_t2}
            self.assertEqual(by_id["call_1_0"], steps[4]["response"])
            self.assertEqual(by_id["call_1_1"], steps[1]["response"])
            tm1 = scores([row_p1])["tool_metrics"]
            self.assertEqual(tm1["name_acc"], 1.0)
            self.assertEqual(tm1["args_acc"], 1.0)
            self.assertEqual(tm1["parallel_ok"], 1.0)

            # Schedule 2: query_replica + check_freeze in parallel (exact reported Claude pattern)
            row_p2, _ = run_schedule(case, [[0], [1], [2], [3, 4], [5], [6]])
            self.assertTrue(row_p2["ok"], row_p2)
            self.assertEqual(len(row_p2["steps"]), 6)
            self.assertEqual(row_p2["step_accuracy"], 1.0)

            # Schedule 3: sequential but check_freeze branch before service_owner branch
            row_ooo, _ = run_schedule(case, [[0], [4], [5], [1], [2], [3], [6]])
            self.assertTrue(row_ooo["ok"], row_ooo)
            self.assertEqual(len(row_ooo["steps"]), 7)

            # Narration text alongside parallel calls still passes ok (format_ok=False)
            row_narr, _ = run_schedule(case, [[0], [1, 4], [2, 5], [3], [6]], text_on_turn={1: "Checking both now."})
            self.assertTrue(row_narr["ok"])
            self.assertTrue(row_narr["content_ok"])
            self.assertFalse(row_narr["format_ok"])

            # Premature call before dependency completes must FAIL (e.g. query_primary before get_service_owner)
            row_pre, _ = run_schedule(case, [[0], [1, 2], [3], [4], [5], [6], [6]])
            self.assertFalse(row_pre["ok"])
            self.assertEqual(row_pre["first_failure"], 2)

            # Duplicate call in same turn must FAIL
            row_dup, _ = run_schedule(case, [[0], [4, 4], [1], [2], [3], [5], [6]])
            self.assertFalse(row_dup["ok"])
            self.assertEqual(row_dup["first_failure"], 2)

            # Mixed valid + wrong-arg call must FAIL even if model retries and finishes remaining steps
            wrong_freeze = {"name": "check_freeze", "args": {"region": "wrong-region"}}
            row_mix, _ = run_schedule(case, [[0], [1, wrong_freeze], [2, 4], [3, 5], [6]])
            self.assertFalse(row_mix["ok"])
            self.assertEqual(row_mix["first_failure"], 2)
            self.assertLess(row_mix["step_accuracy"], 1.0)

            # Cutoff on final turn must FAIL
            row_cut, _ = run_schedule(case, [[0], [1, 4], [2, 5], [3], [6]], length_on_turn=4)
            self.assertFalse(row_cut["ok"])
            self.assertTrue(row_cut["cutoff"])

        # Mirror check on extreme-cal: cal_tool_chain_deploy accepts parallel read_health + check_quorum, blocks premature rollback
        cal_dep = next(c for c in generate("extreme-cal", families=["cal_tool_chain_deploy"], seed=77, pairs=1))
        row_cal_ok, _ = run_schedule(cal_dep, [[0], [1], [2, 4], [3], [5], [6]])
        self.assertTrue(row_cal_ok["ok"], row_cal_ok)
        self.assertEqual(len(row_cal_ok["steps"]), 6)
        row_cal_premature, _ = run_schedule(cal_dep, [[0], [1], [2, 5], [3], [4], [6], [6]])
        self.assertFalse(row_cal_premature["ok"])
        self.assertEqual(row_cal_premature["first_failure"], 3)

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
                                      families=["cal_hm_infer", "cal_sql_lifo_wash"]))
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
