import math
import tempfile
import time
import unittest
from fractions import Fraction
from pathlib import Path

from opencast_bench import extreme
from opencast_bench.cases import BANK
from opencast_bench.code_exec import evaluate_code
from opencast_bench.comprehensive import check_rubric_ext
from opencast_bench.dataset import audit, generate, load_manifest, write
from opencast_bench.html_report import group_of


class TestExtremeSuite(unittest.TestCase):
    def test_generation_leakage_and_domain_groups(self):
        seen = {}
        for split, fams in BANK.items():
            for fname in fams:
                self.assertNotIn(fname, seen, f"family {fname} duplicated in {split} and {seen.get(fname)}")
                seen[fname] = split

        cases = list(generate("extreme", seed=2026, pairs=1))
        self.assertEqual(len(cases), 42)
        for c in cases:
            self.assertEqual(c["cap"], 32768)
            self.assertNotEqual(group_of(c["domain"]), "Other", f"unmapped domain {c['domain']}")
            self.assertTrue(c["prompt"].strip())
        # Verify balanced coverage across all 6 rolled-up areas (6..8 tasks each)
        from collections import Counter
        area_counts = Counter(group_of(c["domain"]) for c in cases)
        self.assertEqual(len(area_counts), 6, area_counts)
        for area, cnt in area_counts.items():
            self.assertTrue(6 <= cnt <= 8, f"unbalanced area {area}: {cnt}")
        with tempfile.TemporaryDirectory() as tmp:
            p_ext = Path(tmp) / "extreme.jsonl"
            p_cal = Path(tmp) / "extreme_cal.jsonl"
            p_hard = Path(tmp) / "hard.jsonl"
            p_comp = Path(tmp) / "comp.jsonl"
            p_flash = Path(tmp) / "flash.jsonl"
            write(p_ext, cases)
            write(p_cal, generate("extreme-cal", pairs=1))
            write(p_hard, generate("hard", pairs=1))
            write(p_comp, generate("comprehensive", pairs=1))
            write(p_flash, generate("flash", pairs=1))
            load_manifest(p_ext)
            res = audit([p_ext, p_cal, p_hard, p_comp, p_flash])
            self.assertEqual(res["families"], 21 + 14 + 12 + 16 + 32)

    def test_segtree_beats_full_reference_speed_and_accuracy(self):
        c0, c1 = [c for c in generate("extreme", seed=2026, pairs=1) if c["family"] == "segtree_beats_full"]
        for c in (c0, c1):
            t0 = time.monotonic()
            for tc in c["spec"]["tests"]:
                self.assertEqual(extreme._ref_beats_full(*tc["args"]), tc["expected"])
            self.assertLess(time.monotonic() - t0, 1.5)

    def test_lb_min_cost_flow_reference(self):
        c0, c1 = [c for c in generate("extreme", seed=2026, pairs=1) if c["family"] == "lb_min_cost_flow"]
        for c in (c0, c1):
            for tc in c["spec"]["tests"]:
                self.assertEqual(extreme._ref_lb_circulation(*tc["args"]), tc["expected"])

    def test_math_and_reasoning_invariants(self):
        cases = list(generate("extreme", seed=2026, pairs=1))
        by_fam = {}
        for c in cases:
            by_fam.setdefault(c["family"], []).append(c)

        self.assertEqual(by_fam["frob_5coin_dio"][0]["gold"], [72, 41])
        self.assertEqual(by_fam["frob_5coin_dio"][1]["gold"], 23)
        self.assertEqual(by_fam["markov_cond_var"][0]["gold"], [1596801957, 138109504])
        self.assertEqual(by_fam["markov_cond_var"][1]["gold"], [921595269, 97614400])
        self.assertEqual(by_fam["tsptw_9"][0]["gold"], 34)
        self.assertEqual(by_fam["tsptw_9"][1]["gold"], 46)
        self.assertEqual(by_fam["biased_3way_race"][0]["gold"], [225, 511])
        self.assertEqual(by_fam["biased_3way_race"][1]["gold"], [43, 216])
        self.assertEqual(by_fam["poset_count_8"][0]["gold"], 84)
        self.assertEqual(by_fam["poset_count_8"][1]["gold"], 80)
        self.assertEqual(by_fam["rcpsp_optimal"][0]["gold"], 15)
        self.assertEqual(by_fam["rcpsp_optimal"][1]["gold"], 12)
        self.assertEqual(by_fam["burnside_necklace"][0]["gold"], 36)
        self.assertEqual(by_fam["burnside_necklace"][1]["gold"], 29)
        self.assertEqual(by_fam["simpsons_paradox_exact"][0]["gold"]["pooled_diff_pp"], 18)
        self.assertEqual(by_fam["simpsons_paradox_exact"][1]["gold"]["pooled_diff_pp"], 21)
        self.assertEqual(by_fam["multi_hop_release_notes"][0]["gold"]["slo_ms"], 330)
        self.assertEqual(by_fam["multi_hop_release_notes"][1]["gold"]["slo_ms"], 690)
        self.assertEqual(by_fam["state_patch_strict"][0]["gold"]["retries"], 4)
        self.assertEqual(by_fam["state_patch_strict"][1]["gold"]["retries"], 16)
        self.assertTrue(len(by_fam["bug_witness_set"][0]["gold"]) >= 2)
        self.assertTrue(len(by_fam["bug_witness_set"][1]["gold"]) >= 2)

    def test_de_en_thousands_subj_rubric(self):
        c0, c1 = [c for c in generate("extreme", seed=2026, pairs=1) if c["family"] == "de_en_thousands_subj"]
        en_num = c0["spec"]["allowed_numbers"][0]
        de_num = c1["spec"]["allowed_numbers"][0]
        self.assertEqual(c0["spec"]["allowed_numbers"], [en_num])
        self.assertEqual(c1["spec"]["allowed_numbers"], [de_num])
        ok0 = f"The finely calibrated limiter would not have throttled throughput below {en_num} MiB/s unless the tenant had possibly already been insolvent."
        ok1 = f"Der Dienst würde derzeit keinen Rückstau von {de_num} Milliarden Zeilen bewältigen, es sei denn, der Puffer würde schließlich verdichtet."
        self.assertTrue(all(check_rubric_ext(c0, ok0).values()), check_rubric_ext(c0, ok0))
        self.assertTrue(all(check_rubric_ext(c1, ok1).values()), check_rubric_ext(c1, ok1))
        # Stray fragment numbers must be caught now that formatted numbers are parsed whole.
        bad0 = ok0.replace("throughput", "throughput 1")
        self.assertFalse(check_rubric_ext(c0, bad0)["no_hallucinated_numbers"])

    def test_regression_audit_fixes(self):
        # 1. Independent brute-force cross-check for _rcpsp_exact_makespan (no full-duration running bug)
        def ref_rcpsp(durs, deps):
            n = len(durs)
            preds = [0] * n
            for u, v in deps:
                preds[v] |= (1 << u)
            best = [10**9]
            def dfs(done, r0, r1, t0, t1, t):
                if done == (1 << n) - 1:
                    best[0] = min(best[0], max(t, t0, t1))
                    return
                if r0 is not None and r1 is not None:
                    nt = min(t0, t1)
                    nd, nr0, nr1 = done, r0, r1
                    if t0 == nt:
                        nd |= (1 << r0); nr0 = None
                    if t1 == nt:
                        nd |= (1 << r1); nr1 = None
                    dfs(nd, nr0, nr1, t0, t1, nt)
                    return
                ready = [i for i in range(n) if not (done & (1 << i)) and i != r0 and i != r1 and (preds[i] & done) == preds[i]]
                rem = sum(durs[i] for i in range(n) if not (done & (1 << i)) and i != r0 and i != r1)
                busy = (max(0, t0 - t) if r0 is not None else 0) + (max(0, t1 - t) if r1 is not None else 0)
                if t + (rem + busy + 1) // 2 >= best[0]:
                    return
                if not ready:
                    nt = min(t0 if r0 is not None else 10**9, t1 if r1 is not None else 10**9)
                    nd, nr0, nr1 = done, r0, r1
                    if r0 is not None and t0 == nt:
                        nd |= (1 << r0); nr0 = None
                    if r1 is not None and t1 == nt:
                        nd |= (1 << r1); nr1 = None
                    dfs(nd, nr0, nr1, t0, t1, nt)
                    return
                for i in ready:
                    if r0 is None:
                        dfs(done, i, r1, t + durs[i], t1, t)
                    else:
                        dfs(done, r0, i, t0, t + durs[i], t)
                if r0 is not None or r1 is not None:
                    nt = t0 if r0 is not None else t1
                    nd, nr0, nr1 = done, r0, r1
                    if r0 is not None:
                        nd |= (1 << r0); nr0 = None
                    if r1 is not None:
                        nd |= (1 << r1); nr1 = None
                    dfs(nd, nr0, nr1, t0, t1, nt)
            dfs(0, None, None, 0, 0, 0)
            return best[0]

        for durs, deps in (
            ([4, 1, 1, 3, 4, 6, 6, 1], [(0, 1), (1, 3), (1, 5), (1, 6), (1, 7), (2, 4), (2, 5), (3, 4)]),
            ([3, 4, 2, 2, 4, 3, 2, 2], [(0, 2), (0, 3), (1, 4), (2, 5), (3, 6), (4, 6), (5, 7), (6, 7)]),
            ([2, 4, 4, 1, 4, 3, 4], [(0, 3), (0, 4), (1, 3), (1, 4), (1, 6), (2, 6), (4, 6)]),
            ([3, 2, 2, 1, 3, 1, 5], [(0, 6), (1, 2), (1, 5), (1, 6), (2, 3), (2, 6), (3, 6), (5, 6)]),
        ):
            self.assertEqual(extreme._rcpsp_exact_makespan(durs, deps, 2), ref_rcpsp(durs, deps))

        # 2. regex_exec maps to Coding
        self.assertEqual(group_of("regex_exec"), "Coding")

        # 3. SQL REPLACE() string function allowed; string literals not falsely blocked; DML still blocked
        sql_case = {"kind": "sql_exec", "spec": {
            "schema": "CREATE TABLE t(s TEXT);",
            "datasets": [{"inserts": ["INSERT INTO t VALUES ('a-b');", "INSERT INTO t VALUES ('DROP');"], "expected": [["ab"], ["DROP"]]}],
        }}
        self.assertTrue(evaluate_code(sql_case, "SELECT REPLACE(s, '-', '') FROM t WHERE s != 'UPDATE'")["ok"])
        self.assertFalse(evaluate_code(sql_case, "DELETE FROM t")["ok"])
        self.assertFalse(evaluate_code(sql_case, "SELECT 1; DROP TABLE t")["ok"])
        self.assertFalse(evaluate_code(sql_case, "INSERT OR REPLACE INTO t VALUES ('x')")["ok"])

        # 4. Multi-block extraction prefers the last matching block
        from opencast_bench.code_exec import extract_code_block
        chatter = "Buggy:\n```python\nx = 1\n```\nFixed:\n```python\nx = 2\n```"
        code, strict = extract_code_block(chatter)
        self.assertEqual(code, "x = 2")
        self.assertFalse(strict)

        # 5. diagnose_tool_calls flags hallucinated calls on HOLD (gold=None) and empty tool list
        from opencast_bench.cases import diagnose_tool_calls
        hall = diagnose_tool_calls(
            {"kind": "tool", "gold": None, "tools": [{"type": "function", "function": {"name": "delete_db"}}]},
            [{"function": {"name": "delete_db", "arguments": "{}"}}],
        )
        self.assertIsNotNone(hall)
        self.assertFalse(hall["no_hallucinated_tools"])
        self.assertIsNone(diagnose_tool_calls({"kind": "tool", "gold": None, "tools": []}, []))
        empty_allow = diagnose_tool_calls(
            {"kind": "tool", "gold": {"name": "ping", "args": {}}, "tools": []},
            [{"function": {"name": "ping", "arguments": "{}"}}],
        )
        self.assertFalse(empty_allow["no_hallucinated_tools"])

        # 6. check_rubric_ext word boundaries and formatted-number word counting
        self.assertTrue(check_rubric_ext({"spec": {"must_not_contain": ["got"]}}, "He forgot the deadline.")["must_not_contain"])
        self.assertFalse(check_rubric_ext({"spec": {"must_not_contain": ["got"]}}, "He got the prize.")["must_not_contain"])
        self.assertTrue(check_rubric_ext({"spec": {"min_words": 2, "max_words": 2}}, "1,247.5 MiB/s")["length"])

        # 7. tool_chain_incident prompt clearly describes 5 tool calls
        tc = next(c for c in generate("extreme", families=["tool_chain_incident"], seed=2026, pairs=1))
        self.assertIn("5 tool calls", tc["prompt"])

        # 8. runner sets content_ok=False when finish_reason == "length"
        from opencast_bench.runner import rollout
        jcase = next(c for c in generate("extreme", families=["burnside_necklace"], seed=2026, pairs=1))
        row = rollout(jcase, 1, lambda *a: ({"content": str(jcase["gold"])}, "length", {"completion_tokens": 32768}))
        self.assertFalse(row["ok"])
        self.assertFalse(row["content_ok"])
        self.assertTrue(row["cutoff"])


if __name__ == "__main__":
    unittest.main()
