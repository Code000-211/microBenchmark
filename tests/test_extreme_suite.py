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
        self.assertEqual(len(cases), 38)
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
            self.assertEqual(res["families"], 19 + 12 + 12 + 16 + 32)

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
        self.assertEqual(by_fam["rcpsp_optimal"][0]["gold"], 17)
        self.assertEqual(by_fam["rcpsp_optimal"][1]["gold"], 13)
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
        ok0 = f"The finely calibrated limiter would not have throttled throughput below {en_num} MiB/s unless the tenant had possibly already been insolvent."
        ok1 = f"Der Dienst würde derzeit keinen Rückstau von {de_num} Milliarden Zeilen bewältigen, es sei denn, der Puffer würde schließlich verdichtet."
        self.assertTrue(all(check_rubric_ext(c0, ok0).values()), check_rubric_ext(c0, ok0))
        self.assertTrue(all(check_rubric_ext(c1, ok1).values()), check_rubric_ext(c1, ok1))


if __name__ == "__main__":
    unittest.main()
