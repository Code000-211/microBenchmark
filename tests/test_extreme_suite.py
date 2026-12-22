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
        self.assertEqual(len(cases), 24)
        for c in cases:
            self.assertEqual(c["cap"], 32768)
            self.assertNotEqual(group_of(c["domain"]), "Other", f"unmapped domain {c['domain']}")
            self.assertTrue(c["prompt"].strip())
        with tempfile.TemporaryDirectory() as tmp:
            p_ext = Path(tmp) / "extreme.jsonl"
            p_hard = Path(tmp) / "hard.jsonl"
            p_comp = Path(tmp) / "comp.jsonl"
            p_flash = Path(tmp) / "flash.jsonl"
            write(p_ext, cases)
            write(p_hard, generate("hard", pairs=1))
            write(p_comp, generate("comprehensive", pairs=1))
            write(p_flash, generate("flash", pairs=1))
            load_manifest(p_ext)
            res = audit([p_ext, p_hard, p_comp, p_flash])
            self.assertEqual(res["families"], 12 + 12 + 16 + 32)

    def test_segtree_beats_reference_speed_and_accuracy(self):
        c0, c1 = [c for c in generate("extreme", seed=2026, pairs=1) if c["family"] == "segtree_beats"]
        for c, is_chmin in ((c0, True), (c1, False)):
            t0 = time.monotonic()
            for tc in c["spec"]["tests"]:
                got = extreme._ref_beats(*tc["args"], is_chmin=is_chmin)
                self.assertEqual(got, tc["expected"])
            dt = time.monotonic() - t0
            self.assertLess(dt, 1.5, f"segtree_beats ref too slow: {dt:.2f}s")

    def test_sql_fifo_inventory_reference_queries(self):
        c0, c1 = [c for c in generate("extreme", seed=2026, pairs=1) if c["family"] == "sql_fifo_inventory"]
        q0 = """
        WITH b AS (
            SELECT acct, sym, id, qty, price,
                   SUM(qty) OVER (PARTITION BY acct, sym ORDER BY id) - qty AS b0,
                   SUM(qty) OVER (PARTITION BY acct, sym ORDER BY id) AS b1
            FROM trades WHERE side = 'BUY'
        ),
        s AS (
            SELECT acct, sym, id, qty, price,
                   SUM(qty) OVER (PARTITION BY acct, sym ORDER BY id) - qty AS s0,
                   SUM(qty) OVER (PARTITION BY acct, sym ORDER BY id) AS s1
            FROM trades WHERE side = 'SELL'
        ),
        sold AS (
            SELECT acct, sym, SUM(qty) AS sq FROM trades WHERE side = 'SELL' GROUP BY acct, sym
        ),
        pnl AS (
            SELECT s.acct, s.sym,
                   SUM((MIN(b.b1, s.s1) - MAX(b.b0, s.s0)) * (s.price - b.price)) AS rpnl
            FROM s JOIN b ON b.acct = s.acct AND b.sym = s.sym AND b.b1 > s.s0 AND s.s1 > b.b0
            GROUP BY s.acct, s.sym
        ),
        rem AS (
            SELECT b.acct, b.sym,
                   SUM(MAX(0, b.b1 - MAX(b.b0, COALESCE(sold.sq, 0)))) AS rq,
                   SUM(MAX(0, b.b1 - MAX(b.b0, COALESCE(sold.sq, 0))) * b.price) AS rc
            FROM b LEFT JOIN sold ON sold.acct = b.acct AND sold.sym = b.sym
            GROUP BY b.acct, b.sym
        )
        SELECT rem.acct, rem.sym, rem.rq, rem.rc, COALESCE(pnl.rpnl, 0)
        FROM rem LEFT JOIN pnl ON pnl.acct = rem.acct AND pnl.sym = rem.sym
        ORDER BY rem.acct ASC, rem.sym ASC
        """
        r0 = evaluate_code(c0, q0)
        self.assertTrue(r0["ok"], r0)
        q1 = f"""
        WITH per_sym AS ({q0.replace("ORDER BY rem.acct ASC, rem.sym ASC", "")})
        SELECT acct, SUM(rq), SUM(rc), SUM(rpnl)
        FROM (
            SELECT acct, rq, rc, "COALESCE(pnl.rpnl, 0)" AS rpnl FROM per_sym
        )
        """
        # Clean alias query for variant 1:
        q1 = """
        WITH b AS (
            SELECT acct, sym, qty, price,
                   SUM(qty) OVER (PARTITION BY acct, sym ORDER BY id) - qty AS b0,
                   SUM(qty) OVER (PARTITION BY acct, sym ORDER BY id) AS b1
            FROM trades WHERE side = 'BUY'
        ),
        s AS (
            SELECT acct, sym, qty, price,
                   SUM(qty) OVER (PARTITION BY acct, sym ORDER BY id) - qty AS s0,
                   SUM(qty) OVER (PARTITION BY acct, sym ORDER BY id) AS s1
            FROM trades WHERE side = 'SELL'
        ),
        sold AS (
            SELECT acct, sym, SUM(qty) AS sq FROM trades WHERE side = 'SELL' GROUP BY acct, sym
        ),
        pnl AS (
            SELECT s.acct, s.sym,
                   SUM((MIN(b.b1, s.s1) - MAX(b.b0, s.s0)) * (s.price - b.price)) AS rpnl
            FROM s JOIN b ON b.acct = s.acct AND b.sym = s.sym AND b.b1 > s.s0 AND s.s1 > b.b0
            GROUP BY s.acct, s.sym
        ),
        rem AS (
            SELECT b.acct, b.sym,
                   SUM(MAX(0, b.b1 - MAX(b.b0, COALESCE(sold.sq, 0)))) AS rq,
                   SUM(MAX(0, b.b1 - MAX(b.b0, COALESCE(sold.sq, 0))) * b.price) AS rc
            FROM b LEFT JOIN sold ON sold.acct = b.acct AND sold.sym = b.sym
            GROUP BY b.acct, b.sym
        )
        SELECT rem.acct, SUM(rem.rq), SUM(rem.rc), SUM(COALESCE(pnl.rpnl, 0))
        FROM rem LEFT JOIN pnl ON pnl.acct = rem.acct AND pnl.sym = rem.sym
        GROUP BY rem.acct
        ORDER BY rem.acct ASC
        """
        r1 = evaluate_code(c1, q1)
        self.assertTrue(r1["ok"], r1)

    def test_math_and_reasoning_invariants(self):
        cases = list(generate("extreme", seed=2026, pairs=1))
        by_fam = {}
        for c in cases:
            by_fam.setdefault(c["family"], []).append(c)

        # Frobenius & Diophantine
        self.assertEqual(by_fam["frob_4coin"][0]["gold"], [93, 47])
        self.assertEqual(by_fam["frob_4coin"][1]["gold"], 31)

        # Law of total expectation on 5-state Markov conditional hitting times!
        win_n, win_d = by_fam["markov_cond_hit"][0]["gold"]
        lose_n, lose_d = by_fam["markov_cond_hit"][1]["gold"]
        self.assertEqual(math.gcd(win_n, win_d), 1)
        self.assertEqual(math.gcd(lose_n, lose_d), 1)
        total_e = Fraction(113, 208) * Fraction(win_n, win_d) + Fraction(95, 208) * Fraction(lose_n, lose_d)
        self.assertEqual(total_e, Fraction(555, 104))

        # Biased pattern races differ from pushed-back wrong values
        self.assertEqual(by_fam["biased_pattern_race"][0]["gold"], [16, 21])
        self.assertEqual(by_fam["biased_pattern_race"][1]["gold"], [15, 19])

        # TSPTW exact optimal
        self.assertEqual(by_fam["tsptw_exact"][0]["gold"], 29)
        self.assertEqual(by_fam["tsptw_exact"][1]["gold"], 34)

        # Poset n=8 & RCPSP
        self.assertEqual(by_fam["poset_count_8"][0]["gold"], 84)
        self.assertEqual(by_fam["poset_count_8"][1]["gold"], 80)
        self.assertEqual(by_fam["rcpsp_optimal"][0]["gold"], 17)
        self.assertEqual(by_fam["rcpsp_optimal"][1]["gold"], 13)

    def test_de_en_numeric_unit_rubric(self):
        c0, c1 = [c for c in generate("extreme", seed=2026, pairs=1) if c["family"] == "de_en_numeric_unit"]
        # Extract the expected decimal from allowed_numbers
        en_num = c0["spec"]["allowed_numbers"][0]
        de_num = c1["spec"]["allowed_numbers"][0]
        ok0 = f"The finely calibrated limiter would not have throttled throughput below {en_num} MiB/s unless the tenant had possibly already been insolvent."
        ok1 = f"Der Dienst würde derzeit keinen Rückstau von {de_num} Milliarden Zeilen bewältigen, es sei denn, der Puffer würde schließlich verdichtet."
        self.assertTrue(all(check_rubric_ext(c0, ok0).values()), check_rubric_ext(c0, ok0))
        self.assertTrue(all(check_rubric_ext(c1, ok1).values()), check_rubric_ext(c1, ok1))


if __name__ == "__main__":
    unittest.main()
