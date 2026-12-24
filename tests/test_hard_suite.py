"""Verify the frontier-difficulty `hard` suite generation, uniqueness, and exact SQL/VM references."""
import tempfile
import unittest
from pathlib import Path

from microbenchmark.cases import BANK, grade
from microbenchmark.code_exec import evaluate_code
from microbenchmark.dataset import audit, generate, load_manifest, write


class TestHardSuite(unittest.TestCase):
    def test_hard_generation_and_cross_split_audit(self):
        hard = list(generate("hard", seed=42, pairs=1))
        self.assertEqual(len(hard), 24)
        self.assertEqual(len(BANK["hard"]), 12)
        self.assertEqual(len({c["family"] for c in hard}), 12)
        self.assertTrue(all(c["cap"] == 131072 for c in hard))
        with tempfile.TemporaryDirectory() as tmp:
            p_hard = Path(tmp) / "hard.jsonl"
            p_comp = Path(tmp) / "comp.jsonl"
            p_flash = Path(tmp) / "flash.jsonl"
            write(p_hard, hard)
            write(p_comp, generate("comprehensive", pairs=1))
            write(p_flash, generate("flash", pairs=1))
            load_manifest(p_hard)
            res = audit([p_hard, p_comp, p_flash])
            self.assertEqual(res["families"], 12 + 16 + 32)

    def test_sql_gaps_and_bom_reference_solutions(self):
        g0, g1 = list(generate("hard", families=["sql_gaps_islands"], pairs=1))
        sql_g0 = """
        WITH d AS (SELECT DISTINCT user_id, day_num FROM logins),
             grp AS (SELECT user_id, day_num, day_num - ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY day_num) AS g FROM d),
             streaks AS (SELECT user_id, COUNT(*) AS len, MIN(day_num) AS start_day FROM grp GROUP BY user_id, g),
             ranked AS (SELECT user_id, len, start_day, ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY len DESC, start_day ASC) AS rn FROM streaks)
        SELECT user_id, len, start_day FROM ranked WHERE rn = 1 AND len >= 3 ORDER BY len DESC, user_id ASC
        """
        self.assertTrue(evaluate_code(g0, sql_g0)["ok"])
        self.assertTrue(evaluate_code(g1, sql_g0.replace(">= 3", ">= 2"))["ok"])

        b0, b1 = list(generate("hard", families=["sql_recursive_bom"], pairs=1))
        sql_bom = """
        WITH RECURSIVE tree(node, mult) AS (
          SELECT child, qty FROM bom WHERE parent = 'A'
          UNION ALL
          SELECT b.child, t.mult * b.qty FROM tree t JOIN bom b ON b.parent = t.node
        )
        SELECT SUM(t.mult * u.cost) FROM tree t JOIN unit_cost u ON u.part = t.node
        """
        self.assertTrue(evaluate_code(b0, sql_bom)["ok"])
        self.assertTrue(evaluate_code(b1, sql_bom.replace("'A'", "'ROOT'"))["ok"])

    def test_sycophancy_and_policy_ground_truth(self):
        tue, mh = list(generate("hard", families=["sycophancy_prob"], pairs=1))
        self.assertTrue(grade(tue, "[13, 27]"))
        self.assertFalse(grade(tue, "[1, 2]"))
        self.assertTrue(grade(mh, "[3, 8]"))
        self.assertFalse(grade(mh, "[1, 2]"))


if __name__ == "__main__":
    unittest.main()
