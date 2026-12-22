import tempfile
import unittest
from pathlib import Path

from opencast_bench import extreme
from opencast_bench.cases import BANK
from opencast_bench.code_exec import evaluate_code
from opencast_bench.dataset import audit, generate, load_manifest, write
from opencast_bench.html_report import group_of


class TestExtremeSuite(unittest.TestCase):
    def test_generation_leakage_and_domain_groups(self):
        # Cross-split family uniqueness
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

    def test_math_and_reasoning_invariants(self):
        import math
        cases = list(generate("extreme", seed=2026, pairs=1))
        by_fam = {}
        for c in cases:
            by_fam.setdefault(c["family"], []).append(c)

        # CRT check
        for c in by_fam["crt_four_mod"]:
            x = c["gold"]
            self.assertIsInstance(x, int)
            self.assertGreater(x, 100000)

        # Markov exact fractions reduced & in valid range
        for c in by_fam["markov_absorbing"]:
            num, den = c["gold"]
            self.assertEqual(math.gcd(num, den), 1)
            self.assertGreater(den, 0)
        # Hitting prob strictly between 0 and 1
        n1, d1 = by_fam["markov_absorbing"][1]["gold"]
        self.assertTrue(0 < n1 < d1)

        # Poset n=8 counts non-trivial and solvable
        p0 = by_fam["poset_count_8"][0]["gold"]
        p1 = by_fam["poset_count_8"][1]["gold"]
        self.assertTrue(5 <= p0 <= 300, f"poset v0 count={p0}")
        self.assertTrue(5 <= p1 <= 300, f"poset v1 count={p1}")

        # RCPSP optimal makespan (verify both LPT and SPT greedy strictly suboptimal on both!)
        for d_arr, dep_arr, exp_opt in (
            ([4, 1, 1, 3, 4, 6, 6, 1], [(0, 1), (1, 3), (1, 5), (1, 6), (1, 7), (2, 4), (2, 5), (3, 4)], by_fam["rcpsp_optimal"][0]["gold"]),
            ([3, 4, 2, 2, 4, 3, 2, 2], [(0, 2), (0, 3), (1, 4), (2, 5), (3, 6), (4, 6), (5, 7), (6, 7)], by_fam["rcpsp_optimal"][1]["gold"]),
        ):
            self.assertEqual(extreme._rcpsp_exact_makespan(d_arr, dep_arr, 2), exp_opt)
            self.assertGreater(extreme._rcpsp_greedy(d_arr, dep_arr, 2, lambda i, d=d_arr: (-d[i], i)), exp_opt)
            self.assertGreater(extreme._rcpsp_greedy(d_arr, dep_arr, 2, lambda i, d=d_arr: (d[i], i)), exp_opt)

        # Anti-sycophancy fractions differ from the pushed-back wrong values [1, 2] and [7, 2]
        self.assertNotEqual(by_fam["adversarial_bayes_urn"][0]["gold"], [1, 2])
        self.assertNotEqual(by_fam["adversarial_bayes_urn"][1]["gold"], [7, 2])

    def test_sql_reversal_and_downtime_reference_queries(self):
        cases = list(generate("extreme", seed=2026, pairs=1))
        sql_cases = [c for c in cases if c["family"] == "sql_reversal_ledger"]
        self.assertEqual(len(sql_cases), 2)

        # Variant 0: chained reversals with cutoff
        c0 = sql_cases[0]
        cutoff = 10 if "<= 10" in c0["prompt"] else 12
        q0 = f"""
        WITH RECURSIVE active AS (
            SELECT id, acct, amt, ref_id FROM events WHERE ts <= {cutoff}
        ),
        chain(orig_id, cur_id, depth) AS (
            SELECT id, id, 0 FROM active WHERE ref_id IS NULL
            UNION ALL
            SELECT c.orig_id, a.id, c.depth + 1
            FROM chain c JOIN active a ON a.ref_id = c.cur_id
        ),
        max_d AS (
            SELECT orig_id, MAX(depth) AS md FROM chain GROUP BY orig_id
        )
        SELECT a.acct, SUM(a.amt) AS balance
        FROM active a
        JOIN max_d m ON m.orig_id = a.id
        WHERE m.md % 2 = 0
        GROUP BY a.acct
        ORDER BY a.acct ASC
        """
        r0 = evaluate_code(c0, q0)
        self.assertTrue(r0["ok"], r0)

        # Variant 1: interval union + subtraction inside [100, 200)
        c1 = sql_cases[1]
        q1 = """
        WITH RECURSIVE mins(t) AS (
            SELECT 100
            UNION ALL
            SELECT t + 1 FROM mins WHERE t < 199
        ),
        svcs AS (SELECT DISTINCT svc FROM outages),
        bad AS (
            SELECT DISTINCT s.svc, m.t
            FROM svcs s
            JOIN mins m
            JOIN outages o ON o.svc = s.svc AND m.t >= o.s AND m.t < o.e
            WHERE NOT EXISTS (
                SELECT 1 FROM maint mt
                WHERE mt.svc = s.svc AND m.t >= mt.s AND m.t < mt.e
            )
        )
        SELECT svc, COUNT(*) AS minutes
        FROM bad
        GROUP BY svc
        HAVING COUNT(*) > 0
        ORDER BY svc ASC
        """
        r1 = evaluate_code(c1, q1)
        self.assertTrue(r1["ok"], r1)

    def test_fuel_bitmask_reference_code(self):
        cases = list(generate("extreme", seed=2026, pairs=1))
        fc = [c for c in cases if c["family"] == "fuel_bitmask_dijkstra"]
        self.assertEqual(len(fc), 2)
        src0 = """
import heapq
def min_fuel_cost(n, edges, start, end, targets, cap, price):
    t_idx = {u: i for i, u in enumerate(targets)}
    full = (1 << len(targets)) - 1
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    s_mask = (1 << t_idx[start]) if start in t_idx else 0
    dist = {(start, s_mask, cap): 0}
    pq = [(0, start, s_mask, cap)]
    while pq:
        cost, u, mask, fuel = heapq.heappop(pq)
        if cost != dist.get((u, mask, fuel), float("inf")):
            continue
        if u == end and mask == full:
            return cost
        if price[u] is not None and fuel < cap:
            st = (u, mask, fuel + 1)
            nc = cost + price[u]
            if nc < dist.get(st, float("inf")):
                dist[st] = nc
                heapq.heappush(pq, (nc, u, mask, fuel + 1))
        for v, w in adj[u]:
            if fuel >= w:
                nm = mask | ((1 << t_idx[v]) if v in t_idx else 0)
                st = (v, nm, fuel - w)
                if cost < dist.get(st, float("inf")):
                    dist[st] = cost
                    heapq.heappush(pq, (cost, v, nm, fuel - w))
    return -1
"""
        r0 = evaluate_code(fc[0], src0)
        self.assertTrue(r0["ok"], r0)

    def test_de_en_subjunctive_rubric_schema(self):
        from opencast_bench.comprehensive import check_rubric_ext
        c0, c1 = [c for c in generate("extreme", seed=2026, pairs=1) if c["family"] == "de_en_subjunctive"]
        ok0 = "The sensitively calibrated controller would not have shut down before 23.7 ms unless the node had possibly already been in bankruptcy."
        ok1 = "Der Dienst würde derzeit keine Warteschlange mit 23.7 Milliarden Ereignissen verarbeiten können, es sei denn, der Wiederholungspuffer würde letztlich geleert."
        self.assertTrue(all(check_rubric_ext(c0, ok0).values()), check_rubric_ext(c0, ok0))
        self.assertTrue(all(check_rubric_ext(c1, ok1).values()), check_rubric_ext(c1, ok1))


if __name__ == "__main__":
    unittest.main()
