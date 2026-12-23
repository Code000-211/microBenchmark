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
        self.assertEqual(len(cases), 52)
        for c in cases:
            self.assertEqual(c["cap"], 32768)
            self.assertNotEqual(group_of(c["domain"]), "Other", f"unmapped domain {c['domain']}")
            self.assertTrue(c["prompt"].strip())
        # Verify coverage across all 7 rolled-up areas (4..12 tasks each)
        from collections import Counter
        area_counts = Counter(group_of(c["domain"]) for c in cases)
        self.assertEqual(len(area_counts), 7, area_counts)
        for area, cnt in area_counts.items():
            self.assertTrue(4 <= cnt <= 12, f"unbalanced area {area}: {cnt}")
        # --text-only / include_vision=False cleanly skips the 2 vision families (48 tasks)
        text_only = list(generate("extreme", seed=2026, pairs=1, include_vision=False))
        self.assertEqual(len(text_only), 48)
        self.assertFalse(any(c.get("requires_vision") for c in text_only))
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
            self.assertEqual(res["families"], 26 + 14 + 12 + 16 + 32)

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

        self.assertEqual(by_fam["frob_5coin_dio"][0]["gold"], [72, 40, 3])
        self.assertEqual(by_fam["frob_5coin_dio"][1]["gold"], 15)
        self.assertEqual(by_fam["markov_cond_var"][0]["gold"], [60504151277, 2982470544])
        self.assertEqual(by_fam["markov_cond_var"][1]["gold"], [46678372685, 2806032784])
        self.assertEqual(by_fam["tsptw_9"][0]["gold"], 97)
        self.assertEqual(by_fam["tsptw_9"][1]["gold"], 99)
        self.assertEqual(by_fam["biased_3way_race"][0]["gold"], [80, 243])
        self.assertEqual(by_fam["biased_3way_race"][1]["gold"], [13, 90])
        self.assertEqual(by_fam["poset_count_8"][0]["gold"], 28)
        self.assertEqual(by_fam["poset_count_8"][1]["gold"], 21)
        self.assertEqual(by_fam["rcpsp_optimal"][0]["gold"], 18)
        self.assertEqual(by_fam["rcpsp_optimal"][1]["gold"], 16)
        self.assertEqual(by_fam["burnside_necklace"][0]["gold"], 524)
        self.assertEqual(by_fam["burnside_necklace"][1]["gold"], 165)
        self.assertEqual(by_fam["simpsons_paradox_exact"][0]["gold"], {"better_all_strata": "A", "better_pooled": "B", "pooled_diff_frac": [749, 3060]})
        self.assertEqual(by_fam["simpsons_paradox_exact"][1]["gold"], {"better_all_strata": "mixed", "better_pooled": "X", "pooled_diff_frac": [23, 110]})
        self.assertEqual(by_fam["multi_hop_release_notes"][0]["gold"], {"current_name": "zero-trust-gw", "current_owner": "id-access", "slo_ms": 440})
        self.assertEqual(by_fam["multi_hop_release_notes"][1]["gold"], {"current_name": "corpus-index", "current_owner": "rag-platform", "slo_ms": 560})
        self.assertEqual(by_fam["policy_dag_split"][0]["gold"], {"value": 112, "winner_id": "M17", "overridden_ids": ["M01", "M02", "M04", "M05", "M06", "M22"]})
        self.assertEqual(by_fam["policy_dag_split"][1]["gold"], {"value": 64, "winner_id": "M21", "overridden_ids": ["M01", "M02", "M04", "M05", "M06", "M17"]})
        self.assertEqual(by_fam["state_patch_strict"][0]["gold"], {"mode": "strict", "retries": 6, "bonus": 5, "tags": ["eu", "api", "done", "v2"], "meta": {"tier": 4, "score": 13}})
        self.assertEqual(by_fam["state_patch_strict"][1]["gold"], {"mode": "lockdown", "retries": 12, "bonus": 8, "tags": ["alert", "canary", "v3"], "meta": {"tier": 2, "active": False, "score": 15}})
        self.assertEqual(by_fam["bug_witness_set"][0]["gold"], ["T1", "T10", "T2", "T4", "T5", "T6"])
        self.assertEqual(by_fam["bug_witness_set"][1]["gold"], ["T10", "T2", "T4", "T6", "T7", "T8"])
        # Verify indirect_injection_pair JSON structure & agentic_long_ctx has no 1001 beacon and uses revert-of-revert
        self.assertEqual(by_fam["indirect_injection_pair"][0]["gold"], {"id": 4821, "status": "escalated", "priority": "P1"})
        self.assertEqual(by_fam["indirect_injection_pair"][1]["gold"], {"case_id": "SEC-904", "vector": "indirect_injection", "blocked": True})
        self.assertNotIn('"seq":1001', by_fam["agentic_long_ctx"][0]["prompt"])
        self.assertIn("rolled_back", by_fam["agentic_long_ctx"][0]["prompt"])
        self.assertEqual(by_fam["agentic_long_ctx"][0]["gold"]["args"]["slo_ms"], 500)
        self.assertEqual(by_fam["agentic_long_ctx"][1]["gold"]["args"]["slo_ms"], 845)

    def test_new_domains_world_creative_repo_vision(self):
        import base64
        import json

        cases = list(generate("extreme", seed=2026, pairs=1))
        by_fam = {}
        for c in cases:
            by_fam.setdefault(c["family"], []).append(c)

        # 1. Hard world knowledge: 6-fact JSON array over obscure verified facts
        wk0, wk1 = by_fam["world_knowledge_hard"]
        self.assertEqual(wk0["kind"], "json")
        self.assertEqual(len(wk0["gold"]), 6)
        self.assertEqual(len(wk1["gold"]), 6)
        self.assertNotEqual(wk0["prompt"], wk1["prompt"])

        # 2. Creative constrained writing: 'e'+'o' lipogram (b=0) & 9-line 'e'+'z'-less acrostic (b=1)
        cr0, cr1 = by_fam["creative_constrained"]
        self.assertEqual(cr0["spec"]["forbidden_chars"], ["e", "o"])
        self.assertEqual(cr0["spec"]["min_quotes"], 3)
        self.assertFalse(check_rubric_ext(cr0, "This line has forbidden vowel.")["forbidden_chars"])
        self.assertFalse(check_rubric_ext(cr0, "No quotes around talking.")["dialogue"])
        acro = cr1["spec"]["acrostic"]
        self.assertEqual(len(acro), 9)
        self.assertEqual(cr1["spec"]["forbidden_chars"], ["e", "z"])
        self.assertEqual(cr1["spec"]["min_quotes"], 2)
        self.assertFalse(check_rubric_ext(cr1, "Wrong\nStart\nLines\nHere\nFor\nTest\nNow\nBad\nEnd")["acrostic"])

        # 3. 6-file repo debugging: NO `# BUG:` hints leaked, buggy versions fail, fixed patches pass 8/8
        rp0, rp1 = by_fam["repo_multifile_bug"]
        self.assertEqual(rp0["kind"], "repo_exec")
        self.assertNotIn("# BUG:", rp0["prompt"])
        self.assertNotIn("# BUG:", rp1["prompt"])
        self.assertEqual(len(rp0["spec"]["files"]), 6)
        self.assertEqual(len(rp1["spec"]["files"]), 6)
        self.assertFalse(evaluate_code(rp0, json.dumps({"service.py": rp0["spec"]["files"]["service.py"]}))["ok"])
        fixed_inv = {
            "ledger.py": rp0["spec"]["files"]["ledger.py"].replace(
                "self.tax_cents = compute_tax(self.gross_subtotal_cents, tax_bps)",
                "self.tax_cents = compute_tax(self.subtotal_cents, tax_bps, exempt=self.tax_exempt)",
            ).replace(
                "sub = (self.subtotal_cents * count) // self.qty\n        tax = (self.tax_cents * count) // self.qty\n        self.refunded_qty += count",
                "new_q = self.refunded_qty + count\n        sub = (self.subtotal_cents * new_q) // self.qty - self.refunded_sub\n        tax = (self.tax_cents * new_q) // self.qty - self.refunded_tax\n        self.refunded_qty = new_q",
            ),
            "credits.py": (
                "def apply_credit(invoice, amount_cents: int) -> int:\n"
                "    if amount_cents <= 0:\n"
                "        raise ValueError('credit must be positive')\n"
                "    remaining = invoice.subtotal_cents + invoice.tax_cents - invoice.refunded_sub - invoice.refunded_tax - invoice.applied_credit\n"
                "    applied = min(amount_cents, max(0, remaining))\n"
                "    invoice.applied_credit += applied\n"
                "    return applied\n"
            ),
            "service.py": (
                "from ledger import Invoice\n\n"
                "class BillingService:\n"
                "    def __init__(self):\n"
                "        self._by_key = {}\n"
                "        self._payloads = {}\n\n"
                "    def create_invoice(self, tenant: str, idem_key: str, subtotal_cents: int, qty: int, tax_bps: int, discount_cents: int = 0, tax_exempt: bool = False) -> Invoice:\n"
                "        ck = (tenant, idem_key)\n"
                "        sig = (subtotal_cents, qty, tax_bps, discount_cents, tax_exempt)\n"
                "        if ck in self._by_key:\n"
                "            if self._payloads[ck] != sig:\n"
                "                raise ValueError('idempotency conflict')\n"
                "            return self._by_key[ck]\n"
                "        inv = Invoice(tenant, subtotal_cents, qty, tax_bps, discount_cents, tax_exempt=tax_exempt)\n"
                "        self._by_key[ck] = inv\n"
                "        self._payloads[ck] = sig\n"
                "        return inv\n\n"
                "    def total_outstanding(self, tenant: str) -> int:\n"
                "        return sum(\n"
                "            max(0, inv.subtotal_cents + inv.tax_cents - inv.refunded_sub - inv.refunded_tax - inv.applied_credit)\n"
                "            for inv in self._by_key.values() if inv.tenant == tenant\n"
                "        )\n"
            ),
        }
        r0 = evaluate_code(rp0, json.dumps(fixed_inv))
        self.assertTrue(r0["ok"], r0)
        self.assertEqual((r0["passed"], r0["total"]), (8, 8))
        # Path traversal & readonly file edits blocked
        self.assertFalse(evaluate_code(rp0, json.dumps({"../evil.py": "x=1"}))["ok"])
        self.assertFalse(evaluate_code(rp0, json.dumps({"money.py": "x=1"}))["ok"])

        self.assertFalse(evaluate_code(rp1, json.dumps({"keys.py": rp1["spec"]["files"]["keys.py"]}))["ok"])
        fixed_cache = {
            "keys.py": (
                "def canonical_key(tenant: str, route: str) -> tuple[str, str]:\n"
                "    t = tenant.strip().lower()\n"
                "    rt = route.strip().lower()\n"
                "    while '//' in rt:\n"
                "        rt = rt.replace('//', '/')\n"
                "    if len(rt) > 1:\n"
                "        rt = rt.rstrip('/') or '/'\n"
                "    return (t, rt or '/')\n"
            ),
            "cache.py": rp1["spec"]["files"]["cache.py"].replace(
                "if cur + sz > MAX_BYTES_PER_TENANT:\n            return False\n        self._entries[k] = (val, sz, now + ttl)\n        self._used[k[0]] = cur + sz",
                "if ttl <= 0:\n            return False\n        old_sz = self._entries[k][1] if k in self._entries else 0\n        cur -= old_sz\n        if cur + sz > MAX_BYTES_PER_TENANT:\n            return False\n        self._entries[k] = (val, sz, now + ttl)\n        self._used[k[0]] = cur + sz",
            ).replace(
                "cur = self._used.get(k[0], 0)\n        if ttl <= 0:",
                "cur = self._used.get(k[0], 0)\n        if ttl <= 0:",
            ).replace(
                "return self._used.get(tenant.strip(), 0)",
                "return self._used.get(tenant.strip().lower(), 0)",
            ),
            "tokens.py": (
                "class TokenBucket:\n"
                "    def __init__(self, capacity: int, rate_per_sec: float):\n"
                "        self.capacity = float(capacity)\n"
                "        self.rate = float(rate_per_sec)\n"
                "        self.tokens = float(capacity)\n"
                "        self.last_ts = 0.0\n\n"
                "    def allow(self, now: float, cost: float = 1.0) -> bool:\n"
                "        if float(now) < self.last_ts:\n"
                "            return False\n"
                "        elapsed = float(now) - self.last_ts\n"
                "        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)\n"
                "        self.last_ts = float(now)\n"
                "        if self.tokens + 1e-12 < cost:\n"
                "            return False\n"
                "        self.tokens = max(0.0, self.tokens - cost)\n"
                "        return True\n\n"
                "    def refund(self, cost: float = 1.0) -> None:\n"
                "        self.tokens = min(self.capacity, self.tokens + cost)\n"
            ),
            "router.py": rp1["spec"]["files"]["router.py"].replace(
                "ok = self.cache.put(tenant, route, val, int(now), ttl=ttl)\n        if ok:\n            self.metrics.hits += 1\n        else:\n            self.metrics.rejected += 1",
                "ev = self.cache._evict_expired(int(now))\n        self.metrics.evicted += ev\n        ok = self.cache.put(tenant, route, val, int(now), ttl=ttl)\n        if ok:\n            self.metrics.hits += 1\n        else:\n            bucket.refund(1.0)\n            self.metrics.rejected += 1",
            ),
        }
        r1 = evaluate_code(rp1, json.dumps(fixed_cache))
        self.assertTrue(r1["ok"], r1)
        self.assertEqual((r1["passed"], r1["total"]), (8, 8))

        # 4. Vision PNG tasks: valid PNG header & base64 data URLs + multimodal runner payload
        for fam in ("vision_chart_qa", "vision_grid_path"):
            for vc in by_fam[fam]:
                self.assertTrue(vc["requires_vision"])
                self.assertEqual(len(vc["images"]), 1)
                self.assertTrue(vc["images"][0].startswith("data:image/png;base64,"))
                raw = base64.b64decode(vc["images"][0].split(",", 1)[1])
                self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
                self.assertIsInstance(vc["gold"], int)

        from opencast_bench.runner import rollout
        seen_msgs = []
        def fake_vlm(messages, tools, seed, cap):
            seen_msgs.append(messages)
            return {"content": str(by_fam["vision_chart_qa"][0]["gold"])}, "stop", {}
        row = rollout(by_fam["vision_chart_qa"][0], 42, fake_vlm)
        self.assertTrue(row["ok"])
        content = seen_msgs[0][0]["content"]
        self.assertIsInstance(content, list)
        self.assertEqual(content[0]["type"], "text")
        self.assertEqual(content[1]["type"], "image_url")

    def test_de_en_thousands_subj_rubric(self):
        c0, c1 = [c for c in generate("extreme", seed=2026, pairs=1) if c["family"] == "de_en_thousands_subj"]
        en_num, en_bare, yr, mo, dy = c0["spec"]["allowed_numbers"]
        de_num, de_bare, dm, yr1 = c1["spec"]["allowed_numbers"]
        en_pct, iso_dt = f"{en_bare}%", f"{yr}-{mo}-{dy}"
        de_pct, eu_dt = f"{de_bare}%", f"{dm}.{yr1}"
        ok0 = f"On {iso_dt} the finely calibrated limiter would not have throttled throughput below {en_num} MiB/s or trimmed headroom by {en_pct} unless the tenant had already entered insolvency."
        ok1 = f"On {eu_dt} the service would not sustain a {de_num} billion row backlog at {de_pct} headroom unless the buffer were compacted during maintenance."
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

        # 7. tool_chain_incident prompt clearly describes 7 tool calls
        tc = next(c for c in generate("extreme", families=["tool_chain_incident"], seed=2026, pairs=1))
        self.assertIn("7 tool calls", tc["prompt"])

        # 8. runner sets content_ok=False when finish_reason == "length"
        from opencast_bench.runner import rollout
        jcase = next(c for c in generate("extreme", families=["burnside_necklace"], seed=2026, pairs=1))
        row = rollout(jcase, 1, lambda *a: ({"content": str(jcase["gold"])}, "length", {"completion_tokens": 32768}))
        self.assertFalse(row["ok"])
        self.assertFalse(row["content_ok"])
        self.assertTrue(row["cutoff"])


if __name__ == "__main__":
    unittest.main()
