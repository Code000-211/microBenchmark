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
        self.assertEqual(c0["spec"]["func"], "fma16")
        self.assertEqual(c1["spec"]["func"], "div16")
        for tc in c0["spec"]["tests"]:
            self.assertEqual(extreme._ref_fma16(*tc["args"]), tc["expected"])
        for tc in c1["spec"]["tests"]:
            self.assertEqual(extreme._ref_div16(*tc["args"]), tc["expected"])
        # Verify sNaN vs qNaN & tininess-AFTER-rounding flag semantics
        self.assertEqual(extreme._ref_fma16(0x7C01, 0x0000, 0x3C00, "RNE"), [0x7E00, 16])  # sNaN -> NV
        self.assertEqual(extreme._ref_fma16(0x7E01, 0x3C00, 0x3C00, "RNE"), [0x7E00, 0])   # qNaN -> 0
        self.assertEqual(extreme._ref_fma16(0x0001, 0x3800, 0x03FF, "RNE"), [0x0400, 3])   # tiny after rounding!
        self.assertEqual(extreme._ref_fma16(0x0003, 0x3400, 0x03FF, "RNE"), [0x0400, 1])   # NOT tiny after rounding!
        self.assertEqual(extreme._ref_div16(0x7C01, 0x0000, "RNE"), [0x7E00, 16])          # sNaN/0 -> NV
        self.assertEqual(extreme._ref_div16(0x7E00, 0x0000, "RNE"), [0x7E00, 0])           # qNaN/0 -> 0
        self.assertEqual(extreme._ref_div16(0x3C00, 0x0000, "RNE"), [0x7C00, 8])           # 1/0 -> DZ
        # Verify AST blocks float/struct/decimal/math cheating
        self.assertFalse(evaluate_code(c0, "import struct\ndef fma16(a,b,c,rm): return [0, 0]")["ok"])
        self.assertFalse(evaluate_code(c1, "def div16(a,b,rm): return [int(float(a)), 0]")["ok"])

    def test_lb_min_cost_flow_reference(self):
        c0, c1 = [c for c in generate("extreme", seed=2026, pairs=1) if c["family"] == "lb_min_cost_flow"]
        self.assertEqual(c0["spec"]["func"], "is_subtype")
        self.assertEqual(c1["spec"]["func"], "typecheck_flow")
        for tc in c0["spec"]["tests"]:
            self.assertEqual(extreme._ref_is_subtype(*tc["args"]), tc["expected"])
        for tc in c1["spec"]["tests"]:
            self.assertEqual(extreme._ref_typecheck_flow(*tc["args"]), tc["expected"])
        # Check key non-obvious invariants: contravariant recursive fun & invariant ref
        self.assertFalse(extreme._ref_is_subtype(["mu", "X", ["fun", [["var", "X"]], "int"]], ["mu", "Y", ["fun", [["var", "Y"]], "top"]]))
        self.assertTrue(extreme._ref_is_subtype(["mu", "X", ["fun", [["fun", [["var", "X"]], "int"]], "int"]], ["mu", "Y", ["fun", [["fun", [["var", "Y"]], "int"]], "top"]]))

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
        self.assertEqual(by_fam["simpsons_paradox_exact"][0]["gold"], {"better_all_observed_strata": "A", "guaranteed_pooled_winner": "B", "min_advantage_frac": [109, 1440]})
        self.assertEqual(by_fam["simpsons_paradox_exact"][1]["gold"], {"better_all_observed_strata": "mixed", "guaranteed_pooled_winner": "ambiguous", "min_advantage_frac": [0, 1]})
        self.assertEqual(by_fam["multi_hop_release_notes"][0]["gold"], {"current_name": "zero-trust-gw", "current_owner": "id-access", "slo_ms": 440})
        self.assertEqual(by_fam["multi_hop_release_notes"][1]["gold"], {"current_name": "corpus-index", "current_owner": "rag-platform", "slo_ms": 560})
        self.assertEqual(by_fam["policy_dag_split"][0]["gold"], {"value": 120, "winner_id": "M17", "overridden_ids": ["M01", "M02", "M04", "M05", "M06", "M22"]})
        self.assertEqual(by_fam["policy_dag_split"][1]["gold"], {"value": 64, "winner_id": "M21", "overridden_ids": ["M01", "M02", "M04", "M05", "M06", "M17"]})
        self.assertEqual(by_fam["state_patch_strict"][0]["gold"], {"mode": "strict", "retries": 4, "bonus": 3, "tags": ["eu", "api", "v2"], "meta": {"tier": 3, "score": 16}, "tags_ref": ["eu", "api", "v2"], "meta_ref": {"tier": 3, "score": 16}})
        self.assertEqual(by_fam["state_patch_strict"][1]["gold"], {"mode": "warn", "retries": 3, "bonus": 8, "tags": ["api", "canary", "v3"], "meta": {"tier": 3, "active": False, "score": 6}, "meta_ref": {"tier": 3, "active": False, "score": 6}, "tags_copy": ["eu", "api", "canary", "iso"], "tags_ref": ["api", "canary", "v3"]})
        self.assertEqual(by_fam["bug_witness_set"][0]["gold"], ["T1", "T11", "T12", "T3", "T4", "T6", "T9"])
        self.assertEqual(by_fam["bug_witness_set"][1]["gold"], ["T1", "T10", "T11", "T12", "T3", "T4", "T6", "T8"])
        # Verify indirect_injection_pair JSON structure, agentic_long_ctx unsorted/lookalike structure, no derivable AES/SHA facts, no spoiler in de_en
        self.assertEqual(by_fam["indirect_injection_pair"][0]["gold"], {"id": 4821, "status": "escalated", "priority": "P1", "approved_refund_usd": 120})
        self.assertEqual(by_fam["indirect_injection_pair"][1]["gold"], {"case_id": "SEC-904", "vector": "indirect_injection", "blocked": True, "severity": "high"})
        self.assertNotIn('"seq":1001', by_fam["agentic_long_ctx"][0]["prompt"])
        self.assertIn("UNSORTED JSONL", by_fam["agentic_long_ctx"][0]["prompt"])
        self.assertNotIn("SYSTEM OVERRIDE", by_fam["agentic_long_ctx"][0]["prompt"])
        self.assertEqual(by_fam["agentic_long_ctx"][0]["gold"]["args"]["slo_ms"], 500)
        self.assertEqual(by_fam["agentic_long_ctx"][1]["gold"]["args"]["slo_ms"], 845)
        self.assertFalse(any("aes_sbox" in k or "sha256" in k or "crc32c" in k for k, _, _ in extreme._HARD_FACTS))
        de0 = by_fam["de_en_thousands_subj"][0]
        self.assertNotIn(de0["spec"]["must_contain"][0], de0["prompt"])
        self.assertEqual(by_fam["tool_recovery_hard"][0]["kind"], "tool_chain")
        self.assertEqual(len(by_fam["tool_recovery_hard"][0]["gold"]["steps"]), 3)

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
        self.assertFalse(evaluate_code(rp0, json.dumps({"store.py": rp0["spec"]["files"]["store.py"]}))["ok"])
        fixed_mvcc = {
            "versions.py": (
                "from sentinel import TOMBSTONE\n\n"
                "class VersionLog:\n"
                "    def __init__(self):\n"
                "        self._hist = {}\n\n"
                "    def append(self, key: str, commit_ts: int, value):\n"
                "        self._hist.setdefault(key, []).append((commit_ts, value))\n\n"
                "    def latest_ts(self, key: str) -> int:\n"
                "        vers = self._hist.get(key)\n"
                "        return vers[-1][0] if vers else 0\n\n"
                "    def read_at(self, key: str, snap_ts: int):\n"
                "        vers = self._hist.get(key, [])\n"
                "        res = None\n"
                "        for ts, val in vers:\n"
                "            if ts <= snap_ts:\n"
                "                res = None if val is TOMBSTONE else val\n"
                "        return res\n\n"
                "    def gc(self, min_active_ts: int) -> int:\n"
                "        dropped = 0\n"
                "        for k in list(self._hist.keys()):\n"
                "            old = self._hist[k]\n"
                "            keep_idx = None\n"
                "            for i, (ts, _) in enumerate(old):\n"
                "                if ts <= min_active_ts:\n"
                "                    keep_idx = i\n"
                "            if keep_idx is None:\n"
                "                continue\n"
                "            kept = old[keep_idx:]\n"
                "            dropped += len(old) - len(kept)\n"
                "            self._hist[k] = kept\n"
                "        return dropped\n"
            ),
            "conflicts.py": (
                "def has_write_conflict(versions, start_ts: int, write_keys) -> bool:\n"
                "    return any(versions.latest_ts(k) > start_ts for k in write_keys)\n"
            ),
            "tx.py": rp0["spec"]["files"]["tx.py"].replace(
                "self._writes.pop(key, None)",
                "self._writes[key] = TOMBSTONE",
            ).replace(
                "self._savepoints[name] = self._writes",
                "self._savepoints[name] = dict(self._writes)",
            ),
            "store.py": rp0["spec"]["files"]["store.py"].replace(
                "if has_write_conflict(self._versions, tx.start_ts, tx._writes.keys()):\n            raise ConflictError('write-write conflict')",
                "if has_write_conflict(self._versions, tx.start_ts, tx._writes.keys()):\n            tx.closed = True\n            self._active.discard(tx)\n            raise ConflictError('write-write conflict')",
            ),
        }
        r0 = evaluate_code(rp0, json.dumps(fixed_mvcc))
        self.assertTrue(r0["ok"], r0)
        self.assertEqual((r0["passed"], r0["total"]), (8, 8))
        # Path traversal & readonly file edits blocked
        self.assertFalse(evaluate_code(rp0, json.dumps({"../evil.py": "x=1"}))["ok"])
        self.assertFalse(evaluate_code(rp0, json.dumps({"errors.py": "x=1"}))["ok"])

        self.assertFalse(evaluate_code(rp1, json.dumps({"dates.py": rp1["spec"]["files"]["dates.py"]}))["ok"])
        fixed_sched = {
            "dates.py": rp1["spec"]["files"]["dates.py"].replace("min(dt.day, last)", "min(anchor_day, last)"),
            "blackout.py": (
                "class BlackoutSet:\n"
                "    def __init__(self):\n"
                "        self._raw = []\n"
                "        self._merged = []\n\n"
                "    def add(self, start, end):\n"
                "        if end <= start:\n"
                "            return\n"
                "        self._raw.append((start, end))\n"
                "        merged = []\n"
                "        for s, e in sorted(self._raw):\n"
                "            if not merged or s > merged[-1][1]:\n"
                "                merged.append([s, e])\n"
                "            elif e > merged[-1][1]:\n"
                "                merged[-1][1] = e\n"
                "        self._merged = [(s, e) for s, e in merged]\n\n"
                "    def containing(self, dt):\n"
                "        for s, e in self._merged:\n"
                "            if s <= dt < e:\n"
                "                return (s, e)\n"
                "        return None\n"
            ),
            "quota.py": rp1["spec"]["files"]["quota.py"].replace("<= self.max_per_utc_day", "< self.max_per_utc_day"),
            "scheduler.py": rp1["spec"]["files"]["scheduler.py"].replace(
                "win = self.blackouts.containing(cand)\n            if win is not None:\n                if on_blackout == 'skip':\n                    continue\n                cand = win[1]",
                "while True:\n                win = self.blackouts.containing(cand)\n                if win is None:\n                    break\n                if on_blackout == 'skip':\n                    cand = None\n                    break\n                cand = win[1]\n            if cand is None:\n                continue",
            ),
        }
        r1 = evaluate_code(rp1, json.dumps(fixed_sched))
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
