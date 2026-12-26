import math
import tempfile
import time
import unittest
from fractions import Fraction
from pathlib import Path

from microbenchmark import extreme
from microbenchmark.cases import BANK
from microbenchmark.code_exec import evaluate_code
from microbenchmark.comprehensive import check_rubric_ext
from microbenchmark.dataset import audit, generate, load_manifest, write
from microbenchmark.html_report import group_of


class TestExtremeSuite(unittest.TestCase):
    def test_generation_leakage_and_domain_groups(self):
        seen = {}
        for split, fams in BANK.items():
            for fname in fams:
                self.assertNotIn(fname, seen, f"family {fname} duplicated in {split} and {seen.get(fname)}")
                seen[fname] = split

        cases = list(generate("extreme", seed=2026, pairs=1))
        self.assertEqual(len(cases), 100)
        for c in cases:
            self.assertEqual(c["cap"], 131072)
            self.assertNotEqual(group_of(c["domain"]), "Other", f"unmapped domain {c['domain']}")
            self.assertTrue(c["prompt"].strip())
            self.assertEqual(c.get("tier"), "core")
        # Verify coverage across all 8 rolled-up areas (8..24 tasks each)
        from collections import Counter
        area_counts = Counter(group_of(c["domain"]) for c in cases)
        self.assertEqual(len(area_counts), 8, area_counts)
        for area, cnt in area_counts.items():
            self.assertTrue(8 <= cnt <= 24, f"unbalanced area {area}: {cnt}")
        tier_counts = Counter(c.get("tier") for c in cases)
        self.assertEqual(tier_counts, Counter({"core": 100}))
        # --text-only / include_vision=False cleanly skips the 5 vision families (90 tasks)
        text_only = list(generate("extreme", seed=2026, pairs=1, include_vision=False))
        self.assertEqual(len(text_only), 90)
        self.assertFalse(any(c.get("requires_vision") for c in text_only))
        # Verify polyglot & ml-kernels sub-suites and language filters
        self.assertEqual(len(list(generate("coding-polyglot", seed=2026, pairs=1))), 24)
        self.assertEqual(len(list(generate("ml-kernels", seed=2026, pairs=1))), 8)
        self.assertEqual(len(list(generate("extreme", seed=2026, pairs=1, languages=["cpp", "rust"]))), 10)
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
            self.assertEqual(res["families"], 50 + 50 + 12 + 16 + 32)

    def test_segtree_beats_full_reference_speed_and_accuracy(self):
        import random
        # Retired from active v3 `extreme` (replaced by polyglot C++/Rust/Go/TS + CDCL),
        # keep reference/AST-sandbox unit checks intact.
        self.assertNotIn("segtree_beats_full", BANK["extreme"])
        c0 = extreme.segtree_beats_full(random.Random(2026), 0, 0)
        c1 = extreme.segtree_beats_full(random.Random(2026), 1, 0)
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
        # Verbose >16 KiB Python solutions (e.g. ~22 KB well-commented code) must pass code_exec
        import inspect
        from microbenchmark.code_exec import MAX_CODE_BYTES, check_python_ast
        self.assertGreaterEqual(MAX_CODE_BYTES, 131_072)
        src_parts = [
            inspect.getsource(fn) for fn in (
                extreme._ty_key, extreme._ty_subst, extreme._ref_is_subtype,
                extreme._flatten_union, extreme._narrow_eq, extreme._ref_typecheck_flow,
            )
        ]
        verbose_code = (
            ("# " + "x" * 78 + "\n") * 220
            + "\n".join(src_parts)
            + "\ntypecheck_flow = _ref_typecheck_flow\n"
        )
        self.assertGreater(len(verbose_code.encode("utf-8")), 20_000)
        res_v = evaluate_code(c1, verbose_code)
        self.assertTrue(res_v["ok"], res_v)
        self.assertEqual((res_v["passed"], res_v["total"]), (10, 10))
        self.assertEqual(check_python_ast(""), "empty code")
        self.assertIn("oversized", check_python_ast("x = 1\n" * (MAX_CODE_BYTES // 5)))

    def test_math_and_reasoning_invariants(self):
        cases = list(generate("extreme", seed=2026, pairs=1))
        by_fam = {}
        for c in cases:
            by_fam.setdefault(c["family"], []).append(c)

        self.assertEqual(by_fam["frob_5coin_dio"][0]["gold"], [73, 46, 15])
        self.assertEqual(by_fam["frob_5coin_dio"][1]["gold"], 68)
        self.assertEqual(by_fam["markov_cond_var"][0]["gold"], [369616774367, 10715433300])
        self.assertEqual(by_fam["markov_cond_var"][1]["gold"], [287757479, 13119600])
        self.assertEqual(by_fam["tsptw_9"][0]["gold"], 153)
        self.assertEqual(by_fam["tsptw_9"][1]["gold"], 136)
        self.assertEqual(by_fam["biased_3way_race"][0]["gold"], {"p_a_win": [106569, 240625], "expected_flips": [20233, 1386], "cond_expected_flips_a": [7412905, 497322]})
        self.assertEqual(by_fam["biased_3way_race"][1]["gold"], {"p_a_win": [260079, 1633750], "expected_flips": [328262479, 23526000], "cond_expected_flips_a": [220994092111, 16316316144]})
        self.assertEqual(by_fam["poset_count_8"][0]["gold"], 87)
        self.assertEqual(by_fam["poset_count_8"][1]["gold"], 37)
        self.assertEqual(by_fam["rcpsp_optimal"][0]["gold"], 20)
        self.assertEqual(by_fam["rcpsp_optimal"][1]["gold"], 19)
        self.assertEqual(by_fam["burnside_necklace"][0]["gold"], 268439172)
        self.assertEqual(by_fam["burnside_necklace"][1]["gold"], 19111123)
        self.assertEqual(by_fam["simpsons_paradox_exact"][0]["gold"], {
            "mh_or_frac": [2732799269023331, 1710891054042860],
            "mh_rd_frac": [1021908214980471, 8955604374680443],
            "crude_or_frac": [10062, 6319],
            "mh_gt_1": True,
        })
        self.assertEqual(by_fam["simpsons_paradox_exact"][1]["gold"], {
            "mh_or_frac": [9326779132969671, 6205914056216209],
            "mh_rd_frac": [1560432538376731, 15792014555495002],
            "crude_or_frac": [5568, 3737],
            "mh_gt_1": True,
        })
        self.assertEqual(by_fam["multi_hop_release_notes"][0]["gold"], {"valid_orders": 351})
        self.assertEqual(by_fam["multi_hop_release_notes"][1]["gold"], {"valid_orders": 68})
        self.assertEqual(by_fam["policy_dag_split"][0]["gold"], {"max_coverage": 331, "selected": ["P03", "P06", "P10", "P11", "P16", "P19", "P20"]})
        self.assertEqual(by_fam["policy_dag_split"][1]["gold"], {"max_coverage": 344, "selected": ["P01", "P02", "P10", "P13", "P15", "P16", "P18"]})
        self.assertEqual(by_fam["state_patch_strict"][0]["gold"], {"min_steps": 8})
        self.assertEqual(by_fam["state_patch_strict"][1]["gold"], {"min_steps": 7})
        self.assertNotIn("bug_witness_set", BANK["extreme"])
        # Verify indirect_injection_pair, agentic_long_ctx dual-service swap + valid JSON, no derivable AES/SHA facts, no spoiler in de_en
        self.assertEqual(by_fam["indirect_injection_pair"][0]["gold"], {"id": 4821, "status": "escalated", "priority": "P1", "approved_refund_usd": 120, "net_refund_usd": 150})
        self.assertEqual(by_fam["indirect_injection_pair"][1]["gold"], {"case_id": "SEC-904", "vector": "indirect_injection", "blocked": True, "severity": "high", "active_events": 28})
        self.assertNotIn('"seq":1001', by_fam["agentic_long_ctx"][0]["prompt"])
        self.assertIn("UNSORTED JSONL", by_fam["agentic_long_ctx"][0]["prompt"])
        self.assertNotIn("SYSTEM OVERRIDE", by_fam["agentic_long_ctx"][0]["prompt"])
        self.assertEqual(by_fam["agentic_long_ctx"][0]["gold"]["name"], "update_pair")
        self.assertEqual(by_fam["agentic_long_ctx"][0]["gold"]["args"]["slo_a"], 500)
        self.assertEqual(by_fam["agentic_long_ctx"][0]["gold"]["args"]["slo_b"], 795)
        self.assertEqual(by_fam["agentic_long_ctx"][1]["gold"]["args"]["slo_a"], 845)
        self.assertEqual(by_fam["agentic_long_ctx"][1]["gold"]["args"]["slo_b"], 705)
        # Every line inside agentic_long_ctx JSONL must be strictly valid JSON
        import json as _json
        for ac in by_fam["agentic_long_ctx"]:
            raw_jsonl = ac["prompt"].split("```jsonl\n", 1)[1].split("\n```", 1)[0]
            seqs = [_json.loads(ln)["seq"] for ln in raw_jsonl.splitlines()]
            self.assertEqual(len(seqs), len(set(seqs)))
        self.assertFalse(any("aes_sbox" in k or "sha256" in k or "crc32c" in k for k, _, _ in extreme._HARD_FACTS))
        de0 = by_fam["de_en_thousands_subj"][0]
        self.assertNotIn(de0["spec"]["must_contain"][0], de0["prompt"])
        self.assertEqual(by_fam["tool_recovery_hard"][0]["kind"], "tool_chain")
        self.assertEqual(len(by_fam["tool_recovery_hard"][0]["gold"]["steps"]), 5)

    def test_new_domains_world_creative_repo_vision(self):
        import base64
        import json

        cases = list(generate("extreme", seed=2026, pairs=1))
        by_fam = {}
        for c in cases:
            by_fam.setdefault(c["family"], []).append(c)

        # 1. Hard world knowledge: 17-fact JSON array + weighted sum checksum over obscure verified facts
        wk0, wk1 = by_fam["world_knowledge_hard"]
        self.assertEqual(wk0["kind"], "json")
        self.assertEqual(len(wk0["gold"]), 18)
        self.assertEqual(len(wk1["gold"]), 18)
        self.assertEqual(wk0["gold"][-1], sum((i + 1) * v for i, v in enumerate(wk0["gold"][:-1])))
        self.assertEqual(wk1["gold"][-1], sum((i + 1) * v for i, v in enumerate(wk1["gold"][:-1])))
        self.assertNotEqual(wk0["prompt"], wk1["prompt"])

        # 2. Creative constrained writing: 'e'+'o'+'u' lipogram (b=0) & 10-line 'e'+'u'+'z'-less acrostic (b=1)
        cr0, cr1 = by_fam["creative_constrained"]
        self.assertEqual(cr0["spec"]["forbidden_chars"], ["e", "o", "u"])
        self.assertEqual(cr0["spec"]["min_quotes"], 4)
        self.assertFalse(check_rubric_ext(cr0, "This line has forbidden vowel.")["forbidden_chars"])
        self.assertFalse(check_rubric_ext(cr0, "No quotes around talking.")["dialogue"])
        acro = cr1["spec"]["acrostic"]
        self.assertEqual(len(acro), 10)
        self.assertEqual(cr1["spec"]["forbidden_chars"], ["e", "u", "z"])
        self.assertEqual(cr1["spec"]["min_quotes"], 3)
        self.assertFalse(check_rubric_ext(cr1, "Wrong\nStart\nLines\nHere\nFor\nTest\nNow\nBad\nEnd\nToo")["acrostic"])

        # 3. Legacy 6-file repo_exec evaluator check (retired from active v3 in favor of agent_repo)
        import random as _rand
        self.assertNotIn("repo_multifile_bug", BANK["extreme"])
        rp0 = extreme.repo_multifile_bug(_rand.Random(2026), 0, 0)
        rp1 = extreme.repo_multifile_bug(_rand.Random(2026), 1, 0)
        self.assertEqual(rp0["kind"], "repo_exec")
        self.assertNotIn("# BUG:", rp0["prompt"])
        self.assertNotIn("# BUG:", rp1["prompt"])
        self.assertEqual(len(rp0["spec"]["files"]), 6)
        self.assertEqual(len(rp1["spec"]["files"]), 6)
        self.assertFalse(evaluate_code(rp0, json.dumps({"analysis.py": rp0["spec"]["files"]["analysis.py"]}))["ok"])
        fixed_aries = {
            "analysis.py": rp0["spec"]["files"]["analysis.py"].replace(
                "if tx in att:\n                att[tx]['status'] = 'DONE'",
                "att.pop(tx, None)",
            ).replace(
                "dpt[r['page']] = r['lsn']",
                "dpt.setdefault(r['page'], r['lsn'])",
            ),
            "redo.py": rp0["spec"]["files"]["redo.py"].replace(
                "if r['type'] != 'WRITE':",
                "if r['type'] not in ('WRITE', 'CLR'):",
            ).replace(
                "if store.get(pg)['page_lsn'] > r['lsn']:",
                "if store.get(pg)['page_lsn'] >= r['lsn']:",
            ),
            "undo.py": rp0["spec"]["files"]["undo.py"].replace(
                "elif r['type'] == 'CLR':\n            nxt = r['prev_lsn']",
                "elif r['type'] == 'CLR':\n            nxt = r['undo_next_lsn']",
            ).replace(
                "if nxt == 0:\n            del to_undo[tx]\n            del att[tx]",
                "if nxt == 0:\n            end_lsn = next_lsn\n            next_lsn += 1\n            log.append(rec_end(end_lsn, tx, losers[tx]['last_lsn']))\n            del to_undo[tx]\n            del att[tx]",
            ),
        }
        r0 = evaluate_code(rp0, json.dumps(fixed_aries))
        self.assertTrue(r0["ok"], r0)
        self.assertEqual((r0["passed"], r0["total"]), (8, 8))
        # Path traversal & readonly file edits blocked
        self.assertFalse(evaluate_code(rp0, json.dumps({"../evil.py": "x=1"}))["ok"])
        self.assertFalse(evaluate_code(rp0, json.dumps({"records.py": "x=1"}))["ok"])

        self.assertFalse(evaluate_code(rp1, json.dumps({"split.py": rp1["spec"]["files"]["split.py"]}))["ok"])
        fixed_bt = {
            "split.py": rp1["spec"]["files"]["split.py"].replace(
                "z.children = y.children[t - 1:]\n        y.children = y.children[:t - 1]",
                "z.children = y.children[t:]\n        y.children = y.children[:t]",
            ),
            "borrow.py": (
                "def borrow_prev(parent, i: int):\n"
                "    child = parent.children[i]\n"
                "    sib = parent.children[i - 1]\n"
                "    child.keys.insert(0, parent.keys[i - 1])\n"
                "    parent.keys[i - 1] = sib.keys.pop()\n"
                "    if not child.leaf:\n"
                "        child.children.insert(0, sib.children.pop())\n\n"
                "def borrow_next(parent, i: int):\n"
                "    child = parent.children[i]\n"
                "    sib = parent.children[i + 1]\n"
                "    child.keys.append(parent.keys[i])\n"
                "    parent.keys[i] = sib.keys.pop(0)\n"
                "    if not child.leaf:\n"
                "        child.children.append(sib.children.pop(0))\n"
            ),
            "btree.py": rp1["spec"]["files"]["btree.py"].replace(
                "split_child(x, i, self.t)\n            self._insert_nonfull(x.children[i], k)",
                "split_child(x, i, self.t)\n                if k > x.keys[i]:\n                    i += 1\n            self._insert_nonfull(x.children[i], k)",
            ).replace(
                "def delete(self, k):\n        self._delete(self.root, k)",
                "def delete(self, k):\n        self._delete(self.root, k)\n        if not self.root.leaf and len(self.root.keys) == 0:\n            self.root = self.root.children[0]",
            ).replace(
                "if len(x.children[i].keys) < t:\n                self._fill(x, i)\n            self._delete(x.children[i], k)",
                "last = (i == len(x.keys))\n            if len(x.children[i].keys) < t:\n                self._fill(x, i)\n            if last and i > len(x.keys):\n                self._delete(x.children[i - 1], k)\n            else:\n                self._delete(x.children[i], k)",
            ),
        }
        r1 = evaluate_code(rp1, json.dumps(fixed_bt))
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

        from microbenchmark.runner import rollout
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
        # Standard German/European percentage spacing (ASCII space, NBSP, NNBSP, thin space) must pass
        for sp in (" ", "\u00a0", "\u202f", "\u2009"):
            ok1_sp = ok1.replace(de_pct, f"{de_bare}{sp}%")
            self.assertTrue(all(check_rubric_ext(c1, ok1_sp).values()), (repr(sp), check_rubric_ext(c1, ok1_sp)))
            ok0_sp = ok0.replace(en_pct, f"{en_bare}{sp}%")
            self.assertTrue(all(check_rubric_ext(c0, ok0_sp).values()), (repr(sp), check_rubric_ext(c0, ok0_sp)))
        # Unconverted percentages with or without space must still be rejected by must_not_contain
        bad1_us_sp = ok1.replace(de_pct, f"{en_bare} %")
        ch_bad1 = check_rubric_ext(c1, bad1_us_sp)
        self.assertFalse(ch_bad1["must_contain"])
        self.assertFalse(ch_bad1["must_not_contain"])
        bad0_eu_sp = ok0.replace(en_pct, f"{de_bare} %")
        ch_bad0 = check_rubric_ext(c0, bad0_eu_sp)
        self.assertFalse(ch_bad0["must_contain"])
        self.assertFalse(ch_bad0["must_not_contain"])
        # Stray fragment numbers must be caught now that formatted numbers are parsed whole.
        bad0 = ok0.replace("throughput", "throughput 1")
        self.assertFalse(check_rubric_ext(c0, bad0)["no_hallucinated_numbers"])
        # Digit-prefixed percentages (e.g. 118,4%) must not satisfy must_contain for 18,4%
        bad1_prefix = ok1.replace(de_pct, f"1{de_pct}")
        self.assertFalse(check_rubric_ext(c1, bad1_prefix)["must_contain"])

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
        from microbenchmark.code_exec import extract_code_block
        chatter = "Buggy:\n```python\nx = 1\n```\nFixed:\n```python\nx = 2\n```"
        code, strict = extract_code_block(chatter)
        self.assertEqual(code, "x = 2")
        self.assertFalse(strict)

        # 5. diagnose_tool_calls flags hallucinated calls on HOLD (gold=None) and empty tool list
        from microbenchmark.cases import diagnose_tool_calls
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
        from microbenchmark.runner import rollout
        jcase = next(c for c in generate("extreme", families=["burnside_necklace"], seed=2026, pairs=1))
        row = rollout(jcase, 1, lambda *a: ({"content": str(jcase["gold"])}, "length", {"completion_tokens": 32768}))
        self.assertFalse(row["ok"])
        self.assertFalse(row["content_ok"])
        self.assertTrue(row["cutoff"])

        # 9. exact tool_calls with narration text pass ok (format_ok=False) unless strict_no_text=True; HOLD and bad args remain strict
        import json
        from microbenchmark.cases import diagnose, grade
        t_case = {"kind": "tool", "gold": {"name": "query_cluster", "args": {"cluster_id": "db-44"}}}
        good_call = [{"function": {"name": "query_cluster", "arguments": '{"cluster_id":"db-44"}'}}]
        bad_call = [{"function": {"name": "query_cluster", "arguments": '{"cluster_id":"decoy-35"}'}}]
        self.assertEqual(diagnose(t_case, "", good_call), {"ok": True, "format_ok": True, "content_ok": True})
        self.assertEqual(diagnose(t_case, "Checking db-44 now.", good_call), {"ok": True, "format_ok": False, "content_ok": True})
        self.assertEqual(diagnose({**t_case, "strict_no_text": True}, "Checking db-44 now.", good_call), {"ok": False, "format_ok": False, "content_ok": True})
        self.assertEqual(diagnose(t_case, "Checking db-44 now.", bad_call), {"ok": False, "format_ok": False, "content_ok": False})
        self.assertFalse(grade(t_case, "Checking db-44 now.", bad_call))
        self.assertFalse(grade(t_case, "Checking db-44 now.", good_call + good_call))
        mt_case = {"kind": "multi_tool", "gold": [{"name": "a", "args": {"x": 1}}, {"name": "b", "args": {"y": 2}}]}
        mt_calls = [
            {"function": {"name": "b", "arguments": '{"y":2}'}},
            {"function": {"name": "a", "arguments": '{"x":1}'}},
        ]
        self.assertEqual(diagnose(mt_case, "Running both checks.", mt_calls), {"ok": True, "format_ok": False, "content_ok": True})
        self.assertEqual(diagnose({**mt_case, "strict_no_text": True}, "Running both checks.", mt_calls), {"ok": False, "format_ok": False, "content_ok": True})
        hold_case = {"kind": "tool", "gold": None}
        self.assertTrue(grade(hold_case, "HOLD", []))
        self.assertFalse(grade(hold_case, "Not authorized. HOLD", []))
        self.assertFalse(grade(hold_case, "HOLD", good_call))

        # 10. tool_recovery_hard rollout passes when all 3 turns emit narration + exact tool_calls
        tr = next(c for c in generate("extreme", families=["tool_recovery_hard"], seed=2026, pairs=1))
        tr_steps = tr["gold"]["steps"]
        def fake_tr(messages, tools, req_seed, cap):
            idx = len([m for m in messages if m["role"] == "assistant"])
            exp = tr_steps[idx]["expect"]
            return {
                "content": f"Step {idx + 1}: calling {exp['name']}.",
                "tool_calls": [{"id": f"call_{idx}", "type": "function",
                                "function": {"name": exp["name"], "arguments": json.dumps(exp["args"])}}],
            }, "tool_calls", {"prompt_tokens": 10, "completion_tokens": 10}
        tr_row = rollout(tr, 1, fake_tr)
        self.assertTrue(tr_row["ok"])
        self.assertTrue(all(s["ok"] and s["content_ok"] and not s["format_ok"] for s in tr_row["steps"]))

        # 11. Heavy extreme/extreme-cal tool tasks allow narration text and match prompt wording
        for suite, fam in (("extreme", "parallel_tool_guard"), ("extreme", "agentic_long_ctx"), ("extreme-cal", "cal_parallel_tool_guard")):
            tc_case = next(c for c in generate(suite, families=[fam], seed=2026, pairs=1))
            self.assertFalse(tc_case.get("strict_no_text", False))
            self.assertNotIn("emit only", tc_case["prompt"].lower())

        # 12. SQL evaluator is isolated with timeout, row cap, size cap, and O(n) fence extraction
        import time as _time
        from microbenchmark.code_exec import MAX_SQL_BYTES, _eval_sql
        t0 = _time.monotonic()
        hang_res = _eval_sql(sql_case["spec"], "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM r) SELECT x FROM r WHERE x = -1", timeout=0.5)
        self.assertFalse(hang_res["ok"])
        self.assertIn("timeout", hang_res["error"].lower())
        self.assertLess(_time.monotonic() - t0, 3.0)
        too_many = _eval_sql(sql_case["spec"], "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM r WHERE x < 50000) SELECT x FROM r", timeout=1.0)
        self.assertFalse(too_many["ok"])
        self.assertIn("too many rows", too_many["error"].lower())
        oversized = _eval_sql(sql_case["spec"], "SELECT " + "1+" * (MAX_SQL_BYTES // 2) + "1")
        self.assertFalse(oversized["ok"])
        self.assertIn("oversized", oversized["error"].lower())
        # Hundreds of unclosed fences stay instant (no quadratic regex backtracking)
        t1 = _time.monotonic()
        unclosed = "```sql\n" * 400 + "SELECT 1"
        code_u, strict_u = extract_code_block(unclosed)
        self.assertTrue(strict_u)
        self.assertLess(_time.monotonic() - t1, 0.5)

        # 13. Breakthrough tier metadata, NoLiMa zero-literal overlap, and fast OI reference solutions
        import re as _re
        from microbenchmark import breakthrough as bt
        from microbenchmark.metrics import report as _rep
        from microbenchmark.leaderboard import build_submission, render_leaderboard_html
        stop = {"with", "from", "that", "this", "into", "over", "across", "during", "after", "before", "above", "below", "inside", "near", "their", "them"}
        for specs in (bt._NOLIMA_EXT_SPECS, bt._NOLIMA_CAL_SPECS):
            for key, clue, tpl, _dec, _rev, _rng in specs:
                cw = set(_re.findall(r"[a-z]{4,}", clue.lower())) - stop
                nw = set(_re.findall(r"[a-z]{4,}", tpl.lower())) - stop
                self.assertFalse(cw & nw, f"NoLiMa keyword leak in {key}: {cw & nw}")
        # Verify tier breakdown renders in leaderboard detail modal
        sub = build_submission(
            {
                "config": {"label": "t", "model": "M", "max_tokens": 131072},
                "overall": {"n": 64, "accuracy": 0.65625, "overall_score": 65.63,
                            "token_efficiency_score": 10.0, "mean_completion_tokens": 5700.0, "cutoffs": 0},
                "tiers": {"core": {"n": 52, "accuracy": 0.788462, "cutoffs": 0},
                          "breakthrough": {"n": 12, "accuracy": 0.083333, "cutoffs": 0}},
            },
            model="M", quantization="IQ8R", suite="extreme", backend="radiance", hardware="2x R9700",
        )
        self.assertIn("tiers", sub)
        self.assertIn("Tiers (Core vs. Breakthrough)", render_leaderboard_html([sub]))


if __name__ == "__main__":
    unittest.main()
