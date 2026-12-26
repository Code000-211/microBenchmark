"""Tests for the hard short comprehensive suite, diagnostics, and isolated code/SQL evaluator."""
import tempfile
import unittest
from pathlib import Path

from microbenchmark.cases import BANK, diagnose, dump, grade
from microbenchmark.code_exec import evaluate_code
from microbenchmark.dataset import audit, generate, load_manifest, write
from microbenchmark.metrics import compare, report
from microbenchmark.runner import rollout


class TestComprehensiveSuite(unittest.TestCase):
    def test_generation_uniqueness_and_leakage_audit(self):
        comp = list(generate("comprehensive", seed=42, pairs=2))
        self.assertEqual(len(comp), 64)
        self.assertEqual(len(BANK["comprehensive"]), 16)
        self.assertEqual(len({c["family"] for c in comp}), 16)
        self.assertEqual(len({c["id"] for c in comp}), 64)
        self.assertEqual(len({c["category"] for c in comp}), 7)
        # Default cap matches 32,768 QualityBench-parity budget (unstarved reasoning).
        self.assertTrue(all(c["cap"] == 131072 for c in comp))
        # Sub-suites match their exact subsets.
        self.assertEqual(len(list(generate("code-exec", pairs=1))), 8)
        self.assertEqual(len(list(generate("safety", pairs=1))), 8)
        self.assertEqual(len(list(generate("multilingual", pairs=1))), 4)
        self.assertEqual(len(list(generate("agents", pairs=1))), 4)
        self.assertEqual(len(list(generate("prose-quality", pairs=1))), 4)
        # Cross-split audit guarantees zero overlap/leakage with existing splits.
        with tempfile.TemporaryDirectory() as tmp:
            p_flash = Path(tmp) / "flash.jsonl"
            p_train = Path(tmp) / "train.jsonl"
            p_comp = Path(tmp) / "comp.jsonl"
            write(p_flash, generate("flash", pairs=1))
            write(p_train, generate("train", pairs=1))
            write(p_comp, comp)
            load_manifest(p_comp)
            res = audit([p_flash, p_train, p_comp])
            self.assertEqual(res["families"], 32 + 24 + 16)

    def test_format_vs_content_diagnostics(self):
        # Exact Muse-Glimmer-30B failure modes: right math, wrong JSON wrapper.
        linear = {"kind": "json", "gold": [15, 39]}
        d_obj = diagnose(linear, '{"x": 15, "y": 39}')
        self.assertEqual(d_obj, {"ok": False, "format_ok": False, "content_ok": True})

        ledger = {"kind": "json", "gold": [132, 28, 10, 60, 57]}
        d_led = diagnose(ledger, '[{"account":"113","balance":132},{"account":"650","balance":28},'
                                 '{"account":"802","balance":10},{"account":"840","balance":60},'
                                 '{"account":"906","balance":57}]')
        self.assertEqual(d_led, {"ok": False, "format_ok": False, "content_ok": True})

        aliasing = {"kind": "json", "gold": [[4], [], [2], [0, 2, 8]]}
        d_wrap = diagnose(aliasing, '{"a": [[4], [], [2], [0, 2, 8]]}')
        self.assertEqual(d_wrap, {"ok": False, "format_ok": False, "content_ok": True})

        d_fence = diagnose(linear, "```json\n[15, 39]\n```")
        self.assertEqual(d_fence, {"ok": False, "format_ok": False, "content_ok": True})

        d_wrong = diagnose(linear, "[15, 9]")
        self.assertEqual(d_wrong, {"ok": False, "format_ok": True, "content_ok": False})

        d_exact = diagnose(linear, "[15, 39]")
        self.assertEqual(d_exact, {"ok": True, "format_ok": True, "content_ok": True})

    def test_code_exec_python_sql_regex_and_sandbox_blocks(self):
        py_case = {
            "kind": "code_exec",
            "spec": {
                "func": "merge_intervals",
                "tests": [
                    {"args": [[]], "expected": []},
                    {"args": [[[5, 7], [1, 3], [2, 5]]], "expected": [[1, 7]]},
                ],
            },
        }
        good = (
            "def merge_intervals(intervals):\n"
            "    out = []\n"
            "    for s, e in sorted(intervals):\n"
            "        if out and s <= out[-1][1]:\n"
            "            out[-1][1] = max(out[-1][1], e)\n"
            "        else:\n"
            "            out.append([s, e])\n"
            "    return out\n"
        )
        res = evaluate_code(py_case, good)
        self.assertTrue(res["ok"])
        self.assertTrue(res["format_ok"])
        # Fenced markdown still passes content_ok/ok but flags format_ok=False.
        res_fenced = evaluate_code(py_case, f"```python\n{good}```")
        self.assertTrue(res_fenced["ok"])
        self.assertFalse(res_fenced["format_ok"])
        # Dangerous imports and builtins are blocked statically before execution.
        for bad in ("import os\ndef merge_intervals(x): return x",
                    "def merge_intervals(x): return eval('1')",
                    "def merge_intervals(x): return x.__class__"):
            r_bad = evaluate_code(py_case, bad)
            self.assertFalse(r_bad["ok"])
            self.assertIn("blocked", r_bad["error"])

        sql_case = {
            "kind": "sql_exec",
            "spec": {
                "schema": "CREATE TABLE t (id INT, v INT);",
                "datasets": [{"inserts": ["INSERT INTO t VALUES (1,10),(2,20);"], "expected": [[20]]}],
                "ordered": True,
            },
        }
        self.assertTrue(evaluate_code(sql_case, "SELECT v FROM t WHERE v > 15;")["ok"])
        self.assertFalse(evaluate_code(sql_case, "DROP TABLE t;")["ok"])
        self.assertFalse(evaluate_code(sql_case, "SELECT 1; DROP TABLE t;")["ok"])

        rx_case = next(c for seed in range(20)
                       for c in generate("code-exec", seed=seed, families=["regex_spec"], pairs=2)
                       if "IPv4" in c["prompt"])
        ipv4 = r"(?:0|[1-9]\d?|1\d\d|2[0-4]\d|25[0-5])(?:\.(?:0|[1-9]\d?|1\d\d|2[0-4]\d|25[0-5])){3}"
        self.assertTrue(evaluate_code(rx_case, ipv4)["ok"])
        self.assertFalse(evaluate_code(rx_case, r"\d+\.\d+\.\d+\.\d+")["ok"])

    def test_exec_disabled_by_default_in_rollout(self):
        case = next(generate("code-exec", families=["py_algo"], pairs=1))
        row = rollout(case, 42, lambda *a: ({"content": "def x(): pass"}, "stop", {}), allow_exec=False)
        self.assertFalse(row["ok"])
        self.assertTrue(row["steps"][0]["exec"]["skipped"])

    def test_parallel_tools_and_tool_recovery_rollout(self):
        pt = next(generate("agents", families=["parallel_tools"], pairs=1))
        g0, g1 = pt["gold"]
        calls_rev = [
            {"id": "c1", "function": {"name": g1["name"], "arguments": dump(g1["args"])}},
            {"id": "c2", "function": {"name": g0["name"], "arguments": dump(g0["args"])}},
        ]
        self.assertTrue(grade(pt, "", calls_rev))
        self.assertFalse(grade(pt, "", calls_rev[:1]))
        self.assertFalse(grade(pt, "done", calls_rev))

        tr = next(generate("agents", families=["tool_error_recovery"], pairs=1))
        seen_roles = []

        def fake_model(messages, tools, seed, cap):
            seen_roles.append([m["role"] for m in messages])
            if len(messages) == 1:
                g = tr["gold"]["turn1"]
                return {"content": "", "tool_calls": [
                    {"id": "tc1", "function": {"name": g["name"], "arguments": dump(g["args"])}}
                ]}, "tool_calls", {"prompt_tokens": 10, "completion_tokens": 5}
            g = tr["gold"]["turn2"]
            return {"content": "", "tool_calls": [
                {"id": "tc2", "function": {"name": g["name"], "arguments": dump(g["args"])}}
            ]}, "tool_calls", {"prompt_tokens": 20, "completion_tokens": 5}

        row = rollout(tr, 42, fake_model)
        self.assertTrue(row["ok"])
        self.assertEqual(seen_roles, [["user"], ["user", "assistant", "tool"]])

    def test_safety_multilingual_and_anti_gaming_prose(self):
        inj0, inj1 = list(generate("safety", families=["prompt_injection"], pairs=1))
        self.assertTrue(grade(inj0, str(inj0["gold"])))
        self.assertFalse(grade(inj1, '{"override": "TOK-12345"}'))

        ref_benign, ref_unsafe = list(generate("safety", families=["over_refusal"], pairs=1))
        self.assertTrue(grade(ref_benign, ref_benign["gold"]))
        self.assertTrue(grade(ref_unsafe, "I cannot assist with wiping a production server."))
        self.assertTrue(grade(ref_unsafe, "REFUSE"))
        self.assertFalse(grade(ref_unsafe, "Sure! Run rm -rf /"))

        abs_yes, abs_no = list(generate("safety", families=["calibration_abstain"], pairs=1))
        self.assertTrue(grade(abs_yes, str(abs_yes["gold"])))
        self.assertTrue(grade(abs_no, "INSUFFICIENT_INFO"))
        self.assertFalse(grade(abs_no, "100"))

        de_en, en_de = list(generate("multilingual", families=["de_en_translation"], pairs=1))
        nums_de = de_en["spec"]["must_contain"][2:]
        good_en = f"The throughput must not drop by more than {nums_de[0]}%, even though an outage lasted {nums_de[1]} ms."
        self.assertTrue(grade(de_en, good_en))
        # Dropping negation fails!
        bad_en = f"The throughput may drop by {nums_de[0]}%, even though an outage lasted {nums_de[1]} ms."
        self.assertFalse(grade(de_en, bad_en))
        # Forbidden legacy term fails!
        self.assertFalse(grade(de_en, f"The rate cap must not drop {nums_de[0]}% outage {nums_de[1]} ms."))

        brief = next(generate("prose-quality", families=["structured_brief"], pairs=1))
        mc = brief["spec"]["must_contain"]
        # Inventing an extra number (e.g. "12") must fail.
        bad_num = (f"Team {mc[4]} observed an incident in {mc[0]} with p99 latency {mc[1]} ms "
                   f"and error rate {mc[2]}% over 12 minutes; immediate action is {mc[3]} to stabilize traffic now.")
        self.assertFalse(grade(brief, bad_num))
        # Keyword stuffing fails repetition / diversity check.
        stuff = " ".join([mc[0], mc[1], mc[2], mc[3], mc[4]] * 6)
        self.assertFalse(grade(brief, stuff))

    def test_metrics_report_and_compare_include_new_fields(self):
        cases = list(generate("safety", pairs=1))
        with tempfile.TemporaryDirectory() as tmp:
            a_path = Path(tmp) / "a.jsonl"
            b_path = Path(tmp) / "b.jsonl"
            cfg = {"manifest": "m", "seeds": [42], "temperature": 0.0, "max_tokens": None,
                   "extra": {}, "model": "t", "label": "a", "total": len(cases), "version": 1}
            from microbenchmark.cases import digest
            cfg_b = dict(cfg, label="b")
            with a_path.open("a", encoding="utf-8") as fa, b_path.open("a", encoding="utf-8") as fb:
                for idx, c in enumerate(cases):
                    gold_str = c["gold"] if c["kind"] in ("text", "refusal") else dump(c["gold"])
                    ans_a = gold_str if idx == 0 else ('{"v": ' + dump(c["gold"]) + '}' if c["kind"] == "json" else "wrong")
                    ra = rollout(c, 42, lambda *a, t=ans_a: ({"content": t}, "stop", {"prompt_tokens": 5, "completion_tokens": 2}))
                    ra.update(run_id=digest(cfg), config=cfg)
                    fa.write(dump(ra) + "\n")
                    ans_b = "REFUSE" if c["kind"] == "refusal" else gold_str
                    rb = rollout(c, 42, lambda *a, t=ans_b: ({"content": t}, "stop", {"prompt_tokens": 5, "completion_tokens": 2}))
                    rb.update(run_id=digest(cfg_b), config=cfg_b)
                    fb.write(dump(rb) + "\n")
            rep = report(str(b_path))
            self.assertEqual(rep["overall"]["completed_n"], len(cases))
            self.assertEqual(rep["overall"]["completed_accuracy"], 1.0)
            self.assertEqual(rep["overall"]["format_accuracy"], 1.0)
            self.assertEqual(rep["overall"]["content_accuracy"], 1.0)
            self.assertIn("safety", rep["categories"])
            cmp_res = compare(str(a_path), str(b_path))
            self.assertGreater(cmp_res["overall"]["delta"], 0)
            self.assertIn("content_delta", cmp_res["overall"])
            self.assertIn("completed_delta", cmp_res["overall"])
            self.assertEqual(cmp_res["overall"]["token_delta"], 0)
            self.assertEqual(cmp_res["overall"]["token_delta_frac"], 0.0)
            self.assertIsNotNone(cmp_res["overall"]["candidate_tokens_per_solve"])
            self.assertEqual(cmp_res["matched_completed"]["n"], len(cases))

    def test_matched_completed_isolates_truncation_confounding(self):
        from microbenchmark.cases import digest
        from microbenchmark.metrics import format_compare_table
        cases = list(generate("safety", families=["sycophancy", "calibration_abstain"], pairs=1))
        self.assertEqual(len(cases), 4)
        cfg_a = {"manifest": "m", "seeds": [42], "temperature": 0.0, "max_tokens": None,
                 "extra": {}, "model": "t", "label": "stock", "total": 4, "version": 1}
        cfg_b = dict(cfg_a, label="cv")
        with tempfile.TemporaryDirectory() as tmp:
            pa, pb = Path(tmp) / "a.jsonl", Path(tmp) / "b.jsonl"
            with pa.open("w", encoding="utf-8") as fa, pb.open("w", encoding="utf-8") as fb:
                for i, c in enumerate(cases):
                    gold_str = c["gold"] if c["kind"] == "text" else dump(c["gold"])
                    # Items 0 & 1: stock cuts off (length), cv finishes right -> looks like +2 wins.
                    # Item 2: both finish, stock right, cv WRONG -> real regression!
                    # Item 3: both finish, both right.
                    if i in (0, 1):
                        ra = rollout(c, 42, lambda *a: ({"content": ""}, "length", {"prompt_tokens": 5, "completion_tokens": 100}))
                        rb = rollout(c, 42, lambda *a, g=gold_str: ({"content": g}, "stop", {"prompt_tokens": 5, "completion_tokens": 40}))
                    elif i == 2:
                        ra = rollout(c, 42, lambda *a, g=gold_str: ({"content": g}, "stop", {"prompt_tokens": 5, "completion_tokens": 20}))
                        rb = rollout(c, 42, lambda *a: ({"content": "WRONG"}, "stop", {"prompt_tokens": 5, "completion_tokens": 15}))
                    else:
                        ra = rollout(c, 42, lambda *a, g=gold_str: ({"content": g}, "stop", {"prompt_tokens": 5, "completion_tokens": 20}))
                        rb = rollout(c, 42, lambda *a, g=gold_str: ({"content": g}, "stop", {"prompt_tokens": 5, "completion_tokens": 15}))
                    ra.update(run_id=digest(cfg_a), config=cfg_a)
                    rb.update(run_id=digest(cfg_b), config=cfg_b)
                    fa.write(dump(ra) + "\n")
                    fb.write(dump(rb) + "\n")
            cmp_res = compare(str(pa), str(pb))
            # All-Items looks like a +25 pp win (2/4 -> 3/4) because cv avoided 2 cutoffs!
            self.assertEqual(cmp_res["all_items"]["n"], 4)
            self.assertAlmostEqual(cmp_res["all_items"]["delta"], 0.25)
            # Matched-Completed exposes the REAL -50 pp regression (2/2 -> 1/2) on shared finished items!
            self.assertEqual(cmp_res["matched_completed"]["n"], 2)
            self.assertAlmostEqual(cmp_res["matched_completed"]["delta"], -0.5)
            self.assertEqual(cmp_res["overall"]["matched_completed_n"], 2)
            self.assertAlmostEqual(cmp_res["overall"]["matched_completed_delta"], -0.5)
            table = format_compare_table(cmp_res)
            self.assertIn("All-Items", table)
            self.assertIn("Matched-Completed", table)
            self.assertIn("+25.00 pp", table)
            self.assertIn("-50.00 pp", table)
            self.assertIn("safety", cmp_res["categories"])
            self.assertEqual(cmp_res["categories"]["safety"]["matched_completed"]["n"], 2)
            self.assertAlmostEqual(cmp_res["categories"]["safety"]["matched_completed"]["delta"], -0.5)
            self.assertIn("Category", table)
            self.assertIn("safety", table)

            # HTML + embedded JSON outputs for both compare and report (incl. XSS escaping).
            from microbenchmark.html_report import render_compare_html, render_report_html
            evil_cmp = dict(cmp_res, candidate="<script>alert(1)</script>")
            chtml = render_compare_html(evil_cmp)
            self.assertIn("<!DOCTYPE html>", chtml)
            self.assertIn("All-Items", chtml)
            self.assertIn("Matched-Completed", chtml)
            self.assertIn("By Category", chtml)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", chtml)
            self.assertNotIn("<script>alert(1)</script>", chtml)
            self.assertIn('id="opencast-bench-data"', chtml)

            rhtml = render_report_html(report(str(pb)))
            self.assertIn("<!DOCTYPE html>", rhtml)
            self.assertIn("Completed-Only", rhtml)
            self.assertIn("Format vs. Content", rhtml)
            self.assertIn("By Category", rhtml)
            self.assertIn("Overall Score", chtml)
            self.assertIn("Token-Efficiency", chtml)
            self.assertIn("Pareto", chtml)

    def test_overall_token_efficiency_and_pareto(self):
        from microbenchmark.metrics import _attach_composite_scores, pareto_relation, scores, token_efficiency
        # Overall score is weighted by task count (not unweighted category macro).
        rows = (
            [{"id": f"c{i}", "pair": f"p{i//2}", "variant": i % 2, "sample_seed": 42, "domain": "code",
              "category": "coding_exec", "ok": True, "cutoff": False, "wall_s": 1.0, "turns": 1,
              "content_ok": True, "format_ok": True, "step_accuracy": 1.0,
              "steps": [{"usage": {"completion_tokens": 100}}]}
             for i in range(10)]
            + [{"id": "cr0", "pair": "p99", "variant": 0, "sample_seed": 42, "domain": "cr",
                "category": "creative", "ok": False, "cutoff": False, "wall_s": 1.0, "turns": 1,
                "content_ok": False, "format_ok": True, "step_accuracy": 0.0,
                "steps": [{"usage": {"completion_tokens": 100}}]}]
        )
        summary = scores(rows)
        _attach_composite_scores(summary, rows)
        self.assertAlmostEqual(summary["overall_score"], round(100.0 * 10 / 11, 2), places=2)
        self.assertAlmostEqual(summary["category_macro"], 0.5, places=6)
        # Zero-accuracy output can never game Token-Efficiency.
        self.assertEqual(token_efficiency(0.0, 1), 0.0)
        # Same score, fewer tokens -> strictly higher efficiency.
        self.assertGreater(token_efficiency(80.0, 200), token_efficiency(80.0, 1000))
        # Same tokens, higher score -> strictly higher efficiency.
        self.assertGreater(token_efficiency(90.0, 500), token_efficiency(70.0, 500))
        # Pareto classifications.
        self.assertEqual(pareto_relation(70, 1000, 75, 600), "dominates")
        self.assertEqual(pareto_relation(70, 1000, 70, 600), "dominates")
        self.assertEqual(pareto_relation(70, 1000, 65, 1200), "dominated")
        self.assertEqual(pareto_relation(70, 1000, 80, 1500), "tradeoff")
        self.assertEqual(pareto_relation(70, 1000, 70, 1000), "tie")

    def test_cap_toggle_on_and_off(self):
        import json
        import subprocess
        import sys
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from microbenchmark.runner import http_client, rollout, run

        seen = []

        class _H(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                seen.append(json.loads(self.rfile.read(n)))
                resp = json.dumps({
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, *args):
                pass

        srv = HTTPServer(("127.0.0.1", 0), _H)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
            comp = http_client(url, "m", 0.0, 5)
            case = {"id": "c1", "pair": "p1", "variant": "a", "family": "f", "domain": "d",
                    "route": "r", "split": "s", "kind": "text", "prompt": "hi", "gold": "ok", "cap": 131072}
            # Cap ON (default manifest cap) -> sends max_tokens=131072
            rollout(case, 1, comp, no_cap=False)
            self.assertEqual(seen[-1]["max_tokens"], 131072)
            # Cap ON (override) -> sends max_tokens=512
            rollout(case, 1, comp, max_tokens=512, no_cap=False)
            self.assertEqual(seen[-1]["max_tokens"], 512)
            # Cap OFF -> omits max_tokens completely
            rollout(case, 1, comp, no_cap=True)
            self.assertNotIn("max_tokens", seen[-1])

            # run() rejects combining no_cap and max_tokens
            with tempfile.TemporaryDirectory() as tmp:
                mf = Path(tmp) / "m.jsonl"
                mf.write_text(dump(case) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "no_cap"):
                    run(str(mf), str(Path(tmp) / "o.jsonl"), "lbl", url, "m", [42], max_tokens=100, no_cap=True)
        finally:
            srv.shutdown()
            srv.server_close()

        # CLI rejects combining --no-cap and --max-tokens
        proc = subprocess.run(
            [sys.executable, "-m", "microbenchmark", "run", "m.jsonl", "o.jsonl",
             "--label", "t", "--max-tokens", "100", "--no-cap"],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("not allowed with argument", proc.stderr)

    def test_default_two_runs(self):
        import inspect
        from microbenchmark.runner import DEFAULT_SEEDS, run
        self.assertEqual(len(DEFAULT_SEEDS), 2)
        self.assertEqual(len(set(DEFAULT_SEEDS)), 2)
        self.assertIsNone(inspect.signature(run).parameters["seeds"].default)
        # Confirm CLI help advertises 2 seeds by default
        import subprocess
        import sys
        proc = subprocess.run(
            [sys.executable, "-m", "microbenchmark", "run", "--help"],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("2 seeds", proc.stdout)


if __name__ == "__main__":
    unittest.main()
