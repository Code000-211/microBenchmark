"""CPU-only contract and integration tests for python -m microbenchmark."""
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from microbenchmark.cases import BANK, check_prose, digest, dump, grade
from microbenchmark.dataset import audit, fingerprint, generate, load_manifest, read, write
from microbenchmark.horizon import Episode
from microbenchmark.metrics import compare, export_sft, matrix, mine, report, select
from microbenchmark.repair import RepairEpisode
from microbenchmark.runner import batch_metrics, final_text, http_client, rollout, run, turn_seed


def fake(text, reason="stop"):
    return {"role": "assistant", "content": text}, reason, {"completion_tokens": 2, "prompt_tokens": 30}


def reference(case):
    engine = RepairEpisode(case) if case["kind"] == "repair" else Episode(case)
    for _ in range(case["turns"]):
        prompt, target = engine.next()
        yield prompt, dump(target)
        engine.commit(dump(target))


class Suite(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "tasks"
        self.a = self.root / "a"
        self.b = self.root / "b"

    def test_strata(self):
        self.assertEqual(len(BANK["eval"]), 32)
        families = [f for bank in BANK.values() for f in bank]
        self.assertEqual(len(families), len(set(families)))
        for suite, n in (("flash", 128), ("core", 384), ("release", 1280)):
            items = list(generate(suite))
            self.assertEqual(items, list(generate(suite)))
            self.assertEqual(len(items), n)
            self.assertEqual(len({x["domain"] for x in items}), 32)
            self.assertEqual(len({x["pair"] for x in items}), n//2)
            self.assertEqual(len({x["id"] for x in items}), n)
        self.assertEqual(list(generate("flash")), list(generate("core"))[:128])

    def test_train_coverage(self):
        eval_targets = {v[1] for key in ("eval", "transfer") for v in BANK[key].values()}
        self.assertEqual(len(eval_targets), 24)
        self.assertEqual(eval_targets, {v[1] for v in BANK["train"].values()})

    def test_forbid_leakage_and_edits(self):
        items = list(generate("flash"))
        write(self.data, items)
        write(self.a, generate("train"))
        self.assertEqual(audit([self.data, self.a])["families"], 56)
        with self.assertRaises(ValueError):
            audit([self.data, self.data])
        with self.assertRaises(ValueError):
            export_sft(self.data, self.b)
        with self.assertRaises(ValueError):
            mine(self.data, self.a, self.b)
        items[0]["gold"] = "tampered"
        write(self.b, items)
        with self.assertRaises(ValueError):
            load_manifest(self.b)

    def test_grading(self):
        for suite in ("flash", "train", "calibration", "holdout"):
            for c in generate(suite, pairs=1, difficulty=3):
                if c["kind"] == "json":
                    self.assertTrue(grade(c, dump(c["gold"])), c["family"])
                    self.assertFalse(grade(c, "good\n" + dump(c["gold"])))
                    self.assertFalse(grade(c, ""))
        example = {"kind": "json", "gold": {"id": 1}}
        self.assertFalse(grade(example, '{"id":0,"id":1}'))
        self.assertFalse(grade(example, '{"id":true}'))
        self.assertFalse(grade(example, '{"id":NaN}'))
        self.assertEqual(final_text("<think>foo</think> [1]"), "[1]")
        self.assertEqual(final_text("<think>1"), "")

    def test_references(self):
        # Independent check of equations and subset solver.
        import re
        import itertools
        for c in generate("core", families=["linear", "subsets"]):
            nums = list(map(int, re.findall(r"-?\d+", c["prompt"])))
            if c["family"] == "linear":
                a, u, b, v = nums
                x, y = c["gold"]
                self.assertEqual((a*x+y, b*x+y), (u, v))
            else:
                k, *xs, remainder, mod = nums
                self.assertEqual(sum(sum(i*j for i, j in zip(flags, xs)) % mod == remainder
                                     for flags in itertools.product([0, 1], repeat=len(xs)) if sum(flags) == k),
                                 c["gold"])

    def test_tools_and_prose(self):
        yes, no = list(generate("flash", families=["dispatch"], pairs=1))
        call = {"function": {"name": "stage_order", "arguments": dump(yes["gold"]["args"])}}
        self.assertTrue(grade(yes, "", [call]))
        self.assertFalse(grade(yes, "", [call, call]))
        self.assertTrue(grade(no, "HOLD"))
        self.assertFalse(grade(no, "HOLD", [call]))
        c = next(generate("flash", families=["memo"]))
        spec = c["spec"]
        text = "\n".join(x + " wort"*10 for x in spec["starts"]) + " " + " ".join(spec["include"])
        self.assertTrue(grade(c, text))
        self.assertFalse(grade(c, text + " " + spec["avoid"]))

    def test_episodes(self):
        for n in (8, 17, 32, 64):
            for suite in ("long", "train-long"):
                for c in generate(suite, turns=n, records=8):
                    if "turns" not in c:
                        continue
                    steps = iter(reference(c))

                    def complete(messages, tools, seed, cap):
                        user, text = next(steps)
                        self.assertEqual(user, messages[-1]["content"])
                        self.assertTrue(all(set(m) == {"role", "content"} for m in messages))
                        return fake(text)

                    row = rollout(c, 42, complete)
                    self.assertTrue(row["ok"], (n, c["family"], row["first_failure"]))
                    self.assertEqual(len(row["steps"]), n)
                    self.assertTrue(any(x["disturbance"] for x in row["steps"]))
                    if c["kind"] in {"release", "repair"}:
                        self.assertEqual(row["completion"], 1)
                    wrong = rollout(c, 42, lambda *args: fake("false"))
                    self.assertEqual(wrong["step_accuracy"], 0)
                    self.assertEqual(wrong["first_failure"], 1)
                    cut = rollout(c, 42, lambda *args: fake("...", "length"))
                    self.assertTrue(cut["cutoff"])
                    self.assertEqual(len(cut["steps"]), 1)

    def test_alternate_state_and_recovery(self):
        c = next(generate("long", families=["release"], turns=16))
        e = Episode(c)
        _, best = e.next()
        other = next(x for x in e.valid if x != best)
        e.commit(dump(other))
        prompt, target = e.next()
        self.assertIn(f"Committed {other}", prompt)
        self.assertNotEqual(target, other)
        self.assertIn(best, e.valid)
        ledger = next(generate("long", families=["ledger"], turns=8))
        steps = iter(reference(ledger))

        def recover(messages, *args):
            _, text = next(steps)
            return fake("[]" if len(messages) == 1 else text)
        row = rollout(ledger, 42, recover)
        self.assertFalse(row["ok"])
        self.assertEqual(row["step_accuracy"], 7/8)

    def test_batch_and_sft(self):
        c = next(generate("long", families=["batch"], records=15))
        m = batch_metrics(c, dump(c["gold"][:10]))
        self.assertEqual(m["first_items"], 1)
        self.assertEqual(m["last_items"], 0)
        write(self.data, generate("train", pairs=2))
        export_sft(self.data, self.a)
        for case, row in zip(read(self.data), read(self.a), strict=True):
            assistant = row["messages"][-1]
            self.assertTrue(grade(case, assistant["content"] or "", assistant.get("tool_calls")))

    def test_real_http_resume_and_mining(self):
        # Exercise the actual transport against localhost. The server sees prompts, never the manifest.
        cases = list(generate("train", families=["slices"], pairs=2))
        write(self.data, cases)
        answers = {c["prompt"]: dump(c["gold"]) for c in cases}
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append((self.path, req))
                if len(seen) == 1:
                    self.send_error(500)
                    return
                text = answers[req["messages"][0]["content"]] if req["seed"] == 10 else "null"
                msg, reason, usage = fake(text)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(dump(dict(choices=[dict(message=msg, finish_reason=reason)], usage=usage)).encode())

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as srv:
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            args = (self.data, self.a, "stock", f"http://127.0.0.1:{srv.server_port}/v1", "target", [10, 11])
            try:
                self.assertFalse(run(*args, workers=2)["complete"])
                with self.assertRaises(ValueError):
                    report(self.a)
                self.assertTrue(run(*args, workers=2, resume=True)["complete"])
                calls = len(seen)
                self.assertTrue(run(*args, workers=2, resume=True)["complete"])
                self.assertEqual(len(seen), calls)
            finally:
                srv.shutdown()
                thread.join()
        for path, body in seen:
            self.assertEqual(path, "/v1/chat/completions")
            self.assertNotIn("gold", body)
            self.assertEqual(len(body["messages"]), 1)
        self.assertEqual(report(self.a)["overall"]["accuracy"], .5)
        self.assertEqual(mine(self.data, self.a, self.b)["verified_pairs"], 4)
        self.assertEqual(len(list(read(self.b))), 4)

    def test_compare_and_select(self):
        cases = list(generate("flash", families=["linear"], pairs=22))
        write(self.data, cases)
        answers = {c["prompt"]: dump(c["gold"]) for c in cases}
        for path, label in ((self.a, "base"), (self.b, "new")):
            def complete(messages, tools, seed, cap):
                q = messages[0]["content"]
                return fake("null" if q == cases[int(label == "new")]["prompt"] else answers[q])
            with patch("microbenchmark.runner.http_client", return_value=complete):
                run(self.data, path, label, "", "target", [1, 2])
        result = compare(self.a, self.b)["overall"]
        self.assertEqual((result["gains"], result["losses"], result["clusters"]), (2, 2, 22))
        self.assertEqual(result["delta_ci95"], [0, 0])
        grid = matrix(self.a, [self.b])
        self.assertEqual(grid["by_candidate"]["new"]["algebra"]["losses"], 2)
        pool = self.root / "selected"
        select(self.data, self.a, pool, pairs=3, controls=1)
        self.assertEqual(len(load_manifest(pool)), 6)
        with self.assertRaises(ValueError):
            run(self.data, self.b, "wrong-label", "", "target", [1, 2], resume=True)

    def test_release_timeout_recovery_disturbance(self):
        c = next(generate("long", families=["release"], turns=16))
        steps = iter(reference(c))

        def complete(messages, tools, seed, cap):
            _, text = next(steps)
            return fake(text)

        row = rollout(c, 42, complete)
        self.assertTrue(row["ok"])
        timeout_recovery_idx = c["turns"] // 3 + 1
        rollback_idx = 2 * c["turns"] // 3
        self.assertIn("Timeout, nothing committed.", row["steps"][timeout_recovery_idx]["user"])
        self.assertTrue(row["steps"][timeout_recovery_idx]["disturbance"])
        self.assertTrue(row["steps"][rollback_idx]["disturbance"])
        normal = [s["disturbance"] for i, s in enumerate(row["steps"])
                  if i not in (timeout_recovery_idx, rollback_idx)]
        self.assertFalse(any(normal))

    def test_abort_drains_in_flight_futures(self):
        import time
        cases = list(generate("train", families=["slices"], pairs=2))
        write(self.data, cases)
        prompt_to_idx = {c["prompt"]: i for i, c in enumerate(cases)}
        f2_started = threading.Event()
        f1_done = threading.Event()
        lock = threading.Lock()
        started = set()

        def complete(messages, tools, seed, cap):
            prompt = messages[0]["content"]
            idx = prompt_to_idx[prompt]
            with lock:
                started.add(idx)
            if idx == 0:
                raise RuntimeError("fast fail 0")
            if idx == 1:
                self.assertTrue(f2_started.wait(timeout=5))
                try:
                    raise RuntimeError("fail 1 after f2 started")
                finally:
                    f1_done.set()
            if idx == 2:
                f2_started.set()
                self.assertTrue(f1_done.wait(timeout=5))
                # Let the main loop process F1's failure and trigger early abort while F2 is in-flight.
                time.sleep(0.05)
                return fake(dump(cases[idx]["gold"]))
            raise AssertionError("job 3 should not have been submitted after abort")

        with patch("microbenchmark.runner.http_client", return_value=complete):
            res = run(self.data, self.a, "abort-test", "http://127.0.0.1:1/v1", "target", [42], workers=2)
        self.assertFalse(res["complete"])
        self.assertEqual(res["failed"], 2)
        self.assertEqual(res["done"], 1)
        self.assertEqual(started, {0, 1, 2})
        rows = list(read(self.a))
        self.assertEqual(len(rows), 3)
        self.assertEqual(sum(r["error"] is None for r in rows), 1)

    def test_repair_no_fault_without_rebase(self):
        c = next(generate("long", families=["repair"], turns=12))
        ep = RepairEpisode(c)
        rebase_turn = 2 * (len(c["order"]) // 2)
        for _ in range(rebase_turn):
            ep.next()
            ep.commit("invalid")
        prompt, _ = ep.next()
        self.assertFalse(ep.fault)
        self.assertNotIn("A rebase restored", prompt)

        ep2 = RepairEpisode(c)
        for _ in range(rebase_turn):
            _, target = ep2.next()
            ep2.commit(dump(target))
        self.assertTrue(ep2.fixed)
        prompt2, _ = ep2.next()
        self.assertTrue(ep2.fault)
        self.assertIn("A rebase restored", prompt2)

    def test_mine_preserves_tool_calls(self):
        cases = list(generate("train", families=["slices"], pairs=1))
        case = cases[0]
        write(self.data, cases)
        config = dict(manifest=digest(cases), seeds=[1, 2], temperature=0.5,
                      max_tokens=None, extra={}, model="target", label="tool-mine",
                      total=2, version=1)
        run_id = digest(config)
        tool_calls = [{"id": "call_0", "type": "function",
                       "function": {"name": "lookup", "arguments": '{"k":1}'}}]
        rows = []
        for seed, ok, ans in ((1, True, dump(case["gold"])), (2, False, "null")):
            rows.append({
                "id": case["id"], "pair": case["pair"], "variant": case["variant"],
                "family": case["family"], "domain": case["domain"], "route": case["route"],
                "split": case["split"], "kind": case["kind"], "sample_seed": seed,
                "turns": 2, "cutoff": False, "error": None, "ok": ok,
                "step_accuracy": 1.0 if ok else 0.5, "first_failure": None if ok else 2,
                "wall_s": 0.1, "run_id": run_id, "config": config,
                "steps": [
                    {"user": "step 1", "answer": "", "calls": tool_calls, "finish": "tool_calls",
                     "ok": True, "sec": 0.01, "usage": {}, "seed": seed},
                    {"user": "step 2", "answer": ans, "calls": [], "finish": "stop",
                     "ok": ok, "sec": 0.01, "usage": {}, "seed": turn_seed(seed, 1)},
                ],
            })
        write(self.a, rows)
        res = mine(self.data, self.a, self.b)
        self.assertEqual(res["verified_pairs"], 1)
        mined = list(read(self.b))[0]
        self.assertEqual(mined["messages"][1]["tool_calls"], tool_calls)

    def test_non_overlapping_turn_seeds(self):
        self.assertEqual(turn_seed(42, 0), 42)
        seen = set()
        for seed in range(40, 50):
            for turn in range(8):
                val = turn_seed(seed, turn)
                self.assertNotIn(val, seen, (seed, turn))
                self.assertTrue(0 <= val <= 0x7FFFFFFF)
                seen.add(val)
        c = next(generate("long", families=["release"], turns=8))
        recorded = []
        steps = iter(reference(c))

        def complete(messages, tools, seed, cap):
            recorded.append(seed)
            _, text = next(steps)
            return fake(text)

        row = rollout(c, 42, complete)
        expected = [turn_seed(42, i) for i in range(8)]
        self.assertEqual(recorded, expected)
        self.assertEqual([s["seed"] for s in row["steps"]], expected)

    def test_http_retry_and_validation_and_flock(self):
        with self.assertRaises(ValueError):
            http_client("file:///etc/passwd", "m", 0, 5)
        with self.assertRaises(ValueError):
            http_client("ftp://127.0.0.1/v1", "m", 0, 5)
        with self.assertRaises(ValueError):
            http_client("http://127.0.0.1:8098/v1", "m", 0, 5, extra={"tool_choice": "auto"})

        script = []
        calls = 0

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                nonlocal calls
                _ = self.rfile.read(int(self.headers["Content-Length"]))
                status = script.pop(0)
                calls += 1
                if status != 200:
                    self.send_error(status)
                    return
                msg, reason, usage = fake("1")
                self.send_response(200)
                self.end_headers()
                self.wfile.write(dump(dict(choices=[dict(message=msg, finish_reason=reason)], usage=usage)).encode())

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as srv:
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            client = http_client(f"http://127.0.0.1:{srv.server_port}/v1", "m", 0, 5, retries=2, backoff=0.01)
            try:
                for transient in (429, 502, 503):
                    calls = 0
                    script[:] = [transient, 200]
                    msg, reason, _ = client([{"role": "user", "content": "hi"}], None, 1, 10)
                    self.assertEqual((msg["content"], reason, calls), ("1", "stop", 2))
                calls = 0
                script[:] = [503, 503, 503]
                with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
                    client([{"role": "user", "content": "hi"}], None, 1, 10)
                self.assertEqual(calls, 3)
                for non_retryable in (400, 404):
                    calls = 0
                    script[:] = [non_retryable, 200]
                    with self.assertRaisesRegex(RuntimeError, f"HTTP {non_retryable}"):
                        client([{"role": "user", "content": "hi"}], None, 1, 10)
                    self.assertEqual(calls, 1)
            finally:
                srv.shutdown()
                thread.join()

        import fcntl
        cases = list(generate("train", families=["slices"], pairs=1))
        write(self.data, cases)
        self.a.touch()
        with open(self.a, "a+", encoding="utf-8") as locked:
            fcntl.flock(locked.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(OSError, "locked"):
                run(self.data, self.a, "lock-test", "http://127.0.0.1:1/v1", "target", [1], resume=True)

    def test_compare_single_cluster_domain_omits_ci(self):
        cases = list(generate("flash", families=["linear"], pairs=20)) + list(
            generate("flash", families=["subsets"], pairs=1)
        )
        write(self.data, cases)
        answers = {c["prompt"]: dump(c["gold"]) for c in cases}
        for path, label in ((self.a, "base"), (self.b, "new")):
            def complete(messages, tools, seed, cap):
                return fake(answers[messages[0]["content"]])
            with patch("microbenchmark.runner.http_client", return_value=complete):
                run(self.data, path, label, "http://127.0.0.1:1/v1", "target", [1])
        out = compare(self.a, self.b)["overall"]
        self.assertEqual(out["clusters"], 21)
        self.assertIsNone(out["delta_ci95"])

    def test_cli_runtime_error_exit_code(self):
        import io
        import sys
        from contextlib import redirect_stderr
        from microbenchmark.__main__ import main

        buf = io.StringIO()
        with patch.object(sys, "argv", ["microbenchmark", "audit", str(self.root / "missing.jsonl")]), \
             redirect_stderr(buf):
            code = main()
        self.assertEqual(code, 1)
        self.assertIn("error:", buf.getvalue())

    def test_fingerprint_and_audit_validation(self):
        base = {"prompt": "p", "turns": 8, "order": ["a", "b"]}
        self.assertNotEqual(fingerprint(base), fingerprint({**base, "turns": 16}))
        self.assertNotEqual(fingerprint(base), fingerprint({**base, "order": ["b", "a"]}))

        items = list(generate("flash", families=["linear"], pairs=1))
        for mut in ({"family": ""}, {"split": ""}, {"split": "bogus"}):
            bad = []
            for item in items:
                c = {k: v for k, v in item.items() if k not in ("pair", "id")}
                c.update(mut)
                bad.append(c)
            pair_id = digest(bad)[:24]
            for c in bad:
                c["pair"] = pair_id
                c["id"] = f"{c['family']}-{pair_id}-{c['variant']}"
            path = self.root / f"bad_{next(iter(mut))}_{next(iter(mut.values())) or 'empty'}"
            write(path, bad)
            with self.assertRaises(ValueError):
                audit([path])

    def test_prose_avoid_word_boundary(self):
        c = next(generate("flash", families=["memo"]))
        spec = c["spec"]
        base_text = "\n".join(x + " wort"*10 for x in spec["starts"]) + " " + " ".join(spec["include"])
        self.assertTrue(check_prose(c, base_text + " " + spec["avoid"] + "er")["exclusion"])
        self.assertFalse(check_prose(c, base_text + " " + spec["avoid"].lower() + ".")["exclusion"])


if __name__ == "__main__":
    unittest.main()
