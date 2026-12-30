"""Synthetic, in-memory fixtures. No actual network, server, or external inputs."""

import contextlib
import copy
import io
import itertools
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import bench


FIXTURE_KEY = "fixture-secret-never-print"
VISIBLE = "raise RuntimeError('fixture code must never run')"


def nano_response(text, *, tokens=12, ms=120, finish="stop", **extra):
    return {
        "choices": [{"message": {"content": text, "reasoning_content": FIXTURE_KEY},
                     "finish_reason": finish}],
        "timings": {"prompt_n": 20, "cache_n": 0, "prompt_ms": 10,
                    "predicted_n": tokens, "predicted_ms": ms},
        "usage": {"accepted_prediction_tokens": 987654321},
        **extra,
    }


def quality_inputs():
    def dataset(prefix, ids):
        return [{"id": f"{prefix}{i:03d}", "prompt": f"Fixture {prefix}{i:03d}: compute 2 + 2.",
                 "answer": 4} for i in ids]

    files = {
        "math": b"\xef\xbb\xbf" + json.dumps(dataset("M", range(1, 101))).encode(),
        "logic": json.dumps(dataset("L", range(100, 0, -1))).encode(),
    }
    return files, {name: bench.sha256(payload) for name, payload in files.items()}


def stored_report(report):
    with patch.object(Path, "read_bytes", return_value=json.dumps(report).encode("utf-16")):
        return bench.read_report(Path("fixture-report.json"))


def fixture_clock():
    return patch.object(bench.time, "monotonic", side_effect=itertools.count(0, 0.125))


class BenchTests(unittest.TestCase):
    def setUp(self):
        guard = patch("socket.socket.connect", side_effect=AssertionError("network forbidden in tests"))
        guard.start()
        self.addCleanup(guard.stop)

    def test_quality_order_and_exact_input_pins(self):
        files, pins = quality_inputs()
        expected = (
            "89e3a2fc65ef9899af6932c81b76a54519febdc9dcb1c187132c721242cb426b",
            "c79346253fdbfd1628943c3bd7acd54a7fc76fbe8a0c320aaf2ed0d28a968021",
        )
        with patch.object(Path, "read_bytes", autospec=True, side_effect=lambda p: files[p.name]):
            halves = [bench.quality_plan(Path("math"), Path("logic"), pins, half) for half in (0, 1)]
            self.assertEqual(len({case.label for half in halves for case in half}), 200)
            for block, digest in zip(halves, expected):
                self.assertEqual(bench.text_sha(",".join(case.label for case in block)), digest)
                self.assertEqual(sum(case.label.startswith("M") for case in block), 50)
                self.assertTrue(all(case.prompt.endswith("\nAntworte ausschließlich mit der ganzen Zahl.")
                                    for case in block))
            with self.assertRaisesRegex(bench.BenchError, "SHA-256 mismatch"):
                bench.quality_plan(Path("math"), Path("logic"), bench.QUALITY_PINS, 0)
            bad = {"id": "M001", "prompt": "Fixture", "answer": True}
            files["math"] = json.dumps([bad] * 100).encode()
            pins["math"] = bench.sha256(files["math"])
            with self.assertRaisesRegex(bench.BenchError, "Invalid math case fields"):
                bench.quality_plan(Path("math"), Path("logic"), pins, 0)

    def test_quality_scoring_uses_entire_visible_reply_and_stop(self):
        case = bench.Case("M001", "Fixture prompt", -7)
        examples = (
            (" \u2212007\n", "stop", True, True, False),
            ("-7", "length", False, True, False),
            ("-7", "content_filter", False, True, False),
            ("Answer: -7", "stop", False, False, False),
            ("- 7", "stop", False, False, False),
            ("\u2212٧", "stop", False, False, False),
            ("-7.0", "stop", False, False, False),
            ("-7\n7", "stop", False, False, False),
            (" \t", "stop", False, False, True),
            (None, "stop", False, False, True),
        )
        for text, finish, correct, valid, empty in examples:
            with self.subTest(text=text, finish=finish):
                row = bench.response_row("quality", case, nano_response(text, finish=finish), 0.1234)
                self.assertEqual((row["correct"], row["valid_integer"], row["empty"]), (correct, valid, empty))
                self.assertEqual(row["wall"], 0.123)
                self.assertEqual(row["sha"], bench.text_sha(text or ""))
        self.assertEqual(bench.canonical_integer("-000"), "0")
        self.assertEqual(bench.canonical_integer("+" + "9" * 5000), "9" * 5000)

    def test_four_quality_blocks_and_offline_cli_comparison(self):
        files, pins = quality_inputs()
        cli = bench.parser()
        reports = {}

        def fake_client(_port, _api_key):
            def post(body):
                self.assertEqual({k: v for k, v in body.items() if k != "messages"},
                                 {"model": "scream-iq", "temperature": 0, "max_tokens": 160,
                                  "reasoning_budget": 128})
                prompt = body["messages"][0]["content"]
                label = prompt.split()[1].rstrip(":")
                finish = "length" if mode == 3 and label == "M009" else "stop"
                if label in {f"M{i:03d}" for i in range(1, 8)} and mode == 0:
                    text = ""
                elif label in ("L001", "L002") and mode == 3:
                    text = "5"
                else:
                    text = "+0004" if label == "L003" and mode == 3 else "4"
                return nano_response(text, finish=finish, ms=100 if mode == 3 else 120,
                                     cap_phases=[10, 2], token_sha=bench.text_sha(text),
                                     drafts=[[1, 2, 3]] if mode == 3 else [])
            return post

        with (patch.object(Path, "read_bytes", autospec=True, side_effect=lambda p: files[p.name]),
              patch.object(bench, "NanoClient", side_effect=fake_client), fixture_clock()):
            for label in ("00", "30", "31", "01"):
                mode, half = map(int, label)
                args = cli.parse_args(["quality", "--port", "1234", "--lookup", str(mode),
                                       "--half", str(half), "--math", "math", "--logic", "logic",
                                       "--math-sha256", pins["math"], "--logic-sha256", pins["logic"]])
                reports[label + ".json"] = json.dumps(bench.dispatch(args))
        with patch.object(Path, "read_bytes", autospec=True, side_effect=lambda p: reports[p.name].encode()):
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                status = bench.main(["compare-quality", "00.json", "30.json", "31.json", "01.json"])
            self.assertEqual(status, 0)
            summary = json.loads(stdout.getvalue())
        all_cases = summary["all"]
        self.assertEqual((all_cases["gain"], all_cases["loss"], all_cases["exact_p"]), (7, 3, 0.34375))
        self.assertEqual((all_cases["both_correct"], all_cases["both_wrong"]), (190, 0))
        self.assertEqual((all_cases["text_changed"], all_cases["value_changed"]), (10, 9))
        self.assertEqual((all_cases["base"]["correct"], all_cases["lookup"]["correct"]), (193, 197))
        self.assertEqual((all_cases["base"]["empty"], all_cases["lookup"]["length"]), (7, 1))
        self.assertEqual((all_cases["base"]["tps"], all_cases["lookup"]["tps"]), (100, 120))
        self.assertEqual(all_cases["lookup"]["accepted"], 400)
        self.assertEqual(all_cases["lookup"]["offered"], 600)
        self.assertEqual(all_cases["base"]["no_draft_log"], 200)
        self.assertEqual(all_cases["lookup"]["wall_s"], 25)
        self.assertEqual(all_cases["lookup"]["seconds_per_correct"], 0.127)
        self.assertEqual(summary["math"]["gain"], 7)
        self.assertEqual(summary["logic"]["loss"], 2)
        self.assertNotIn(FIXTURE_KEY, "".join(reports.values()))
        self.assertNotIn("Fixture M", "".join(reports.values()))
        self.assertNotIn("+0004", "".join(reports.values()))
        blocks = [stored_report(json.loads(reports[k + ".json"])) for k in ("00", "30", "31", "01")]
        blocks[1]["rows"][0]["cache_n"] += 1
        with self.assertRaisesRegex(bench.BenchError, "total prompt-token counts"):
            bench.compare_quality(blocks)

    def test_speed_cli_posts_only_to_loopback_and_saves_no_response_content(self):
        payload = json.dumps(nano_response(VISIBLE, tokens=256, ms=2560, finish="length")).encode()
        with (patch.object(bench.http.client, "HTTPConnection") as factory,
              patch.dict(os.environ, {"GOLDEN_API_KEY": FIXTURE_KEY}), fixture_clock()):
            connection = factory.return_value
            response = connection.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.read.return_value = payload
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                status = bench.main(["speed", "--port", "18999", "--lookup", "3"])
            self.assertEqual(status, 0)
            self.assertEqual(factory.call_count, 8)
            for call in factory.call_args_list:
                self.assertEqual(call.args, ("127.0.0.1", 18999))
                self.assertEqual(call.kwargs, {"timeout": 300})
            for call, (_, prompt) in zip(connection.request.call_args_list, bench.SPEED_PROMPTS):
                method, endpoint, body, headers = call.args
                self.assertEqual((method, endpoint), ("POST", "/v1/chat/completions"))
                self.assertEqual(headers, {"Authorization": "Bearer " + FIXTURE_KEY,
                                           "Content-Type": "application/json"})
                self.assertEqual(json.loads(body), {
                    "model": "scream-iq", "temperature": 0, "reasoning_budget": 128, "max_tokens": 256,
                    "messages": [{"role": "user", "content": prompt}],
                })
            self.assertEqual(connection.close.call_count, 8)
        output = stdout.getvalue()
        for forbidden in (FIXTURE_KEY, VISIBLE, "lightkeeper", "lighthouse keeper", "987654321"):
            self.assertNotIn(forbidden, output)
        report = stored_report(json.loads(output))
        self.assertEqual(report["request_count"], 8)
        summary = report["summary"]
        self.assertEqual((summary["tokens"], summary["tps"], summary["wall_s"]), (2048, 100, 1))
        self.assertEqual((summary["length"], summary["below_token_limit"], summary["over100"]), (8, 0, 0))
        self.assertEqual((summary["token_hash_rows"], summary["first_phase_max"]), (0, None))
        self.assertEqual((summary["accepted"], summary["offered"], summary["draft_rows"]), (None, None, 0))
        comparison = bench.compare_performance(report, copy.deepcopy(report))
        self.assertEqual(comparison["changes"], {"token_sha": None, "sha": 0, "cache_n": 0,
                                                "finish": 0, "predicted_n": 0})

    def test_python80_pins_and_warmup_exclusion(self):
        py = ('ASK = ' + json.dumps("Synthetic fixture header\n```python\n") + '\nraise RuntimeError("never import this")\n').encode()
        tasks = b"".join(json.dumps({"prompt": f"Fixture {i}"}).encode() + b"\n" for i in range(81))
        files = {"speedtest.py": py.replace(b"\n", b"\r\n"), "tasks.jsonl": tasks.replace(b"\n", b"\r\n")}
        pins = {"speedtest.py": bench.sha256(py), "tasks.jsonl": bench.sha256(tasks)}
        seen = []

        def fake_post(body):
            seen.append(body)
            return nano_response(VISIBLE, tokens=120, ms=6000 if len(seen) <= 3 else 1000)

        with patch.object(Path, "read_bytes", autospec=True, side_effect=lambda p: files[p.name]):
            with self.assertRaisesRegex(bench.BenchError, "SHA-256 mismatch"):
                bench.python_plan(Path("speedtest.py"), Path("tasks.jsonl"))
            with patch.object(bench, "PYTHON_PINS", pins), fixture_clock():
                cases = bench.python_plan(Path("speedtest.py"), Path("tasks.jsonl"))
                report = stored_report(bench.run("python80", cases, fake_post, 3, pins))
        self.assertEqual(report["request_count"], 83)
        self.assertEqual([row["label"] for row in report["warmups"]], ["warm0", "warm1", "warm2"])
        self.assertEqual([row["label"] for row in report["rows"]], [f"task{i}" for i in range(80)])
        self.assertEqual(seen[:4], [seen[0]] * 4)
        for i, body in enumerate(seen[3:]):
            self.assertEqual(body, {
                "model": "scream-iq", "temperature": 0, "max_tokens": 8192, "reasoning_budget": 0,
                "reasoning_effort": "off", "presence_penalty": 0,
                "messages": [{"role": "user", "content": f"Synthetic fixture header\n```python\nFixture {i}```"}],
            })
        summary = report["summary"]
        self.assertEqual((summary["tokens"], summary["wall_s"], summary["stop"]), (9600, 10, 80))
        self.assertEqual((summary["tps"], summary["median"], summary["peak"], summary["over100"]),
                         (120, 120, 120, 80))
        self.assertNotIn(VISIBLE, json.dumps(report))

    def test_pooled_speed_rate_and_token_hash_comparison(self):
        cases = [bench.Case(*entry) for entry in bench.SPEED_PROMPTS]

        def trial(multiplier):
            measurements = iter([(256, 2000), (128, 4000)] * 4)

            def post(_):
                tokens, ms = next(measurements)
                return nano_response(VISIBLE, tokens=tokens, ms=ms * multiplier,
                                     token_sha=bench.text_sha(str(tokens)),
                                     cap_phases=[min(130, tokens), max(0, tokens - 130)])
            return bench.run("speed", cases, post, 3, {})

        base, candidate = trial(1), trial(2)
        result = bench.compare_performance(stored_report(base), stored_report(candidate))
        self.assertEqual((result["base"]["tps"], result["base"]["median"]), (64, 80))
        self.assertEqual((result["base"]["first_phase_max"], result["base"]["below_token_limit"]), (130, 4))
        self.assertEqual((result["identical_token_text"], result["identical_rates"]), (8, [64, 32]))
        self.assertEqual((result["matched"], result["percent"]), (8, -50))
        candidate["rows"][0]["prompt_sha256"] = "0" * 64
        with self.assertRaisesRegex(bench.BenchError, "Invalid speed prompt sequence"):
            stored_report(candidate)

    def test_bad_responses_fail_safely_without_retry_or_body_echo(self):
        client = bench.NanoClient(1234, FIXTURE_KEY)
        with patch.object(bench.http.client, "HTTPConnection") as factory:
            connection = factory.return_value
            response = connection.getresponse.return_value.__enter__.return_value
            response.status = 307
            self.assertRaisesRegex(bench.BenchError, "HTTP status 307", client, {})
            response.read.assert_not_called()
            connection.request.assert_called_once()
            connection.close.assert_called_once()
            response.status = 200
            response.read.return_value = FIXTURE_KEY.encode()
            with self.assertRaisesRegex(bench.BenchError, "invalid JSON") as error:
                client({})
            self.assertNotIn(FIXTURE_KEY, str(error.exception))
            response.read.return_value = json.dumps({"token_sha": "f" * 64}).encode()
            self.assertRaisesRegex(bench.BenchError, "Reflected credential", bench.NanoClient(1234, "f" * 64), {})
        self.assertRaisesRegex(bench.BenchError, "GOLDEN_API_KEY", bench.NanoClient, 1234, "")
        case = bench.Case("story", "Fixture")
        self.assertRaisesRegex(bench.BenchError, "generation exceeded", bench.response_row, "speed", case,
                               nano_response(VISIBLE, tokens=257), 0)
        self.assertRaisesRegex(bench.BenchError, "Nano timings", bench.response_row, "speed", case, {}, 0)
        self.assertRaisesRegex(bench.BenchError, "phase counts", bench.response_row, "speed", case,
                               nano_response(VISIBLE, cap_phases=[130]), 0)


if __name__ == "__main__":
    unittest.main()
