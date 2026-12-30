#!/usr/bin/env python3
"""Reproduce the Nano client workload against an already-running loopback server."""

import argparse
import ast
from dataclasses import dataclass
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
import time


VERSION = 1
HOST = "127.0.0.1"
PATH = "/v1/chat/completions"
MODEL = "scream-iq"
TIMEOUT = 300
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
QUALITY_SUFFIX = "\nAntworte ausschließlich mit der ganzen Zahl."
QUALITY_PINS = {
    "math": "7e88dc7bb703e2a5e90f6945f81c43572ac54e39b6530adbe6408757f437075d",
    "logic": "23cd7348bec5dbcdb5ad5b18969ab750b80d6a6018d921237bafaee8db065ae5",
}
PYTHON_PINS = {
    "speedtest.py": "740d3bed5850bc85237c4fece67e964db69a3d385c438a79869b712ee4608133",
    "tasks.jsonl": "71f10606cf716bdb3e3e8b483206d392fece798db495dbf8c346c0b019d1eed6",
}
SPEED_PROMPTS = (
    ("story", "Write an original 2000 word story about a lighthouse keeper who finds a mysterious letter. Start directly with the story."),
    ("code", "Write a complete Python library for a train timetable, routes, transfers and earliest arrival using only the standard library. Include at least 20 unittest tests. Output only Python code."),
    ("de", "Schreibe einen ausfuehrlichen deutschen Reisefuehrer mit 25 Etappen fuer eine erfundene Fahrradreise entlang der Seen. Nenne pro Etappe Wetter, Ziel und Verpflegung."),
    ("json", "Output a JSON array with 150 fictional inventory records. Each object has sku, unit_price, quantity and supplier. Start directly with the array."),
    ("sql", "Create a complete PostgreSQL schema and at least 30 detailed example queries for a municipal library. Use only SQL."),
    ("math", "Explain and derive 20 examples of solving systems of linear equations using elimination. Include every calculation."),
    ("zh", "Write a 2500 character tutorial in Mandarin Chinese about growing tomatoes and herbs on a small balcony, including a weekly calendar."),
    ("repeat", "Continue this list up to row 400, preserving exact formatting, no commentary: row 001: blue, green, orange; row 002: blue, green, orange; row 003: blue, green, orange;"),
)
LIMITS = {"quality": (160, 128), "speed": (256, 128), "python80": (8192, 0)}
COUNTS = ("prompt_n", "cache_n", "predicted_n")
TIMES = ("prompt_ms", "predicted_ms")
HEX64 = re.compile(r"[0-9a-f]{64}")
INTEGER = re.compile(r"[+-]?[0-9]+")


class BenchError(Exception):
    """A fixed diagnostic safe to print without input paths or server text."""


@dataclass(frozen=True)
class Case:
    label: str
    prompt: str
    answer: int | None = None


def require(condition, message):
    if not condition:
        raise BenchError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def text_sha(text):
    return sha256(text.encode("utf-8"))


def is_hash(value):
    return isinstance(value, str) and HEX64.fullmatch(value) is not None


def count(value):
    return type(value) is int and value >= 0


def duration(value):
    return type(value) in (int, float) and 0 <= value <= sys.float_info.max


def pinned_read(path, pin, name, *, normalize_crlf=False):
    try:
        data = path.read_bytes()
    except OSError:
        raise BenchError(f"Cannot read {name} input.") from None
    if normalize_crlf:
        data = data.replace(b"\r\n", b"\n")
    require(sha256(data) == pin, f"SHA-256 mismatch for {name} input.")
    return data


def case_ids(prefix):
    return {f"{prefix}{i:03d}" for i in range(1, 101)}


def load_quality(path, pin, domain, prefix):
    data = pinned_read(path, pin, domain)
    try:
        rows = json.loads(data.decode("utf-8-sig"))
    except (ValueError, RecursionError):
        raise BenchError(f"Invalid JSON in {domain} input.") from None
    require(isinstance(rows, list) and len(rows) == 100, f"Expected 100 {domain} cases.")
    cases = []
    for row in rows:
        require(isinstance(row, dict), f"Invalid {domain} case.")
        label, prompt, answer = (row.get(key) for key in ("id", "prompt", "answer"))
        require(isinstance(label, str) and isinstance(prompt, str) and prompt.strip()
                and type(answer) is int, f"Invalid {domain} case fields.")
        cases.append(Case(label, prompt + QUALITY_SUFFIX, answer))
    require({case.label for case in cases} == case_ids(prefix), f"Invalid or duplicate {domain} IDs.")
    return cases


def quality_plan(math_path, logic_path, pins, half):
    math_cases = load_quality(math_path, pins["math"], "math", "M")
    logic_cases = load_quality(logic_path, pins["logic"], "logic", "L")
    require(len({case.prompt for case in math_cases + logic_cases}) == 200,
            "Expected 200 distinct quality prompts.")
    # Each shuffle starts from the original file order and an independently seeded RNG.
    for cases in (math_cases, logic_cases):
        random.Random(311).shuffle(cases)
    start = half * 50
    block = math_cases[start:start + 50] + logic_cases[start:start + 50]
    random.Random(312).shuffle(block)
    return block


def python_plan(speedtest_path, tasks_path):
    source = pinned_read(speedtest_path, PYTHON_PINS["speedtest.py"], "speedtest.py",
                         normalize_crlf=True)
    tasks = pinned_read(tasks_path, PYTHON_PINS["tasks.jsonl"], "tasks.jsonl",
                        normalize_crlf=True)
    try:
        tree = ast.parse(source.decode("utf-8"))
        asks = [node.value.value for node in tree.body
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "ASK" and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)]
        require(len(asks) == 1, "Expected one literal ASK string in speedtest.py.")
        prompts = [json.loads(line)["prompt"] for line in tasks.decode("utf-8").splitlines()[:80]]
        require(len(prompts) == len(set(prompts)) == 80
                and all(isinstance(prompt, str) for prompt in prompts),
                "Expected 80 distinct Python80 prompts.")
    except (ValueError, SyntaxError, KeyError, TypeError, RecursionError):
        raise BenchError("Invalid pinned Python80 inputs.") from None
    cases = [Case(f"task{i}", asks[0] + prompt + "```") for i, prompt in enumerate(prompts)]
    return [Case(f"warm{i}", cases[0].prompt) for i in range(3)] + cases


def request_body(suite, prompt):
    limit, budget = LIMITS[suite]
    body = {
        "model": MODEL, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": limit, "reasoning_budget": budget,
    }
    if suite == "python80":
        body.update(reasoning_effort="off", presence_penalty=0)
    return body


class NanoClient:
    def __init__(self, port, api_key):
        require(api_key and all(33 <= ord(c) <= 126 for c in api_key),
                "Set GOLDEN_API_KEY to the server's bearer token.")
        self.port = port
        self.api_key = api_key

    def __call__(self, body):
        connection = http.client.HTTPConnection(HOST, self.port, timeout=TIMEOUT)
        try:
            connection.request(
                "POST", PATH, json.dumps(body),
                {"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"},
            )
            with connection.getresponse() as response:
                # Direct loopback only; http.client does not follow redirects or use proxies.
                require(response.status == 200, f"HTTP status {response.status}; expected 200.")
                payload = response.read(MAX_RESPONSE_BYTES + 1)
            require(len(payload) <= MAX_RESPONSE_BYTES, "Response exceeded the size limit.")
            result = json.loads(payload)
        except (OSError, http.client.HTTPException, ValueError, RecursionError):
            raise BenchError("Loopback request failed or returned invalid JSON.") from None
        finally:
            connection.close()
        # A diagnostic must not turn a reflected credential into a report field.
        if isinstance(result, dict) and result.get("token_sha") == self.api_key:
            raise BenchError("Reflected credential in response diagnostic.")
        return result


def canonical_integer(text):
    s = text.strip().replace("\N{MINUS SIGN}", "-")
    if INTEGER.fullmatch(s) is None:
        return None
    digits = s.lstrip("+-").lstrip("0") or "0"
    return "-" + digits if s.startswith("-") and digits != "0" else digits


def valid_drafts(drafts):
    return (isinstance(drafts, list) and all(
        isinstance(triple, list) and len(triple) == 3 and all(count(n) for n in triple)
        and triple[1] <= triple[2] for triple in drafts
    ))


def response_row(suite, case, response, wall):
    try:
        choice = response["choices"][0]
        content = choice["message"]["content"]
        finish = choice["finish_reason"]
        timings = response["timings"]
        metrics = {key: timings[key] for key in COUNTS + TIMES}
    except (KeyError, IndexError, TypeError):
        raise BenchError("Response lacks a choice, finish reason, content or Nano timings.") from None
    require(content is None or isinstance(content, str), "Invalid visible content field.")
    require(finish is None or isinstance(finish, str), "Invalid finish reason field.")
    text = content if content is not None else ""
    require(all(count(metrics[k]) for k in COUNTS) and all(duration(metrics[k]) for k in TIMES),
            "Invalid Nano timing or token count.")
    predicted = metrics["predicted_n"]
    require(predicted <= LIMITS[suite][0], "Reported generation exceeded the request limit.")
    if suite != "quality":
        require(text and predicted > 2 and metrics["predicted_ms"] > 0, "Invalid speed response.")
    if suite == "speed":
        require(finish in ("stop", "length"), "Invalid speed finish reason.")
    token_sha = response.get("token_sha")
    require(token_sha is None or is_hash(token_sha), "Invalid Nano token hash.")
    phases = response.get("cap_phases")
    require(phases is None or (isinstance(phases, list) and phases and all(count(n) for n in phases)
                               and sum(phases) == predicted), "Invalid Nano phase counts.")
    drafts = response.get("drafts")
    require(drafts is None or valid_drafts(drafts), "Invalid optional draft counters.")
    row = {
        "label": case.label, "prompt_sha256": text_sha(case.prompt),
        "wall": round(wall, 3), "finish": finish if finish in ("stop", "length") else "other",
        "visible": len(text), "sha": text_sha(text), "token_sha": token_sha,
        "phases": phases, "drafts": drafts, **metrics,
    }
    if suite == "quality":
        value = canonical_integer(text)
        row.update(correct=finish == "stop" and value == str(case.answer), empty=not text.strip(),
                   valid_integer=value is not None,
                   value_sha=text_sha(case.label + ":" + value) if value is not None else None)
    return row


def run(suite, cases, client, lookup, pins, half=None):
    rows = []
    for case in cases:
        body = request_body(suite, case.prompt)
        started = time.monotonic()
        try:
            response = client(body)
            elapsed = time.monotonic() - started
            rows.append(response_row(suite, case, response, elapsed))
        except UnicodeError:
            raise BenchError(f"{case.label}: invalid Unicode input or response.") from None
        except BenchError as error:
            raise BenchError(f"{case.label}: {error}") from None
    measured = rows[3:] if suite == "python80" else rows
    report = {
        "protocol_version": VERSION, "suite": suite, "model": MODEL, "lookup_declared": lookup,
        "input_sha256": pins, "settings": {k: v for k, v in request_body(suite, "").items()
                                         if k not in ("model", "messages")},
        "request_count": len(rows), "rows": measured,
        "summary": quality_stats(measured) if suite == "quality" else performance_stats(measured, suite),
    }
    if suite == "quality":
        report["half"] = half
        report["by_domain"] = {name: quality_stats([row for row in measured if row["label"][0] == p])
                               for name, p in (("math", "M"), ("logic", "L"))}
    elif suite == "python80":
        report["warmups"] = rows[:3]
    return report


def decode_rate(rows):
    milliseconds = sum(row["predicted_ms"] for row in rows)
    if milliseconds > 0:
        return 1000 * sum(row["predicted_n"] for row in rows) / milliseconds
    return None


def rounded(value, places=3):
    return round(value, places) if value is not None else None


def draft_stats(rows):
    available = [row for row in rows if row["drafts"] is not None]
    totals = (None, None, None)
    if len(available) == len(rows):
        triples = [triple for row in available for triple in row["drafts"]]
        totals = tuple(sum(triple[i] for triple in triples) for i in range(3))
    return dict(zip(("windows", "accepted", "offered"), totals),
                draft_rows=len(available),
                no_draft_log=sum(row["drafts"] == [] for row in available) if totals[0] is not None else None)


def timing_stats(rows):
    phases = [row["phases"] for row in rows if row["phases"] is not None]
    return {
        "n": len(rows),
        "tokens": sum(row["predicted_n"] for row in rows),
        "prompt_tokens": sum(row["prompt_n"] for row in rows),
        "cache": sum(row["cache_n"] for row in rows),
        "prefill_ms": round(sum(row["prompt_ms"] for row in rows), 3),
        "decode_ms": round(sum(row["predicted_ms"] for row in rows), 3),
        "wall_s": round(sum(row["wall"] for row in rows), 3),
        "median_s": round(statistics.median(row["wall"] for row in rows), 3),
        "tps": rounded(decode_rate(rows)),
        "stop": sum(row["finish"] == "stop" for row in rows),
        "length": sum(row["finish"] == "length" for row in rows),
        "token_hash_rows": sum(row["token_sha"] is not None for row in rows),
        "phase_rows": len(phases),
        "first_phase_max": max((parts[0] for parts in phases), default=None),
        "multi_phase_rows": sum(len(parts) > 1 for parts in phases) if phases else None,
        **draft_stats(rows),
    }


def quality_stats(rows):
    correct = sum(row["correct"] for row in rows)
    return {
        **timing_stats(rows),
        "correct": correct,
        "invalid": sum(not row["valid_integer"] for row in rows),
        "empty": sum(row["empty"] for row in rows),
        "seconds_per_correct": rounded(sum(row["wall"] for row in rows) / correct) if correct else None,
    }


def performance_stats(rows, suite):
    rates = {row["label"]: decode_rate([row]) for row in rows}
    values = list(rates.values())
    return {
        **timing_stats(rows),
        "by_task": {label: rounded(rate) for label, rate in rates.items()},
        "minimum": rounded(min(values)),
        "median": rounded(statistics.median(values)),
        "peak": rounded(max(values)),
        "over100": sum(rate > 100 for rate in values),
        "nonstop": sum(row["finish"] != "stop" for row in rows),
        "below_token_limit": sum(row["predicted_n"] < LIMITS[suite][0] for row in rows),
    }


def paired_rows(base, lookup):
    require(len(base) == len(lookup), "Paired runs have different sizes.")
    pairs = list(zip(base, lookup))
    require(all(a["label"] == b["label"] and a["prompt_sha256"] == b["prompt_sha256"]
                and a["prompt_n"] + a["cache_n"] == b["prompt_n"] + b["cache_n"] for a, b in pairs),
            "Paired runs differ in order, prompt hashes or total prompt-token counts.")
    return pairs


def hash_changes(pairs, field):
    known = [(a[field], b[field]) for a, b in pairs if a[field] is not None and b[field] is not None]
    return len(known), sum(a != b for a, b in known) if known else None


def compare_quality_rows(pairs):
    base, lookup = zip(*pairs)
    gains = sum(not a["correct"] and b["correct"] for a, b in pairs)
    losses = sum(a["correct"] and not b["correct"] for a, b in pairs)
    both_correct = sum(a["correct"] and b["correct"] for a, b in pairs)
    discordant = gains + losses
    p = min(1.0, 2 * sum(math.comb(discordant, i) for i in range(min(gains, losses) + 1))
            / 2**discordant)
    hash_pairs, token_changes = hash_changes(pairs, "token_sha")
    return {
        "base": quality_stats(base), "lookup": quality_stats(lookup),
        "both_correct": both_correct, "both_wrong": len(pairs) - both_correct - discordant,
        "gain": gains, "loss": losses, "delta_pp": 100 * (gains - losses) / len(pairs),
        "exact_p": round(p, 6), "tokens_changed": token_changes, "token_hash_pairs": hash_pairs,
        "text_changed": sum(a["sha"] != b["sha"] for a, b in pairs),
        "value_changed": sum(a["value_sha"] != b["value_sha"] for a, b in pairs),
        "cache_diff": sum(a["cache_n"] != b["cache_n"] for a, b in pairs),
        "changed_ids": [a["label"] for a, b in pairs if a["correct"] != b["correct"]
                        or a["value_sha"] != b["value_sha"]],
    }


def pair_rates(pairs):
    return [rounded(decode_rate(rows)) for rows in zip(*pairs)] if pairs else [None, None]


def compare_performance_rows(base, candidate, suite):
    pairs = paired_rows(base, candidate)
    comparable = [(a, b) for a, b in pairs if all(a[k] == b[k] for k in ("predicted_n", "finish", "cache_n"))]
    identical = [(a, b) for a, b in pairs if a["token_sha"] is not None
                 and a["token_sha"] == b["token_sha"] and a["sha"] == b["sha"]]
    hash_pairs, token_changes = hash_changes(pairs, "token_sha")
    ra, rb = (decode_rate(rows) for rows in (base, candidate))
    if suite == "speed":
        ra, rb = rounded(ra), rounded(rb)
    return {
        "base": performance_stats(base, suite), "candidate": performance_stats(candidate, suite),
        "percent": round(100 * (rb / ra - 1), 3) if ra else None,
        "matched": len(comparable), "matched_rates": pair_rates(comparable),
        "identical_token_text": len(identical) if hash_pairs else None,
        "identical_rates": pair_rates(identical), "token_hash_pairs": hash_pairs,
        "faster": sum(decode_rate([b]) > decode_rate([a]) for a, b in pairs),
        "changes": {"token_sha": token_changes, **{key: sum(a[key] != b[key] for a, b in pairs)
                    for key in ("sha", "cache_n", "finish", "predicted_n")}},
    }


def validate_row(suite, row):
    require(isinstance(row, dict), "Invalid report row.")
    require(isinstance(row.get("label"), str)
            and all(is_hash(row.get(k)) for k in ("prompt_sha256", "sha"))
            and (row.get("token_sha") is None or is_hash(row["token_sha"]))
            and all(count(row.get(k)) for k in COUNTS + ("visible",))
            and all(duration(row.get(k)) for k in TIMES + ("wall",))
            and row["predicted_n"] <= LIMITS[suite][0]
            and row.get("finish") in ("stop", "length", "other"), "Invalid report row fields.")
    row.setdefault("token_sha", None)
    phases = row.setdefault("phases", None)
    require(phases is None or (isinstance(phases, list) and phases and all(count(n) for n in phases)
                               and sum(phases) == row["predicted_n"]), "Invalid report phases.")
    drafts = row.setdefault("drafts", None)
    require(drafts is None or valid_drafts(drafts), "Invalid report draft counters.")
    if suite == "quality":
        value_sha = row.get("value_sha")
        require(all(type(row.get(k)) is bool for k in ("correct", "valid_integer", "empty"))
                and (is_hash(value_sha) if row["valid_integer"] else value_sha is None)
                and not (row["empty"] and row["valid_integer"])
                and (not row["correct"] or (row["valid_integer"] and row["finish"] == "stop")),
                "Invalid report scoring fields.")
        row.setdefault("value_sha", None)
    else:
        require(row["visible"] > 0 and row["predicted_n"] > 2 and row["predicted_ms"] > 0,
                "Invalid report speed row.")
        if suite == "speed":
            require(row["finish"] in ("stop", "length"), "Invalid report speed finish reason.")


def read_report(path):
    try:
        report = json.loads(path.read_bytes())
    except (OSError, ValueError, RecursionError):
        raise BenchError("Cannot read a benchmark report as JSON.") from None
    require(isinstance(report, dict) and report.get("protocol_version") == VERSION
            and report.get("model") == MODEL and type(report.get("lookup_declared")) is int
            and report["lookup_declared"] in (0, 3), "Incompatible benchmark report.")
    suite = report.get("suite")
    require(suite in ("quality", "speed", "python80"), "Invalid report suite.")
    body = request_body(suite, "")
    expected_settings = {key: value for key, value in body.items() if key not in ("model", "messages")}
    require(report.get("settings") == expected_settings, "Incompatible report request settings.")
    pins = report.get("input_sha256")
    rows = report.get("rows")
    require(isinstance(rows, list) and len(rows) == {"quality": 100, "speed": 8, "python80": 80}[suite],
            "Invalid report row count.")
    for row in rows:
        validate_row(suite, row)
    labels = [row["label"] for row in rows]
    if suite == "quality":
        require(isinstance(pins, dict) and pins.keys() == QUALITY_PINS.keys()
                and all(is_hash(pin) for pin in pins.values()) and report.get("half") in (0, 1)
                and len(set(labels)) == 100
                and all(len(set(labels) & case_ids(p)) == 50 for p in ("M", "L")),
                "Invalid quality report block.")
        expected_requests = 100
    elif suite == "speed":
        require(pins == {} and labels == [name for name, _ in SPEED_PROMPTS]
                and [row["prompt_sha256"] for row in rows] == [text_sha(prompt) for _, prompt in SPEED_PROMPTS],
                "Invalid speed prompt sequence.")
        expected_requests = 8
    else:
        require(pins == PYTHON_PINS and labels == [f"task{i}" for i in range(80)],
                "Invalid Python80 prompt sequence or pins.")
        warmups = report.get("warmups")
        require(isinstance(warmups, list) and len(warmups) == 3, "Missing Python80 warm-ups.")
        for i, row in enumerate(warmups):
            validate_row(suite, row)
            require(row["label"] == f"warm{i}" and row["prompt_sha256"] == rows[0]["prompt_sha256"],
                    "Invalid Python80 warm-up sequence.")
        expected_requests = 83
    require(report.get("request_count") == expected_requests, "Invalid report request count.")
    return report


def compare_quality(reports):
    order = [(r["lookup_declared"], r.get("half")) for r in reports]
    require(all(r["suite"] == "quality" for r in reports) and order == [(0, 0), (3, 0), (3, 1), (0, 1)],
            "Provide quality blocks in order: 00, 30, 31, 01.")
    baseline0, lookup0, lookup1, baseline1 = reports
    pins = baseline0["input_sha256"]
    require(all(r["input_sha256"] == pins for r in reports), "Quality input hashes differ.")
    pairs = paired_rows(baseline0["rows"], lookup0["rows"]) + paired_rows(baseline1["rows"], lookup1["rows"])
    require({a["label"] for a, _ in pairs} == case_ids("M") | case_ids("L"),
            "Quality halves do not cover all 200 cases.")
    return {
        "protocol_version": VERSION, "suite": "quality-comparison", "input_sha256": pins,
        "block_order": ["00", "30", "31", "01"], "all": compare_quality_rows(pairs),
        "math": compare_quality_rows([(a, b) for a, b in pairs if a["label"].startswith("M")]),
        "logic": compare_quality_rows([(a, b) for a, b in pairs if a["label"].startswith("L")]),
    }


def compare_performance(base, candidate):
    suite = base["suite"]
    require(suite in ("speed", "python80") and candidate["suite"] == suite
            and base["input_sha256"] == candidate["input_sha256"],
            "Performance reports must use the same workload and input hashes.")
    return {
        "protocol_version": VERSION, "suite": suite + "-comparison", "input_sha256": base["input_sha256"],
        "base_lookup_declared": base["lookup_declared"], "candidate_lookup_declared": candidate["lookup_declared"],
        **compare_performance_rows(base["rows"], candidate["rows"], suite),
    }


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for suite, help_text in (
        ("quality", "run one 100-case quality block"),
        ("speed", "run eight capped speed prompts"),
        ("python80", "run three warm-ups and 80 pinned prompts"),
    ):
        command = commands.add_parser(suite, help=help_text)
        command.add_argument("--port", type=int, required=True, help="already-running Nano loopback port")
        command.add_argument("--lookup", type=int, choices=(0, 3), required=True,
                             help="declare the server's lookup setting; does not change it")
        if suite == "quality":
            command.add_argument("--half", type=int, choices=(0, 1), required=True)
            for domain, digest in QUALITY_PINS.items():
                command.add_argument(f"--{domain}", type=Path, required=True)
                command.add_argument(f"--{domain}-sha256", default=digest,
                                     help=f"expected raw SHA-256; defaults to the historical {domain} pin")
        elif suite == "python80":
            command.add_argument("--speedtest", type=Path, required=True)
            command.add_argument("--tasks", type=Path, required=True)

    quality = commands.add_parser("compare-quality", help="compare four saved blocks entirely offline")
    for block in ("00", "30", "31", "01"):
        quality.add_argument("block" + block, type=Path, metavar=block + ".json")
    performance = commands.add_parser("compare-performance", help="compare two saved speed/Python80 runs offline")
    performance.add_argument("base", type=Path)
    performance.add_argument("candidate", type=Path)
    return cli


def dispatch(args):
    suite = args.command
    if suite == "compare-quality":
        return compare_quality([read_report(getattr(args, "block" + key)) for key in ("00", "30", "31", "01")])
    if suite == "compare-performance":
        return compare_performance(read_report(args.base), read_report(args.candidate))

    require(1 <= args.port <= 65535, "Port must be between 1 and 65535.")
    half = None
    if suite == "quality":
        half = args.half
        pins = {"math": args.math_sha256.lower(), "logic": args.logic_sha256.lower()}
        require(all(is_hash(pin) for pin in pins.values()), "Expected a 64-digit SHA-256 pin.")
        cases = quality_plan(args.math, args.logic, pins, half)
    elif suite == "python80":
        pins = PYTHON_PINS
        cases = python_plan(args.speedtest, args.tasks)
    else:
        pins = {}
        cases = [Case(label, prompt) for label, prompt in SPEED_PROMPTS]
    client = NanoClient(args.port, os.environ.get("GOLDEN_API_KEY", ""))
    return run(suite, cases, client, args.lookup, pins, half)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = dispatch(args)
        print(json.dumps(result, indent=2, allow_nan=False))
    except BenchError as error:
        print(f"Benchmark error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Benchmark interrupted.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
