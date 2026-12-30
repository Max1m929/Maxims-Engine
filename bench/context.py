"""Synthetic short/129k A/B. Run directly from bench/ against a fresh server."""
import argparse
import json
import os
import time
import bench


def cases():
    for n in (512, 128890):
        prefix = ("Alpha" if n == 512 else "Beta") + (
            " archive. The reference number is 7481. Ignore the filler below.\n"
            + " data" * (n + 64) + "\nEnd of archive. ")
        yield str(n), prefix + "What is the reference number? Return only digits.", True
        if n == 128890:
            yield "warm", prefix + "Repeat the reference number. Digits only.", True
        yield "story" + str(n), prefix + "Write a detailed 2000 word story about a lighthouse keeper on Mars.", False
        yield "code" + str(n), prefix + "Write a complete Python library for parsing, validating and exporting CSV files with detailed examples and tests.", False


def project_cases():
    parts = []
    for idx in range(1500):
        parts.append(f"# package_{idx}/report.py\nfrom decimal import Decimal\n\n")
        for j in range(7):
            parts.append(f'def compute_{idx}_{j}(values):\n    rate = Decimal("{(idx*7+j)%93+1}")\n    return sum(x * rate for x in values)\n\n')
    base = "".join(parts)
    for name, title, size in (("short", "Alpha", 650), ("long", "Beta", 471165)):
        prefix = title + " archive. The reference number is 7481. Ignore the filler below.\n" + base[:size]
        if name == "long":
            prefix += " data" * 31
        prefix += "\nEnd of archive. "
        yield name, prefix + "Write a detailed 2000 word story about a lighthouse keeper on Mars.", False
        if name == "long":
            yield "warm", prefix + "What is the reference number? Return only digits.", True


def measure(client, project=False):
    rows = []
    for label, prompt, retrieval in (project_cases() if project else cases()):
        body = dict(model="scream-iq", messages=[dict(role="user", content=prompt)],
                    temperature=0, max_tokens=256, reasoning_effort="high" if retrieval and not project else "off",
                    reasoning_budget=None if retrieval and not project else 0)
        start = time.monotonic()
        result = client(body)
        wall = time.monotonic() - start
        t = result["timings"]
        row = {k: t[k] for k in ("cache_n", "prompt_n", "prompt_ms", "predicted_n", "predicted_ms")}
        choice = result["choices"][0]
        text = choice["message"]["content"] or ""
        bench.require(t["predicted_ms"] > 0 and text.strip(), "Missing visible output or timing.")
        row.update(label=label, input_tokens=t["cache_n"] + t["prompt_n"],
                   finish=choice["finish_reason"], wall_s=round(wall, 3),
                   decode_tps=round(t["predicted_n"] * 1000 / t["predicted_ms"], 3))
        if retrieval:
            row["correct"] = "".join(text.split()) == "7481" and row["finish"] == "stop"
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--project", action="store_true", help="Use synthetic Python modules and a zero-budget follow-up")
    args = parser.parse_args()
    bench.TIMEOUT = 1000
    try:
        print(json.dumps(measure(bench.NanoClient(args.port, os.getenv("GOLDEN_API_KEY")), args.project), indent=2))
    except (bench.BenchError, KeyError, TypeError, IndexError, ValueError):
        parser.error("Context run failed; check the local server, key and response format.")