![Maxims Engine V5.1 RC — two Tesla P100 accelerators](assets/banner.png)

# Maxims Engine

## 95B on two P100s. Over 100 tok/s on 79 of 80 Python prompts.

**129.51 tok/s peak** and **115.47 tok/s overall** on [Python80](BENCHMARKS.md#generation-speed).
Measured with V5.1 Performance, peer exchange and a 125 W limit per GPU.
This measures code generation speed, not code correctness.

**Why 32 GB matters.** [Scream-P100](https://github.com/Megla123/Scream-P100/blob/1f8c019ca5f4eb7e4c8dca5c52a6ef0a3f003880/README.md#L700)
reports higher rates: 153 tok/s writing new code and 180 tok/s editing a file.
Both systems use two 16 GB P100s at 125 W each. Our goal is to run Nano
on a 32 GB workstation. [Different hosts, models and tests](BENCHMARKS.md#comparison-with-scream-p100)
make these figures unsuitable for a head-to-head ranking.

Run **NemoChonk Nano 95B A7B Preview** locally on two 16 GB Tesla P100 PCIe
cards. This Linux source release candidate targets the **UD-IQ2_XXS** GGUF
and its Q8 vision projector. It serves one request at a time through an
authenticated, OpenAI-style chat endpoint on loopback.

[Install](INSTALL.md) · [Measurements](BENCHMARKS.md) · [Run the benchmarks](bench/README.md) · [Credits](NOTICE.md)

## V5.2 long-context experiment

This branch keeps the full FP16 search index on each GPU in the
Performance profile. It uses 320 MiB more VRAM per card. The actual
key/value cache still uses a 16,384-position GPU ring backed by host RAM.
Both profiles now use a fixed one-token first phase for zero-budget requests.

At **129,006 input tokens**, Performance improved from **19.30 to 71.52 tok/s**
with identical generated IDs in a controlled story test on two P100s.
At **192,006 fresh input tokens**, the longer document yielded
**72.59 tok/s** over 256 generated tokens after 428.67 s of prefill.
[Protocol and limits](BENCHMARKS.md#controlled-long-context-experiment).
The V5.1 RC is on `main`.

## V5.1 profile baselines

| Profile | Dense weights | Math + logic | Decode |
|---|---|---:|---:|
| `performance` | Q8 including stacked GDP inputs | 165/200 | 91.12 tok/s |
| `quality` | Q8 with separate packed GDP keys | 167/200 | 79.01 tok/s |

Measured on a Dell Precision T5820 with **32 GB system RAM and 125 W per
GPU**, using the experimental peer path. These are development measurements,
not guarantees for your machine or the default host path. Performance pools
two runs of the same 200 questions. Quality is the more conservative weight
layout; two extra correct answers on this set do not establish superiority.

Both profiles use the full Q5 output projection, GPU vision, 1,024-token
prefill chunks and lookup depth 3. The 196,608-token context includes the
prompt and response; the output limit is 131,072 or the available room,
whichever is smaller. Weight conversion happens in memory.

**V5.1 long context:** With 129,000 fresh input tokens, reading the synthetic
archive took 450.12 seconds. For a 256-token story, decode dropped from
80.98 to 18.44 tok/s. A cached follow-up read 2,023 new tokens in 10.06 s.
See the [context measurements](BENCHMARKS.md#context-and-cache).

## First request

Follow [INSTALL.md](INSTALL.md) for the exact files, build and environment.
Use `check` before `serve`. The default exchange uses mapped host memory.
For the optional `--peer` path, read the hardware requirements first.

```bash
python3 launcher.py --profile performance check --model "$MODEL" --mmproj "$MMPROJ" --gpus 0,1
python3 launcher.py --profile performance serve --model "$MODEL" --mmproj "$MMPROJ" --gpus 0,1
```

In a second terminal with the same `GOLDEN_API_KEY` set:

```bash
python3 - <<'PY'
import json, os, urllib.request
body = {"model": "scream-iq", "messages": [{"role": "user", "content": "What is 17 times 23?"}],
        "temperature": 0, "max_tokens": 160, "reasoning_budget": 128}
req = urllib.request.Request("http://127.0.0.1:8082/v1/chat/completions",
    data=json.dumps(body).encode(), headers={"Content-Type": "application/json",
    "Authorization": "Bearer " + os.environ["GOLDEN_API_KEY"]})
with urllib.request.urlopen(req, timeout=300) as response:
    print(json.load(response)["choices"][0]["message"]["content"])
PY
```

Use `reasoning_budget: 0` for a text request with no reasoning allowance.
The effort string `off` alone maps to `low`. Omit the budget for images.
The API alias `scream-iq` is retained for existing clients. To run the
serial comparison, launch with `--lookup 0` instead of the default `3`.

## Where it came from

Built on **[Scream-P100](https://github.com/Megla123/Scream-P100)**.
Special thanks to **[Junk GPU Lab](https://github.com/junkgpulab/404-engine)**
for sharing the 404 Engine experiments. [License](LICENSE) · [Attribution](NOTICE.md)