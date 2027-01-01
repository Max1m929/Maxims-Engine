# Maxims Engine · Nano V5.5 Experimental

Run **NemoChonk Nano 95B A7B Preview** on two 16 GB Tesla P100 PCIe cards.
The reference machine has **32 GB of system RAM** and a **125 W limit per GPU**.
This Linux source branch serves one request at a time through an authenticated
OpenAI-style endpoint on loopback. It targets the Unsloth UD-IQ2_XXS GGUF and
the Q8 vision projector. Weights are separate.

[Build and install](INSTALL.md) · [Measured results and limitations](BENCHMARKS.md) · [Credits and licenses](NOTICE.md) · [V5.1 RC](https://github.com/Max1m929/Maxims-Engine/tree/main)

## What's different

- **Long conversations:** at 192,006 input tokens, the controlled return to
  the original prompt reproduced every token after an intervening question.
  The question took 2.19 s; returning took 5.44 s. Cold decode was 74.76 tok/s
  after prefill. This tests one replay, not general long-context reasoning.
- **Tool branches:** the hybrid cache keeps a reusable checkpoint before a
  changing tool result. This reduces repeated prefill on a shared prefix.
- **Serial decode:** IQ2_XXS UP and the full Q5 output projection use revised
  kernels. The launcher uses mapped host exchange, lookup 0 and no CUDA graphs
  or MTP. No peer setup or boot change is needed.
- **Optional coding profile:** with concise-think 1.0, the same native build
  passed 191/191 local functional checks across 20 tasks. The default is off.
  See [adapter setup](INSTALL.md#optional-concise-think-10).

Use `performance` for V5.5. `quality` is an older comparison engine, not a
second V5.5 configuration. The context limit is **196,608 tokens** including
the answer. The output ceiling is **131,072 tokens**, subject to remaining
space. GPU vision and tool calls are supported. High is the default effort;
no separate reasoning cap is applied unless requested.

## First request

Follow [INSTALL.md](INSTALL.md) for the exact files, build and environment.
Use `check` before `serve`. The default exchange uses mapped host memory.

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
The API alias `scream-iq` is retained for existing clients.
