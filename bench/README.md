# Nano benchmark reproducibility kit

**Historical protocol:** V5.5 Performance supports only `--lookup 0`.
Use the serial commands only. Lookup-3 comparisons require an older engine.
This kit does not contain the V5.5 local programming or replay suite.

This standalone Python client reproduces three Nano workloads: the paired
200-case integer-answer evaluation, the eight-prompt decode-speed run, and the
optional Python80 run. It needs Python 3.10+ and the standard library only.
Run the commands below from this directory.

The benchmark sends sequential, non-streaming requests to an **already-running**
Nano server at `http://127.0.0.1:<port>/v1/chat/completions`, with model
`scream-iq` and a bearer token from `GOLDEN_API_KEY`. Set that variable locally
to your server's key. The examples use port `8082`; substitute your actual
port. Each request uses a 300-second socket timeout and a fresh connection, with
no retries or redirects. A failed request aborts the run with a nonzero exit
status and no completed JSON report. The comparison commands read saved reports
without making requests.

## 200 math/logic cases

Use the included UTF-8 JSON files (`math.json` and `logic.json`). Each is an
array of exactly 100 objects with `id`, `prompt`, and `answer` fields. IDs must
be `M001`–`M100` and `L001`–`L100` respectively. Prompts must be distinct and
nonblank. Answers must be JSON integers, not numeric strings or booleans. A
`family` field is allowed and ignored. Keep the original file order.

The two included files, `math.json` and `logic.json`, are synthetic German
questions generated locally for this project (ten families per domain).
Both were regenerated and verified against the original evaluation files.
The client sends prompts only, never the answer keys. Default SHA-256 pins:

| Input | SHA-256 |
|---|---|
| Math | `7e88dc7bb703e2a5e90f6945f81c43572ac54e39b6530adbe6408757f437075d` |
| Logic | `23cd7348bec5dbcdb5ad5b18969ab750b80d6a6018d921237bafaee8db065ae5` |

For your own dataset, pass its raw-file hashes with `--math-sha256` and
`--logic-sha256` on every block. Those results reproduce the protocol on your
dataset, not the historical quality scores. Use the same input bytes for all
four blocks.

Run the blocks in order **00, 30, 31, 01** (`lookup depth`, then `half`).
For historical conditions, use a fresh, otherwise idle instance with the
corresponding lookup depth for each block. `--lookup` records the setting you
selected on the server. It is not sent to the API. Set the same
`--lookup 0` or `--lookup 3` on launcher.py before each corresponding run.
The two lookup-3 halves (30 and 31) are sufficient for one profile's score:
add their correct counts; pool generated tokens and decode seconds before
dividing. The four-block comparison instead isolates lookup within a profile.

```sh
python -B bench.py quality --port 8082 --lookup 0 --half 0 --math math.json --logic logic.json > 00.json
python -B bench.py quality --port 8082 --lookup 3 --half 0 --math math.json --logic logic.json > 30.json
python -B bench.py quality --port 8082 --lookup 3 --half 1 --math math.json --logic logic.json > 31.json
python -B bench.py quality --port 8082 --lookup 0 --half 1 --math math.json --logic logic.json > 01.json
python -B bench.py compare-quality 00.json 30.json 31.json 01.json > quality-comparison.json
```

Each domain is shuffled independently with `random.Random(311).shuffle`.
The block takes the corresponding 50 entries from each domain, concatenates
math before logic, and shuffles that block with `random.Random(312).shuffle`.
Each request has a single user message: the exact prompt followed by
`\nAntworte ausschließlich mit der ganzen Zahl.` Temperature is 0, the
total output limit is 160, and the reasoning budget is 128.

A correct answer is the exact reference integer and must finish with `stop`.
The scorer strips surrounding whitespace, converts U+2212 (`−`) to ASCII
minus, and accepts only a whole `[+-]?[0-9]+` match. Leading zeros, `+`, and
negative zero compare by integer value. Empty, invalid, and length-limited
replies are counted; a length-limited correct numeral is still scored wrong.

The paired report verifies input hashes, both halves' coverage, case order,
prompt hashes, and effective prompt length (`prompt_n + cache_n`) in each pair.
It reports overall, math, and logic statistics, including gains, losses,
both-correct/both-wrong counts, percentage-point change, and the exact
two-sided McNemar p-value. Overall is the primary comparison; domains are
descriptive. A non-significant result does not establish equivalence.

## Eight-prompt speed run

The eight fixed workload prompts are included. Each request uses temperature 0,
`max_tokens=256`, and `reasoning_budget=128`. The client records actual tokens
and finish reasons; `below_token_limit` counts requests that generated fewer
than 256. This suite checks the timing contract and measures speed; it does not
judge the answers.

```sh
python -B bench.py speed --port 8082 --lookup 0 > speed-serial.json
python -B bench.py speed --port 8082 --lookup 3 > speed-lookup.json
python -B bench.py compare-performance speed-serial.json speed-lookup.json > speed-comparison.json
```

Use the corresponding ready server for each run. Runs have no added warm-ups.
Use a fresh server or reproduce the same starting cache state for each arm.
The comparison reports all-request pooled rate change and the rates on pairs
matched by generated count, finish, and cache count. It separately reports the
subset with both token and text hashes identical when token hashes are available.

## Optional Python80

Supply your own pinned `speedtest.py` and `tasks.jsonl` files from the
[404 Engine benchmark revision](https://github.com/junkgpulab/404-engine/tree/373bc238f7bd149e5b40360995bccf234e03bc3b). The kit contains neither file and does not fetch
them. Hashes are computed after converting CRLF to LF, as in the original run.

| Input | SHA-256 after CRLF-to-LF normalization |
|---|---|
| `speedtest.py` | `740d3bed5850bc85237c4fece67e964db69a3d385c438a79869b712ee4608133` |
| `tasks.jsonl` | `71f10606cf716bdb3e3e8b483206d392fece798db495dbf8c346c0b019d1eed6` |

```sh
python -B bench.py python80 --port 8082 --lookup 3 --speedtest speedtest.py --tasks tasks.jsonl > python80.json
```

The client parses the literal `ASK` assignment as syntax without importing or
executing the file. It takes the first 80 JSONL prompts in file order and sends
`ASK + prompt + closing triple backticks`. The first prompt runs three times
as warm-up before the 80 measured requests. Warm-up rows are separate and
excluded from all reported aggregates. Request settings are temperature 0,
`max_tokens=8192`, `reasoning_budget=0`, `reasoning_effort="off"`, and
`presence_penalty=0`. Generated code is never executed, evaluated, or stored.
A normal stop does not establish program correctness. Results describe the Nano
server and chat template, not the upstream model benchmark.

If comparing two Python80 runs, save them separately and run
`python -B bench.py compare-performance python80-base.json python80-candidate.json`.

## Reading the reports

- **Decode:** `tps = 1000 × sum(predicted_n) / sum(predicted_ms)`, using Nano's
  reported decode time and all generated tokens, including any reasoning
  tokens counted by the server. Minimum, median, peak and `over100` describe
  individual performance requests (`over100` uses unrounded rates). Pooled
  throughput is not the arithmetic mean of per-request rates. Displayed rates
  are rounded to three decimal places.
- **Timing:** `wall` is monotonic seconds from the HTTP request through JSON
  receipt and parsing, rounded to milliseconds per row. `wall_s` sums the
  measured rows, excluding model loading and Python80 warm-ups.
  `seconds_per_correct` divides this sum by the number correct, including the
  time spent on mistakes. Prefill time, prompt tokens, and cached prompt tokens
  come from Nano's `timings`. A response without the required Nano timing
  fields is not a valid benchmark sample.
- **Hashes:** `sha` is SHA-256 of exact visible UTF-8 text (`null` content is
  treated as empty). `prompt_sha256` hashes the exact user message.
  `token_sha` is the server's diagnostic hash of its token IDs when present;
  it cannot be derived from the visible text. For quality comparisons,
  `value_sha` hashes the case ID, a colon, and the normalized integer, so
  different spellings of the same numeral compare equal. Invalid replies have
  a null value hash. Reports contain no raw prompts, answers, generated code,
  reasoning text, file paths, or credentials. Hashes do not anonymize
  guessable inputs or outputs; only share reports for data you can disclose.
- **Optional diagnostics:** `cap_phases` from the API is recorded as `phases`.
  The original controlled 128-budget trials used a server-side first-phase
  boundary of 130 tokens and allowed continuation at that boundary, within the
  requested total limit. Matching the HTTP settings alone cannot recreate
  that server behavior. If present, `first_phase_max` summarizes the observed
  first phases. `token_hash_rows`, `phase_rows`, and paired `token_hash_pairs`
  indicate evidence coverage; missing hashes are never counted as matches.
- **Draft counters:** The original runners measured actual draft windows from
  server logs. The standalone client does not read logs or infer counters from
  OpenAI-style `usage` fields. If the running server exports optional
  per-request `drafts` as `[windows, accepted, offered]` triples, the client
  sums them, with `[]` for a known request with no draft record. Without
  complete coverage, totals (including `no_draft_log`) are null; `draft_rows`
  identifies how many requests supplied the field.

Record the engine/model build, server configuration (including lookup depth and
the phase boundary), cache conditions, and repetitions separately when claiming
historical comparability. The client cannot verify those settings from the API.

## Offline verification

```sh
python -B -m unittest -v
```

The synthetic fixtures exercise all three workloads, the HTTP contract, both
comparators, scoring, shuffle order, hashes, missing diagnostics, pin
failures, warm-up exclusion, and credential redaction. Tests use an in-memory
HTTP fixture and guard against opening real connections.

## Long context

Run `python -B context.py --port 8082 > context-results.json` with a fresh
server and lookup 3. This can take many minutes: each connection allows
1,000 seconds and the script never retries. It sends a short archive and
a synthetic ~129,000-token archive with a number near the beginning, then
compares retrieval, a warm follow-up and two capped 256-token requests
(story and code; budget zero). Labels identify the filler parameter, not
the token count. Read `input_tokens` for the actual formatted length.
The lab ran arithmetic and vision warm-ups first. Output content may differ;
do not infer correctness or general long-document quality from these timings.

For the portable build cross-check, use `python -B context.py --project`.
This replaces the filler with synthetic Python modules, uses the exact
650- and 471,165-character slices from the measurement, and sets budget
zero for every request including retrieval. The modules are text only.

On the V5.2 experimental branch, run `python -B context.py --project-192k`
against a fresh Performance server with lookup 3 and peer exchange to
test a 701,921-character slice with eight padding words. The 129k and
192k project modes repeat the long story after the reference question.
Check `input_tokens`, `cache_n`, `correct` and `same_tokens` in the output.
The initial long story should have zero cached tokens. Token hashes
include the inserted reasoning boundary; rates count generated tokens only.
