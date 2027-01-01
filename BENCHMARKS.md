# V5.5 Experimental measurements

Two Tesla P100 PCIe 16 GB, 125 W each, Xeon W-2125, 32 GB RAM, Linux,
CUDA 12.9, driver 580.196.07. Serial requests, mapped host exchange,
lookup 0, no MTP or graphs. External cooling and fault monitoring.
Times exclude model loading and cooling between requests. Decode rates
exclude prefill. The final replay and programming tests used the same
native Performance binary. The public launcher packages the settings
without the lab's machine-specific supervisor.

## Long-context replay on the final build

A synthetic archive with a reference number was followed by a story prompt,
a question about the number, then the original story prompt. The model was
already resident; the first request had no cached prefix. Temperature zero,
adapter off, reasoning budget zero, 256 generated tokens per story plus a
forced reasoning boundary. The short answer was **7481**.

| Checkpoint policy | Reused tokens | Question | Return | Return IDs vs cold |
|---|---:|---:|---:|---|
| Earlier integration, short tail | 191,936 | 1.024 s | 4.429 s | First difference at index 77 |
| Additional tail disabled | 188,416 | 10.532 s | 13.445 s | Identical |
| V5.5 full-block checkpoint | 191,488 | 2.189 s | 5.440 s | Identical |

Cold request: 192,006 input tokens, 460.861 s total, 74.76 tok/s decode.
The next two requests read only 512 and 518 tokens. Return decode: 74.91 tok/s.
The fix prevents a short follow-up from recreating the old partial-block
checkpoint in the split-index regime. The first two controls used earlier
builds. These are individual observations, not a general speed ratio or
a broad quality test at 192K. No 256K or 512K claim.

## Programming regression on the final build

High, temperature zero, no separate reasoning cap, concise-think 1.0.
Twelve implementation tasks passed 114/114 assertions; eight debugging
tasks passed 77/77. Ten simulated tool workflows succeeded, including five
retry cases. All 20 visible code outputs matched both earlier runs.
No forced reasoning exits or length cutoffs. The 191 assertions are not
191 independent tasks. This was a separate short-context local suite.

| Configuration | Passed | Sum of HTTP times |
|---|---:|---:|
| V5.4 1.0 | 191/191 | 239.362 s |
| Earlier integration without revised IQ2 UP headers | 191/191 | 242.009 s |
| V5.5 1.0 | 191/191 | 237.197 s |

Single runs do not establish a reliable speed gain. The local task suite
and prompts are not bundled. The separate endpoint smoke test exercised
GPU vision, a tool call and its result, and authenticated streaming.

## Development comparisons, not final-build scores

- **IQ2 UP:** in a short ABBA comparison before the checkpoint fix, the
  earlier integration averaged 87.196 tok/s versus 89.197 with both revised
  headers. Each run matched all 3,080 recorded IDs. LoRA was off.
- **Tool cache:** on 36,122-token synthetic branches, three follow-ups
  totaled 17.378 s on V5.4 and 4.756 s with the hybrid policy (72.63% less
  time, or 13.10% less including the initial cold request). The branches
  read 538, 538 and 66 tokens and matched cold IDs. Not an end-to-end agent score.
- **Full Q5:** the selected 4×4 configuration matched 6,291,456 reference
  logits bit for bit. The projection was about 11% faster in isolation.
- **Not selected:** short-attention ATS ran at 87.249 vs 87.379 tok/s and
  stays disabled. The warp index search was slower despite identical scores.
  The BF16 alternative was not adopted. No redundant host wait was proven
  safe to remove. A near-end partial checkpoint was faster but failed replay.
- Earlier High math/logic results (194/200 with LoRA 1.0) came from the
  incomplete integration, not the corrected build. The adapter is a coding
  option, not a universal quality recommendation.

The following historical results use different binaries and transfer modes.
The original [benchmark kit](bench/README.md) covers those older workloads.

---

# Maxims Engine · V5.1 RC measurements

**Hardware:** two Tesla P100 PCIe 16 GB, Gen3 ×16, 125 W limit each,
Dell Precision T5820, Xeon W-2125, 32 GB RAM. Linux, CUDA 12.9, driver
580.196.07. Single client, one request at a time. Results below use the
development builds with peer exchange, a temporary IOMMU-off boot and
external cooling and fault monitoring. The portable launcher defaults to
host exchange. No power or boot configuration is changed by the package.

## Comparison with Scream-P100

[Scream-P100, 30 December 2026](https://github.com/Megla123/Scream-P100/blob/1f8c019ca5f4eb7e4c8dca5c52a6ef0a3f003880/README.md#L700)
reports **153 tok/s for new code** and **180 tok/s for a file edit** with
Nano MXFP4. Its [HPE DL380 Gen10](https://github.com/Megla123/Scream-P100/blob/1f8c019ca5f4eb7e4c8dca5c52a6ef0a3f003880/README.md#L353-L356)
has two Xeon Bronze 3106 CPUs and 104 GB of RAM, with one P100 per CPU.
Our Dell uses one Xeon W-2125 and 32 GB of RAM. Both hosts have two
16 GB P100 PCIe cards at 125 W each.

We measured Nano UD-IQ2_XXS with lookup drafting on 80 Python prompts.
Our peak is the fastest individual prompt, not a file-edit benchmark.
The workload, weight format, drafting method and host differ. These tests
do not isolate the effect of RAM, CPU or PCIe topology on throughput.

## Reasoning and answer quality

Same 100 math and 100 logic prompts in German, temperature 0, maximum 160
generated tokens including a 128-token reasoning budget. The first phase
is capped at 130. A natural answer that hits that internal boundary can
continue within the total allowance. We count a correct integer only if the
entire visible answer matches after normalization and generation stops
normally. All rows below had zero input cache hits, invalid answers,
length terminations and empty replies. The seconds-per-hit column divides
the time of **all** HTTP requests, including misses, by the number correct.
Decode rates divide total generated tokens, including reasoning, by total
reported decode seconds. Server startup is excluded.

| Build | Lookup | Math | Logic | Decode tok/s | HTTP seconds | Seconds/hit |
|---|---:|---:|---:|---:|---:|---:|
| V5, controlled boundary | 3 | 96 | 71 | 75.730 | 327.551 | 1.961 |
| Quality | 3 | 95 | 72 | 79.010 | 317.224 | 1.900 |
| Performance | 3 | 96 | 69 | 91.495 | 278.281 | 1.687 |
| Performance | 0 | 96 | 69 | 87.277 | 290.346 | 1.760 |
| Performance repeat | 3 | 96 | 69 | 90.746 | 280.887 | 1.702 |

The two Performance lookup passes pooled to **91.119 tok/s**. Each of the
three Performance passes produced 21,217 tokens and identical token and
visible-text hashes for all 200 cases. Versus V5, Performance changed 112
token sequences and 15 visible replies: two gains, four losses (exact
two-sided McNemar p = 0.6875). This does not establish equivalence. We
selected configurations using these same tasks; the families are related
and the repeat is not an independent holdout.

## Generation speed

Eight 256-token requests with a 128-token reasoning budget: **89.881 tok/s**
pooled with lookup, 87.368 serial, identical outputs. With lookup the story
ran at 78.030, code at 89.329 and the repetition task at 100.270 tok/s.

For Python80 we used the 404 project's prompts with Nano's own template,
temperature 0, budget 0, 8,192-token limit and three excluded warm-ups.
Both builds completed 80/80 normally without prompt cache reuse. Generated
programs were **not executed or graded**. This measures a different workload
from reasoning, and is not the 404 Engine's own Qwen benchmark.

| Build | Tokens | Pooled tok/s | Median | Peak | Tasks above 100 tok/s |
|---|---:|---:|---:|---:|---:|
| V5 | 12,658 | 92.779 | 94.488 | 103.766 | 12 |
| Performance | 12,631 | 115.473 | 118.060 | 129.513 | 79 |

The 68 pairs with identical token and text hashes averaged 93.555 versus
116.337 tok/s pooled. The other 12 outputs changed.

## Context and cache

Performance, high-effort reference retrieval, 1,024-token chunks. The first
column counts tokens after chat formatting. These are **prefill** times,
not time for an entire response. At 65,646 tokens the same configuration
with host prefill (still peer decode) took 186.202 s. The peer and host
prefill outputs matched exactly.

| Input | Cached | Newly processed | Prefill |
|---:|---:|---:|---:|
| 8,302 | 0 | 8,302 | 16.690 s |
| 32,878 | 0 | 32,878 | 76.618 s |
| 32,877 | 32,768 | 109 | 0.470 s |
| 65,646 | 0 | 65,646 | 182.121 s |
| 65,645 | 61,440 | 4,205 | 14.857 s |
| 129,000 | 0 | 129,000 | 450.122 s |
| 128,999 | 126,976 | 2,023 | 10.063 s |

The reference number near the start was recovered on both 129k retrieval
requests. The full requests took 453.547 and 15.131 seconds. This is a
synthetic archive with repeated filler, not a document comprehension score.
Peak temperature was 61 °C on both cards, minimum free VRAM 1,530 MiB each.

### Does decoding slow down?

Yes. Same story instruction, temperature zero, reasoning budget zero and
256 generated tokens at both lengths. The output hashes differ. Both
reached the requested limit, so these are throughput samples, not finished
stories. The change in effort changes the formatted prefix: the long story
read **all 129,006 tokens again**, taking 452.511 s before decode.

| Request | Formatted input | Cached | Generated | Decode tok/s |
|---|---:|---:|---:|---:|
| Short story | 628 | 0 | 256 | 80.979 |
| Long story | 129,006 | 0 | 256 | 18.443 |
| Long code | 129,009 | 126,976 | 256 | 18.704 |
| Warm number retrieval | 128,999 | 126,976 | 91 | 19.083 |

The short code sample stopped after only 44 tokens, so it is excluded from
the length-matched comparison. The story lost 77.2% of its decode rate.
Caching helped prefill, but did not restore short-context decode speed.
The RC uses a 16,384-position GPU ring with older K/V rows in host memory;
cache misses fetch rows over PCIe. This is a plausible contributor, not
an isolated measurement of its cost. Dense Q8 conversion is distinct from
quantizing the K/V cache. The configured 196,608-token limit was not filled
in these tests. See [context.py](bench/context.py) for the workload.

## Portable build validation

Both profile executables were compiled from the packaged sources with
CUDA 12.9 for sm_60 on Linux. We tested the actual launcher, server,
tokenizer, pixel helper and freshly built libraries on two P100s. For
each profile we started one host-mode server and one peer-mode server.
All four configurations answered the arithmetic question, read the image
and retrieved the reference from an 8,302-token prompt: **12/12 normal
stops**. All twelve token hashes matched their development controls.
These checks do not constitute a full rerun of the throughput suites
on the portable build.

| Linux executable | SHA-256 on the test machine |
|---|---|
| Performance | `5ebc88f266b34773e7a2cd277f56cc41e9a3883858061fed87325b6accfe984f` |
| Quality | `492f6bfac00e0d212d9bbe821dfd3dbe4695d95989bf32d83a9d0fb5713f30b9` |

These hashes identify test binaries, not a byte-reproducible compiler
output requirement. The distribution is source only. See the
[benchmark kit](bench/README.md) for the commands and input pins.

### Portable build: second 129k document

We replaced the repeated filler with synthetic Python modules and ran
Performance with peer exchange and a zero reasoning budget. Both story
requests generated 256 tokens and reached the cap. The 235-token input
gave **88.471 tok/s**; 129,006 fresh input tokens gave **18.595 tok/s**
(455.453 s prefill, 469.664 s entire request). The follow-up correctly
recovered the number from the beginning with 126,976 tokens reused and
2,024 new, taking 10.236 s prefill and 10.792 s total. Its five output
tokens are too few for a sustained speed estimate. The two long stories
therefore agree within 1% in decode rate despite different documents.
This is not a replay of earlier K/V-quantized benchmarks with tool schemas.
Reproduce with `python -B bench/context.py --project`.

## Controlled long-context experiment

V5.2 experimental, Performance, peer exchange, lookup 3. In both arms
we limited the first generation phase to one token when the reasoning
budget was zero. This removes a timing-dependent difference in the
transition to visible text. The V5.1 column below uses the original
V5.1 Performance executable with that same server adjustment. Earlier
tables report the original protocol and should not be pooled with this one.

| Same synthetic Python archive | V5.1 control | V5.2 GPU index |
|---|---:|---:|
| 235 input, 256 output (tok/s) | 88.130 | 89.674 |
| 129,006 fresh input, 256 output (tok/s) | 19.296 | 71.524 |
| Fresh prefill (s) | 456.757 | 280.323 |
| Follow-up: 126,976 cached + 2,024 new, prefill (s) | 10.200 | 4.652 |
| Story repeated after follow-up (tok/s) | 19.112 | 73.348 |

All six output sequences matched across arms, including arithmetic,
vision, both stories, the reference number and the repeated story.
Both stories reached the 256-token limit. The reference number was
correct; it took only four generated tokens, too few for a rate claim.
One run per arm; this is a throughput comparison, not a long-context
quality benchmark. Run `python -B bench/context.py --project` against
a fresh server to exercise the short story, long story and follow-up.

### 192k input on V5.2 Performance

Using the same fixed-start protocol, a longer synthetic Python archive
and the same story instruction, the initial **192,006 fresh input tokens**
took 428.671 s to read. The model generated 256 tokens at **72.591 tok/s**
(432.770 s end to end). A follow-up retrieved the correct number from the
beginning: 188,416 reused + 3,584 new tokens, 8.545 s prefill and 9.160 s
total. Repeating the story reused 188,416 tokens, read 3,590 and generated
the same 256 tokens at **72.932 tok/s**. Both stories hit the output cap.
The GPUs peaked at 67 and 66 °C, with at least 1,212 MiB free per card
in the samples. This is one document and one retrieval probe. The 129k
and 192k outputs differ, and index scoring splits across GPUs above
131,072 positions; these rates do not establish constant scaling.
Reproduce with `python -B bench/context.py --project-192k`.

### V5.2 context sweep and quality control

One fresh Python archive per length, the same story instruction, 256 tokens
generated per request. The 192k row comes from the separate run above.
The 129k row is a second run of the controlled GPU-index configuration.

| Input tokens | Prefill (s) | Decode (tok/s) |
|---:|---:|---:|
| 235 | 0.552 | 88.646 |
| 4097 | 8.294 | 84.177 |
| 16385 | 33.981 | 79.078 |
| 32768 | 69.007 | 77.734 |
| 65536 | 140.992 | 75.960 |
| 129006 | 285.318 | 73.074 |
| 192006 | 428.671 | 72.591 |

Eight additional prompts from the speed suite shared 126,976 cached tokens
at 129,009–129,036 total input tokens. With a zero reasoning budget they
pooled **73.625 tok/s**. Seven reached 256 tokens and the repetition prompt
stopped at 69. These outputs were not graded.

On the same 200 short math and logic cases, V5.2 Performance matched all
200 V5.1 Performance token sequences, texts and finish reasons. It scored
96/100 math and 69/100 logic at 91.311 tok/s, 279.176 s total and 1.692 s
per correct answer. This checks short-task parity, not accuracy at 192k.
