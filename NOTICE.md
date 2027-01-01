# Attribution and scope

Maxims Engine is an unofficial modification of [Megla123/Scream-P100's
engine-m5n](https://github.com/Megla123/Scream-P100/tree/462854e0f9a7c4a9f26f3bb06a3dff5788570164/engine-m5n).
Thanks to Megla123 for the P100 implementation, and to Niko1221 and the
Strata contributors for the foundations. See the [MIT license](LICENSE)
and [upstream notice](https://github.com/Megla123/Scream-P100/blob/462854e0f9a7c4a9f26f3bb06a3dff5788570164/NOTICE.md).
The native engine, serving adapter, tokenizer and vision helpers build on
this work. Neither upstream endorsement nor official model support is implied.

Local work includes IQ2 resident expert kernels, dense Q8 staging, compact
Q5 output, multi-row verification, GPU exchange checks, chunked prefill,
cache handling, reasoning budgets, the launcher and the measurement kit.
Development and testing included AI assistance.

Thanks to **Junk GPU Lab** for the [404 Engine](https://github.com/junkgpulab/404-engine/tree/373bc238f7bd149e5b40360995bccf234e03bc3b)
and the [walkthrough](https://www.youtube.com/watch?v=q1N5hxv9Bo0) that
inspired experiments with overlapping work and memory access. The optional
Python speed protocol uses separately supplied 404 benchmark inputs. The
404 Engine is a different project and is not included here.

The IQ tables derive from `ggml-common.h` in
[llama.cpp](https://github.com/ggml-org/llama.cpp/tree/b8cf501a3b19f7c474770e1af8dc87d58af4f9de).
See the [ggml authors' MIT license](third_party/llama-LICENSE). The libraries
are built separately. CUDA, Python packages, the [Mistral AI model](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
the Unsloth GGUF and vision projector are separate and subject to their own terms.
No weights, personal data or third-party benchmark datasets are distributed.
## V5.5 additions

The optional concise-think adapter is by [rdsm](https://huggingface.co/rdsm/NemoChonk-Nano-95B-A7B-Preview-concise-think-lora). See the [MLX reference](https://github.com/regismesquita/rdsm-omlx-chonk-m1max). The Pascal port and packing utility ship without weights. The disabled ATS code adapts [Scream-P100 short attention](https://github.com/Megla123/Scream-P100/blob/3d47b7a266fd8e5b5eecd33b1e7d10b3a6afd6ad/engine-m5n/src/m5n_atw.cuh); its MIT notice is retained in `src/performance/m5n_ats.cuh`.
