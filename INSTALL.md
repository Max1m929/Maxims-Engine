# Maxims Engine RC — offline Linux build

Build both Tesla P100 (`sm_60`) engines on Linux x86-64. The build uses a local
toolchain and a local llama.cpp checkout. It needs no GPU, model files or
Python packages to compile, and does not start inference.

## Model files

- [Unsloth UD-IQ2_XXS, exact revision](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/230bd63684ec5070de38c6feecec8ce2767de429/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf) - 26,760,020,512 bytes. SHA256 `72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839`.
- [Required vision projector Q8_0](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf) - SHA256 `8684b6ce25ab0206fb4fdcf61d491ad9ae9d685c5f0282b580aee67778061345`.

Verify both hashes before loading. The launcher checks names and sizes only.

## What to provide

- **Resolved engine sources:** `src/performance/` from `v51sp` and
  `src/quality/` from `v51r`. Both directories already contain all 27 files. [`helpers/sources.sha256`](helpers/sources.sha256) lists and
  pins the exact release files, including each profile's `m5n.cu`. Preserve
  their bytes and LF line endings. There is no patch or code generation step.
- **llama.cpp:** a complete, clean local Git checkout at
  `b8cf501a3b19f7c474770e1af8dc87d58af4f9de`. Set `LLAMA_DIR` to its root.
- **Native toolchain:** CUDA Toolkit **12.9** with cuBLAS and the shared CUDA
  runtime, matching **GCC and G++ 13** (same full version), **CMake 3.24+**,
  GNU Make, GNU binutils (`nm`), Bash, Git, GNU Coreutils, `awk`, and
  util-linux `flock`.

## Build both profiles

From the release directory:

```bash
bash -n build.sh
bash build.sh --check
export LLAMA_DIR="$HOME/src/llama.cpp"  # substitute your existing checkout
bash build.sh --check-llama
JOBS=2 bash build.sh
```

`--check` verifies both engine source trees and the two shared Golden helper
sources without invoking build tools. `--check-llama` also checks the commit,
working tree and required checkout paths. Set `CC`, `CXX` or `NVCC` if needed;
the defaults are `gcc-13`, `g++-13` and `nvcc` on `PATH`. `JOBS` controls the
shared library build; the two CUDA compilations run in sequence.

| Output | Purpose |
| --- | --- |
| `build/engine-performance` | `v51sp` engine |
| `build/engine-quality` | `v51r` engine |
| `build/m5n_tok` | Shared local GGUF tokenizer |
| `build/vis27` | Shared pixel preparation for GPU vision |
| `build/llama/bin/` | Shared llama.cpp, ggml and mtmd libraries |

Both engines use the same r31 CUDA compile flags, including `-arch=sm_60`.
The llama.cpp libraries are built once with their CUDA, RPC and CURL support
disabled. The engines link directly against CUDA and cuBLAS. The build checks
the dynamic CUDA peer imports for each profile and prints executable hashes.

## Serve a local model

On the target machine, use two Tesla P100s with a working NVIDIA driver.
The supplied launcher checks that both selected GPUs report configured and
enforced power limits of 125 W. It checks these local GGUF filenames and byte
sizes:

| Argument | Filename | Bytes |
| --- | --- | ---: |
| `--model` | `NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` | 26,760,020,512 |
| `--mmproj` | `mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` | 1,827,190,752 |

Use Python 3.10–3.13 and wheels for your Python version and Linux platform.
Install from an existing local wheelhouse:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip --isolated --disable-pip-version-check install \
    --no-index --only-binary=:all: --find-links ./wheelhouse -r requirements.txt
```

Make the shared libraries visible to the dynamic loader. If CUDA's shared
runtime or cuBLAS is outside the loader's default search path, first set
`CUDA_LIB_DIR` to the appropriate local CUDA 12.9 library directory.

```bash
export LD_LIBRARY_PATH="$PWD/build/llama/bin${CUDA_LIB_DIR:+:$CUDA_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
MODEL=/path/to/models/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf
MMPROJ=/path/to/models/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
read -rs -p 'API bearer token (at least 24 characters): ' GOLDEN_API_KEY
printf '\n'
export GOLDEN_API_KEY

python3 launcher.py --profile performance serve --model "$MODEL" --mmproj "$MMPROJ" --gpus 0,1
```

Stop the foreground server before switching to the other profile:

```bash
python3 launcher.py --profile quality serve --model "$MODEL" --mmproj "$MMPROJ" --gpus 0,1
```

Both profiles use `vis27 --pixels` to prepare images for the native engine.
The launcher sets `M5N_MMPROJ` to the same projector and enables chunked
prefill. The engine's `VIS` command encodes pixels on the GPUs; `GENI` consumes
the resulting embeddings. The shared CPU libraries supply tokenization and
image preparation.

The source-only release does not include built executables, GGUFs, dependency
wheels or the toolchain.

## Optional peer exchange

Start in host mode (the default). Add `--peer` only on compatible Intel
bare-metal systems already configured for peer DMA. This RC requires
`intel_iommu=off` on the current boot and no IOMMU group on either GPU.
Disabling DMA isolation has security implications. The launcher does not
change any boot or power settings. See [NVIDIA's Linux IOMMU guidance](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#iommu-on-linux).
Use the default on other systems.

At startup the native engine checks the boot ID supplied by the launcher,
PCI devices, peer access in both directions and a mailbox test on both
cards. Failure stops startup; omit `--peer` for mapped host exchange.
Performance also uses peer copies for eligible prefill data; Quality keeps
prefill on the host. A launcher `check` does not exercise the native path.

Use actively cooled cards, monitor both temperatures and leave both cards
idle before launch. The lab watchdog was external to this package.
For offline API and launcher checks run `python3 -B -m unittest discover -s tests`.
