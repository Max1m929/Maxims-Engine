#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

die() { printf 'maxims-rc: %s\n' "$*" >&2; exit 1; }

[[ $# -le 1 ]] || die 'unexpected arguments (see --help)'
mode="${1:-build}"
case "$mode" in
    -h|--help)
        printf '%s\n' 'Usage: bash build.sh [--check | --check-llama | --help]' \
            '  --check        Verify both resolved source trees and shared helpers.' \
            '  --check-llama  Also verify the pinned local LLAMA_DIR checkout.' \
            '  no arguments   Build both sm_60 engines and the shared native helpers.'
        exit 0 ;;
    build|--check|--check-llama) ;;
    *) die 'unknown argument (see --help)' ;;
esac

caller_dir="$PWD"
unset CDPATH
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
root="$PWD"

sha256sum --strict --check --quiet helpers/sources.sha256
printf '%s\n' 'Verified performance (V5.5), quality (v51r), and shared helper sources.'
[[ "$mode" != --check ]] || exit 0

: "${LLAMA_DIR:?Set LLAMA_DIR to the pinned local llama.cpp checkout (see INSTALL.md)}"
[[ "$LLAMA_DIR" == /* ]] || LLAMA_DIR="$caller_dir/$LLAMA_DIR"
llama_dir=$(realpath -e -- "$LLAMA_DIR")
llama_rev=b8cf501a3b19f7c474770e1af8dc87d58af4f9de
export GIT_OPTIONAL_LOCKS=0 GIT_NO_LAZY_FETCH=1 GIT_TERMINAL_PROMPT=0 GIT_ALLOW_PROTOCOL=''
head=$(git -C "$llama_dir" rev-parse --verify HEAD)
[[ "$head" == "$llama_rev" ]] || die "llama.cpp HEAD is $head; expected $llama_rev"
changes=$(git -C "$llama_dir" -c core.fsmonitor=false status \
    --porcelain --untracked-files=normal --ignore-submodules=none)
[[ -z "$changes" ]] || die 'llama.cpp checkout has tracked or untracked changes'
[[ -f "$llama_dir/CMakeLists.txt" && -f "$llama_dir/include/llama.h" &&
   -f "$llama_dir/ggml/include/ggml.h" && -f "$llama_dir/tools/mtmd/mtmd-helper.h" ]] \
    || die 'llama.cpp checkout is missing required source files'
printf 'llama.cpp: %s (clean)\n' "$llama_rev"
[[ "$mode" != --check-llama ]] || exit 0

[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] \
    || die 'native build requires Linux x86_64'
[[ -z "${NVCC_PREPEND_FLAGS:-}${NVCC_APPEND_FLAGS:-}" ]] || die 'unset extra NVCC flags'
[[ -z "${CFLAGS:-}${CXXFLAGS:-}${LDFLAGS:-}" ]] || die 'unset CFLAGS, CXXFLAGS and LDFLAGS'

find_compiler() {
    local tool="$1"
    if [[ "$tool" == */* && "$tool" != /* ]]; then
        tool="$caller_dir/$tool"
    fi
    type -P -- "$tool" || die "compiler not found: $1"
}

cc=$(find_compiler "${CC:-gcc-13}")
cxx=$(find_compiler "${CXX:-g++-13}")
nvcc=$(find_compiler "${NVCC:-nvcc}")
cc_version=$("$cc" -dumpfullversion)
cxx_version=$("$cxx" -dumpfullversion)
[[ "$cc_version" == 13.* && "$cc_version" == "$cxx_version" ]] \
    || die 'use a matching GCC/G++ 13 toolchain'
nvcc_version=$("$nvcc" --version)
[[ "$nvcc_version" == *'release 12.9,'* ]] || die 'use CUDA Toolkit 12.9'
jobs="${JOBS:-2}"
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || die 'JOBS must be a positive integer'
printf 'GCC/G++: %s\n%s\n' "$cc_version" "$nvcc_version"

export CUDA_VISIBLE_DEVICES=''
out="$root/build"
llama_build="$out/llama"
lib="$llama_build/bin"
mkdir -p -- "$out"
exec 9<"$out"
flock -n 9 || die 'another build is using this output directory'

cmake --fresh -S "$llama_dir" -B "$llama_build" -G 'Unix Makefiles' \
    -DCMAKE_C_COMPILER="$cc" -DCMAKE_CXX_COMPILER="$cxx" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON -DBUILD_SHARED_LIBS=ON \
    -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DLLAMA_CURL=OFF \
    -DGGML_CUDA=OFF -DGGML_RPC=OFF -DGGML_BACKEND_DL=OFF -DGGML_NATIVE=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_TOOLS=ON
cmake --build "$llama_build" --target llama mtmd --parallel "$jobs"
for name in ggml-base ggml llama mtmd; do
    [[ -f "$lib/lib$name.so" ]] || die "expected lib$name.so in build/llama/bin"
done

stage=$(mktemp -d "$out/.native.XXXXXXXX")
trap 'rm -f -- "$stage/engine-performance" "$stage/engine-quality" "$stage/m5n_tok" "$stage/vis27"; rmdir -- "$stage"' EXIT

for profile in performance quality; do
    src="src/$profile"
    engine="$stage/engine-$profile"
    "$nvcc" --cudart shared -DM5N_ARCH=60 -DIQ_BLOCK_X_SWIZZLE -DIQ_LATTICE_UNPACK \
        -DIQ_Q4_FAST -DIQ_Q5_VERIFY_RPW=2 -DIQ_Q5_PACKED -DIQ_SPECIALIZE -DIQ_BLOCK_GEMM \
        -O3 -std=c++17 -arch=sm_60 -ccbin "$cxx" -diag-suppress 177 -lineinfo -Xptxas=-v \
        -o "$engine" "$src/m5n.cu" "$src/gguf_min.cpp" "$src/q4e_serve.cpp" "$src/iq_dense.cpp" \
        -I"$llama_dir/ggml/include" -L"$lib" -lggml-base -lcublas

    # v51build checks the CUDA peer imports; only Performance adds peer prefill copies.
    expected=$'cudaDeviceCanAccessPeer\ncudaDeviceEnablePeerAccess'
    if [[ "$profile" == performance ]]; then
        expected+=$'\ncudaMemcpyPeerAsync'
    fi
    imports=$(nm -D --undefined-only "$engine" | awk '{
        name = $NF
        sub(/@.*/, "", name)
        if (tolower(name) ~ /peer/) print name
    }' | sort)
    [[ "$imports" == "$expected" ]] || die "unexpected CUDA peer imports for $profile: $imports"
done

"$cxx" -O2 -std=c++17 -pthread -I"$llama_dir/include" -I"$llama_dir/ggml/include" \
    -o "$stage/m5n_tok" helpers/m5n_tok.cpp -L"$lib" -Wl,-rpath-link,"$lib" -lllama

"$cxx" -O2 -std=c++17 -I"$llama_dir/include" -I"$llama_dir/ggml/include" \
    -I"$llama_dir/tools/mtmd" -o "$stage/vis27" helpers/vis27.cpp \
    -L"$lib" -Wl,-rpath-link,"$lib" -lmtmd -lllama -lggml -lggml-base

for name in engine-performance engine-quality m5n_tok vis27; do
    [[ -x "$stage/$name" ]] || die "build did not produce executable $name"
done
for name in engine-performance engine-quality m5n_tok vis27; do
    mv -fT -- "$stage/$name" "$out/$name"
done
sha256sum build/engine-performance build/engine-quality build/m5n_tok build/vis27
