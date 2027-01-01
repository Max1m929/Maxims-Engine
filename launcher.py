#!/usr/bin/env python3
"""Check or run Maxims Engine in the foreground on Linux."""
import argparse
import csv
import hashlib
from decimal import Decimal
import importlib
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BINARIES = ("engine", "m5n_tok", "vis27")
MODEL = ("NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf", 26760020512)
PROJECTOR = ("mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", 1827190752)
GPU_QUERY = (
    "nvidia-smi",
    "--query-gpu=index,uuid,name,power.limit,enforced.power.limit",
    "--format=csv,noheader,nounits",
)
PROFILE = {
    "HL_MODE": "0",
    "M5N_XCHG": "host",
    "M5N_CHUNK": "192",
    "M5N_EFFORT": "high",
    "M5N_TEMP": "0",
    "M5N_MTP": "0",
    "M5N_CACHE_META": "1",
    "M5N_SNAPS": "4",
    "M5N_READ_POWER": "",
    "M5N_IQ_DOWN_COAL": "1",
    "IQ_LONG_K": "1",
    "IQ_W32_STRIPE_MIB": "16",
    "IQ_SUFFIX": "1",
    "IQ_ARM": "suffix",
    "Q4E_LOOKUP_ADAPT": "0",
    "M5N_NQ": "8",
    "M5N_GDP4": "1",
    "M5N_KVRING": "16384",
    "M5N_KVRAM_ON": "16384",
    "M5N_VRAM_FREE": "400",
    "M5N_GRAPHS": "0",
    "M5N_DEVCACHE": "0",
    "M5N_SHORT": "0",
    "M5N_LM": "1",
    "M5N_PF_HALF": "0",
    "M5N_CHUNK_MIN": "16",
    "OPENBLAS_NUM_THREADS": "1",
    "CUDA_CACHE_DISABLE": "1",
}


def pinned_file(path, pin):
    name, size = pin
    if path.name != name or not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"expected {name} ({size} bytes)")
    return path.resolve(strict=True)


def native_paths(profile):
    paths = [ROOT / "build" / target for target in BINARIES]
    paths[0] = paths[0].with_name("engine-" + profile)
    for path in paths:
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f"missing executable build/{path.name}; see INSTALL.md")
    return paths


def gpu_indices(value):
    if not re.fullmatch(r"[0-9]+,[0-9]+", value):
        raise argparse.ArgumentTypeError("provide two GPU indices as INDEX,INDEX")
    indices = tuple(int(index) for index in value.split(","))
    if indices[0] == indices[1]:
        raise argparse.ArgumentTypeError("GPU indices must be distinct")
    return indices


def checked_gpus(indices):
    result = subprocess.run(GPU_QUERY, text=True, capture_output=True, check=True, timeout=10)
    devices = {}
    for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        if len(row) != 5:
            raise ValueError("unexpected nvidia-smi GPU query output")
        index, uuid, name, limit, enforced = (field.strip() for field in row)
        index = int(index)
        if index in devices:
            raise ValueError("duplicate GPU index in nvidia-smi output")
        devices[index] = (uuid, name, limit, enforced)
    selected = []
    for index in indices:
        if index not in devices:
            raise ValueError(f"GPU index {index} is unavailable")
        uuid, name, limit, enforced = devices[index]
        if not re.search(r"\bTesla P100\b", name) or not re.fullmatch(r"GPU-[0-9A-Fa-f-]+", uuid):
            raise ValueError(f"GPU {index} must be a Tesla P100 with a reported UUID")
        if not all(re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", v) and Decimal(v) == 125
                   for v in (limit, enforced)):
            raise ValueError(f"GPU {index} must report configured and enforced limits of 125 W")
        selected.append(uuid)
    if len(set(selected)) != 2:
        raise ValueError("GPU pairing must contain two distinct UUIDs")
    return ",".join(selected)


def launch_spec(args, paths, model, projector, devices, key):
    engine, tokenizer, vision = paths
    fast = args.profile == "performance"
    adapter = getattr(args, "lora", None)
    lookup = getattr(args, "lookup", None)
    if lookup is None:
        lookup = 0 if fast else 3
    if fast and lookup != 0:
        raise ValueError("V5.5 requires serial decode (--lookup 0)")
    if getattr(args, "peer", False):
        raise ValueError("this branch supports host exchange only")
    if adapter is not None:
        if not fast:
            raise ValueError("--lora requires performance")
        if (adapter.is_symlink() or not adapter.is_file() or adapter.stat().st_size != 15204352
                or hashlib.sha256(adapter.read_bytes()).hexdigest() !=
                "e24696db3b54dadee4e127f88ca3603754bf79cbf75d2cc0d77cb427e044f430"):
            raise ValueError("expected the pinned packed 1.0 adapter; see INSTALL.md")
    argv = [
        sys.executable, "-IBu", str(ROOT / "server.py"),
        "--lookup", str(lookup),
        "--port", str(args.port), "--alias", args.alias,
        "--model", str(model), "--mmproj", str(projector),
        "--engine", str(engine), "--tok", str(tokenizer), "--vis", str(vision),
    ]
    # Inherit trusted loader settings, but no ambient Golden/CUDA policy overrides.
    env = {name: os.environ[name] for name in ("PATH", "LANG", "LC_ALL", "LD_LIBRARY_PATH")
           if name in os.environ}
    env.update(PROFILE, CUDA_VISIBLE_DEVICES=devices, M5N_MMPROJ=str(projector), GOLDEN_API_KEY=key)
    env.update(M5N_IQ_MOE_ROWS="1", M5N_GDP_LEAP="1", M5N_CHUNK="1024",
               M5N_PF_HALF="1", IQ_LONG_K="0" if fast else "1",
               M5N_V51_Q8="1", M5N_MVS="5" if fast else "0", M5N_MVQG="1",
               M5N_V51_PEER="0", M5N_V51_PEER_VERIFY="0")
    if fast:
        # The measured binary always initializes a fixed-size buffer, even when disabled.
        env.update(THINK_FILE=str(adapter.resolve()) if adapter else "/dev/zero",
                   THINK_ON="1" if adapter else "0", M5N_WGRAPH="0", M5N_ATS="0",
                   M5N_V55_TOOL="1", M5N_V55_BOUNDARY="1", M5N_IDXS="131072",
                   M5N_SNAPS="12", M5N_SNAP_EVERY="4096", MAXIMS_WORKFLOW_BUDGET="-1")
    return argv, env


def port_number(value):
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be 1..65535")
    return port


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "serve"), nargs="?", default="serve")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mmproj", type=Path, required=True)
    parser.add_argument("--gpus", type=gpu_indices, default="0,1", metavar="INDEX,INDEX")
    parser.add_argument("--port", type=port_number, default=8082)
    parser.add_argument("--alias", default="scream-iq")
    parser.add_argument("--profile", choices=("performance", "quality"), default="performance")
    parser.add_argument("--lookup", choices=(0, 3), type=int)
    parser.add_argument("--lora", type=Path, help="Packed concise-think 1.0 file (Performance only)")
    args = parser.parse_args()
    if sys.platform != "linux" or sys.version_info < (3, 10):
        parser.error("Linux and Python 3.10+ are required")

    try:
        key = os.environ.get("GOLDEN_API_KEY", "")
        if args.action == "serve" and not re.fullmatch(r"[A-Za-z0-9._~+/-]{24,}={0,2}", key):
            raise ValueError("set GOLDEN_API_KEY to a strong bearer token (at least 24 characters)")
        model = pinned_file(args.model, MODEL)
        projector = pinned_file(args.mmproj, PROJECTOR)
        paths = native_paths(args.profile)
        for module in ("gguf", "jinja2.sandbox"):
            importlib.import_module(module)
        devices = checked_gpus(args.gpus)
        argv, env = launch_spec(args, paths, model, projector, devices, key)
        if args.action == "check":
            print("Maxims Engine preflight passed: local artifacts, imports and 125 W on both selected P100s")
            return 0
        os.execve(sys.executable, argv, env)
    except (OSError, ImportError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Maxims Engine preflight failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
