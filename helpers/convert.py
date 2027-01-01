"""Convert the pinned rdsm BF16 file to the experimental P100 FP32 layout."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

PIN = "96f2893034c59200f943d3805657f2a84f1c17979de5229a387f33af2c01cd01"

def convert(data, tenths):
    if hashlib.sha256(data).hexdigest() != PIN:
        raise ValueError("unexpected adapter revision")
    if type(tenths) is not int or not 1 <= tenths <= 20:
        raise ValueError("use 1..20; for baseline disable THINK_ON")
    start = 8 + int.from_bytes(data[:8], "little")
    header = json.loads(data[8:start])
    out = bytearray()
    for layer in range(32, 41):
        names = ["readout"] if layer == 40 else [
            f"layers.{layer}.shared_in", f"layers.{layer}.shared_w2"]
        for name in names:
            rank = 64 if name == "readout" else 32
            width = 4096 if name.endswith("w2") else 3072
            for suffix, shape in (("a",[width,rank]), ("b",[rank,3072])):
                info = header[f"{name}.lora_{suffix}"]
                if info["dtype"] != "BF16" or info["shape"] != shape:
                    raise ValueError(name)
                a,b = info["data_offsets"]
                w = (np.frombuffer(data[start+a:start+b], "<u2").astype("<u4") << 16).view("<f4")
                if suffix == "b":
                    w = w * np.float32(tenths / 8)  # kernel applies 0.8
                out.extend(w.astype("<f4", copy=False).tobytes())
    if len(out) != 3801088 * 4:
        raise ValueError("invalid output size")
    return bytes(out)

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--tenths", type=int, required=True)
    args = cli.parse_args()
    buf = convert(args.weights.read_bytes(), args.tenths)
    with args.output.open("xb") as f:
        f.write(buf)
    print(hashlib.sha256(buf).hexdigest(), args.output.name)