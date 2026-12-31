"""Export a little-endian DS weight image and verify it on the CPU."""
import argparse
import json
from pathlib import Path
import shutil
import struct

import numpy as np
import torch

from model import device_for, load_checkpoint
from prepare import digest
from quantize import apply_quantization, pack, unpack, NORM_UNIT, SCALE_UNIT
import reference

HEADER = struct.Struct("<4sHH")
LIMIT = 2 * 1024 * 1024


def build_image(model, group):
    image = bytearray(HEADER.pack(b"CNDS", 1, group))
    layout = {}
    for name, w in model.named_parameters():
        if not torch.isfinite(w).all():
            raise ValueError(f"Nonfinite weights in {name}")
        data = pack(w.detach(), group)
        layout[name] = dict(offset=len(image), bytes=len(data), shape=list(w.shape))
        image.extend(data)
    if len(image) > LIMIT:
        raise ValueError(f"Weight image exceeds 2 MiB: {len(image):,} bytes")
    return bytes(image), layout


def read_image(image, layout):
    magic, version, group = HEADER.unpack_from(image)
    if (magic, version) != (b"CNDS", 1) or group not in (32, 64):
        raise ValueError("Unknown ChatNDS format")
    params = {}
    offset = HEADER.size
    for name, item in layout.items():
        if offset != item["offset"]:
            raise ValueError(f"Unexpected offset for {name}")
        end = offset + item["bytes"]
        params[name] = unpack(memoryview(image)[offset:end], item["shape"], group)
        offset = end
    if offset != len(image):
        raise ValueError("Unexpected image length")
    return params


@torch.no_grad()
def verify(model, image, layout, ids):
    params = read_image(image, layout)
    for name, w in model.named_parameters():
        codes, scales = params[name]
        if scales is None:
            restored = codes.astype(np.float32) / NORM_UNIT
        else:
            restored = (codes.astype(np.float32) * scales[..., None] / SCALE_UNIT).reshape(w.shape)
        if not np.array_equal(restored, w.numpy()):
            raise ValueError(f"Packing mismatch for {name}")
    logits = reference.forward(params, ids)
    expected = model(torch.tensor([ids]))[0, -1].numpy()
    error = np.abs(logits / reference.ONE - expected)
    print(f"Integer vs fake INT4 logits: mean absolute error {error.mean():.6f}, max {error.max():.6f}")
    return logits


def export(args):
    device_for("cpu")
    model, state = load_checkpoint(args.checkpoint)
    tokenizer = args.data / "tokenizer.json"
    if digest(tokenizer) != state["hashes"]["tokenizer.json"]:
        raise ValueError("Checkpoint tokenizer mismatch")
    group = args.group or state["settings"]["group"]
    image, layout = build_image(model, group)
    apply_quantization(model.eval(), group)
    ids = [0, 1, 2, 3]
    logits = verify(model, image, layout, ids)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "model.bin").write_bytes(image)
    (args.out / "layout.json").write_text(json.dumps(layout, indent=2) + "\n")
    shutil.copyfile(tokenizer, args.out / "tokenizer.json")
    (args.out / "reference.json").write_text(json.dumps(
        dict(input_ids=ids, logits_q12=logits.tolist())) + "\n")
    print(f"Verified {len(image):,} bytes of {LIMIT:,}, group size {group}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/export"))
    p.add_argument("--group", type=int, choices=[32, 64])
    export(p.parse_args())
