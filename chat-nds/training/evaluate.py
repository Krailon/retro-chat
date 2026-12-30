"""Measure TinyStories bits per byte and produce greedy story continuations."""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from model import device_for, load_checkpoint
from prepare import CONTEXT, EOT, load_data
from quantize import apply_quantization


@torch.inference_mode()
def score(model, data, nbytes, device, batch=16):
    windows = (len(data) - 1) // CONTEXT
    nats = 0.0
    for start in range(0, windows, batch):
        chunk = data[start * CONTEXT:min(start + batch, windows) * CONTEXT + 1]
        ids = torch.from_numpy(chunk.astype(np.int64)).to(device)
        logits = model(ids[:-1].view(-1, CONTEXT))
        nats += F.cross_entropy(logits.flatten(0, 1), ids[1:], reduction="sum").item()
    return nats / (math.log(2) * nbytes)


@torch.inference_mode()
def complete(model, tok, prompt, device, length=64):
    ids = tok.encode(prompt).ids
    if not 0 < len(ids) < CONTEXT:
        raise ValueError(f"Prompt must contain 1 to {CONTEXT - 1} tokens")
    for _ in range(min(length, CONTEXT - len(ids))):
        logits = model(torch.tensor([ids], device=device))[0, -1, :tok.get_vocab_size()]
        token = logits.argmax().item()
        if token == tok.token_to_id(EOT):
            break
        ids.append(token)
    return tok.decode(ids)


def evaluate(args):
    device = device_for(args.device)
    model, state = load_checkpoint(args.checkpoint)
    info, data = load_data(args.data, "valid")
    if state["hashes"]["tokenizer.json"] != info["hashes"]["tokenizer.json"]:
        raise ValueError("Checkpoint tokenizer mismatch")
    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    model.eval().to(device)
    if args.int4:
        apply_quantization(model, args.group or state["settings"]["group"])
    bpb = score(model, data, info["valid_bytes"], device)
    print(f"{info['valid_stories']} stories, {info['valid_bytes']} bytes, {bpb:.5f} bits per byte")
    for prompt in args.prompt or info["prompts"]:
        print(complete(model, tok, prompt, device))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--int4", action="store_true", help="Simulate packed weights")
    p.add_argument("--group", type=int, choices=[32, 64])
    p.add_argument("--prompt", action="append")
    evaluate(p.parse_args())
