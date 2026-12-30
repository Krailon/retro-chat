"""Compare greedy and seeded Top-K decoding on the same 64 validation openings."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import torch
from tokenizers import Tokenizer

from evaluate import generate, TEMPERATURE, TOP_K
from model import device_for, load_checkpoint
from prepare import EOT, load_data
from quantize import apply_quantization


def metrics(samples):
    vocabulary = set()
    repeated = words = 0
    for sample in samples:
        tokens = re.findall(r"[\w']+", sample["continuation"].lower())
        vocabulary.update(tokens)
        words += len(tokens)
        phrases = list(zip(tokens, tokens[1:], tokens[2:], tokens[3:]))
        repeated += len(phrases) > len(set(phrases))
    return dict(repeated=repeated, distinct_words=len(vocabulary), words=words)


def compare(args):
    device = device_for(args.device)
    model, state = load_checkpoint(args.checkpoint)
    info, data = load_data(args.data, "valid")
    if info["hashes"]["tokenizer.json"] != state["hashes"]["tokenizer.json"]:
        raise ValueError("Checkpoint tokenizer mismatch")
    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    ends = np.flatnonzero(data == tok.token_to_id(EOT))[:64]
    starts = np.r_[0, ends[:-1] + 1]
    if len(ends) != 64 or (ends - starts < 16).any():
        raise ValueError("Need 64 validation stories with at least 16 tokens each")
    prefixes = [data[i:i+16].tolist() for i in starts]
    group = state["settings"]["group"]
    apply_quantization(model.eval(), group)
    model.to(device)
    report = dict(checkpoint=str(args.checkpoint), group=group, device=str(device),
                  temperature=TEMPERATURE, top_k=TOP_K, runs=[])
    for seed in (None, 42, 43, 44):
        rng = None if seed is None else torch.Generator(device=device).manual_seed(seed)
        outputs = generate(model, tok, prefixes, device, greedy=seed is None, generator=rng)
        samples = [dict(prompt=tok.decode(prefix), continuation=tok.decode(output))
                   for prefix, output in zip(prefixes, outputs)]
        stats = metrics(samples)
        print("greedy" if seed is None else f"seed {seed}", stats)
        report["runs"].append(dict(seed=seed, **stats, samples=samples))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/sampling.json"))
    compare(p.parse_args())
