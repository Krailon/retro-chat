"""Measure TinyStories bits per byte and generate story continuations."""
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

TEMPERATURE = 0.8
TOP_K = 20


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


def next_token(logits, *, temperature=TEMPERATURE, top_k=TOP_K, greedy=False, generator=None):
    """Select one token per row, keeping the final dimension for concatenation."""
    if greedy or top_k == 1:
        return logits.argmax(dim=-1, keepdim=True)
    values, indices = logits.topk(min(top_k, logits.size(-1)), dim=-1)
    probabilities = ((values - values[..., :1]) / temperature).softmax(dim=-1)
    choice = torch.multinomial(probabilities, 1, generator=generator)
    return indices.gather(-1, choice)


@torch.inference_mode()
def generate(model, tok, prefixes, device, length=64, **sampling):
    """Return continuation IDs for an equal-length batch of tokenized openings."""
    ids = torch.tensor(prefixes, device=device)
    start = ids.size(1)
    if not 0 < start < CONTEXT:
        raise ValueError(f"Prompt must contain 1 to {CONTEXT - 1} tokens")
    eot = tok.token_to_id(EOT)
    finished = torch.zeros(len(prefixes), dtype=torch.bool, device=device)
    for _ in range(min(length, CONTEXT - start)):
        logits = model(ids)[:, -1, :tok.get_vocab_size()]
        tokens = next_token(logits, **sampling)
        ids = torch.cat((ids, tokens), dim=1)
        finished |= tokens[:, 0] == eot
        if finished.all():
            break
    rows = ids[:, start:].tolist()
    return [row[:row.index(eot)] if eot in row else row for row in rows]


def complete(model, tok, prompt, device, length=64, **sampling):
    ids = tok.encode(prompt).ids
    continuation, = generate(model, tok, [ids], device, length, **sampling)
    return tok.decode(ids + continuation)


def evaluate(args):
    device = device_for(args.device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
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
        print(complete(model, tok, prompt, device, temperature=args.temperature,
                       top_k=args.top_k, greedy=args.greedy, generator=generator))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--int4", action="store_true", help="Simulate packed weights")
    p.add_argument("--group", type=int, choices=[32, 64])
    p.add_argument("--prompt", action="append")
    p.add_argument("--temperature", type=float, default=TEMPERATURE, help="Sampling temperature (default 0.8)")
    p.add_argument("--top-k", type=int, default=TOP_K, help="Maximum candidate tokens (default 20)")
    p.add_argument("--seed", type=int, default=42, help="Sampling seed (default 42)")
    p.add_argument("--greedy", action="store_true", help="Always choose the highest-scoring token")
    args = p.parse_args(argv)
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        p.error("--temperature must be finite and positive")
    if args.top_k < 1:
        p.error("--top-k must be positive")
    return args


if __name__ == "__main__":
    evaluate(parse_args())
