"""Train a baseline, resume it, or fine-tune with simulated INT4 weights."""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import Decoder, device_for, load_checkpoint
from prepare import CONTEXT, load_data
from quantize import qat_forward


def train(args):
    device = device_for(args.device)
    info, data = load_data(args.data, "train")
    torch.manual_seed(args.seed)
    source = args.resume or args.init
    if source:
        model, state = load_checkpoint(source)
        if state["hashes"]["tokenizer.json"] != info["hashes"]["tokenizer.json"]:
            raise ValueError("Checkpoint tokenizer mismatch")
    else:
        model = Decoder()
    model.to(device)
    if args.resume:
        if state["hashes"]["train.bin"] != info["hashes"]["train.bin"]:
            raise ValueError("Training data changed. Use --init to start a new run")
        settings = state["settings"]
        step = state["step"]
    else:
        settings = dict(batch=args.batch, seed=args.seed, group=args.group,
                        qat=args.qat, lr=args.lr or (3e-5 if args.qat else 3e-4))
        step = 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=0.1)
    if args.resume:
        optimizer.load_state_dict(state["optimizer"])

    path = args.out or args.resume
    if not path or (path.exists() and path != args.resume):
        raise ValueError("Supply a new --out path or --resume an existing checkpoint")
    path.parent.mkdir(parents=True, exist_ok=True)
    batch = settings["batch"]
    if batch < 1:
        raise ValueError("Batch size must be positive")
    step_tokens = batch * CONTEXT
    if args.tokens is not None:
        settings["tokens"] = args.tokens
    total = settings.setdefault("tokens", info["train_tokens"]) // step_tokens
    if total <= step or args.save_every < 1:
        raise ValueError("Need positive batch/save interval and at least one more full batch")

    # Recreate sample order from the epoch and absolute step on resume.
    windows = (len(data) - 1) // CONTEXT
    batches = windows // batch
    if not batches:
        raise ValueError("Prepared data has fewer than one batch of complete windows")
    print(f"{device}, {settings}, steps {step + 1}..{total}", flush=True)
    for i in range(step, total):
        epoch, offset = divmod(i, batches)
        if i == step or offset == 0:
            order = np.random.default_rng(settings["seed"] + epoch).permutation(windows)
        rows = order[offset * batch:(offset + 1) * batch]
        ids = data[rows[:, None] * CONTEXT + np.arange(CONTEXT + 1)]
        ids = torch.from_numpy(ids.astype(np.int64)).to(device)
        x, y = ids[:, :-1], ids[:, 1:]
        optimizer.zero_grad(set_to_none=True)
        logits = qat_forward(model, x, settings["group"]) if settings["qat"] else model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        done = i + 1
        if done % 50 == 0 or done == total or i == step:
            print(f"step={done} tokens={done * step_tokens} loss={loss.item():.4f}", flush=True)
        if done % args.save_every == 0 or done == total:
            temp = path.with_name(path.name + ".tmp")
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                            step=done, settings=settings, hashes=info["hashes"]), temp)
            temp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--resume", type=Path, help="Continue with saved optimizer and settings")
    source.add_argument("--init", type=Path, help="Start fresh from these weights")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--tokens", type=int, help="Total target tokens, rounded down to whole batches")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--qat", action="store_true")
    p.add_argument("--group", type=int, choices=[32, 64], default=64)
    train(p.parse_args())
