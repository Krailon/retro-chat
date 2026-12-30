"""Prepare flat, little-endian token streams for ChatNDS."""
import argparse
import hashlib
from itertools import islice
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

VOCAB = 2048
CONTEXT = 256
EOT = "<|endoftext|>"
REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
HASHES = {
    "train": "6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443",
    "valid": "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(directory, splits=("train", "valid")):
    directory.mkdir(parents=True, exist_ok=True)
    for split in splits:
        expected = HASHES[split]
        path = directory / f"{split}.txt"
        if path.exists() and digest(path) == expected:
            print(f"Verified existing {path}")
            continue
        url = (f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/"
               f"{REVISION}/TinyStoriesV2-GPT4-{split}.txt")
        temp = path.with_suffix(".part")
        print(f"Downloading {url}", flush=True)
        with urlopen(url, timeout=120) as response, temp.open("wb") as f:
            shutil.copyfileobj(response, f, length=1024**2)
        if digest(temp) != expected:
            raise ValueError(f"Checksum mismatch for {temp}")
        temp.replace(path)
        print(f"Verified {path} ({path.stat().st_size:,} bytes)")


def stories(path, skip_first=False):
    # Keep only the unfinished story between chunks of the 2 GB training file.
    tail = ""
    with path.open(encoding="utf-8", errors="ignore") as f:
        while chunk := f.read(1024**2):
            parts = (tail + chunk).split(EOT)
            tail = parts.pop()
            for part in parts:
                if skip_first:
                    skip_first = False
                elif part.strip():
                    yield part.strip()
    if tail.strip() and not skip_first:
        yield tail.strip()


def make_tokenizer(path):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=[EOT],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False)
    tok.train_from_iterator(islice(stories(path), 10_000), trainer)
    return tok


def encode(tok, texts, path, limit=None):
    count = nbytes = 0
    eot = tok.token_to_id(EOT)
    with path.open("wb") as f:
        while batch := list(islice(texts, 512)):
            ids = []
            for text, enc in zip(batch, tok.encode_batch(batch)):
                ids.extend(enc.ids)
                ids.append(eot)
                nbytes += len(text.encode("utf-8"))
            if limit is not None:
                ids = ids[:limit - count]
            np.asarray(ids, dtype="<u2").tofile(f)
            count += len(ids)
            if count == limit:
                break
    if count <= CONTEXT or (limit and count < limit):
        raise ValueError(f"Insufficient input for {path}: got {count} tokens")
    return count, nbytes


def prepare(raw, out, tokens=20_000_000, valid_stories=5000):
    if tokens < CONTEXT or valid_stories < 1:
        raise ValueError("Need at least one context and one validation story")
    out.mkdir(parents=True, exist_ok=True)
    metadata = out / "data.json"
    metadata.unlink(missing_ok=True)
    train = raw / "train.txt"
    tok = make_tokenizer(train)
    tok.save(str(out / "tokenizer.json"))
    # Each training window needs one extra token for its last target.
    encode(tok, stories(train), out / "train.bin", tokens + 1)
    valid = list(islice(stories(raw / "valid.txt", skip_first=True), valid_stories))
    if len(valid) != valid_stories:
        raise ValueError(f"Expected {valid_stories} validation stories, got {len(valid)}")
    count, nbytes = encode(tok, iter(valid), out / "valid.bin")
    info = dict(train_tokens=tokens, valid_tokens=count, valid_bytes=nbytes,
                valid_stories=len(valid), vocab=tok.get_vocab_size(),
                prompts=[" ".join(s.split()[:10]) for s in valid[:3]],
                hashes={name: digest(out / name) for name in
                        ("tokenizer.json", "train.bin", "valid.bin")})
    metadata.write_text(json.dumps(info, indent=2) + "\n")
    print(f"{tokens:,} training targets, {count:,} validation tokens, {info['vocab']} vocabulary")


def load_data(directory, split):
    info = json.loads((directory / "data.json").read_text())
    for name in ("tokenizer.json", f"{split}.bin"):
        if digest(directory / name) != info["hashes"][name]:
            raise ValueError(f"{name} does not match data.json")
    return info, np.memmap(directory / f"{split}.bin", dtype="<u2", mode="r")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--download", action="store_true", help="Fetch the complete TinyStories V2 text files")
    src.add_argument("--download-only", nargs="+", choices=HASHES,
                     help="Download and verify the selected splits without tokenizing")
    src.add_argument("--local", type=Path, help="Directory with train.txt and valid.txt")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--tokens", type=int, default=20_000_000)
    p.add_argument("--valid-stories", type=int, default=5000)
    args = p.parse_args()
    raw = args.local or args.data / "raw"
    if args.download_only:
        download(raw, args.download_only)
        raise SystemExit(0)
    if args.download:
        download(raw)
    prepare(raw, args.data, args.tokens, args.valid_stories)
