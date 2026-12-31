"""Validate the CNDS export and generate small, read-only ARM9 tables."""
import json
import math
from pathlib import Path
import struct

EXPORT = Path("training/runs/export")
BUILD = Path("build")


def array(kind, name, values):
    rows = [", ".join(map(str, values[i:i + 16])) for i in range(0, len(values), 16)]
    return f"static const {kind} {name}[] = {{\n    " + ",\n    ".join(rows) + "\n};\n"


def decoder():
    image = (EXPORT / "model.bin").read_bytes()
    magic, version, group = struct.unpack_from("<4sHH", image)
    if (magic, version) != (b"CNDS", 1) or group not in (32, 64):
        raise ValueError("Unsupported CNDS image")
    layout = json.loads((EXPORT / "layout.json").read_text())
    offset = 8

    def tensor(name, *shape):
        nonlocal offset
        start = offset
        n = math.prod(shape)
        size = n * 2 if len(shape) == 1 else n // 2 + 2 * (n // group)
        if layout.pop(name + ".weight") != dict(offset=start, bytes=size, shape=list(shape)):
            raise ValueError(f"Unexpected layout for {name}")
        offset += size
        return start

    token = tensor("token", 2048, 192)
    position = tensor("position", 256, 192)
    blocks = []
    for i in range(8):
        prefix = f"blocks.{i}."
        parts = [tensor(prefix + "norm1", 192), tensor(prefix + "qkv", 320, 192),
                 tensor(prefix + "out", 192, 192), tensor(prefix + "norm2", 192),
                 tensor(prefix + "up", 768, 192), tensor(prefix + "down", 192, 768)]
        blocks.append("    {" + ", ".join(map(str, parts)) + "},\n")
    norm = tensor("norm", 192)
    if layout or offset != len(image) or offset > 2 * 1024**2:
        raise ValueError("Unexpected CNDS image size")
    tables = (f"enum {{ GROUP = {group}, TOKEN = {token}, POSITION = {position}, "
              f"NORM = {norm}, ATTN_SCALE = {round(65536 / math.sqrt(32))} }};\n"
              "static const Block blocks[] = {\n" + "".join(blocks) + "};\n")
    # Same Q20 exponential and Q12 GELU as training/reference.py.
    tables += array("int32_t", "exp_table",
                    [round(math.exp(-i / 256) * (1 << 20)) for i in range(4097)])
    tables += array("int16_t", "gelu",
                    [round(4096 * (i / 256) * math.erfc(-i / (256 * math.sqrt(2))) / 2)
                     for i in range(-1536, 1537)])
    return tables


def tokenizer():
    tok = json.loads((EXPORT / "tokenizer.json").read_text())
    model = tok["model"]
    vocab = model["vocab"]
    if (model["type"] != "BPE" or tok["pre_tokenizer"]["type"] != "ByteLevel"
            or tok["pre_tokenizer"]["add_prefix_space"] or len(vocab) != 2048
            or vocab["<|endoftext|>"] != 0):
        raise ValueError("Expected ChatNDS byte-level BPE")
    # Invert the ByteLevel encoding of the 256 initial byte tokens.
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    other = [i for i in range(256) if i not in visible]
    raw = {chr(i): i for i in visible}
    raw.update({chr(i + 256): byte for i, byte in enumerate(other)})
    byte_ids = [0] * 256
    for char, byte in raw.items():
        byte_ids[byte] = vocab[char]
    offsets, data, pairs = [0], [], []
    for token, index in sorted(vocab.items(), key=lambda item: item[1]):
        if index:
            data.extend(raw[c] for c in token)
        offsets.append(len(data))
    for rank, (a, b) in enumerate(model["merges"], 257):
        if vocab[a + b] != rank:
            raise ValueError("Merge ranks must follow token IDs")
        pairs.append((vocab[a], vocab[b], rank))
    if len(data) > 65535 or len(pairs) != len(vocab) - 257:
        raise ValueError("Unexpected tokenizer size")
    return (array("uint16_t", "byte_ids", byte_ids) +
            array("uint16_t", "offsets", offsets) +
            array("uint8_t", "pieces", data) +
            "static const Merge merges[] = {\n" +
            "".join(f"    {{{a}, {b}, {rank}}},\n" for a, b, rank in sorted(pairs)) +
            "};\n")


if __name__ == "__main__":
    BUILD.mkdir(exist_ok=True)
    weights, bpe = decoder(), tokenizer()
    (BUILD / "decoder.inc").write_text(weights)
    (BUILD / "tokenizer.inc").write_text(bpe)
