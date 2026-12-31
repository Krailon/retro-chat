"""Slow CPU reference for the packed decoder. No floating-point operations in forward."""
import math

import numpy as np

from model import HEADS, HEAD_DIM, KV_HEADS, KV_WIDTH, LAYERS, WIDTH
from quantize import NORM_UNIT, SCALE_UNIT

# Activations and logits in Q12. Generate the two small lookup tables offline.
ONE = NORM_UNIT
EXP = np.array([round(math.exp(-i / 256) * (1 << 20)) for i in range(4097)])
GELU = np.array([round(ONE * (i / 256) * math.erfc(-i / (256 * math.sqrt(2))) / 2)
                 for i in range(-1536, 1537)])
ATTN_SCALE = round(SCALE_UNIT / math.sqrt(HEAD_DIM))


def divide(x, d):
    """Nearest integer, ties toward positive infinity."""
    return (x + d // 2) // d


def int8(x):
    step = np.maximum(1, (np.abs(x).max(axis=-1, keepdims=True) + 126) // 127)
    return divide(x, step).astype(np.int8), step


def linear(x, matrix):
    codes, scales = matrix
    a, step = int8(x)
    # One INT32 dot per group, followed by a widened fixed-point reduction.
    a = a.reshape(len(x), *codes.shape[1:])
    dots = np.einsum("tgi,ogi->tog", a, codes, dtype=np.int32)
    sums = (dots.astype(np.int64) * scales).sum(axis=-1)
    return divide(sums * step, SCALE_UNIT)


def embedding(matrix, ids):
    codes, scales = matrix
    values = codes[ids].astype(np.int64) * scales[ids, :, None]
    return divide(values.reshape(-1, WIDTH) * ONE, SCALE_UNIT)


def norm(x, gamma):
    centered = x - divide(x.sum(axis=1, keepdims=True), WIDTH)
    var = divide((centered ** 2).sum(axis=1), WIDTH) + 168  # 1e-5 in Q24
    std = np.array([math.isqrt(v) for v in var])[:, None]
    return divide(centered * gamma, std)


def attention(qkv):
    n = len(qkv)
    q, k, v = (t.reshape(n, -1, HEAD_DIM) for t in
               np.split(qkv, [WIDTH, WIDTH + KV_WIDTH], axis=-1))
    q8, qs = int8(q)
    k8, ks = int8(k)
    v8, vs = int8(v)
    out = np.empty_like(q)
    for h in range(HEADS):
        g = h // (HEADS // KV_HEADS)
        dots = q8[:, h].astype(np.int64) @ k8[:, g].T
        logits = divide(dots * qs[:, h] * ks[:, g].T * ATTN_SCALE, ONE * SCALE_UNIT)
        for i in range(n):
            row = logits[i, :i + 1]
            index = np.minimum(4096, divide(row.max() - row, ONE // 256))
            weights = EXP[index]
            values = v8[:i + 1, g] * vs[:i + 1, g]
            out[i, h] = divide(weights @ values, weights.sum())
    return out.reshape(n, WIDTH)


def forward(params, ids):
    """Return last-token logits in Q12, using unpacked integer views of the image."""
    table = params["token.weight"]
    x = embedding(table, ids) + embedding(params["position.weight"], np.arange(len(ids)))
    for i in range(LAYERS):
        def weight(name):
            return params[f"blocks.{i}.{name}.weight"]

        qkv = linear(norm(x, weight("norm1")[0]), weight("qkv"))
        x += linear(attention(qkv), weight("out"))
        hidden = linear(norm(x, weight("norm2")[0]), weight("up"))
        idx = divide(hidden, ONE // 256)
        activated = np.where(idx > 1536, hidden, GELU[np.clip(idx + 1536, 0, 3072)])
        x += linear(activated, weight("down"))
    return linear(norm(x[-1:], params["norm.weight"][0]), table)[0]
