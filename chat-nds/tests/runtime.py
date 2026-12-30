"""Check the same C sources linked into the ROM against the training tools."""
import ctypes as c
import json
from pathlib import Path
import random
import string

import numpy as np
from tokenizers import Tokenizer

import reference
from export import read_image

EXPORT = Path("training/runs/export")
tok = Tokenizer.from_file(str(EXPORT / "tokenizer.json"))
params = read_image((EXPORT / "model.bin").read_bytes(),
                    json.loads((EXPORT / "layout.json").read_text()))
runtime = c.CDLL("./build/runtime.so")
runtime.encode.argtypes = [c.c_char_p, c.POINTER(c.c_uint16)]
runtime.piece.argtypes = [c.c_int, c.POINTER(c.c_int)]
runtime.piece.restype = c.c_void_p
runtime.decode.argtypes = [c.c_int, c.c_int, c.POINTER(c.c_int32), c.c_void_p]
runtime.decode.restype = c.c_bool
runtime.sample.argtypes = [c.POINTER(c.c_int32), c.POINTER(c.c_uint32)]
Logits = c.c_int32 * 2048


def encode(text):
    ids = (c.c_uint16 * 256)()
    n = runtime.encode(text.encode(), ids)
    return ids[:n]


def piece(token):
    n = c.c_int()
    ptr = runtime.piece(token, c.byref(n))
    return c.string_at(ptr, n.value)


def check_tokenizer():
    rng = random.Random(42)
    cases = ["Once upon a time", "I'm 6.  She's 10! Can't we've?  ", "abc<|endoftext|>Hi",
             "  hello!!!123 WORLD", "a" * 255, "~" * 255, " " * 255]
    cases += ["".join(rng.choices(string.printable[:95], k=rng.randrange(1, 256)))
              for _ in range(300)]
    for text in cases:
        ids = encode(text)
        assert ids == tok.encode(text).ids, text
        assert b"".join(map(piece, ids)).decode() == tok.decode(ids)
    for i in range(2048):
        assert piece(i).decode(errors="replace") == tok.decode([i]), i
    assert not encode("") and not encode("a" * 256) and not encode("é")


def check_decoder():
    fixture = json.loads((EXPORT / "reference.json").read_text())
    logits = Logits()
    assert not runtime.decode(2048, 0, logits, None)
    assert not runtime.decode(2, 256, logits, None)
    assert not runtime.decode(2, 0, logits, c.CFUNCTYPE(c.c_bool)(lambda: True))
    for ids in (fixture["input_ids"], encode("Once upon a time"),
                encode("Lily's cat sat on a mat."), list(range(256))):
        for pos, token in enumerate(ids):
            last = pos == len(ids) - 1
            assert runtime.decode(token, pos, logits if last else None, None)
        expected = reference.forward(params, ids)
        np.testing.assert_array_equal(logits, expected)
        if ids == fixture["input_ids"]:
            np.testing.assert_array_equal(logits, fixture["logits_q12"])
        print(f"All logits match at length {len(ids)}")
    seed = c.c_uint32(42)
    ids = encode("Once upon a time")
    for pos, token in enumerate(ids):
        assert runtime.decode(token, pos, logits, None)
    for _ in range(5):
        np.testing.assert_array_equal(logits, reference.forward(params, ids))
        token = runtime.sample(logits, c.byref(seed))
        if token == 0:
            break
        assert runtime.decode(token, len(ids), logits, None)
        ids.append(token)
    print(tok.decode(ids))


def check_sampling():
    # Tied top 20, then a peaked distribution, then a 0.8-scaled pair.
    seed = c.c_uint32(42)
    logits = Logits(*range(2048))
    def draws():
        return [runtime.sample(logits, c.byref(seed)) for _ in range(2000)]
    assert set(draws()) == set(range(2028, 2048))
    logits[0] = 100000
    assert set(draws()) == {0}
    logits[1] = 100000 - 3277
    result = draws()
    assert set(result) == {0, 1}
    assert abs(result.count(0) / len(result) - 0.731) < 0.03


check_tokenizer()
check_decoder()
check_sampling()
print("Runtime checks passed.")
