"""Check logits dumped from the running ROM by demo.gdb."""
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

import reference
from export import read_image

directory = Path("training/runs/export")
tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
params = read_image((directory / "model.bin").read_bytes(),
                    json.loads((directory / "layout.json").read_text()))
expected = reference.forward(params, tok.encode("Once upon a time").ids)
actual = np.fromfile("build/arm9-logits.bin", dtype="<i4")
np.testing.assert_array_equal(actual, expected)
print("All 2,048 ARM9 logits match the Python integer reference.")
