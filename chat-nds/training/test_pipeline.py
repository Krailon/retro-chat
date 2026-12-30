"""Local end-to-end checks, no network or production data required."""
from argparse import Namespace
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from evaluate import evaluate, score
from export import build_image, export, read_image, verify
from model import Decoder, device_for, load_checkpoint
from prepare import CONTEXT, VOCAB, EOT, prepare, load_data
from quantize import apply_quantization, fake_weight, pack, unpack
import reference
from train import train


class PipelineTests(unittest.TestCase):
    def setUp(self):
        device_for("cpu")
        torch.manual_seed(42)

    def test_packing_and_gradient(self):
        w = torch.tensor([[-7., 6., -1., 0.] * 8]) / 128
        w.requires_grad_()
        data = pack(w, 32)
        self.assertEqual(data[:2], bytes([0x69, 0x0f]))
        self.assertEqual(data[-2:], bytes([0, 2]))
        rounded = fake_weight(w, 32)
        torch.testing.assert_close(rounded, w)
        rounded.sum().backward()
        torch.testing.assert_close(w.grad, torch.ones_like(w))
        zero = torch.zeros(1, 64)
        self.assertTrue(torch.equal(fake_weight(zero, 64), zero))

    def test_integer_dot_and_budget(self):
        # Exact powers of two make this dot product exactly representable.
        w = torch.tensor([[7., -4.] * 32 + [3.5, -2.] * 32]) / 128
        x = np.array([[64, -32] * 64], dtype=np.int64)
        result = reference.linear(x, unpack(pack(w, 64), w.shape, 64))
        np.testing.assert_array_equal(result, x @ w.numpy().T)
        model = Decoder()
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.ndim == 2), 3588096)
        with patch("export.LIMIT", 1024), self.assertRaisesRegex(ValueError, "exceeds"):
            build_image(model, 64)
        for group, expected in [(32, 2024840), (64, 1912712)]:
            image, layout = build_image(model, group)
            self.assertEqual(len(image), expected)
            with self.assertRaises(ValueError):
                read_image(image[:-1], layout)
        apply_quantization(model, 64)
        ids = [0, 1, 2, 3]
        logits = verify(model, image, layout, ids)
        expected = model(torch.tensor([ids]))[0, -1].detach().numpy()
        self.assertLess(np.abs(logits / reference.ONE - expected).mean(), 0.02)

    def test_causal_and_benchmark(self):
        model = Decoder().eval()
        x = torch.randint(0, VOCAB, (1, 8))
        torch.testing.assert_close(model(x)[:, :4], model(x[:, :4]), atol=1e-5, rtol=1e-5)
        data = np.zeros(2 * CONTEXT + 12, dtype=np.uint16)
        uniform = lambda ids: torch.zeros(*ids.shape, VOCAB)
        self.assertAlmostEqual(score(uniform, data, 1000, "cpu"), 512 * math.log2(VOCAB) / 1000, 5)

    def test_training(self):
        device = os.environ.get("TEST_DEVICE", "cpu")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            story = "One morning a small bird found a red hat beside the river."
            (root / "train.txt").write_text((story + EOT) * 256)
            text = "Zoë took her little kite out into the sunshine."
            (root / "valid.txt").write_text("partial" + EOT + (text + EOT) * 40)
            data = root / "data"
            prepare(root, data, tokens=1024, valid_stories=32)
            info, _ = load_data(data, "valid")
            self.assertEqual(info["valid_bytes"], 32 * len(text.encode()))
            self.assertEqual(info["prompts"][0], text)
            full, split, qat = [root / f"{name}.pt" for name in ("full", "split", "qat")]
            args = Namespace(data=data, out=full, seed=3, device=device, batch=1,
                             tokens=512, save_every=1, group=64, lr=None,
                             resume=None, init=None, qat=False)
            train(args)
            args.out, args.tokens = split, 256
            train(args)
            args.resume, args.tokens = split, 512
            train(args)
            baseline, _ = load_checkpoint(full)
            resumed, state = load_checkpoint(split)
            self.assertEqual(state["step"], 2)
            self.assertEqual(state["settings"]["tokens"], 512)
            torch.testing.assert_close(baseline.state_dict(), resumed.state_dict())
            args.init, args.resume, args.out = split, None, qat
            args.qat, args.tokens = True, 256
            train(args)
            tuned, state = load_checkpoint(qat)
            self.assertFalse(torch.equal(resumed.token.weight, tuned.token.weight))
            for checkpoint, int4 in [(full, False), (full, True), (qat, True)]:
                evaluate(Namespace(checkpoint=checkpoint, int4=int4, data=data,
                                   device=device, group=None, prompt=["One morning"]))
            export(Namespace(checkpoint=qat, data=data, out=root, group=None))
            params = read_image((root / "model.bin").read_bytes(),
                                json.loads((root / "layout.json").read_text()))
            golden = json.loads((root / "reference.json").read_text())
            np.testing.assert_array_equal(reference.forward(params, golden["input_ids"]),
                                          golden["logits_q12"])


if __name__ == "__main__":
    unittest.main()
