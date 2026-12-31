"""One rounding rule for weight QAT, evaluation and binary export."""
import numpy as np
import torch

SCALE_UNIT = 1 << 16  # Unsigned Q0.16
NORM_UNIT = 1 << 12   # Signed Q4.12


@torch.no_grad()
def quantize(weight, group):
    if weight.ndim == 1:
        return (weight * NORM_UNIT).round().clamp(-32768, 32767), None
    if group not in (32, 64) or weight.shape[-1] % group:
        raise ValueError("Each row must contain whole groups of 32 or 64 weights")
    blocks = weight.reshape(-1, group)
    scales = (blocks.abs().amax(1, keepdim=True) * (SCALE_UNIT / 7)).round().clamp(1, 65535)
    codes = (blocks * SCALE_UNIT / scales).round().clamp(-7, 7)
    return codes, scales


def fake_weight(weight, group):
    codes, scales = quantize(weight, group)
    if scales is None:
        rounded = codes / NORM_UNIT
    else:
        rounded = (codes * scales / SCALE_UNIT).view_as(weight)
    # Forward uses the rounded values exactly. Backward is the identity (STE).
    return rounded + (weight - weight.detach()) if weight.requires_grad else rounded


def qat_forward(model, ids, group):
    params = {name: fake_weight(w, group) for name, w in model.named_parameters()}
    return torch.func.functional_call(model, params, (ids,), strict=True)


@torch.no_grad()
def apply_quantization(model, group):
    for w in model.parameters():
        w.copy_(fake_weight(w, group))


def pack(weight, group):
    codes, scales = quantize(weight, group)
    if scales is None:
        return codes.cpu().numpy().astype("<i2").tobytes()
    nibbles = codes.cpu().numpy().astype(np.int8).view(np.uint8).ravel() & 15
    packed = nibbles[0::2] | (nibbles[1::2] << 4)
    return packed.tobytes() + scales.cpu().numpy().astype("<u2").tobytes()


def unpack(data, shape, group):
    if len(shape) == 1:
        return np.frombuffer(data, dtype="<i2").reshape(shape), None
    count = int(np.prod(shape)) // 2
    packed = np.frombuffer(data, dtype=np.uint8, count=count)
    codes = np.empty(2 * count, dtype=np.int8)
    codes[::2] = packed & 15
    codes[1::2] = packed >> 4
    codes[codes >= 8] -= 16
    scales = np.frombuffer(data, dtype="<u2", offset=count)
    return codes.reshape(*shape[:-1], -1, group), scales.reshape(shape[0], -1)
