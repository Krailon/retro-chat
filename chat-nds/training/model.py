"""ChatNDS causal decoder. The output projection reuses the token table."""
import torch
from torch import nn
from torch.nn import functional as F

from prepare import CONTEXT, VOCAB

LAYERS, WIDTH, FFN = 8, 192, 768
HEADS, KV_HEADS, HEAD_DIM = 6, 2, 32
KV_WIDTH = KV_HEADS * HEAD_DIM


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH, bias=False)
        self.qkv = nn.Linear(WIDTH, WIDTH + 2 * KV_WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.norm2 = nn.LayerNorm(WIDTH, bias=False)
        self.up = nn.Linear(WIDTH, FFN, bias=False)
        self.down = nn.Linear(FFN, WIDTH, bias=False)

    def forward(self, x):
        batch, length, _ = x.shape
        q, k, v = self.qkv(self.norm1(x)).split([WIDTH, KV_WIDTH, KV_WIDTH], dim=-1)

        def heads(t):
            return t.view(batch, length, -1, HEAD_DIM).transpose(1, 2)

        # Explicit sharing works on the CPU and on pre-Ampere CUDA devices.
        attn = F.scaled_dot_product_attention(
            heads(q), heads(k).repeat_interleave(HEADS // KV_HEADS, dim=1),
            heads(v).repeat_interleave(HEADS // KV_HEADS, dim=1), is_causal=True)
        x = x + self.out(attn.transpose(1, 2).reshape_as(x))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(VOCAB, WIDTH)
        self.position = nn.Embedding(CONTEXT, WIDTH)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.norm = nn.LayerNorm(WIDTH, bias=False)
        for param in self.parameters():
            if param.ndim == 2:
                nn.init.normal_(param, std=0.02)

    def forward(self, ids):
        x = self.token(ids) + self.position(torch.arange(ids.size(1), device=ids.device))
        for block in self.blocks:
            x = block(x)
        return F.linear(self.norm(x), self.token.weight)


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    elif not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check the driver and ./setup.sh cuda or use --device cpu")
    return torch.device(name)


def load_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = Decoder()
    model.load_state_dict(state["model"])
    return model, state
