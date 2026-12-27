"""Saccade-2 Small. One shared screen context per batch of instructions."""
import torch
from .weights_io import load as load_weights
from torch import nn
from .nano import Nano


class ScreenContext(nn.Module):
    def __init__(self, depth):
        super().__init__()
        self.project = nn.Linear(296, 384)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(384, 6, 1536, dropout=0, batch_first=True, norm_first=True)
            for _ in range(depth)
        )
        self.norm = nn.LayerNorm(384)
        self.out = nn.Linear(384, 128)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, features, pad=None):
        x = self.project(features)
        for block in self.blocks:
            x = block(x, src_key_padding_mask=pad)
        return self.out(self.norm(x))


class Small(Nano):
    def __init__(self, depth=6, initial=None):
        super().__init__()
        if initial is not None:
            self.load_state_dict(load_weights(initial, map_location="cpu", weights_only=True)["model"])
        self.context = ScreenContext(depth)


def load_small(path, gpu=None):
    state = load_weights(path, map_location="cpu", weights_only=True)
    net = Small(state["config"]["depth"])
    net.load_state_dict(state["model"])
    if gpu is not None:
        from .radeon import enable
        enable(net, gpu)
    return net.eval()
