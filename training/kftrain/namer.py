"""Icon namer: contrastive (CLIP-style, trained from scratch) icon-crop <-> name model.

At inference every detected element without OCR text gets the best-matching name from a vocabulary
(all element labels of the training apps + icon-font names). The name is then fed to Fovea like an
OCR token, so "click the subscript icon" can use the same text matching that makes text targets easy.
"""

from __future__ import annotations

import random
import re

import numpy as np
import torch
import torch.nn.functional as Fn
from torch import nn

from .model import LN2d, ConvBlock, TextEncoder
from .text import encode

S = 40
NAME_LEN = 48


def norm_label(s: str) -> str:
    s = s.lower().replace("_", " ").replace("-", " ")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


class IconEncoder(nn.Module):
    def __init__(self, dims=(48, 96, 160, 256), depths=(1, 2, 3, 2), d_out: int = 192):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, dims[0], 3, padding=1), LN2d(dims[0]))
        layers = []
        for i, (d, n) in enumerate(zip(dims, depths)):
            if i > 0:
                layers.append(nn.Sequential(LN2d(dims[i - 1]), nn.Conv2d(dims[i - 1], d, 2, 2)))
            layers += [ConvBlock(d) for _ in range(n)]
        self.body = nn.Sequential(*layers)  # 40 -> 20 -> 10 -> 5
        self.head = nn.Sequential(nn.LayerNorm(2 * dims[-1]), nn.Linear(2 * dims[-1], d_out))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

    def forward(self, x_u8):  # (B,3,S,S) uint8
        x = self.body(self.stem((x_u8.float() - self.mean) / self.std))
        return self.head(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1))


class Namer(nn.Module):
    def __init__(self, d: int = 192):
        super().__init__()
        self.img = IconEncoder(d_out=d)
        self.txt = TextEncoder(128, 2, NAME_LEN)
        self.txt_out = nn.Linear(128, d)
        self.logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))

    def embed_img(self, x):
        return Fn.normalize(self.img(x).float(), dim=-1)

    def embed_txt(self, ids):
        return Fn.normalize(self.txt_out(self.txt.pooled(ids)).float(), dim=-1)

    @staticmethod
    def encode_names(names):
        return torch.from_numpy(np.stack([encode(n, NAME_LEN) for n in names]))


def render_font_icon(bank, rng: random.Random):
    """A synthetic 40x40 icon crop from an icon font (see synth.IconBank) and its name."""
    fi, ch, name = bank.sample()
    size = rng.randint(16, 30)
    g = bank.glyph(fi, ch, size)
    if g is None:
        return None
    bg = np.array([rng.randint(0, 255)] * 3 if rng.random() < 0.7 else [rng.randint(0, 255) for _ in range(3)], np.float32)
    lum = bg.mean()
    fg = np.full(3, rng.randint(10, 70) if lum > 128 else rng.randint(185, 250), np.float32)
    if rng.random() < 0.25:
        fg = np.array([rng.randint(0, 255) for _ in range(3)], np.float32)
    img = np.ones((S, S, 3), np.float32) * bg
    gh, gw = g.shape
    gh, gw = min(gh, S), min(gw, S)
    y0 = (S - gh) // 2 + rng.randint(-2, 2)
    x0 = (S - gw) // 2 + rng.randint(-2, 2)
    y0, x0 = max(0, min(S - gh, y0)), max(0, min(S - gw, x0))
    a = g[:gh, :gw, None]
    img[y0: y0 + gh, x0: x0 + gw] = img[y0: y0 + gh, x0: x0 + gw] * (1 - a) + fg * a
    return img.astype(np.uint8), name
