"""Icon tokens: a small UI-element detector finds boxes without OCR text, a contrastive icon namer (both trained
from scratch) gives each crop its best-matching name. The names are fed to Saccade like OCR text, so
"the search icon" can use the same text matching that makes text targets easy."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as Fn
from PIL import Image
from torch import nn

from .model import CANVAS_H, CANVAS_W, LN2d, Backbone, ConvBlock, TextEncoder
from .text import encode

DS = 4
HD, WD = CANVAS_H // DS, CANVAS_W // DS
S = 40  # icon crop size
NAME_LEN = 48


class Detector(nn.Module):
    """Anchor-free (CenterNet-style) element detector at stride 4 over the 1024x640 canvas."""

    def __init__(self, dims=(32, 64, 128, 256), depths=(2, 2, 6, 2), d: int = 64):
        super().__init__()
        self.backbone = Backbone(dims, depths)
        self.lat = nn.ModuleList([nn.Conv2d(c, d, 1) for c in dims])
        self.smooth = nn.ModuleList([nn.Conv2d(d, d, 3, padding=1) for _ in range(3)])
        self.neck = nn.Sequential(ConvBlock(d), ConvBlock(d), LN2d(d))
        self.hm = nn.Conv2d(d, 1, 1)
        self.wh = nn.Conv2d(d, 2, 1)
        self.off = nn.Conv2d(d, 2, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

    def forward(self, img_u8):
        f = self.backbone((img_u8.float() - self.mean) / self.std)
        p = self.lat[3](f[3])
        for i in (2, 1, 0):
            p = self.smooth[i](Fn.interpolate(p, size=f[i].shape[-2:], mode="nearest") + self.lat[i](f[i]))
        p = self.neck(p)
        return self.hm(p).squeeze(1), self.wh(p), self.off(p)


@torch.no_grad()
def decode(out, k: int = 300, thresh: float = 0.25):
    """-> list (per image) of (N,5) arrays: x1,y1,x2,y2 (canvas px), score."""
    hm, wh, off = out
    p = torch.sigmoid(hm.float())
    peak = (p == Fn.max_pool2d(p[:, None], 3, 1, 1)[:, 0]).float() * p
    sc, idx = peak.flatten(1).topk(k, 1)
    res = []
    for i in range(p.shape[0]):
        keep = sc[i] >= thresh
        ii = idx[i][keep]
        iy, ix = (ii // WD).float(), (ii % WD).float()
        o = off[i].float().flatten(1)[:, ii]
        s = wh[i].float().flatten(1)[:, ii].exp()
        cx, cy = (ix + o[0]) * DS, (iy + o[1]) * DS
        boxes = torch.stack([cx - s[0] / 2, cy - s[1] / 2, cx + s[0] / 2, cy + s[1] / 2, sc[i][keep]], 1)
        res.append(boxes.cpu().numpy())
    return res


class IconEncoder(nn.Module):
    def __init__(self, dims=(48, 96, 160, 256), depths=(1, 2, 3, 2), d_out: int = 192):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, dims[0], 3, padding=1), LN2d(dims[0]))
        layers = []
        for i, (d, n) in enumerate(zip(dims, depths)):
            if i > 0:
                layers.append(nn.Sequential(LN2d(dims[i - 1]), nn.Conv2d(dims[i - 1], d, 2, 2)))
            layers += [ConvBlock(d) for _ in range(n)]
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.LayerNorm(2 * dims[-1]), nn.Linear(2 * dims[-1], d_out))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

    def forward(self, x_u8):
        x = self.body(self.stem((x_u8.float() - self.mean) / self.std))
        return self.head(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1))


class Namer(nn.Module):
    """CLIP-style icon-crop <-> name model; names come from a fixed vocabulary."""

    def __init__(self, d: int = 192):
        super().__init__()
        self.img = IconEncoder(d_out=d)
        self.txt = TextEncoder(128, 2, NAME_LEN)
        self.txt_out = nn.Linear(128, d)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07), dtype=torch.float32))

    def embed_img(self, x):
        return Fn.normalize(self.img(x).float(), dim=-1)

    def embed_txt(self, ids):
        return Fn.normalize(self.txt_out(self.txt.pooled(ids)).float(), dim=-1)

    @staticmethod
    def encode_names(names):
        return torch.from_numpy(np.stack([encode(n, NAME_LEN) for n in names]))


class IconTokens:
    """Detector + namer -> [(canvas_box, name, confidence), ...] for one screenshot."""

    def __init__(self, detector: Detector, namer: Namer, vocab: list[str], device, thresh: float = 0.3,
                 keep_junk: bool = False):
        self.det, self.namer, self.vocab, self.dev = detector, namer, vocab, device
        self.thresh, self.keep_junk = thresh, keep_junk
        with torch.no_grad(), _autocast(device):
            self.zv = torch.cat([namer.embed_txt(Namer.encode_names(vocab[k: k + 4096]).to(device))
                                 for k in range(0, len(vocab), 4096)])

    @torch.no_grad()
    def __call__(self, canvas: np.ndarray, image: Image.Image, scale: float, ocr: list) -> list:
        with _autocast(self.dev):
            boxes = decode(self.det(torch.from_numpy(canvas).permute(2, 0, 1)[None].to(self.dev)), thresh=self.thresh)[0]
        keep = []
        for b in boxes:
            ws, hs = (b[2] - b[0]) / scale, (b[3] - b[1]) / scale
            if not (6 <= ws <= 160 and 6 <= hs <= 160):
                continue
            if any(b[0] <= (o[0][0] + o[0][2]) / 2 <= b[2] and b[1] <= (o[0][1] + o[0][3]) / 2 <= b[3]
                   and not (self.keep_junk and len(str(o[1]).strip()) <= 2) for o in ocr):
                continue  # has text: OCR covers it
            keep.append(b)
        if not keep:
            return []
        crops = []
        for b in keep:
            x1, y1, x2, y2 = (v / scale for v in b[:4])
            side = max(x2 - x1, y2 - y1) * 1.3
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            c = image.crop((round(cx - side / 2), round(cy - side / 2), round(cx + side / 2), round(cy + side / 2)))
            crops.append(np.asarray(c.resize((S, S), Image.BILINEAR)))
        x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).to(self.dev)
        with _autocast(self.dev):
            lg = self.namer.logit_scale.exp().clamp(max=100) * self.namer.embed_img(x) @ self.zv.T
        p, j = torch.softmax(lg.float(), 1).max(1)
        return [([float(v) for v in b[:4]], self.vocab[ji], round(pi, 3)) for b, pi, ji in zip(keep, p.tolist(), j.tolist())]


def _autocast(device):
    dev = torch.device(device)
    if dev.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)
