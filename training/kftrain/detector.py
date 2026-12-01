"""UI element detector (anchor-free, CenterNet-style), trained from scratch on GroundCUA element boxes.

Output at stride 4 over the 1024x640 canvas (256x160 cells): centre heatmap (focal loss),
box size (log w, log h in canvas px) and sub-cell offset. Boxes feed the icon namer (namer.py);
named icons become extra tokens for Fovea.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as Fn
from torch import nn

from .model import CANVAS_H, CANVAS_W, LN2d, Backbone, ConvBlock

DS = 4
HD, WD = CANVAS_H // DS, CANVAS_W // DS


class Detector(nn.Module):
    def __init__(self, dims=(32, 64, 128, 256), depths=(2, 2, 6, 2), d: int = 64):
        super().__init__()
        self.backbone = Backbone(dims, depths)
        self.lat = nn.ModuleList([nn.Conv2d(c, d, 1) for c in dims])
        self.smooth = nn.ModuleList([nn.Conv2d(d, d, 3, padding=1) for _ in range(3)])
        self.neck = nn.Sequential(ConvBlock(d), ConvBlock(d), LN2d(d))
        self.hm = nn.Conv2d(d, 1, 1)
        self.wh = nn.Conv2d(d, 2, 1)
        self.off = nn.Conv2d(d, 2, 1)
        with torch.no_grad():
            self.hm.bias.fill_(-4.6)  # prior p=0.01 (focal-loss init)
            self.wh.bias.copy_(torch.tensor([math.log(30.0), math.log(14.0)]))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

    def forward(self, img_u8):
        f = self.backbone((img_u8.float() - self.mean) / self.std)  # strides 4, 8, 16, 32
        p = self.lat[3](f[3])
        for i in (2, 1, 0):
            p = self.smooth[i](Fn.interpolate(p, size=f[i].shape[-2:], mode="nearest") + self.lat[i](f[i]))
        p = self.neck(p)
        return self.hm(p).squeeze(1), self.wh(p), self.off(p)


def make_targets(boxes, max_obj: int = 400):
    """boxes: list of canvas boxes -> heatmap (HD,WD), indices (K,), wh (K,2) log-size, off (K,2), mask (K,)."""
    hm = np.zeros((HD, WD), np.float32)
    ind = np.zeros(max_obj, np.int64)
    wh = np.zeros((max_obj, 2), np.float32)
    off = np.zeros((max_obj, 2), np.float32)
    msk = np.zeros(max_obj, np.float32)
    ys, xs = np.arange(HD)[:, None], np.arange(WD)[None, :]
    k = 0
    for b in boxes[:max_obj]:
        w, h = b[2] - b[0], b[3] - b[1]
        if w < 2 or h < 2:
            continue
        cx, cy = (b[0] + b[2]) / 2 / DS, (b[1] + b[3]) / 2 / DS
        ix, iy = int(min(max(cx, 0), WD - 1)), int(min(max(cy, 0), HD - 1))
        sx, sy = max(0.6, w / DS / 6), max(0.6, h / DS / 6)
        x0, x1 = max(0, int(ix - 3 * sx)), min(WD, int(ix + 3 * sx) + 1)
        y0, x1y = max(0, int(iy - 3 * sy)), min(HD, int(iy + 3 * sy) + 1)
        g = np.exp(-((xs[:, x0:x1] - ix) ** 2 / (2 * sx * sx) + (ys[y0:x1y] - iy) ** 2 / (2 * sy * sy)))
        hm[y0:x1y, x0:x1] = np.maximum(hm[y0:x1y, x0:x1], g)
        ind[k] = iy * WD + ix
        wh[k] = (math.log(w), math.log(h))
        off[k] = (cx - ix, cy - iy)
        msk[k] = 1
        k += 1
    return hm, ind, wh, off, msk


def det_loss(out, hm_t, ind, wh_t, off_t, msk):
    hm, wh, off = out
    p = torch.sigmoid(hm.float()).clamp(1e-4, 1 - 1e-4)
    pos = hm_t.eq(1).float()
    neg = 1 - pos
    lp = -(torch.log(p) * (1 - p) ** 2 * pos).sum()
    ln = -(torch.log(1 - p) * p ** 2 * (1 - hm_t) ** 4 * neg).sum()
    n = pos.sum().clamp(min=1)
    l_hm = (lp + ln) / n
    b = wh.shape[0]
    whf = wh.float().flatten(2).transpose(1, 2)  # (B,HW,2)
    offf = off.float().flatten(2).transpose(1, 2)
    g = lambda t: torch.gather(t, 1, ind.unsqueeze(-1).expand(-1, -1, 2))  # noqa: E731
    m = msk.unsqueeze(-1)
    l_wh = (Fn.l1_loss(g(whf), wh_t, reduction="none") * m).sum() / m.sum().clamp(min=1) / 2
    l_off = (Fn.l1_loss(g(offf), off_t, reduction="none") * m).sum() / m.sum().clamp(min=1) / 2
    return l_hm + l_wh + l_off, (l_hm.item(), l_wh.item(), l_off.item())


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
