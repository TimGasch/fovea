"""Nano modules. Raw detector output deliberately has no EXP-002 decoder."""
import torch
from torch import nn
from torch.nn import functional as F


def conv(i, o, k=3, stride=1, groups=1):
    return nn.Sequential(nn.Conv2d(i, o, k, stride, k//2, groups=groups, bias=False),
                         nn.BatchNorm2d(o), nn.ReLU())


def separable(i, o, stride=1):
    return nn.Sequential(conv(i, i, 3, stride, i), conv(i, o, 1))


class Inverted(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.skip = stride == 1 and i == o
        self.path = nn.Sequential(conv(i, 4*i, 1), conv(4*i, 4*i, 3, stride, 4*i),
                                  nn.Conv2d(4*i, o, 1, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        y = self.path(x)
        return x+y if self.skip else y


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(3, 16, stride=2), conv(16, 32, stride=2))
        self.stages = nn.ModuleList(nn.Sequential(Inverted(i, 2*i, 2), Inverted(2*i, 2*i, 1))
                                    for i in (32, 64, 128))
        self.lateral = nn.ModuleList(conv(i, 32, 1) for i in (32, 64, 128, 256))
        self.heads = nn.ModuleList(nn.Sequential(separable(32, 32), nn.Conv2d(32, 5, 1))
                                   for _ in range(3))

    def forward(self, x):
        features = [self.stem(x)]
        for stage in self.stages:
            features.append(stage(features[-1]))
        p = self.lateral[3](features[3])
        raw = {}
        for j in (2, 1, 0):
            p = self.lateral[j](features[j]) + F.interpolate(p, size=features[j].shape[-2:])
            raw[4 << j] = self.heads[j](p)
        return raw, p


def regions(p2, boxes):
    """Mean of aligned 3x3 ROI bins at sampling_ratio 2. B,K,4 global pixel xyxy."""
    b, c, h, w = p2.shape
    k = boxes.shape[1]
    t = (torch.arange(6, device=p2.device, dtype=p2.dtype)+0.5)/6
    points = boxes[:, :, None, :2] + t[None, None, :, None]*(boxes[:, :, None, 2:]-boxes[:, :, None, :2])
    x, y = points.unbind(-1)
    grid = torch.stack(torch.broadcast_tensors(x.unsqueeze(-2), y.unsqueeze(-1)), -1)
    grid = grid / grid.new_tensor([2*w, 2*h]) - 1
    sampled = F.grid_sample(p2, grid.reshape(b, k*6, 6, 2), padding_mode="border", align_corners=False)
    return sampled.reshape(b, c, k, 36).mean(-1).transpose(1, 2)


def tokenize(text, limit=96):
    data = text.encode("utf8")
    prefix = data[:limit-2].decode("utf8", errors="ignore").encode("utf8")
    return [257, *prefix, 258] + [256]*(limit-2-len(prefix)), len(prefix) < len(data)


def block():
    return nn.TransformerEncoderLayer(128, 4, 512, dropout=0, batch_first=True, norm_first=True)


class Nano(nn.Module):
    def __init__(self):
        super().__init__()
        self.detector = Detector()
        self.local = nn.Sequential(conv(3, 16, stride=2), separable(16, 32, 2),
                                   separable(32, 64, 2), separable(64, 128, 2),
                                   nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.byte = nn.Embedding(259, 128, padding_idx=256)
        self.position = nn.Embedding(96, 128)
        self.text = block()
        self.fuse = nn.Sequential(nn.Linear(298, 128), nn.LayerNorm(128))
        self.joint = nn.ModuleList([block(), block()])
        self.score = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 1))

    def encode(self, ids):
        pos = torch.arange(ids.size(1), device=ids.device)
        return self.text(self.byte(ids)+self.position(pos), src_key_padding_mask=ids.eq(256))

    def rank(self, p2, boxes, crops, instruction, ocr, extra, valid):
        """Return masked logits. Rows with no candidates must abstain before softmax."""
        b, k = valid.shape
        if not k:
            return p2.new_empty(b, 0)
        local = p2.new_zeros(b, k, 128)
        if valid.any():
            local[valid] = self.local(crops[valid]).to(local.dtype)
        strings, inverse = torch.unique(ocr.flatten(0, 1), dim=0, return_inverse=True)
        used = strings.lt(256).unsqueeze(-1)
        pooled = (self.encode(strings)*used).sum(1)/used.sum(1).clamp_min(1)
        visual = torch.cat((local, regions(p2, boxes), pooled[inverse].reshape(b,k,128), extra), -1)
        elements = self.fuse(visual)
        if hasattr(self, "context"):
            elements = elements + self.context(visual[..., :296], ~valid)
        x = torch.cat((self.encode(instruction), elements), 1)
        mask = torch.cat((instruction.eq(256), ~valid), 1)
        for layer in self.joint:
            x = layer(x, src_key_padding_mask=mask)
        return self.score(x[:, -k:]).squeeze(-1).masked_fill(~valid, -torch.inf)

    def forward(self, images, *ranking_inputs):
        raw, p2 = self.detector(images)
        return raw, self.rank(p2, *ranking_inputs)


def ranking_loss(logits, positive):
    """Skip rows with no reachable target. Also return skipped count for reporting."""
    positive = positive & torch.isfinite(logits)
    keep = positive.any(1)
    selected = logits[keep]
    if not keep.any():
        return selected.sum(), len(logits)
    all_mass = selected.logsumexp(1)
    pos_mass = selected.masked_fill(~positive[keep], -torch.inf).logsumexp(1)
    return (all_mass-pos_mass).mean(), int((~keep).sum())
