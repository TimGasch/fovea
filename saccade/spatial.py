"""Small trainable spatial head for repeated controls on Windows and the web."""
from __future__ import annotations

import re
from dataclasses import dataclass

import torch
from torch import nn

from .text import normalize

# Coordinates use one scale for both axes so that distance is comparable on wide screens.
NEAR, RIGHT, LEFT, BELOW, ABOVE = range(5)


def features(delta: torch.Tensor, relation: torch.Tensor) -> torch.Tensor:
    """delta is [batch, choices, 2], candidate centre minus reference centre."""
    x, y = delta.unbind(-1)
    horizontal = (relation == RIGHT) | (relation == LEFT)
    negative = (relation == LEFT) | (relation == ABOVE)
    along = torch.where(horizontal[:, None], x, y) * torch.where(negative[:, None], -1, 1)
    across = torch.where(horizontal[:, None], y, x).abs()
    directed = (relation != NEAR)[:, None].expand_as(x)
    distance = delta.norm(dim=-1)
    return torch.stack((distance, along * directed, across * directed,
                        torch.relu(-along) * directed, directed.float()), -1)


class SpatialHead(nn.Module):
    """Shared scoring function. Permuting candidates permutes the corresponding scores."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 16),
                                 nn.SiLU(), nn.Linear(16, 1))

    def forward(self, delta, relation):
        return self.net(features(delta, relation)).squeeze(-1)


@dataclass(frozen=True)
class Choice:
    point: tuple[float, float]
    target: str
    anchor: str
    margin: float


def _words(text):
    return " ".join(re.findall(r"\w+", normalize(text)))


def _center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


DIRECTIONS = re.compile(
    r"\b(?:(?P<right>right of|rechts (?:von|neben))|(?P<left>left of|links (?:von|neben))|"
    r"(?P<below>below|under|beneath|unter|unterhalb)|(?P<above>above|über|oberhalb))\b"
)
RELATIONS = {"right": RIGHT, "left": LEFT, "below": BELOW, "above": ABOVE}


def _reference(rest, groups):
    # A unique, explicit reference is required. Don't guess from one generic UI word.
    phrases = re.findall(r"""['"]([^'"]+)['"]""", rest)
    if len(phrases) == 1:
        key = _words(phrases[0])
        if key in groups:
            return key if len(groups[key]) == 1 else None
    words = " " + _words(rest) + " "
    matches = [k for k, boxes in groups.items() if len(boxes) == 1 and len(k.split()) >= 2
               and f" {k} " in words]
    if not matches:
        return None
    matches.sort(key=len, reverse=True)
    return matches[0] if all(k in matches[0] for k in matches) else None


@torch.inference_mode()
def resolve(head, query, tokens, scale, size, min_margin=1.0):
    """Only rerank repeated *quoted* labels with a unique, separately named anchor."""
    q = normalize(query.replace("„", '"').replace("«", '"').replace("»", '"'))
    match = re.search(r"""(['"])(.+?)\1""", q)
    if not match:
        return None
    target = _words(match[2])
    if not target:
        return None
    groups = {}
    for box, name, _ in tokens:
        key = _words(name)
        if not key:
            continue
        x, y = _center(box)
        # OCR and UIA frequently report the same physical label.
        points = groups.setdefault(key, [])
        if not any(abs(x - a) <= 3 and abs(y - b) <= 3 for a, b in points):
            points.append((x, y))
    candidates = groups.pop(target, [])
    if len(candidates) < 2:
        return None
    rest = q[match.end():]
    direction = DIRECTIONS.search(rest)
    relation = NEAR
    if direction:
        # A heading earlier in the sentence must not stand in for a missing reference.
        relation = RELATIONS[direction.lastgroup]
        rest = rest[direction.end():]
    anchor = _reference(rest, groups)
    if not anchor:
        return None
    ref = groups[anchor][0]
    delta = (torch.tensor(candidates, dtype=torch.float32) - torch.tensor(ref)) / (scale * max(size))
    scores = head(delta[None], torch.tensor([relation]))[0]
    top, idx = scores.topk(2)
    gap = float(top[0] - top[1])
    if not gap >= min_margin:
        return None
    best = int(idx[0])
    if relation != NEAR and features(delta[None], torch.tensor([relation]))[0, best, 1] <= 0:
        return None
    x, y = candidates[best]
    return Choice((x / scale, y / scale), target, anchor, gap)
