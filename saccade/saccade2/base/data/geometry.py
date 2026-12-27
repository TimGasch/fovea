"""Continuous half-open coordinates, origin at top left."""
from dataclasses import dataclass
from math import floor, isfinite
import re

from PIL import Image


def xyxy(box, width, height):
    if not isinstance(box, (list, tuple)) or len(box) != 4 or any(
        type(x) not in (int, float) or not isfinite(x) for x in box
    ):
        raise ValueError("invalid xyxy")
    l, t, r, b = box
    if not (0 <= l < r <= width and 0 <= t < b <= height):
        raise ValueError(f"out of range: {box!r}")
    return tuple(map(float, box))


def yolo(line, width, height):
    label, *fields = line.split()
    if not re.fullmatch("[0-9]+", label):
        raise ValueError("invalid class")
    cx, cy, w, h = map(float, fields)
    cx, w = cx * width, w * width
    cy, h = cy * height, h * height
    raw = (cx-w/2, cy-h/2, cx+w/2, cy+h/2)
    try:
        box = xyxy(raw, width, height)
    except ValueError as exc:
        raise ValueError(f"{line!r} -> {raw!r}") from exc
    return dict(class_id=int(label), original=line, xyxy=box,
                roundtrip_error=[a-b for a, b in zip(
                    ((box[0]+box[2])/2, (box[1]+box[3])/2, box[2]-box[0], box[3]-box[1]),
                    (cx, cy, w, h))])


def inside(point, box):
    x, y = point
    l, t, r, b = box
    return l <= x < r and t <= y < b


def center(box):
    l, t, r, b = box
    return floor((l+r)/2), floor((t+b)/2)


def positives(candidates, target):
    return [i for i, box in enumerate(candidates) if inside(center(box), target)]


@dataclass(frozen=True)
class Letterbox:
    original: tuple
    canvas: tuple = (1024, 640)

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in self.original + self.canvas):
            raise ValueError("invalid size")

    @property
    def size(self):
        scale = min(c/n for c, n in zip(self.canvas, self.original))
        return tuple(max(1, round(n*scale)) for n in self.original)

    @property
    def offset(self):
        return tuple((c-n)//2 for c, n in zip(self.canvas, self.size))

    @property
    def scales(self):
        return tuple(n/o for n, o in zip(self.size, self.original))

    def project(self, coords, inverse=False):
        if len(coords) not in (2, 4):
            raise ValueError("expected point or box")
        return tuple((v-p)/s if inverse else v*s+p for v, p, s in
                     zip(coords, self.offset*2, self.scales*2))

    def unpad(self, point):
        x, y = self.offset
        w, h = self.size
        if inside(point, (x, y, x+w, y+h)):
            return self.project(point, inverse=True)

    def render(self, image):
        if image.size != self.original:
            raise ValueError("size mismatch")
        out = Image.new("RGB", self.canvas, (128,)*3)
        out.paste(image.convert("RGB").resize(self.size, Image.Resampling.BILINEAR), self.offset)
        return out
