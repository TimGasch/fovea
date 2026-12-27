"""Geometry only. Candidate centers are enumerated in letterboxed pixels."""
from collections import Counter
from math import floor

from .geometry import Letterbox, inside, xyxy


def level(box):
    l, t, r, b = box
    longest = max(r-l, b-t)
    return 4 if longest < 32 else 8 if longest < 96 else 16


def cells(view, box, stride):
    """Return (stride, row, column), keeping padding centers out."""
    l, t, r, b = box
    cx, cy = (l+r)/2, (t+b)/2
    for row in range(floor(cy/stride)-2, floor(cy/stride)+3):
        for col in range(floor(cx/stride)-2, floor(cx/stride)+3):
            x, y = (col+.5)*stride, (row+.5)*stride
            if (abs(x-cx) <= 1.5*stride and abs(y-cy) <= 1.5*stride
                    and inside((x,y),box) and view.unpad((x,y)) is not None):
                yield stride, row, col


def assign(size, boxes):
    view = Letterbox(size)
    owners, records = {}, {}
    for key, original in boxes.items():
        box = view.project(xyxy(original, *size))
        stride = level(box)
        l, t, r, b = box
        priority = ((r-l)*(b-t), key)
        candidates = list(cells(view, box, stride))
        for cell in candidates:
            owners[cell] = min(priority, owners.get(cell, priority))
        records[key] = dict(stride=stride, global_box=box, before=len(candidates))
    counts = Counter(owner for _,owner in owners.values())
    for key, entry in records.items():
        entry["after"] = counts[key]
    return records
