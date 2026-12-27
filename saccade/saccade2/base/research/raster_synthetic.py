"""Signed geometry on constructed boxes. No dataset reader or model dependency."""
from collections import Counter
import json
from math import floor, isfinite
from pathlib import Path

from ..data import grid
from ..data.geometry import Letterbox


def baseline(view, boxes):
    """Recover cell ownership from the reference candidates, checking count parity."""
    records = grid.assign(view.original, boxes)
    owners = {}
    priorities = {}
    for key, entry in records.items():
        l, t, r, b = entry["global_box"]
        priorities[key] = ((r-l)*(b-t), key)
        cells = list(grid.cells(view, entry["global_box"], entry["stride"]))
        if len(cells) != entry["before"]:
            raise ValueError("candidate count mismatch")
        for cell in cells:
            if cell not in owners or priorities[key] < priorities[owners[cell]]:
                owners[cell] = key
    counts = Counter(owners.values())
    if any(counts[key] != r["after"] for key, r in records.items()):
        raise ValueError("ownership count mismatch")
    return records, owners, priorities


def center(cell):
    stride, row, col = cell
    return (col+.5)*stride, (row+.5)*stride


def candidates(view, box, stride):
    """Ordered by distance squared, then row and column. Radius is per axis."""
    l, t, r, b = box
    cx, cy = (l+r)/2, (t+b)/2
    i, j = floor(cy/stride), floor(cx/stride)
    ranked = []
    for row in range(i-1, i+2):
        for col in range(j-1, j+2):
            cell = stride, row, col
            x, y = center(cell)
            dx, dy = x-cx, y-cy
            if abs(dx) <= stride and abs(dy) <= stride and view.unpad((x,y)) is not None:
                ranked.append((dx*dx + dy*dy, cell))
    return [cell for _, cell in sorted(ranked)]


def signed(box, cell):
    x, y = center(cell)
    l, t, r, b = box
    s = cell[0]
    return (x-l)/s, (y-t)/s, (r-x)/s, (b-y)/s


def decode(view, cell, distances):
    x, y = center(cell)
    s = cell[0]
    l, t, r, b = distances
    return view.project((x-l*s, y-t*s, x+r*s, y+b*s), inverse=True)


def probe(size, boxes):
    view = Letterbox(size)
    records, owners, priority = baseline(view, boxes)
    occupied = set(owners)
    missing = [key for key, r in records.items() if not r["after"]]
    extra = {}
    unresolved = []
    for key in sorted(missing, key=priority.get):
        r = records[key]
        options = candidates(view, r["global_box"], r["stride"])
        cell = next((c for c in options if c not in occupied), None)
        if cell is None:
            unresolved.append(key)
            continue
        occupied.add(cell)
        distances = signed(r["global_box"], cell)
        rebuilt = decode(view, cell, distances)
        error = max(abs(a-b) for a,b in zip(rebuilt, boxes[key]))
        if not isfinite(error) or error > 1e-9:
            raise ValueError("coordinate roundtrip failed")
        extra[key] = dict(cell=cell, center=center(cell), signed_ltrb=distances,
                          decoded=rebuilt, max_error_px=error)
    return dict(original_cells=owners, extra=extra, unresolved=unresolved)


CASES = {
    "tie": ((1024,640), {"dot":(3,3,5,5)}),
    "corner": ((1024,640), {"dot":(0,0,1,1)}),
    "padded": ((1024,634), {"dot":(0,0,1,1)}),
    "no_valid_row": ((1024,1), {"dot":(0,0,1,1)}),
    "competition": ((1024,640), {
        "fixed":(1,1,3,3), "large":(3,3,5,5),
        "a":(3.5,3.5,4.5,4.5), "b":(3.5,3.5,4.5,4.5), "last":(2.5,2.5,5.5,5.5)}),
    "conflict_loss": ((1024,640), {"outer":(0,0,4,4), "inner":(1,1,3,3)}),
    "thin_p3": ((1024,640), {"line":(10,7,50,9)}),
    "thin_p4": ((1024,640), {"line":(32,15,160,17)}),
    "odd": ((1919,1079), {"edge":(1918,1078,1919,1079)}),
    "touch": ((1024,640), {"dot":(1,1,2,2)}),
}


def main():
    log = {}
    for name, (size, boxes) in CASES.items():
        outcome = probe(size, boxes)
        owners = outcome.pop("original_cells")
        log[name] = dict(size=size, boxes=boxes, original=[(*c,k) for c,k in sorted(owners.items())],
                         **outcome)
    path = Path("data/reports/raster-synthetic/cases.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(log, indent=2), encoding="utf8")
    print(json.dumps(log))


if __name__ == "__main__":
    main()
