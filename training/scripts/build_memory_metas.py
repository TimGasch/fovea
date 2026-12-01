"""Meta entries for memory-only screenshots (downloaded + OCR'd, but not used for training).

For every train-split row of <mem>/manifest.jsonl that is NOT already in the training set,
build a meta dict (canvas coordinates, OCR, queries, element texts from the instruction files)
exactly like prep_from_cache.py, but without writing pixels. Output: data/m1/memory_extra.pkl
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kftrain.data import load_meta  # noqa: E402
from kftrain.model import CANVAS_H, CANVAS_W  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mem", default="data/mem2")
    ap.add_argument("--train-data", default="data/m1")
    ap.add_argument("--cache", default="data/ocr_cache.jsonl")
    ap.add_argument("--out", default="data/m1/memory_extra.pkl")
    a = ap.parse_args()

    known = {m["id"] for m in load_meta(a.train_data)}
    cache = {}
    for line in open(a.cache, encoding="utf-8"):
        try:
            e = json.loads(line)
            cache[e["id"]] = e["ocr"]
        except json.JSONDecodeError:
            pass
    src = Path(a.mem) / "manifest.jsonl"
    if not src.exists():
        src = Path(a.mem) / "manifest_planned.jsonl"
    root = Path(a.mem).parent
    out, skipped = [], 0
    for line in open(src, encoding="utf-8"):
        r = json.loads(line)
        if r["split"] != "train" or r["id"] in known:
            continue
        png = root / r["png"]
        if r["id"] not in cache or not png.exists():
            skipped += 1
            continue
        with Image.open(png) as im:
            w, h = im.size
        s = min(CANVAS_W / w, CANVAS_H / h)

        def sc(b):
            return [b[0] * s, b[1] * s, b[2] * s, b[3] * s]

        labels = {}
        for q in r["queries"]:
            t = (q.get("text") or "").strip()
            if t:
                labels[tuple(round(v, 1) for v in q["bbox"])] = (sc(q["bbox"]), t)
        out.append({"id": r["id"], "platform": r["platform"], "split": "memory", "orig_wh": (w, h), "scale": s,
                    "ocr": [(sc(b), t, p) for b, t, p in cache[r["id"]]],
                    "queries": [{"instr": q["instr"], "bbox": sc(q["bbox"]), "kind": q["kind"]} for q in r["queries"]],
                    "elem_labels": list(labels.values())})
    with open(a.out, "wb") as f:
        pickle.dump(out, f, protocol=4)
    print(f"memory-only screenshots: {len(out)} (skipped {skipped} without OCR/PNG yet)", flush=True)


if __name__ == "__main__":
    main()
