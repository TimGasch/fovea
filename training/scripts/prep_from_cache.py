"""Build the training memmap + meta for a manifest, taking OCR from data/ocr_cache.jsonl (see ocr_cache.py).

Same output format as prep_m0.py: <data>/images_u8.npy (N,640,1024,3) and <data>/meta.pkl.
Images without a cached OCR result are skipped (reported).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kftrain.model import CANVAS_H, CANVAS_W  # noqa: E402

_root = None
_images = None


def _init(root, images_path=None):
    global _root, _images
    _root = Path(root)
    if images_path:  # workers write their canvas straight into the memmap (no 2 MB pipe messages:
        # large results crashed multiprocessing's result thread on Windows)
        _images = np.load(images_path, mmap_mode="r+")


def process(args):
    idx, row, ocr = args
    img = Image.open(_root / row["png"]).convert("RGB")
    w, h = img.size
    s = min(CANVAS_W / w, CANVAS_H / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    canvas[:nh, :nw] = np.asarray(img.resize((nw, nh), Image.BILINEAR))

    def sc(b):
        return [b[0] * s, b[1] * s, b[2] * s, b[3] * s]

    ann = _root / row["ann"]
    elem_labels = []  # (box, text) of every annotated element: extra "click <label>" training queries
    if ann.exists():
        items = [e for e in json.loads(ann.read_text(encoding="utf-8")) if e.get("bbox")]
        elems = [sc(e["bbox"]) for e in items]
        elem_labels = [(sc(e["bbox"]), e["text"].strip()) for e in items if (e.get("text") or "").strip()]
    else:  # element JSON not downloaded: the query targets are a subset of the annotated elements
        elems = [sc(q["bbox"]) for q in row["queries"]]
    meta = {
        "id": row["id"], "platform": row["platform"], "split": row["split"],
        **({"png": row["png"], "group": row["group"]} if "group" in row else {}),  # benchmarks (build_bench.py)
        "orig_wh": (w, h), "scale": s, "valid_wh": (nw, nh),
        "ocr": [(sc(b), t, p) for b, t, p in ocr], "elems": elems, "elems_full": ann.exists(),
        "elem_labels": elem_labels if row["split"] == "train" else [],  # never expose test labels
        "queries": [{"instr": q["instr"], "bbox": sc(q["bbox"]), "kind": q["kind"], "text": q["text"]} for q in row["queries"]],
    }
    if _images is not None:
        _images[idx] = canvas
        return idx, None, meta
    return idx, canvas, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/m1")
    ap.add_argument("--cache", default="data/ocr_cache.jsonl")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--manifest", default="", help="default: <data>/manifest.jsonl")
    ap.add_argument("--out", default="", help="output dir (default: --data)")
    ap.add_argument("--blob", action="store_true", help="write meta_blob.npy/meta_off.npy/meta_index.pkl instead of meta.pkl")
    a = ap.parse_args()

    data = Path(a.data)
    cache = {}
    for line in open(a.cache, encoding="utf-8"):
        try:
            e = json.loads(line)
            cache[e["id"]] = e["ocr"]
        except json.JSONDecodeError:
            pass
    src = Path(a.manifest) if a.manifest else data / "manifest.jsonl"
    rows = [json.loads(l) for l in open(src, encoding="utf-8")]
    rows = [r for r in rows if (data.parent / r["png"]).exists()]  # allows building from a partial download
    missing = [r["id"] for r in rows if r["id"] not in cache]
    rows = [r for r in rows if r["id"] in cache]
    print(f"{len(rows)} images with OCR, {len(missing)} skipped (no OCR yet)", flush=True)

    out = Path(a.out) if a.out else data
    out.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    images = np.lib.format.open_memmap(out / "images_u8.npy", mode="w+", dtype=np.uint8, shape=(n, CANVAS_H, CANVAS_W, 3))
    metas = [None] * n
    jobs = [(i, r, cache[r["id"]]) for i, r in enumerate(rows)]
    images.flush()
    with Pool(a.workers, initializer=_init, initargs=(str(data.parent), str(out / "images_u8.npy"))) as pool:
        for k, (i, canvas, meta) in enumerate(pool.imap_unordered(process, jobs, chunksize=8), 1):
            if canvas is not None:
                images[i] = canvas
            metas[i] = meta
            if k % 1000 == 0 or k == n:
                print(f"{k}/{n}", flush=True)
    images.flush()
    if a.blob:  # one JSON document per image, decoded lazily by kftrain.data.LazyMetas
        parts = [json.dumps(m, ensure_ascii=False).encode("utf-8") for m in metas]
        off = np.zeros(n + 1, dtype=np.int64)
        off[1:] = np.cumsum([len(p) for p in parts])
        blob = np.lib.format.open_memmap(out / "meta_blob.npy", mode="w+", dtype=np.uint8, shape=(int(off[-1]),))
        for i, p in enumerate(parts):
            blob[off[i]: off[i + 1]] = np.frombuffer(p, dtype=np.uint8)
        blob.flush()
        np.save(out / "meta_off.npy", off)
        light = [{"id": m["id"], "platform": m["platform"], "split": m["split"], "n_queries": len(m["queries"])} for m in metas]
        with open(out / "meta_index.pkl", "wb") as f:
            pickle.dump(light, f)
    else:
        with open(out / "meta.pkl", "wb") as f:
            pickle.dump(metas, f)
    from collections import Counter

    print("done:", dict(Counter(m["split"] for m in metas)), "| queries:", sum(len(m["queries"]) for m in metas), flush=True)


if __name__ == "__main__":
    main()
