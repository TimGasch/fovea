"""Icon crops with names for the icon namer (kftrain/namer.py).

From the per-image element JSONs (GroundCUA, human labels) keep "icon-like" elements: a label, 6-160 px,
and no OCR text inside that already matches the label (those are handled by OCR). Crops come from the
original PNG (small icons are ~2x larger than on the training canvas), 15 % margin, square, 40x40.

Output <out>/: crops.npy (N,40,40,3) uint8, crops_meta.pkl with per-crop
  label, platform, split, fold (platform hash: two namers label each other's apps), image id, canvas box.
Train = m2 training images minus the validation slice; test_id / test_ood crops are for evaluation only.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_groundcua_subset import local_name  # noqa: E402

from kftrain.text import normalize, trigrams  # noqa: E402

S = 40
_root = None


def _init(root):
    global _root
    _root = Path(root)


def fold_of(platform: str) -> int:
    return zlib.crc32(platform.encode()) % 2


def is_val(img_id: str) -> bool:
    return int(img_id[:8], 16) % 40 == 0


def texty(label: str, box, ocr) -> bool:
    lt = trigrams(normalize(label))
    for b, t, _ in ocr:
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if box[0] <= cx <= box[2] and box[1] <= cy <= box[3]:
            ot = trigrams(normalize(t))
            if lt and ot and len(lt & ot) / len(lt) >= 0.5:
                return True
            if normalize(t) == normalize(label):
                return True
    return False


def process(job):
    k, metas, out_dir = job
    crops, rows = [], []
    for m in metas:
        ann = _root / "raw/groundcua/data" / local_name(m["platform"]) / f"{m['id']}.json"
        png = _root / "raw/groundcua/images" / local_name(m["platform"]) / f"{m['id']}.png"
        if not ann.exists() or not png.exists():
            continue
        s = m["scale"]
        ocr = [([b[0] / s, b[1] / s, b[2] / s, b[3] / s], t, p) for b, t, p in m["ocr"]]
        try:
            items = json.loads(ann.read_text(encoding="utf-8"))
            im = None
            for e in items:
                lab = (e.get("text") or "").strip()
                bb = e.get("bbox")
                if not lab or not bb or len(lab) > 50:
                    continue
                w, h = bb[2] - bb[0], bb[3] - bb[1]
                if not (6 <= w <= 160 and 6 <= h <= 160) or max(w, h) / max(min(w, h), 1) > 4:
                    continue
                if texty(lab, bb, ocr):
                    continue
                if im is None:
                    im = Image.open(png).convert("RGB")
                side = max(w, h) * 1.3
                cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
                c = im.crop((round(cx - side / 2), round(cy - side / 2), round(cx + side / 2), round(cy + side / 2)))
                crops.append(np.asarray(c.resize((S, S), Image.BILINEAR)))
                rows.append({"label": lab, "platform": m["platform"], "split": m["split"], "fold": fold_of(m["platform"]),
                             "id": m["id"], "box": [bb[0] * s, bb[1] * s, bb[2] * s, bb[3] * s]})
        except Exception as exc:  # broken file: skip image
            print("skip", m["id"], exc, flush=True)
    arr = np.stack(crops) if crops else np.zeros((0, S, S, 3), np.uint8)
    np.save(Path(out_dir) / f"part_{k:05d}.npy", arr)
    return k, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/m2")
    ap.add_argument("--out", default="data/icons_crops")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=300)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    from kftrain.data import LazyMetas  # torch import only in the main process

    lm = LazyMetas(Path(a.data))
    sel = [i for i, li in enumerate(lm.light) if li["split"] != "train" or not is_val(li["id"])]
    jobs = []
    for k in range(0, len(sel), a.chunk):
        ms = [lm[i] for i in sel[k: k + a.chunk]]
        ms = [{key: m[key] for key in ("id", "platform", "split", "scale", "ocr")} for m in ms]
        jobs.append((k // a.chunk, ms, str(out / "parts")))
    print(f"{len(sel)} images in {len(jobs)} chunks", flush=True)
    rows_by = {}
    with Pool(a.workers, initializer=_init, initargs=(str(Path(a.data).parent),)) as pool:
        for n, (k, rows) in enumerate(pool.imap_unordered(process, jobs), 1):
            rows_by[k] = rows
            if n % 10 == 0:
                print(f"{n}/{len(jobs)} chunks, crops so far {sum(len(r) for r in rows_by.values())}", flush=True)
    parts = [np.load(out / "parts" / f"part_{k:05d}.npy") for k in range(len(jobs))]
    total = sum(len(p) for p in parts)
    crops = np.lib.format.open_memmap(out / "crops.npy", mode="w+", dtype=np.uint8, shape=(total, S, S, 3))
    meta, o = [], 0
    for k, p in enumerate(parts):
        crops[o: o + len(p)] = p
        o += len(p)
        meta += rows_by[k]
    crops.flush()
    with open(out / "crops_meta.pkl", "wb") as f:
        pickle.dump(meta, f)
    for p in (out / "parts").glob("*.npy"):
        p.unlink()
    from collections import Counter

    print("done:", total, "crops |", Counter(r["split"] for r in meta), "| unique labels:", len({r["label"] for r in meta}))


if __name__ == "__main__":
    main()
