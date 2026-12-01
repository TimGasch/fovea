"""Add element boxes + labels from per-image element JSONs that arrived after prep (train images only).

Reads <data>/meta_blob.npy (LazyMetas), writes meta_blob.next.npy / meta_off.next.npy / meta_index.next.pkl;
swap them in with --swap once no training run has the old files open (Windows cannot replace mapped files).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kftrain.data import LazyMetas  # noqa: E402
from fetch_groundcua_subset import local_name  # noqa: E402

NAMES = ("meta_blob", "meta_off", "meta_index")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/m2")
    ap.add_argument("--swap", action="store_true")
    a = ap.parse_args()
    d = Path(a.data)
    if a.swap:
        for n, ext in zip(NAMES, ("npy", "npy", "pkl")):
            (d / f"{n}.next.{ext}").replace(d / f"{n}.{ext}")
        print("swapped")
        return
    lm = LazyMetas(d)
    parts, light, added = [], [], 0
    for i in range(len(lm)):
        m = lm[i]
        if m["split"] == "train" and not m.get("elems_full"):
            ann = d.parent / "raw/groundcua/data" / local_name(m["platform"]) / f"{m['id']}.json"
            if ann.exists():
                s = m["scale"]
                items = [e for e in json.loads(ann.read_text(encoding="utf-8")) if e.get("bbox")]
                sc = lambda b: [b[0] * s, b[1] * s, b[2] * s, b[3] * s]  # noqa: E731
                m["elems"] = [sc(e["bbox"]) for e in items]
                m["elem_labels"] = [(sc(e["bbox"]), e["text"].strip()) for e in items if (e.get("text") or "").strip()]
                m["elems_full"] = True
                added += 1
        parts.append(json.dumps(m, ensure_ascii=False).encode("utf-8"))
        light.append({"id": m["id"], "platform": m["platform"], "split": m["split"], "n_queries": len(m["queries"])})
        if (i + 1) % 5000 == 0:
            print(f"{i + 1}/{len(lm)} | labels added for {added}", flush=True)
    off = np.zeros(len(parts) + 1, dtype=np.int64)
    off[1:] = np.cumsum([len(p) for p in parts])
    blob = np.lib.format.open_memmap(d / "meta_blob.next.npy", mode="w+", dtype=np.uint8, shape=(int(off[-1]),))
    for i, p in enumerate(parts):
        blob[off[i]: off[i + 1]] = np.frombuffer(p, dtype=np.uint8)
    blob.flush()
    np.save(d / "meta_off.next.npy", off)
    with open(d / "meta_index.next.pkl", "wb") as f:
        pickle.dump(light, f)
    print(f"done: element JSONs added for {added} images", flush=True)


if __name__ == "__main__":
    main()
