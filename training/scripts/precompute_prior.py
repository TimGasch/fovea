"""Precompute app-memory neighbour lists for every instruction query of a dataset.

Writes <data>/prior.pkl: {"boxes": (N,4) float32, "topk": {image_id: (idx (Q,K) int32, w (Q,K) float16)}}
* memory = training images minus the validation hold-out (with element labels)
* training images: leave-one-out (their own entries are excluded)
* val / test images: plain look-up (they are not in the memory)
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kftrain.data import load_meta  # noqa: E402
from kftrain.memory import AppMemory, anchors, screen_doc  # noqa: E402


def is_val(m):
    return int(m["id"][:8], 16) % 40 == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/m1")
    ap.add_argument("--extra", default="data/m1/memory_extra.pkl")
    ap.add_argument("--memmap", action="store_true", help="write prior_boxes.npy/prior_w.npy + small prior.pkl index")
    a = ap.parse_args()
    metas = load_meta(a.data)
    t = time.time()
    extra = []
    if a.extra and Path(a.extra).exists():  # memory-only screenshots (build_memory_metas.py)
        extra = pickle.load(open(a.extra, "rb"))
    mem = AppMemory([m for m in metas if m["split"] == "train" and not is_val(m)] + extra)
    print(f"memory-only extra screenshots: {len(extra)}", flush=True)
    print(f"memory: {mem.X.shape} in {time.time() - t:.0f}s", flush=True)
    topk = {}
    anc = {m["id"]: anchors(m) for m in metas + extra}
    if a.memmap:
        starts = np.zeros(len(metas) + 1, dtype=np.int64)
        starts[1:] = np.cumsum([len(m["queries"]) for m in metas])
        nq, kk = int(starts[-1]), mem.k
        out_b = np.lib.format.open_memmap(Path(a.data) / "prior_boxes.npy.tmp.npy", mode="w+", dtype=np.float16, shape=(nq, kk, 4))
        out_w = np.lib.format.open_memmap(Path(a.data) / "prior_w.npy.tmp.npy", mode="w+", dtype=np.float16, shape=(nq, kk))
    for i, m in enumerate(metas):
        in_memory = m["split"] == "train" and not is_val(m)
        idx, w = mem.topk(m["platform"], [q["instr"] for q in m["queries"]], exclude_img=m["id"] if in_memory else None,
                          screen=screen_doc(m), wh=m["orig_wh"])
        w = w / np.maximum(w.max(1, keepdims=True), 1e-12)  # relative weights: float16-safe
        bx = mem.align(anc[m["id"]], idx, anc)  # (Q,K,4) neighbour boxes shifted onto this screenshot
        if a.memmap:
            out_b[starts[i]: starts[i + 1]] = bx.astype(np.float16)
            out_w[starts[i]: starts[i + 1]] = w.astype(np.float16)
        else:
            topk[m["id"]] = (bx.astype(np.float16), w.astype(np.float16))
        if (i + 1) % 2000 == 0:
            print(f"{i + 1}/{len(metas)} images | {time.time() - t:.0f}s", flush=True)
    if a.memmap:
        out_b.flush()
        out_w.flush()
        del out_b, out_w
        d = Path(a.data)
        (d / "prior_boxes.npy.tmp.npy").replace(d / "prior_boxes.npy")
        (d / "prior_w.npy.tmp.npy").replace(d / "prior_w.npy")
        with open(d / "prior.pkl", "wb") as f:
            pickle.dump({"format": "memmap", "boxes_file": "prior_boxes.npy", "w_file": "prior_w.npy",
                         "start": {m["id"]: int(starts[i]) for i, m in enumerate(metas)}}, f)
        print("done", flush=True)
        return
    tmp = Path(a.data) / "prior.pkl.tmp"  # atomic swap: a running training reloads prior.pkl every epoch
    with open(tmp, "wb") as f:
        pickle.dump({"format": "boxes", "topk": topk}, f, protocol=4)
    tmp.replace(Path(a.data) / "prior.pkl")
    print("done", flush=True)


if __name__ == "__main__":
    main()
