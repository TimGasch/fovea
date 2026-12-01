"""Train the UI element detector (kftrain/detector.py) on m2 element boxes; evaluate recall/precision on test.

Only images with the full element JSON are used (elems_full). Validation slice and test images are
never trained on. Resumable (<run>/last.pt).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")  # exhaustive kernel search took >10 min for new conv shapes

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kftrain.data import LazyMetas  # noqa: E402
from kftrain.detector import Detector, decode, det_loss, make_targets  # noqa: E402


def is_val(i):
    return int(i[:8], 16) % 40 == 0


class DetSet(Dataset):
    def __init__(self, data, split, train):
        self.dir = Path(data)
        self.metas = LazyMetas(self.dir)
        lt = self.metas.light
        if split == "train":
            self.index = [i for i, m in enumerate(lt) if m["split"] == "train" and not is_val(m["id"])]
        else:
            self.index = [i for i, m in enumerate(lt) if m["split"] == split]
        self.train = train
        self._fh = None
        self._shape = None

    def __len__(self):
        return len(self.index)

    def img(self, i):
        if self._fh is None:
            mm = np.load(self.dir / "images_u8.npy", mmap_mode="r")
            self._shape, self._off = mm.shape[1:], mm.offset
            del mm
            self._fh = open(self.dir / "images_u8.npy", "rb", buffering=0)
        n = int(np.prod(self._shape))
        buf = np.empty(self._shape, np.uint8)
        self._fh.seek(self._off + i * n)
        self._fh.readinto(memoryview(buf).cast("B"))
        return buf

    def __getitem__(self, k):
        i = self.index[k]
        m = self.metas[i]
        if self.train and not m.get("elems_full"):
            return self[random.randrange(len(self))]
        img = torch.from_numpy(self.img(i)).permute(2, 0, 1)
        if self.train and random.random() < 0.2:
            img = 255 - img
        hm, ind, wh, off, msk = make_targets(m["elems"])
        return img, torch.from_numpy(hm), torch.from_numpy(ind), torch.from_numpy(wh), torch.from_numpy(off), \
            torch.from_numpy(msk), i

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_fh"] = None
        return d


def iou(a, b):
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2, y2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-6)


@torch.no_grad()
def evaluate(model, ds, dev, n_img=200, thresh=0.25):
    model.eval()
    rec = prec = cen = 0.0
    n = 0
    for k in range(min(n_img, len(ds))):
        img, *_, i = ds[k]
        m = ds.metas[i]
        gt = np.array(m["elems"], np.float32).reshape(-1, 4)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(img[None].to(dev))
        det = decode(out, thresh=thresh)[0]
        if len(gt) == 0:
            continue
        if len(det):
            io = iou(gt, det[:, :4])
            rec += (io.max(1) >= 0.5).mean()
            prec += (io.max(0) >= 0.5).mean()
            dc = np.stack([(det[:, 0] + det[:, 2]) / 2, (det[:, 1] + det[:, 3]) / 2], 1)
            inside = (dc[None, :, 0] >= gt[:, None, 0]) & (dc[None, :, 0] <= gt[:, None, 2]) & \
                     (dc[None, :, 1] >= gt[:, None, 1]) & (dc[None, :, 1] <= gt[:, None, 3])
            cen += inside.any(1).mean()  # GT element contains a detected centre
        n += 1
    model.train()
    return {"recall@0.5": round(rec / max(n, 1), 4), "precision@0.5": round(prec / max(n, 1), 4),
            "gt_with_centre": round(cen / max(n, 1), 4), "n": n}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/m2")
    ap.add_argument("--run", default="runs/det1")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=2000)
    a = ap.parse_args()
    dev = "cuda"
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    tr = DetSet(a.data, "train", True)
    te = DetSet(a.data, "test_ood", False)
    dl = DataLoader(tr, a.batch, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=False)
    model = Detector().to(dev)
    print("params %.2fM | train images %d" % (sum(p.numel() for p in model.parameters()) / 1e6, len(tr)), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    step = 0
    if (run / "last.pt").exists():
        s = torch.load(run / "last.pt", map_location=dev)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        step = s["step"]
        print("resumed from", step, flush=True)

    def lr_at(s):
        return a.lr * min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))

    log = open(run / "log.jsonl", "a", encoding="utf-8")
    t0, seen = time.time(), 0
    while step < a.steps:
        for img, hm, ind, wh, off, msk, _ in dl:
            if step >= a.steps:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(img.to(dev))
            loss, parts = det_loss(out, hm.to(dev), ind.to(dev), wh.to(dev), off.to(dev), msk.to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            step += 1
            seen += img.shape[0]
            if step % 100 == 0:
                r = {"step": step, "loss": round(loss.item(), 3), "hm": round(parts[0], 3), "wh": round(parts[1], 3),
                     "off": round(parts[2], 3), "img_per_s": round(seen / (time.time() - t0), 1)}
                print(json.dumps(r), flush=True)
                log.write(json.dumps(r) + "\n")
                log.flush()
            if step % a.eval_every == 0 or step == a.steps:
                r = {"step": step, **{f"ood_{k}": v for k, v in evaluate(model, te, dev).items()}}
                print(json.dumps(r), flush=True)
                log.write(json.dumps(r) + "\n")
                log.flush()
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, run / "last.pt.tmp")
                Path(run / "last.pt.tmp").replace(run / "last.pt")
                torch.save({"model": model.state_dict(), "step": step}, run / "detector.pt")
    print("training done", flush=True)
    log.close()
    sys.stdout.flush()
    if os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.TerminateProcess(ctypes.windll.kernel32.GetCurrentProcess(), 0)
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        os._exit(1)
