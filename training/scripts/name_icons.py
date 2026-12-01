"""Icon tokens for Fovea: detector boxes without OCR text -> crop from the original PNG -> icon namer.

Same pipeline for every split. Training images are named by the namer trained on the *other* fold of
apps (realistic, imperfect names, like on an unseen app); val/test images by the namer trained on all
training apps. Output <data>/icon_tokens.pkl: {image_id: [(canvas_box, name, confidence), ...]}.
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_icon_crops import fold_of, is_val  # noqa: E402
from kftrain.data import LazyMetas, png_path  # noqa: E402
from kftrain.detector import Detector, decode  # noqa: E402
from kftrain.namer import S, Namer  # noqa: E402


def load_namer(path, dev):
    ck = torch.load(path, map_location=dev)
    m = Namer().to(dev).eval()
    m.load_state_dict(ck["model"])
    vocab = ck["vocab"]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        zv = torch.cat([m.embed_txt(Namer.encode_names(vocab[k: k + 4096]).to(dev)) for k in range(0, len(vocab), 4096)])
    return m, vocab, zv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/m2")
    ap.add_argument("--detector", default="runs/det1/detector.pt")
    ap.add_argument("--namers", default="runs/namer_f0/namer.pt,runs/namer_f1/namer.pt,runs/namer_all/namer.pt")
    ap.add_argument("--thresh", type=float, default=0.3, help="detector score")
    ap.add_argument("--splits", default="train,test_id,test_ood")
    ap.add_argument("--partial", action="store_true", help="only images whose namer exists yet; resumable")
    ap.add_argument("--out", default="icon_tokens.pkl", help="output file name inside --data")
    ap.add_argument("--all-namer", action="store_true", help="name every image with namer_all (for sets namer_all never"
                    " saw, e.g. OS-Atlas: same namer as the benchmarks, closes the train/test confidence gap)")
    ap.add_argument("--keep-junk", action="store_true", help="also name boxes whose OCR is only 1-2 characters"
                    " ('Q' for a magnifier, '+' ...): such OCR is noise, not a label")
    a = ap.parse_args()
    dev = "cuda"
    det = Detector().to(dev).eval()
    det.load_state_dict(torch.load(a.detector, map_location=dev)["model"])
    paths = a.namers.split(",")
    nms = [load_namer(p, dev) if Path(p).exists() else None for p in paths]
    f0, f1, fall = nms
    part_path = Path(a.data) / a.out.replace(".pkl", ".partial.pkl")  # resumable: earlier partial runs
    lm = LazyMetas(Path(a.data))
    mm = np.load(Path(a.data) / "images_u8.npy", mmap_mode="r")
    shape, off = mm.shape[1:], mm.offset
    del mm
    fh = open(Path(a.data) / "images_u8.npy", "rb", buffering=0)
    n_px = int(np.prod(shape))
    root = Path(a.data).parent
    want = set(a.splits.split(","))
    todo = [i for i, li in enumerate(lm.light) if li["split"] in want]
    out = pickle.load(open(part_path, "rb")) if part_path.exists() else {}
    t0 = time.time()

    def namer_for(m):
        if a.all_namer:
            return fall
        if m["split"] == "train" and not is_val(m["id"]):
            return f1 if fold_of(m["platform"]) == 0 else f0  # the other fold's namer
        return fall

    def crops_for(m, boxes):
        im = Image.open(png_path(m, root)).convert("RGB")
        s = m["scale"]
        res = []
        for b in boxes:
            x1, y1, x2, y2 = (v / s for v in b[:4])
            side = max(x2 - x1, y2 - y1) * 1.3
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            c = im.crop((round(cx - side / 2), round(cy - side / 2), round(cx + side / 2), round(cy + side / 2)))
            res.append(np.asarray(c.resize((S, S), Image.BILINEAR)))
        return res

    pool = ThreadPoolExecutor(4)
    for n, i in enumerate(todo, 1):
        m = lm[i]
        if m["id"] in out or namer_for(m) is None:
            continue
        fh.seek(off + i * n_px)
        buf = np.empty(shape, np.uint8)
        fh.readinto(memoryview(buf).cast("B"))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            boxes = decode(det(torch.from_numpy(buf).permute(2, 0, 1)[None].to(dev)), thresh=a.thresh)[0]
        keep = []
        for b in boxes:
            w, h = b[2] - b[0], b[3] - b[1]
            ws, hs = w / m["scale"], h / m["scale"]
            if not (6 <= ws <= 160 and 6 <= hs <= 160):
                continue
            if any(b[0] <= (o[0][0] + o[0][2]) / 2 <= b[2] and b[1] <= (o[0][1] + o[0][3]) / 2 <= b[3]
                   and not (a.keep_junk and len(str(o[1]).strip()) <= 2) for o in m["ocr"]):
                continue  # has text: OCR covers it
            keep.append(b)
        toks = []
        if keep:
            cr = pool.submit(crops_for, m, keep).result()
            nm, vocab, zv = namer_for(m)
            x = torch.from_numpy(np.stack(cr)).permute(0, 3, 1, 2).to(dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                lg = nm.logit_scale.exp().clamp(max=100) * nm.embed_img(x) @ zv.T
            p, j = torch.softmax(lg.float(), 1).max(1)
            for b, pi, ji in zip(keep, p.tolist(), j.tolist()):
                toks.append(([float(v) for v in b[:4]], vocab[ji], round(pi, 3)))
        out[m["id"]] = toks
        if n % 2000 == 0:
            print(f"{n}/{len(todo)} images | {time.time() - t0:.0f}s | tokens/img {np.mean([len(v) for v in out.values()]):.1f}",
                  flush=True)
    complete = all(n is not None for n in nms)
    with open(Path(a.data) / (a.out if complete and not a.partial else part_path.name), "wb") as f:
        pickle.dump(out, f)
    print("done", len(out), flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
