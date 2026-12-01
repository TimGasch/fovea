"""Full M0 evaluation: model vs. a non-learned OCR string-matching baseline.

Reports click accuracy (point inside the target box) for in-distribution (test_id) and
held-out platforms (test_ood), split by instruction kind and target size.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kftrain.data import M0Dataset, collate  # noqa: E402
from kftrain.model import CANVAS_H, CANVAS_W, build_model, logits_to_point  # noqa: E402
from kftrain.text import normalize  # noqa: E402

QUOTED = re.compile(r"['\"`]([^'\"`]{1,60})['\"`]")


def size_bucket(box, scale):
    w, h = (box[2] - box[0]) / scale, (box[3] - box[1]) / scale  # original pixels
    a = w * h
    return "small(<32²)" if a < 32 * 32 else "medium(<96²)" if a < 96 * 96 else "large"


def ocr_baseline(instr, ocr):
    """Pick the OCR box whose text best matches the quoted phrase (or the whole instruction)."""
    if not ocr:
        return CANVAS_W / 2, CANVAS_H / 2
    m = QUOTED.findall(instr)
    needle = normalize(m[0] if m else instr)
    best, best_s = None, -1.0
    for b, t, _ in ocr:
        t = normalize(t)
        if not t:
            continue
        s = difflib.SequenceMatcher(None, needle, t).ratio()
        if t in needle and len(t) >= 3:
            s = max(s, 0.5 + 0.5 * len(t) / max(len(needle), 1))
        if s > best_s:
            best, best_s = b, s
    if best is None:
        return CANVAS_W / 2, CANVAS_H / 2
    return (best[0] + best[2]) / 2, (best[1] + best[3]) / 2


def hit(x, y, b):
    return b[0] <= x <= b[2] and b[1] <= y <= b[3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/m0")
    ap.add_argument("--ckpt", default="runs/m0b/best.pt")
    ap.add_argument("--out", default="runs/m0b/eval.json")
    ap.add_argument("--tta", action="store_true", help="average with the colour-inverted screenshot")
    a = ap.parse_args()
    dev = "cuda"

    ck = torch.load(a.ckpt, map_location=dev)
    model = build_model(ck.get("size", "s")).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    model_hw = (CANVAS_H // 8, CANVAS_W // 8)

    results = {}
    for split in ("test_id", "test_ood"):
        ds = M0Dataset(a.data, (split,), train=False)
        dl = DataLoader(ds, 2, shuffle=False, num_workers=2, collate_fn=collate)
        stats = defaultdict(lambda: [0, 0, 0])  # key -> [model hits, baseline hits, total]
        for b in dl:
            args = [b[k].to(dev) for k in ("ocr_ids", "ocr_box", "ocr_valid", "q_ids", "img_index", "q_match")]
            img = b["img"].to(dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                logits = torch.log_softmax(model(img, *args)[0].float().flatten(1), 1)
                if a.tta:  # also look at the colour-inverted screenshot (dark/light theme) and average
                    logits = torch.logaddexp(logits, torch.log_softmax(model(255 - img, *args)[0].float().flatten(1), 1))
            pts = logits_to_point(logits.view(-1, *model_hw)).cpu()
            qi = 0
            for mi in b["meta_idx"]:
                m = ds.metas[mi]
                for q in m["queries"]:
                    x, y = pts[qi].tolist()
                    qi += 1
                    bx, by = ocr_baseline(q["instr"], m["ocr"])
                    mh, bh = hit(x, y, q["bbox"]), hit(bx, by, q["bbox"])
                    for key in ("all", f"kind:{q['kind']}", f"size:{size_bucket(q['bbox'], m['scale'])}"):
                        s = stats[key]
                        s[0] += mh
                        s[1] += bh
                        s[2] += 1
        results[split] = {k: {"model": round(v[0] / v[2], 4), "ocr_baseline": round(v[1] / v[2], 4), "n": v[2]}
                          for k, v in sorted(stats.items())}

    Path(a.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    for split, r in results.items():
        print(f"\n== {split}")
        print(f"{'':24s} {'model':>7s} {'ocr-bl':>7s} {'n':>6s}")
        for k, v in r.items():
            print(f"{k:24s} {v['model']*100:6.1f}% {v['ocr_baseline']*100:6.1f}% {v['n']:6d}")


if __name__ == "__main__":
    main()
