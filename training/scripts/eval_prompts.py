"""How much does a better prompt help? Same target elements, three phrasings (GroundCUA provides all three
for every element of functional_instructions.json, test images included):

  functional  - what the user wants to achieve ("Reorder sources by moving them down ...")
  description - appearance + rough position ("a downward-facing arrow in the bottom toolbar, right of ...")
  direct      - names the element ("Complete this step by clicking on `Move source(s) down`.")

Evaluation only: these test-image variants are never used for training. Model only (no memory prior,
like an unseen app), optional colour-inversion TTA.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_m0 import hit, size_bucket  # noqa: E402
from kftrain.data import M0Dataset, collate  # noqa: E402
from kftrain.model import CANVAS_H, CANVAS_W, STRIDE, build_model, load_compatible, logits_to_point  # noqa: E402

VARIANTS = {"functional_instruction": "functional", "description": "description", "simple_instruction": "direct"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/m1")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--instr", default="data/raw/groundcua/groundcua_data/functional_instructions.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tta", action="store_true")
    a = ap.parse_args()
    dev = "cuda"
    hw = (CANVAS_H // STRIDE, CANVAS_W // STRIDE)
    models = []
    for path in a.ckpt.split(","):
        ck = torch.load(path, map_location=dev)
        mdl = build_model(ck.get("size") or ck.get("args", {}).get("size", "s")).to(dev).eval()
        load_compatible(mdl, ck["model"])
        models.append(mdl)

    per_img = defaultdict(list)
    for e in json.loads(Path(a.instr).read_text(encoding="utf-8")):
        v = e.get("all_instructions") or {}
        if all(v.get(k) for k in VARIANTS):
            per_img[e["id"]].append((e["bbox"], {VARIANTS[k]: v[k] for k in VARIANTS}))

    st = defaultdict(lambda: [0, 0])
    for split in ("test_id", "test_ood"):
        ds = M0Dataset(a.data, (split,), train=False)
        metas = ds.metas if isinstance(ds.metas, list) else None
        for i in range(len(ds)):
            mi = ds.index[i]
            m = ds.metas[mi]
            elems = per_img.get(m["id"], [])
            if not elems:
                continue
            qs = []
            for box, var in elems:
                sb = [c * m["scale"] for c in box]
                for name, instr in var.items():
                    qs.append({"instr": instr, "bbox": sb, "kind": name, "text": ""})
            m = dict(m, queries=qs)
            if metas is not None:
                metas[mi] = m
            else:  # lazy metas: patch the single entry through a tiny wrapper
                ds.metas = {mi: m}
            b = collate([ds[i]])
            args = [b[k].to(dev) for k in ("ocr_ids", "ocr_box", "ocr_valid", "q_ids", "img_index", "q_match")]
            img = b["img"].to(dev)
            lps = []
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for model in models:
                    for im in ([img, 255 - img] if a.tta else [img]):
                        lo, _ = model(im, *args, torch.zeros(len(qs), *hw, device=dev))
                        lps.append(torch.log_softmax(lo.float().flatten(1), 1))
            pts = logits_to_point(torch.logsumexp(torch.stack(lps), 0).view(-1, *hw)).cpu()
            for j, q in enumerate(qs):
                h = hit(*pts[j].tolist(), q["bbox"])
                for k in (f"{split}|{q['kind']}|all", f"{split}|{q['kind']}|{size_bucket(q['bbox'], m['scale'])}"):
                    st[k][0] += h
                    st[k][1] += 1
    out = {k: {"acc": round(v[0] / v[1], 4), "n": v[1]} for k, v in sorted(st.items())}
    Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    for k, v in out.items():
        print(f"{k:45s} {v['acc'] * 100:5.1f}%  n={v['n']}")


if __name__ == "__main__":
    code = 0
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    if os.name == "nt":
        import ctypes

        k32 = ctypes.windll.kernel32
        k32.TerminateProcess(k32.GetCurrentProcess(), code)
    os._exit(code)
