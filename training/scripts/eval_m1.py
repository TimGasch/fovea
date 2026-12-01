"""Evaluation with optional app memory (see kftrain/memory.py) and colour-inversion TTA.

* splits: val (hold-out slice of training images, used to pick the blend weight), test_id, test_ood
* model only (lambda=0) vs. model + app-memory prior: logp + lambda * log(prior + eps)
* the blend weight is chosen on val only, then applied unchanged to the test splits
* app memory indexes training images minus the val hold-out; test images are never indexed
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_m0 import hit, ocr_baseline, size_bucket  # noqa: E402
from kftrain.data import M0Dataset, collate, load_meta  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402
from kftrain.memory import AppMemory, screen_doc  # noqa: E402
from kftrain.model import CANVAS_H, CANVAS_W, STRIDE, build_model, load_compatible, logits_to_point  # noqa: E402

LAMBDAS = [0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5]
BETAS = [0.0, 0.5, 1.0, 2.0]  # weight of the element-ness map (prefer clicking on UI elements, not background)
EPS = 1e-4


def is_val(m):
    return int(m["id"][:8], 16) % 40 == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/m1")
    ap.add_argument("--ckpt", default="runs/m1/best.pt")
    ap.add_argument("--out", default="runs/m1/eval_m1.json")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--icons", default="")
    ap.add_argument("--icon-conf", type=float, default=0.2)
    ap.add_argument("--dump", default="", help="write per-query predictions (JSONL)")
    ap.add_argument("--no-memory", action="store_true", help="no post-hoc blending with the memory prior")
    ap.add_argument("--model-prior", action="store_true", help="feed the memory prior into the model (trained with --prior)")
    a = ap.parse_args()
    dev = "cuda"
    hw = (CANVAS_H // STRIDE, CANVAS_W // STRIDE)

    models = []
    for path in a.ckpt.split(","):  # several checkpoints = ensemble (log-probabilities averaged)
        ck = torch.load(path, map_location=dev)
        mdl = build_model(ck.get("size") or ck.get("args", {}).get("size", "s")).to(dev).eval()
        load_compatible(mdl, ck["model"])
        models.append(mdl)
    metas = load_meta(a.data)
    mem = None if a.no_memory else AppMemory([m for m in metas if m["split"] == "train" and not is_val(m)])
    lambdas = [0.0] if mem is None else LAMBDAS
    combos = [(lam, beta) for beta in BETAS for lam in lambdas]  # combos[0] = (0, 0) = model only
    prior_path = str(Path(a.data) / "prior.pkl") if a.model_prior else None

    raw = {}  # split -> list of (key list, hits per lambda, baseline hit)
    details = []  # per-query predictions (written with --dump)
    for split, splits, holdout in (("val", ("train",), "only"), ("test_id", ("test_id",), "none"), ("test_ood", ("test_ood",), "none")):
        ds = M0Dataset(a.data, splits, train=False, holdout=holdout, prior_path=prior_path,
                       icon_path=a.icons or None, icon_conf=a.icon_conf)
        dl = DataLoader(ds, 2, shuffle=False, num_workers=0, collate_fn=collate)  # workers re-import torch+ROCm (~3 GB RAM each)
        rows = []
        for b in dl:
            args = [b[k].to(dev) for k in ("ocr_ids", "ocr_box", "ocr_valid", "q_ids", "img_index", "q_match")]
            args.append(b["q_prior"].to(dev) if "q_prior" in b else None)
            img = b["img"].to(dev)
            lps, lels = [], []
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for model in models:
                    for im in ([img, 255 - img] if a.tta else [img]):  # TTA: colour-inverted screenshot
                        lo, el = model(im, *args)
                        lps.append(torch.log_softmax(lo.float().flatten(1), 1))
                        lels.append(Fn.logsigmoid(el.float()).flatten(1))  # element-ness (foreground)
            logp = torch.logsumexp(torch.stack(lps), 0)  # mixture of all predictions
            lel = torch.stack(lels).mean(0)
            qi = 0
            for bi, mi in enumerate(b["meta_idx"]):
                m = ds.metas[mi]
                n = len(m["queries"])
                lp = logp[qi : qi + n]
                le = lel[bi : bi + 1]
                if mem is not None:
                    if "q_prior" in b:  # same neighbour lists the model was fed
                        pr = b["q_prior"][qi : qi + n].to(dev).float().flatten(1)
                    else:
                        pr = torch.from_numpy(mem.prior(m["platform"], [q["instr"] for q in m["queries"]],
                                                        screen=screen_doc(m), wh=m["orig_wh"])).to(dev).flatten(1)
                    known = (pr.sum(1, keepdim=True) > 0).float()
                    lprior = torch.log(pr + EPS) * known
                pts = []
                for lam, beta in combos:
                    comb = lp if lam == 0 else lp + lam * lprior
                    if beta:
                        comb = comb + beta * le
                    pts.append(logits_to_point(comb.view(-1, *hw)).cpu())
                for j, q in enumerate(m["queries"]):
                    hits = [hit(*p[j].tolist(), q["bbox"]) for p in pts]
                    bh = hit(*ocr_baseline(q["instr"], m["ocr"]), q["bbox"])
                    keys = ["all", f"kind:{q['kind']}", f"size:{size_bucket(q['bbox'], m['scale'])}"]
                    rows.append((keys, hits, bh))
                    details.append({"split": split, "id": m["id"], "platform": m["platform"], "kind": q["kind"],
                                    "instr": q["instr"], "bbox": [round(v, 1) for v in q["bbox"]],
                                    "pts": [[round(v, 1) for v in p[j].tolist()] for p in pts], "hits": hits})
                qi += n
        raw[split] = rows
        print(f"{split}: {len(rows)} queries", flush=True)

    def table(rows, li):
        st = defaultdict(lambda: [0, 0, 0])
        for keys, hits, bh in rows:
            for k in keys:
                s = st[k]
                s[0] += hits[li]
                s[1] += bh
                s[2] += 1
        return {k: {"acc": round(v[0] / v[2], 4), "ocr_baseline": round(v[1] / v[2], 4), "n": v[2]} for k, v in sorted(st.items())}

    val_all = [np.mean([r[1][li] for r in raw["val"]]) for li in range(len(combos))]
    best = int(np.argmax(val_all))
    print("val accuracy per (lambda, beta):", {f"{l},{bt}": round(float(v), 4) for (l, bt), v in zip(combos, val_all)})
    results = {"lambda_beta_selected_on_val": combos[best], "tta": a.tta, "ckpt": a.ckpt,
               "model_only": {s: table(r, 0) for s, r in raw.items()},
               "with_app_memory": {s: table(r, best) for s, r in raw.items()}}
    Path(a.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    if a.dump:
        with open(a.dump, "w", encoding="utf-8") as f:
            f.write(json.dumps({"combos": combos, "selected": best}) + "\n")
            for d in details:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
    for name in ("model_only", "with_app_memory"):
        print(f"\n##### {name} (lambda,beta={(0.0, 0.0) if name == 'model_only' else combos[best]})")
        for split, r in results[name].items():
            print(f"== {split}")
            for k, v in r.items():
                print(f"  {k:22s} {v['acc']*100:6.1f}%   (ocr-baseline {v['ocr_baseline']*100:5.1f}%, n={v['n']})")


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
