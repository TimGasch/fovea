"""Two-stage evaluation: full screenshot, then a zoomed crop (up to 2x the canvas scale) around the
stage-1 point. Small icons are ~8 px on the full-screen canvas; in the crop they are ~16 px.

* stage 1 = eval_m1.py's ensemble (+TTA) with the app-memory prior blend (lambda, beta) chosen on val
* stage 2: crop of the original PNG centred on the stage-1 point; model run without memory prior
* final heatmap on the crop grid: logp_crop + w * logp_stage1 (resampled); w chosen on val only,
  separately for instructions with / without absolute-position words ("top left", "corner" ...)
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
import torch.nn.functional as Fn
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_m0 import hit, size_bucket  # noqa: E402
from kftrain.data import MAX_OCR, OCR_LEN, POS_WORDS, Q_LEN, M0Dataset, collate, png_path  # noqa: E402
from kftrain.model import CANVAS_H, CANVAS_W, STRIDE, build_model, load_compatible, logits_to_point  # noqa: E402
from kftrain.text import N_MATCH, InstructionMatcher, encode, normalize, trigrams  # noqa: E402

LAMBDAS = [0.0, 0.2, 0.5, 1.0]
BETAS = [0.0, 0.5, 1.0]
WS = [None, 0.0, 0.25, 0.5, 1.0, 2.0]  # None = stage 1 only
H8, W8 = CANVAS_H // STRIDE, CANVAS_W // STRIDE
EPS = 1e-4


def is_val(m):
    return int(m["id"][:8], 16) % 40 == 0


def run_models(models, tta, img, args):
    lps, lels = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for model in models:
            for im in ([img, 255 - img] if tta else [img]):
                lo, el = model(im, *args)
                lps.append(torch.log_softmax(lo.float().flatten(1), 1))
                lels.append(Fn.logsigmoid(el.float()).flatten(1))
    return torch.logsumexp(torch.stack(lps), 0), torch.stack(lels).mean(0)


def crop_inputs(m, pt, data_root):
    """Crop window (original px) centred on a canvas point; returns image tensor, OCR arrays, mapping."""
    s = m["scale"]
    w0, h0 = m["orig_wh"]
    s2 = min(1.0, 2 * s)
    cw, ch = round(CANVAS_W / s2), round(CANVAS_H / s2)
    cx, cy = pt[0] / s, pt[1] / s
    x0 = int(min(max(cx - cw / 2, 0), max(0, w0 - cw)))
    y0 = int(min(max(cy - ch / 2, 0), max(0, h0 - ch)))
    im = Image.open(png_path(m, data_root)).convert("RGB").crop((x0, y0, x0 + cw, y0 + ch))
    im = im.resize((CANVAS_W, CANVAS_H), Image.BILINEAR)
    fx, fy = CANVAS_W / cw, CANVAS_H / ch
    ids = np.zeros((MAX_OCR, OCR_LEN), dtype=np.int16)
    box = np.zeros((MAX_OCR, 4), dtype=np.float32)
    valid = np.zeros(MAX_OCR, dtype=bool)
    texts = []
    for b, t, _ in m["ocr"]:
        nb = [(b[0] / s - x0) * fx, (b[1] / s - y0) * fy, (b[2] / s - x0) * fx, (b[3] / s - y0) * fy]
        if not (0 <= (nb[0] + nb[2]) / 2 < CANVAS_W and 0 <= (nb[1] + nb[3]) / 2 < CANVAS_H) or len(texts) >= MAX_OCR:
            continue
        k = len(texts)
        ids[k] = encode(t, OCR_LEN)
        box[k] = np.clip([nb[0] / CANVAS_W, nb[1] / CANVAS_H, nb[2] / CANVAS_W, nb[3] / CANVAS_H], 0, 1)
        valid[k] = True
        texts.append(t)
    img = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)
    return img, ids, box, valid, texts, (s, x0, y0, fx, fy)


def resample_full_to_crop(lp_full, mp):
    """Stage-1 log-probs (H8,W8 over the full canvas) sampled at the crop's grid cells."""
    s, x0, y0, fx, fy = mp
    xs = ((np.arange(W8) + 0.5) * STRIDE / fx + x0) * s  # crop cell centre -> full canvas px
    ys = ((np.arange(H8) + 0.5) * STRIDE / fy + y0) * s
    xi = np.clip((xs / STRIDE).astype(int), 0, W8 - 1)
    yi = np.clip((ys / STRIDE).astype(int), 0, H8 - 1)
    return lp_full[np.ix_(yi, xi)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/m1")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--icons", default="")
    ap.add_argument("--icon-conf", type=float, default=0.2)
    ap.add_argument("--model-prior", action="store_true")
    ap.add_argument("--splits", default="val,test_id,test_ood")
    ap.add_argument("--val-max", type=int, default=500, help="val images used for the selection (speed)")
    a = ap.parse_args()
    if Path(a.out).exists() and os.environ.get("KF_EVAL_FORCE") != "1":
        print("result exists, skipping:", a.out, flush=True)  # e.g. already run ahead of a pipeline
        return
    dev = "cuda"
    models = []
    for path in a.ckpt.split(","):
        ck = torch.load(path, map_location=dev)
        mdl = build_model(ck.get("size") or ck.get("args", {}).get("size", "s")).to(dev).eval()
        load_compatible(mdl, ck["model"])
        models.append(mdl)
    prior_path = str(Path(a.data) / "prior.pkl") if a.model_prior else None
    data_root = Path(a.data).parent
    combos = [(lam, beta) for beta in BETAS for lam in LAMBDAS]
    rows = defaultdict(list)  # split -> (keys, pos_word, hits[combo][w])
    cfg = {"val": (("train",), "only"), "test_id": (("test_id",), "none"), "test_ood": (("test_ood",), "none")}
    for split in a.splits.split(","):
        splits, holdout = cfg[split]
        ds = M0Dataset(a.data, splits, train=False, holdout=holdout, prior_path=prior_path,
                       icon_path=a.icons or None, icon_conf=a.icon_conf)
        sel = range(len(ds))
        if split == "val" and len(ds) > a.val_max:
            sel = np.linspace(0, len(ds) - 1, a.val_max).astype(int).tolist()  # spread over all apps
        for n_img, i in enumerate(sel):
            b = collate([ds[i]])
            m = ds.metas[b["meta_idx"][0]]
            args = [b[k].to(dev) for k in ("ocr_ids", "ocr_box", "ocr_valid", "q_ids", "img_index", "q_match")]
            args.append(b["q_prior"].to(dev) if "q_prior" in b else None)
            lp, le = run_models(models, a.tta, b["img"].to(dev), args)
            if "q_prior" in b:
                pr = b["q_prior"].to(dev).float().flatten(1)
                lprior = torch.log(pr + EPS) * (pr.sum(1, keepdim=True) > 0).float()
            else:
                lprior = torch.zeros_like(lp)
            full = {}  # combo -> (Q,H8,W8) combined log scores
            for lam, beta in combos:
                full[(lam, beta)] = (lp + lam * lprior + beta * le).view(-1, H8, W8)
            qs = m["queries"]
            # stage 2 per combo would be too slow: crops are centred on the stage-1 point of each combo,
            # but only distinct points are evaluated (most combos agree)
            zoomable = min(1.0, 2 * m["scale"]) > 1.15 * m["scale"]
            per_q = [[None] * len(combos) for _ in qs]
            cache = {}
            for ci, cb in enumerate(combos):
                pts = logits_to_point(full[cb]).cpu().numpy()
                for j, q in enumerate(qs):
                    p1 = pts[j]
                    res = [hit(*p1.tolist(), q["bbox"])]  # w=None: stage 1 only
                    if zoomable:
                        key = (j, int(p1[0] // 16), int(p1[1] // 16))
                        if key not in cache:
                            img, ids, box, valid, texts, mp = crop_inputs(m, p1, data_root)
                            norm = [normalize(t) for t in texts]
                            tri = [trigrams(t) if t else set() for t in norm]
                            qm = np.zeros((1, MAX_OCR, N_MATCH), dtype=np.float32)
                            if texts:
                                qm[0, : len(texts)] = InstructionMatcher(q["instr"]).features(norm, tri)
                            cargs = [torch.from_numpy(ids)[None].to(dev), torch.from_numpy(box)[None].to(dev),
                                     torch.from_numpy(valid)[None].to(dev),
                                     torch.from_numpy(encode(q["instr"], Q_LEN))[None].to(dev),
                                     torch.zeros(1, dtype=torch.long, device=dev), torch.from_numpy(qm).to(dev), None]
                            clp, _ = run_models(models, a.tta, img[None].to(dev), cargs)
                            cache[key] = (clp.view(H8, W8).cpu().numpy(), mp)
                        clp, mp = cache[key]
                        fl = torch.log_softmax(full[cb][j].flatten(), 0).view(H8, W8).cpu().numpy()
                        fr = resample_full_to_crop(fl, mp)
                        s, x0, y0, fx, fy = mp
                        for w in WS[1:]:
                            comb = torch.from_numpy(clp + w * fr)[None]
                            cp = logits_to_point(comb)[0].numpy()
                            back = ((cp[0] / fx + x0) * s, (cp[1] / fy + y0) * s)
                            res.append(hit(*back, q["bbox"]))
                    else:
                        res += [res[0]] * (len(WS) - 1)
                    per_q[j][ci] = res
            for j, q in enumerate(qs):
                keys = ["all", f"kind:{q['kind']}", f"size:{size_bucket(q['bbox'], m['scale'])}"]
                rows[split].append((keys, bool(POS_WORDS.search(q["instr"])), per_q[j]))
            if (n_img + 1) % 50 == 0:
                print(f"{split}: {n_img + 1}/{len(ds)} images", flush=True)
        print(f"{split}: {len(rows[split])} queries", flush=True)

    # selection on val: combo, then w for position-word / other instructions
    val = rows["val"]

    def acc(rs, ci, wp, wn):
        return np.mean([r[2][ci][wp if r[1] else wn] for r in rs])

    best = None
    for ci in range(len(combos)):
        for wp in range(len(WS)):
            for wn in range(len(WS)):
                v = acc(val, ci, wp, wn)
                if best is None or v > best[0]:
                    best = (v, ci, wp, wn)
    base = max(range(len(combos)), key=lambda ci: acc(val, ci, 0, 0))
    _, ci, wp, wn = best
    out = {"selected": {"combo": combos[ci], "w_pos": WS[wp], "w_other": WS[wn], "val": best[0]},
           "stage1_selected": {"combo": combos[base], "val": acc(val, base, 0, 0)}, "ckpt": a.ckpt, "tta": a.tta}
    for name, (c, p, n) in (("stage1", (base, 0, 0)), ("zoom", (ci, wp, wn))):
        out[name] = {}
        for split, rs in rows.items():
            st = defaultdict(lambda: [0, 0])
            for keys, pw, res in rs:
                h = res[c][p if pw else n]
                for k in keys:
                    st[k][0] += h
                    st[k][1] += 1
            out[name][split] = {k: {"acc": round(v[0] / v[1], 4), "n": v[1]} for k, v in sorted(st.items())}
    Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["selected"]), json.dumps(out["stage1_selected"]))
    for name in ("stage1", "zoom"):
        print(f"\n##### {name}")
        for split, r in out[name].items():
            print(f"== {split}: " + "  ".join(f"{k}={v['acc'] * 100:.1f}" for k, v in r.items()))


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
