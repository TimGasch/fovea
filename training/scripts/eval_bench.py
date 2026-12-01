"""Evaluate Fovea on a public benchmark built by build_bench.py (ScreenSpot-v2 / ScreenSpot-Pro).

No tuning on the benchmark: the stage-1 mix (beta for the element head) and the zoom weights come from
the model's own validation selection in an eval_zoom.py result (--sel). The app-memory prior is off
(benchmark apps are unseen). Metric: click point inside the target box (standard ScreenSpot accuracy).
Breakdown by group (e.g. desktop/web/mobile or the Pro category) x ui type (text/icon).
"""

from __future__ import annotations

import argparse
import json
import random
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_m0 import hit, size_bucket  # noqa: E402
from eval_zoom import H8, W8, crop_inputs, resample_full_to_crop, run_models  # noqa: E402
from kftrain.data import MAX_OCR, POS_WORDS, Q_LEN, M0Dataset, collate  # noqa: E402
from kftrain.model import build_model, load_compatible, logits_to_point  # noqa: E402
from kftrain.text import N_MATCH, InstructionMatcher, encode, normalize, trigrams  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sel", default="", help="eval_zoom.py result whose val-selected beta / zoom weights are used")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--icons", default="")
    ap.add_argument("--icon-topk", type=int, default=0, help="k most confident icon names per image (0: conf >= 0.2)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample", type=int, default=0, help="random subset of this many images (fixed seed, for quick checks)")
    ap.add_argument("--dump", default="", help="write per-query clicks (canvas px) as jsonl")
    a = ap.parse_args()
    dev = "cuda"
    beta, w_pos, w_other = 1.0, None, 2.0  # E2's val selection (fallback)
    if a.sel and Path(a.sel).exists():
        s = json.loads(Path(a.sel).read_text(encoding="utf-8"))["selected"]
        beta, w_pos, w_other = s["combo"][1], s["w_pos"], s["w_other"]
    print(f"beta={beta} w_pos={w_pos} w_other={w_other}", flush=True)
    models = []
    for path in a.ckpt.split(","):
        ck = torch.load(path, map_location=dev)
        mdl = build_model(ck.get("size") or ck.get("args", {}).get("size", "s")).to(dev).eval()
        load_compatible(mdl, ck["model"])
        models.append(mdl)
    data_root = Path(a.data).parent
    ds = M0Dataset(a.data, ("test_ood",), train=False, holdout="none", prior_path=None, icon_path=a.icons or None,
                    icon_topk=a.icon_topk)
    st = defaultdict(lambda: [0, 0, 0])  # key -> stage1 hits, zoom hits, n
    n_img = min(len(ds), a.limit) if a.limit else len(ds)
    idx = list(range(n_img))
    if a.sample and a.sample < n_img:
        idx = sorted(random.Random(0).sample(idx, a.sample))
    dump = open(a.dump, "w", encoding="utf-8") if a.dump else None
    for k in idx:
        b = collate([ds[k]])
        m = ds.metas[b["meta_idx"][0]]
        args = [b[x].to(dev) for x in ("ocr_ids", "ocr_box", "ocr_valid", "q_ids", "img_index", "q_match")] + [None]
        lp, le = run_models(models, a.tta, b["img"].to(dev), args)
        full = (lp + beta * le).view(-1, H8, W8)
        pts = logits_to_point(full).cpu().numpy()
        zoomable = min(1.0, 2 * m["scale"]) > 1.15 * m["scale"]
        for j, q in enumerate(m["queries"]):
            p1 = pts[j]
            h1 = hit(*p1.tolist(), q["bbox"])
            w = w_pos if POS_WORDS.search(q["instr"]) else w_other
            h2, p2 = h1, p1.tolist()
            if zoomable and w is not None:
                img, ids, box, valid, texts, mp = crop_inputs(m, p1, data_root)
                norm = [normalize(t) for t in texts]
                tri = [trigrams(t) if t else set() for t in norm]
                qm = np.zeros((1, MAX_OCR, N_MATCH), dtype=np.float32)
                if texts:
                    qm[0, : len(texts)] = InstructionMatcher(q["instr"]).features(norm, tri)
                cargs = [torch.from_numpy(ids)[None].to(dev), torch.from_numpy(box)[None].to(dev),
                         torch.from_numpy(valid)[None].to(dev), torch.from_numpy(encode(q["instr"], Q_LEN))[None].to(dev),
                         torch.zeros(1, dtype=torch.long, device=dev), torch.from_numpy(qm).to(dev), None]
                clp, _ = run_models(models, a.tta, img[None].to(dev), cargs)
                fl = torch.log_softmax(full[j].flatten(), 0).view(H8, W8).cpu().numpy()
                fr = resample_full_to_crop(fl, mp)
                s, x0, y0, fx, fy = mp
                cp = logits_to_point(torch.from_numpy(clp.view(H8, W8).cpu().numpy() + w * fr)[None])[0].numpy()
                p2 = [float((cp[0] / fx + x0) * s), float((cp[1] / fy + y0) * s)]
                h2 = hit(*p2, q["bbox"])
            if dump:
                dump.write(json.dumps({"png": m.get("png"), "scale": m["scale"], "group": m.get("group"),
                                       "platform": m["platform"], "instr": q["instr"], "kind": q["kind"],
                                       "bbox": q["bbox"], "p1": [float(v) for v in p1], "p2": p2,
                                       "hit1": bool(h1), "hit2": bool(h2)}, ensure_ascii=False) + "\n")
            g = m.get("group", m["platform"])
            for key in ("all", f"group:{g}", f"type:{q['kind']}", f"group:{g}|type:{q['kind']}",
                        f"size:{size_bucket(q['bbox'], m['scale'])}"):
                st[key][0] += h1
                st[key][1] += h2
                st[key][2] += 1
        if (k + 1) % 50 == 0:
            print(f"{k + 1}/{n_img} images | zoom acc so far {st['all'][1] / max(st['all'][2], 1) * 100:.1f}", flush=True)
    if dump:
        dump.close()
    out = {"ckpt": a.ckpt, "tta": a.tta, "icons": bool(a.icons), "beta": beta, "w_pos": w_pos, "w_other": w_other,
           "results": {k: {"stage1": round(v[0] / v[2], 4), "zoom": round(v[1] / v[2], 4), "n": v[2]}
                       for k, v in sorted(st.items())}}
    Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    for k, v in out["results"].items():
        print(f"{k:40s} stage1 {v['stage1'] * 100:5.1f}  zoom {v['zoom'] * 100:5.1f}  n={v['n']}")


if __name__ == "__main__":
    code = 0
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    os._exit(code)
