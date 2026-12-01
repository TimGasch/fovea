"""Train the icon namer (kftrain/namer.py) on icon crops (extract_icon_crops.py) + icon-font renders.

--fold 0|1 trains on the platforms of that fold only (it later names the *other* fold's training
images, so Fovea sees realistic, imperfect names during training); --fold all trains on every
training platform (used for the test images). Evaluation: top-1/top-5 name retrieval on test_ood crops
against the vocabulary the model was trained with (eval only, never trained on).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")  # exhaustive kernel search took >10 min for new conv shapes

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kftrain.namer import Namer, norm_label, render_font_icon  # noqa: E402
from kftrain.synth import IconBank  # noqa: E402


def augment(x: torch.Tensor) -> torch.Tensor:
    """x (B,40,40,3) uint8 on device -> (B,3,40,40) with colour inversion / jitter / small shifts."""
    x = x.permute(0, 3, 1, 2).float()
    inv = torch.rand(x.shape[0], 1, 1, 1, device=x.device) < 0.2
    x = torch.where(inv, 255 - x, x)
    x = x * (0.8 + 0.4 * torch.rand(x.shape[0], 1, 1, 1, device=x.device)) + 30 * (torch.rand(x.shape[0], 3, 1, 1, device=x.device) - 0.5)
    sh = random.randint(-2, 2), random.randint(-2, 2)
    x = torch.roll(x, sh, (2, 3))
    return x.clamp(0, 255)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default="data/icons_crops")
    ap.add_argument("--fold", default="all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--synth", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()
    _ov = Path("tools/step_overrides.json")  # lets a running pipeline shorten later steps
    if _ov.exists():
        _k = str(Path(a.out)).replace("\\", "/")
        _s = json.loads(_ov.read_text(encoding="utf-8")).get(_k)
        if _s:
            print(f"steps override {a.steps} -> {_s}", flush=True)
            a.steps = int(_s)
    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    crops = np.load(Path(a.crops) / "crops.npy", mmap_mode="r")
    meta = pickle.load(open(Path(a.crops) / "crops_meta.pkl", "rb"))
    tr = [i for i, r in enumerate(meta) if r["split"] == "train" and (a.fold == "all" or r["fold"] == int(a.fold))]
    te = [i for i, r in enumerate(meta) if r["split"] == "test_ood"]
    labels = [norm_label(r["label"]) for r in meta]
    bank = IconBank("data/icons")
    vocab = sorted({labels[i] for i in tr} | {norm_label(n) for _, items in bank.fonts for _, n in items})
    print(f"train crops {len(tr)} | test_ood crops {len(te)} | vocab {len(vocab)}", flush=True)
    rng = random.Random(0)
    model = Namer().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)

    def lr_at(s):
        return a.lr * min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))

    # whole training crop set in RAM is ~N*4.8 KB; sample batches from the memmap (sorted index reads)
    t0 = time.time()
    for step in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        idx = sorted(rng.sample(tr, a.batch))
        x = torch.from_numpy(np.asarray(crops[idx]))
        names = [labels[i] for i in idx]
        syn = [render_font_icon(bank, rng) for _ in range(a.synth)]
        syn = [s for s in syn if s is not None]
        if syn:
            x = torch.cat([x, torch.from_numpy(np.stack([s[0] for s in syn]))])
            names += [norm_label(s[1]) for s in syn]
        x = augment(x.to(dev))
        uniq = {n: k for k, n in enumerate(dict.fromkeys(names))}
        tgt = torch.tensor([uniq[n] for n in names], device=dev)
        ids = Namer.encode_names(list(uniq)).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            zi = model.embed_img(x)
            zt = model.embed_txt(ids)
        logits = model.logit_scale.exp().clamp(max=100) * zi @ zt.T  # (B, U): image -> its (deduplicated) name
        loss_i = Fn.cross_entropy(logits, tgt)
        # name -> images: multi-positive (all crops with that name)
        pos = (tgt[None, :] == torch.arange(len(uniq), device=dev)[:, None]).float()
        loss_t = -(torch.log_softmax(logits.T, 1) * pos / pos.sum(1, keepdim=True)).sum(1).mean()
        loss = (loss_i + loss_t) / 2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 200 == 0:
            acc = (logits.argmax(1) == tgt).float().mean().item()
            print(json.dumps({"step": step, "loss": round(loss.item(), 3), "batch_acc": round(acc, 3),
                              "img_per_s": round((step + 1) * len(names) / (time.time() - t0))}), flush=True)
    torch.save({"model": model.state_dict(), "vocab": vocab, "fold": a.fold}, out / "namer.pt")

    # eval on unseen apps: retrieval against the vocabulary
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        zv = torch.cat([model.embed_txt(Namer.encode_names(vocab[k: k + 4096]).to(dev)) for k in range(0, len(vocab), 4096)])
        hits1 = hits5 = word = 0
        for k in range(0, len(te), 1024):
            ii = te[k: k + 1024]
            x = torch.from_numpy(np.asarray(crops[ii])).to(dev).permute(0, 3, 1, 2)
            top = (model.embed_img(x) @ zv.T).topk(5, 1).indices.cpu().numpy()
            for j, i in enumerate(ii):
                preds = [vocab[t] for t in top[j]]
                hits1 += preds[0] == labels[i]
                hits5 += labels[i] in preds
                word += bool(set(preds[0].split()) & set(labels[i].split()))
    n = max(len(te), 1)
    res = {"test_ood_top1": hits1 / n, "test_ood_top5": hits5 / n, "test_ood_word_overlap": word / n, "n": len(te)}
    print(json.dumps(res), flush=True)
    (out / "eval.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
