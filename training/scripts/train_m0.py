"""M0 training: tiny grounding model on the GroundCUA subset. Resumable (runs/<name>/last.pt)."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")  # memory-efficient attention on RDNA3
import time
from pathlib import Path

import torch
import torch.nn.functional as Fn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kftrain.data import M0Dataset, click_target, collate  # noqa: E402
from kftrain.model import PRESETS, build_model, count_params, load_compatible, logits_to_point, set_checkpointing  # noqa: E402


def inside(pt, box):
    return (pt[:, 0] >= box[:, 0]) & (pt[:, 0] <= box[:, 2]) & (pt[:, 1] >= box[:, 1]) & (pt[:, 1] <= box[:, 3])


@torch.no_grad()
def quick_eval(model, loader, dev, amp, max_batches=40):
    model.eval()
    hit = tot = 0
    for k, b in enumerate(loader):
        if k >= max_batches:
            break
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits, _ = model(b["img"].to(dev), b["ocr_ids"].to(dev), b["ocr_box"].to(dev), b["ocr_valid"].to(dev),
                              b["q_ids"].to(dev), b["img_index"].to(dev), b["q_match"].to(dev),
                              b["q_prior"].to(dev) if "q_prior" in b else None)
        pt = logits_to_point(logits.float())
        hit += inside(pt, b["q_box"].to(dev)).sum().item()
        tot += len(pt)
    model.train()
    return hit / max(tot, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/m0")
    ap.add_argument("--run", default="runs/m0b")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--q-per-img", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--elem-weight", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--size", default="s", choices=sorted(PRESETS))
    ap.add_argument("--prior", action="store_true", help="feed the app-memory prior (<data>/prior.pkl)")
    ap.add_argument("--label-q", type=int, default=0, help="queries per image built from element labels")
    ap.add_argument("--zoom-p", type=float, default=0.0, help="share of training views that are 1-2x zoomed crops")
    ap.add_argument("--prior-drop", type=float, default=0.3)
    ap.add_argument("--synth-p", type=float, default=0.0, help="share of views with pasted named icons (synth.py)")
    ap.add_argument("--synth-q", type=int, default=6, help="synthetic icon queries per such view")
    ap.add_argument("--ckpt", action="store_true", help="activation checkpointing (bigger presets fit in 16 GB VRAM)")
    ap.add_argument("--hard-w", type=float, default=0.0, help="oversample icon/functional/small instructions (weight 1+w each)")
    ap.add_argument("--para-p", type=float, default=0.0, help="share of literal win/web/label queries wrapped in a sentence")
    ap.add_argument("--lure-w", type=float, default=0.0, help="label sampling: extra weight for labels with a look-alike text on screen")
    ap.add_argument("--icons", default="", help="icon tokens (name_icons.py), e.g. data/m2/icon_tokens.pkl")
    ap.add_argument("--icon-conf", type=float, default=0.2)
    ap.add_argument("--icon-topk", type=int, default=0, help="k most confident icon names per image (overrides --icon-conf)")
    ap.add_argument("--extra-icons", default="icon_tokens.pkl", help="icon token file name inside each --extra dir")
    ap.add_argument("--extra", default="", help="extra train sets 'dir:share,dir:share' (share of samples, rest = --data)")
    ap.add_argument("--init", default="", help="start from these weights (same size), e.g. a previous best.pt")
    a = ap.parse_args()
    _ov = Path("tools/step_overrides.json")  # lets a running pipeline shorten later steps
    if _ov.exists():
        _k = str(Path(a.run)).replace("\\", "/")
        _s = json.loads(_ov.read_text(encoding="utf-8")).get(_k)
        if _s:
            print(f"steps override {a.steps} -> {_s}", flush=True)
            a.steps = int(_s)

    dev = "cuda"
    amp = not a.no_amp
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)

    # model selection uses a validation slice of the *training* images; test_id/test_ood stay untouched
    prior = str(Path(a.data) / "prior.pkl") if a.prior else None
    train_ds = M0Dataset(a.data, ("train",), train=True, q_per_img=a.q_per_img, holdout="exclude", label_q=a.label_q,
                         prior_path=prior, icon_path=a.icons or None, icon_conf=a.icon_conf, icon_topk=a.icon_topk)
    train_ds.zoom_p = a.zoom_p
    train_ds.prior_drop = a.prior_drop
    train_ds.synth_p = a.synth_p
    train_ds.hard_w = a.hard_w
    train_ds.synth_q = a.synth_q
    train_ds.para_p = a.para_p
    train_ds.lure_w = a.lure_w
    val_ds = M0Dataset(a.data, ("train",), train=False, holdout="only", prior_path=prior, icon_path=a.icons or None,
                       icon_conf=a.icon_conf, icon_topk=a.icon_topk)
    sampler = None
    if a.extra:  # mix in more train sets (e.g. OS-Atlas Windows/Web) by share of samples
        from torch.utils.data import ConcatDataset, WeightedRandomSampler
        sets, shares = [train_ds], []
        for spec in a.extra.split(","):
            d, sh = spec.rsplit(":", 1)
            icon_p = Path(d) / a.extra_icons
            ds = M0Dataset(d, ("train",), train=True, q_per_img=a.q_per_img, holdout="exclude", label_q=0,
                           prior_path=None, icon_path=str(icon_p) if (a.icons and icon_p.exists()) else None, icon_conf=a.icon_conf,
                           icon_topk=a.icon_topk)
            ds.zoom_p, ds.prior_drop, ds.synth_p, ds.hard_w, ds.synth_q = a.zoom_p, a.prior_drop, 0.0, a.hard_w, a.synth_q
            ds.para_p = a.para_p
            ds.lure_w = a.lure_w
            sets.append(ds)
            shares.append(float(sh))
            print(f"extra set {d}: {len(ds)} images, share {sh}", flush=True)
        shares = [1.0 - sum(shares)] + shares
        w = torch.cat([torch.full((len(ds),), sh / max(1, len(ds)), dtype=torch.double) for ds, sh in zip(sets, shares)])
        train_ds = ConcatDataset(sets)
        sampler = WeightedRandomSampler(w, num_samples=len(train_ds), replacement=True)
    train_dl = DataLoader(train_ds, a.batch, shuffle=sampler is None, sampler=sampler, num_workers=a.workers, collate_fn=collate,
                          drop_last=True, persistent_workers=False, pin_memory=False)
    val_dl = DataLoader(val_ds, 4, shuffle=False, num_workers=0, collate_fn=collate)  # every worker re-imports torch+ROCm (~3 GB RAM)

    model = build_model(a.size).to(dev)
    if a.init:
        notes = load_compatible(model, torch.load(a.init, map_location=dev)["model"])
        print("init:", notes, flush=True)
        print(f"initialised from {a.init}", flush=True)
    if a.ckpt:
        print(f"checkpointing {set_checkpointing(model)} modules", flush=True)
    print(f"params: {count_params(model) / 1e6:.2f} M | train images {len(train_ds)} | val images {len(val_ds)}", flush=True)
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.98))

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        return a.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - a.warmup) / max(1, a.steps - a.warmup))))

    step, best = 0, 0.0
    ckpt = run / "last.pt"
    if ckpt.exists():
        s = torch.load(ckpt, map_location=dev)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        step, best = s["step"], s.get("best", 0.0)
        print(f"resumed from step {step}", flush=True)

    log = open(run / "log.jsonl", "a", encoding="utf-8")
    model.train()
    t0, seen = time.time(), 0
    while step < a.steps:
        for b in train_dl:
            if step >= a.steps:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            img = b["img"].to(dev, non_blocking=True)
            q_box = b["q_box"].to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits, elem = model(img, b["ocr_ids"].to(dev), b["ocr_box"].to(dev), b["ocr_valid"].to(dev),
                                     b["q_ids"].to(dev), b["img_index"].to(dev), b["q_match"].to(dev),
                              b["q_prior"].to(dev) if "q_prior" in b else None)
            logits, elem = logits.float(), elem.float()
            target = click_target(q_box)
            l_click = -(target * torch.log_softmax(logits.flatten(1), 1).view_as(logits)).flatten(1).sum(1).mean()
            ew = b["elem_w"].to(dev)
            l_elem = (Fn.binary_cross_entropy_with_logits(elem, b["elem"].to(dev), reduction="none").mean((1, 2)) * ew).sum() \
                / ew.sum().clamp(min=1.0)
            loss = l_click + a.elem_weight * l_elem
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            seen += img.shape[0]

            if step % 50 == 0:
                with torch.no_grad():
                    acc = inside(logits_to_point(logits.detach()), q_box).float().mean().item()
                ips = seen / (time.time() - t0)
                rec = {"step": step, "loss": round(loss.item(), 4), "click": round(l_click.item(), 4),
                       "elem": round(l_elem.item(), 4), "train_acc": round(acc, 4), "lr": lr_at(step),
                       "gnorm": round(gn.item(), 3), "img_per_s": round(ips, 1)}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if (run / "PAUSE").exists():  # graceful pause: save, free the GPU; rerun the same command to resume
                    state = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": best, "args": vars(a)}
                    torch.save(state, run / "last.pt.tmp")
                    Path(run / "last.pt.tmp").replace(ckpt)
                    print(f"paused at step {step}", flush=True)
                    log.close()
                    hard_exit(3)
            if step % a.eval_every == 0 or step == a.steps:
                va = quick_eval(model, val_dl, dev, amp)
                best = max(best, va)
                rec = {"step": step, "val_acc": round(va, 4), "best": round(best, 4)}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                state = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": best, "args": vars(a)}
                torch.save(state, run / "last.pt.tmp")
                Path(run / "last.pt.tmp").replace(ckpt)
                if va >= best:
                    torch.save({"model": model.state_dict(), "step": step, "val": va, "size": a.size}, run / "best.pt")
    print("training done", flush=True)
    log.close()
    hard_exit(0)  # before main() returns: tearing down the DataLoader joins its workers, which hangs on Windows


def hard_exit(code: int) -> None:
    """Exit without interpreter/DataLoader/HIP teardown, which can hang on Windows + ROCm.
    Checkpoints and logs are written explicitly before this is called."""
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == "nt":
        import ctypes

        k32 = ctypes.windll.kernel32
        k32.TerminateProcess(k32.GetCurrentProcess(), code)
    os._exit(code)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        hard_exit(1)
