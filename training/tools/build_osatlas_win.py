"""OS-Atlas Windows (desktop_domain/windows_splited.json + fetched images) -> Fovea manifests.

  train set : data/fovea/osatlas/win/manifest.jsonl          (png relative to data/fovea/osatlas)
  bench set : data/fovea/bench/win_known/manifest.jsonl     (held-out screenshots, png copied to bench/win_known/img)

Instructions in OS-Atlas desktop data are accessibility names ("Settings and more", "Start", "Minimize").
Training wraps half of them in short command templates so the model sees both styles. Junk names
(class names, automation ids, very long strings) and giant boxes are dropped.
"""

import hashlib
import json
import random
import re
import shutil
import sys
from pathlib import Path

from PIL import Image

ROOT = Path("data/fovea/osatlas")
BENCH = Path("data/fovea/bench/win_known")
JUNK = re.compile(r"^(Class|AutomationID|ClassName|Name|ControlType)\s*:|^[A-Z]?\d+:\s*\d+%$|^https?://", re.I)
TEMPLATES = ["Click {n}", "Click on {n}", "Click the {n} button", "Open {n}", "Select {n}", "Press {n}", "Go to {n}", "{n}"]


def good(e, W, H):
    t = (e.get("instruction") or "").strip()
    if not t or len(t) > 100 or JUNK.search(t):
        return None
    x0, y0, x1, y1 = e["bbox"]
    if x1 <= x0 or y1 <= y0 or (x1 - x0) * (y1 - y0) > 0.5:
        return None
    return t, [x0 * W, y0 * H, x1 * W, y1 * H]


def main():
    only_existing = "--all" not in sys.argv
    ann = json.load(open(ROOT / "desktop_domain/windows_splited.json", encoding="utf-8"))
    hold = set((ROOT / "hold_names.txt").read_text(encoding="utf-8").split("\n"))
    rng = random.Random(0)
    (ROOT / "win").mkdir(exist_ok=True)
    (BENCH / "img").mkdir(parents=True, exist_ok=True)
    n_tr = n_q = n_b = 0
    with open(ROOT / "win/manifest.jsonl", "w", encoding="utf-8") as ft, open(BENCH / "manifest.jsonl", "w", encoding="utf-8") as fb:
        merged = {}  # the same screenshot appears in several entries, each with a slice of its elements
        for e in ann:
            merged.setdefault(e["img_filename"], []).extend(e["elements"])
        for fn, elements in merged.items():
            e = {"elements": elements}
            src = ROOT / "win_images" / fn
            if only_existing and not src.exists():
                continue
            try:
                W, H = Image.open(src).size
            except OSError:
                continue
            els, seen = [], set()
            for x in e["elements"]:
                g = good(x, W, H)
                if g and g[0] not in seen:  # duplicate names are ambiguous targets
                    seen.add(g[0])
                    els.append(g)
            if len(els) < 2:
                continue
            if fn in hold:
                shutil.copyfile(src, BENCH / "img" / fn)
                qs = [{"instr": f"Click {t}" if rng.random() < 0.5 else t, "bbox": b, "kind": "win", "text": ""}
                      for t, b in rng.sample(els, min(8, len(els)))]
                fb.write(json.dumps({"id": hashlib.sha1(("wk/" + fn).encode()).hexdigest(), "platform": "windows", "group": "win_known",
                                     "split": "test_ood", "png": f"win_known/img/{fn}", "ann": "none.json", "queries": qs},
                                    ensure_ascii=False) + "\n")
                n_b += 1
                continue
            qs = [{"instr": (rng.choice(TEMPLATES).format(n=t) if rng.random() < 0.5 else t), "bbox": b, "kind": "win", "text": t}
                  for t, b in els[:48]]
            ft.write(json.dumps({"id": hashlib.sha1(("win/" + fn).encode()).hexdigest(), "platform": "windows", "group": "win",
                                 "split": "train", "png": f"win_images/{fn}", "ann": "none.json", "queries": qs},
                                ensure_ascii=False) + "\n")
            n_tr += 1
            n_q += len(qs)
    print(f"train {n_tr} images / {n_q} queries | bench {n_b} images", flush=True)


if __name__ == "__main__":
    main()
