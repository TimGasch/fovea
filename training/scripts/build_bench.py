"""Turn a downloaded benchmark (tools/download_bench.py) into a Fovea manifest, so the normal pipeline
(ocr_cache.py -> prep_from_cache.py --blob -> name_icons.py -> eval_bench.py) runs on it unchanged.

All rows get split "test_ood" (never trained on). Boxes are converted to x1,y1,x2,y2 original pixels.
  screenspot_v2  -> data/bench/ss_v2/manifest.jsonl   group = desktop / web / mobile
  screenspot_pro -> data/bench/ss_pro/manifest.jsonl  group = Pro category (Dev, Creative, CAD, ...)
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("data/bench")


def hid(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def write(name, rows):
    out = ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "manifest.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(rows), "images,", sum(len(r["queries"]) for r in rows), "queries |",
          dict(Counter(r["group"] for r in rows)), flush=True)


def v2():
    src = ROOT / "screenspot_v2"
    img_dir = next(p for p in (src / "screenspotv2_image").rglob("*") if p.is_dir() and any(p.glob("*.png"))) \
        if (src / "screenspotv2_image").exists() else None
    if img_dir is None:
        print("screenspot_v2 images missing", flush=True)
        return
    by_img = defaultdict(list)
    for group in ("desktop", "web", "mobile"):
        for e in json.loads((src / f"screenspot_{group}_v2.json").read_text(encoding="utf-8")):
            x, y, w, h = e["bbox"]
            by_img[(group, e["img_filename"], e["data_source"])].append(
                {"instr": e["instruction"], "bbox": [x, y, x + w, y + h], "kind": e["data_type"], "text": ""})
    rows = []
    for (group, fn, source), qs in by_img.items():
        png = img_dir / fn
        if not png.exists():
            continue
        rows.append({"id": hid("ssv2/" + fn), "platform": source, "group": group, "split": "test_ood",
                     "png": png.relative_to(ROOT).as_posix(), "ann": "none.json", "queries": qs})
    write("ss_v2", rows)


def pro():
    src = ROOT / "screenspot_pro"
    if not (src / "annotations").exists():
        print("screenspot_pro annotations missing", flush=True)
        return
    by_img = defaultdict(list)
    for f in sorted((src / "annotations").glob("*.json")):
        for e in json.loads(f.read_text(encoding="utf-8")):
            by_img[(e["img_filename"], e.get("group", "?"), e.get("application", f.stem))].append(
                {"instr": e["instruction"], "bbox": [float(v) for v in e["bbox"]], "kind": e.get("ui_type", "?"), "text": ""})
    rows = []
    for (fn, group, app), qs in by_img.items():
        png = src / "images" / fn
        if not png.exists():
            continue
        rows.append({"id": hid("sspro/" + fn), "platform": app, "group": group, "split": "test_ood",
                     "png": png.relative_to(ROOT).as_posix(), "ann": "none.json", "queries": qs})
    write("ss_pro", rows)


if __name__ == "__main__":
    which = sys.argv[1:] or ["v2", "pro"]
    for w in which:
        {"v2": v2, "pro": pro}[w]()
