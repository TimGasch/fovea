"""FoveaBench-Real, part B: re-annotate public benchmark screenshots (ScreenSpot-v2 Windows+web, WebClick; Apache-2.0)
with new instructions in the five dev-set styles. Eval only, NEVER training (instructions are Anthropic model output).

    python tools/realbench_bench.py select            # pick ~60 images -> data/fovea/realbench/bench_src/bNNN.png,
                                                      #   bNNN_cand.json (numbered candidate boxes), bNNN_check.png
    (agents write data/fovea/realbench/bench_work/bNNN.json = [{"cand": 12, "style": "literal", "instr": "..."}, ...])
    python tools/realbench_bench.py merge             # validate + write data/fovea/realbench/bench_queries.jsonl

Candidate boxes = OCR lines + icon detections + the benchmark's own target boxes, in ORIGINAL pixels, so the
annotator only chooses an element and never guesses coordinates.
"""
from __future__ import annotations

import json
import os
import pickle
import random
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

os.environ.setdefault("FOVEA_MAX_OCR", "512")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from kftrain.data import load_meta  # noqa: E402

R = Path("data/fovea/realbench")
SRC, WORK = R / "bench_src", R / "bench_work"
SETS = {"ss_v2": Path("data/bench/ss_v2_full"), "webclick": Path("data/fovea/bench/webclick_full")}
STYLES = {"literal", "icon", "guided", "functional", "positional"}


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0


def candidates(m, icons):
    s = m["scale"]
    out = []

    def add(box, kind, text):
        b = [round(v / s, 1) for v in box]
        if b[2] - b[0] < 3 or b[3] - b[1] < 3 or any(iou(b, c["box"]) > 0.7 for c in out):
            return
        out.append({"id": len(out), "kind": kind, "text": text, "box": b})
    for q in m["queries"]:
        add(q["bbox"], "target", "")
    for box, t, _ in m["ocr"]:
        add(box, "text", t)
    for box, _name, _c in icons.get(m["id"], []):
        add(box, "icon", "")
    return out


def check_image(png, cands, out):
    im = Image.open(png).convert("RGB")
    f = 1600 / im.width if im.width < 1600 else 1.0
    if f != 1.0:
        im = im.resize((round(im.width * f), round(im.height * f)), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("arial.ttf", round(15 * max(1.0, im.width / 1600)))
    except OSError:
        font = ImageFont.load_default()
    col = {"text": (0, 90, 255), "icon": (230, 0, 120), "target": (0, 160, 60), "uia": (0, 160, 60)}
    for c in cands:
        b = [v * f for v in c["box"]]
        d.rectangle(b, outline=col[c["kind"]], width=2)
        lab = str(c["id"])
        tw = d.textlength(lab, font=font)
        fh = font.size + 2
        d.rectangle([b[0], b[1] - fh, b[0] + tw + 4, b[1]], fill=col[c["kind"]])
        d.text((b[0] + 2, b[1] - fh), lab, fill=(255, 255, 255), font=font)
    im.save(out)


def select():
    SRC.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(20261201)
    picks = []
    ss = load_meta(SETS["ss_v2"], lazy=False)
    win = [m for m in ss if m["group"] == "desktop" and m["platform"] == "windows"]
    web = [m for m in ss if m["group"] == "web"]
    picks += [("ss_v2", m) for m in rnd.sample(win, 25)] + [("ss_v2", m) for m in rnd.sample(web, 15)]
    wc = load_meta(SETS["webclick"], lazy=False)
    for g, n in (("agentbrowse", 7), ("calendars", 6), ("humanbrowse", 7)):
        picks += [("webclick", m) for m in rnd.sample([m for m in wc if m["group"] == g], n)]
    index = []
    for k, (name, m) in enumerate(picks, 1):
        sid = f"b{k:03d}"
        root = SETS[name]
        icons = pickle.load(open(root / "icon_tokens_v2.pkl", "rb")) if not hasattr(select, name) else getattr(select, name)
        setattr(select, name, icons)
        png = root.parent / m["png"]
        shutil.copy2(png, SRC / f"{sid}.png")
        cands = candidates(m, icons)
        (SRC / f"{sid}_cand.json").write_text(json.dumps(
            {"shot": sid, "source": name, "source_id": m["id"], "group": m["group"], "platform": m["platform"],
             "size": m["orig_wh"], "candidates": cands}, ensure_ascii=False, indent=0), encoding="utf-8")
        check_image(png, cands, SRC / f"{sid}_check.png")
        index.append({"shot": sid, "source": name, "group": m["group"], "platform": m["platform"], "n_cand": len(cands)})
    (SRC / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    print(len(index), "images ->", SRC)


def merge():
    rows, bad = [], []
    for p in sorted(WORK.glob("b[0-9][0-9][0-9].json")):
        sid = p.stem
        cand = json.loads((SRC / f"{sid}_cand.json").read_text(encoding="utf-8"))
        by = {c["id"]: c for c in cand["candidates"]}
        try:
            qs = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            bad.append(f"{sid}: invalid JSON ({e})")
            continue
        for q in qs:
            c = by.get(q.get("cand"))
            if c is None or q.get("style") not in STYLES or not str(q.get("instr", "")).strip():
                bad.append(f"{sid}: {q}")
                continue
            rows.append({"shot": sid, "png": f"bench_src/{sid}.png", "source": cand["source"], "source_id": cand["source_id"],
                         "group": cand["group"], "platform": cand["platform"], "cand": c["id"], "cand_kind": c["kind"],
                         "cand_text": c["text"], "bbox": c["box"], "style": q["style"], "instr": q["instr"].strip()})
    with open(R / "bench_queries.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "queries from", len({r["shot"] for r in rows}), "images;", len(bad), "rejected")
    for b in bad[:30]:
        print("  rejected:", b)


OWN_SRC, OWN_WORK = R / "own_src", R / "own_work"
PRIVATE = {"0004", "0008", "0009", "0011", "0012"}  # owner's name / e-mail / account visible: never publish these


def own():
    """Part A (owner's own 1440p shots in raw/): candidates = UIA elements + full-res OCR lines -> own_src/aNNNN_*."""
    import subprocess
    tmp = R / "own_ocr"
    tmp.mkdir(exist_ok=True)
    OWN_SRC.mkdir(exist_ok=True)
    OWN_WORK.mkdir(exist_ok=True)
    shots = sorted(p.stem for p in (R / "raw").glob("[0-9][0-9][0-9][0-9].png"))
    with open(tmp / "manifest.jsonl", "w", encoding="utf-8") as f:
        for s in shots:
            f.write(json.dumps({"id": f"own{s}", "png": f"raw/{s}.png"}) + "\n")
    subprocess.run([sys.executable, "-u", "training/scripts/ocr_cache.py", "--data", str(tmp),
                    "--cache", str(tmp / "ocr_cache.jsonl"), "--seed-meta", "none", "--dml", "--workers", "1"], check=True)
    ocr = {}
    for line in open(tmp / "ocr_cache.jsonl", encoding="utf-8"):
        e = json.loads(line)
        ocr[e["id"]] = e["ocr"]
    for s in shots:
        meta = json.loads((R / "raw" / f"{s}_uia.json").read_text(encoding="utf-8"))
        cands = []

        def add(b, kind, text):
            b = [round(float(v), 1) for v in b]
            if b[2] - b[0] < 3 or b[3] - b[1] < 3 or b[2] - b[0] > 0.9 * meta["size"][0]:
                return
            if any(iou(b, c["box"]) > 0.7 for c in cands):
                return
            cands.append({"id": len(cands), "kind": kind, "text": text, "box": b})
        for e in meta["elements"]:
            add(e["box"], "uia", f"{e['type']}: {e['name']}"[:80])
        for box, t, _ in ocr.get(f"own{s}", []):
            add(box, "text", t)
        sid = f"a{s}"
        shutil.copy2(R / "raw" / f"{s}.png", OWN_SRC / f"{sid}.png")
        (OWN_SRC / f"{sid}_cand.json").write_text(json.dumps(
            {"shot": sid, "window": meta["window"], "size": meta["size"], "private": s in PRIVATE, "candidates": cands},
            ensure_ascii=False, indent=0), encoding="utf-8")
        check_image(R / "raw" / f"{s}.png", cands, OWN_SRC / f"{sid}_check.png")
        print(sid, len(cands), "candidates |", meta["window"][:50])


def own_merge():
    rows, bad = [], []
    for p in sorted(OWN_WORK.glob("a[0-9][0-9][0-9][0-9].json")):
        sid = p.stem
        cand = json.loads((OWN_SRC / f"{sid}_cand.json").read_text(encoding="utf-8"))
        by = {c["id"]: c for c in cand["candidates"]}
        for q in json.loads(p.read_text(encoding="utf-8")):
            c = by.get(q.get("cand"))
            if c is None or q.get("style") not in STYLES or not str(q.get("instr", "")).strip():
                bad.append(f"{sid}: {q}")
                continue
            rows.append({"shot": sid[1:], "group": "rb_web" if "brave" in cand["window"].lower() else "rb_win",
                         "private": cand["private"], "cand": c["id"], "cand_kind": c["kind"], "cand_text": c["text"],
                         "bbox": c["box"], "style": q["style"], "instr": q["instr"].strip()})
    with open(R / "raw_queries.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "queries from", len({r["shot"] for r in rows}), "own images;", len(bad), "rejected")
    for b in bad[:30]:
        print("  rejected:", b)


if __name__ == "__main__":
    {"select": select, "merge": merge, "own": own, "own_merge": own_merge}[sys.argv[1]]()
