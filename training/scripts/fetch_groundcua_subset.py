"""Download a small, reproducible subset of GroundCUA (MIT) for M0.

Selection:
  * a few platforms are held out completely (out-of-distribution test),
  * the rest contribute N train and M in-distribution test screenshots each.

Writes data/m0/manifest.jsonl with one line per screenshot:
  {"id", "platform", "split", "png", "ann", "queries": [{"instr", "bbox", "kind", "text"}]}
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "https://huggingface.co/datasets/ServiceNow/GroundCUA/resolve/main"
INSTR_FILES = {
    "direct_text_instructions.json": "text",
    "direct_icon_instructions.json": "icon",
    "direct_general_templates_instructions.json": "general",
    "direct_description_instructions.json": "description",
    "direct_miscellaneous_instructions.json": "misc",
    "functional_instructions.json": "functional",
}
HELD_OUT = ["Brackets", "Kodi", "Krita", "Gnumeric", "Signal"]


def load_queries(instr_dir: Path) -> dict[str, dict]:
    per_image: dict[str, dict] = {}
    for fname, kind in INSTR_FILES.items():
        for e in json.loads((instr_dir / fname).read_text(encoding="utf-8")):
            if "bbox" not in e or not e.get("instruction"):
                continue
            img = per_image.setdefault(e["id"], {"platform": e["platform"], "queries": []})
            img["queries"].append(
                {"instr": e["instruction"], "bbox": e["bbox"], "kind": kind, "text": e.get("text") or ""}
            )
    return per_image


def fetch(url: str, dst: Path, tries: int = 6) -> None:
    """Download with exponential backoff (the Hub rate-limits bursts of anonymous requests)."""
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                f.write(r.read())
            tmp.replace(dst)
            return
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(min(60, 2 ** attempt * 2))


def local_name(platform: str) -> str:
    """Platform names like 'Code::Blocks' are not valid Windows directory names."""
    return re.sub(r'[<>:"/\\|?*]', "_", platform)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instr-dir", default="data/raw/groundcua/groundcua_data")
    ap.add_argument("--out", default="data/m0")
    ap.add_argument("--train-per-platform", type=int, default=50)
    ap.add_argument("--test-per-platform", type=int, default=5)
    ap.add_argument("--ood-per-platform", type=int, default=40)
    ap.add_argument("--extra-train", type=int, default=0, help="additional train images per platform")
    ap.add_argument("--skip-ann", action="store_true",
                    help="do not download per-image element JSONs (halves requests; prep falls back to query boxes)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    out = Path(a.out)
    per_image = load_queries(Path(a.instr_dir))
    by_platform: dict[str, list[str]] = defaultdict(list)
    for img_id, v in per_image.items():
        by_platform[v["platform"]].append(img_id)

    rng = random.Random(a.seed)
    rows = []
    for platform in sorted(by_platform):
        ids = sorted(by_platform[platform])
        rng.shuffle(ids)
        if platform in HELD_OUT:
            picks = [(i, "test_ood") for i in ids[: a.ood_per_platform]]
        else:
            n, m = a.train_per_platform, a.test_per_platform
            # extra training images come *after* the test slice, so test_id stays identical
            picks = ([(i, "train") for i in ids[:n]] + [(i, "test_id") for i in ids[n : n + m]]
                     + [(i, "train") for i in ids[n + m : n + m + a.extra_train]])
        for rank, (img_id, split) in enumerate(picks):
            q = urllib.parse.quote(platform)
            rows.append(
                {
                    "id": img_id,
                    "platform": platform,
                    "split": split,
                    "png": f"raw/groundcua/images/{local_name(platform)}/{img_id}.png",
                    "ann": f"raw/groundcua/data/{local_name(platform)}/{img_id}.json",
                    "_png_url": f"{REPO}/images/{q}/{img_id}.png",
                    "_ann_url": f"{REPO}/data/{q}/{img_id}.json",
                    "queries": per_image[img_id]["queries"],
                    "_rank": rank,
                }
            )

    root = out.parent
    out.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: (r["_rank"], r["platform"]))  # round-robin over platforms: partial downloads stay balanced
    with open(out / "manifest_planned.jsonl", "w", encoding="utf-8") as f:  # lets OCR start while downloading
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")
    jobs = [j for r in rows for j in ((r["_png_url"], root / r["png"]), (r["_ann_url"], root / r["ann"]))
            if not (a.skip_ann and j[0] == r["_ann_url"])]
    failed = []

    def run(job):
        try:
            fetch(*job)
        except Exception as exc:  # keep going, report at the end
            failed.append((job[0], repr(exc)))

    with ThreadPoolExecutor(a.workers) as ex:
        for k, _ in enumerate(ex.map(run, jobs), 1):
            if k % 500 == 0:
                print(f"{k}/{len(jobs)} files", flush=True)

    bad = {u for u, _ in failed}
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "manifest.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            if r["_png_url"] in bad or (r["_ann_url"] in bad and not a.skip_ann):
                continue
            f.write(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")

    counts = defaultdict(int)
    for r in rows:
        counts[r["split"]] += 1
    print("images per split:", dict(counts), "| failed downloads:", len(failed))
    for u, e in failed[:10]:
        print("  FAILED", u, e)


if __name__ == "__main__":
    main()
