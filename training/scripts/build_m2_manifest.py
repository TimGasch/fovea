"""Manifest for M2: every GroundCUA training screenshot with *all* instruction variants.

* test_id / test_ood rows are copied unchanged from data/m1/manifest.jsonl (same test sets as M1)
* held-out platforms and test images never get training rows
* train rows: queries from all 9 instruction files, every non-empty variant of `all_instructions`
  (description / functional / general / simple / text ...), point-only files (spatial, functional_extra)
  as a small box around the point
* validation slice (id hash % 40 == 0) keeps only the original single instruction per element (as in M1),
  so validation stays comparable to the test protocol
* optionally downloads the missing PNGs / element JSONs (same paths as fetch_groundcua_subset.py)
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fetch_groundcua_subset import HELD_OUT, INSTR_FILES, REPO, fetch, local_name

EXTRA_FILES = {"remaining_instructions.json": "rem", "spatial_data.json": "spatial",
               "functional_instructions_extra.json": "func_extra"}
POINT_HALF = 6.0  # px (original resolution) around point-only targets


def is_val(img_id: str) -> bool:
    return int(img_id[:8], 16) % 40 == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instr-dir", default="data/raw/groundcua/groundcua_data")
    ap.add_argument("--m1", default="data/m1/manifest.jsonl")
    ap.add_argument("--out", default="data/m2")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--no-ann", action="store_true", help="download PNGs only")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    test_rows = [json.loads(l) for l in open(a.m1, encoding="utf-8")]
    test_rows = [r for r in test_rows if r["split"] != "train"]
    test_ids = {r["id"] for r in test_rows}

    per_image: dict[str, dict] = {}
    seen: dict[str, set] = defaultdict(set)
    files = {**INSTR_FILES, **EXTRA_FILES}
    for fname, kind in files.items():
        for e in json.loads((Path(a.instr_dir) / fname).read_text(encoding="utf-8")):
            pid, plat = e["id"], e["platform"]
            if plat in HELD_OUT or pid in test_ids:
                continue
            img = per_image.setdefault(pid, {"platform": plat, "queries": []})
            if "bbox" in e:
                box = e["bbox"]
            elif "cordinate" in e:
                x, y = e["cordinate"]
                box = [x - POINT_HALF, y - POINT_HALF, x + POINT_HALF, y + POINT_HALF]
            else:
                continue
            text = e.get("text") or ""
            variants = []
            if e.get("instruction") and fname in INSTR_FILES:
                variants.append((kind, e["instruction"]))  # the instruction the benchmark uses
            if not is_val(pid):
                if e.get("instruction") and fname not in INSTR_FILES:
                    variants.append((kind, e["instruction"]))
                for vk, v in (e.get("all_instructions") or {}).items():
                    if isinstance(v, str) and v.strip():
                        variants.append((f"{kind}:{vk}", v))
            for k, instr in variants:
                key = instr.strip()
                if key in seen[pid]:
                    continue
                seen[pid].add(key)
                img["queries"].append({"instr": key, "bbox": box, "kind": k, "text": text})

    rows = []
    for pid, v in per_image.items():
        if not v["queries"]:
            continue
        ln = local_name(v["platform"])
        rows.append({"id": pid, "platform": v["platform"], "split": "train",
                     "png": f"raw/groundcua/images/{ln}/{pid}.png", "ann": f"raw/groundcua/data/{ln}/{pid}.json",
                     "queries": v["queries"]})
    rows.sort(key=lambda r: r["id"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    root = out.parent

    if a.download:
        jobs = []
        for r in rows:
            q = urllib.parse.quote(r["platform"])
            jobs.append((f"{REPO}/images/{q}/{r['id']}.png", root / r["png"]))
            if not a.no_ann:
                jobs.append((f"{REPO}/data/{q}/{r['id']}.json", root / r["ann"]))
        jobs = [j for j in jobs if not j[1].exists()]
        jobs.sort(key=lambda j: (not j[0].endswith(".png"), j[0]))  # PNGs first
        print(f"{len(jobs)} files to download", flush=True)
        failed = []

        def run(job):
            try:
                fetch(*job)
            except Exception as exc:
                failed.append((job[0], repr(exc)))

        with ThreadPoolExecutor(a.workers) as ex:
            for k, _ in enumerate(ex.map(run, jobs), 1):
                if k % 500 == 0:
                    print(f"{k}/{len(jobs)} files, {len(failed)} failed", flush=True)
        print("failed downloads:", len(failed), flush=True)

    with open(out / "manifest.jsonl", "w", encoding="utf-8") as f:
        for r in test_rows + rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    kinds = Counter(q["kind"].split(":")[0] for r in rows for q in r["queries"])
    print("rows:", Counter(r["split"] for r in test_rows + rows), "| train queries:", sum(kinds.values()), dict(kinds))
    print("png present:", sum((root / r["png"]).exists() for r in rows), "/", len(rows), flush=True)


if __name__ == "__main__":
    main()
