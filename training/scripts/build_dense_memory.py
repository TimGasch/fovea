"""Dense app memory from the GroundCUA instruction files alone (no screenshots needed).

The instruction files contain, for ~56k screenshots, the instruction text, the element's visible
text and its box in original pixels. That is all the memory needs:
  * entries: instruction texts + element texts (as label-like entries), boxes in ORIGINAL pixels
  * screen descriptor of a memory image: the element texts of that screenshot
Excluded: held-out platforms (test_ood), all test_id images and the validation hold-out.

Writes data/m1/dense_memory.pkl (metas-like list consumed by memory.AppMemory(..., coords="orig")).
"""

from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_groundcua_subset import HELD_OUT, INSTR_FILES  # noqa: E402
from kftrain.data import load_meta  # noqa: E402


def is_val(img_id: str) -> bool:
    return int(img_id[:8], 16) % 40 == 0


def main() -> None:
    instr_dir = Path("data/raw/groundcua/groundcua_data")
    metas = load_meta("data/m1")
    blocked = {m["id"] for m in metas if m["split"] != "train"} | {m["id"] for m in metas if is_val(m["id"])}
    per = defaultdict(lambda: {"queries": [], "labels": {}})
    plat = {}
    for fname in INSTR_FILES:
        for e in json.loads((instr_dir / fname).read_text(encoding="utf-8")):
            if "bbox" not in e or not e.get("instruction"):
                continue
            i = e["id"]
            if e["platform"] in HELD_OUT or i in blocked or is_val(i):
                continue
            plat[i] = e["platform"]
            p = per[i]
            p["queries"].append({"instr": e["instruction"], "bbox": e["bbox"]})
            t = (e.get("text") or "").strip()
            if t:
                p["labels"][tuple(round(v, 1) for v in e["bbox"])] = (e["bbox"], t)
    out = []
    for i, p in per.items():
        labels = list(p["labels"].values())
        out.append({"id": i, "platform": plat[i], "queries": p["queries"],
                    "elem_labels": [(b, t) for b, t in labels],
                    "screen_doc": " ".join(t for _, t in labels)})
    with open("data/m1/dense_memory.pkl", "wb") as f:
        pickle.dump(out, f, protocol=4)
    print(f"dense memory: {len(out)} screenshots, {sum(len(m['queries']) for m in out)} instructions, "
          f"{sum(len(m['elem_labels']) for m in out)} element texts", flush=True)


if __name__ == "__main__":
    main()
