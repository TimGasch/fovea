"""Build FoveaBench-Real into the normal bench format (eval only, NEVER training):

    python tools/realbench_build.py manifest     # -> data/fovea/bench/rb_dev + rb_test (manifest.jsonl + img/)
    then per dir: ocr_cache.py (full res) -> prep_from_cache.py --blob -> name_icons.py (see tools/realbench_prep.ps1)

Sources: part B = re-annotated ScreenSpot-v2 / WebClick shots (bench_queries.jsonl), part A = the owner's own
1440p screenshots (raw/ + raw_queries.jsonl, once annotated). Split by image, fixed: ~60 % dev (used for decisions),
~40 % hidden test (run rarely, e.g. before a release). group = rb_win / rb_web, kind = instruction style.
"""
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

R = Path("data/fovea/realbench")
B = Path("data/fovea/bench")


def split_of(key: str) -> str:
    return "rb_dev" if int(hashlib.sha1(f"realbench/{key}".encode()).hexdigest()[:8], 16) % 10 < 6 else "rb_test"


def manifest():
    shots = defaultdict(list)  # (part, shot) -> queries
    src_png = {}
    for q in map(json.loads, open(R / "bench_queries.jsonl", encoding="utf-8")):
        k = ("b", q["shot"])
        shots[k].append(q)
        src_png[k] = R / q["png"]
        q["_group"] = "rb_win" if q["platform"] == "windows" else "rb_web"
    if (R / "raw_queries.jsonl").exists():
        for q in map(json.loads, open(R / "raw_queries.jsonl", encoding="utf-8")):
            k = ("a", q["shot"])
            shots[k].append(q)
            src_png[k] = R / "raw" / f"{q['shot']}.png"
            q["_group"] = q.get("group") or "rb_win"
    dev = Path("data/fovea/devset")  # part C: the 1 Dec dev set (owner's 1440p screens, Claude-written instructions)
    for q in map(json.loads, open(dev / "queries.jsonl", encoding="utf-8")):
        k = ("c", q["shot"])
        shots[k].append(q)
        src_png[k] = dev / "shots" / f"{q['shot']}.png"
        q["_group"] = "rb_web" if "brave" in q["window"].lower() else "rb_win"
    rows = defaultdict(list)
    for (part, sid), qs in sorted(shots.items()):
        sp = split_of(f"{part}/{sid}")
        name = f"{sid}.png" if part == "b" else f"{part}{sid}.png"
        (B / sp / "img").mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_png[(part, sid)], B / sp / "img" / name)
        rows[sp].append({"id": hashlib.sha1(f"realbench/{part}/{sid}".encode()).hexdigest(), "platform": "web" if qs[0]["_group"] == "rb_web" else "windows",
                         "group": qs[0]["_group"], "split": "test_ood", "png": f"{sp}/img/{name}", "ann": "none.json",
                         "part": part, "shot": sid,
                         "queries": [{"instr": q["instr"], "bbox": [float(v) for v in q["bbox"]], "kind": q["style"], "text": ""}
                                     for q in qs]})
    for sp, rs in rows.items():
        with open(B / sp / "manifest.jsonl", "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(sp, len(rs), "images,", sum(len(r["queries"]) for r in rs), "queries |", Counter(r["group"] for r in rs),
              Counter(q["kind"] for r in rs for q in r["queries"]))


def struct():
    """icon_tokens_struct.pkl per split: UIA names (structure assist; parts A and C only, the public screenshots of
    part B have no UIA) + the v2 icon names."""
    import pickle
    sys.path.insert(0, "tools")
    from uia_tokens import to_tokens
    uia_dir = {"a": R / "raw", "c": Path("data/fovea/devset/shots")}
    for sp in ("rb_dev", "rb_test"):
        base = pickle.load(open(B / sp / "icon_tokens_v2.pkl", "rb"))
        out, n_uia = {}, 0
        for r in map(json.loads, open(B / sp / "manifest.jsonl", encoding="utf-8")):
            toks = []
            if r["part"] in uia_dir:
                meta = json.loads((uia_dir[r["part"]] / f"{r['shot']}_uia.json").read_text(encoding="utf-8"))
                w, h = meta["size"]
                toks = list(to_tokens(meta["elements"], origin=(0, 0), size=(w, h)))
                n_uia += 1
            out[r["id"]] = toks + list(base.get(r["id"], []))
        pickle.dump(out, open(B / sp / "icon_tokens_struct.pkl", "wb"))
        print(sp, "struct tokens for", n_uia, "of", len(out), "images")


if __name__ == "__main__":
    {"manifest": manifest, "struct": struct}[sys.argv[1]]()
