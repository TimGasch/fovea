"""SeeClick web pages (OS-Atlas web_domain/seeclick_web.json + fetched images) -> data/fovea/osatlas/web/manifest.jsonl.
Elements: visible text ("text") and title/alt hover texts ("hover", mostly icons and image links)."""
import hashlib, json, random, re, sys
from pathlib import Path
from PIL import Image

ROOT = Path("data/fovea/osatlas")
IMG, OUT = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("web_images", "web")  # e.g. web_images2 web3
TEMPLATES = ["Click {n}", "Click on {n}", "Click the link {n}", "Open {n}", "Select {n}", "Go to {n}", "{n}"]
rng = random.Random(0)
d = json.load(open(ROOT / "web_domain/seeclick_web.json", encoding="utf-8"))
(ROOT / OUT).mkdir(exist_ok=True)
n = nq = 0
with open(ROOT / OUT / "manifest.jsonl", "w", encoding="utf-8") as f:
    for e in d:
        src = ROOT / IMG / e["img_filename"]
        if not src.exists():
            continue
        try:
            W, H = Image.open(src).size
        except OSError:
            continue
        qs, seen = [], set()
        for x in e["elements"]:
            t = (x.get("instruction") or "").strip()
            x0, y0, x1, y1 = x["bbox"]
            if not t or len(t) > 100 or t in seen or x1 <= x0 or y1 <= y0 or (x1 - x0) * (y1 - y0) > 0.4:
                continue
            seen.add(t)
            kind = "icon" if x.get("data_type") == "hover" else "web"
            qs.append({"instr": rng.choice(TEMPLATES).format(n=t) if rng.random() < 0.5 else t,
                       "bbox": [x0 * W, y0 * H, x1 * W, y1 * H], "kind": kind, "text": t})
        if len(qs) < 3:
            continue
        f.write(json.dumps({"id": hashlib.sha1((OUT + "/" + e["img_filename"]).encode()).hexdigest(), "platform": "web", "group": "web",
                            "split": "train", "png": f"{IMG}/{e['img_filename']}", "ann": "none.json", "queries": qs[:40]},
                           ensure_ascii=False) + "\n")
        n += 1; nq += len(qs[:40])
print(f"web train {n} images / {nq} queries", flush=True)
