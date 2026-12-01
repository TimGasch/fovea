"""Draw the annotated queries of one FoveaBench-Real shot (box + number) and print the numbered instructions.
    python tools/realbench_verify.py b038 [out.png]"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

R = Path("data/fovea/realbench")
sid = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else str(R / f"verify_{sid}.png")
rows = [r for r in map(json.loads, open(R / "bench_queries.jsonl", encoding="utf-8")) if r["shot"] == sid]
im = Image.open(R / "bench_src" / f"{sid}.png").convert("RGB")
f = 1600 / im.width if im.width < 1600 else 1.0
im = im.resize((round(im.width * f), round(im.height * f)))
d = ImageDraw.Draw(im)
font = ImageFont.truetype("arial.ttf", 18)
for k, r in enumerate(rows):
    b = [v * f for v in r["bbox"]]
    d.rectangle(b, outline=(255, 0, 0), width=3)
    d.rectangle([b[0], b[1] - 20, b[0] + 22, b[1]], fill=(255, 0, 0))
    d.text((b[0] + 3, b[1] - 20), str(k), fill=(255, 255, 255), font=font)
    print(f"{k:2} {r['style']:10} {r['instr']}")
im.save(out)
