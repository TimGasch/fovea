"""FoveaBench-Real table from eval_bench.py dumps: python tools/realbench_score.py runs/realbench/*.jsonl
Columns: all | Windows / Web | instruction style | small (< 32x32 px) | source part
(A = owner's own 1440p shots, B = re-annotated ScreenSpot-v2/WebClick shots, C = 1 Dec dev set)."""
import json
import sys
from collections import defaultdict


def small(r):
    b, s = r["bbox"], r["scale"]
    return (b[2] - b[0]) / s * (b[3] - b[1]) / s < 32 * 32


def part(r):
    return "part_" + r["png"].rsplit("/", 1)[-1][0].upper()


cols = ["all", "rb_win", "rb_web", "literal", "guided", "icon", "functional", "positional", "small", "part_A", "part_B", "part_C"]
names = {"rb_win": "Windows", "rb_web": "Web", "part_A": "eigene", "part_B": "Bench", "part_C": "Testset"}
print(f"{'run':14}" + "".join(f"{names.get(c, c)[:10]:>11}" for c in cols))
for p in sys.argv[1:]:
    st = defaultdict(lambda: [0, 0])
    for r in map(json.loads, open(p, encoding="utf-8")):
        for k in ("all", r.get("group"), r["kind"], part(r)) + (("small",) if small(r) else ()):
            st[k][0] += bool(r["hit2"])
            st[k][1] += 1
    name = p.replace("\\", "/").split("/")[-1].replace(".jsonl", "")
    print(f"{name:14}" + "".join(f"{100 * st[c][0] / st[c][1]:6.1f}({st[c][1]:3})" if st[c][1] else f"{'-':>11}" for c in cols))
