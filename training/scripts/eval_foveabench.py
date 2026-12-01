"""FoveaBench-Win v1: the benchmark for what Fovea Micro is for (FOVEA_SCOPE.md): Windows + browser.

Sets (none of them ever trained on):
  ss_v2      ScreenSpot-v2, only desktop/windows and web rows        (OS-Copilot, Apache-2.0)
  webclick   WebClick, 1,639 real web tasks                          (H company, Apache-2.0)
  win_known  400 held-out OS-Atlas Windows screenshots ("known" style: same collection as the Windows train data)

Categories of the goal (90 % each, small elements 80 %; raised from 75 / 65 by the owner on 2026-11-29):
  Windows Text, Windows Symbol, Web Text, Web Symbol (ScreenSpot-v2) | Web tasks (WebClick) |
  Windows known (OS-Atlas held-out) | Small elements (< 32x32 px, ScreenSpot-v2 + WebClick)

  python training/scripts/eval_foveabench.py --ckpt runs/m2i/last.pt --sel runs/m2i/eval_zoom_tta.json --icons --name m2i
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SETS = {"ss_v2": "data/bench/ss_v2", "webclick": "data/fovea/bench/webclick", "win_known": "data/fovea/bench/win_known",
}
CATS = ["Windows · Text", "Windows · Symbol", "Web · Text", "Web · Symbol", "Web-Aufgaben (WebClick)",
        "Windows-Alltag (bekannt)", "Kleine Elemente"]
GOAL = {c: (80.0 if c == "Kleine Elemente" else 90.0) for c in CATS}  # owner raised the bar by 15 points (was 75 / 65)


def run_set(name, data, a, out_dir):
    dump = out_dir / f"{a.name}_{name}.jsonl"
    if dump.exists() and not a.force:
        return dump
    icons = Path(data) / a.icon_file
    if not icons.exists():
        icons = Path(data) / "icon_tokens.pkl"
    cmd = [sys.executable, "-u", str(ROOT / "training/scripts/eval_bench.py"), "--data", data, "--ckpt", a.ckpt,
           "--out", str(out_dir / f"{a.name}_{name}.json"), "--dump", str(dump), "--tta"]
    if a.sel:
        cmd += ["--sel", a.sel]
    if a.icons and icons.exists():
        cmd += ["--icons", str(icons), "--icon-topk", str(a.icon_topk)]
    print(">>", name, flush=True)
    with open(out_dir / f"{a.name}_{name}.log", "w", encoding="utf-8") as lf:
        subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONIOENCODING="utf-8"), check=True)
    return dump


def small(r):
    b, s = r["bbox"], r["scale"]
    return (b[2] - b[0]) / s * (b[3] - b[1]) / s < 32 * 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sel", default="")
    ap.add_argument("--icons", action="store_true")
    ap.add_argument("--icon-file", default="icon_tokens.pkl", help="icon token file per set (falls back to icon_tokens.pkl)")
    ap.add_argument("--icon-topk", type=int, default=0)
    ap.add_argument("--name", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--ocr-full", action="store_true",
                    help="use the <set>_full copies (OCR at full resolution, up to 512 lines) and feed all lines to the model")
    a = ap.parse_args()
    if a.ocr_full:
        os.environ["FOVEA_MAX_OCR"] = "512"
        for k, v in list(SETS.items()):
            SETS[k] = v + "_full"
    out_dir = ROOT / "runs/foveabench"
    out_dir.mkdir(parents=True, exist_ok=True)
    st = defaultdict(lambda: [0, 0])  # category -> hits, n
    extra = defaultdict(lambda: [0, 0])

    def add(d, k, h):
        d[k][0] += h
        d[k][1] += 1

    for name, data in SETS.items():
        if not (Path(data) / "meta_index.pkl").exists() and not (ROOT / data / "meta_index.pkl").exists():
            print("skip (not prepared):", name, flush=True)
            continue
        rows = [json.loads(l) for l in open(run_set(name, data, a, out_dir), encoding="utf-8")]
        for r in rows:
            h = bool(r["hit2"])
            if name == "ss_v2":
                if r["group"] == "desktop" and r["platform"] == "windows":
                    cat = "Windows · Text" if r["kind"] == "text" else "Windows · Symbol"
                elif r["group"] == "web":
                    cat = "Web · Text" if r["kind"] == "text" else "Web · Symbol"
                else:
                    continue
                add(st, cat, h)
                if small(r):
                    add(st, "Kleine Elemente", h)
            elif name == "webclick":
                add(st, "Web-Aufgaben (WebClick)", h)
                add(extra, f"WebClick · {r['group']}", h)
                if small(r):
                    add(st, "Kleine Elemente", h)
            elif name == "win_known":
                add(st, "Windows-Alltag (bekannt)", h)
            elif name == "steamtest":
                truth = json.load(open(ROOT / "data/steamtest/truth.json"))
                x, y = r["p2"][0] / r["scale"], r["p2"][1] / r["scale"]
                hh = any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in truth[r["group"]])
                lv = r["kind"].split("|")[0]
                add(extra, f"Steam {lv}", hh)
                r["_hit"] = hh
        if name == "steamtest":  # whole-chain success per level: trial k = variant k%20, phrasing k//20
            hit = {}
            for r in rows:
                s, v = r["group"].split("|")
                lv, p = r["kind"].split("|")
                hit[(int(s[1:]), int(v[1:]), lv, int(p[1:]))] = r["_hit"]
            for lv in ("L1", "L2", "L3"):
                extra[f"Steam-Kette komplett {lv} (von 100)"] = [sum(all(hit[(s, k % 20, lv, k // 20)] for s in range(1, 8)) for k in range(100)), 100]
    res = {c: {"acc": round(100 * st[c][0] / st[c][1], 1) if st[c][1] else None, "n": st[c][1], "goal": GOAL[c]} for c in CATS}
    res_extra = {k: {"acc": round(100 * v[0] / v[1], 1) if v[1] else None, "n": v[1]} for k, v in sorted(extra.items())}
    accs = [v["acc"] for v in res.values()]
    # Fovea Micro goal (owner, 2026-11-29): every category >= 90 % (small elements >= 80 %),
    # OR mean of all categories >= 90 % with the worst category still >= 70 %
    goal_a = all(v["acc"] is not None and v["acc"] >= v["goal"] for v in res.values())
    goal_b = None not in accs and sum(accs) / len(accs) >= 90.0 and min(accs) >= 70.0
    met = goal_a or goal_b
    print(f"mean {sum(a for a in accs if a is not None) / max(1, len([a for a in accs if a is not None])):.1f} | worst {min(a for a in accs if a is not None):.1f}")
    out = {"ckpt": a.ckpt, "name": a.name, "goal_met": met, "goal_a_all_categories": goal_a, "goal_b_mean": goal_b, "categories": res, "extra": res_extra}
    (out_dir / f"{a.name}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nFoveaBench-Win v1 | {a.name} | goal met: {met}")
    for c, v in res.items():
        mark = "ok" if v["acc"] is not None and v["acc"] >= v["goal"] else "--"
        print(f"  {mark} {c:28s} {v['acc']}%  (n={v['n']}, Ziel {v['goal']:.0f})")
    for k, v in res_extra.items():
        print(f"     {k:34s} {v['acc']}  (n={v['n']})")


if __name__ == "__main__":
    main()
