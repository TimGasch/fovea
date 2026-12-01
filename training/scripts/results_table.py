"""Markdown summary of eval_m1.py outputs: one column per evaluation file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROWS = ["all", "kind:text", "kind:general", "kind:description", "kind:misc", "kind:functional", "kind:icon",
        "size:large", "size:medium(<96²)", "size:small(<32²)"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("evals", nargs="+", help="label=path/to/eval.json[:model_only|with_app_memory]")
    ap.add_argument("--out", default="runs/RESULTS.md")
    a = ap.parse_args()
    cols = []
    for spec in a.evals:
        label, rest = spec.split("=", 1)
        path, _, part = rest.partition(":")
        cols.append((label, json.loads(Path(path).read_text(encoding="utf-8"))[part or "with_app_memory"]))
    lines = []
    for split in ("test_id", "test_ood", "val"):
        lines.append(f"\n### {split}\n")
        lines.append("| | " + " | ".join(c[0] for c in cols) + " | OCR-Textsuche | n |")
        lines.append("|---" * (len(cols) + 3) + "|")
        for r in ROWS:
            first = cols[0][1][split].get(r)
            if not first:
                continue
            vals = [f"{c[1][split][r]['acc'] * 100:.1f} %" if r in c[1][split] else "–" for c in cols]
            lines.append(f"| {r} | " + " | ".join(vals) + f" | {first['ocr_baseline'] * 100:.1f} % | {first['n']} |")
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
