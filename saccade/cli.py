"""Command line:

    saccade locate screenshot.png "the 'Save' button"        # -> x y
    saccade screen "Anmelden"                                # live screen (primary monitor)
    saccade screen "Anmelden" --click                        # ... and click it
    saccade mcp                                              # MCP server for agents (stdio)
"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="saccade", description="Saccade: screenshot + instruction -> click point")
    ap.add_argument("--model", default="saccade-1-6m", help="Hugging Face id or local folder (default saccade-1-6m)")
    ap.add_argument("--device", default=None, help="cpu / cuda (default: cuda if available)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("locate", help="find the click point in a screenshot file")
    p.add_argument("image")
    p.add_argument("instruction", nargs="+")
    p = sub.add_parser("screen", help="find the click point on the live primary monitor")
    p.add_argument("instruction")
    p.add_argument("--no-structure", action="store_true", help="vision only (skip Windows UI Automation names)")
    p.add_argument("--click", action="store_true")
    p = sub.add_parser("mcp", help="run the MCP server (stdio)")
    p.add_argument("--no-click", action="store_true", help="only expose find_element, never click")
    a = ap.parse_args(argv)

    if a.cmd == "mcp":
        from .mcp_server import run

        run(a.model, allow_click=not a.no_click, device=a.device)
        return
    from .pipeline import Saccade

    model = Saccade.from_pretrained(a.model, device=a.device)
    if a.cmd == "locate":
        for h in model.locate(a.image, a.instruction):
            print(json.dumps({"instruction": h.instruction, "x": round(h.x), "y": round(h.y),
                              "confidence": round(h.confidence, 3)}, ensure_ascii=False))
        return
    from .screen import capture, click
    from .uia import read_elements

    img, (ox, oy) = capture()
    elems = None if a.no_structure else read_elements()
    h = model.locate(img, a.instruction, structure=elems or None)
    x, y = h.x + ox, h.y + oy
    print(json.dumps({"instruction": h.instruction, "x": round(x), "y": round(y), "confidence": round(h.confidence, 3)},
                     ensure_ascii=False))
    if a.click:
        click(x, y)


if __name__ == "__main__":
    sys.exit(main())
