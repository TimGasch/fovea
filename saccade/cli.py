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


def as_dict(h, instruction: str, ox: int = 0, oy: int = 0) -> dict:
    """Printable result. Saccade-2 has no confidence and may find nothing (x and y are null)."""
    if h is None:
        return {"instruction": instruction, "x": None, "y": None, "confidence": None}
    r = {"instruction": instruction, "x": round(h.x + ox), "y": round(h.y + oy),
         "confidence": None if h.confidence is None else round(h.confidence, 3)}
    return dict(r, stage=h.stage) if h.stage else r


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="saccade", description="Saccade: screenshot + instruction -> click point")
    ap.add_argument("--model", default="saccade-1-6m", help="Hugging Face id or local folder (default saccade-1-6m)")
    ap.add_argument("--device", default=None, help="cpu / cuda (default: cuda if available, Saccade-2 always uses the CPU)")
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
        for text, h in zip(a.instruction, model.locate(a.image, a.instruction)):
            print(json.dumps(as_dict(h, text), ensure_ascii=False))
        return
    from .screen import capture, click
    from .uia import read_elements

    img, (ox, oy) = capture()
    elems = read_elements() if model.uses_structure and not a.no_structure else None
    h = model.locate(img, a.instruction, structure=elems or None)
    print(json.dumps(as_dict(h, a.instruction, ox, oy), ensure_ascii=False))
    if h is None:
        sys.exit(1)  # nothing found, so nothing is clicked
    if a.click:
        click(h.x + ox, h.y + oy)


if __name__ == "__main__":
    sys.exit(main())
