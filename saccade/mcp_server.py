"""MCP server: gives any MCP-capable agent (Cline, Roo Code, Continue, Goose, OpenCode, ...) a pair of eyes.

Tools
  find_element(instruction)            -> where to click on the primary monitor (x, y in screen pixels)
  click_element(instruction, double)   -> find + click (disabled with `saccade mcp --no-click`)
  find_in_image(image_path, instruction) -> click point in a screenshot file

How to phrase instructions (tell your model this): name the VISIBLE TEXT of the element ("Anmelden",
"the 'Save' button") or describe the ICON ("the gear icon"). Avoid describing what the element does.
"""

from __future__ import annotations

GUIDE = ("Name the visible text of the element (e.g. 'Anmelden', \"the 'Save' button\") or describe the icon "
         "(e.g. 'the gear icon'). Do not describe what the element does ('log me in' works badly).")


def run(model_name: str = "saccade-1-6m", allow_click: bool = True, device: str | None = None) -> None:
    try:  # MCP Python SDK 2.x
        from mcp.server.mcpserver import MCPServer as Server
    except ImportError:  # 1.x
        from mcp.server.fastmcp import FastMCP as Server

    from .pipeline import Saccade
    from .screen import capture, click
    from .uia import read_elements

    model = Saccade.from_pretrained(model_name, device=device)
    app = Server("saccade", instructions="Saccade finds where to click on the screen. " + GUIDE)

    def _point(h, ox: int = 0, oy: int = 0) -> dict:
        if h is None:  # Saccade-2 can answer that nothing matches
            return {"found": False, "error": "no matching element found, rephrase the instruction"}
        r = {"x": round(h.x + ox), "y": round(h.y + oy)}
        return r if h.confidence is None else dict(r, confidence=round(h.confidence, 3))

    def _find(instruction: str) -> dict:
        img, (ox, oy) = capture()
        elems = read_elements() if model.uses_structure else None
        h = model.locate(img, instruction, structure=elems or None)
        return dict(_point(h, ox, oy), screen_size=list(img.size))

    @app.tool()
    def find_element(instruction: str) -> dict:
        """Find a UI element on the primary monitor and return its click point in screen pixels.
        Name the element's visible text or describe its icon (not what it does)."""
        return _find(instruction)

    if allow_click:
        @app.tool()
        def click_element(instruction: str, double: bool = False) -> dict:
            """Find a UI element on the primary monitor and click it. Name its visible text or describe its icon.
            Returns where it clicked; take a new screenshot afterwards to verify the result."""
            r = _find(instruction)
            if "x" not in r:
                return dict(r, clicked=False)
            click(r["x"], r["y"], double=double)
            return dict(r, clicked=True)

    @app.tool()
    def find_in_image(image_path: str, instruction: str) -> dict:
        """Find a UI element in a screenshot file; returns the click point in that image's pixels."""
        h = model.locate(image_path, instruction)
        return _point(h)

    app.run()
