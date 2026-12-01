"""Structure assist (Windows): read the names Windows UI Automation already knows (buttons, menu items, tabs,
links, list items, and the accessibility tree Edge/Chrome/Brave expose for web pages) and turn them into Saccade
tokens. Read-only: never clicks. On real 1440p screens this lifted accuracy by several points.

    from saccade.uia import read_elements
    elems = read_elements()                      # foreground window + taskbar, screen pixels
    hit = model.locate(screenshot, "Anmelden", structure=elems)
"""

from __future__ import annotations

import ctypes
import re
import sys

CANVAS_W, CANVAS_H = 1024, 640

P_BOUNDS, P_CTRL, P_LOCTYPE, P_NAME, P_ACCEL, P_ACCESS, P_ENABLED, P_AUTOID, P_HELP, P_OFFSCREEN = (
    30001, 30003, 30004, 30005, 30006, 30007, 30010, 30011, 30013, 30022)
SCOPE_SUBTREE = 7
# layout containers: only kept when small (likely a clickable card)
CONTAINERS = {50033, 50026, 50032, 50021, 50017, 50025, 50030, 50037, 50038, 50028, 50036, 50008}
JUNK = re.compile(r"^(\W+|[0-9a-f]{8,})$", re.I)


def dpi_aware():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # rects in physical pixels, like screenshots
    except OSError:
        ctypes.windll.user32.SetProcessDPIAware()


def _uia():
    import comtypes.client

    comtypes.client.GetModule("UIAutomationCore.dll")
    from comtypes.gen import UIAutomationClient as U

    return comtypes.client.CreateObject(U.CUIAutomation, interface=U.IUIAutomation)


def _roots(uia, all_windows: bool):
    from ctypes import wintypes

    u32 = ctypes.windll.user32
    hwnds = []
    if all_windows:
        proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def cb(h, _):
            if u32.IsWindowVisible(h) and not u32.IsIconic(h) and u32.GetWindowTextLengthW(h) > 0:
                hwnds.append(h)
            return True
        u32.EnumWindows(proc(cb), 0)
    else:
        hwnds.append(u32.GetForegroundWindow())
    tray = u32.FindWindowW("Shell_TrayWnd", None)
    if tray and tray not in hwnds:
        hwnds.append(tray)
    out = []
    for h in hwnds:
        try:
            out.append(uia.ElementFromHandle(h))
        except Exception:  # window closed meanwhile / elevated process
            pass
    return out


def read_elements(all_windows: bool = False, max_elems: int = 4000) -> list[dict]:
    """Visible named UIA elements: dicts with name, type, box (screen px x1,y1,x2,y2), help. Windows only."""
    if sys.platform != "win32":
        return []
    dpi_aware()
    uia = _uia()
    cr = uia.CreateCacheRequest()
    for p in (P_BOUNDS, P_CTRL, P_LOCTYPE, P_NAME, P_ACCEL, P_ACCESS, P_ENABLED, P_AUTOID, P_HELP):
        cr.AddProperty(p)
    cond = uia.CreatePropertyCondition(P_OFFSCREEN, False)
    sw, sh = ctypes.windll.user32.GetSystemMetrics(78), ctypes.windll.user32.GetSystemMetrics(79)
    out, seen = [], set()
    for root in _roots(uia, all_windows):
        try:
            arr = root.FindAllBuildCache(SCOPE_SUBTREE, cond, cr)
        except Exception:
            continue
        for i in range(min(arr.Length, max_elems)):
            e = arr.GetElement(i)
            r = e.CachedBoundingRectangle
            box = (r.left, r.top, r.right, r.bottom)
            w, h = box[2] - box[0], box[3] - box[1]
            name = (e.CachedName or "").strip()
            helptext = (e.GetCachedPropertyValue(P_HELP) or "").strip()
            if w <= 1 or h <= 1 or not (name or helptext):
                continue
            if e.CachedControlType in CONTAINERS and w * h > 0.05 * sw * sh:
                continue  # big layout container: its name (window / page title) is not a target
            if (name, box) in seen:
                continue
            seen.add((name, box))
            out.append({"name": name, "type": e.CachedLocalizedControlType or str(e.CachedControlType), "box": box,
                        "help": helptext, "enabled": bool(e.CachedIsEnabled)})
    return out


def to_tokens(elems: list[dict], scale: float, size, origin=(0, 0), conf: float = 1.0, max_len: int = 100) -> list:
    """Elements (screen px) -> Saccade tokens on the canvas. `origin` = screen position of the screenshot's top-left,
    `size` = screenshot size, `scale` = canvas scale of the screenshot."""
    ox, oy = origin
    toks = []
    for e in elems:
        x1, y1, x2, y2 = e["box"]
        x1, y1, x2, y2 = max(x1 - ox, 0), max(y1 - oy, 0), min(x2 - ox, size[0]), min(y2 - oy, size[1])
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue  # outside the screenshot
        names = []
        for x in (e.get("name", ""), e.get("help", "")):
            x = x.split("\n")[0].strip()
            if x:
                names.append(x)
                head = re.split(r" [–—-] ", x)[0].strip()  # "Explorer – 1 aktives Fenster" -> "Explorer"
                if head and head != x:
                    names.append(head)
        for t in dict.fromkeys(names):
            t = t.lower()
            if len(t) <= max_len and not JUNK.match(t):
                toks.append(([x1 * scale, y1 * scale, x2 * scale, y2 * scale], t, conf))
    return toks
