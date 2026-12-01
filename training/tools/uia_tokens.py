"""Structure assist for Windows: read the names Windows UI Automation already knows (buttons, menu items, tabs,
links, list items, and the accessibility tree that Edge/Chrome expose for web pages) and turn them into Fovea
"icon tokens" (canvas box, name, conf). The model then matches the instruction against these names exactly like
OCR text. CPU only; reads the UI, never clicks.

On FoveaBench-Win this kind of token raised "Windows-Alltag" 65.8 -> 88.8 % and web icons 22.2 -> 72.6 % with no
retraining (upper bound: there the instructions equal the names).

    python tools/uia_tokens.py                # foreground window + taskbar, prints a summary
    python tools/uia_tokens.py --all --json out.json
"""
from __future__ import annotations

import argparse
import ctypes
import json
import re
import time
from ctypes import wintypes

CANVAS_W, CANVAS_H = 1024, 640  # kftrain.model.CANVAS_W/H

# UIA property ids (UIAutomationClient.h)
P_BOUNDS, P_CTRL, P_LOCTYPE, P_NAME, P_ACCEL, P_ACCESS, P_ENABLED, P_AUTOID, P_HELP, P_OFFSCREEN = (
    30001, 30003, 30004, 30005, 30006, 30007, 30010, 30011, 30013, 30022)
SCOPE_SUBTREE = 7
# control types that are only layout containers: keep them only when they are small (likely a clickable card)
CONTAINERS = {50033: "pane", 50026: "group", 50032: "window", 50021: "toolbar", 50017: "statusbar", 50025: "custom",
              50030: "document", 50037: "titlebar", 50038: "header", 50028: "table", 50036: "tree", 50008: "list"}
JUNK = re.compile(r"^(\W+|[0-9a-f]{8,})$", re.I)


def _dpi_aware():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # per-monitor: rects in physical pixels like screenshots
    except OSError:
        ctypes.windll.user32.SetProcessDPIAware()


def _uia():
    import comtypes.client
    comtypes.client.GetModule("UIAutomationCore.dll")
    from comtypes.gen import UIAutomationClient as U
    return comtypes.client.CreateObject(U.CUIAutomation, interface=U.IUIAutomation)


def _roots(uia, all_windows: bool):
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
        except Exception:  # window closed meanwhile / access denied (elevated process)
            pass
    return out


def read_elements(all_windows: bool = False, max_elems: int = 4000) -> list[dict]:
    """Visible named UIA elements: dicts with name, type, box (screen px x1,y1,x2,y2), help, accel, enabled."""
    _dpi_aware()
    uia = _uia()
    cr = uia.CreateCacheRequest()
    for p in (P_BOUNDS, P_CTRL, P_LOCTYPE, P_NAME, P_ACCEL, P_ACCESS, P_ENABLED, P_AUTOID, P_HELP):
        cr.AddProperty(p)
    cond = uia.CreatePropertyCondition(P_OFFSCREEN, False)
    sw, sh = ctypes.windll.user32.GetSystemMetrics(78), ctypes.windll.user32.GetSystemMetrics(79)  # virtual screen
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
            ctype = e.CachedControlType
            if ctype in CONTAINERS and w * h > 0.05 * sw * sh:
                continue  # big layout container: its name ("Chrome Legacy Window", the page title) is not a target
            key = (name, box)
            if key in seen:
                continue
            seen.add(key)
            out.append({"name": name, "type": e.CachedLocalizedControlType or str(ctype), "ctype": ctype, "box": box,
                        "help": helptext, "accel": (e.GetCachedPropertyValue(P_ACCEL) or "").strip(),
                        "access": (e.GetCachedPropertyValue(P_ACCESS) or "").strip(),
                        "enabled": bool(e.CachedIsEnabled), "autoid": e.CachedAutomationId or ""})
    return out


def to_tokens(elems: list[dict], origin=(0, 0), size=None, conf: float = 1.0, max_len: int = 100) -> list:
    """Fovea icon tokens for a screenshot whose top-left is `origin` (screen px) and whose size is `size` (w, h).
    The screenshot is fitted into the 1024x640 canvas exactly like prep_from_cache.py (top-left, uniform scale)."""
    if size is None:
        size = (ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1))
    s = min(CANVAS_W / size[0], CANVAS_H / size[1])
    ox, oy = origin
    toks = []
    for e in elems:
        x1, y1, x2, y2 = e["box"]
        x1, y1, x2, y2 = max(x1 - ox, 0), max(y1 - oy, 0), min(x2 - ox, size[0]), min(y2 - oy, size[1])
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue  # outside the captured area
        names = []
        for x in (e["name"], e["help"]):
            x = x.split("\n")[0].strip()  # "Uhr 15:24\n30.11.2026" -> "Uhr 15:24"
            if x:
                names.append(x)
                head = re.split(r" [–—-] ", x)[0].strip()  # "Explorer – 1 aktives Fenster" -> "Explorer"
                if head and head != x:
                    names.append(head)
        for t in dict.fromkeys(names):
            t = t.lower()
            if len(t) <= max_len and not JUNK.match(t):
                toks.append(([x1 * s, y1 * s, x2 * s, y2 * s], t, conf))
    return toks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="all visible top-level windows (default: foreground + taskbar)")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    t0 = time.time()
    elems = read_elements(a.all)
    dt = time.time() - t0
    toks = to_tokens(elems)
    print(f"{len(elems)} named elements, {len(toks)} tokens in {dt * 1000:.0f} ms")
    by = {}
    for e in elems:
        by[e["type"]] = by.get(e["type"], 0) + 1
    print("types:", dict(sorted(by.items(), key=lambda kv: -kv[1])[:12]))
    for e in elems[:25]:
        print(f"  {e['type'][:14]:14} {str(e['box']):26} {e['name'][:60]!r}" + (f" help={e['help'][:30]!r}" if e["help"] else ""))
    if a.json:
        json.dump({"elements": elems, "tokens": toks}, open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
