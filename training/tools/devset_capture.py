"""Fovea dev set (owner's everyday Windows/browser, NEVER used for training): capture the MAIN monitor + its UIA elements.

    python tools/devset_capture.py                 # -> data/fovea/devset/shots/NNNN.png + NNNN_uia.json, prints elements
    python tools/devset_check.py NNNN 3,7,12       # draw chosen element boxes to verify visually
    python tools/devset_add.py --shot NNNN --elem 12 --style literal --instr "Click Save"

Only the primary monitor (landscape, 2560x1440 at 0,0) is captured; the secondary portrait monitor (chat) never is.
UIA elements come from the topmost window on the main monitor plus the taskbar, so occluded windows are not listed.
"""
from __future__ import annotations

import ctypes
import json
import subprocess
import sys
from ctypes import wintypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uia_tokens  # noqa: E402

OUT = Path("data/fovea/devset/shots")
ROOT = Path(__file__).resolve().parents[1]


def primary_bounds():
    u32 = ctypes.windll.user32
    return 0, 0, u32.GetSystemMetrics(0), u32.GetSystemMetrics(1)  # primary monitor (DPI-aware process)


def top_window_on_primary(pb):
    u32, dwm = ctypes.windll.user32, ctypes.windll.dwmapi
    found = []
    proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def cb(h, _):
        if found or not u32.IsWindowVisible(h) or u32.IsIconic(h) or u32.GetWindowTextLengthW(h) == 0:
            return True
        cloaked = ctypes.c_int(0)
        dwm.DwmGetWindowAttribute(h, 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked))
        if cloaked.value:
            return True
        r = wintypes.RECT()
        u32.GetWindowRect(h, ctypes.byref(r))
        cx, cy = (r.left + r.right) // 2, (r.top + r.bottom) // 2
        if pb[0] <= cx < pb[2] and pb[1] <= cy < pb[3] and (r.right - r.left) > 100 and (r.bottom - r.top) > 100:
            found.append(h)
        return True
    u32.EnumWindows(proc(cb), 0)  # z-order: topmost first
    return found[0] if found else None


def title(h):
    u32 = ctypes.windll.user32
    n = u32.GetWindowTextLengthW(h)
    buf = ctypes.create_unicode_buffer(n + 1)
    u32.GetWindowTextW(h, buf, n + 1)
    return buf.value


def main():
    uia_tokens._dpi_aware()
    pb = primary_bounds()
    OUT.mkdir(parents=True, exist_ok=True)
    n = 1 + max([int(p.stem) for p in OUT.glob("[0-9][0-9][0-9][0-9].png")] or [0])
    sid = f"{n:04d}"
    png = OUT / f"{sid}.png"
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "tools/capture_screen.ps1"),
                    "-out", str(png)], check=True, capture_output=True)
    hw = top_window_on_primary(pb)
    tray = ctypes.windll.user32.FindWindowW("Shell_TrayWnd", None)
    hs = [h for h in (hw, tray) if h]
    uia_tokens._roots = lambda uia, _all: [uia.ElementFromHandle(h) for h in hs]
    elems = uia_tokens.read_elements(False)
    keep = []
    for e in elems:
        x1, y1, x2, y2 = e["box"]
        if x1 >= pb[0] and y1 >= pb[1] and x2 <= pb[2] and y2 <= pb[3] and e["name"]:
            keep.append({"id": len(keep), "name": e["name"], "type": e["type"], "box": list(e["box"]), "help": e["help"],
                         "enabled": e["enabled"]})
    meta = {"shot": sid, "png": png.name, "size": [pb[2], pb[3]], "window": title(hw) if hw else "", "elements": keep}
    (OUT / f"{sid}_uia.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"shot {sid}: {png} | window {meta['window']!r} | {len(keep)} elements")
    for e in keep[:300]:
        print(f"  [{e['id']:3}] {e['type'][:13]:13} {str(e['box']):24} {e['name'][:70]!r}" + (f" help={e['help'][:40]!r}" if e["help"] else ""))
    if len(keep) < 5:
        print("WARNING: few UIA elements (elevated app such as Task Manager, or a canvas UI). Use --bbox in devset_add.py.")


if __name__ == "__main__":
    main()
