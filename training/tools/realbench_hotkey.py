"""FoveaBench-Real capture: press a hotkey, get the MAIN monitor screenshot + its UIA element list (structure assist).

    train\\.venv\\Scripts\\python.exe tools\\realbench_hotkey.py

    Ctrl+Alt+F   capture now
    Ctrl+Alt+D   capture in 5 s (time to open a menu / dropdown / tooltip first)
    Ctrl+Alt+Q   quit

Output: data/fovea/realbench/raw/NNNN.png + NNNN_uia.json (eval only, NEVER training).
Only the primary monitor is captured. UIA comes from the windows on top of the main monitor (incl. open popup
menus) plus the taskbar. Elevated apps (Task Manager, Services) only give UIA if this script runs as admin.
"""
from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import threading
import time
import winsound
from ctypes import wintypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uia_tokens  # noqa: E402
from devset_capture import primary_bounds, title  # noqa: E402

OUT = Path("data/fovea/realbench/raw")
ROOT = Path(__file__).resolve().parents[1]
MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, WM_HOTKEY = 0x1, 0x2, 0x4000, 0x0312
KEYS = {1: ord("F"), 2: ord("D"), 3: ord("Q")}


def windows_on_top(pb):
    """Visible windows on the primary monitor in z-order, down to and including the first titled app window."""
    u32, dwm = ctypes.windll.user32, ctypes.windll.dwmapi
    found, done = [], []
    proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def cb(h, _):
        if done or not u32.IsWindowVisible(h) or u32.IsIconic(h):
            return True
        cloaked = ctypes.c_int(0)
        dwm.DwmGetWindowAttribute(h, 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked))
        if cloaked.value:
            return True
        r = wintypes.RECT()
        u32.GetWindowRect(h, ctypes.byref(r))
        w, hh = r.right - r.left, r.bottom - r.top
        cx, cy = (r.left + r.right) // 2, (r.top + r.bottom) // 2
        if not (pb[0] <= cx < pb[2] and pb[1] <= cy < pb[3]) or w < 10 or hh < 10:
            return True
        if u32.GetWindowTextLengthW(h) and w > 100 and hh > 100:
            found.append(h)
            done.append(1)
        elif w < pb[2] - pb[0]:  # untitled popup (menu, dropdown, tooltip); skip full-screen overlays
            found.append(h)
        return True
    u32.EnumWindows(proc(cb), 0)
    return found


def capture():
    pb = primary_bounds()
    OUT.mkdir(parents=True, exist_ok=True)
    n = 1 + max([int(p.stem) for p in OUT.glob("[0-9][0-9][0-9][0-9].png")] or [0])
    sid = f"{n:04d}"
    png = OUT / f"{sid}.png"
    hs = windows_on_top(pb)  # before the screenshot, while menus are still open
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "tools/capture_screen.ps1"),
                    "-out", str(png)], check=True, capture_output=True)
    tray = ctypes.windll.user32.FindWindowW("Shell_TrayWnd", None)
    roots = hs + ([tray] if tray else [])
    uia_tokens._roots = lambda uia, _all: [uia.ElementFromHandle(h) for h in roots]
    try:
        elems = uia_tokens.read_elements(False)
    except Exception as e:  # keep the screenshot even if UIA fails
        print("  UIA failed:", e)
        elems = []
    keep, seen = [], set()
    for e in elems:
        x1, y1, x2, y2 = e["box"]
        key = (e["name"], tuple(e["box"]))
        if x1 >= pb[0] and y1 >= pb[1] and x2 <= pb[2] and y2 <= pb[3] and e["name"] and key not in seen:
            seen.add(key)
            keep.append({"id": len(keep), "name": e["name"], "type": e["type"], "box": list(e["box"]), "help": e["help"],
                         "enabled": e["enabled"]})
    app = next((title(h) for h in hs if ctypes.windll.user32.GetWindowTextLengthW(h)), "")
    meta = {"shot": sid, "png": png.name, "size": [pb[2], pb[3]], "window": app, "elements": keep,
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    (OUT / f"{sid}_uia.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{time.strftime('%H:%M:%S')}  Bild {sid}  |  {app[:60]!r}  |  {len(keep)} Elemente" +
          ("  (wenige: Admin-App oder Canvas)" if len(keep) < 5 else ""), flush=True)
    winsound.MessageBeep(winsound.MB_OK)


def main():
    uia_tokens._dpi_aware()
    u32 = ctypes.windll.user32
    for i, vk in KEYS.items():
        if not u32.RegisterHotKey(None, i, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, vk):
            print(f"Tastenkombination Strg+Alt+{chr(vk)} ist schon belegt.")
            return
    print(f"Bereit. Strg+Alt+F = Bild, Strg+Alt+D = Bild in 5 s, Strg+Alt+Q = Ende.  Ablage: {OUT}", flush=True)
    msg = wintypes.MSG()
    busy = threading.Lock()
    try:
        while u32.GetMessageW(ctypes.byref(msg), None, 0, 0) != 0:
            if msg.message != WM_HOTKEY:
                continue
            if msg.wParam == 3:
                break
            if not busy.acquire(blocking=False):
                continue
            try:
                if msg.wParam == 2:
                    print("  ... Aufnahme in 5 s", flush=True)
                    winsound.Beep(880, 120)
                    time.sleep(5)
                capture()
            except Exception as e:
                print("  Fehler:", e, flush=True)
                winsound.MessageBeep(winsound.MB_ICONHAND)
            finally:
                busy.release()
    finally:
        for i in KEYS:
            u32.UnregisterHotKey(None, i)
        print("Beendet.")


if __name__ == "__main__":
    main()
