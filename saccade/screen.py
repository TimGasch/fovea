"""Screenshot of the primary monitor and mouse clicks (Windows natively; other systems through pyautogui)."""

from __future__ import annotations

import ctypes
import sys
import time

from PIL import Image, ImageGrab


def capture() -> tuple[Image.Image, tuple[int, int]]:
    """Primary monitor screenshot (physical pixels) and its top-left screen position."""
    if sys.platform == "win32":
        from .uia import dpi_aware

        dpi_aware()
    return ImageGrab.grab(all_screens=False).convert("RGB"), (0, 0)


def click(x: float, y: float, button: str = "left", double: bool = False) -> None:
    x, y = int(round(x)), int(round(y))
    if sys.platform == "win32":
        u32 = ctypes.windll.user32
        down, up = {"left": (0x0002, 0x0004), "right": (0x0008, 0x0010)}[button]
        u32.SetCursorPos(x, y)
        for _ in range(2 if double else 1):
            u32.mouse_event(down, 0, 0, 0, 0)
            u32.mouse_event(up, 0, 0, 0, 0)
            time.sleep(0.05)
        return
    import pyautogui  # optional dependency outside Windows

    pyautogui.click(x, y, clicks=2 if double else 1, button=button)
