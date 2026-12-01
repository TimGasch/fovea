"""Synthetic icon queries: named icons from open icon fonts pasted onto real training screenshots.

Why: on unseen apps most misses are standard icons addressed by their name (back arrow, minimize,
restore, checkbox, italic, subscript ...). The 82 training apps cover few icon styles; icon fonts give
thousands of named icons in two styles. Every pasted icon yields exact queries, including absolute
("in the top right corner") and relative ("right of the bold icon") position phrases.

Fonts (data/icons, downloaded, not redistributed):
  Tabler Icons outline webfont 3.19.0 (MIT)    - names from tabler-icons-outline.css
  Material Icons Regular (Apache-2.0)          - names from MaterialIcons-Regular.codepoints
"""

from __future__ import annotations

import random
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .model import CANVAS_H, CANVAS_W

_TEMPLATES = ["{n}", "{n} icon", "click the {n} icon", "click on the {n} button", "select the {n} tool",
              "press the '{n}' button", "the {n} symbol", "go to {n}"]
_POS_TEMPLATES = ["click the {n} icon in the {p}", "the {n} button at the {p}", "{n} icon, {p}",
                  "select the {n} icon located in the {p} of the window"]
_REL_TEMPLATES = ["click the icon to the {d} of the {n} icon", "the button directly {d2} the {n} button",
                  "select the icon next to '{n}' on its {d}"]


def _pos_phrase(cx: float, cy: float, w: float, h: float) -> str:
    hx = "left" if cx < w / 3 else ("right" if cx > 2 * w / 3 else "center")
    vy = "top" if cy < h / 3 else ("bottom" if cy > 2 * h / 3 else "middle")
    if hx == "center" and vy == "middle":
        return "center"
    if hx == "center":
        return f"{vy} center" if random.random() < 0.5 else vy
    if vy == "middle":
        return f"{hx} side"
    return f"{vy} {hx} corner" if random.random() < 0.6 else f"{vy} {hx}"


class IconBank:
    def __init__(self, icon_dir: str | Path):
        d = Path(icon_dir)
        self.fonts = []  # (path, [(char, name)])
        css = d / "tabler-icons-outline.css"
        if css.exists():
            txt = css.read_text(encoding="utf-8")
            items = [(chr(int(c, 16)), n.replace("-", " ")) for n, c in
                     re.findall(r"\.ti-([a-z0-9-]+):before\s*\{\s*content:\s*\"\\([0-9a-f]+)\"", txt)]
            self.fonts.append((str(d / "tabler-icons-outline.ttf"), items))
        cp = d / "MaterialIcons-Regular.codepoints"
        if cp.exists():
            items = []
            for line in cp.read_text(encoding="utf-8").splitlines():
                n, c = line.split()
                items.append((chr(int(c, 16)), n.replace("_", " ")))
            self.fonts.append((str(d / "MaterialIcons-Regular.ttf"), items))
        self._cache = {}

    def __bool__(self):
        return bool(self.fonts)

    def _font(self, fi: int, size: int):
        key = (fi, size)
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(self.fonts[fi][0], size)
        return self._cache[key]

    def glyph(self, fi: int, ch: str, size: int) -> np.ndarray | None:
        """Alpha mask (h,w) float32 in [0,1], cropped to the glyph."""
        f = self._font(fi, size)
        im = Image.new("L", (size * 2, size * 2), 0)
        ImageDraw.Draw(im).text((size // 2, size // 2), ch, font=f, fill=255)
        a = np.asarray(im, dtype=np.float32) / 255.0
        ys, xs = np.nonzero(a > 0.1)
        if len(ys) < 4:
            return None
        return a[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]

    def sample(self):
        fi = random.randrange(len(self.fonts))
        ch, name = random.choice(self.fonts[fi][1])
        return fi, ch, name


def _quiet_spot(img: np.ndarray, w: int, h: int, valid_wh, tries: int = 25):
    vw, vh = valid_wh
    for _ in range(tries):
        if vw - w <= 2 or vh - h <= 2:
            return None
        x, y = random.randint(0, int(vw) - w - 1), random.randint(0, int(vh) - h - 1)
        patch = img[y: y + h, x: x + w]
        if patch.std() < 10:
            return x, y
    return None


def paste_icons(img: np.ndarray, m: dict, bank: IconBank, n_max: int = 8):
    """Paste a toolbar strip or scattered icons into img (H,W,3 uint8, modified in place).
    Returns (queries, boxes) in canvas pixels."""
    vw, vh = m.get("valid_wh") or (CANVAS_W, CANVAS_H)
    size = random.randint(11, 26)
    pad = random.randint(3, 10)
    n = random.randint(3, n_max)
    strip = random.random() < 0.6
    placed = []  # (box, name, strip_index)
    if strip:
        horiz = random.random() < 0.7
        cell = size + 2 * pad
        sw, sh = (cell * n, cell) if horiz else (cell, cell * n)
        spot = _quiet_spot(img, sw, sh, (vw, vh))
        if spot is None:
            return [], []
        origins = [(spot[0] + i * cell, spot[1]) if horiz else (spot[0], spot[1] + i * cell) for i in range(n)]
    else:
        horiz = True
        origins = []
        for _ in range(n):
            s = _quiet_spot(img, size + 2 * pad, size + 2 * pad, (vw, vh))
            if s is not None:
                origins.append(s)
    used = set()
    for k, (ox, oy) in enumerate(origins):
        for _ in range(5):
            fi, ch, name = bank.sample()
            if name not in used:
                break
        used.add(name)
        g = bank.glyph(fi, ch, size)
        if g is None:
            continue
        gh, gw = g.shape
        x0, y0 = ox + pad + (size - gw) // 2, oy + pad + (size - gh) // 2
        if x0 < 0 or y0 < 0 or x0 + gw >= img.shape[1] or y0 + gh >= img.shape[0]:
            continue
        bg = img[oy: oy + size + 2 * pad, ox: ox + size + 2 * pad].reshape(-1, 3).mean(0)
        lum = bg.mean()
        if random.random() < 0.3:  # button background
            shade = np.clip(bg + (-25 if lum > 128 else 25), 0, 255)
            img[oy + 1: oy + size + 2 * pad - 1, ox + 1: ox + size + 2 * pad - 1] = shade.astype(np.uint8)
        if random.random() < 0.25:
            col = np.array([random.randint(0, 255) for _ in range(3)], dtype=np.float32)
            if abs(col.mean() - lum) < 80:
                col = np.full(3, 30.0 if lum > 128 else 225.0)
        else:
            v = random.randint(20, 80) if lum > 128 else random.randint(180, 245)
            col = np.full(3, float(v))
        reg = img[y0: y0 + gh, x0: x0 + gw].astype(np.float32)
        img[y0: y0 + gh, x0: x0 + gw] = (reg * (1 - g[..., None]) + col * g[..., None]).astype(np.uint8)
        box = [float(ox + 1), float(oy + 1), float(ox + size + 2 * pad - 1), float(oy + size + 2 * pad - 1)]
        placed.append((box, name, k))
    queries = []
    for i, (box, name, k) in enumerate(placed):
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        r = random.random()
        if strip and r < 0.25 and len(placed) > 1:  # relative to a neighbour in the strip
            nb = [p for p in placed if abs(p[2] - k) == 1]
            if nb:
                ref = random.choice(nb)
                if horiz:
                    d = "right" if ref[2] < k else "left"
                    d2 = "right of" if ref[2] < k else "left of"
                else:
                    d = "bottom" if ref[2] < k else "top"
                    d2 = "below" if ref[2] < k else "above"
                t = random.choice(_REL_TEMPLATES).format(d=d, d2=d2, n=ref[1])
                queries.append({"instr": t, "bbox": box, "kind": "synth_rel", "text": name})
                continue
        if r < 0.55:
            t = random.choice(_POS_TEMPLATES).format(n=name, p=_pos_phrase(cx, cy, vw, vh))
            queries.append({"instr": t, "bbox": box, "kind": "synth_pos", "text": name})
        else:
            queries.append({"instr": random.choice(_TEMPLATES).format(n=name), "bbox": box, "kind": "synth", "text": name})
    return queries, [p[0] for p in placed]
