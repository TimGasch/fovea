"""Neighbour instructions: find the anchor, then the next control in the named direction."""
import re
import numpy as np
from .controls import controls
from .icon_concepts import read
from .refine import clean

NOUNS = (r"(?:taskbar |toolbar |menu |radio |list |drop-?down |push )?(?:button|icon|tab|link|label|field|box|entry|item|option|key|"
         r"arrow|menu|tile|checkbox|heading|control|symbol|cell|row|toggle)s?")
REL = re.compile(r"\b(?:(?:immediately|directly|just|right|located|sitting) )*(?:to the |on the )?(left of|right of|above|below|under|beneath|next to|beside)\s+(?:the )?(.+)", re.I)
SIDE = {"left of": 0, "right of": 1, "above": 2, "below": 3, "under": 3, "beneath": 3, "next to": 4, "beside": 4}
GENERIC = set("the a an button icon tab link label field box entry item option key arrow menu tile checkbox heading control symbol cell row toggle small "
              "little big large taskbar toolbar radio list dropdown drop down one first last next previous click on select open press in at of directly "
              "immediately right left just".split())


def parse(text):
    """Head words, side and anchor phrase of a neighbour instruction, or None."""
    m = REL.search(text)
    if not m:
        return None
    head = text[:m.start()].strip(" ,")
    if not head:
        return None
    tail = m[2]
    q = re.search(r"""(?:^|\s)['"“‘„](.+?)['”’"“](?=\s|$|[,.])""", tail)
    name = q[1] if q else re.split(r",|\s(?:in|on|at|near|of|from|above|below)\s", tail)[0]
    short = re.sub(r"\s+"+NOUNS+"$", "", name.strip(" ."), flags=re.I) if not q else name
    words = [w for w in clean(head).split() if w not in GENERIC]
    return head, words, SIDE[m[1].casefold()], short or name, name


class Adjacent:
    def __init__(self, image, ocr, symbols=None, named=None, sure=.5, name_sure=.5):
        self.size, self.symbols, self.named, self.sure, self.name_sure = image.size, symbols, named, sure, name_sure
        self.words = [(tuple(map(float, b)), clean(s)) for b, s, c in ocr if re.search(r"[^\W_]", s) and c >= .42 and b[2] > b[0] and b[3] > b[1]]
        self.text = np.array([b for b, _ in self.words], np.float32).reshape(-1, 4)
        f = controls(image, [b for b, _ in self.words], 512).reshape(-1, 4)
        w, h = f[:, 2]-f[:, 0], f[:, 3]-f[:, 1]
        # Separators and punctuation are not controls.
        self.found = f[(np.minimum(w, h) >= 4) & ~((w < 9) & (h > 1.8*w))]
        self.boxes = np.concatenate([self.found, self.text])
        self.is_text = np.arange(len(self.boxes)) >= len(self.found)

    def anchors(self, short, full):
        out = []
        for name in dict.fromkeys((clean(full), clean(short))):
            hit = [b for b, s in self.words if s == name]
            if hit:
                return hit[:4]
        key = clean(short)
        if len(key) >= 3:
            for (l, t, r, b), s in self.words:
                i = f" {s} ".find(f" {key} ")
                if i >= 0:
                    w = (r-l)/max(1, len(s))
                    out.append((l+w*i, t, l+w*(i+len(key)), b))
        if not out and self.symbols is not None:
            k = read(full if re.search(NOUNS+"$", full, re.I) else full+" icon")
            f = None if k is None else self.symbols.find(k)
            if f and f[2] >= self.sure:
                out.append(tuple(self.symbols.boxes[int(self.symbols.p[:, k].argmax())]))
        if not out and self.named is not None:
            f = self.named.find(clean(short))
            if f and f[2] >= self.name_sure:
                mid = (self.named.boxes[:, :2]+self.named.boxes[:, 2:])/2
                out.append(tuple(self.named.boxes[int(np.abs(mid-np.array(f[:2])).sum(1).argmin())]))
        return out[:4]

    def control(self, a):
        """Smallest flat control around an anchor label."""
        l, t, r, b = a
        f = self.found
        ok = (f[:, 0] <= l+2) & (f[:, 1] <= t+3) & (f[:, 2] >= r-2) & (f[:, 3] >= b-3) & (f[:, 3]-f[:, 1] <= 3.2*(b-t)+8) & (f[:, 2]-f[:, 0] <= r-l+260)
        if not ok.any():
            return a
        g = f[ok]
        return tuple(g[((g[:, 2]-g[:, 0])*(g[:, 3]-g[:, 1])).argmin()])

    def locate(self, text):
        """Point and cost, or None."""
        q = parse(text)
        if q is None or not len(self.boxes):
            return None
        head, words, side, short, full = q
        icon = bool(re.search(r"\b(?:icon|arrow|chevron|symbol|button)\b", head, re.I))
        best = None
        for a in self.anchors(short, full):
            c = self.control(a)
            for s in ((side,) if side < 4 else (0, 1, 2, 3)):
                h = self.step(a, c, s, words, icon)
                if h and side == 4:
                    h = (h[0]+(30 if s > 1 else 0), h[1])
                if h and (best is None or h[0] < best[0]):
                    best = h
        if best is None:
            return None
        l, t, r, b = self.boxes[best[1]]
        return int((l+r)/2), int((t+b)/2), float(best[0])

    def step(self, a, c, side, words, icon):
        B = self.boxes
        ax, sign = (0, 1)[side > 1], (-1, 1)[side % 2]
        o = 1-ax
        near = B[:, ax] if sign > 0 else -B[:, ax+2]
        edge = a[ax+2] if sign > 0 else -a[ax]
        outer = c[ax+2] if sign > 0 else -c[ax]
        gap = near-edge
        lo, hi = np.maximum(B[:, o], c[o]), np.minimum(B[:, o+2], c[o+2])
        width, own = B[:, o+2]-B[:, o], c[o+2]-c[o]
        share = (hi-lo)/np.maximum(1, np.minimum(width, own))
        limit = max(90, 3.5*(a[3]-a[1])) if ax else max(160, 8*(a[3]-a[1]))
        ok = (gap >= -2) & (near-outer <= limit) & (share >= .5) & (B[:, 3]-B[:, 1] <= max(3*(a[3]-a[1]), 64))
        if ax == 0:
            ok &= abs((B[:, 1]+B[:, 3])/2-(a[1]+a[3])/2) <= .6*max(a[3]-a[1], 14)+4
        if not ok.any():
            return None
        mid = abs((B[:, o]+B[:, o+2])/2-(a[o]+a[o+2])/2)
        # Parts of the anchor's own control (an arrow in the same button) cost a little extra.
        cost = np.maximum(gap, 0)+.3*mid+np.where(near < outer-2, 25, 0)+np.where(self.is_text & icon, 6, 0)
        # A symbol glued to the anchor label usually belongs to the same control.
        cost += np.where(~self.is_text & (side in (0, 2)) & (gap < (12 if side == 0 else 16)), 30, 0)
        if words:
            n = len(self.found)
            sim = np.array([len(set(words) & set(s.split()))/len(words) for _, s in self.words] or [0])
            cost[n:] -= 120*sim[:len(B)-n]
        cost = np.where(ok, cost, np.inf)
        i = int(cost.argmin())
        return cost[i], i
