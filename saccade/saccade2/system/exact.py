"""Last look at clicks that contradict what stands on the screen (EXP-166): the Windows search box instead of the search in the window, a title
instead of the tab with the same name, names over two lines, fields next to their label, equal names of different colour."""
import re
import numpy as np
from .aim import WEAK
from .bare_names import visible
from .colour import FIRST, share
from .layout import QUOTE, REL
from .refine import clean
from .search_field import BUTTON, HOLDER, marks

BAR = re.compile(r"\b(?:task ?bar|task-bar|taskleiste|windows|start menu|startmenü|bottom|unten|system tray|desktop)\b", re.I)
SEEK = re.compile(r"\b(?:search|searching|such\w*|find|magnif\w+|lupe|looking glass|look (?:for|up))\b", re.I)
INPUT = re.compile(r"\b(?:text ?box|text field|input|field|box|spinner|entry box|eingabefeld|feld|combo ?box|drop-?down)\b", re.I)
SMALL = set("the a an this that button link icon tab entry item option menu label".split())


class Exact:
    def __init__(self, extended):
        self.E, self.found = extended, None
        self.W, self.H = extended.image.size
        self.s = max(.75, min(2., self.H/1080))
        self.bar = self.taskbar()

    def taskbar(self):
        """Box of the Windows search box in a taskbar with a clock, or None."""
        low = [o for o in self.E.ocr if (o[0][1]+o[0][3])/2 > .95*self.H]
        clock = [o for o in low if re.search(r"\d{1,2}[:.]\d\d", o[1]) and o[0][0] > .7*self.W]
        k = [o for o in low if HOLDER.search(o[1]) and len(o[1]) <= 24]
        return tuple(k[0][0]) if clock and k else None

    def in_window(self, text, point):
        """The search of the window for a click on the search box of Windows."""
        b = self.bar
        if b is None or BAR.search(text) or not SEEK.search(text) or point[1] < b[1]-14*self.s or not b[0]-70*self.s <= point[0] <= b[2]+190*self.s:
            return None
        if self.found is None:
            self.found = marks(self.E.image, self.E.symbols, self.E.ocr)
        P, B, T = self.found
        ok = P[:, 1] < b[1]-14*self.s if len(P) else np.zeros(0, bool)
        m = REL.search(text)
        head = text[:m.start()] if m and m.start() > 3 else text
        button = bool(BUTTON.search(head)) and not INPUT.search(head)
        if button:
            ok = ok & (B[:, 0] > 0)
        if not ok.any():
            return None
        # A real search has an even field on one side; titles of windows and tabs do not count.
        from .place import bonus
        boxes = np.concatenate([P-6, P+6], 1)
        flat = np.maximum(B[:, 4], B[:, 5])
        v = 1.2*B[:, 0]*B[:, 1]+1.*(B[:, 0] == 0)+.8*flat+.5*np.maximum(B[:, 2], B[:, 3])-1.*B[:, 10]-.6*B[:, 13]+.4*np.asarray(bonus(text, boxes, (self.W, self.H)))
        v = np.where(ok, v, -9)
        i = int(v.argmax())
        if v[i] < .8:
            return None
        x, y = P[i]
        if B[i, 0] and not button:  # the click belongs into the field, not on its magnifier
            x += 60*self.s if B[i, 4] else -70*self.s if B[i, 5] else 0
        return int(x), int(y)

    def lines(self, name):
        return [(e[4], e[1]) for e in self.E.layout().L.items if e[4] is not None and clean(e[1]) == name]

    def tab(self, text, point):
        """The tab of a dialog and not its title of the same name."""
        if not re.search(r"\b(?:tab|reiter|registerkarte)\b", text, re.I) or REL.search(text) or re.search(r"\bbetween\b", text, re.I):
            return None
        q = QUOTE.search(text)
        name = clean(q["q"]) if q else " ".join(w for w in clean(text).split() if w not in SMALL)
        k = self.lines(name) if name else []
        if len(k) < 2:
            return None

        I = [(e[4], e[1]) for e in self.E.layout().L.items if e[4] is not None]

        def beside(o):
            b = o[0]
            h = b[3]-b[1]
            return sum(tuple(p[0]) != tuple(b) and abs((p[0][1]+p[0][3]-b[1]-b[3])/2) < .4*h and .6 < (p[0][3]-p[0][1])/h < 1.6 and min(abs(p[0][0]-b[2]), abs(b[0]-p[0][2])) < 45*self.s for p in I)
        n = [beside(o) for o in k]
        here = [i for i, o in enumerate(k) if o[0][0]-30*self.s <= point[0] <= o[0][2]+30*self.s and o[0][1]-8*self.s <= point[1] <= o[0][3]+8*self.s]
        i = int(np.argmax(n))
        if n[i] == 0 or here and n[here[0]] >= n[i]:
            return None
        b = k[i][0]
        return int((b[0]+b[2])/2), int((b[1]+b[3])/2)

    def stacked(self, text, source):
        """A quoted name that stands on the screen in two lines."""
        q = QUOTE.search(text)
        name = clean(q["q"]) if q else ""
        if len(name.split()) < 2 or visible(q["q"], self.E.ocr):
            return None
        m = REL.search(text)
        if m and m.end() <= q.start():
            return None
        O = [(o[0], clean(o[1])) for o in self.E.ocr]
        out = []
        for a, t in O:
            if len(t) < 2 or not name.startswith(t):
                continue
            rest = name[len(t):].strip()
            h = a[3]-a[1]
            for b, u in O:
                if u and rest and (u == rest or u.startswith(rest) and len(u)-len(rest) <= 2) and -.35*h < b[1]-a[3] < .9*h and (abs(a[0]+a[2]-b[0]-b[2])/2 < 14*self.s or abs(a[0]-b[0]) < 5*self.s):
                    out.append((min(a[0], b[0]), a[1], max(a[2], b[2]), b[3]))
        return (int((out[0][0]+out[0][2])/2), int((out[0][1]+out[0][3])/2)) if len(out) == 1 else None

    def coloured(self, text, point):
        """'the green Code button': the one of several equal names that has the colour."""
        m = FIRST.match(" ".join(text.casefold().split()))
        if not m:
            return None
        q = QUOTE.search(text)
        r = REL.search(text)
        body = text[:r.start()] if r and r.start() > 3 else re.split(r"\s(?:at|in|on|of)\s(?:the\s)?", text)[0]
        name = clean(q["q"]) if q else " ".join(w for w in clean(body).split() if w not in SMALL and w != m[1])
        k = [o for o in self.E.ocr if name and re.fullmatch(r"(?:\W|\w\b)*\W*"+re.escape(name)+r"(?:\W|v\b)*", clean(o[1]))]
        if not k:
            return None
        from PIL import Image
        crop = []
        for o in k:
            b, h = o[0], o[0][3]-o[0][1]
            crop.append(np.asarray(self.E.image.crop((int(b[0]-.5*h), int(b[1]-.35*h), int(b[2]+.5*h), int(b[3]+.35*h))).resize((32, 32), Image.BILINEAR)).transpose(2, 0, 1))
        c = share(np.stack(crop), m[1])
        i = int(c.argmax())
        if c[i] < .35 or len(k) > 1 and np.sort(c)[-2] > .5*c[i]:
            return None
        b = k[i][0]
        if b[0]-20*self.s <= point[0] <= b[2]+20*self.s and b[1]-10*self.s <= point[1] <= b[3]+10*self.s:
            return None
        return int((b[0]+b[2])/2), int((b[1]+b[3])/2)

    def placeholder(self, text, source):
        """The 'Filter sidebar' field shows only 'Filter'."""
        q = QUOTE.search(text)
        if not q or source not in ("ranker", "zone", "purpose", "contour") or not INPUT.search(text[q.end():]) or visible(q["q"], self.E.ocr):
            return None
        w = clean(q["q"]).split()
        k = [o for o in self.E.ocr if (t := [v for v in clean(o[1]).split() if len(v) > 1]) and len(w) > 1 and len(t[0]) > 3 and t == w[:len(t)]]
        if len(k) != 1:
            return None
        b = k[0][0]
        return int((b[0]+b[2])/2), int((b[1]+b[3])/2)

    def right_of_label(self, text, point, source):
        """The field behind 'Name:', when the click sits on the name or anywhere else."""
        q = QUOTE.search(text)
        if not q or not INPUT.search(text[q.end():]) or REL.search(text) or source not in ("ranker", "guided", "ocr_span", "ocr_fragment", "zone", "purpose"):
            return None
        k = [o for o in self.E.ocr if o[1].strip().endswith(":") and clean(o[1]) == clean(q["q"])]
        if len(k) != 1:
            return None
        b = k[0][0]
        h = b[3]-b[1]
        if source == "guided" and not (b[0]-6 <= point[0] <= b[2]+max(4., .35*h) and b[1]-4 <= point[1] <= b[3]+4):
            return None
        # A value or placeholder behind the name, else the empty field itself.
        v = [o[0] for o in self.E.ocr if o is not k[0] and abs((o[0][1]+o[0][3]-b[1]-b[3])/2) < .5*h and 0 <= o[0][0]-b[2] < 60*self.s]
        if v:
            v = min(v, key=lambda v: v[0])
            return int(min(v[0]+20*self.s, (v[0]+v[2])/2)), int((v[1]+v[3])/2)
        return (int(b[2]+45*self.s), int((b[1]+b[3])/2)) if b[2]+60*self.s < self.W else None

    def revise(self, text, point, source):
        for f, n in ((self.in_window(text, point), "exact_window"), (self.tab(text, point), "exact_tab"), (self.stacked(text, source), "exact_stacked"), (self.coloured(text, point), "exact_colour"), (self.placeholder(text, source), "exact_placeholder"), (self.right_of_label(text, point, source), "exact_label")):
            if f:
                return f, n
        return None
