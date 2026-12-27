"""Elements of a screen, their rows and columns, and instructions that name a target only by its position (EXP-155)."""
import re
import numpy as np
from .refine import clean

NUM = {w: i for i, g in enumerate(("first 1st", "second 2nd", "third 3rd", "fourth 4th", "fifth 5th", "sixth 6th", "seventh 7th", "eighth 8th",
                                   "ninth 9th", "tenth 10th", "eleventh 11th", "twelfth 12th")) for w in g.split()}
ORD = r"(?P<ord>(?:second|third|2nd|3rd|next)[- ](?:to[- ])?last|penultimate|last|"+"|".join(NUM)+")"
THING = (r"(?P<noun>tabs?|tags?|suggestions?|filters?|templates?|layers?|search(?:es)?|buttons?|icons?|entry|entries|items?|links?|options?|tiles?|cards?|rows?|results?|thumbnails?|pictures?|images?|videos?|logos?|avatars?|"
         r"columns?|headers?|headings?|fields?|box(?:es)?|menus?|checkbox(?:es)?|radio buttons?|arrows?|symbols?|controls?|tools?|swatch(?:es)?|colou?rs?|keys?|"
         r"shortcuts?|files?|folders?|categor(?:y|ies)|chips?|dropdowns?|labels?|letters?|numbers?|products?|articles?|posts?|messages?|topics?|commands?|toggles?|switch(?:es)?|"
         r"sliders?|cells?|days?|dates?|words?|bookmarks?|favou?rites?|apps?|programs?|repositor(?:y|ies)|channels?|sections?|names?|one)")
PLACE = r"(?:\s+(?:in|on|of|at|inside|within|along|under|below|from)\s+(?:the\s+)?(?P<rest>.+))?"
ORDINAL = re.compile(r"\b"+ORD+r"\s+(?:(?!from\b|in\b|on\b|of\b)[\w'’/-]+\s+){0,3}?"+THING+r"\b(?:,?\s+(?:counting\s+)?from\s+(?:the\s+)?(?P<side>left|right|top|bottom|end))?"+PLACE, re.I)
SIDE2 = re.compile(r"\bfrom (?:the )?(left|right|top|bottom)\b", re.I)
REL = re.compile(r"\b(?:(?:immediately|directly|just|right|located|sitting|straight) )*(?:to (?:the )?(?:immediate )?|on (?:the )?)?"
                 r"(?P<rel>left of|right of|above|below|under(?:neath)?|beneath|next to|beside|left from|right from|before|after)\s+(?:the\s+)?(?P<tail>.+)", re.I)
EDGE = re.compile(r"\b(?P<edge>left-?most|right-?most|top-?most|bottom-?most|upper-?most|lower-?most|lowest|highest|upper one|lower one|(?:far|very|at the|on the) (?:left|right|top|bottom)(?: (?:end|edge|side))?|(?:left|right) end)\b", re.I)
INROW = re.compile(r"\b(?P<noun>radio button|check ?box|toggle|switch|slider|drop-?down(?: (?:arrow|menu))?|(?:small |down )*arrow|chevron|button|icon|field|box|value|three dots|link)\s+(?:for|of|on|in|labell?ed|belonging to|at)\s+(?:the\s+)?"
                   r"(?P<name>['\"“‘„].+?['”’\"“]|[^,]+?)(?P<row>\s+(?:row|line|entry|option|setting|item))?(?:\s+in\s+.*)?$", re.I)
BETWEEN = re.compile(r"\bbetween\s+(?:the\s+)?(?P<a>.+?)\s+and\s+(?:the\s+)?(?P<b>.+)", re.I)
CORNER = re.compile(r"\b(?P<v>top|upper|bottom|lower)[- ](?P<h>left|right)(?:[- ](?:hand )?corner)?\b(?:\s+(?:of|in)\s+(?:the\s+)?(?P<rest>.+))?", re.I)
QUOTE = re.compile(r"""(?:^|(?<=[\s(]))['"“‘„](?P<q>.+?)['”’"“](?=\s|$|[,.)])""")
HORIZONTAL = re.compile(r"\b(?:task ?bar|tool ?bar|tab ?(?:bar|strip|row)|tabs?|ribbon|menu ?bar|title ?bar|header|navigation bar|nav ?bar|top bar|bottom bar|status ?bar|row|footer|address bar|bookmarks? bar|breadcrumbs?|dock|tray|top|bottom)\b", re.I)
VERTICAL = re.compile(r"\b(?:side ?(?:bar|menu|panel)|list|column|menu|drop-?down|rail|panel|pane|navigation|desktop|results|section|left|right|table of contents|categories)\b", re.I)
TALL = re.compile(r"^(?:entr|item|option|result|row|link|file|folder|categor|article|post|message|topic|command|repositor|section|name|heading|channel)", re.I)
TEXTY = re.compile(r"^(?:entr|item|option|link|tab|menu|heading|header|categor|word|label|name|article|topic|command|section|chip|letter|number|result|row)", re.I)
DRAWN = re.compile(r"^(?:icon|symbol|logo|arrow|swatch|colou?r|avatar|tool)", re.I)


def split_line(ink, box, text):
    """Words of a line that are separated by wide gaps, as (box, text)."""
    l, t, r, b = [int(round(v)) for v in box]
    l, t = max(0, l), max(0, t)
    m = ink[t:b, l:r]
    words = text.split()
    if len(words) < 2 or min(m.shape) < 6:
        return [((l, t, r, b), text)]
    col = np.flatnonzero(m.any(0))
    if len(col) < 2:
        return [((l, t, r, b), text)]
    gaps = np.diff(col)
    cut = np.flatnonzero(gaps > max(7, .62*(b-t)))
    if not len(cut):
        return [((l, t, r, b), text)]
    # Every wide gap is assigned to the closest space of the string.
    ends = np.cumsum([len(w)+1 for w in words])[:-1]/(len(text)+1)
    where = {}
    for c in cut:
        x = (col[c]+col[c+1])/2/m.shape[1]
        i = int(np.abs(ends-x).argmin())
        if abs(ends[i]-x) < .14 and (i not in where or gaps[c] > gaps[where[i]]):
            where[i] = c
    out, a, x0 = [], 0, col[0]
    for i in sorted(where):
        c = where[i]
        out.append(((l+x0, t, l+col[c]+1, b), " ".join(words[a:i+1])))
        a, x0 = i+1, col[c+1]
    out.append(((l+x0, t, l+col[-1]+1, b), " ".join(words[a:])))
    return out


def c_word(t):
    """Two or more letters of one foreign script."""
    return len(re.sub(r"[\x00-\x7f\s]", "", t)) >= 3


class Layout:
    """boxes: all elements. kind: 0 drawing, 1 text, 2 drawing with its label."""
    def __init__(self, image, ocr, proposals):
        self.w, self.h = image.size
        self.s = s = max(.75, min(2., self.h/1080))
        g = np.asarray(image.convert("L"), np.float32)
        from scipy import ndimage as ndi
        ink = np.abs(g-ndi.median_filter(g[::4, ::4], 9).repeat(4, 0).repeat(4, 1)[:g.shape[0], :g.shape[1]]
                     if g.shape[0] % 4 == 0 and g.shape[1] % 4 == 0 else g-ndi.uniform_filter(g, 41)) > 32
        T = []
        for b, t, c in ocr:
            if c >= .4 and t.strip() and b[2]-b[0] >= 3 and b[3]-b[1] >= 5:
                T += split_line(ink, b, t)
        # Pieces without any readable word are drawings that the OCR took for letters.
        T = [(b, t) for b, t in T if re.search(r"[^\W\d_a-z]?[a-zäöüß]{2}|[A-ZÄÖÜ]{2}|\d|^[A-Za-z]$", t) or c_word(t)]
        self.text = np.array([b for b, _ in T], float).reshape(-1, 4)
        P = np.asarray(proposals, float).reshape(-1, 4)
        w, h = P[:, 2]-P[:, 0], P[:, 3]-P[:, 1]
        P = P[(np.minimum(w, h) >= 7*s) & (np.maximum(w, h) >= 9*s) & (np.maximum(w, h) <= 72*s) & (w <= 2.6*h) & (h <= 2.6*w)]
        if len(P) and len(T):  # drawings under text are letters
            iw = (np.minimum(P[:, None, 2], self.text[None, :, 2])-np.maximum(P[:, None, 0], self.text[None, :, 0])).clip(0)
            ih = (np.minimum(P[:, None, 3], self.text[None, :, 3])-np.maximum(P[:, None, 1], self.text[None, :, 1])).clip(0)
            area = (P[:, 2]-P[:, 0])*(P[:, 3]-P[:, 1])
            one = np.array([len(re.sub(r"\W", "", t)) <= 1 for _, t in T])
            P = P[((iw*ih)[:, ~one].max(1) if (~one).any() else np.zeros(len(P))) < .35*area]
        # Outer box of nested proposals, as long as it does not swallow two separate drawings.
        P = P[np.argsort((P[:, 2]-P[:, 0])*(P[:, 3]-P[:, 1]))]
        keep = []
        for i, p in enumerate(P):
            inner = [k for k in keep if P[k][0] >= p[0]-2 and P[k][1] >= p[1]-2 and P[k][2] <= p[2]+2 and P[k][3] <= p[3]+2]
            if len(inner) > 1:
                x = np.array([P[k] for k in inner])
                if (x[:, 0].max() >= x[:, 2].min() and x[:, 1].max() >= x[:, 3].min()) or (p[2]-p[0]) <= 40*s and (p[3]-p[1]) <= 40*s:
                    keep = [k for k in keep if k not in inner]+[i]
                continue
            near = [k for k in keep if self.over(P[k], p) > .3]
            keep = [k for k in keep if k not in near]+[i] if inner or near else keep+[i]
        self.draw = P[keep].reshape(-1, 4)
        E, used = [], set()
        for b, t in T:  # label with a drawing just left of it
            h = b[3]-b[1]
            j = [k for k, d in enumerate(self.draw) if k not in used and 0 <= b[0]-d[2] <= max(16*s, 1.1*h) and abs((d[1]+d[3])/2-(b[1]+b[3])/2) < .45*max(h, d[3]-d[1])]
            if j:
                k = max(j, key=lambda k: self.draw[k][2])
                used.add(k)
                d = self.draw[k]
                E.append(((min(d[0], b[0]), min(d[1], b[1]), max(d[2], b[2]), max(d[3], b[3])), t, 2, tuple(d), b))
            else:
                E.append((tuple(b), t, 1, None, b))
        # Drawing with its label underneath: navigation rails, ribbons, the desktop.
        for q, e in enumerate(E):
            if e[2] != 1 or e[0][2]-e[0][0] > 120*s or len(e[1]) > 24:
                continue
            b = e[0]
            j = [k for k, d in enumerate(self.draw) if k not in used and -2*s <= b[1]-d[3] <= 13*s and abs((d[0]+d[2])/2-(b[0]+b[2])/2) < 7*s and max(d[2]-d[0], d[3]-d[1]) >= 13*s]
            if j:
                k = max(j, key=lambda k: self.draw[k][3])
                used.add(k)
                d = self.draw[k]
                E[q] = ((min(d[0], b[0]), min(d[1], b[1]), max(d[2], b[2]), max(d[3], b[3])), e[1], 2, tuple(d), b)
        E += [(tuple(d), "", 0, tuple(d), None) for k, d in enumerate(self.draw) if k not in used]
        # A small number right behind a word is its counter, not a control of its own.
        E.sort(key=lambda e: e[0][0])
        gone = set()
        for i, e in enumerate(E):
            if e[2] == 1 and re.fullmatch(r"[\d.,]{1,5}[kKmM]?\+?", e[1].strip()):
                h = e[0][3]-e[0][1]
                left = [j for j, q in enumerate(E) if j != i and j not in gone and q[2] and re.search(r"[^\W\d_]{2}", q[1]) and -2 <= e[0][0]-q[0][2] <= 1.3*max(h, 9*s)
                        and abs((q[0][1]+q[0][3]-e[0][1]-e[0][3])/2) < .5*max(h, q[0][3]-q[0][1])]
                if left:
                    j = max(left, key=lambda j: E[j][0][2])
                    q = E[j]
                    E[j] = ((q[0][0], min(q[0][1], e[0][1]), e[0][2], max(q[0][3], e[0][3])), q[1], q[2], q[3], q[4])
                    gone.add(i)
        E = [e for i, e in enumerate(E) if i not in gone]
        self.items = E
        self.boxes = np.array([e[0] for e in E], float).reshape(-1, 4)
        self.kind = np.array([e[2] for e in E])
        self.cx, self.cy = (self.boxes[:, 0]+self.boxes[:, 2])/2, (self.boxes[:, 1]+self.boxes[:, 3])/2
        self.groups = None

    @staticmethod
    def over(a, b):
        i = max(0, min(a[2], b[2])-max(a[0], b[0]))*max(0, min(a[3], b[3])-max(a[1], b[1]))
        return i/max(1e-6, min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1])))

    def lines(self):
        """Rows and columns: lists of element indices in reading order, as (axis, indices)."""
        if self.groups is not None:
            return self.groups
        G, B, s = [], self.boxes, self.s
        for ax in (0, 1):
            o = 1-ax
            size, mid = B[:, o+2]-B[:, o], (self.cy, self.cx)[ax]
            lead = B[:, o]
            seen = set()
            for i in np.argsort(B[:, ax]):
                if ax == 0:
                    m = np.abs(mid-mid[i]) < np.maximum(5*s, .3*np.minimum(size, size[i]))
                else:  # columns share the left edge or the centre
                    m = np.minimum(np.abs(lead-lead[i]), np.abs(mid-mid[i])) < 7*s
                k = np.flatnonzero(m)
                k = k[np.argsort(B[k, ax])]
                run = [k[0]]
                parts = []
                gaps = B[k[1:], ax]-B[k[:-1], ax+2]
                typical = np.median(gaps[gaps > -2]) if (gaps > -2).any() else 0
                for limit in (max(60*s if ax == 0 else 34*s, 3.2*max(typical, 0)+20*s), 1.7*max(typical, 6*s)+4*s, 130*s):
                    run = [k[0]]
                    for a, g in zip(k[1:], gaps):
                        if g > limit:
                            parts.append(run)
                            run = [a]
                        else:
                            run.append(a)
                    parts.append(run)
                for p in parts:
                    if i in p and len(p) > 1 and tuple(p) not in seen:
                        seen.add(tuple(p))
                        G.append((ax, p))
        self.groups = G
        return G

    def point(self, i):
        b = self.boxes[i]
        return int((b[0]+b[2])/2), int((b[1]+b[3])/2)


GENERIC = set("the a an this that button icon tab link label field box entry item option key arrow menu tile card checkbox heading control symbol cell row toggle small little big large "
              "taskbar toolbar radio list dropdown drop down one first last next previous click on select open press in at of directly immediately right left just top bottom upper lower "
              "image picture thumbnail logo element thing square round app tool switch text button's which is that's located sits sitting single whole entire bar".split())
WORDS = re.compile(r"[^\W_]+")


def fuzzy(a, b):
    """0 to 1, tolerant to a few wrong letters."""
    if a == b:
        return 1.
    if not a or not b:
        return 0.
    from difflib import SequenceMatcher
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


COLOURED = set("red orange yellow gold green teal turquoise blue purple violet pink black white gray grey dark light social media desktop formatting category".split())
DRAWABLE = set("sidebar menu panel window folder file home edge header footer column app tab list image picture message video tag card filter layer template arrow search".split())
SORTS = re.compile(r"(?:folder|file|result|categor(?:y|ie)|product|article|post|message|topic|command|word|letter|number|day|date|section|name|channel|repositor(?:y|ie)|thumbnail|video|card|chip|"
                   r"header|heading|column|swatch(?:e)?|colou?r|bookmark|favou?rite|program|shortcut|tag|suggestion|filter|social|media|template|layer)s?")
PLAIN = set("on at to from and with its very far main side sidebar navigation nav panel pane rail strip header footer page screen window app application browser desktop "
            "leftmost rightmost topmost bottommost lowest highest edge end corner column section area group active other another second third fourth middle center centre i you go use "
            "immediate immediately straight sitting single horizontal vertical formatting control element menus tabs buttons icons links entries items options".split())


def about_place(text):
    """False if no position rule can read the sentence, so the screen need not be analysed at all."""
    from .counting import parse
    text = " ".join(text.split())
    hide = QUOTE.sub(lambda m: " '"+re.sub(r"\w", "q", m["q"])+"' ", " "+text+" ")
    if any(p.search(t) for p in (REL, EDGE, CORNER, BETWEEN, INROW, ORDINAL) for t in (text, hide)):
        return True
    if re.search(r"\b(?:middle|cent(?:er|re)|left|right|top|bottom|upper|lower|corner|tray|hidden|overflow\w*|clock|time|date|calendar|swatch|palette|colou?r\w*|task ?bar)\b", text, re.I):
        return True
    return parse(text) is not None


class Position:
    """Answers ordinal, edge and neighbour instructions on one Layout."""
    def __init__(self, layout, symbols=None, match=None, pickers=None, image=None):
        """symbols(text) and match(text) return the box of a drawing named by a text, or None."""
        self.L, self.symbols, self.match, self.pickers, self.counter = layout, symbols, match, pickers, None
        self.image = image

    # ---- anchors -------------------------------------------------------------------------------------------------
    def anchors(self, phrase, whole=None):
        """Element-like boxes a phrase refers to, best first: (score, box, element index or None)."""
        L = self.L
        q = QUOTE.search(phrase)
        name = q["q"] if q else re.split(r",|\s(?:in|on|at|near|from|that|which|and)\s(?!the\s\w+$)", phrase)[0]
        key = clean(name)
        short = " ".join(w for w in key.split() if w not in GENERIC) or key
        out = []
        letter = dict(bold="b", italic="i", underline="u", strikethrough="s", fett="f", kursiv="k", unterstrichen="u").get(short)
        for i, e in enumerate(L.items):
            t = clean(e[1])
            if letter and t == letter:
                out.append((.95, e[0], i))
            if not t:
                continue
            for k, base in ((key, 1.), (short, .97)):
                if t == k:
                    out.append((base, e[0], i))
                elif len(k) >= 3 and f" {k} " in f" {t} ":
                    out.append((base*(.8+.15*len(k)/len(t)), e[0], i))
                elif len(k) >= 3 and 0 < len(t)-len(k) <= 2 and (t.endswith(k) or t.startswith(k)):
                    out.append((base*.9, e[0], i))
                elif len(k) >= 4 and fuzzy(k, t) >= .8:
                    out.append((base*.9*fuzzy(k, t), e[0], i))
        out.sort(key=lambda r: -r[0])
        if out and out[0][0] >= .9 or q and out:
            return [r for r in out if r[0] >= out[0][0]-.03][:5]
        if re.search(r"\bsearch\b", key):
            s = [r for r in ((.9, e[0], i) for i, e in enumerate(L.items) if re.search(r"\b(?:search|suche[n]?|find)\b", e[1], re.I))]
            if s:
                return s[:4]
        for f in (self.symbols, self.match):
            b = f(name) if f else None
            if b is not None:
                b = tuple(map(float, b))
                near = np.abs(L.cx-(b[0]+b[2])/2)+np.abs(L.cy-(b[1]+b[3])/2)
                i = int(near.argmin()) if len(near) else None
                return [(.85, L.items[i][0] if i is not None and near[i] < 14*L.s else b, i if i is not None and near[i] < 14*L.s else None)]
        return [r for r in out if r[0] >= .75][:3]

    # ---- neighbour -----------------------------------------------------------------------------------------------
    def neighbour(self, head, rel, tail):
        L, B, s = self.L, self.L.boxes, self.L.s
        rel = rel.lower()
        side = 0 if rel.startswith("left") else 1 if rel.startswith("right") else 2 if rel in ("above", "before") else 3 if rel.startswith("under") or rel in ("below", "beneath", "after") else 4
        noun = re.search(THING+r"\b", head, re.I)
        noun = noun["noun"] if noun else ""
        best = None
        found = self.anchors(tail)
        strip = re.search(r"\b(?:task ?bar|system tray)\b", head+" "+tail, re.I)
        if strip:
            low = [f for f in found if (f[1][1]+f[1][3])/2 > .94*L.h]
            if not low and re.search(r"\bstart\b", tail, re.I):
                k = np.flatnonzero((L.cy > .94*L.h) & (L.kind != 1))
                low = [(.9, L.items[k[L.cx[k].argmin()]][0], int(k[L.cx[k].argmin()]))] if len(k) else []
            found = low
        for score, a, i in found:
            # 'the radio button next to X': the drawing in front of the label.
            if side == 4 and i is not None and L.items[i][3] is not None and re.search(r"\b(?:radio|check ?box|toggle|switch|icon|arrow|symbol)", head, re.I) and score >= .85:
                d = L.items[i][3]
                return (int((d[0]+d[2])/2), int((d[1]+d[3])/2)), .8
            for d in ((side,) if side < 4 else (0, 1, 2, 3)):
                ax, sign = int(d > 1), (-1, 1)[d % 2]
                o = 1-ax
                gap = B[:, ax]-a[ax+2] if sign > 0 else a[ax]-B[:, ax+2]
                inter = np.minimum(B[:, o+2], a[o+2])-np.maximum(B[:, o], a[o])
                share = inter/np.maximum(1, np.minimum(B[:, o+2]-B[:, o], a[o+2]-a[o]))
                ok = (gap >= -3*s) & (share >= .4) & (gap <= (260*s if ax == 0 else 150*s))
                if i is not None:
                    ok[i] = False
                if strip:
                    ok &= L.cy > .94*L.h
                if not ok.any():
                    continue
                mid = np.abs((B[:, o]+B[:, o+2])/2-(a[o]+a[o+2])/2)
                lead = np.abs(B[:, o]-a[o])
                cost = np.maximum(gap, 0)/s+.35*np.minimum(mid, lead)/s
                if TEXTY.match(noun):
                    cost = cost+np.where(L.kind == 0, 30, 0)
                elif DRAWN.match(noun):
                    cost = cost+np.where(L.kind == 1, 40, 0)
                cost = np.where(ok, cost, np.inf)
                j = int(cost.argmin())
                c = cost[j]+(1-score)*60+(12 if side == 4 and ax else 0)
                if best is None or c < best[0]:
                    best = c, j
        return None if best is None else (L.point(best[1]), 1/(1+best[0]/60))

    # ---- control belonging to a labelled row ----------------------------------------------------------------------
    def in_row(self, noun, name, row):
        L, s = self.L, self.L.s
        A = [f for f in self.anchors(name) if f[0] >= .9 and f[2] is not None]
        if len(A) != 1:
            return None
        _, a, i = A[0]
        front = bool(re.match(r"radio|check", noun, re.I))
        if front and L.items[i][3] is not None:
            d = L.items[i][3]
            return (int((d[0]+d[2])/2), int((d[1]+d[3])/2)), .8
        if not front and not row:
            return None
        same = (np.abs(L.cy-(a[1]+a[3])/2) < .7*max(a[3]-a[1], 14*s)) & (L.kind == 0)
        same[i] = False
        k = np.flatnonzero(same)
        if front:
            k = k[(a[0]-L.boxes[k, 2] > -4*s) & (a[0]-L.boxes[k, 2] < 40*s)]
            return (L.point(int(k[L.boxes[k, 2].argmax()])), .8) if len(k) else None
        k = k[(L.boxes[k, 0] > a[2]-4*s) & (L.boxes[k, 0]-a[2] < 700*s)]
        if not len(k):
            return None
        return L.point(int(k[L.boxes[k, 0].argmin() if re.search("arrow|chevron|drop", noun, re.I) else L.boxes[k, 2].argmax()])), .6

    # ---- one of several equal names next to something ---------------------------------------------------------------
    def twin(self, head, rel, tail):
        """'the OneDrive entry above X': a visible name that occurs more than once."""
        L, s = self.L, self.L.s
        q = QUOTE.search(head)
        key = clean(q["q"]) if q else " ".join(w for w in clean(head).split() if w not in GENERIC and w not in PLAIN)
        if len(key) < 2:
            return None
        own = [i for i, e in enumerate(L.items) if clean(e[1]) == key]
        if len(own) < 2:
            return None
        A = [f for f in self.anchors(tail) if f[0] >= .9]
        if not A:
            return None
        rel, best = rel.lower(), None
        for _, a, j in A:
            for i in own:
                if i == j:
                    continue
                b = L.boxes[i]
                dx, dy = max(a[0]-b[2], b[0]-a[2], 0), max(a[1]-b[3], b[1]-a[3], 0)
                ok = dict(left=b[2] <= a[0]+4*s and dy < 12*s, right=b[0] >= a[2]-4*s and dy < 12*s, above=b[3] <= a[1]+4*s, before=b[3] <= a[1]+4*s).get(rel.split()[0], None)
                if ok is None:
                    ok = b[1] >= a[3]-4*s if re.match("under|below|beneath|after", rel) else True
                if ok:
                    c = (dx*1.5+dy)/s
                    if best is None or c < best[0]:
                        best = c, i
        return (L.point(best[1]), .8) if best and best[0] < 420 else None

    # ---- words inside one line --------------------------------------------------------------------------------------
    def in_line(self, rel, tail):
        """'the link left of 'next'' in a line that was read as 'previous | next | index'."""
        q = QUOTE.search(tail)
        key = (q["q"] if q else tail).casefold().strip()
        if len(key) < 2:
            return None
        for e in self.L.items:
            parts = [p.strip() for p in re.split(r"\s*[|·•»›>]\s*", e[1])]
            low = [p.casefold() for p in parts]
            if len(parts) < 2 or key not in low:
                continue
            j = low.index(key)+(-1 if rel.lower().startswith("left") else 1)
            if 0 <= j < len(parts) and parts[j]:
                x = e[1].find(parts[j])+len(parts[j])/2
                l, t, r, b = e[4] or e[0]
                return (int(l+(r-l)*x/max(1, len(e[1]))), int((t+b)/2)), .8
        return None

    # ---- between two others ----------------------------------------------------------------------------------------
    def between(self, first, second, noun):
        L, B, s = self.L, self.L.boxes, self.L.s
        best = None
        for sa, a, i in self.anchors(first):
            for sb, b, j in self.anchors(second):
                if a == b:
                    continue
                for ax in (0, 1):
                    o = 1-ax
                    lo, hi = (a, b) if a[ax] <= b[ax] else (b, a)
                    gap = hi[ax]-lo[ax+2]
                    off = min(abs((a[o]+a[o+2]-b[o]-b[o+2])/2), abs(a[o]-b[o]))
                    if gap < 4*s or off > 26*s or gap > (900*s if ax == 0 else 420*s):
                        continue
                    ok = (B[:, ax] >= lo[ax+2]-3*s) & (B[:, ax+2] <= hi[ax]+3*s)
                    mid = np.minimum(np.abs((B[:, o]+B[:, o+2]-a[o]-a[o+2])/2), np.abs(B[:, o]-a[o]))
                    ok &= mid < 24*s
                    ok[[k for k in (i, j) if k is not None]] = False
                    c = (2-sa-sb)*2+off/60/s+gap/900/s
                    if ok.any():
                        k = np.flatnonzero(ok)
                        middle = (lo[ax+2]+hi[ax])/2
                        v = np.abs((B[k, ax]+B[k, ax+2])/2-middle)/max(1, gap)+mid[k]/60/s
                        v = v+np.where(L.kind[k] == (0 if TEXTY.match(noun) else 1 if DRAWN.match(noun) else 9), .6, 0)
                        g = int(k[v.argmin()])
                        p = L.point(g)
                    else:  # nothing recognised: the middle of the gap
                        c += .4
                        p = (int((lo[0]+hi[0]+lo[2]+hi[2])/4) if ax else int((lo[2]+hi[0])/2), int((lo[3]+hi[1])/2) if ax else int((lo[1]+hi[1]+lo[3]+hi[3])/4))
                    if best is None or c < best[0]:
                        best = c, p
        return best and (best[1], float(1/(1+best[0])))

    # ---- corners -------------------------------------------------------------------------------------------------
    def corner(self, v, h, noun, rest):
        L, B, s = self.L, self.L.boxes, self.L.s
        if not len(B):
            return None
        x, y = 0 if h == "left" else L.w, 0 if v in ("top", "upper") else L.h
        ok = np.ones(len(B), bool)
        if DRAWN.match(noun):
            ok = L.kind != 1
        elif re.match("link|text|label", noun):
            ok = L.kind != 0
        d = np.hypot((L.cx-x)/1., (L.cy-y)*1.)
        d = np.where(ok, d, np.inf)
        i = int(d.argmin())
        return (L.point(i), .6 if d[i] < 160*s else .3) if np.isfinite(d[i]) else None

    # ---- counting ------------------------------------------------------------------------------------------------
    def count(self, n, axis, back, noun, rest):
        """n-th element (negative from the end) of the row or column that fits the description best."""
        self.trace = []
        L, B, s = self.L, self.L.boxes, self.L.s
        rest = rest or ""
        low = rest.lower()
        W, H = L.w, L.h
        heads = []
        plain = re.sub(r"\b(?:left|right|top|bottom|upper|lower|side|main|page|screen|window)\b", " ", low)
        if QUOTE.search(rest) or any(w not in GENERIC and w not in ("sidebar", "bar", "strip", "panel", "pane", "navigation", "toolbar", "taskbar", "header", "footer", "column", "section", "group",
                                     "grid", "ribbon", "rail", "nav", "area", "corner", "side", "tabs", "icons", "buttons", "links", "items", "entries", "options", "menu", "browser") for w in WORDS.findall(plain)):
            heads = self.anchors(rest)
        best = None
        for ax, G in L.lines():
            if axis is not None and ax != axis:
                continue
            k = [i for i in G]
            if DRAWN.match(noun):
                k = [i for i in k if L.kind[i] != 1]
            elif TEXTY.match(noun):
                k = [i for i in k if L.kind[i] != 0 or not L.items[i][1] and noun.lower().startswith(("tab", "entr", "item", "option"))]
            if n == "middle":
                if len(k) != 3:
                    continue
            elif len(k) < max(2, n+1 if n >= 0 else -n):
                continue
            b = B[k]
            l, t, r, u = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
            cx, cy = (l+r)/2/W, (t+u)/2/H
            c = 0.
            size = (b[:, 3]-b[:, 1])
            gaps = b[1:, ax]-b[:-1, ax]
            self.trace.append(None)
            c += .5*min(2., np.std(gaps)/max(1, np.mean(np.abs(gaps)))) + .4*min(2., np.std(size)/max(1, size.mean()))
            c -= .12*min(len(k), 8)
            long = np.mean([len(L.items[i][1]) > 28 for i in k])
            if re.match("tab|menu|button|chip|icon", noun, re.I):
                c += 1.5*long
            if re.match("tab|menu", noun, re.I):
                c += 1.2*cy+(1.5 if ax else 0)
            said = " ".join(L.items[i][1] for i in k).lower()
            if re.match("menu", noun, re.I) and re.search(r"menu ?bar|top", low+" menu bar" if not low else low):
                c -= 1.5*min(1, len(re.findall(r"\b(?:file|edit|view|insert|format|tools|help|window|datei|bearbeiten|ansicht|hilfe|extras|fenster)\b", said))/3)
            if re.search(r"side ?(?:bar|menu|panel)|rail|navigation pane", low) and ax == 1:
                c += 3*max(0, min(cx, 1-cx)-.13)
            if re.search(r"task ?bar", low):
                c += 0 if cy > .95 and ax == 0 else 9
            if re.search(r"title ?bar", low):
                c += 25*max(0, cy-.04)
            if re.search(r"tab ?(?:bar|strip|row)|browser tabs?", low):
                c += 8*max(0, cy-.06)
            if re.search(r"tool ?bar|ribbon|header|menu ?bar|nav(?:igation)? ?bar|top bar|address bar", low) and not re.search(r"left|right|bottom|side", low):
                c += 5*max(0, cy-.08)
            if re.search(r"footer|status ?bar|bottom", low):
                c += 5*max(0, .93-cy)
            if re.search(r"\b(?:top|upper)\b", low) and not re.search(r"tab", low):
                c += 4*max(0, cy-.07)
            if re.search(r"\bleft\b|side ?(?:bar|menu)|rail", low) and "right" not in low:
                c += 5*max(0, cx-.1)
            if re.search(r"\bright\b", low):
                c += 5*max(0, .9-cx)
            if re.search(r"\b(?:main|center|centre|middle)\b", low):
                c += 2*abs(cx-.5)
            if heads:
                d = []
                for q, a, i in heads:
                    if i in k:
                        k2 = [j for j in k if j != i]
                        d.append((.15 if ax == 1 and k[0] == i else .5, k2 if ax == 1 and k[0] == i else k))
                        continue
                    dx = max(0, a[0]-r, l-a[2])/s
                    dy = max(0, t-a[3])/s if t >= a[1] else 200+max(0, a[1]-t)/s
                    d.append(((dx*1.5+dy)/90, k))
                m = min(d, key=lambda v: v[0])
                c += min(6, m[0])-.6
                k = m[1]
                if ax == 1 and len(k) > 2:  # the list ends at the next heading
                    e = [B[k[0], 1]] if m[0] == .15 else []
                    stop = next((q for q in range(1, len(k)) if re.fullmatch(r"[A-ZÄÖÜ &]{4,}", L.items[k[q]][1].strip()) and not re.fullmatch(r"[A-ZÄÖÜ &]{4,}", L.items[k[0]][1].strip())), None)
                    k = k[:stop]
                if n != "middle" and len(k) < max(1, n+1 if n >= 0 else -n) or n == "middle" and len(k) != 3:
                    continue
            order = k[::-1] if back else k
            j = order[1 if n == "middle" else n]
            self.trace[-1] = (round(c, 2), ax, [L.items[i][1][:12] or "*" for i in k], j)
            if best is None or c < best[0]:
                best = c, j
        return None if best is None or best[0] > 5 else (L.point(best[1]), float(1/(1+np.exp(best[0]-1))))

    def learned(self, text):
        """Counting by the trained row picker."""
        from . import counting
        q = counting.parse(text)
        if q is None or self.named_head(re.sub(r"[^\w' ]", " ", q["before"]+(" "+q["noun"] if q["far"] else ""))) or re.match("arrow|chevron", q["noun"]) and q["edge"] or re.search(r"\b(?:side ?bar|panel|menu|toolbar)\b", q["adj"]) and q["edge"]:
            return None
        f = self.below_heading(q)
        if f is not None:
            return self.L.point(f), .8, "count"
        if self.counter is None:
            self.counter = counting.Counter(self, self.image)
        f = counting.answer(self.pickers, self.counter, text)
        return None if f is None else (self.L.point(f[0]), f[1], "count")

    def below_heading(self, q):
        """n-th entry of the list under a heading that the sentence names, or None."""
        L, B, s = self.L, self.L.boxes, self.L.s
        if q["axis"] == 0 or q["n"] == "middle" or q["n"] < 0 or q["prep"] in ("above", "next to", "beside", "near") or re.search(r"\b(?:row|bar|toolbar|table|page|screen)\b", q["rest"], re.I) or re.match(r"tab|menu|button|thumb|image|picture|photo|icon|tile", q["noun"]):
            return None
        low = lambda t: {w[:-1] if len(w) > 4 and w.endswith("s") else w for w in clean(t).split()}
        quoted = QUOTE.search(q["rest"])
        if quoted:
            want = low(quoted["q"])
        else:
            want = {w for w in low(q["adj"]+" "+re.sub(r"\b(?:list|section|group|menu|box|card|panel|heading|area|column|results?)\b", " ", q["rest"].lower()))
                    if w not in GENERIC and w not in PLAIN and w not in COLOURED and len(w) > 2}
        if not want or q["size"]:
            return None
        heads = [i for i, e in enumerate(L.items) if L.kind[i] != 0 and len(low(e[1])) <= len(want)+2 and want <= low(e[1])]
        best = None
        for i in heads:
            a = L.items[i][4]
            h = a[3]-a[1]
            k = np.flatnonzero((B[:, 1] > a[3]-3*s) & (B[:, 0] > a[0]-26*s) & (B[:, 0] < a[0]+70*s) & (L.kind != 0))
            k = k[np.argsort(B[k, 1])]
            if len(k) < 2 or B[k[0], 1]-a[3] > 90*s:
                continue
            # One entry per row, the one whose left edge is most common.
            lead = np.median(B[k[:6], 0])
            rows = []
            for j in k:
                if rows and B[j, 1] < B[rows[-1], 3]-.3*(B[rows[-1], 3]-B[rows[-1], 1]):
                    if abs(B[j, 0]-lead) < abs(B[rows[-1], 0]-lead):
                        rows[-1] = j
                else:
                    rows.append(j)
            pitch = np.median(np.diff([L.cy[j] for j in rows[:7]])) if len(rows) > 2 else 60*s
            run = [rows[0]]
            up = lambda j: bool(re.fullmatch(r"[^a-zäöü]{4,}", L.items[j][1].strip()) and re.search(r"[A-ZÄÖÜ]{3}", L.items[j][1]))
            size = lambda j: L.items[j][4][3]-L.items[j][4][1]
            for j in rows[1:]:
                gap = L.cy[j]-L.cy[run[-1]]
                new = up(j) and not up(rows[0]) or size(j) > 1.25*np.median([size(x) for x in run]) and size(j) > .85*h and gap > 1.25*pitch
                if gap > 1.9*pitch+6*s or new:
                    break
                run.append(j)
            n = q["n"]
            if q["back"] and n >= 0:
                n = -1-n
            if len(run) < 2 or (n >= len(run) if n >= 0 else -n > len(run)):
                continue
            c = (B[rows[0], 1]-a[3])/s+(0 if low(L.items[i][1]) == want else 40)
            if best is None or c < best[0]:
                best = c, int(run[n])
        return best and best[1]

    def named_head(self, head):
        """True if the words before a place already describe the target itself ('the floppy disk icon', "the 'Format' box")."""
        if re.search(r"'q", head):
            return True
        if re.search(r"\b(?:left|right|up|down|back|forward)(?:ward)?[- ](?:pointing )?(?:arrow|chevron|triangle)|\bapp icon\b", head, re.I):
            return True
        m = re.search(r"\b([\w-]+) (?:icon|symbol|logo|button)\b", clean(head))
        if m and m[1] not in COLOURED and (m[1] in DRAWABLE or m[1] not in GENERIC and m[1] not in PLAIN):
            return True
        return any(w not in GENERIC and w not in PLAIN and not re.fullmatch(SORTS, w) for w in WORDS.findall(clean(head)))

    # ---- the Windows taskbar and colour palettes ---------------------------------------------------------------------
    def tray(self, text):
        """'show the hidden tray icons', 'open the clock': fixed places at the right end of a taskbar."""
        L, s = self.L, self.L.s
        hidden = re.search(r"\b(?:hidden|overflow(?:ing)?|more|other|remaining) (?:system |notification |background |tray |taskbar |task bar )*(?:icons?|symbols?|apps?)\b.*|\btray (?:arrow|chevron|overflow)\b", text, re.I)
        hidden = hidden and re.search(r"tray|task ?bar|hidden|overflow|notification area", text, re.I)
        clock = re.search(r"\b(?:clock|date and time|time and date|calendar (?:flyout|panel|popup))\b", text, re.I) and not re.search(r"\bicon\b|alarm|stopwatch", text, re.I)
        if not (hidden or clock):
            return None
        low = np.flatnonzero((L.cy > .955*L.h) & (L.cx > .7*L.w))
        time = [i for i in low if re.search(r"\d{1,2}[:.]\d\d", L.items[i][1])]
        if not time:
            return None
        if clock and not hidden:
            i = time[-1]
            return L.point(int(i)), .8, "tray"
        k = [int(i) for i in low if L.kind[i] != 1 and L.cx[i] < L.cx[time[0]]]
        k.sort(key=lambda i: -L.cx[i])
        run = []
        for i in k:  # neighbours from the clock to the left without a wide gap
            if run and L.boxes[run[-1], 0]-L.boxes[i, 2] > 46*s:
                break
            run.append(i)
        return (L.point(run[-1]), .7, "tray") if len(run) >= 3 else None

    def swatch(self, text):
        """'the yellow swatch in the top row of the color palette'"""
        m = re.search(r"\b(?P<c>light |dark )?(?P<h>red|orange|yellow|gold|green|teal|turquoise|blue|purple|violet|pink|black|white|gr[ae]y|brown)\b(?: colou?r(?:ed)?)? (?:swatch|circle|dot|square|field|box|tile|patch|button|colou?r)\b", text, re.I)
        if not m or not re.search(r"swatch|palette|colou?r", text, re.I) or self.image is None:
            return None
        L, s = self.L, self.L.s
        from .counting import HUES
        a = np.asarray(self.image.convert("HSV"), np.int16)
        h = m["h"].lower()
        out, flat = [], []
        P = L.draw
        for i, d in enumerate(P):
            w, t = d[2]-d[0], d[3]-d[1]
            if not (9*s <= min(w, t) and max(w, t) <= 64*s and .7 < w/t < 1.45):
                continue
            x, y, r = (d[0]+d[2])/2, (d[1]+d[3])/2, min(w, t)*.3
            p = a[int(y-r):int(y+r)+1, int(x-r):int(x+r)+1].reshape(-1, 3)
            if not len(p) or p.std(0)[2] > 26:
                continue
            c = np.median(p, 0)
            if h in HUES:
                f = 1-abs((c[0]*360/255-HUES[h][0]+180) % 360-180)/40 if c[1] > 60 and c[2] > 50 else -1
            else:
                f = dict(black=1-c[2]/60, white=(c[2]-200)/55-c[1]/60, gray=1-c[1]/40-abs(c[2]-128)/110, grey=1-c[1]/40-abs(c[2]-128)/110, brown=1-abs(c[0]*360/255-22)/20-abs(c[2]-120)/120).get(h, -1)
            # A palette has many equal neighbours in its row.
            row = (np.abs((P[:, 1]+P[:, 3])/2-y) < 5*s) & (np.abs((P[:, 2]-P[:, 0])-w) < 6*s)
            flat.append((x, y, w))
            if f > .3 and row.sum() >= 4:
                out.append((f, x, y, w))
        out = [o[:3] for o in out if sum(abs(q[1]-o[2]) < 5*s and abs(q[2]-o[3]) < 5*s for q in flat) >= 5]
        if not out:
            return None
        ys = sorted({round(o[2]/(10*s)) for o in out})
        if re.search(r"\b(?:top|first|upper) row\b", text, re.I):
            out = [o for o in out if round(o[2]/(10*s)) <= ys[0]+1]
        elif re.search(r"\b(?:bottom|last|lower|second) row\b", text, re.I):
            out = [o for o in out if round(o[2]/(10*s)) >= ys[-1]-1]
        f, x, y = max(out)
        return (int(x), int(y)), .7, "swatch"

    def locate(self, text):
        """(point, confidence, kind) or None."""
        text = " ".join(text.split())
        f = self.tray(text) or self.swatch(text)
        if f:
            return f
        if self.pickers is not None:
            f = self.learned(text)
            if f is not None:
                return f
        hide = QUOTE.sub(lambda m: " '"+re.sub(r"\w", "q", m["q"])+"' ", " "+text+" ")
        m = ORDINAL.search(hide)
        if m and not self.named_head(hide[:m.start()].rsplit(",", 1)[0] if "," in hide[:m.start()] else "") and not re.search(r"\b(?:first|last) (?:sound|time|name|commit|modified)\b", hide, re.I):
            o = m["ord"].lower().replace("-", " ")
            n = -2 if o in ("penultimate", "second last", "second to last", "2nd to last", "2nd last", "next to last") else -3 if o in ("third last", "third to last", "3rd to last", "3rd last") else -1 if o == "last" else NUM.get(o)
            if n is not None:
                noun = m["noun"]
                rest = text[-(len(hide.strip())-hide.strip().find(m["rest"])):] if m["rest"] and m["rest"] in hide and "q" in m["rest"] and len(hide.strip()) == len(text) else (m["rest"] or "")
                if "'" in (m["rest"] or "") and QUOTE.search(text):
                    rest = re.sub(r"'q[q\W]*'", lambda _: "'"+QUOTE.search(text)["q"]+"'", m["rest"])
                side = m["side"] or (SIDE2.search(hide) or [None, None])[1]
                side = side and side.lower()
                back = side in ("right", "bottom", "end")
                axis = 0 if side in ("left", "right") else 1 if side in ("top", "bottom") else None
                low = rest.lower()
                if side:
                    rest = SIDE2.sub(" ", rest)
                if axis is None:
                    if re.search(r"\b(?:task ?bar|tool ?bar|tab ?bar|tab ?strip|ribbon|menu ?bar|title ?bar|row|header|nav(?:igation)? ?bar|status ?bar|top bar|bottom bar|breadcrumb\w*|footer)\b", low):
                        axis = 0
                    elif re.search(r"\b(?:side ?(?:bar|menu|panel)|list|column|drop-?down|rail|table of contents|categories|results)\b", low):
                        axis = 1
                    elif TALL.match(noun) and not re.match("tab|menu$", noun, re.I):
                        axis = 1
                    elif re.match(r"tab|menu", noun, re.I):
                        axis = 0
                f = self.count(n, axis, back, noun, rest)
                if f is None and axis is not None and not side:
                    f = self.count(n, 1-axis, back, noun, rest)
                if f:
                    return f[0], f[1], "count"
        noun = re.search(THING+r"\b", hide, re.I)
        noun = noun["noun"] if noun else ""
        m = BETWEEN.search(text)
        if m:
            f = self.between(m["a"], m["b"], noun)
            if f:
                return f[0], f[1], "between"
        m = re.search(r"\b(?:middle|center|centre)\s+(?:one\s+)?(?:of the (?:three|3|five|5)\s+)?(?P<rest>.+)", hide, re.I)
        if m and not REL.search(hide) and re.search(THING, m["rest"], re.I):
            k = re.search(THING, m["rest"], re.I)["noun"]
            f = self.count("middle", None, False, k, re.sub(r"^.*?\b(?:at|in|on|of)\b", "", m["rest"]) if re.search(r"\b(?:at|in|on|of)\b", m["rest"]) else "")
            if f:
                return f[0], f[1]*.8, "count"
        m = INROW.search(text)
        if m and not REL.search(hide) and (m["row"] or re.match("radio|check", m["noun"], re.I)):
            f = self.in_row(m["noun"], m["name"], bool(m["row"]))
            if f:
                return f[0], f[1], "row"
        m, e = REL.search(hide), EDGE.search(hide)
        if m and not (e and e.start() < m.end("rel") and e.end() > m.start("rel")):
            head = hide[:m.start()]
            at = hide.strip().find(m["tail"].strip())
            tail = m["tail"]
            if QUOTE.search(text[max(0, m.start()-1):]):
                tail = re.sub(r"'q[q\W]*'", lambda _: "'"+QUOTE.search(text[max(0, m.start()-1):])["q"]+"'", tail)
            if self.named_head(hide[:m.start()]):
                f = self.twin(text[:max(0, m.start()-1)], m["rel"], tail)
                return f and (f[0], f[1], "neighbour")
            f = self.in_line(m["rel"], tail) if re.match("left|right", m["rel"], re.I) else None
            f = f or self.neighbour(head, m["rel"], tail)
            if f:
                return f[0], f[1], "neighbour"
        m = CORNER.search(hide)
        if m and (not m["rest"] or re.search(r"\b(?:screen|window|page|display|desktop|corner)\b", m["rest"], re.I)) and "corner" in hide and noun:
            f = None if self.named_head(hide[:m.start()]) else self.corner(m["v"].lower(), m["h"].lower(), noun, m["rest"] or "")
            if f:
                return f[0], f[1], "corner"
        m = EDGE.search(hide)
        if m:
            e = m["edge"].lower()
            noun = re.search(THING+r"\b", hide, re.I)
            if noun and not self.named_head(hide[:m.start()]):
                rest = hide[m.end():]
                axis = 0 if re.search("left|right", e) else 1
                f = self.count(0, axis, bool(re.search("right|bottom|lower|lowest", e)), noun["noun"], rest+" "+(hide[:m.start()] if m.start() else ""))
                if f:
                    return f[0], f[1]*.8, "edge"
        return None
