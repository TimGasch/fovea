"""Counting instructions ('the third tab', 'the lower of the two icons in the footer'): parser, candidate rows and columns, features and a small
network that picks the right row (EXP-157). Trained from scratch on written examples."""
import re
import numpy as np
import torch
from .weights_io import load as load_weights
from torch import nn
from .layout import DRAWN, NUM, QUOTE, TALL, TEXTY, THING, WORDS, clean

COUNTS = dict(two=2, three=3, four=4, five=5, six=6, seven=7, eight=8, nine=9, ten=10, **{str(i): i for i in range(2, 13)})
O = r"(?P<ord>(?:second|third|2nd|3rd|next)[- ](?:to[- ])?last|penultimate|last|final|"+"|".join(NUM)+")"
E = r"(?P<edge>left-?most|right-?most|top-?most|bottom-?most|upper-?most|lower-?most|lowest|highest|left(?:-hand)?|right(?:-hand)?|upper|lower|top|bottom|middle|center|centre|central)"
NOUN = THING.replace("(?P<noun>", "(?P<noun>tags?|suggestions?|filters?|templates?|layers?|headlines?|stories|story|photos?|pictures?|thumbnails?|banners?|pins?|keywords?|covers?|choices|choice|sources?|"
                     r"elements?|questions?|boxes|squares?|circles?|dots?|bars?|cookies?|languages?|steps?|pages?|events?|contacts?|songs?|tracks?|swatches|logos?|flags?|stars?|")
FILL = r"(?:(?!from\b|in\b|on\b|of\b|at\b|under\b|below\b|above\b|and\b|between\b)[\w'’/&+-]+\s+){0,4}?"
SIDE = r"(?:,?\s+(?:counting\s+|counted\s+)?from\s+(?:the\s+)?(?P<side>left|right|top|bottom|end))?"
REST = r"(?:,?\s+(?:that (?:is|are)\s+)?(?P<prep>in|on|of|at|inside|within|along|under|underneath|below|beneath|above|from|next to|beside|with|near)\s+(?:the\s+)?(?P<rest>.+))?"
P_OF = re.compile(r"\b(?:"+O+"|"+E+r")(?:\s+one)?\s+of\s+(?:the\s+|these\s+|those\s+)?(?:(?P<m>"+"|".join(COUNTS)+r")\s+)?(?P<adj>"+FILL+")"+NOUN+r"\b"+SIDE+REST, re.I)
P_ORD = re.compile(r"\b"+O+r"\s+(?P<adj>"+FILL+")"+NOUN+r"\b"+SIDE+REST, re.I)
P_EDGE = re.compile(r"^(?:click |press |open |select |on |the )*"+E+r"\s+(?P<adj>"+FILL+")"+NOUN+r"\b"+REST, re.I)
P_FAR = re.compile(r"^(?:the )?(?P<adj>"+FILL+")"+NOUN+r"\b\s+(?:that is |which is |located |sitting )?(?:(?:furthest|farthest) (?:to the )?|(?:at|on|to) the (?:very |far |extreme |outer )?|very |far )(?P<edge>left|right|top|bottom)"
                   r"(?:\s*-?(?:hand)?\s+(?:end|edge|side))?\b(?!\s+(?:corner|side ?bar|panel|column|pane|toolbar|menu|navigation|rail|row|header|bar))(?:\s+(?P<prep>of|in|on)\s+(?:the\s+)?(?P<rest>.+))?$", re.I)
BACK = ("right", "bottom", "end", "lower")
FLAGS = dict(left=r"\bleft", right=r"\bright", top=r"\b(?:top|upper|header|title ?bar|tab ?strip)\b", bottom=r"\b(?:bottom|lower|footer|status ?bar)\b", middle=r"\b(?:middle|cent(?:er|re)|main)\b",
             sidebar=r"side ?(?:bar|menu|panel)|rail|navigation pane|activity bar", toolbar=r"tool ?bar|ribbon|command bar|formatting", taskbar=r"task ?bar|\bdock\b", tray=r"\btray\b|notification area",
             menubar=r"menu ?bar", header=r"header|top bar|nav(?:igation)?(?: bar)?\b|top menu", footer=r"footer", tabs=r"\btabs?\b", row=r"\brow\b", column=r"\bcolumn\b", list=r"\blist\b|results|ranking", table=r"\btable\b|grid",
             popup=r"pop-?up|dialog|banner|cookie|notice", panel=r"panel|pane\b|box\b|card\b|section|group", page=r"\bpage\b|screen", window=r"window")
NOUNS = dict(tab=r"^tabs?$", button=r"^button", icon=r"^(?:icon|symbol|logo|arrow|tool|pin|star|flag|dot)", entry=r"^(?:entr|item|option|command|choice|suggestion|source|setting)", link=r"^link", menu=r"^menu", field=r"^(?:field|box|search)",
             image=r"^(?:image|picture|photo|thumbnail|tile|card|video|cover|avatar|banner)", text=r"^(?:head|article|stor|post|topic|result|message|file|folder|name|label|word|keyword|categor|section|question)", tag=r"^(?:tag|chip|filter|categor)",
             row=r"^(?:row|line)", colour=r"^(?:swatch|colou?r)", check=r"^(?:check|radio|switch|toggle|slider)", key=r"^(?:key|letter|number|day|date|cell)")


def parse(text):
    """Query of a counting instruction, or None: n, back, axis, size, noun, prep, rest, adj."""
    s = " ".join(text.split())
    hide = QUOTE.sub(lambda m: "'"+re.sub(r"\w", "q", m["q"])+"'", s)
    if len(hide) != len(s) or re.search(r"\bbetween\b.+\band\b", hide, re.I):
        if re.search(r"\bbetween\b.+\band\b", hide, re.I):
            return None
    q = None
    m = P_OF.search(hide)
    if m and m["edge"] and not m["m"] and not re.search(r"\bone\s+of\b", m[0], re.I):
        m = None  # 'left of the search box' is a neighbour, not a count
    m = m or P_ORD.search(hide)
    if m is None and not re.search(r"\b(?:directly|immediately|just|right) (?:to the )?(?:left|right|above|below|under)\b", hide, re.I):
        m = P_EDGE.search(hide) or P_FAR.search(hide)
    if m is None:
        return None
    far = m.re is P_FAR
    if far and (m["prep"] or "").lower() == "of" and not re.search(r"\b(?:far|very|end|edge|side|furthest|farthest|extreme|outer)\b", hide[m.start("noun"):m.start("prep")], re.I):
        return None  # 'to the right of X' is a neighbour
    g = m.groupdict()
    n, back, axis = 0, False, None
    side = (g.get("side") or "").lower()
    if not side:
        x = re.search(r"\bfrom the (left|right|top|bottom)\b", hide, re.I)
        side = x[1].lower() if x else ""
    if g.get("ord"):
        o = g["ord"].lower().replace("-", " ")
        n = -2 if o in ("penultimate", "second last", "second to last", "2nd to last", "2nd last", "next to last") else -3 if o in ("third last", "third to last", "3rd to last", "3rd last") else -1 if o in ("last", "final") else NUM.get(o, 0)
        if side:
            axis, back = int(side in ("top", "bottom")), side in BACK
            if side == "end":
                axis = None
    else:
        e = g["edge"].lower().replace("-", "")
        if re.match("mid|cent", e):
            n = "middle"
        else:
            axis = int(bool(re.match("top|bottom|upper|lower|lowest|highest", e)))
            back = bool(re.match("right|bottom|lower|lowest", e))
    rest = g.get("rest") or ""
    if rest:
        at = hide.find(rest, m.start("rest")) if m.start("rest") >= 0 else -1
        rest = s[at:at+len(rest)] if at >= 0 and len(hide) == len(s) else rest
    adj = clean(g.get("adj") or "")
    before = clean(hide[:m.start()])
    if far:  # words in front of the noun already describe the target: 'the moon icon at the top'
        before = (before+" "+" ".join(w for w in adj.split() if w not in HUES and w not in ("black", "white", "gray", "grey", "dark", "light"))).strip()
    size = COUNTS.get((g.get("m") or "").lower())
    return dict(n=n, back=back, axis=axis, size=size, noun=g["noun"].lower(), prep=(g.get("prep") or "").lower(), rest=re.sub(r"\bfrom the (?:left|right|top|bottom)\b", " ", rest), adj=adj, before=before, edge=bool(g.get("edge")), far=far, text=hide.lower())


HUES = dict(red=(0,), orange=(28,), yellow=(55,), gold=(48,), green=(120,), teal=(178,), turquoise=(178,), blue=(212,), purple=(275,), violet=(275,), pink=(325,))


class Counter:
    def __init__(self, position, image=None):
        self.P, self.L, self.image, self.rgb = position, position.L, image, None
        self.C = None

    def candidates(self):
        """Rows and columns with all their elements, only drawings or only labelled ones: (axis, tuple of elements, variant)."""
        if self.C is None:
            seen, out, K = set(), [], self.L.kind
            for ax, g in self.L.lines():
                for v, k in ((0, g), (1, [i for i in g if K[i] != 1]), (2, [i for i in g if K[i] != 0])):
                    key = ax, tuple(k)
                    if len(k) >= 2 and key not in seen:
                        seen.add(key)
                        out.append((ax, key[1], v))
            B = self.L.boxes
            self.C = out
            G = np.zeros((len(out), 22), np.float32)
            s, W, H = self.L.s, self.L.w, self.L.h
            for i, (ax, k, v) in enumerate(out):
                b = B[list(k)]
                l, t, r, u = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
                w, h = b[:, 2]-b[:, 0], b[:, 3]-b[:, 1]
                step = np.diff((b[:, ax]+b[:, ax+2])/2)
                gap = b[1:, ax]-b[:-1, ax+2]
                kk = K[list(k)]
                tl = np.array([len(self.L.items[j][1]) for j in k])
                G[i] = (ax, l/W, t/H, r/W, u/H, (l+r)/2/W, (t+u)/2/H, len(k)/10, min(len(k), 5)/5, np.std(step)/max(1, np.mean(np.abs(step))), np.std(gap)/max(8*s, np.mean(np.abs(gap))),
                        np.std(h)/max(1, h.mean()), np.std(w)/max(1, w.mean()), np.log(max(1, w.mean())/s/30), np.log(max(1, h.mean())/s/20), np.clip(np.mean(gap)/s/50, -1, 5), (kk == 0).mean(), (kk == 1).mean(), (kk == 2).mean(),
                        min(3, tl.mean()/15), (tl > 28).mean(), v/2)
            self.G = G
        return self.C, self.G

    def colour(self, k, name):
        """Share of coloured pixels with the named hue in the elements."""
        if self.image is None:
            return 0.
        if self.rgb is None:
            self.rgb = np.asarray(self.image.convert("HSV"), np.int16)
        best = []
        for i in k[:12]:
            l, t, r, b = [int(v) for v in self.L.boxes[i]]
            p = self.rgb[max(0, t-3):b+3, max(0, l-3):r+3].reshape(-1, 3)
            if not len(p):
                continue
            hue = p[:, 0]*360/255
            d = np.abs((hue-HUES[name][0]+180) % 360-180)
            best.append(float(((d < 24) & (p[:, 1] > 70) & (p[:, 2] > 60)).mean()))
        return float(np.mean(best)) if best else 0.

    def features(self, q):
        """(X, chosen element per candidate, valid mask)."""
        C, G = self.candidates()
        if not C:
            return None
        L, B, s, W, H = self.L, self.L.boxes, self.L.s, self.L.w, self.L.h
        whole = q["text"]
        rest = q["rest"].lower()
        near = rest+" "+q["adj"]
        F = {k: float(bool(re.search(p, near if k in ("left", "right", "top", "bottom", "middle") else whole))) for k, p in FLAGS.items()}
        N = {k: float(bool(re.search(p, q["noun"]))) for k, p in NOUNS.items()}
        plain = re.sub("|".join(FLAGS.values()), " ", rest)
        names = [w for w in WORDS.findall(plain) if len(w) > 2 and w not in ("the", "and", "with", "this", "that", "are", "row", "first", "second", "third", "bar", "area", "corner", "edge", "side", "part")]
        heads = self.P.anchors(q["rest"]) if q["rest"] and (names or QUOTE.search(q["rest"])) else []
        hue = next((h for h in HUES if re.search(rf"\b{h}\b", q["adj"]+" "+rest)), None)
        n = len(C)
        pick, ok = np.zeros(n, int), np.zeros(n, bool)
        D = np.zeros((n, 26), np.float32)
        for i, (ax, k, v) in enumerate(C):
            m = len(k)
            j = q["n"]
            if j == "middle":
                if m % 2 == 0:
                    continue
                j = m//2
            if q["axis"] is not None and ax != q["axis"] or (j >= m if j >= 0 else -j > m):
                continue
            ok[i] = True
            o = k[::-1] if q["back"] else k
            pick[i] = o[j]
            _, l, t, r, u, cx, cy = G[i, :7]
            d = D[i]
            d[0] = q["size"] is not None and m == q["size"]
            d[1] = q["size"] is not None and m != q["size"]
            d[2] = F["left"]*cx
            d[3] = F["right"]*(1-cx)
            d[4] = F["top"]*cy
            d[5] = F["bottom"]*(1-cy)
            d[6] = F["middle"]*abs(cx-.5)
            d[7] = (F["taskbar"] or F["tray"])*(1-cy)*5
            d[8] = F["sidebar"]*min(cx, 1-cx)*3
            d[9] = (F["header"] or F["menubar"] or F["toolbar"])*cy
            d[10] = F["footer"]*(1-cy)
            d[11] = float(ax == 1 and (F["sidebar"] or F["column"] or F["list"] or bool(TALL.match(q["noun"]))))
            d[12] = float(ax == 0 and (F["taskbar"] or F["toolbar"] or F["header"] or F["footer"] or F["menubar"] or F["row"] or N["tab"]))
            d[13] = G[i, 16]*float(bool(DRAWN.match(q["noun"])) or N["image"])
            d[14] = G[i, 17]*float(bool(DRAWN.match(q["noun"])))
            d[15] = G[i, 16]*float(bool(TEXTY.match(q["noun"])) or N["text"] or N["tag"])
            if heads:
                e = []
                for score, a, x in heads:
                    inside = x in k
                    gx = max(0, a[0]-r*W, l*W-a[2])/s
                    gy = (t*H-a[3])/s
                    below = gy if gy > -4 else 400
                    beside = gx if min(a[3], u*H)-max(a[1], t*H) > 0 else 400
                    e.append((min(6, (max(0, below)+1.5*gx)/60), min(6, beside/80), float(inside), min(6, max(0, (a[1]-u*H)/s if a[1] > t*H else 400)/60), float(inside and k[0] == x)))
                e = np.array(e)
                d[16:21] = e[:, 0].min(), e[:, 1].min(), e[:, 2].max(), e[:, 3].min(), e[:, 4].max()
                d[21] = 1
            d[22] = float(bool(names) and not heads)
            if hue:
                d[23] = self.colour(k, hue)
                d[24] = 1
            d[25] = float(q["prep"] in ("under", "below", "beneath", "underneath"))
        Q = np.array([q["axis"] is None, q["axis"] == 0, q["axis"] == 1, q["edge"], q["back"], q["n"] == "middle", q["n"] != "middle" and q["n"] < 0, 0 if q["n"] == "middle" else abs(q["n"])/5, q["size"] is not None]
                     + list(F.values())+list(N.values()), np.float32)
        return np.concatenate([G, D, np.repeat(Q[None], n, 0)], 1), pick, ok


class Picker(nn.Module):
    def __init__(self, inputs, width=96, drop=.2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(inputs))
        self.register_buffer("std", torch.ones(inputs))
        self.net = nn.Sequential(nn.Linear(inputs, width), nn.GELU(), nn.Dropout(drop), nn.Linear(width, width), nn.GELU(), nn.Dropout(drop), nn.Linear(width, 1))

    def forward(self, x):
        return self.net(((x-self.mean)/self.std).clamp(-6, 6))[..., 0]


def load(path):
    s = load_weights(path, map_location="cpu", weights_only=True)
    out = []
    for m in s["members"]:
        p = Picker(**s["config"])
        p.load_state_dict(m)
        out.append(p.eval())
    return out


@torch.inference_mode()
def answer(nets, counter, text):
    """(element, probability) or None. Rows that pick the same element share their probability."""
    q = parse(text)
    if q is None:
        return None
    f = counter.features(q)
    if f is None or not f[2].any():
        return None
    X, pick, ok = f
    x = torch.from_numpy(X[ok])
    p = torch.stack([n(x).softmax(0) for n in nets]).mean(0).numpy()
    e = pick[ok]
    total = {}
    for i, v in zip(e, p):
        total[int(i)] = total.get(int(i), 0)+float(v)
    # Nested boxes of one control also belong together.
    best = max(total, key=total.get)
    return best, total[best]
