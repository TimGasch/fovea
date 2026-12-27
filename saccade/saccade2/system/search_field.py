"""Search fields: a magnifier or a 'Search …' placeholder marks them, their name is often not on the screen."""
import json
import re
from difflib import SequenceMatcher
import numpy as np
from .bare_names import visible
from .icon_concepts import KEYS

SEARCH = KEYS.index("search")
FIELD = re.compile(r"\b(?:search|filter|find)\b.{0,40}\b(?:field|box|bar|input)\b|\b(?:field|box|bar|input)\b.{0,12}\b(?:search|filter)|\bsuch(?:feld|leiste|e)\b|^(?:the )?['\"]?search (?:in |the |for )?\w+['\"”]?$|^type here to search$", re.I)
# "next to the search field" names a neighbour, not the target.
BESIDE = re.compile(r"\b(?:next to|beside|left of|right of|above|below|under|near|between)\b.*(?:search|such)", re.I)
BUTTON = re.compile(r"\b(?:button|icon|symbol|magnif\w+|tab|link|menu)\b", re.I)
HOLDER = re.compile(r"^(?:\W|[qop]\b)*(?:search|suche|suchen|durchsuchen|type here to search|find a|find what|enter your search|microsoft search)\b", re.I)
QUOTED = re.compile(r"['\"„“‚‘]([^'\"„“‚‘’”]+)['\"“”‘’]")
FEATURES = 16


def wanted(text):
    return bool(FIELD.search(text)) and not BESIDE.search(text) and not BUTTON.search(text)


def marks(image, symbols, ocr):
    """Points (n, 2) and features (n, FEATURES - 2) of every mark on the screen; the last two depend on the sentence."""
    a = np.asarray(image.convert("L"), np.float32)
    h, w = a.shape
    p = symbols.scores()
    icons = [(b, float(q)) for b, q in zip(symbols.boxes, p[:, SEARCH] if len(p) else ()) if q >= .3]
    raw = [(b, q, "") for b, q in icons]+[(o[0], 0., o[1]) for o in ocr if HOLDER.search(o[1]) and len(o[1]) <= 45]
    points, feats, texts = [], [], []
    for b, q, t in raw:
        l, u, r, d = (int(round(float(v))) for v in b)
        x, y, s = (l+r)/2, (u+d)/2, max(8, d-u)

        def strip(x0, x1, y0, y1):
            c = a[max(0, int(y0)):min(h, int(y1)), max(0, int(x0)):min(w, int(x1))]
            return (float(c.std()), float(np.median(c))) if c.size else (99., -1.)
        right, left = strip(r+3, r+123, u, d), strip(l-123, l-3, u, d)
        # Colour of the possible field against the strips above and below it.
        up, down = strip(l, l+60, u-1.8*s, u-1.2*s), strip(l, l+60, d+1.2*s, d+1.8*s)
        ground = right[1]
        near = max((v for c, v in icons if abs((c[1]+c[3])/2-y) < s and 0 < min(abs(c[2]-l), abs(c[0]-r), abs((c[0]+c[2])/2-x)) < 90), default=0.) if t else 0.
        near_text = float(not t and any(HOLDER.search(o[1]) and abs((o[0][1]+o[0][3])/2-y) < s and -10 < o[0][0]-r < 60 for o in ocr))
        points.append((x, y))
        texts.append(t)
        feats.append([float(not t), q, near, near_text, right[0] < 4, left[0] < 4, min(1, abs(up[1]-ground)/20), min(1, abs(down[1]-ground)/20),
                      x/w, y/h, float(" - " in t), min(len(t), 45)/45, s/h*40, float(bool(re.search(r"\d|\?|\bresults?\b", t)))])
    return np.array(points, float).reshape(-1, 2), np.array(feats, float).reshape(-1, FEATURES-2), texts


def features(text, points, base, texts, old):
    q = QUOTED.search(text)
    name = (q[1] if q else text).casefold()
    named = float(q is not None or not re.search(r"\b(?:field|box|bar)\b", text, re.I))
    sim = [named*SequenceMatcher(None, name, t.casefold()).ratio() if t else 0. for t in texts]
    close = np.exp(-np.abs(points-np.array(old, float)).sum(1)/60) if len(points) else np.zeros(0)
    return np.column_stack([base, sim, close]) if len(points) else np.zeros((0, FEATURES))


class SearchField:
    """Linear scorer over marks. path: json with mean, scale, weights, bias, limit."""
    def __init__(self, path, image, symbols, ocr):
        m = json.load(open(path)) if isinstance(path, str) else path
        self.m = {k: np.array(v, float) for k, v in m.items() if k in ("mean", "scale", "weights", "bias")}
        self.limit, self.args, self.found = m["limit"], (image, symbols, ocr), None

    def find(self, text, old):
        """x, y, probability of the best mark or None."""
        if not wanted(text):
            return None
        q = QUOTED.search(text)
        if q and visible(q[1], self.args[2]):
            return None
        if self.found is None:
            self.found = marks(*self.args)
        P, B, T = self.found
        if not len(P):
            return None
        z = (features(text, P, B, T, old)-self.m["mean"])/self.m["scale"]@self.m["weights"]+self.m["bias"]
        i = int(z.argmax())
        return int(P[i, 0]), int(P[i, 1]), float(1/(1+np.exp(-z[i])))
