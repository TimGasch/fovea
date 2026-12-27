"""One small network weighs all hints for a symbol instruction: three symbol networks, the text-image network, place words, neighbour texts and the
earlier click (EXP-161)."""
import re
import numpy as np
import torch
from . import more_concepts, wording
from .aim import WEAK
from .colour import bonus as tint
from .layout import QUOTE, REL
from .matcher import wanted
from .place import bonus, cues, fits

TOP = 7
BY = re.compile(r"\b(?:in|on|of|inside|within|at|from)\s+(?:the\s+)?(?:(?:top|bottom|left|right|upper|lower|far|right-hand|left-hand)\s+(?:right |left )?(?:corner |side |end |edge )?(?:of|in)\s+(?:the\s+)?)?(?P<tail>['\"“‘„]?[\w].+)$", re.I)
INSIDE = re.compile(r"\b(?:of|in|on|inside|from) (?:the |a |an )?(?:[\w'’-]+ ){0,3}?(?:dialog(?:ue)?|window|box|field|panel|pane|banner|card|tile|group|section|popup|pop-up|editor|calculator|explorer|player|video|map|image|picture|toolbar|list|table|menu|notification|form|tab|row|strip|sidebar)\b", re.I)
PLACEWORD = set("top bottom left right upper lower corner side edge end center middle screen window page bar toolbar taskbar sidebar header footer menu panel area row column title address browser navigation main app application web website site".split())


class Fuse:
    def __init__(self, extended):
        """extended: the Extended of this screen; its networks and layout are reused."""
        self.E, self.memo = extended, {}

    def candidates(self, text, point, source, chosen, how):
        """Features of the best proposals of every hint, their points; the earlier click (point) and the present one (chosen) are always included."""
        from .extended import concept, look
        E = self.E
        A, M, T = E.symbols, E.more, E.match
        boxes = A.cut()[0]
        n = len(boxes)
        W, H = E.image.size
        s = max(1., H/1080)
        if not n:
            return None
        k = concept(text, wording.read if E.words else more_concepts.read)
        old = k is not None and k < more_concepts.OLD
        g = None if k is None else look(text, k) if E.looks else k
        cls = [] if g is None else [g] if isinstance(g, int) else list(g)
        pm = M.scores()
        a = A.scores()[:, cls].sum(1) if old else np.zeros(n)
        first, second = (A.first.scores()[:, cls].sum(1), A.second.scores()[:, cls].sum(1)) if old and hasattr(A, "first") else (np.zeros(n), np.zeros(n))
        b = pm[:, cls].sum(1) if cls else np.zeros(n)
        name = wanted(concept(text, str), E.ocr) or re.sub(r"^(?:the|a|an) ", "", concept(text, str).casefold())
        t, cos = np.zeros(n), np.zeros(n)
        if T is not None:
            z = T.similar(name)[1]
            scale = float(T.net.scale.exp().clamp(max=60))
            cos = z/scale
            t = np.exp(z-z.max())
            t = t/t.sum()
        place = np.zeros(n)+bonus(text, boxes, (W, H))
        colour = np.zeros(n)+(tint(text, A.cut()[1]) if A.colours else 0.)
        half = fits(text, boxes, (W, H))
        mid = (boxes[:, :2]+boxes[:, 2:])/2
        pick = set()
        for v in (a, b, t):
            if v.max() > 0:
                for w in (np.log(v+1e-6), np.log(v+1e-6)+.5*place+colour):
                    pick.update(np.argpartition(-w, min(TOP, n-1))[:TOP].tolist())
        for p in (point, chosen):
            d = np.abs(mid-np.asarray(p)).max(1)
            pick.add(int(d.argmin()))
        pick = np.array(sorted(pick))
        # Boxes of one control share their evidence.
        order = pick[np.argsort(-(a+b+t)[pick], kind="stable")]
        keep = []
        for i in order:
            if not any(np.abs(mid[i]-mid[j]).max() <= 6*s for j in keep):
                keep.append(int(i))
        keep = np.array(keep)
        near = (np.abs(mid[keep][:, None]-mid[None]) <= 6*s).all(2)
        most = lambda v: np.where(near, v[None], -np.inf).max(1)
        A1, B1, T1, C1 = most(a), most(b), np.where(near, t[None], 0).sum(1), most(cos)
        F1, S1 = most(first), most(second)
        other = most(-pm[:, -1])*-1
        rank = lambda v: 1/(1+np.argsort(np.argsort(-v)))
        rel = self.context(text, mid[keep], boxes[keep], s)
        size = np.maximum(boxes[:, 2]-boxes[:, 0], boxes[:, 3]-boxes[:, 1])[keep]/s
        log = lambda v: np.log(np.maximum(v, 1e-5))
        pts = [(int(x), int(y)) for x, y in mid[keep]]
        is_base = np.array([max(abs(p[0]-point[0]), abs(p[1]-point[1])) <= 7*s for p in pts], np.float32)
        is_now = np.array([max(abs(p[0]-chosen[0]), abs(p[1]-chosen[1])) <= 7*s for p in pts], np.float32)
        # Clicks on text or fields have no proposal of their own.
        extra = []
        if not is_now.any():
            extra.append((chosen, 0., 1.))
        if not is_base.any() and tuple(point) != tuple(chosen) and point[0] >= 0:
            extra.append((point, 1., 0.))
        m, e = len(keep), len(extra)
        cat = lambda v, f=0.: np.concatenate([v, np.full(e, f)])
        is_base, is_now = np.concatenate([is_base, [x[1] for x in extra]]), np.concatenate([is_now, [x[2] for x in extra]])
        if tuple(point) == tuple(chosen):
            is_base = np.maximum(is_base, is_now)
        pts += [tuple(map(int, x[0])) for x in extra]
        src = np.zeros((m+e, len(WEAK)), np.float32)
        if how in WEAK:
            src[:, WEAK.index(how)] = is_now
        low = text.casefold()
        q = [k is None, old, k is not None and not old, bool(re.search(r"\b(?:icon|symbol|logo)\b", low)), bool(re.search(r"\bbutton\b", low)), any(cues(text)), rel is not None, len(low.split())/10, len(self.numbers(low))]
        X = np.stack([cat(log(A1), -11.5), cat(log(F1), -11.5), cat(log(S1), -11.5), cat(log(B1), -11.5), cat(log(T1), -11.5), cat(C1), cat(A1), cat(B1), cat(T1), cat(rank(A1)), cat(rank(B1)), cat(rank(T1)), cat(other, 1.),
                      cat(place[keep]), cat(half[keep].astype(float), 1.), cat(colour[keep]), cat(np.log(size.clip(1)/24)), cat((size > 60).astype(float)), is_base, is_now, np.concatenate([np.zeros(m), np.ones(e)]),
                      cat(A1-(A1.max() if m else 0)), cat(B1-B1.max()), cat(T1-T1.max()), np.full(m+e, A1.max()), np.full(m+e, B1.max()), np.full(m+e, T1.max()), np.full(m+e, C1.max()),
                      *(np.zeros((3, m+e)) if rel is None else [np.concatenate([v, np.full(e, f)]) for v, f in zip(rel, (3., 0., 0.))])], 1).astype(np.float32)
        return np.concatenate([X, src, np.repeat(np.array(q, np.float32)[None], m+e, 0)], 1), pts

    def silent(self, text):
        """True for sentences whose place or neighbour cannot be judged here: 'top right of the dialog', 'next to the back button'."""
        m = REL.search(text)
        if m and m.start() > 3:
            return not [f for f in self.E.layout().anchors(m["tail"]) if f[0] >= .9 and f[2] is not None and self.E.layout().L.items[f[2]][1]]
        return any(cues(text)) and bool(INSIDE.search(text))

    @staticmethod
    def numbers(low):
        return re.findall(r"\b(?:first|second|third|two|three|four|last)\b", low)

    def context(self, text, mid, boxes, s):
        """Distance to a named neighbour or container, side fits, inside its row; None without a usable name."""
        m = REL.search(text)
        side = None
        if m and m.start() > 3:
            tail, side = m["tail"], m["rel"].lower()
        else:
            m = BY.search(text)
            if not m or not m.start() > 3:
                return None
            tail = m["tail"]
            if not QUOTE.search(tail) and all(w in PLACEWORD or len(w) < 3 for w in re.findall(r"[^\W_]+", tail.casefold())):
                return None
        key = tail
        if key not in self.memo:
            self.memo[key] = [f for f in self.E.layout().anchors(tail) if f[0] >= .9 and f[2] is not None and self.E.layout().L.items[f[2]][1]]
        A = self.memo[key]
        if not A:
            return None
        dist, ok, row = np.full(len(mid), 9.), np.zeros(len(mid)), np.zeros(len(mid))
        for score, a, _ in A:
            dx = np.maximum(np.maximum(a[0]-boxes[:, 2], boxes[:, 0]-a[2]), 0)
            dy = np.maximum(np.maximum(a[1]-boxes[:, 3], boxes[:, 1]-a[3]), 0)
            d = (dx+1.3*dy)/s/90+(1-score)
            same = np.abs(mid[:, 1]-(a[1]+a[3])/2) < .8*max(a[3]-a[1], 16*s)
            f = np.ones(len(mid), bool) if side is None or side.startswith(("next", "beside")) else mid[:, 0] < a[0]+4 if side.startswith("left") else mid[:, 0] > a[2]-4 if side.startswith("right") else mid[:, 1] < a[1]+4 if side in ("above", "before") else mid[:, 1] > a[3]-4
            better = d-f < dist-ok
            dist, ok, row = np.where(better, d, dist), np.where(better, f, ok), np.where(better, same, row)
        return np.minimum(dist, 3.), ok.astype(float), row.astype(float)

    @torch.inference_mode()
    def choose(self, nets, text, point, source, chosen, how):
        """(point, probability, probability of the present click) or None."""
        f = self.candidates(text, point, source, chosen, how)
        if f is None:
            return None
        X, pts = f
        x = torch.from_numpy(X)
        p = torch.stack([n(x).softmax(0) for n in nets]).mean(0).numpy()
        i = int(p.argmax())
        now = float(p[X[:, 19] > 0].max()) if (X[:, 19] > 0).any() else 0.
        return pts[i], float(p[i]), now
