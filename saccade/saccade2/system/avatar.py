"""Round profile pictures: a circular edge around a photo-like inside (EXP-159). No network."""
import re
import numpy as np

ASK = re.compile(r"\b(?:profile (?:picture|photo|pic|image)|avatar|user (?:picture|photo|image)|account (?:picture|photo|image)|head ?shot|profilbild|profilfoto|photo of (?:the )?(?:user|author|person|man|woman)|(?:my|his|her|their|your|the) (?:profile|face))\b", re.I)


def circles(image, lo=9, hi=64):
    """(x, y, r, score) of circular pictures in original pixels, best first."""
    s = max(1., image.height/1080)
    a = np.asarray(image.convert("RGB"), np.float32)
    k = 2 if image.width > 1500 else 1
    if k > 1:
        a = a[:a.shape[0]//k*k, :a.shape[1]//k*k].reshape(a.shape[0]//k, k, a.shape[1]//k, k, 3).mean((1, 3))
    H, W = a.shape[:2]
    g = a.mean(2)
    # Direction-aware edges: a circle's edge points towards its centre or away from it.
    gx, gy = np.zeros_like(g), np.zeros_like(g)
    best = np.zeros((H, W, 3), np.float32)
    dx, dy = a[:, 2:]-a[:, :-2], a[2:]-a[:-2]
    i = np.abs(dx).argmax(2)
    gx[:, 1:-1] = np.take_along_axis(dx, i[..., None], 2)[..., 0]
    i = np.abs(dy).argmax(2)
    gy[1:-1] = np.take_along_axis(dy, i[..., None], 2)[..., 0]
    m = np.hypot(gx, gy)
    e = np.minimum(m, 60)/60*(m > 14)
    ux, uy = gx/np.maximum(m, 1e-3), gy/np.maximum(m, 1e-3)
    # Squared directions, so that dark-to-light and light-to-dark count the same.
    c2, s2 = e*(ux*ux-uy*uy), e*2*ux*uy
    F = [np.fft.rfft2(v) for v in (c2, s2)]
    out = []
    radii = np.unique(np.round(np.geomspace(max(6, lo*s/k), hi*s/k, 17)).astype(int))
    for r in radii:
        n = r+2
        y, x = np.mgrid[-n:n+1, -n:n+1].astype(np.float32)
        d = np.hypot(x, y)
        ring = np.exp(-((d-r)/.8)**2)
        ring /= ring.sum()
        q = np.maximum(d, 1e-3)
        K = ring*((x/q)**2-(y/q)**2), ring*2*(x/q)*(y/q)
        z = 0
        for f, c in zip(F, K):
            p = np.zeros((H, W), np.float32)
            p[:2*n+1, :2*n+1] = c
            z = z+np.fft.irfft2(f*np.conj(np.fft.rfft2(np.roll(p, (-n, -n), (0, 1)))), (H, W))
        z = np.asarray(z, np.float32)
        z[:n], z[-n:], z[:, :n], z[:, -n:] = 0, 0, 0, 0
        for j in np.argsort(-z, axis=None)[:400]:
            v = z.flat[j]
            if v < .33:
                break
            out.append((v, j % W, j//W, r))
    out.sort(reverse=True)
    keep = []
    for v, x, y, r in out:
        if any(np.hypot(x-p[1], y-p[2]) < .6*max(r, p[3]) for p in keep):
            continue
        keep.append((v, x, y, r))
        if len(keep) >= 90:
            break
    res = []
    for v, x, y, r in keep:
        t = int(max(2, r*.66))
        p = a[max(0, y-t):y+t+1, max(0, x-t):x+t+1]
        if p.shape[0] < 5 or p.shape[1] < 5:
            continue
        flat = p.reshape(-1, 3)
        std = flat.std(0).mean()
        q = (flat//24).astype(int)
        colours = len(np.unique(q[:, 0]*256+q[:, 1]*16+q[:, 2]))/np.sqrt(len(flat))
        photo = min(1., std/38)*min(1., colours/2.2)
        res.append((int((x+.5)*k), int((y+.5)*k), int(r*k), float(v*(.35+photo)), float(photo)))
    return sorted(res, key=lambda c: -c[3])


LINK = re.compile(r"\b(?P<rel>of|for|next to|beside|near|by|belonging to|above|over|left of|right of|below|under|beneath|in front of|before)\s+(?:the (?:user|author|person|name|post|topic|comment|channel) )?(?:the )?(?P<tail>.+)$", re.I)
HUE = dict(red=0, orange=28, yellow=52, green=120, teal=178, turquoise=178, blue=212, purple=275, violet=275, pink=325)


class Avatars:
    """One per screenshot."""
    def __init__(self, image, ocr):
        self.image, self.ocr, self.C = image, ocr, None

    def found(self):
        if self.C is None:
            out = []
            for c in circles(self.image):
                x, y, r, s, p = c
                letter = False
                for b, t, _ in self.ocr:
                    if b[0] <= x <= b[2] and b[1]-2 <= y <= b[3]+2 and b[3]-b[1] <= 3.4*r and b[2]-b[0] > 4.4*r and len(t.strip()) > 3 and b[0]+1.3*r < x:
                        letter = True
                if not letter:
                    out.append(c)
            self.C = out
        return self.C

    def locate(self, text, position, bonus=None):
        """(point, score) or None. position answers which texts a name refers to."""
        C = [c for c in self.found() if c[3] >= .45]
        if not C:
            return None
        s = max(1., self.image.height/1080)
        base = np.array([min(c[3], 1.05) for c in C])
        m = LINK.search(text)
        tail = m["tail"] if m else ""
        tail = re.sub(r"\b(?:in|at|on) the (?:top|bottom|upper|lower|left|right|header|corner|sidebar|navigation|toolbar|page).*$", "", tail, flags=re.I).strip()
        cost = -1.6*base
        good = False
        if tail and position is not None:
            A = position.anchors(re.sub(r"\bunder the (?:first|second|third|last) \w+$", "", tail))
            if A:
                best = np.full(len(C), np.inf)
                for score, b, _ in A:
                    for i, (x, y, r, *_) in enumerate(C):
                        dx, dy = max(b[0]-x-r, x-r-b[2], 0), max(b[1]-y-r, y-r-b[3], 0)
                        best[i] = min(best[i], (dx+1.4*dy)/s/34+(1-score)*2)
                cost = cost+np.minimum(best, 9)
                good = best.min() < 4
        if bonus is not None and not good:
            boxes = np.array([(c[0]-c[2], c[1]-c[2], c[0]+c[2], c[1]+c[2]) for c in C], float)
            cost = cost-1.2*bonus(text, boxes, self.image.size)
        for i, (x, y, r, *_) in enumerate(C):
            if y > .955*self.image.height and not re.search(r"task ?bar|dock|bottom", text, re.I):
                cost[i] += 1.2  # app symbols in the taskbar are round, too
            if not tail:  # the own picture usually sits in the upper right corner
                cost[i] -= .45*(x/self.image.width)*(1-y/self.image.height)**2
        low = text.casefold()
        hue = next((h for h in HUE if re.search(rf"\b{h}\b", low)), None)
        if hue:
            hsv = np.asarray(self.image.convert("HSV"), np.int16)
            for i, (x, y, r, *_) in enumerate(C):
                p = hsv[max(0, y-r):y+r+1, max(0, x-r):x+r+1].reshape(-1, 3)
                d = np.abs((p[:, 0]*360/255-HUE[hue]+180) % 360-180)
                cost[i] -= 1.5*((d < 25) & (p[:, 1] > 70) & (p[:, 2] > 60)).mean()
        q = re.search(r"\bletters? ['\"]?(\w{1,2})\b", low)
        if q:
            for i, (x, y, r, *_) in enumerate(C):
                if any(t.strip().casefold() == q[1] and b[0]-r <= x <= b[2]+r and b[1]-r <= y <= b[3]+r for b, t, _ in self.ocr):
                    cost[i] -= 1.5
        i = int(cost.argmin())
        return (C[i][0], C[i][1]), float(C[i][3])
