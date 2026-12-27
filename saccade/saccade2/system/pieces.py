"""Smaller pieces of the elements as additional candidates (EXP-177): a line of links read as one, a drawing and its label."""
import re
import numpy as np

SEPARATOR = re.compile(r"\s*[|·•›»¦]\s*|\s+[/>–-]\s+")


def inked(image):
    from scipy import ndimage as ndi
    g = np.asarray(image.convert("L"), np.float32)
    whole = g.shape[0] % 4 == 0 and g.shape[1] % 4 == 0
    return np.abs(g-(ndi.median_filter(g[::4, ::4], 9).repeat(4, 0).repeat(4, 1) if whole else ndi.uniform_filter(g, 41))) > 32


def runs(ink, box):
    """Ink runs of a text line as (x0, x1), and the gaps between them."""
    l, t, r, b = [max(0, int(round(v))) for v in box]
    m = ink[t:b, l:r]
    c = np.flatnonzero(m.any(0)) if m.size else np.zeros(0, int)
    if len(c) < 2:
        return [], []
    k = np.flatnonzero(np.diff(c) > 1)
    a, e = np.r_[c[0], c[k+1]], np.r_[c[k], c[-1]]+1
    return list(zip(a+l, e+l)), list(a[1:]-e[:-1])


def pieces(L, image, wide):
    """New items like those of the layout L. wide: least gap in line heights that separates two pieces."""
    E, s, ink = [], L.s, inked(image)
    for e in L.items:
        if e[2] == 2:
            E += [(tuple(e[3]), "", 0, tuple(e[3]), None), (tuple(e[4]), e[1], 1, None, e[4])]
        if not e[2]:
            continue
        b, text = e[4], e[1]
        h = b[3]-b[1]
        R, G = runs(ink, b)
        if not R:
            continue
        n, W = len(text)+1, max(1, R[-1][1]-R[0][0])
        mid = [(R[i][1]+R[i+1][0])/2 for i in range(len(G))]
        cuts = {}

        def at(c):
            return R[0][0]+c/n*W
        for m in SEPARATOR.finditer(text):
            if 0 < m.start() and m.end() < len(text) and G:
                x = at(m.start()+.5)
                j = [i for i in range(len(G)) if abs(mid[i]-x) < 1.2*h and G[i] >= 2]
                if j:
                    cuts[min(j, key=lambda i: abs(mid[i]-x))] = (m.start(), m.end())
        spaces = [m.start() for m in re.finditer(r"\s+", text)]
        for i, g in enumerate(G):
            if i not in cuts and g > max(5*s, wide*h) and spaces:
                c = min(spaces, key=lambda c: abs(at(c)-mid[i]))
                if abs(at(c)-mid[i]) < max(1.2*h, .08*W) and all(c != v[0] for v in cuts.values()):
                    cuts[i] = (c, c+1)
        if cuts:
            x0, c0 = R[0][0], 0
            for i in sorted(cuts):
                a, z = cuts[i]
                if a > c0:
                    E.append(((x0, b[1], R[i][1], b[3]), text[c0:a].strip(), 1, None, None))
                    x0, c0 = R[i+1][0], z
            E.append(((x0, b[1], R[-1][1], b[3]), text[c0:].strip(), 1, None, None))
    out, X, Y = [], list(L.cx), list(L.cy)
    for e in E:
        b = e[0]
        x, y = (b[0]+b[2])/2, (b[1]+b[3])/2
        if b[2]-b[0] < 5 or b[3]-b[1] < 5 or (np.abs(np.array(X)-x)+np.abs(np.array(Y)-y)).min() < 4*s:
            continue
        out.append(e)
        X.append(x)
        Y.append(y)
    return out
