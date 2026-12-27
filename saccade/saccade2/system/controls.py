"""Class-free control proposals from pixels: icon components and closed flat areas."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage as ndi

EIGHT = np.ones((3, 3), bool)
POOL = ThreadPoolExecutor(4)  # scipy releases the interpreter lock, so the passes run side by side


def components(gray, words, scale, levels=((1, 22), (3, 30)), low=(3, 8)):
    """Icon sized groups of strong local contrast outside recognised text."""
    blur = ndi.uniform_filter(gray, 9)
    out = []
    for gap, level in levels:
        mask = np.abs(gray-blur) > level
        for l, t, r, b in words:
            mask[t:b, l:r] = False
        joined = ndi.maximum_filter(mask, 2*gap+1)
        ids, _ = ndi.label(joined, EIGHT)
        for sy, sx in ndi.find_objects(ids):
            l, t, r, b = sx.start+gap, sy.start+gap, sx.stop-gap, sy.stop-gap
            w, h = r-l, b-t
            if min(w, h) >= low[0]*scale and low[1]*scale <= max(w, h) <= 48*scale and (.2 <= w/h <= 5 or low[0] < 3):
                out.append((l, t, r, b))
    return out


def loose(gray, words, scale, levels):
    """Components again without long straight lines, for symbols that touch a frame, a ribbon or a taskbar edge."""
    blur = ndi.uniform_filter(gray, 9)
    n = int(56*scale) | 1
    out = []
    for gap, level in levels:
        mask = np.abs(gray-blur) > level
        lines = ndi.minimum_filter1d(mask, n, axis=1), ndi.minimum_filter1d(mask, n, axis=0)
        mask &= ~(ndi.maximum_filter1d(lines[0], n, axis=1) | ndi.maximum_filter1d(lines[1], n, axis=0))
        for l, t, r, b in words:
            mask[t:b, l:r] = False
        ids, _ = ndi.label(ndi.maximum_filter(mask, 2*gap+1) if gap else mask, EIGHT)
        for sy, sx in ndi.find_objects(ids):
            l, t, r, b = sx.start+gap, sy.start+gap, sx.stop-gap, sy.stop-gap
            w, h = r-l, b-t
            if min(w, h) >= 3*scale and 8*scale <= max(w, h) <= 48*scale and .2 <= w/h <= 5:
                out.append((l, t, r, b))
    return out


def tiny_marks(gray, words, scale):
    """Marks below the usual size limits."""
    return [b for b in components(gray, words, scale, ((1, 22),), (1.5, 5)) if .12 <= (b[2]-b[0])/(b[3]-b[1]) <= 8]


def areas(gray, scale):
    """Flat connected areas shaped like fields, buttons, tabs or rows."""
    flat = ndi.maximum_filter(gray, 3)-ndi.minimum_filter(gray, 3) <= 3
    # Neighbouring surfaces with different tones must not merge through a soft edge.
    out = []
    ids, n = ndi.label(flat)
    if not n:
        return out
    size = np.bincount(ids.ravel())
    for i, (sy, sx) in enumerate(ndi.find_objects(ids), 1):
        l, t, r, b = sx.start-1, sy.start-1, sx.stop+1, sy.stop+1
        w, h = r-l, b-t
        if 14*scale <= h <= 72*scale and 14*scale <= w <= 900*scale and size[i] > .35*w*h:
            out.append((max(0, l), max(0, t), r, b))
    return out


def pieces(gray, box, gap, scale):
    """Drawings inside one recognised text line: narrow parts between gaps of at least gap line heights."""
    l, t, r, b = [max(0, int(round(v))) for v in box]
    c = gray[t:b, l:r]
    if min(c.shape) < 8:
        return []
    ink = np.abs(c-np.median(c)) > 28
    col = np.flatnonzero(ink.any(0))
    if not len(col):
        return []
    parts = np.split(col, np.flatnonzero(np.diff(col) > max(4, gap*len(c)))+1)
    out = []
    for s in parts if len(parts) > 1 else ():
        x0, x1 = s[0], s[-1]+1
        row = np.flatnonzero(ink[:, x0:x1].any(1))
        w, h = x1-x0, row[-1]+1-row[0]
        if min(w, h) >= 3*scale and 8*scale <= max(w, h) <= 48*scale and .4 <= w/h <= 2.5:
            out.append((l+x0, t+row[0], l+x1, t+row[-1]+1))
    return out


def controls(image, ocr, limit=384, split=None, tiny=False, join=None, cut=0.):
    """Boxes in original pixels. Smaller duplicates (IoU > .8) are dropped."""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    h, w = gray.shape
    scale = max(.75, min(2., h/1080))
    words = [(max(0, int(l)), max(0, int(t)), int(r)+1, int(b)+1) for l, t, r, b in ocr]
    jobs = [POOL.submit(areas, gray, scale)]
    jobs += [POOL.submit(components, gray, words, scale, (k,)) for k in ((1, 22), (3, 30))]
    jobs += [POOL.submit(loose, gray, words, scale, (k,)) for k in split or ()]
    # Parts with wider gaps form one symbol, such as the two brackets of a code icon.
    jobs += [POOL.submit(components, gray, words, scale, (tuple(k),)) for k in join or ()]
    if tiny:  # small arrows and rows of dots
        jobs.append(POOL.submit(tiny_marks, gray, words, scale))
    boxes = [b for j in jobs for b in j.result()]
    if cut:  # icons that the OCR read together with a title
        boxes += [p for o in ocr for p in pieces(gray, o, cut, scale)]
    if not boxes:
        return np.zeros((0, 4), np.float32)
    a = np.unique(np.asarray(boxes, np.float32), axis=0)
    area = (a[:, 2]-a[:, 0])*(a[:, 3]-a[:, 1])
    keep = []
    for i in np.argsort(-area, kind="stable"):
        if keep:
            k = a[keep]
            iw = np.minimum(k[:, 2], a[i, 2])-np.maximum(k[:, 0], a[i, 0])
            ih = np.minimum(k[:, 3], a[i, 3])-np.maximum(k[:, 1], a[i, 1])
            inter = iw.clip(0)*ih.clip(0)
            if (inter/(area[keep]+area[i]-inter)).max() > .8:
                continue
        keep.append(i)
    keep = np.asarray(keep)
    # Budget: controls are small, page sized panels are not.
    return a[keep[np.argsort(area[keep], kind="stable")]][:limit] if len(keep) > limit else a[keep]
