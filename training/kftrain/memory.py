"""App memory: a non-parametric layout prior built from training screenshots of the same app.

Idea (from the project plan's per-app layout cache): within one application, the same
element usually sits at the same place. For a new instruction we look up the most similar
training instructions / element labels of the same app (TF-IDF over character 3-4-grams)
and turn their target boxes into a heatmap over the stride-8 grid. The engine knows the
active application (window/process), so the app name is a legitimate input at inference.

Only training images (minus the validation hold-out) are indexed; test images never are.
For training images, look-ups exclude the image itself (leave-one-out), otherwise the
model would learn to trust a prior that is perfect on training data only.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .model import CANVAS_H, CANVAS_W, STRIDE
from .text import normalize

H8, W8 = CANVAS_H // STRIDE, CANVAS_W // STRIDE
_CY = ((np.arange(H8) + 0.5) * STRIDE).astype(np.float32)
_CX = ((np.arange(W8) + 0.5) * STRIDE).astype(np.float32)


def render(boxes: np.ndarray, idx: np.ndarray, w: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Heatmaps from neighbour lists. idx/w: (Q,K) (w=0 marks padding). Returns (Q,H8,W8), each sums to 1 or 0."""
    return render_boxes(boxes[idx] * scale, w)  # scale converts original pixels to the query's canvas


def anchors(meta) -> dict:
    """Unique OCR texts (>=3 chars) of a screenshot -> centre, used to align neighbour screenshots."""
    d = {}
    for b, t, _ in meta["ocr"]:
        t = normalize(t)
        if len(t) >= 3:
            d.setdefault(t, []).append(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
    return {t: v[0] for t, v in d.items() if len(v) == 1}


def render_boxes(b: np.ndarray, w: np.ndarray) -> np.ndarray:
    """b: (Q,K,4) neighbour target boxes in canvas pixels, w: (Q,K) weights."""
    b = b.astype(np.float32)
    w = w.astype(np.float32)
    mx, my = (b[..., 0] + b[..., 2]) / 2, (b[..., 1] + b[..., 3]) / 2
    sx = np.maximum((b[..., 2] - b[..., 0]) / 3, STRIDE)
    sy = np.maximum((b[..., 3] - b[..., 1]) / 3, STRIDE)
    gx = np.exp(-((_CX[None, None, :] - mx[..., None]) ** 2) / (2 * sx[..., None] ** 2))  # (Q,K,W)
    gy = np.exp(-((_CY[None, None, :] - my[..., None]) ** 2) / (2 * sy[..., None] ** 2))  # (Q,K,H)
    out = np.einsum("qky,qkx->qyx", gy * w[..., None], gx).astype(np.float32)
    s = out.reshape(len(out), -1).sum(1)
    out /= np.maximum(s, 1e-8)[:, None, None]
    return out


def screen_doc(meta) -> str:
    """Bag of OCR words of a screenshot: cheap 'same window/dialog?' descriptor."""
    return " ".join(normalize(t) for _, t, _ in meta["ocr"])


class AppMemory:
    """k neighbours are re-ranked from a text-similarity pool by screen similarity^alpha
    (validation: prior-only accuracy 23.9% -> 33.9% with pool=256, alpha=4; alpha=2 best with word matching)."""

    def __init__(self, metas, k: int = 24, with_labels: bool = True, pool: int = 256, alpha: float = 2.0):
        self.k, self.pool, self.alpha = k, pool, alpha
        self.svec = TfidfVectorizer(min_df=2, sublinear_tf=True, dtype=np.float32)
        img_ids = [m["id"] for m in metas]
        self.S = self.svec.fit_transform([m["screen_doc"] if "screen_doc" in m else screen_doc(m) for m in metas]).tocsr()
        self.s_row = {i: r for r, i in enumerate(img_ids)}
        self.wh = {m["id"]: tuple(m["orig_wh"]) for m in metas if "orig_wh" in m}  # resolution, if known
        texts, boxes, plats, imgs = [], [], [], []
        for m in metas:
            entries = [(q["instr"], q["bbox"]) for q in m["queries"]]
            if with_labels:
                entries += [(t, b) for b, t in m.get("elem_labels", [])]
            for t, b in entries:
                texts.append(normalize(t))
                boxes.append(b)
                plats.append(m["platform"])
                imgs.append(m["id"])
        self.boxes = np.asarray(boxes, dtype=np.float32)
        self.img = np.asarray(imgs)
        # word uni+bigrams (validation, prior-only: char 3-4-grams 44.1% -> words 48.5%)
        self.vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", min_df=2,
                                   sublinear_tf=True, dtype=np.float32)
        self.X = self.vec.fit_transform(texts).tocsr()
        by = defaultdict(list)
        for i, p in enumerate(plats):
            by[p].append(i)
        self.by_plat = {p: np.asarray(v) for p, v in by.items()}

    def topk(self, platform: str, instrs: list[str], exclude_img: str | None = None, screen: str | None = None,
             wh=None):
        """Neighbour lists (Q,K) int32 row indices and (Q,K) float32 weights (0 = none).
        screen: OCR word bag of the current screenshot (screen_doc); enables screen-similarity re-ranking."""
        q = len(instrs)
        idx = np.zeros((q, self.k), dtype=np.int32)
        w = np.zeros((q, self.k), dtype=np.float32)
        rows = self.by_plat.get(platform)
        if rows is None or q == 0:
            return idx, w
        if exclude_img is not None:
            rows = rows[self.img[rows] != exclude_img]
        sims = (self.vec.transform([normalize(s) for s in instrs]) @ self.X[rows].T).toarray()
        kp = min(self.pool if screen is not None else self.k, sims.shape[1])
        part = np.argpartition(-sims, kp - 1, axis=1)[:, :kp]
        cand = rows[part]  # (Q,kp)
        cw = np.clip(np.take_along_axis(sims, part, 1), 0, None) ** getattr(self, "text_pow", 4.0)
        if screen is not None:
            uniq, inv = np.unique(self.img[cand], return_inverse=True)
            ss = (self.svec.transform([screen]) @ self.S[[self.s_row[u] for u in uniq]].T).toarray()[0]
            fac = (0.05 + ss) ** self.alpha
            if wh is not None:  # same screen resolution -> same pixel layout (validation: +1.4 points)
                fac = fac * np.array([1.0 if self.wh.get(u, tuple(wh)) == tuple(wh) else 0.2 for u in uniq])
            cw = cw * fac[inv.reshape(cand.shape)]
        kk = min(self.k, kp)
        order = np.argsort(-cw, 1)[:, :kk]
        idx[:, :kk] = np.take_along_axis(cand, order, 1)
        w[:, :kk] = np.take_along_axis(cw, order, 1)
        return idx, w

    def align(self, query_anchors: dict, idx: np.ndarray, mem_anchors: dict) -> np.ndarray:
        """Shift each neighbour's box by the displacement of the OCR text nearest to it that also appears
        (uniquely) on the query screenshot: windows and panels move between screenshots.
        Validation (prior-only): 35.5% -> 42.4%."""
        out = self.boxes[idx].copy()
        cache = {}
        for (qi, ki), row in np.ndenumerate(idx):
            u = self.img[row]
            if u not in cache:
                na = mem_anchors.get(u, {})
                common = [t for t in query_anchors if t in na]
                cache[u] = (np.array([[na[t][0], na[t][1], query_anchors[t][0] - na[t][0], query_anchors[t][1] - na[t][1]]
                                      for t in common], dtype=np.float32) if common else None)
            c = cache[u]
            if c is None:
                continue
            b = out[qi, ki]
            d = (c[:, 0] - (b[0] + b[2]) / 2) ** 2 + (c[:, 1] - (b[1] + b[3]) / 2) ** 2
            dx, dy = c[int(d.argmin()), 2:]
            out[qi, ki] += [dx, dy, dx, dy]
        return out

    def prior(self, platform: str, instrs: list[str], exclude_img: str | None = None, screen: str | None = None,
              wh=None) -> np.ndarray:
        idx, w = self.topk(platform, instrs, exclude_img, screen, wh)
        return render(self.boxes, idx, w)
