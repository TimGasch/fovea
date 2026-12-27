"""Core ranker trained from scratch on many real screens (EXP-169): elements of the screen, one sentence, one score per element."""
import re
import zlib
import numpy as np
import torch
from .weights_io import load as load_weights
from torch import nn
from .icon_net import Symbols
from .layout import QUOTE, Layout
from .pieces import pieces
from .purpose_net import words

BUCKETS, LONG, GEO, LEX = 12000, 24, 24, 5
SPLIT, REAL, LINE = [(1, 22), (0, 30), (0, 60)], .5, .3


def grams(word, cache={}):
    g = cache.get(word)
    if g is None:
        w = f"<{word}>"
        g = cache[word] = [1+zlib.crc32(x.encode()) % (BUCKETS-1) for x in dict.fromkeys([w]+[w[i:i+n] for n in (3, 4) for i in range(len(w)-n+1)])]
    return g


def screen(image, ocr, symbol_net, parts=0.):
    """What the network sees of a screen: boxes, texts, symbol values, geometry. parts: smaller pieces as well (EXP-177)."""
    S = Symbols(symbol_net, image, ocr)
    S.split, S.real, S.line = SPLIT, REAL, LINE
    P = S.cut()[0]
    L = Layout(image, ocr, P)
    n, (W, H) = len(L.items), image.size
    if not n:
        return None
    p = S.scores() if len(P) else np.zeros((0, 256))
    B, s, items, kind, cx, cy = L.boxes, L.s, L.items, L.kind, L.cx, L.cy
    if parts:
        extra = pieces(L, image, parts)
        if extra:
            items, B = items+extra, np.concatenate([B, np.array([e[0] for e in extra], float)])
            kind, n = np.r_[kind, [e[2] for e in extra]], len(items)
            cx, cy = (B[:, 0]+B[:, 2])/2, (B[:, 1]+B[:, 3])/2
    V = np.zeros((n, 255), np.float32)
    mid = (P[:, :2]+P[:, 2:])/2 if len(P) else np.zeros((0, 2))
    for i, e in enumerate(items):
        d = e[3]
        if d is not None and len(P):
            m = np.abs(mid-[(d[0]+d[2])/2, (d[1]+d[3])/2]).max(1)
            k = np.flatnonzero(m <= 6*s)
            if len(k):
                V[i] = p[k, :255].max(0)
    rgb = np.asarray(image.resize((max(1, W//4), max(1, H//4))), np.float32)/255
    C = np.zeros((n, 3))
    for i, b in enumerate((B/4).astype(int)):
        c = rgb[b[1]:max(b[1]+1, b[3]+1), b[0]:max(b[0]+1, b[2]+1)]
        C[i] = c.reshape(-1, 3).mean(0) if c.size else .5
    w, h = (B[:, 2]-B[:, 0])/s, (B[:, 3]-B[:, 1])/s
    # Rows and columns are counted among the original elements only, so their own values stay as trained.
    row = np.abs(cy[:, None]-L.cy[None]) < 7*s
    col = np.abs(B[:, None, 0]-L.boxes[None, :, 0]) < 7*s
    left, up = L.cx[None] < cx[:, None]-2, L.cy[None] < cy[:, None]-2
    t = [e[1] for e in items]
    G = np.column_stack([B[:, 0]/W, B[:, 1]/H, B[:, 2]/W, B[:, 3]/H, cx/W, cy/H, np.log1p(w)/6, np.log1p(h)/6, kind == 0, kind == 1, kind == 2, C,
                         np.log1p(row.sum(1))/4, np.log1p((row & left).sum(1))/4, np.log1p((row & ~left).sum(1))/4, np.log1p(col.sum(1))/4, np.log1p((col & up).sum(1))/4, np.log1p((col & ~up).sum(1))/4,
                         [min(len(x), 60)/60 for x in t], [x[:1].isupper() for x in t], [bool(re.search(r"\d", x)) for x in t], np.full(n, W/H/2)]).astype(np.float32)
    assert G.shape[1] == GEO
    return dict(base=len(L.items), boxes=B.astype(np.float32), text=t, sym=V.astype(np.float16), geo=G)


def lexical(sentences, texts):
    """Direct word comparison of every sentence with every element text."""
    T = [words(t) if t else [] for t in texts]
    J = [" ".join(t) for t in T]
    out = np.zeros((len(sentences), len(T), LEX), np.float32)
    for i, s in enumerate(sentences):
        w = words(s)
        j, k = f" {' '.join(w)} ", set(w)
        q = QUOTE.search(s)
        q = " ".join(words(q["q"])) if q else None
        for e, t in enumerate(T):
            if not t:
                continue
            c = sum(x in k for x in t)
            if c or q:
                out[i, e] = f" {J[e]} " in j, c/len(t), len(k & set(t))/len(k), q is not None and q == J[e], j.strip() == J[e]
    return out


def bags(texts, most=12):
    flat, off = [], []
    for t in texts:
        off.append(len(flat))
        for w in (words(t)[:most] if t else []):
            flat += grams(w)
        if off[-1] == len(flat):
            flat.append(0)
    return torch.tensor(flat), torch.tensor(off)


class Core(nn.Module):
    def __init__(self, d=256, context=3, joint=2, e=96, heads=8, drop=.1):
        super().__init__()
        self.emb = nn.EmbeddingBag(BUCKETS, e, mode="mean")
        nn.init.normal_(self.emb.weight, std=.3)
        self.word, self.place = nn.Linear(e, d), nn.Embedding(LONG, d)
        nn.init.normal_(self.place.weight, std=.02)
        self.element, self.lex = nn.Linear(e+255+GEO, d), nn.Linear(LEX, d)
        block = lambda: nn.TransformerEncoderLayer(d, heads, 2*d, drop, "gelu", batch_first=True, norm_first=True)
        self.context = nn.ModuleList(block() for _ in range(context))
        self.said = block()
        self.joint = nn.ModuleList(block() for _ in range(joint))
        self.out = nn.Linear(d, 1)

    def forward(self, scr, sentences):
        """Scores, sentences x elements."""
        x = self.element(torch.cat([self.emb(*bags(scr["text"])), torch.as_tensor(scr["sym"]).float(), torch.as_tensor(scr["geo"])], 1))[None]
        for b in self.context:
            x = b(x)
        W = [words(s)[:LONG] for s in sentences]
        n, B = max(map(len, W)), len(W)
        t = self.word(self.emb(*bags([w for s in W for w in s+[""]*(n-len(s))])).view(B, n, -1))+self.place(torch.arange(n))
        pad = torch.tensor([[j >= len(s) for j in range(n)] for s in W])
        t = self.said(t, src_key_padding_mask=pad)
        y = torch.cat([t, x.expand(B, -1, -1)+self.lex(torch.from_numpy(lexical(sentences, scr["text"])))], 1)
        m = torch.cat([pad, torch.zeros(B, x.shape[1], dtype=torch.bool)], 1)
        for b in self.joint:
            y = b(y, src_key_padding_mask=m)
        return self.out(y[:, n:])[..., 0]


def load(path):
    s = load_weights(path, map_location="cpu", weights_only=True)
    net = Core(**s["config"])
    net.load_state_dict(s["model"])
    return net.eval()
