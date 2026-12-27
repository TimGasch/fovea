"""Counting inside the direct core (EXP-179): the sentence picks a row or column and a place in it. Starts almost without effect."""
import numpy as np
import torch
from torch import nn
from .counting import Counter
from .layout import Layout

PLACES, GROUP = 12, 22  # first to seventh, last to third last, middle, any other


def groups(boxes, texts, kind, size):
    """Rows and columns of the original elements: features G x 22, and per membership group, element and places."""
    L = Layout.__new__(Layout)
    L.boxes, L.kind, (L.w, L.h) = np.asarray(boxes, float), np.asarray(kind), size
    L.s, L.groups = max(.75, min(2., L.h/1080)), None
    L.cx, L.cy = (L.boxes[:, 0]+L.boxes[:, 2])/2, (L.boxes[:, 1]+L.boxes[:, 3])/2
    L.items = [(b, t, k) for b, t, k in zip(boxes, texts, kind)]
    P = type("P", (), dict(L=L))()
    C, F = Counter(P).candidates()
    g, e, p = [], [], []
    for i, (_, k, _) in enumerate(C):
        n = len(k)
        for j, x in enumerate(k):
            v = np.zeros(PLACES, np.float32)
            if j < 7:
                v[j] = 1
            if n-j <= 3:
                v[6+n-j] = 1
            if j == n//2:
                v[10] = 1
            v[11] = not v.any()
            g.append(i)
            e.append(x)
            p.append(v)
    return torch.from_numpy(np.asarray(F, np.float32).reshape(-1, GROUP)), torch.tensor(g, dtype=torch.long), torch.tensor(e, dtype=torch.long), torch.from_numpy(np.array(p, np.float32).reshape(-1, PLACES))


def around(F, boxes, size):
    """G x K x 3: element stands above, beside or below the whole row or column, fading with the distance (EXP-184)."""
    W, H = size
    s = max(.75, min(2., H/1080))
    b = np.asarray(boxes, np.float32)
    l, t, r, u = (np.asarray(F)[:, i, None]*v for i, v in ((1, W), (2, H), (3, W), (4, H)))
    gx, over, under = np.maximum(0, np.maximum(l-b[:, 2], b[:, 0]-r)), t-b[:, 3], b[:, 1]-u
    row = np.minimum(u, b[:, 3])-np.maximum(t, b[:, 1]) > 0
    f = lambda d: np.exp(-(np.maximum(0, d)+1.5*gx)/(60*s))
    return torch.from_numpy(np.stack([(over > -4*s)*f(over), (row & (gx > 0))*np.exp(-gx/(80*s)), (under > -4*s)*f(under)], -1).astype(np.float32))


def of(d):
    """Groups of a prepared screen, from its original elements only."""
    n = d.get("base", len(d["boxes"]))
    kind = np.where(d["geo"][:n, 8] > 0, 0, np.where(d["geo"][:n, 9] > 0, 1, 2))
    g = groups(d["boxes"][:n], d["text"][:n], kind, d["size"])
    return (*g, around(g[0], d["boxes"], d["size"]))


class Count(nn.Module):
    def __init__(self, q=352, width=32, content=False):  # q: 96 + width of the language part
        super().__init__()
        self.order, self.ask, self.gate = nn.Linear(q, PLACES), nn.Linear(q, width), nn.Linear(q, 1)
        self.pick = nn.Sequential(nn.Linear(GROUP+width+1, width), nn.GELU(), nn.Linear(width, 1))
        self.weight = nn.Parameter(torch.full((1,), -3.))  # used as softplus: always positive, 0.05 at the start
        self.places = self.rows = None
        self.see = Content(q) if content else None

    def forward(self, q, anchor, groups, said=None, texts=None, sym=None, name=None):
        """q: B x 352, anchor: B x K. Returns what is added to the scores, B x K."""
        F, g, e, p = groups[:4]
        B, K, G = len(q), anchor.shape[1], len(F)
        if not G:
            return anchor.new_zeros(B, K)
        hold = anchor.new_zeros(B, G).index_add(1, g, anchor[:, e])
        s = self.pick(torch.cat([F.expand(B, -1, -1), self.ask(q)[:, None].expand(-1, G, -1), hold[..., None]], -1))[..., 0]
        if self.see is not None:
            s = s+self.see(q, anchor, groups, hold, said, texts, sym, name)
        s = self.rows = s.softmax(1)
        z = anchor.new_zeros(B, K).index_add(1, e, s[:, g]*(self.order(q).softmax(1)@p.T))
        self.places = z  # share of the clicks that counting alone would give, for its own loss
        return nn.functional.softplus(self.weight)*self.gate(q).sigmoid()*torch.log(z+1e-3)


class Content(nn.Module):
    """What stands in a row and next to it (EXP-184): its texts, its symbols and the named heading above, beside or below."""
    def __init__(self, q=352, width=32):
        super().__init__()
        self.text, self.symbol = nn.Linear(q-96, 16), nn.Linear(255, 16)
        self.group = nn.Sequential(nn.Linear(GROUP+32, 64), nn.GELU(), nn.Linear(64, width))
        self.ask = nn.Linear(q, width)
        self.hints = nn.Sequential(nn.Linear(6+width, width), nn.GELU(), nn.Linear(width, 1))
        nn.init.zeros_(self.hints[2].weight)
        nn.init.zeros_(self.hints[2].bias)
        nn.init.zeros_(self.group[2].weight)
        nn.init.zeros_(self.group[2].bias)

    def forward(self, q, anchor, groups, hold, said, texts, sym, name):
        """said: B x 256, texts: K x 256, sym: K x 255, name: B x 255 (symbol meant). Returns B x G."""
        F, g, e, _, near = groups
        B, G = len(q), len(F)
        n = F.new_zeros(G).index_add(0, g, torch.ones(len(g))).clamp(min=1)[:, None]
        t, y = (x.new_zeros(G, x.shape[1]).index_add(0, g, x[e])/n for x in (texts, sym))
        u = self.ask(q)
        out = u@self.group(torch.cat([F, self.text(t), self.symbol(y)], 1)).T/u.shape[1]**.5
        around = torch.einsum("bk,gkc->bgc", anchor, near)
        like = torch.stack([hold, (said@t.T)*4, torch.log(name@y.T+1e-3)/3], -1)
        return out+self.hints(torch.cat([around*3, like, u[:, None].expand(-1, G, -1)], -1))[..., 0]
