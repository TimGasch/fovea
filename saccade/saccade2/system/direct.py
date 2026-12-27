"""Core that compares sentence and element directly (EXP-170): text by the purpose network, symbols by class, neighbours by an anchor text.
Only the small network here is trained, the purpose network stays fixed."""
import numpy as np
import torch
from .weights_io import load as load_weights
from torch import nn
from .core import BUCKETS, bags, lexical
from .purpose_net import Purpose, batch
from .purpose_net import load as purpose_load


def relation(boxes, s):
    """K x K x 6 for i, j: i right of j, left of j, below j, above j, near, same row; all fade with the distance."""
    x, y = (boxes[:, 0]+boxes[:, 2])/2, (boxes[:, 1]+boxes[:, 3])/2
    dx, dy = x[None]-x[:, None], y[None]-y[:, None]
    far = np.exp(-np.hypot(dx, dy)/(120*s))
    np.fill_diagonal(far, 0)
    row, col = np.abs(dy) < 12*s, np.abs(dx) < 40*s
    return (np.stack([(dx < 0) & row, (dx > 0) & row, (dy < 0) & col, (dy > 0) & col, np.ones_like(row), row], -1)*far[..., None]).astype(np.float32)


@torch.no_grad()
def vectors(purpose, texts, role):
    return torch.cat([purpose(batch([t if t.strip() else "?" for t in texts[i:i+256]]), role) for i in range(0, len(texts), 256)])


class Direct(nn.Module):
    def __init__(self, e=96, v=256, width=128, drop=.1):
        super().__init__()
        self.emb = nn.EmbeddingBag(BUCKETS, e, mode="mean")
        nn.init.normal_(self.emb.weight, std=.3)
        self.symbol, self.anchor, self.side, self.gate = nn.Linear(e+v, 255), nn.Linear(6, 1), nn.Linear(e+v, 6), nn.Linear(e+v, 32)
        self.score = nn.Sequential(nn.Linear(69, width), nn.GELU(), nn.Dropout(drop), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))
        self.scale = nn.Parameter(torch.tensor([4., 1.]))
        self.count = None  # counting module (EXP-179)
        self.mark = self.held = None  # neighbours that are symbols (EXP-184), and the last share of every element as neighbour
        with torch.no_grad():
            self.anchor.weight.copy_(torch.tensor([[3., 1., 0., 5., 1., 0.]]))

    def forward(self, sentences, said, texts, sym, geo, rel, groups=None):
        """said: B x 256, texts: K x 256 with zero rows for elements without text, rel: K x K x 6."""
        L = torch.from_numpy(lexical(sentences, texts[0]))
        q = torch.cat([self.emb(*bags(sentences)), said], 1)
        t = said@texts[1].T
        name = self.symbol(q).softmax(1)
        y = torch.log(name@sym.T+1e-4)
        a = self.anchor(torch.cat([L, t[..., None]], -1))[..., 0]
        a = self.held = (a if self.mark is None else a+self.mark(q, sym)).softmax(1)
        z = torch.einsum("bk,ikr->bir", a, rel)*self.side(q).softmax(1)[:, None]*6
        k = t.shape[1]
        out = self.score(torch.cat([(t*self.scale[0])[..., None], (y*self.scale[1]/3)[..., None], L, z*3, geo.expand(len(q), -1, -1), self.gate(q)[:, None].expand(-1, k, -1)], -1))[..., 0]
        return out if self.count is None or groups is None else out+self.count(q, a, groups, said, texts[1], sym, name)


def ready(d, purpose=None, vec=None):
    """Tensors of a screen for Direct."""
    v = vec if vec is not None else vectors(purpose, d["text"], 1)
    v = v.float()*torch.tensor([bool(t.strip()) for t in d["text"]])[:, None]
    return (d["text"], v), torch.from_numpy(np.asarray(d["sym"], np.float32)), torch.from_numpy(d["geo"]), torch.from_numpy(relation(d["boxes"], max(.75, d["size"][1]/1080))), d.get("groups")


def load(path):
    s = load_weights(path, map_location="cpu", weights_only=True)
    d = (s.get("purpose_config") or {}).get("d", 256)  # width of its language part (EXP-199: 112)
    net = Direct(v=d)
    if any(k.startswith("count.") for k in s["model"]):
        from .count import Count
        net.count = Count(q=96+d, content=any(k.startswith("count.see.") for k in s["model"]))
    if any(k.startswith("mark.") for k in s["model"]):
        from .mark import Mark
        net.mark = Mark()
    net.load_state_dict(s["model"])
    if "purpose" in s:  # its own language part, trained together (EXP-172)
        purpose = Purpose(**s["purpose_config"])
        purpose.load_state_dict(s["purpose"])
        return net.eval(), purpose.eval()
    return net.eval(), None
