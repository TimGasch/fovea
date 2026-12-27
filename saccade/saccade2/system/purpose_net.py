"""Matches the purpose named by an instruction with labels and symbol names (EXP-156). Trained from scratch on written examples.
Every word is the sum of hashed letter groups, so unknown words still share parts with known ones."""
import re
import zlib
import torch
from .weights_io import load as load_weights
from torch import nn

BUCKETS, MAX = 40000, 24
CAMEL = re.compile(r"(?<=[a-zäöüß])(?=[A-ZÄÖÜ])")


def words(text):
    t = CAMEL.sub(" ", text).casefold().replace("ß", "ss").replace("’", "'")
    return re.findall(r"[^\W_]+(?:'[a-z]+)?|[+\-=×÷√%&@#?!<>€$°]", t)[:MAX] or ["?"]


def grams(word):
    w = f"<{word}>"
    out = [w]+[w[i:i+n] for n in (3, 4, 5) for i in range(len(w)-n+1)]
    return [1+zlib.crc32(g.encode()) % (BUCKETS-1) for g in dict.fromkeys(out)]


def batch(texts, cache={}):
    """Index tensors: grams per word (flat with offsets) and the padded word layout."""
    flat, offsets, rows = [], [], []
    for t in texts:
        r = []
        for w in words(t):
            g = cache.get(w)
            if g is None:
                g = cache[w] = grams(w)
            offsets.append(len(flat))
            flat += g
            r.append(len(offsets))
        rows.append(r)
    n = max(map(len, rows))
    return torch.tensor(flat), torch.tensor(offsets), torch.tensor([r+[0]*(n-len(r)) for r in rows])


class Purpose(nn.Module):
    def __init__(self, d=192, layers=2, heads=6, drop=.1, icons=255):
        super().__init__()
        self.emb = nn.EmbeddingBag(BUCKETS, d, mode="mean")
        self.pos = nn.Embedding(MAX+1, d)
        self.role = nn.Embedding(2, d)  # 0 instruction, 1 label
        layer = nn.TransformerEncoderLayer(d, heads, 2*d, drop, "gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.gate = nn.Linear(d, 1)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.icons = nn.Embedding(icons, d)
        self.scale = nn.Parameter(torch.tensor(2.6))
        nn.init.normal_(self.emb.weight, std=.3)
        nn.init.normal_(self.pos.weight, std=.02)
        nn.init.normal_(self.role.weight, std=.02)
        self.skip = nn.Linear(d, d, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, b, role):
        flat, off, rows = b
        w = torch.cat([torch.zeros(1, self.emb.embedding_dim), self.emb(flat, off)])
        pad = rows == 0
        v = w[rows]
        x = v+self.pos(torch.arange(rows.shape[1]))+self.role(torch.tensor(role))
        x = self.body(self.drop(x), src_key_padding_mask=pad)
        a = self.gate(x)[..., 0].masked_fill(pad, -1e4).softmax(1)[..., None]
        # The weighted words themselves also reach the output, the blocks only refine them.
        return nn.functional.normalize(self.out((a*x).sum(1))+self.skip((a*v).sum(1)), dim=1)


def symbols(net):
    """One direction per symbol class."""
    return nn.functional.normalize(net.icons.weight, dim=1)


def load(path):
    s = load_weights(path, map_location="cpu", weights_only=True)
    net = Purpose(**s["config"])
    net.load_state_dict(s["model"])
    return net.eval()
