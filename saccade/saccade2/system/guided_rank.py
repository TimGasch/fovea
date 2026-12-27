"""Learned guided ranker. Element name, control type and spatial context per candidate."""
import re
import zlib
import numpy as np
import torch
from PIL import Image
from torch import nn
from .controls import controls
from .guided_edge import guided as rule
from .refine import clean

TYPES = [("dropdown", r"drop-?down|combo ?box|selector|picker"), ("field", r"field|input|text ?box|search ?box|search bar|address bar|box"),
         ("tab", r"tab"), ("checkbox", r"check ?box|radio button|toggle|switch"),
         ("menu", r"menu item|menu entry|menu|option|entry|item|row"), ("link", r"link|heading"),
         ("card", r"card|tile|chip|panel|thumbnail"), ("icon", r"icon|symbol|tool|arrow|chevron|logo"),
         ("button", r"button|key")]
NOUN = re.compile(r"\b(?:"+"|".join(p for _, p in TYPES)+r")s?\b")
RELS = [("left", r"(?:to the )?left of"), ("right", r"(?:to the )?right of"), ("above", r"(?:directly |just )?(?:above|over)"),
        ("below", r"(?:directly |just )?(?:below|under|beneath)"), ("near", r"next to|beside|near|by|between"),
        ("in", r"in|on|at|of|from|inside|within")]
SPLIT = re.compile(r",|\b(?:"+"|".join(p for _, p in RELS)+r")\b")
ZONES = [r"top|upper|header", r"bottom|lower|footer|taskbar|status bar", r"left", r"right", r"center|centre|middle"]
PLACE = re.compile(r"\b(?:at|in|on|near) (?:the )?(?:far )?(?:(?:top|bottom|upper|lower)[ -]?)?(?:left|right|top|bottom|center|middle)\b(?: (?:corner|side|edge|end|half))?")
FEATURES = 66
CROP = 32


def parse(text):
    """Return name, type index (0 = none), five zone flags, relation index, anchor phrase."""
    q = " ".join(text.casefold().split())
    quote = re.search(r"""(?:^|\s)['"‘“„](.+?)['"’”](?=\s|$|[,.])""", q)
    if quote:
        name, rest = quote[1], q[quote.end():]
        noun = NOUN.search(rest) or NOUN.search(q[:quote.start()])
        tail = rest
    else:
        head = re.sub(r"^(?:please )?(?:(?:click|tap|press)(?: on)?|select|choose|open|find|go to|use) ", "", q)
        head = re.sub(r"^the ", "", head)
        cut = SPLIT.search(head, 1)
        tail = head[cut.start():] if cut else ""
        head = head[:cut.start()] if cut else head
        nouns = list(NOUN.finditer(head))
        noun = nouns[-1] if nouns else None
        name = (head[:noun.start()]+" "+head[noun.end():]).strip() if noun else head
        name = name or head
    kind = next((i for i, (_, p) in enumerate(TYPES, 1) if noun and re.fullmatch("(?:"+p+")s?", noun[0])), 0)
    zones = [int(bool(re.search(r"\b(?:"+p+r")\b", tail))) for p in ZONES]
    if not PLACE.search(tail):
        zones = [int(bool(re.search(r"\b(?:"+p+r")\b(?! of)", tail))) for p in ZONES]
    tail = PLACE.sub(" ", tail)
    rel, anchor = 0, ""
    for i, (_, p) in enumerate(RELS, 1):
        m = re.search(r"\b(?:"+p+r")\b (?:the )?(.+)", tail)
        if m:
            rel, anchor = i, clean(m[1])
            break
    return clean(name), kind, zones, rel, anchor


def grams(s):
    s = f" {s} "
    return {s[i:i+3] for i in range(len(s)-2)}


class Texts:
    """Similarity of one phrase to every distinct recognised text."""
    def __init__(self, labels):
        self.unique = sorted(set(labels))
        self.index = {s: i for i, s in enumerate(self.unique)}
        self.words = [set(s.split()) for s in self.unique]
        self.grams = [grams(s) if s else set() for s in self.unique]

    def compare(self, phrase):
        out = np.zeros((len(self.unique)+1, 5), np.float32)
        words, tri = set(phrase.split()), grams(phrase)
        if not words:
            return out
        for i, s in enumerate(self.unique):
            if not s:
                continue
            n = len(words & self.words[i])
            out[i] = (s == phrase, n/len(words), n/len(self.words[i]),
                      2*len(tri & self.grams[i])/(len(tri)+len(self.grams[i])),
                      f" {phrase} " in f" {s} ")
        return out


def buckets(name, size=4096, limit=48):
    """Hashed words and trigrams. Bucket 0 is padding."""
    items = name.split()+sorted(grams(name))
    ids = [1+zlib.crc32(s.encode()) % (size-1) for s in items][:limit]
    return ids+[0]*(limit-len(ids))


class Page:
    """Everything that does not depend on the instruction."""
    def __init__(self, image, ocr, extra=()):
        w, h = self.size = image.size
        words = [(max(0, l), max(0, t), min(w, r), min(h, b), clean(s)) for (l, t, r, b), s, c in ocr
                 if c >= .42 and s.strip()]
        words = [a for a in words if a[0] < a[2] and a[1] < a[3]][:320]
        found = controls(image, [a[:4] for a in words], 256)
        self.boxes = np.array([a[:4] for a in words]+[tuple(b) for b in found]+list(extra), np.float32).reshape(-1, 4)
        n = len(words)
        self.source = np.zeros((len(self.boxes), 2), np.float32)
        self.source[:n, 0] = 1
        self.source[n:n+len(found), 1] = 1
        labels = [a[4] for a in words]
        self.texts = Texts(labels)
        none = len(self.texts.unique)
        ids = np.array([self.texts.index[s] for s in labels]+[none], int)
        b = self.boxes
        self.mid = (b[:, :2]+b[:, 2:])/2
        wb, wm = b[:n], self.mid[:n]
        k = len(b)
        self.slots = np.full((k, 5), none)
        self.gaps = np.ones((k, 5), np.float32)
        if n:
            x, y = self.mid[:, :1], self.mid[:, 1:]
            size = (wb[:, 3]-wb[:, 1])[None]
            inside = (wm[None, :, 0] > b[:, :1]) & (wm[None, :, 0] < b[:, 2:3]) & (wm[None, :, 1] > b[:, 1:2]) & (wm[None, :, 1] < b[:, 3:4])
            inside[np.arange(n), np.arange(n)] = True
            row = abs(wm[None, :, 1]-y) < .8*size
            over = (np.minimum(b[:, 2:3], wb[None, :, 2])-np.maximum(b[:, :1], wb[None, :, 0])) > 0
            far = 1e6
            cost = [np.where(inside, abs(wm[None, :, 0]-x)+abs(wm[None, :, 1]-y), far),
                    np.where(row & ~inside & (wb[None, :, 2] <= b[:, :1]+4), b[:, :1]-wb[None, :, 2], far),
                    np.where(row & ~inside & (wb[None, :, 0] >= b[:, 2:3]-4), wb[None, :, 0]-b[:, 2:3], far),
                    np.where(over & ~inside & (wb[None, :, 3] <= b[:, 1:2]+4), b[:, 1:2]-wb[None, :, 3], far),
                    np.where(over & ~inside & (wb[None, :, 1] >= b[:, 3:4]-4), wb[None, :, 1]-b[:, 3:4], far)]
            for j, c in enumerate(cost):
                i = c.argmin(1)
                ok = c[np.arange(k), i] < (far if j == 0 else .25*w)
                self.slots[ok, j] = ids[i[ok]]
                self.gaps[ok, j] = np.clip(c[np.arange(k), i][ok]/(.25*w), 0, 1)
        self.ids, self.n, self.none = ids, n, none
        bw, bh = b[:, 2]-b[:, 0], b[:, 3]-b[:, 1]
        self.geometry = np.stack([self.mid[:, 0]/w, self.mid[:, 1]/h, np.minimum(1, bw/w*4), np.minimum(1, bh/h*10),
                                  np.log(np.maximum(bw, 1)/np.maximum(bh, 1))/3, (self.slots[:, 0] < none).astype(np.float32)], 1)
        rgb = image.convert("RGB")
        self.crops = np.zeros((k, 3, CROP, CROP), np.uint8)
        for i, (l, t, r, z) in enumerate(b):
            m = 2+.12*(z-t)
            tile = rgb.resize((CROP, CROP), Image.Resampling.BILINEAR, (max(0, l-m), max(0, t-m), min(w, r+m), min(h, z+m)))
            self.crops[i] = np.asarray(tile).transpose(2, 0, 1)

    def features(self, text, point=None):
        """K,FEATURES matrix and hashed name for one instruction."""
        w, h = self.size
        k = len(self.boxes)
        name, kind, zones, rel, anchor = parse(text)
        sim = self.texts.compare(name)
        parts = [sim[self.slots[:, 0]], sim[self.slots[:, 1:]][:, :, [0, 1, 3]].reshape(k, 12), self.gaps]
        own = parts[0][:, 3]
        parts.append(np.stack([own-(own.max() if k else 0), np.full(k, np.log1p((parts[0][:, 0] > 0).sum())/3),
                               np.full(k, own.max() if k else 0)], 1))
        x, y = self.geometry[:, 0], self.geometry[:, 1]
        z = np.array(zones, np.float32)
        parts += [self.source, self.geometry, np.tile(z, (k, 1)),
                  z*np.stack([y, 1-y, x, 1-x, abs(x-.5)+abs(y-.5)], 1)]
        where = np.zeros((k, 12), np.float32)
        if rel and self.n:
            a = self.texts.compare(anchor)
            # The anchor phrase may carry extra words such as "group" or "search field".
            score = np.maximum(a[:, 3], a[:, 2]*(np.array([len(s) for s in self.texts.unique]+[0]) >= 3)*.9)
            best = score[self.ids[:self.n]]
            i = int(best.argmax())
            if best[i] > .35:
                dx, dy = ((self.mid-self.mid[i])/[w, h]).T
                where[:, 0] = best[i]
                where[:, 1] = np.clip(dx*4, -1, 1)
                where[:, 2] = np.clip(dy*4, -1, 1)
                where[:, 3] = np.exp(-12*abs(dx))
                where[:, 4] = np.exp(-12*abs(dy))
                where[:, 5] = np.exp(-12*np.hypot(dx, dy))
            where[:, 5+rel] = 1
        types = np.zeros((k, 10), np.float32)
        types[:, kind] = 1
        mark = np.zeros((k, 1), np.float32)
        if point is not None:
            mark[np.hypot(*(self.mid-np.array(point)).T) <= 3] = 1
        out = np.concatenate(parts+[where, types, mark], 1).astype(np.float32)
        if out.shape[1] != FEATURES:
            raise ValueError(out.shape)
        return out, buckets(name)


def rule_box(point):
    x, y = point
    return (x-8, y-8, x+8, y+8)


def conv(i, o, k, s=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k//2, bias=False), nn.BatchNorm2d(o), nn.ReLU())


class GuidedRanker(nn.Module):
    def __init__(self, width=128, size=4096):
        super().__init__()
        self.name = nn.Embedding(size, 64, padding_idx=0)
        self.look = nn.Sequential(conv(3, 16, 3, 2), conv(16, 32, 3, 2), conv(32, 64, 3, 2), nn.Conv2d(64, 64, 3, 2, 1),
                                  nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.mix = nn.Sequential(nn.Conv2d(FEATURES+128, width, 1), nn.ReLU(), nn.Conv2d(width, width, 1), nn.ReLU())
        self.score = nn.Sequential(nn.Conv2d(2*width, width, 1), nn.ReLU(), nn.Conv2d(width, 1, 1))

    def forward(self, crops, features, names):
        """crops K,3,32,32 · features Q,K,F · names Q,48 → logits Q,K"""
        look = self.look(crops)
        used = names.ne(0).unsqueeze(-1)
        name = (self.name(names)*used).sum(1)/used.sum(1).clamp_min(1)
        q, k, _ = features.shape
        shared = look[None].expand(q, -1, -1)
        x = torch.cat((features, shared, shared*name[:, None]), -1).transpose(1, 2).unsqueeze(2)
        x = self.mix(x)
        x = torch.cat((x, x.amax(-1, keepdim=True).expand_as(x)), 1)
        return self.score(x).reshape(q, k)


def applies(text):
    """Same trigger words as the rule based guided path."""
    return bool(NOUN.search(text.casefold()))


@torch.no_grad()
def locate(net, image, ocr, text):
    if not applies(text):
        return None
    point = rule(text, ocr, image.size)
    page = Page(image, ocr, [rule_box(point)] if point else [])
    if not len(page.boxes):
        return point
    f, names = page.features(text, point)
    z = net(torch.from_numpy(page.crops).float()/255, torch.from_numpy(f)[None], torch.tensor([names]))[0]
    x, y = page.mid[int(z.argmax())]
    return int(x), int(y)


def split_lines(ocr, text):
    """Add the queried name as its own box where OCR merged it into a longer line."""
    name = parse(text)[0]
    if len(name) < 2:
        return ocr
    out = list(ocr)
    pattern = re.compile(r"(?<!\w)"+r"\W+".join(map(re.escape, name.split()))+r"(?!\w)")
    for (l, t, r, b), s, c in ocr:
        low = s.casefold()
        if len(low) != len(s) or clean(s) == name:
            continue
        for m in pattern.finditer(low):
            w = (r-l)/len(s)
            out.append(([l+w*m.start(), t, l+w*m.end(), b], s[m.start():m.end()], c))
    return out
