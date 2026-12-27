"""Symbol network: does an image region show the named concept? Trained from scratch on OS-Atlas."""
import os
import re
import numpy as np
import torch
from .weights_io import load as load_weights
from PIL import Image
from torch import nn
from .controls import controls
from .icon_concepts import KEYS, read
from .colour import bonus as tint
from .nano import conv
from .place import bonus, fits

OTHER = len(KEYS)
LIMIT = 120


def surely_text(ocr):
    """OCR often reads symbols as single letters. Only clear words may hide proposals."""
    return [b for b, s, c in ocr if len(re.findall(r"[^\W_]", s)) >= 3 and c > .65 and b[2]-b[0] > 1.3*(b[3]-b[1])]


def wordlike(s):
    """Share of the characters of an OCR line that belong to real words or numbers."""
    n = good = 0
    for w in re.findall(r"[^\W_]+", s):
        n += len(w)
        cased = any(c.isupper() or c.islower() for c in w)
        if w.isdigit() and len(w) >= 2 or len(w) >= 3 and (not cased or w.islower() or w.isupper() or w[0].isupper() and w[1:].islower()):
            good += len(w)
    return good/max(n, 1)


BUDGET = int(os.environ.get("BUDGET", 512))


def proposals(image, ocr, old=False, split=None, real=0., tiny=False, join=None, line=0.):
    """Symbol sized proposals (l, t, r, b) in pixels. old=True repeats EXP-096."""
    if real:
        ocr = [o for o in ocr if wordlike(o[1]) >= real]
    boxes = controls(image, [o[0] for o in ocr] if old else surely_text(ocr), BUDGET, split, tiny, join, line)
    side = np.maximum(boxes[:, 2]-boxes[:, 0], boxes[:, 3]-boxes[:, 1])
    return boxes[side <= LIMIT*max(1, image.height/1080)]


def crops(image, boxes):
    """N x 6 x 32 x 32 uint8. Channels 0-2 tight view, 3-5 three times wider surroundings."""
    pad = 260
    a = np.pad(np.asarray(image.convert("RGB")), ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    im = Image.fromarray(a)
    out = np.zeros((len(boxes), 6, 32, 32), np.uint8)
    for i, (l, t, r, b) in enumerate(boxes):
        # Some labelled boxes lie outside the screenshot.
        x, y = min(max((l+r)/2, 0), image.width)+pad, min(max((t+b)/2, 0), image.height)+pad
        side = max(r-l, b-t, 12)*1.2
        for j, s in enumerate((side, 3*side)):
            s = min(s, 2*pad-8)
            view = im.resize((32, 32), Image.Resampling.BILINEAR, box=(x-s/2, y-s/2, x+s/2, y+s/2))
            out[i, 3*j:3*j+3] = np.asarray(view).transpose(2, 0, 1)
    return out


class IconNet(nn.Module):
    def __init__(self, classes=OTHER+1):
        super().__init__()
        self.body = nn.Sequential(conv(6, 32), conv(32, 64, stride=2), conv(64, 96), conv(96, 128, stride=2),
                                  conv(128, 160, stride=2))
        # A linear layer over 160*4*4 inputs, written as 1x1 convolutions to run on the GPU backend.
        self.head = nn.Sequential(nn.Conv2d(2560, 192, 1), nn.ReLU(), nn.Dropout(.2), nn.Conv2d(192, classes, 1))

    def forward(self, x):
        x = self.body(x.float()/127.5-1)
        return self.head(x.reshape(len(x), -1, 1, 1)).flatten(1)


def load(path, names=None):
    state = load_weights(path, map_location="cpu", weights_only=True)
    assert state["names"] == (names or KEYS)
    nets = []
    for m in state.get("members", [state.get("model")]):
        nets.append(IconNet(len(state["names"])+1))
        nets[-1].load_state_dict(m)
    return nets[0].eval() if len(nets) == 1 else Mean(nets).eval()


class Mean(torch.nn.Module):
    """Averages the probabilities of several networks; returns logs so that softmax gives the mean."""
    def __init__(self, nets):
        super().__init__()
        self.nets = torch.nn.ModuleList(nets)

    def forward(self, x):
        return torch.stack([n(x).softmax(1) for n in self.nets]).mean(0).clamp_min(1e-12).log()


class Symbols:
    colours, split, real, tiny, veto, join, line = False, None, 0., False, None, None, 0.
    """Scores all proposals of one screen once, then answers any number of instructions."""
    def __init__(self, net, image, ocr, share=None):
        """share: another Symbols of the same screen whose proposals and crops are reused."""
        self.net, self.image, self.ocr, self.share, self.p, self.x = net, image, ocr, share, None, None

    def cut(self):
        if self.x is None:
            if self.share is not None:
                self.boxes, self.x = self.share.cut()
            else:
                self.boxes = proposals(self.image, self.ocr, split=self.split, real=self.real, tiny=self.tiny, join=self.join, line=self.line)
                self.x = torch.from_numpy(crops(self.image, self.boxes))
        return self.boxes, self.x

    @torch.inference_mode()
    def scores(self):
        if self.p is None:
            x = self.cut()[1]
            self.p = (torch.cat([self.net(b).softmax(1) for b in x.split(256)]) if len(x) else torch.zeros(0, OTHER+1)).numpy()
        return self.p

    def find(self, concept, text="", weight=0.):
        """Point and probability of the best proposal, or None. Place words in text break ties."""
        p = self.scores()
        if not len(p):
            return None
        q = p[:, concept] if isinstance(concept, int) else p[:, list(concept)].sum(1)
        score = np.log(q+1e-6)
        if weight and text:
            score = score+weight*bonus(text, self.boxes, self.image.size)
        if self.colours and text:
            score = score+tint(text, self.cut()[1])
        i = int(score.argmax())
        if self.veto is not None and text:
            # A symbol in the wrong half loses against a sure one (probability >= veto) in the named half.
            ok = fits(text, self.boxes, self.image.size)
            if not ok[i] and (ok & (q >= self.veto)).any():
                i = int(np.where(ok & (q >= self.veto), score, -np.inf).argmax())
        l, t, r, b = self.boxes[i]
        return int((l+r)/2), int((t+b)/2), float(q[i])

    def at(self, concept, point, slack=3):
        """Best probability of a concept among the proposals under a point, 0 without any."""
        p = self.scores()
        if not len(p):
            return 0.
        q = p[:, concept] if isinstance(concept, int) else p[:, list(concept)].sum(1)
        b, (x, y) = self.boxes, point
        under = (b[:, 0]-slack <= x) & (x <= b[:, 2]+slack) & (b[:, 1]-slack <= y) & (y <= b[:, 3]+slack)
        return float(q[under].max()) if under.any() else 0.

    def locate(self, text):
        k = read(text)
        return None if k is None else self.find(k)
