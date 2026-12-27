"""Compares the words of an instruction with every proposed symbol. For names outside the known concepts (EXP-132)."""
import re
import numpy as np
import torch
from .bare_names import name, visible
from .icon_names import ids, query
from .place import bonus

COLOUR = re.compile(r"\b(?:red|green|blue|yellow|orange|purple|pink|black|white|gr[ae]y|brown|small|little|tiny|big|large|round|colou?red|filled|outlined|plain|simple)\b ?")
PICTURE = re.compile(r"\b(?:icons?|symbols?|logos?|glyph|pictogram)\b")


def wanted(text, ocr):
    """Name of the pictured thing, or None if the sentence may mean readable text."""
    q = query(text)
    s = " ".join(COLOUR.sub("", q).split()) or q
    if PICTURE.search(text.casefold()):
        return s
    n = name(text)
    return None if n is None or visible(s, ocr) or not text.casefold().startswith("the ") else s


class Match:
    """One per screenshot. Shares proposals and crops with the symbol network."""
    def __init__(self, net, symbols, image, ocr):
        self.net, self.symbols, self.image, self.ocr, self.e, self.said = net, symbols, image, ocr, None, {}

    @torch.inference_mode()
    def similar(self, words):
        """Boxes and one logit per proposal."""
        boxes, x = self.symbols.cut()
        if self.e is None:
            self.e = torch.cat([self.net.look(b) for b in x.split(256)]) if len(x) else torch.zeros(0, 128)
        if words not in self.said:
            self.said[words] = ((self.e@self.net.say(ids([words])).T)[:, 0]*self.net.scale.exp().clamp(max=60)).numpy()
        return boxes, self.said[words]

    def find(self, words, text="", weight=0.):
        """Point, probability among the proposals of this screen, cosine similarity."""
        boxes, s = self.similar(words)
        if not len(s):
            return None
        t = s+weight*bonus(text, boxes, self.image.size) if weight and text else s
        i = int(t.argmax())
        mid = (boxes[:, :2]+boxes[:, 2:])/2
        p = np.exp(s-s.max())
        p /= p.sum()
        # Nested proposals of one control share their probability.
        return int(mid[i, 0]), int(mid[i, 1]), float(p[np.abs(mid-mid[i]).max(1) <= 12].sum()), float(s[i]/float(self.net.scale.exp().clamp(max=60)))
