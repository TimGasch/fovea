"""Second opinion for weak clicks of the packaged predictor: neighbour rule first, then the symbol network."""
import re
import numpy as np
from .adjacent import Adjacent, parse
from .aim import Aim, WEAK, functional
from .avatar import ASK, Avatars
from .bare_names import bare_concept, name, visible
from .exact import Exact
from .fuse import Fuse
from .icon_concepts import KEYS, read
from .icon_names import Named, query
from .icon_net import Symbols
from . import more_concepts, wording
from .layout import GENERIC, ORD, QUOTE, Layout, Position, about_place
from .matcher import Match, wanted
from .near_text import find as near_text
from .place import bonus
from .purpose import purpose as written_purpose
from .search_field import SearchField

FIELD = ("ranker", "guided", "ocr_span", "ocr_fragment")
ADJACENT = ("ranker", "ocr_span", "ocr_fragment", "zone", "absolute", "symbol", "anchor")
RELATION = re.compile(r"\b(?:left of|right of|above|below|under|beneath|next to|beside|between)\b")

VERB = re.compile(r"^(?:please )?(?:switch|toggle|change|choose|alternate|swap|move|decide)\b", re.I)
AHEAD = re.compile(r"(?:(?:please|click|press|tap|open|select|choose|switch|go|on|to|the)\s+)*", re.I)
PICTURE = re.compile(r"\b(?:icons?|symbols?|logos?|glyph|pictogram)\b")
CONTROL = re.compile(r"\b(?:buttons?|shapes?|signs?|marks?|arrows?|tool)\b")

# Arrows of the same look carry different names in OS-Atlas.
ARROW = r"(?:arrow|chevron|triangle|caret)"
LOOKS = [(re.compile(rf"\b{w}(?:[- ]?(?:pointing|facing))? {ARROW}|\b{ARROW} (?:pointing |facing )?(?:to the )?{w}\b"), tuple(KEYS.index(k) for k in g))
         for w, g in (("left", ("back", "previous")), ("right", ("forward", "next")), ("up(?:ward)?", ("scrollup", "tray")))]


def look(text, k):
    """All classes that look like the named arrow direction, or k itself."""
    s = " ".join(text.casefold().split())
    return next((g for p, g in LOOKS if k in g and p.search(s)), k)


def concept(text, read=read):
    """Concept of the target itself. Words behind a relation describe the neighbour."""
    s = " ".join(text.casefold().split())
    m = RELATION.search(s)
    return read(s[:m.start()].strip(" ,") if m and m.start() > 2 else s)


class Blend(Symbols):
    """Weighted mean of two symbol networks on the old concepts."""
    def __init__(self, first, second, weight):
        super().__init__(first.net, first.image, first.ocr)
        self.first, self.second, self.weight = first, second, weight

    def cut(self):
        self.boxes, self.x = self.first.cut()
        return self.boxes, self.x

    def scores(self):
        if self.p is None:
            self.cut()
            n = len(KEYS)
            self.p = (1-self.weight)*self.first.scores()[:, :n]+self.weight*self.second.scores()[:, :n]
        return self.p


class Extended:
    """One per screenshot. taus: threshold per old source."""
    def __init__(self, net, image, ocr, taus, limit=60, names=None, name_taus=None, place=0., anchor=9., bare=False, field=None, near=9., hidden=False, purposes=False, de=False, more=None, more_taus=None, strict=False, looks=False, share=0., second=None, words=False, doubt=None, match=None, match_taus=None, beside=False, colours=False, split=None, real=0., tiny=False, veto=None, second_opinion=None, join=None, line=0., position=None, avatar=0., purpose=None, fuse=None, exact=False, core=None):
        self.symbols = Symbols(net, image, ocr)
        self.symbols.split, self.symbols.real, self.symbols.tiny, self.symbols.join, self.symbols.line = split, real, tiny, join, line
        self.more = Symbols(more, image, ocr, share=self.symbols) if more is not None else None
        # doubt: (least probability of the new click, most probability of the old one) for the old glyph rule.
        self.looks, self.words, self.doubt = looks, words, doubt
        if share:
            # Old concepts ask both networks; share is the weight of the second one.
            other = self.more if second is None else Symbols(second, image, ocr, share=self.symbols)
            self.symbols = Blend(self.symbols, other, share)
        self.more_taus, self.strict, self.sure = more_taus or {}, strict, None
        self.named = Named(names, image, ocr) if names is not None else None
        # beside: a named neighbour text and the symbol network choose together (EXP-136).
        self.beside = beside
        for o in (self.symbols, self.more):
            if o is not None:
                o.colours, o.veto = colours, veto
        # match: text-image network, asked only when no concept was read. match_taus: (probability, similarity) per source.
        self.match, self.match_taus = Match(match, self.symbols, image, ocr) if match is not None else None, match_taus or {}
        # position: least confidence per kind of position instruction (count, neighbour, edge).
        self.position, self.where = position, None
        # avatar: least score of a round picture for 'profile picture' instructions.
        self.avatar, self.faces = avatar, None
        # purpose: text network and element picker for 'change how the list is sorted' (EXP-156).
        self.purpose, self.aim = purpose, None
        # fuse: network that weighs all hints of a symbol instruction (EXP-161).
        self.fuse, self.weigh = fuse, None
        # exact: last look at clicks that contradict the readable screen (EXP-166).
        self.exact, self.last = exact, None
        # core: direct core instead of the old ranker, where no rule and no other network decides (EXP-173).
        self.core, self.seen = core, None
        # second_opinion: (probability, similarity) to click with the matcher when the symbol network stays below its threshold.
        self.second_opinion = second_opinion
        self.place, self.anchor, self.bare, self.misread, self.hidden = place, anchor, bare, near, hidden
        self.name_taus = name_taus or {}
        self.purposes, self.de = purposes, de
        self.field = SearchField(field, image, self.symbols, ocr) if field else None
        self.image, self.ocr, self.taus, self.limit, self.near = image, ocr, taus, limit, None

    def symbol_meant(self, text, k):
        """The sentence may also mean readable text or an object. True only if a symbol is clearly meant."""
        t = text.casefold()
        if PICTURE.search(t):
            return True
        if self.words and (wording.phrase(concept(text, str)) == k or wording.bare(concept(text, str), k, self.ocr)):
            return True
        s = name(text)
        if s is not None and visible(s, self.ocr):
            return False
        return bool(CONTROL.search(t)) or s is not None and more_concepts.label(s) == k-more_concepts.OLD

    def symbol_beside(self, text, least=.1, reach=200., fall=60.):
        """The named symbol closest to the named neighbour text, or None."""
        q = parse(text)
        k = q and concept(q[0], wording.read if self.words else more_concepts.read)
        if k is None:
            return None
        s = self.more if self.more is not None and k >= more_concepts.OLD else self.symbols
        c = look(q[0], k) if self.looks else k
        p = s.scores()
        if not len(p):
            return None
        p = p[:, c] if isinstance(c, int) else p[:, list(c)].sum(1)
        b, side, best = s.boxes, q[2], None
        x, y = (b[:, 0]+b[:, 2])/2, (b[:, 1]+b[:, 3])/2
        for l, t, r, u in self.near.anchors(q[3], q[4]):
            d = np.hypot(np.maximum(0, np.maximum(l-b[:, 2], b[:, 0]-r)), np.maximum(0, np.maximum(t-b[:, 3], b[:, 1]-u)))
            row, column = (b[:, 1] < u) & (b[:, 3] > t), (b[:, 0] < r) & (b[:, 2] > l)
            right = (row & (x < l), row & (x > r), column & (y < t), column & (y > u), (x < l) | (x > r) | (y < t) | (y > u))[side]
            v = np.where(right & (p >= least) & (d <= reach), np.log(p+1e-6)-d/fall, -np.inf)
            i = int(v.argmax())
            if v[i] > -np.inf and (best is None or v[i] > best[0]):
                best = v[i], (int(x[i]), int(y[i]))
        return best and best[1]

    def ask(self, text, source, least):
        """Click of the text-image network if it reaches both limits, else None."""
        w = wanted(concept(text, str), self.ocr) if self.match is not None and source in self.match_taus else None
        f = self.match.find(w, text, self.place) if w else None
        return (f[:2], "match_net") if f and f[2] >= least[0] and f[3] >= least[1] else None

    def box_named(self, text):
        """Box of the drawing that a short name refers to, or None."""
        k = concept(text, wording.read if self.words else more_concepts.read)
        if k is None:
            k = concept(text+" icon", wording.read if self.words else more_concepts.read)
        if k is not None:
            s = self.more if self.more is not None and k >= more_concepts.OLD else self.symbols
            f = s.find(look(text, k) if self.looks else k, text, self.place)
            if f and f[2] >= .3:
                p = s.p[:, look(text, k)] if self.looks and not isinstance(look(text, k), int) else s.p[:, k]
                return s.boxes[int((p if p.ndim == 1 else p.sum(1)).argmax())]
        return None

    def box_drawn(self, text):
        """The same for names outside the known concepts, from the text-image network."""
        if self.match is None:
            return None
        f = self.match.find(" ".join(w for w in re.findall(r"[^\W_]+", text.casefold()) if w not in GENERIC) or text)
        if not f or f[2] < .4 or f[3] < .35:
            return None
        b = self.match.symbols.cut()[0]
        return b[int((np.abs((b[:, 0]+b[:, 2])/2-f[0])+np.abs((b[:, 1]+b[:, 3])/2-f[1])).argmin())]

    def layout(self):
        if self.where is None:
            self.where = Position(Layout(self.image, self.ocr, self.symbols.cut()[0]), self.box_named, self.box_drawn, (self.position or {}).get("nets"), self.image)
        return self.where

    def known(self, text, rule):
        """True if an edge or corner sentence names a symbol: 'the sidebar toggle icon at the top left', 'the center text button'."""
        if rule not in ("count", "edge", "corner") or re.search(r"\b"+ORD+r"\b", text, re.I) or re.search(r"\bone of the\b", text, re.I):
            return False
        return concept(text, wording.read if self.words else more_concepts.read) is not None

    def by_position(self, text):
        return self.layout().locate(text) if self.where is not None or about_place(text) else None

    def revise(self, text, point, source):
        """All steps, then the last look."""
        point, source = self.decide(text, point, source)
        direct = bool(self.core and self.core.get("direct") and source != "ranker" and self.for_core(text))
        weak = bool(self.core and source in self.core.get("over", ()))  # these steps are worse than even an unsure core (EXP-182)
        if self.core and (source == "ranker" or direct or weak):
            f = self.by_core(text)
            if f and (weak or f[1] >= self.core["least"]):
                point, source = f[0], "core"
        elif self.core and self.core.get("sure"):  # a very sure core overrules every step (EXP-196)
            f = self.by_core(text)
            if f and f[1] >= self.core["sure"]:
                point, source = f[0], "core"
        if self.exact:
            if self.last is None:
                self.last = Exact(self)
            f = self.last.revise(text, point, source)
            if f:
                return f
        return point, source

    def for_core(self, text):
        """True for sentences that count ('the third tab') or name two neighbours ('between A and B'): the core answers them (EXP-180)."""
        from .counting import parse as count
        s = QUOTE.sub(" q ", " ".join(text.split()))
        if re.search(r"\bbetween\b.+\band\b", s, re.I):
            return not VERB.search(s)  # 'switch between light and dark theme' is a function
        if self.core["direct"] == "between":
            return False  # counting stays with the old steps (EXP-181)
        q, m = count(text), re.search(r"\b"+ORD+r"\b", s, re.I)
        if q is None or q["edge"] or m is None or not AHEAD.fullmatch(s[:m.start()]):
            return False  # 'the logo on the last tab' does not count its target
        # 'the First name field': the words with the ordinal stand on the screen, nothing is counted
        said = [m[0].casefold() for m in re.finditer(r"\b"+ORD+r"\s+\w+", s, re.I)]
        return not any(w in " ".join(o[1].casefold().split()) for w in said for o in self.ocr)

    def by_core(self, text):
        """(point, probability) of the direct core, or None without elements."""
        import torch
        from . import icon_net
        from .core import screen
        from .direct import ready, vectors
        net, language, symbols = self.core["nets"]
        nets = [(net, language), *self.core.get("others", ())]  # cores that decide together (EXP-197)
        if self.seen is None:
            before, icon_net.BUDGET = icon_net.BUDGET, 768  # as in training
            try:
                s = screen(self.image, [o for o in self.ocr if o[1].strip()], symbols, self.core.get("parts", 0.))
            finally:
                icon_net.BUDGET = before
            with torch.inference_mode():
                if s:
                    s = dict(s, size=self.image.size)
                    if net.count is not None:
                        from .count import of
                        s["groups"] = of(s)
                self.seen = (s, [ready(s, g) for _, g in nets]) if s else (None, None)
        s, tensors = self.seen
        if s is None:
            return None
        with torch.inference_mode():
            p = sum(n([text], vectors(g, [text], 0), *t).log_softmax(1) for (n, g), t in zip(nets, tensors))
            p = (p/len(nets)).softmax(1)[0]
        i = int(p.argmax())
        b = s["boxes"][i]
        return (int((b[0]+b[2])/2), int((b[1]+b[3])/2)), float(p[i])

    def decide(self, text, point, source):
        """Profile pictures and position instructions first, everything else as before."""
        if self.avatar and ASK.search(text):
            if self.faces is None:
                self.faces = Avatars(self.image, self.ocr)
            f = self.faces.locate(text, self.layout(), bonus)
            if f and f[1] >= self.avatar:
                return f[0], "avatar"
        if self.position:
            f = self.by_position(text)
            if f and f[1] >= self.position[f[2]] and not self.known(text, f[2]):
                return f[0], "position_"+f[2]
        base = tuple(point), source
        point, source = self.revise_name(text, point, source)
        if self.fuse:
            f = self.by_hints(text, *base, point, source)
            if f:
                point, source = f
        if self.purpose:
            f = self.by_purpose(text, point, source)
            if f:
                return f
        return point, source

    def by_hints(self, text, base, base_source, point, source):
        """Click of the hint network for sentences that clearly mean a symbol, or None."""
        if source in ("guided", "search_field", "near_text", "ocr_span", "caption") or QUOTE.search(text) or functional(text) and not PICTURE.search(text):
            return None
        k = concept(text, wording.read if self.words else more_concepts.read)
        if not PICTURE.search(text) and (k is None or not self.symbol_meant(text, k)):
            return None
        if self.weigh is None:
            self.weigh = Fuse(self)
        if self.weigh.silent(text):
            return None
        f = self.weigh.choose(self.fuse["nets"], text, base, base_source, tuple(point), source)
        return (f[0], "fuse_net") if f and f[1]-f[2] > self.fuse["least"] else None

    def by_purpose(self, text, point, source):
        """Click of the purpose network, or None."""
        q = self.purpose
        if source in q.get("keep", ()):
            return None  # clear old clicks are more often right than this network (EXP-168)
        if functional(text):
            said, least = text, q["least"]
            if len(text.split()) <= 4 and any(o[1].strip().casefold() == text.strip().casefold() for o in self.ocr):
                return None  # the words themselves stand on the screen
            if len(text.split()) <= 2 and source in ("ocr_span", "ocr_fragment", "guided", "near_text"):
                return None
            if source in ("action", "caption") and re.search(r"\b(?:minimi[sz]e|maximi[sz]e|restore|close|new tab)\b", text, re.I):
                return None
        else:
            m = QUOTE.search(text)
            if not m or not q.get("hidden") or visible(m["q"], self.ocr) or source not in WEAK:
                return None
            said, least = m["q"], q["hidden"]
        if self.aim is None:
            L = self.layout().L
            if self.more is None or not len(L.items):
                return None
            self.aim = Aim(q["nets"][0], q["nets"][1], L, self.more, self.image.size)
        f = self.aim.locate(said, point, source)
        return (f[0], "purpose") if f and f[1] >= least else None

    def revise_name(self, text, point, source):
        """Return point, source. Unsure cases keep the old click."""
        if source in ADJACENT and RELATION.search(text.casefold()):
            if self.near is None:
                self.near = Adjacent(self.image, self.ocr, self.symbols if self.anchor <= 1 else None, sure=self.anchor)
            if self.beside:
                f = self.symbol_beside(text)
                if f:
                    return f, "beside_net"
            p = self.near.locate(text)
            if p is not None and p[2] <= self.limit:
                return p[:2], "adjacent"
        if source == "ranker" and self.misread <= 1:
            f = near_text(text, self.ocr)
            if f and f[2] >= self.misread:
                return f[:2], "near_text"
        if self.field is not None and source in FIELD:
            f = self.field.find(text, point)
            if f and f[2] >= self.field.limit:
                return f[:2], "search_field"
        k = None
        if self.more is not None:
            k = concept(text, wording.read if self.words else more_concepts.read)
            s = name(text) if k is None else None
            if s is not None and self.bare and bare_concept(text, self.ocr, self.de) is None:
                n = more_concepts.label(s)
                k = None if n is None or visible(s, self.ocr) else more_concepts.OLD+n
            if self.strict and k is not None and k >= more_concepts.OLD and not self.symbol_meant(text, k):
                k = concept(text, more_concepts.read_old)
            if k is not None and k >= more_concepts.OLD:
                f = self.more.find(k, text, self.place) if source in self.more_taus else None
                self.sure = f and f[2]
                if f and f[2] >= self.more_taus[source]:
                    return f[:2], "more_net"
                return self.second_opinion and self.ask(text, source, self.second_opinion) or (tuple(point), source)
        if source in self.taus:
            k = concept(text) if self.more is None else k
            if k is None and self.bare:
                k = bare_concept(text, self.ocr, self.de)
            if k is None and self.purposes:
                k = written_purpose(text)
            f = None if k is None else self.symbols.find(look(text, k) if self.looks else k, text, self.place)
            if f and f[2] >= self.taus[source]:
                return f[:2], "symbol_net"
        elif source == "glyph" and self.doubt and k is not None:
            c = look(text, k) if self.looks else k
            f = self.symbols.find(c, text, self.place)
            if f and f[2] >= self.doubt[0] and self.symbols.at(c, point) <= self.doubt[1]:
                return f[:2], "symbol_net"
        if self.second_opinion and k is not None:
            f = self.ask(text, source, self.second_opinion)
            if f:
                return f
        if self.match is not None and k is None and source in self.match_taus:
            w = wanted(concept(text, str), self.ocr)
            f = self.match.find(w, text, self.place) if w else None
            self.sure = f and f[2:]
            if f and f[2] >= self.match_taus[source][0] and f[3] >= self.match_taus[source][1]:
                return f[:2], "match_net"
        if self.named is not None and source in self.name_taus:
            n = name(text) if self.hidden else None
            if self.hidden and (n is None or visible(n, self.ocr)):
                return tuple(point), source
            f = self.named.find(n or query(text))
            if f and f[2] >= self.name_taus[source]:
                return f[:2], "name_net"
        return tuple(point), source
