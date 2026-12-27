"""Finds the control that serves a named purpose ('change how the list is sorted') among all texts and drawings (EXP-156)."""
import re
import numpy as np
import torch
from . import more_concepts
from .counting import Picker
from .purpose_net import batch, symbols, words
from .refine import clean

VERB = re.compile(r"^(?:please |now |just |i (?:want|need|would like) to |let me |how do i |where (?:do|can) i )*(?:accept|access|activate|add|adjust|agree|align|allow|answer|apply|approve|archive|arrange|ask|assign|attach|back|begin|block|book|bookmark|bring|browse|buy|calculate|call|"
                  r"cancel|capture|cast|change|chat|check|choose|clear|close|collapse|comment|compare|compute|configure|confirm|connect|contact|continue|convert|copy|create|crop|customi[sz]e|cut|decline|decrease|delete|deselect|disable|"
                  r"discard|disconnect|dismiss|display|divide|donate|download|draw|duplicate|edit|eject|empty|enable|end|enlarge|enter|erase|evaluate|exit|expand|explore|export|fast|favou?rite|fetch|fill|filter|find|finish|fit|flip|follow|"
                  r"fork|format|forward|get|give|go|group|hand|head|hear|help|hide|highlight|import|increase|indent|insert|inspect|install|invite|join|jump|keep|launch|learn|leave|like|link|listen|load|locate|lock|log|look|loop|lower|magnify|"
                  r"make|manage|mark|maximi[sz]e|measure|merge|message|minimi[sz]e|modify|move|multiply|mute|name|narrow|navigate|open|order|organi[sz]e|paint|pan|paste|pause|pay|pick|pin|place|play|post|preview|print|proceed|publish|"
                  r"pull|purchase|push|put|quit|raise|rate|reach|read|rearrange|recall|record|redo|reduce|refresh|register|reject|reload|remind|remove|rename|repeat|replace|reply|report|request|reset|resi[sz]e|restart|restore|resume|return|"
                  r"reveal|reverse|review|rewind|rotate|run|save|scan|schedule|scroll|search|see|select|send|set|share|shop|shorten|show|shrink|shuffle|sign|silence|skip|snooze|sort|speak|speed|split|star|start|stay|stop|store|submit|"
                  r"subscribe|subtract|suggest|switch|sync|let|have|list|drop|limit|swap|fix|include|grab|hold|clean|wipe|protect|correct|avoid|throw|define|collect|shut|transfer|control|build|prevent|step|remember|alter|exclude|shift|extend|combine|"
                  r"separate|restrict|discover|complete|release|examine|roll|drag|specify|unfold|generate|lift|freeze|kill|stretch|fold|tune|execute|exchange|advance|describe|detach|tidy|improve|refuse|trace|catch|support|provide|renew|terminate|permit|monitor|"
                  r"notify|contribute|withdraw|suspend|identify|recover|ignore|extract|interrupt|scale|append|cover|suppress|mirror|boost|delay|explain|colour|fire|pop|deny|label|sketch|isolate|solve|trigger|revert|relocate|retrieve|double|acknowledge|"
                  r"reorder|focus|detect|commit|slide|cycle|invert|wrap|compose|clone|revoke|outline|mix|dim|darken|brighten|trim|snap|cross|rub|dictate|encrypt|animate|queue|unpack|refine|reopen|redirect|embed|strike|deactivate|reinstall|"
                  r"undock|dock|expose|look up|tag|take|talk|tell|test|toggle|track|transform|translate|try|turn|type|underline|undo|unfollow|unlock|unmute|unpin|update|upgrade|upload|use|verify|view|visit|vote|watch|widen|write|zoom)\b", re.I)
WEAK = ("ranker", "symbol_net", "more_net", "match_net", "ocr_span", "ocr_fragment", "action", "symbol", "glyph", "contour", "guided", "zone", "absolute", "near_text", "caption", "icon_memory", "search_field", "adjacent", "neighbor", "template")



MEANING = [(re.compile(p, re.I), w) for p, w in (
    (r"^\W*\d{1,2}[:.]\d\d(?: ?[ap]\.?m\.?)?\W*(?:\d{1,2}[./-]\d{1,2}[./-]\d{2,4})?\W*$", "clock time"), (r"^\W*\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\W*$|^\d{4}/\d{1,2}/\d{1,2}$", "date calendar"),
    (r"^\W*-?\d{1,3} ?°(?: ?[CF]\b)?(?:\W.*)?$", "temperature weather"), (r"^\W*\d{1,4} ?%\W*$", "zoom percent"), (r"^(?:https?://|www\.)\S+$|^[\w-]+(?:\.[\w-]+)+/\S*$", "web address link"),
    (r"^\W*[\w.+-]+@[\w-]+\.\w+\W*$", "email address"), (r"^\W*(?:[€$£]\s?\d[\d.,]*|\d[\d.,]*\s?(?:€|\$|£|EUR|USD))\W*$", "price amount"), (r"^[\d.,\s]+$", "number"))]


def meaning(text):
    """Times, dates, prices and the like are described by their kind."""
    t = " ".join(text.split())
    return next((w for p, w in MEANING if p.match(t)), t)


STOP = set("the and for with this that from into onto your you are not all any its has have get got let make makes made show shows open change switch turn set put use new more some other another one out off how what where when which who "
           "want need would like please now just only then them they their there here can could should will does did about back page see look find take give keep go in on to of".split())


def stem(w):
    for e in ("ations", "ation", "ings", "ing", "ies", "ers", "er", "ed", "es", "s", "en", "e"):
        if w.endswith(e) and len(w)-len(e) >= 3:
            return w[:-len(e)]
    return w


def functional(text):
    return bool(VERB.match(text.strip())) and not re.search(r"""['"“‘„].+['”’"“]""", text)


class Aim:
    def __init__(self, net, pickers, layout, more, size):
        """more: symbol network with all concepts on the same screen."""
        self.net, self.pickers, self.L, self.more, self.size = net, pickers, layout, more, size
        self.T = None

    @torch.inference_mode()
    def prepare(self):
        L = self.L
        texts = [e[1] for e in L.items]
        lab = [re.sub(r"[^\w\s+\-=×÷&'%°€$?!/.]", " ", meaning(t)).strip() or "?" for t in texts]
        self.T = torch.cat([self.net(batch(lab[i:i+256]), 1) for i in range(0, len(lab), 256)]) if lab else torch.zeros(0, 192)
        self.has = np.array([bool(re.search(r"\w", t)) for t in texts])
        p = self.more.scores()[:, :len(more_concepts.ALL)]
        b = self.more.boxes
        self.I = np.zeros((len(L.items), p.shape[1]), np.float32)
        self.other = np.ones(len(L.items), np.float32)
        for i, e in enumerate(L.items):
            d = e[3]
            if d is None or not len(b):
                continue
            near = np.flatnonzero((np.abs(b-np.asarray(d)).max(1) <= 3) | ((b[:, 0] >= d[0]-3) & (b[:, 1] >= d[1]-3) & (b[:, 2] <= d[2]+3) & (b[:, 3] <= d[3]+3)))
            if len(near):
                self.I[i] = p[near].max(0)
                self.other[i] = 1-min(1., float(p[near].max(1).max()))
        self.C = symbols(self.net)
        self.low = [set(words(t)) for t in texts]
        self.stems = [{stem(w) for w in k if len(w) > 2} for k in self.low]
        # How near every other element is, 1 = touching, 0 = far away.
        q = L.boxes
        if len(q):
            dx = np.maximum(np.maximum(q[:, None, 0]-q[None, :, 2], q[None, :, 0]-q[:, None, 2]), 0)
            dy = np.maximum(np.maximum(q[:, None, 1]-q[None, :, 3], q[None, :, 1]-q[:, None, 3]), 0)
            d = (dx+1.3*dy)/L.s
            self.near = np.exp(-d/110)
            np.fill_diagonal(self.near, 0)
            # A heading above speaks for everything below it, not the other way round.
            self.above = np.exp(-d/170)*(L.cy[None] < L.cy[:, None]-4)
        B, W, H, s = L.boxes, *self.size, L.s
        self.G = np.stack([L.cx/W, L.cy/H, np.log((B[:, 2]-B[:, 0]).clip(1)/s/30), np.log((B[:, 3]-B[:, 1]).clip(1)/s/20), L.kind == 0, L.kind == 1, L.kind == 2, [min(3, len(t)/12) for t in texts], [len(t) > 32 for t in texts],
                           [len(words(t)) if self.has[i] else 0 for i, t in enumerate(texts)]], 1).astype(np.float32) if len(L.items) else np.zeros((0, 10), np.float32)

    @torch.inference_mode()
    def features(self, text, point, source):
        if self.T is None:
            self.prepare()
        n = len(self.L.items)
        if not n:
            return None
        v = self.net(batch([text]), 0)[0]
        t = (self.T@v).numpy()*self.has
        c = (self.C@v).numpy()
        z = np.sort(c)[::-1]
        q = np.exp((c-z[0])*12)
        i1, i2 = (self.I*c).max(1), (np.sqrt(self.I)*q).max(1)
        rank = lambda x: np.argsort(np.argsort(-x))
        w = set(words(text))
        over = np.array([len(w & k)/max(1, len(k)) for k in self.low], np.float32)*self.has
        ask = {stem(x) for x in w if len(x) > 2 and x not in STOP}
        hit = np.array([len(ask & k)/max(1, len(ask)) for k in self.stems], np.float32)*self.has
        rare = hit/np.sqrt(max(1, (hit > 0).sum()))
        around = np.stack([(self.near*rare).max(1), (self.above*rare).max(1), (self.near*(t.clip(.3)-.3)).max(1), hit, rare], 1).astype(np.float32)
        B = self.L.boxes
        here = ((B[:, 0]-4 <= point[0]) & (point[0] <= B[:, 2]+4) & (B[:, 1]-4 <= point[1]) & (point[1] <= B[:, 3]+4)).astype(np.float32)
        s = np.zeros((n, len(WEAK)), np.float32)
        if source in WEAK:
            s[:, WEAK.index(source)] = here
        best = np.maximum(t, i1)
        X = np.stack([t, t-t.max(), 1/(1+rank(t)), t > .6, i1, i1-i1.max(), i2, 1/(1+rank(i2)), self.other, over, over == 1, here, best-np.sort(best)[-min(2, n)], np.full(n, z[0]), np.full(n, t.max()), np.full(n, i2.max()),
                      np.full(n, len(w)/10)], 1).astype(np.float32)
        return np.concatenate([X, self.G, s, around], 1)

    @torch.inference_mode()
    def locate(self, text, point, source):
        """(point, probability) or None."""
        X = self.features(text, point, source)
        if X is None:
            return None
        x = torch.from_numpy(X)
        p = torch.stack([m(x).softmax(0) for m in self.pickers]).mean(0).numpy()
        i = int(p.argmax())
        return self.L.point(i), float(p[i])
