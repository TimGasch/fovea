"""Short names such as 'Teilen': an icon is meant only if that text is nowhere on the screen."""
import re
from difflib import SequenceMatcher
from .german import german
from .icon_concepts import label

WRAP = re.compile(r"^(?:(?:click|press|tap|open|klick\w*|drück\w*)(?: on| auf)? )?(?:the |den |die |das )?(.+?)(?: (?:button|icon|symbol|schaltfläche|knopf|taste))?$")
QUOTED = re.compile(r"['\"„“‚‘’]([^'\"„“‚‘’]+)['\"“”‘’]")


def norm(text):
    return re.sub(r"[^\w]+", " ", text.casefold().replace("ß", "ss")).strip()


def name(text):
    """The bare name in a short instruction, or None for a longer sentence."""
    q = QUOTED.search(text)
    s = q[1] if q else WRAP.match(" ".join(text.casefold().split()))[1]
    s = " ".join(s.casefold().split())
    return s if 0 < len(s.split()) <= 4 else None


def visible(word, ocr, limit=.8):
    """True if a recognised text contains the name or nearly equals it."""
    w = norm(word)
    for o in ocr:
        t = norm(o[1])
        if w and t and (re.search(rf"\b{re.escape(w)}\b", t) or SequenceMatcher(None, w, t).ratio() >= limit):
            return True
    return False


def bare_concept(text, ocr, de=False):
    s = name(text)
    k = None if s is None else label(s)
    if k is None and de and s is not None:
        k = german(s)
    return None if k is None or visible(s, ocr) else k
