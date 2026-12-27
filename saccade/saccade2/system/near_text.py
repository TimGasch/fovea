"""Recognised text that differs from the wanted name only by small reading errors."""
import re
from difflib import SequenceMatcher
from .bare_names import name, norm

CONFUSED = str.maketrans({"0": "o", "1": "l", "i": "l", "|": "l", "ä": "a", "ö": "o", "ü": "u", "é": "e", "è": "e", "ı": "l"})


def squeeze(text):
    """Letters only, without spaces; characters that look alike become equal."""
    s = re.sub(r"[^\w]+", "", text.casefold().replace("ß", "b").replace("ss", "b"))
    return s.translate(CONFUSED)


def exact(word, ocr):
    w = norm(word)
    return any(re.search(rf"\b{re.escape(w)}\b", norm(o[1])) for o in ocr) if w else True


def find(text, ocr, least=5):
    """x, y, similarity and lead over the second best text; None for sentences, short or exactly visible names."""
    n = name(text)
    if n is None:
        return None
    w = squeeze(n)
    if len(w) < least or exact(n, ocr):
        return None
    best = []
    for o in ocr:
        t = squeeze(o[1])
        if t and .5 < len(t)/len(w) < 2:
            m = SequenceMatcher(None, w, t, autojunk=False)
            if m.quick_ratio() >= .6:
                best.append((m.ratio(), t, o[0]))
    if not best:
        return None
    best.sort(key=lambda a: -a[0])
    r, _, b = best[0]
    second = best[1][0] if len(best) > 1 else 0.
    return int((b[0]+b[2])/2), int((b[1]+b[3])/2), r, r-second
