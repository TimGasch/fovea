"""Resolve a uniquely named control inside a possibly merged OCR line."""
import re
from difflib import SequenceMatcher
from .refine import clean


def target(prompt):
    quoted = re.search(r"""['"‘“](.+?)['"’”]""", prompt)
    if quoted:
        return quoted[1]
    direct = re.sub(r"^(?:click(?: on)?|select|open|tap|press|klicke auf)\s+", "", prompt.strip(), flags=re.I)
    control = re.match(r"(?:the )?(?:(?:green|blue|red|yellow|white|black) )?(.+?) (?:button|tab|link|tool|field|dropdown|menu item|checkbox)\b", direct, re.I)
    return control[1] if control else direct


def locate(ocr, prompt):
    name = target(prompt).strip()
    key = clean(name).replace(" ", "")
    if not key or len(key) > 80:
        return None
    hits = {}
    for (x,y,r,b), raw, _ in ocr:
        text = raw.strip()
        if not text or r <= x or b <= y:
            continue
        def add(start, end, score):
            point = (round(x+(r-x)*(start+end)/(2*len(text))), round((y+b)/2))
            hits[point] = max(score, hits.get(point, 0))
        if text.casefold() == name.casefold():
            add(0, len(text), 1.0)
            continue
        if len(key) < 3 and name != "ß":
            continue
        words = list(re.finditer(r"[^\W_]+", text))
        tokens = [clean(w[0]) for w in words]
        for i, word in enumerate(words):
            part = ""
            for j in range(i,len(words)):
                part += tokens[j]
                if len(part) > len(key)+2:
                    break
                if abs(len(part)-len(key)) > 2:
                    continue
                if part == key:
                    score = 0.99
                elif "ß" in name and part == clean(name.replace("ß","b")).replace(" ",""):
                    score = 0.96
                elif len(key) >= 5 and part[0] == key[0]:
                    score = SequenceMatcher(None, key, part, autojunk=False).ratio()
                    if score < 0.88:
                        continue
                else:
                    continue
                add(word.start(), words[j].end(), score)
    best = sorted(hits, key=hits.get, reverse=True)
    if best and (len(best)==1 or hits[best[0]]-hits[best[1]] > 0.035):
        return best[0]
    return None
