def expanded(merged,k=128):
    return merged[:k]+[p for p in merged[k:] if "ocr" in p][:384]
import re
import unicodedata


def clean(text):
    text=unicodedata.normalize("NFKD",text.casefold())
    text="".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.findall(r"[^\W_]+",text)) or text.strip()


def select(logits,labels,prompt):
    first=int(logits.argmax())
    text=prompt.strip().casefold()
    # Ignore reference labels after relational prepositions.
    subject=re.split(r"\b(?:next to|beside|left of|right of|above|below|under|between|near|adjacent to|following|before|after)\b",text)[0].strip()
    quoted=re.search(r"""['"“‘„](.+?)['"”’“]""",subject)
    if quoted:
        direct=quoted[1]
    elif subject!=text:
        return first
    else:
        direct=re.sub(r'^(?:click(?: on)?|select|choose|press|tap|open|klicke auf)\s+','',text)
    key=clean(direct)
    if not key:
        return first
    normalized=[clean(x) if x else '' for x in labels]
    matches=[i for i,x in enumerate(normalized) if x==key]
    if not matches and not quoted and subject==text:
        # Only the name immediately before a control noun is eligible.
        matches=[i for i,x in enumerate(normalized) if len(x)>=3 and x not in ('the','and','for','top','left','right')
                 and re.search(r'(?<!\w)'+re.escape(x)+r' (?:button|tab|field|menu item|dropdown|link|checkbox|heading|option|tool)\b',key)]
    return matches[0] if len(matches)==1 else first
