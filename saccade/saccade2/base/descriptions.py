import re
from .actions import resolve

def describe(icons,ocr,prompt):
    text=prompt.casefold().strip()
    if re.search(r'\s[-|–—]\s|\((?:alt|ctrl|shift)\b|\b(?:link in|opens? in)\b',text):return None
    if not (re.search(r'\b(?:icon|logo|symbol|glyph|button|arrow|key|taskbar|toolbar|menu|follow|current|my|this|the|previous|selected|me|another|your|recent|playback|access|additional)\b',text)
            or re.match(r'(?:dismiss|configure|navigate|bring|switch|duplicate|store|undo|display|highlight|show|increase|reduce|decrease|reverse|hide|return|view|look|expand|start|locate|enlarge|go)\b',text)):
        return None
    return resolve(icons,ocr,prompt)
