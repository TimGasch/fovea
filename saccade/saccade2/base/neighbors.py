"""Resolve a directional reference to an adjacent control in original pixels."""
import re
import numpy as np
from . import spans
from .refine import clean
from .icon_memory import action

rel=re.compile(r"\b(?:to (?:the )?)?(left of|right of|above|below|under)\s+(?:the )?(.+)",re.I)
def locate(icons,ocr,prompt):
    match=rel.search(prompt)
    if not match:return None
    subject=prompt[:match.start()].strip()
    if not subject or re.search(r"""['"“‘]""",subject):return None
    target=spans.target(subject)
    if clean(target) and len(target)>2 and spans.locate(ocr,subject):return None
    tail=match[2]
    quoted=re.search(r"""['"“‘](.+?)['”’"]""",tail)
    label=quoted[1] if quoted else re.split(r'\s+(?:in|on|at|near|of)\s+',tail,flags=re.I)[0].strip(' .')
    label=re.sub(r'\s+(?:taskbar )?(?:button|label|icon|link|tab|field|option|menu item)$','',label,flags=re.I)
    key=clean(label)
    if not key:return None
    words=[row for row in ocr if clean(row[1])==key]
    if len(words)>1:return None
    anchor=spans.locate(ocr,label) if not words else None
    if words:
        l,t,r,b=words[0][0]
    else:
        anchor=anchor or icons.locate(label)
        if not anchor:return None
        x,y=anchor
        l,t,r,b=x-10,y-10,x+10,y+10
    x,y=(l+r)/2,(t+b)/2
    direction=match[1].lower()
    vertical=direction in ('above','below','under')
    sign=-1 if direction in ('left of','above') else 1
    icon=bool(re.search(r'\b(?:icon|arrow|chevron|symbol|glyph)\b',subject,re.I))
    matches=[]
    def add(u,v,w,h,word):
        along,off,near,scale=(v-y,abs(u-x),(h+b-t)/2,max(r-l,w)) if vertical else (u-x,abs(v-y),(w+r-l)/2,max(b-t,h))
        gap=sign*along-near
        if gap< -3 or gap>max(65,min(145,scale*4)) or off>max(6,min(25,scale*.55)):return
        if word and icon and w>h*1.6:return
        score=gap+off*2.5+(0 if word or icon else 9)
        matches.append((score,round(u),round(v)))
    for (a,c,d,e),word,confidence in ocr:
        if confidence>=.55 and word.strip() and clean(word)!=key:
            add((a+d)/2,(c+e)/2,d-a,e-c,True)
    if icon or not matches or min(matches)[0]>30:
        if icons.features is None:
            icons.locate('home')
        if icons.features is not None:
            for u,v,w,h in icons.features[0]:
                if 6<=max(w,h)<=42 and min(w,h)>=4:add(float(u),float(v),float(w),float(h),False)
    if matches:
        _,u,v=min(matches)
        return u,v
