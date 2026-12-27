"""Resolve partial UI titles only after the direct v0.4 routes abstain."""
import re
from difflib import SequenceMatcher
from .refine import clean
from .spans import target,locate

prefix=re.compile(r'^(?:go to|click(?: on)?(?: the)?(?: link)?|press|open|select|choose|find|visit|tap)\s+',re.I)
stop={'click','select','open','search','button','window','icon','field','menu','the','more','next','back','link','page','view','show','from','with','file','edit','tools','item','home'}

def partial(ocr,prompt):
    text=prefix.sub('',prompt.strip())
    text=re.sub(r'\s+(?:button|link|tab|checkbox|menu item)$','',text,flags=re.I)
    if text!=prompt and text:
        exact=locate(ocr,text)
        if exact:return exact
    name=target(text)
    if re.search(r'\b(?:next to|left of|right of|above|below|between|top|bottom|corner|toolbar|beside)\b',name,re.I):return None
    key=clean(name)
    if len(key)<5 or len(key)>160 or key in stop:return None
    scores={}
    for (x,y,r,b),word,conf in ocr:
        lab=clean(word)
        if len(lab)<4 or lab in stop or conf<.45 or r<=x or b<=y:continue
        if key==lab:return None
        if not (lab[:3]==key[:3] or lab in key or key in lab or len(set(lab.split()) & set(key.split()))>0):continue
        seq=SequenceMatcher(None,key,lab,autojunk=False)
        i,j,k=seq.find_longest_match()
        part=key[i:i+k].strip()
        n=len(part)
        if n<4 or part in stop:continue
        if n<6 and (i or j or n<.8*len(lab)):continue
        if n<.45*len(key) and (i or j or n<.7*len(lab)):continue
        if n<.55*len(lab) and n<.85*len(key):continue
        score=n+.8*seq.ratio()+1.5*(i==0)+.7*(j==0)+conf
        point=(round(x+(r-x)*(j+k/2)/len(lab)),round((y+b)/2))
        scores[point]=max(scores.get(point,0),score)
    order=sorted(scores,key=scores.get,reverse=True)
    if not order or (len(order)>1 and scores[order[0]]-scores[order[1]]<1.5):return None
    return order[0]
