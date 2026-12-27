"""Resolve unambiguous screen regions before ranking. Coordinates in [0,1]."""
import re
import numpy as np
from .refine import clean

REL=re.compile(r"\b(left of|right of|above|below|under|next to|beside|adjacent to|links von|rechts von|neben|oberhalb von|unterhalb von)\s+(?:the |der |dem )?(.+)")
QUOTED=re.compile(r"""['"“‘„](.+?)['"”’“]""")
def absolute(text):
    s=QUOTED.sub(' ',text.casefold()).replace('-',' ')
    s=re.sub(r'\bof (?:the )?(?:screen|display|desktop)\b','',s)
    if REL.search(s) or re.search(r'\b(between|zwischen|of the two|von zwei|right click|left click)\b',s):return
    if re.search(r'\b(end of|side of|edge of|corner of|row of|part of|in the)\s+(?:the )?(?:search|address|dialog|window|panel|list|editor|menu|table|card|box|palette|keyboard|toolbar|sidebar|form)\b',s):return
    if re.search(r'\b(top|bottom) (?:row|item|entry|of the (?!screen))',s):return
    if re.search(r'\b(taskbar|taskleiste)\b',s):return (0.,.9,1.,1.)
    s=re.sub(r'\b(left|right|up|down) (?:pointing )?(arrow|chevron|mouse button)\b','',s)
    left=bool(re.search(r'\b(?:(?:top|bottom|upper|lower|far|on the|at the|in the) left|left (?:area|part|edge|corner|side|navigation|sidebar|panel|rail)|links|linken)\b',s))
    right=bool(re.search(r'\b(?:(?:top|bottom|upper|lower|far|on the|at the|in the) right|right (?:area|part|edge|corner|side|navigation|sidebar|panel|rail)|rechts|rechten)\b',s))
    top=bool(re.search(r'\b(top|upper|oben|oberen|title bar|tab strip)\b',s))
    bottom=bool(re.search(r'\b(bottom|lower|unten|unteren|status bar)\b',s))
    if (left and right) or (top and bottom) or not any((top,bottom,left,right)):return
    return (.56 if right else 0.,.56 if bottom else 0.,.44 if left else 1.,.44 if top else 1.)

def relative(text,labels,xy):
    m=REL.search(text.casefold())
    if not m:return
    tail=re.split(r'\s+(?:in the|on the|within|of the|at the)\s+',m[2])[0]
    quote=QUOTED.search(tail)
    key=clean(quote[1] if quote else tail)
    key=re.sub(r' (?:button|tab|item|entry|icon|tile|link|key)$','',key)
    if not key:return
    ids=[i for i,l in enumerate(labels) if l and clean(l)==key]
    if len(ids)!=1:return
    x,y=xy[ids[0]]
    rel=m[1]
    if rel in ('above','oberhalb von'):box=(x-.08,y-.30,x+.08,y-.002)
    elif rel in ('below','under','unterhalb von'):box=(x-.08,y+.002,x+.08,y+.30)
    elif rel in ('left of','links von'):box=(x-.35,y-.055,x-.002,y+.055)
    elif rel in ('right of','rechts von'):box=(x+.002,y-.055,x+.35,y+.055)
    else:box=(x-.35,y-.055,x+.35,y+.055)
    return tuple(np.clip(box,0,1)),(x,y)

def area(text,labels,xy,anchors=True):
    box=absolute(text)
    if box:return 'absolute',box,None
    if anchors:
        ref=relative(text,labels,xy)
        if ref:return 'relative',*ref

def prior(region,xy):
    kind,(l,t,r,b),ref=region
    x,y=np.asarray(xy).T
    dx=np.maximum(0,np.maximum(l-x,x-r))
    dy=np.maximum(0,np.maximum(t-y,y-b))
    penalty=np.minimum(1,10*(dx+dy))
    if ref is not None:
        a,c=ref
        dist=abs(x-a)+abs(y-c)
        penalty=np.maximum(penalty,(dist<.003).astype(float))
        penalty+=np.minimum(.5,dist*1.5)
    return penalty


def revise(text,labels,xy,z,points,prev,size,penalty=5.0):
    region=area(text,labels,xy)
    if region is None:return prev,''
    kind,(l,t,r,b),ref=region
    x,y=prev[0]/size[0],prev[1]/size[1]
    if l<=x<=r and t<=y<=b:return prev,kind
    values=np.asarray(z)-penalty*prior(region,xy)
    j=int(values.argmax())
    u,v=xy[j]
    if l<=u<=r and t<=v<=b and values[j]>max(z)-penalty:
        return points[j],kind
    return prev,kind
