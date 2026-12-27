"""Spatial reranking. All routing inputs are available before target scoring."""
import re
import numpy as np
from .refine import clean
from .prompt_area import prior
from .spatial_encoder import words

ZONES={'left':(0,0,.44,1),'right':(.56,0,1,1),'top':(0,0,1,.44),'bottom':(0,.56,1,1),
       'northwest':(0,0,.44,.44),'northeast':(.56,0,1,.44),'southwest':(0,.56,.44,1),
       'southeast':(.56,.56,1,1),'center':(.27,.27,.73,.73)}
CUE=re.compile(r'\b(left|right|above|below|under|beside|adjacent|next to|top|bottom|upper|lower|center|first|second|third|fourth|last|links|rechts|oben|unten|mitte|neben|oberhalb|unterhalb|erste\w*|zweite\w*|dritte\w*|vierte\w*|letzte\w*)\b',re.I)

def read_prompt(model,text,threshold=.85):
    if not CUE.search(text) or re.search(r'\b(?:right|left)[ -](?:click|arrow|pointing|chevron|mouse)\b',text,re.I):return
    p=model.parse(text)
    if not p or p['confidence']<threshold:return
    if sum(p[k]!='none' for k in ('zone','relation','ordinal'))!=1:return
    return p

def ordinal(p,xy,prev,size,labels):
    origin=p['origin']
    if origin=='none':return
    axis=int(origin in ('top','bottom'))
    center=np.asarray(prev)/size
    near=np.abs(xy[:,1-axis]-center[1-axis])<(.023 if axis else .016)
    ids=np.flatnonzero(near)
    ids=sorted(ids,key=lambda j:xy[j,axis],reverse=origin in ('right','bottom'))
    group=[]
    for j in ids:
        if group and abs(xy[group[-1],axis]-xy[j,axis])<.013:continue
        group.append(j)
    index={'first':0,'second':1,'third':2,'fourth':3,'last':-1}[p['ordinal']]
    if len(group)<max(3,index+1):return
    gaps=np.abs(np.diff(xy[group,axis]))
    if max(gaps)>.22 or max(gaps)>2.5*min(gaps):return
    return group[index]

def region(p,labels,xy):
    if p['zone'] in ZONES:return 'zone',ZONES[p['zone']],None
    key=clean(p['anchor'])
    if not key:return
    keys=[clean(l) if l else '' for l in labels]
    ids=[i for i,k in enumerate(keys) if k==key]
    if not ids and len(key)>=3:
        ids=[i for i,k in enumerate(keys) if ' '+key+' ' in ' '+k+' ']
    if len(ids)!=1:return
    x,y=xy[ids[0]]
    d=p['relation']
    lo,hi={'near':(.002,.18),'normal':(.002,.36),'far':(.12,.75)}.get(p['distance'],(.002,.35))
    if d=='left':b=(x-hi,y-.055,x-lo,y+.055)
    elif d=='right':b=(x+lo,y-.055,x+hi,y+.055)
    elif d=='above':b=(x-.08,y-hi,x+.08,y-lo)
    elif d=='below':b=(x-.08,y+lo,x+.08,y+hi)
    elif d=='beside':b=(x-hi,y-.055,x+hi,y+.055)
    else:return
    return 'anchor',tuple(np.clip(b,0,1)),(x,y)

def choose(p,text,labels,xy,z,points,prev,size):
    if not p:return prev,''
    if p['ordinal']!='none':
        j=ordinal(p,xy,prev,size,labels)
        return (prev,'') if j is None else (tuple(points[j]),'ordinal')
    box=region(p,labels,xy)
    if not box:return prev,''
    kind,(l,t,r,b),ref=box
    x,y=xy.T
    valid=(l<=x)&(x<=r)&(t<=y)&(y<=b)
    if ref is not None:valid &= abs(x-ref[0])+abs(y-ref[1])>.004
    if not valid.any():return prev,''
    u,v=np.asarray(prev)/size
    if l<=u<=r and t<=v<=b and (ref is None or abs(u-ref[0])+abs(v-ref[1])>.004):return prev,kind
    score=np.asarray(z)-5*prior(box,xy)
    subject=' '+' '.join(words(text))+' '
    matches=np.array([bool(k) and len(k)>=2 and ' '+clean(k)+' ' in subject and clean(k)!=clean(p['anchor']) for k in labels])
    score=score+2*matches
    j=int(np.where(valid,score,-np.inf).argmax())
    if score[j]<max(z)-5:return prev,kind
    return tuple(points[j]),kind
