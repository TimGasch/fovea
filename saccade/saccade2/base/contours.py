"""Contour-based second pass, using only screen pixels and the current request."""
import re
import numpy as np
from PIL import Image,ImageFilter
from scipy import ndimage as ndi
from .glyph_search import request


def key(text):
    s=text.casefold()
    if not re.search(r'\b(icon|symbol|glyph|button|arrow|chevron|tool|toolbar|taskbar|dots|ellipsis|key|logo|menu|refresh|reload|magnifier|sliders|microphone|camera|backspace|eraser|hamburger|floppy|bell|avatar)\b',s):return
    if re.search('minus button|zoom out|minus sign',s):return 'minus'
    if 'arrow' in s or 'chevron' in s:
        if 'reload' in s or 'refresh' in s or 'circular' in s:return 'refresh'
        if re.search('right arrow|right.pointing|arrow.*right end|right chevron',s):return 'forward'
        if re.search('left arrow|left.pointing|left chevron',s):return 'back'
    return request(text)


def vector(a):
    f=np.asarray(Image.fromarray(a).resize((20,20),Image.Resampling.BILINEAR),dtype=np.float32)
    f=ndi.gaussian_filter(f,.7)
    f-=f.mean()
    return f.ravel()/max(.01,np.linalg.norm(f))


def contours(image,ocr):
    gray=image.convert('L')
    diff=np.asarray(gray,dtype='int16')-np.asarray(gray.filter(ImageFilter.BoxBlur(5)))
    skip=np.zeros(diff.shape,bool)
    for (x,y,u,v),txt,conf in ocr:
        if len(txt.strip())>=3 and conf>.65 and u-x>1.3*(v-y):
            skip[max(0,int(y)):int(v),max(0,int(x)):int(u)]=1
    seen=set()
    for sign in (-1,1):
        signal=sign*diff
        for pad,th in ((0,18),(1,26),(3,21),(0,64)):
            mask=signal>th
            joined=ndi.maximum_filter(mask,2*pad+1) if pad else mask
            ids,_=ndi.label(joined,structure=np.ones((3,3)))
            for sy,sx in ndi.find_objects(ids):
                x,y,u,v=sx.start+pad,sy.start+pad,sx.stop-pad,sy.stop-pad
                w,h=u-x,v-y
                if min(w,h)<2 or max(w,h)>50 or max(w,h)<6:continue
                if (x,y,u,v,sign) in seen or skip[(y+v)//2,(x+u)//2]:continue
                if w/h<.14 or w/h>10:continue
                cut=signal[y:v,x:u].clip(0)
                if cut.max()<30 or (cut>th).mean()<.055:continue
                seen.add((x,y,u,v,sign))
                yield ((x+u)//2,(y+v)//2,w,h),vector(cut.astype('uint8'))


def load_bank(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


class Contours:
    def __init__(self,image,ocr,bank):
        self.image=image
        self.ocr=ocr
        self.bank=bank
        self.points=None
        self.scores={}

    def extract(self):
        items=list(contours(self.image,self.ocr))
        self.points=np.asarray([pt for pt,_ in items],dtype=float).reshape(-1,4)
        self.vectors=np.asarray([v for _,v in items],dtype=np.float32).reshape(-1,400)

    def locate(self,text):
        k=key(text)
        if k not in self.bank:return
        if self.points is None:self.extract()
        if not len(self.points):return
        s=text.casefold()
        x,y,w,h=self.points.T
        W,H=self.image.size
        if k not in self.scores:
            mat=self.bank[k]
            scores=self.vectors@mat[:,1:].T
            scores-=.27*abs(np.log((w/h)[:,None]/mat[None,:,0]))
            self.scores[k]=scores.max(1)
        sim=self.scores[k]
        scale=10 if re.search('little|small|tiny|chevron',s) else 17
        score=sim-.09*abs(np.log(np.maximum(w,h)/scale))
        if re.search('toolbar|upper|top|tab strip|address bar|search bar',s):score-=.31*y/H
        if re.search('taskbar|lower|bottom',s):score+=.4*y/H
        if re.search('right end|right edge|right side|top right|lower right',s):score+=.3*x/W
        if re.search('left end|left edge|left side|top left',s):score-=.3*x/W
        if k in ('back','forward','up','refresh','menu') and 'browser' in s:score-=.25*(x/W+y/H)
        score[sim<.61]=-100
        i=int(score.argmax())
        if score[i]<-5:return
        return int(x[i]),int(y[i])
