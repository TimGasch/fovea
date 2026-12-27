"""Score a candidate in relation to a visible, named reference control."""
import re
import numpy as np
from .icon_layout import Layout
from .contours import key
from .refine import clean
from .window_glyphs import WindowGlyphs


class Relative(Layout):
    def __init__(self,image,ocr,bank,model):
        super().__init__(image,ocr,bank)
        self.window=WindowGlyphs(model,image,ocr)

    def revise(self,text,prior):
        name=key(text)
        m=re.search(r'\b(left of|right of|above|below|under|next to|beside|adjacent to)\s+(?:the )?(.+)',text,re.I)
        if m and name in self.bank and name not in ('minus','max','close'):
            target=re.split(r'\s+(?:on|in|at|near|of)\s+',m[2],1,flags=re.I)[0].strip()
            target=re.sub(r'\s+(?:icon|button|symbol|link|item|tab|key)s?$','',target,flags=re.I)
            word=clean(target)
            words=[(int((x+u)/2),int((y+v)/2)) for (x,y,u,v),txt,conf in self.ocr if conf>.5 and clean(txt)==word]
            anchor=words[0] if len(words)==1 else None
            if not words and len(word)>2:
                anchor=self.window.locate(word+' icon')
            if anchor:
                pt=self.nearby(name,anchor,m[1].lower())
                if pt:return pt
        return super().revise(text,prior)

    def nearby(self,name,anchor,direction):
        if self.points is None:self.extract()
        if not len(self.points):return
        x,y,w,h=self.points.T
        dx=x-anchor[0];dy=y-anchor[1]
        along,off=(dy,dx) if direction in ('above','below','under') else (dx,dy)
        if direction in ('above','left of'):along=-along
        if direction in ('next to','beside','adjacent to'):along=abs(along)
        valid=(along>=12)&(along<=124)&(abs(off)<9)&(np.maximum(w,h)<=34)
        if not valid.any():return
        mat=self.bank[name]
        sim=(self.vectors[valid]@mat[:,1:].T-.27*abs(np.log((w[valid]/h[valid])[:,None]/mat[None,:,0]))).max(1)
        scores=sim-.025*abs(off[valid])-.0018*along[valid]
        i=int(scores.argmax())
        if sim[i]<.37:return
        return int(x[valid][i]),int(y[valid][i])
