"""Resolve competing icon matches in the coordinate system of a visible window."""
import re
import numpy as np
from .contours import Contours,key
from .window_glyphs import WindowGlyphs


class Layout(Contours):
    def __init__(self,image,ocr,bank):
        super().__init__(image,ocr,bank)
        self.window=WindowGlyphs(None,image,ocr)

    def revise(self,text,prior):
        name=key(text)
        if name not in self.bank or name=='minus':return
        s=text.lower()
        framed=re.search('window|toolbar|explorer|browser|address bar|search box|command bar|tab strip|search bar|top left|top right',s)
        frame=self.window.frame() if framed and 'taskbar' not in s else None
        l,t,r=frame or (0,0,self.image.width)
        if prior and (not frame or l<=prior[0]<r and t<=prior[1]<t+220):return
        super().locate(text)
        if name not in self.scores:return
        x,y,w,h=self.points.T
        X,Y=x-l,y-t
        W=r-l
        sim=self.scores[name]
        score=sim-.08*abs(np.log(np.maximum(w,h)/16))
        valid=(X>=0)&(X<W)&(Y>=0)&(sim>=.58)
        if framed:
            valid&=Y<230
            if 'tab strip' in s:valid&=Y<65
            elif 'address bar' in s or 'browser toolbar' in s or 'search box' in s:
                valid&=(Y>=28)&(Y<=155)
                score-=.16*np.minimum(abs(Y-62)/50,1)
            if 'right' in s:score+=.24*X/W
            if 'left' in s:score-=.24*X/W
            if name in ('refresh','back','forward','up') and 'right end' not in s:
                score-=.22*X/W
        if name in ('dots','menu') and 'right end' in s:score+=.12*X/W
        if name in ('copy','paint','trash','save','undo') and not framed:
            score-=.18*y/self.image.height
        if not valid.any():return
        i=int(np.where(valid,score,-100).argmax())
        return int(x[i]),int(y[i])
