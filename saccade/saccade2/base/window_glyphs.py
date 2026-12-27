"""Use the visible caption edge as a coordinate frame for toolbar requests."""
import re
import numpy as np
from . import caption,symbols
from .glyph_search import Glyphs


class WindowGlyphs(Glyphs):
    def frame(self):
        if hasattr(self,'bounds'):return self.bounds
        self.bounds=None
        point=caption.locate(symbols.Symbols(self.image),self.image,'close the window')
        if not point:return None
        x,y=point
        if y<30 or x<200:return None
        gray=np.asarray(self.image.convert('L'),dtype='int16')
        right=min(self.image.width,x+24)
        top=max(0,y-22)
        edge=np.abs(np.diff(gray[y+12:y+122,:x-100],axis=1))
        if not edge.size:return None
        strength=np.minimum(edge,60).mean(axis=0)
        left=int(strength.argmax())+1
        if strength[left-1]<6 or right-left<200:left=0
        self.bounds=(left,top,right)
        return self.bounds

    def locate(self,prompt):
        if re.search(r'\b(?:window|toolbar|browser|address bar|calculator|title bar|tab strip|explorer)\b',prompt,re.I) and not re.search('taskbar',prompt,re.I):
            from .glyph_search import request
            if request(prompt) and self.frame():
                if self.points is None:self.extract()
                if not len(self.points):return None
                l,t,r=self.bounds
                x,y=self.points[:,:2].T
                keep=(x>=l)&(x<r)&(y>=t)&(y<t+220)
                if not keep.any():return None
                pts,z=self.points,self.logits
                try:
                    self.points,self.logits=pts[keep],z[keep]
                    return super().locate(prompt)
                finally:
                    self.points,self.logits=pts,z
        return super().locate(prompt)
