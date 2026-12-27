"""Class-conditioned visual retrieval for compact controls, trained locally."""
import re
from functools import lru_cache
import numpy as np
from PIL import Image,ImageFilter
from scipy import ndimage as ndi
from .symbols import intent
from .refine import clean

alias={'min':'minimize','max':'maximize','restore':'restore down','plus':'new tab','dots':'more options',
       'clock':'history','star':'favorites','trash':'delete','chevup':'show hidden icons','menu':'menu'}
def action(prompt):
    s=re.sub(r'^(?:go to|click(?: on)?|open|select|choose|press|tap)\s+','',prompt.casefold().strip())
    s=re.sub(r'^the (?:link )?','',s)
    s=re.sub(r' (?:button|icon|link)$','',s)
    return clean(re.sub(r'\s*(?:\((?:ctrl|alt|shift|win).+?\)|- \d+ running windows?)$','',s))

def masks(image):
    gray=image.convert('L')
    high=abs(np.asarray(gray,dtype=np.int16)-np.asarray(gray.filter(ImageFilter.BoxBlur(3))))
    ink=high>31
    for radius in (1,3):
        joined=ndi.maximum_filter(ink,2*radius+1)
        ids,_=ndi.label(joined,structure=np.ones((3,3)))
        for sy,sx in ndi.find_objects(ids):
            l,t,r,b=sx.start+radius,sy.start+radius,sx.stop-radius,sy.stop-radius
            w,h=r-l,b-t
            if min(w,h)<4 or max(w,h)>50 or max(w,h)<8 or not .22<=w/h<=4.5:continue
            yield ((l+r)//2,(t+b)//2,w,h),high[t:b,l:r]

def descriptor(patch):
    reduced=Image.fromarray(patch.astype('uint8')).resize((16,16),Image.Resampling.BILINEAR)
    a=np.asarray(reduced,dtype='float32').ravel()
    a=a-a.mean()
    return a/max(.001,np.linalg.norm(a))

@lru_cache(maxsize=2)
def load_bank(path):
    with np.load(path,allow_pickle=False) as f:
        names=f['names']
        return {key:(f['codes'][names==key].astype('float32')/255,f['sizes'][names==key].astype('float32')) for key in set(names.tolist())}

class Icons:
    def __init__(self,image,bank):
        self.image=image
        self.bank=bank
        self.features=None
    def locate(self,prompt):
        key=action(prompt)
        if key not in self.bank:
            name=intent(prompt)
            key=alias.get(name,name)
        if key not in self.bank:return None
        if self.features is None:
            rows=[(xy,descriptor(z)) for xy,z in masks(self.image)]
            self.features=(np.array([a for a,_ in rows],dtype='float32').reshape(-1,4),
                           np.array([b for _,b in rows],dtype='float32').reshape(-1,256))
        xy,a=self.features
        if len(xy)==0:return None
        vectors,sizes=self.bank[key]
        diff=np.abs(np.log(xy[:,None,2:]/sizes[None,:,:])).sum(2)
        scores=(a@vectors.T-.08*diff).max(axis=1)
        i=int(scores.argmax())
        if scores[i]<.88:return None
        other=np.square(xy[:,:2]-xy[i,:2]).sum(1)>100
        if other.any() and scores[other].max()>scores[i]-.045:return None
        return tuple(map(int,xy[i,:2]))
