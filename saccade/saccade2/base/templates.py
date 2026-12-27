"""Search recurring controls using normalized 24px training templates."""
import numpy as np
from PIL import Image
from .actions import keys
from .icon_memory import action,alias
from .symbols import intent


def normalized(a):
    flat=a.astype('float32').reshape(-1,576)
    flat-=flat.mean(axis=1,keepdims=True)
    return flat/np.maximum(np.linalg.norm(flat,axis=1,keepdims=True),100.)


class Templates:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as data:
            self.samples=normalized(data['samples'])
            self.coords=data['coords']
            self.indices={name:np.flatnonzero(data['names']==name) for name in set(data['names'])}

    def locate(self,image,prompt):
        name=intent(prompt)
        choices=[action(prompt)]+keys(prompt)+[alias.get(name,name)]
        key=next((x for x in choices if x in self.indices),None)
        if key is None:return None
        gray=np.asarray(image.convert('L'))
        w,h=image.size
        if min(w,h)<24:return None
        scores=[]
        viewed=set()
        patches=np.lib.stride_tricks.sliding_window_view(gray,(24,24))
        for idx in self.indices[key][:48]:
            x,y,width,height=map(int,self.coords[idx])
            for px,py in [(round(x*w/width),round(y*h/height)),
                          (x if x<width/2 else w-width+x,y if y<height/2 else h-height+y)]:
                if not (12<=px<=w-12 and 12<=py<=h-12):continue
                if (idx,px,py) in viewed:continue
                viewed.add((idx,px,py))
                left,top=max(0,px-22),max(0,py-22)
                patch=patches[top:py-1,left:px-1]
                vec=normalized(patch)
                corr=np.einsum('ij,j->i',vec,self.samples[idx])
                j=int(np.abs(corr).argmax())
                if abs(corr[j])>=.80:
                    v,u=divmod(j,patch.shape[1])
                    scores.append((float(abs(corr[j])),left+u+12,top+v+12))
        if not scores:return None
        best,x,y=max(scores)
        if any(s>best-.05 and (x-u)**2+(y-v)**2>144 for s,u,v in scores):return None
        return x,y
