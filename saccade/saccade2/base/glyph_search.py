"""Semantic icon requests and contrast-based glyph proposals."""
import re
import numpy as np
from PIL import Image,ImageFilter
from scipy import ndimage as ndi
import torch
from .weights_io import load as load_weights
from .glyph import GlyphNet,NAMES
from .symbols import intent

patterns=[
 ('backspace',r'backspace|delete (?:last|previous) character'),
 ('start',r'windows (?:logo|start)|start menu|start button'),
 ('mic',r'microphone|voice search|mic icon|voice input'),
 ('camera',r'camera|image search|visual search'),
 ('sliders',r'sliders|adjustments|tune icon'),
 ('copy',r'copy|overlapping (?:pages|documents)'),
 ('paint',r'paint bucket|fill (?:color|tool|bucket)'),
 ('eraser',r'eraser|rubber tool'),
 ('mail',r'envelope|mail icon'),('heart',r'heart|like icon'),('lock',r'padlock|lock icon'),
 ('play',r'play (?:icon|button)|start playback'),('pause',r'pause'),
 ('check',r'checkmark|check mark|tick icon'),('folder',r'folder icon'),
 ('user',r'user icon|avatar|profile icon'),('grid',r'app launcher|apps grid|nine dots'),
 ('bell',r'bell|notifications'),('filter',r'funnel|filter icon'),('download',r'download'),
 ('refresh',r'refresh|reload|circular arrow'),('search',r'magnif\w+|search icon'),
 ('trash',r'trash|delete icon|recycle bin'),('menu',r'hamburger|three (?:horizontal )?(?:lines|bars)'),
 ('dots',r'ellipsis|three dots'),('clock',r'history|clock'),('up',r'up arrow|upward arrow'),
 ('down',r'down arrow|downward arrow'),('back',r'left arrow|arrow pointing left'),
 ('forward',r'right arrow|arrow pointing right'),('save',r'floppy disk|save icon')]


def request(text):
    s=text.casefold()
    if not re.search(r'icon|symbol|glyph|button|toolbar|taskbar|arrow|tool|key|logo|chevron|menu|ellipsis|dots|magnif|gear|clock|floppy|eraser|backspace|trash|microphone|camera|sliders|hamburger|bell|avatar|reload|refresh',s):return
    s=re.split(r'\b(?:next to|beside|left of|right of|above|below|under|between|near|adjacent to)\b',s)[0]
    for k,rx in patterns:
        if re.search(r'\b(?:'+rx+r')\b',s):return k
    k=intent(s)
    if k in NAMES and k not in ('close','max','restore','plus'):return k


def load(path):
    weights=load_weights(path,map_location='cpu',weights_only=True)
    assert weights['names']==NAMES
    model=GlyphNet()
    model.load_state_dict(weights['model'])
    return model.eval()


def proposals(image,ocr):
    gray=image.convert('L')
    pixels=np.asarray(gray,dtype='int16')
    diff=pixels-np.asarray(gray.filter(ImageFilter.BoxBlur(5)))
    skip=np.zeros(diff.shape,bool)
    for (x,y,u,v),txt,conf in ocr:
        if len(txt.strip())>=3 and conf>.65 and u-x>1.3*(v-y):
            skip[max(0,int(y)):int(v),max(0,int(x)):int(u)]=1
    seen=set()
    for sign in (-1,1):
        signal=sign*diff
        mask=signal>27
        for pad in (0,2):
            joined=ndi.maximum_filter(mask,2*pad+1) if pad else mask
            ids,_=ndi.label(joined,structure=np.ones((3,3)))
            for sy,sx in ndi.find_objects(ids):
                x,y,u,v=sx.start+pad,sy.start+pad,sx.stop-pad,sy.stop-pad
                w,h=u-x,v-y
                if min(w,h)<6 or max(w,h)>50 or max(w,h)<9 or not .42<w/h<2.4:continue
                if (x,y,u,v) in seen or skip[(y+v)//2,(x+u)//2]:continue
                z=signal[y:v,x:u].clip(0)
                if z.max()<38 or not .07<(z>27).mean()<.87:continue
                seen.add((x,y,u,v))
                patch=Image.fromarray(np.minimum(255,z.astype('float32')*(300/z.max())).astype('uint8'))
                yield ((x+u)//2,(y+v)//2,w,h),np.asarray(patch.resize((16,16),Image.Resampling.BILINEAR))


class Glyphs:
    def __init__(self,model,image,ocr):
        self.model=model
        self.image=image
        self.ocr=ocr
        self.points=None

    @torch.inference_mode()
    def extract(self):
        items=list(proposals(self.image,self.ocr))
        self.points=np.asarray([pt for pt,_ in items],dtype=float).reshape(-1,4)
        if not items:return
        x=torch.from_numpy(np.stack([z for _,z in items]))[:,None].float()/255
        self.logits=torch.cat([self.model(b) for b in x.split(256)]).numpy()

    def locate(self,prompt):
        name=request(prompt)
        if not name:return
        if self.points is None:self.extract()
        if not len(self.points):return
        idx=NAMES.index(name)
        z=self.logits
        margin=z[:,idx]-np.delete(z,idx,axis=1).max(1)
        x,y,w,h=self.points.T
        W,H=self.image.size
        s=prompt.casefold()
        score=np.minimum(margin,10)/10-.48*abs(np.log(w/h))-.21*abs(np.log(np.maximum(w,h)/17))
        if re.search('toolbar|upper|top|tab strip|address bar',s):score-=.95*y/H
        if re.search('taskbar|bottom|lower',s):score+=1.3*y/H
        if re.search(r'right\b(?! of| arrow)',s):score+=.6*x/W
        if re.search(r'left\b(?! of| arrow)',s):score-=.6*x/W
        if name in ('refresh','back','forward','up','menu') and 'browser' in s:score-=.9*(x/W+y/H)
        if name=='start':score+=2*y/H-x/W
        if name in ('dots','menu','sliders','start','grid'):score+=.35*abs(np.log(w/h))
        score[margin<3]=-100
        i=int(score.argmax())
        if score[i]<-5:return
        return int(x[i]),int(y[i])
