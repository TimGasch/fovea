"""Query-directed geometric symbol matching on original pixels. No learned weights."""
import re
from functools import lru_cache
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from scipy import ndimage as ndi

# Functional phrases and shape descriptions, independent of application or task ID.
PATTERNS = [
 ('min',r'\bminimi[sz]e\b'),
 ('max',r'\bmaximi[sz]e\b'),
 ('restore',r'\brestore down\b'),
 ('close',r'\b(close|dismiss|cancel|clear)\b|\bx (?:button|icon|at)|\bcross (?:button|icon)'),
 ('plus',r'\b(plus|new tab|zoom in|add tab)\b'),
 ('minus',r'\b(minus|zoom out)\b'),
 ('refresh',r'\b(reload|refresh|circular arrow)\b'),
 ('up',r'\b(up arrow|up one|up a level|parent folder|arrow up)\b'),
 ('back',r'\b(go back|back|left arrow|arrow left|previous page|navigate back)\b'),
 ('forward',r'\b(forward|right arrow|arrow right|next page)\b'),
 ('dots',r'\b(three dots|ellipsis|more options|more actions|three dot|overflow menu|kebab)\b'),
 ('menu',r'\b(hamburger|three horizontal lines|navigation menu|three bars)\b'),
 ('search',r'\b(magnif\w+|search icon|search button|run the search|perform a search|submit the search)\b'),
 ('clock',r'\b(clock|history|timer)\b'),
 ('star',r'\b(star icon|bookmark this|bookmark the|star button)\b'),
 ('down',r'\b(dropdown arrow|down arrow|chevron|drop-down arrow|downward arrow)\b'),
 ('chevup',r'\b(hidden (?:tray )?icons|upward chevron)\b'),
 ('home',r'\b(home icon|house icon|home button|home page)\b'),
 ('settings',r'\b(gear|cog|settings icon|settings button)\b'),
 ('trash',r'\b(trash|recycle bin|delete icon)\b'),
 ('save',r'\b(floppy|save icon)\b'),
 ('undo',r'\bundo\b'),
]

def intent(prompt):
    text=prompt.casefold().strip()
    subject=re.split(r'\b(?:next to|beside|left of|right of|above|below|under|between|near|adjacent to)\b',text)[0]
    if re.search(r"""['"“].{2,}?['"”]""",subject) or re.fullmatch(r'(?:click |select )?(?:close|back|forward|clear|cancel|refresh|settings)',text):
        return None
    for name,pattern in PATTERNS:
        if re.search(pattern,subject):
            return name
    return None

@lru_cache(maxsize=32)
def templates(name):
    result=[]
    for width in (2,4,6):
        for variant in (0,1):
            im=Image.new("L",(40,40))
            d=ImageDraw.Draw(im)
            def line(*p):d.line(p,255,width,joint='curve')
            def rect(x,y,r,b):d.rectangle((x,y,r,b),outline=255,width=width)
            def ring(x,y,r,b):d.ellipse((x,y,r,b),outline=255,width=width)
            if name=='close':
                line(5,5,35,35);line(35,5,5,35)
            elif name=='max':rect(4,4,36,36)
            elif name=='restore':
                rect(11,4,36,29);d.rectangle((4,11,29,36),fill=0);rect(4,11,29,36)
            elif name=='plus':
                line(20,3,20,37);line(3,20,37,20)
            elif name=='search':
                a=30 if variant else 27
                ring(3,3,a,a);line(a-5,a-5,37,37)
            elif name in ('back','forward','up'):
                line(20,4,4,20,20,36)
                if not variant:line(4,20,37,20)
                if name=='forward':im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                if name=='up':im=im.transpose(Image.Transpose.ROTATE_270)
            elif name in ('down','chevup'):
                line(3,12,20,29,37,12)
                if variant:d.polygon([(3,12),(37,12),(20,29)],fill=255)
                if name=='chevup':im=im.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            elif name=='refresh':
                d.arc((4,4,36,36),0,318,fill=255,width=width)
                line(19,10,32,10,32,0)
                if variant:im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            elif name=='clock':
                ring(3,3,37,37);line(20,9,20,20,29,25)
            elif name=='home':
                line(2,19,20,3,38,19);line(7,15,7,36,33,36,33,15)
                if variant:line(16,36,16,25,24,25,24,36)
            elif name=='settings':
                ring(5,5,35,35);ring(14,14,26,26)
                for angle in range(0,360,45):
                    a=np.deg2rad(angle)
                    line(20+14*np.cos(a),20+14*np.sin(a),20+19*np.cos(a),20+19*np.sin(a))
            elif name=='star':
                pts=[(20+(18 if i%2==0 else 8)*np.sin(i*np.pi/5),20-(18 if i%2==0 else 8)*np.cos(i*np.pi/5)) for i in range(10)]
                d.polygon(pts,outline=255,fill=255 if variant else None,width=width)
            elif name=='trash':
                line(3,8,37,8);line(8,8,10,36,30,36,32,8);line(14,5,26,5)
                for i in (16,24):line(i,14,i,30)
            elif name=='save':
                line(4,4,28,4,36,12,36,36,4,36,4,4);rect(10,4,26,15);rect(10,22,30,36)
            elif name=='undo':
                line(15,4,4,14,15,24);line(4,14,26,14);d.arc((16,14,36,34),270,450,255,width)
            else:continue
            im=im.crop(im.getbbox())
            result.append(np.asarray(im.resize((16,16),Image.Resampling.BOX),dtype=np.float32).reshape(-1)/255)
    return np.array(result)


class Symbols:
    def __init__(self,image):
        self.image=image
        self.width,self.height=image.size
        self.memo={}

    def extract(self):
        gray=self.image.convert('L')
        diff=np.asarray(gray,dtype=np.int16)-np.asarray(gray.filter(ImageFilter.BoxBlur(3)))
        rectangles=[]
        patches=[]
        for mask in (diff>28,diff< -28):
            ids,n=ndi.label(mask,structure=np.ones((3,3)))
            dots=[]
            for idx,(sy,sx) in enumerate(ndi.find_objects(ids),1):
                w,h=sx.stop-sx.start,sy.stop-sy.start
                if max(w,h)>50:continue
                x,y=sx.start+w//2,sy.start+h//2
                if 2<=w<=6 and 2<=h<=6 and .5<=w/h<=2:
                    dots.append((x,y,w,h))
                if w>=7 and w<=36 and h<=5 and w>=4*h and mask[sy,sx].mean()>.78:
                    rectangles.append((x,y,w,h,'bar'))
                if min(w,h)<5 or max(w,h)<8 or not .48<=w/h<=2:continue
                cut=(ids[sy,sx]==idx).astype(np.uint8)*255
                if not 0.075<cut.mean()/255<.82:continue
                patches.append(np.asarray(Image.fromarray(cut).resize((16,16),Image.Resampling.BILINEAR),dtype=np.float32).ravel()/255)
                rectangles.append((x,y,w,h,'shape'))
            for name,items in [('dots',dots),('menu',[p[:4] for p in rectangles if p[4]=='bar'])]:
                for vertical in ([True,False] if name=='dots' else [True]):
                    indexed={(x,y):(w,h) for x,y,w,h in items}
                    for x,y,w,h in items:
                        for gap in range(3 if name=='dots' else 4,14):
                            dx,dy=(0,gap) if vertical else (gap,0)
                            if indexed.get((x-dx,y-dy))==(w,h) and indexed.get((x+dx,y+dy))==(w,h):
                                rectangles.append((x,y,w+2*dx,h+2*dy,name))
                                break
        self.rectangles=rectangles
        self.shapes=np.array([p[:4] for p in rectangles if p[4]=='shape'],dtype=np.float32).reshape(-1,4)
        self.patches=np.array(patches,dtype=np.float32).reshape(-1,256)

    def candidates(self,name):
        if not hasattr(self,'rectangles'):self.extract()
        if name not in self.memo:
            if name in ('min','minus','menu','dots'):
                group='bar' if name in ('min','minus') else name
                self.memo[name]=[(.89,*p[:4]) for p in self.rectangles if p[4]==group]
            else:
                t=templates(name)
                a=self.patches
                scores=(a@t.T)/np.maximum(.001,np.linalg.norm(a,axis=1)[:,None]*np.linalg.norm(t,axis=1))
                best=scores.max(axis=1)
                self.memo[name]=[(float(best[j]),*map(int,self.shapes[j])) for j in np.flatnonzero(best>.63)]
        return self.memo[name]

    def locate(self,prompt):
        name=intent(prompt)
        if not name:return None
        text=prompt.casefold()
        W,H=self.width,self.height
        left=bool(re.search(r'\bleft\b(?! of)',text))
        right=bool(re.search(r'\bright\b(?! of)',text))
        bottom=bool(re.search('bottom|lower|taskbar',text))
        top=bool(re.search('top|upper|toolbar|title bar|tab strip|address bar',text))
        candidates=[]
        for sim,x,y,w,h in self.candidates(name):
            xx,yy=x/W,y/H
            score=sim
            if name in ('min','max','close','restore') and not re.search('tab\b|banner|panel|popup|clear|filter',text):
                score+=.19*xx-.23*yy
                if name in ('min','max') and yy>.3:continue
            if name in ('back','forward','refresh','up','menu','home','undo'):
                score-=.14*xx+.19*yy
            if name in ('back','forward','up','plus','max','close','clock','search','refresh'):
                score-=.15*abs(1-min(w,h)/max(w,h))
            if name in ('back','forward','refresh') and 'browser' in text and yy<.025:score-=.09
            score+=.25*(right-left)*xx+.25*(bottom-top)*yy
            score-=.05*abs(np.log(max(w,h)/16))
            candidates.append((score,sim,x,y,w,h))
        if not candidates:return None
        score,sim,x,y,w,h=max(candidates)
        if sim<.68:return None
        return (int(x),int(y))
