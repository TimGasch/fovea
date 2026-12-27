"""Group window controls by visible top/right edges and horizontal spacing."""
import re
import numpy as np
from .symbols import intent


def locate(sym, image, prompt):
    text = prompt.casefold()
    name = intent(prompt)
    if name not in ("min","max","close","restore"):
        return None
    if re.search(r"\b(tab|filter|clear|popup|banner|cancel|menu|sidebar)\b",text):
        return None
    if "panel" in text and "window" not in text:
        return None
    choices = []
    for sim,x,y,w,h in sym.candidates("close"):
        if sim < .78 or abs(w-h)>2 or not 8 <= w <= 21:
            continue
        scale = (w+h)/20
        # A caption has long aligned edges above and to the right of the X.
        area = np.asarray(image.crop((x-90,y-50,x+55,y+96)).convert("L"),dtype=float)
        top = np.abs(np.diff(area[:46,:75],axis=0))
        right = np.abs(np.diff(area[58:,90:],axis=1))
        a = top[max(0,49-round(24*scale)):50-round(11*scale)].mean(axis=1).max()
        b = right[round(13*scale):round(30*scale)].mean(axis=0).max()
        interior = x+13*scale < image.width and y>10*scale
        edge = min(a,b) if interior else 0
        if edge < 6:
            continue
        spacing = 46*scale
        bars = [((x-u)/2) for _,u,v,sw,sh in sym.candidates("min")
                if abs(v-y)<4*scale and abs((x-u)/2-spacing)<6*scale]
        if bars:
            spacing=min(bars,key=lambda d:abs(d-spacing))
        score = sim + min(edge,60)/200 + .12*bool(bars) + .25*(x+35*scale<image.width and y>30*scale)
        if "dialog" in text and bars:
            score -= .2
        point = round(x-spacing*dict(close=0,min=2,max=1,restore=1)[name]),y
        if point[0]>=0:
            choices.append((score,point))
    return max(choices)[1] if choices else None
