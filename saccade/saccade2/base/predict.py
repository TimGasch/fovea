"""Run an English instruction against an image and a local OCR cache."""
import argparse,json,math
from pathlib import Path
import torch
from .weights_io import load as load_weights
from PIL import Image
from .small import Small
from .nano_inputs import norm
from .refine import expanded,select
from .nano_inputs import rgb,merge_proposals,prepare
from .data.geometry import Letterbox,center
from .detection import proposals


from functools import lru_cache
from .templates import Templates

@lru_cache(maxsize=1)
def template_bank():
    return Templates(Path(__file__).with_name("templates.npz"))

from .glyph_search import load as load_glyph
from .window_glyphs import WindowGlyphs

@lru_cache(maxsize=1)
def glyph_model():
    return load_glyph(Path(__file__).with_name("glyph.safetensors"))

from .icon_relative import Relative
from .contours import load_bank as load_contours

@lru_cache(maxsize=1)
def contour_bank():
    return load_contours(Path(__file__).with_name("contours.npz"))

def load_model(checkpoint, gpu=None):
    state=load_weights(checkpoint,map_location="cpu",weights_only=True)
    model=Small(state['config']['depth'])
    model.load_state_dict(state['model'],strict=True)
    if gpu is not None:
        from .radeon import enable
        enable(model,gpu)
    return model.eval()


@torch.inference_mode()
def original(net,image,ocr,instruction,k=128):
    image=image.convert('RGB')
    point=WindowGlyphs(glyph_model(),image,ocr).locate(instruction)
    layout=Relative(image,ocr,contour_bank(),glyph_model())
    candidate=layout.revise(instruction,point)
    if candidate is not None:
        return dict(point=candidate,box=None,rank=None,source='contour')
    if point is not None:
        return dict(point=point,box=None,rank=None,source='glyph')
    from .symbols import Symbols
    from . import caption, spans
    from .compact import load_compact
    from .icon_memory import Icons
    from . import neighbors,descriptions
    icons=Icons(image,load_compact())
    point=neighbors.locate(icons,ocr,instruction)
    if point is not None:
        return dict(point=point,box=None,rank=None,source='neighbor')
    point=descriptions.describe(icons,ocr,instruction)
    if point is not None:
        return dict(point=point,box=None,rank=None,source='action')
    point=icons.locate(instruction)
    if point is not None:
        return dict(point=point,box=None,rank=None,source='icon_memory')
    sym=Symbols(image)
    point=caption.locate(sym,image,instruction)
    if point is not None:
        return dict(point=point,box=None,rank=None,source='caption')
    point=sym.locate(instruction)
    if point is not None:
        return dict(point=point,box=None,rank=None,source='symbol')
    point=spans.locate(ocr,instruction)
    if point is not None:
        return dict(point=point,box=None,rank=None,source='ocr_span')
    from .fragments import partial
    point=partial(ocr,instruction)
    if point is not None:
        return dict(point=point,box=None,rank=None,source='ocr_fragment')
    point=template_bank().locate(image,instruction)
    if point is not None:
        return dict(point=point,box=None,rank=None,source='template')
    view=Letterbox(image.size)
    raw,p2=net.detector(rgb(view.render(image))[None])
    words=[]
    for box,label,confidence in ocr:
        x,y,r,b=box
        xyxy=[max(0,x),max(0,y),min(image.width,r),min(image.height,b)]
        if xyxy[0]<xyxy[2] and xyxy[1]<xyxy[3] and label.strip() and math.isfinite(confidence):
            words.append(dict(xyxy=xyxy,text=label,ocr=confidence))
    props=expanded(merge_proposals(words,proposals(raw,view,limit=k)),k)
    if not props:
        return None
    args,truncated=prepare(image,props,instruction)
    logits=net.rank(p2,*args[1:])[0]
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Invalid ranking")
    selected=select(logits,[norm(p.get("text","")) for p in props],instruction)
    return dict(point=center(props[selected]["xyxy"]),box=props[selected]['xyxy'],rank=selected+1,
                prompt_truncated=truncated,candidates=len(props))


@lru_cache(maxsize=1)
def encoder():
    from .spatial_lex import load_encoder
    return load_encoder(Path(__file__).with_name('encoder.safetensors'))

@torch.inference_mode()
def previous(net,image,ocr,instruction,k=128):
    from .prompt_area import revise,absolute,REL
    from .spatial_route import read_prompt,choose
    prompt=read_prompt(encoder(),instruction)
    old=original(net,image,ocr,instruction,k)
    if not old or not (prompt or absolute(instruction) or REL.search(instruction.casefold())):return old
    image=image.convert('RGB')
    view=Letterbox(image.size)
    raw,p2=net.detector(rgb(view.render(image))[None])
    words=[]
    for box,label,confidence in ocr:
        x,y,r,b=box
        xyxy=[max(0,x),max(0,y),min(image.width,r),min(image.height,b)]
        if xyxy[0]<xyxy[2] and xyxy[1]<xyxy[3] and label.strip() and math.isfinite(confidence):
            words.append(dict(xyxy=xyxy,text=label,ocr=confidence))
    props=expanded(merge_proposals(words,proposals(raw,view,limit=k)),k)
    if not props:
        return None
    args,truncated=prepare(image,props,instruction)
    logits=net.rank(p2,*args[1:])[0]
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Invalid ranking")

    points=[center(p['xyxy']) for p in props]
    a=args[5][0].numpy()
    xy=(a[:,:2]+a[:,2:4])/2
    point,kind=revise(instruction,[norm(p.get('text','')) for p in props],xy,logits.numpy(),points,old['point'],image.size)
    point,newkind=choose(prompt,instruction,[norm(p.get('text','')) for p in props],xy,logits.numpy(),points,point,image.size)
    kind=newkind or kind
    if point==old['point']:return old
    return dict(point=point,box=None,rank=None,source=kind)

@torch.inference_mode()
def predict(net,image,ocr,instruction,k=128):
    from .guided import guided
    point=guided(instruction,ocr,image.size)
    if point is not None:
        return dict(point=point,box=None,rank=None,source='guided')
    return previous(net,image,ocr,instruction,k)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("image",type=Path)
    p.add_argument("instruction")
    p.add_argument("--ocr",type=Path,help="JSON array of [[x1,y1,x2,y2],text,confidence] items")
    p.add_argument("--radeon",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(4)
    gpu=None
    if args.radeon:
        from .radeon import Radeon
        gpu=Radeon()
    net=load_model(args.checkpoint,gpu)
    rows=json.loads(args.ocr.read_text(encoding="utf-8-sig")) if args.ocr else []
    if isinstance(rows,dict):
        rows=rows['ocr']
    with Image.open(args.image) as image:
        print(json.dumps(predict(net,image,rows,args.instruction)))
