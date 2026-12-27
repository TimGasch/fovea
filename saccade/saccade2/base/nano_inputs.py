"""Read-only input path for the audited dense-v2 reference and proposed regions."""
import json
import math
import unicodedata
from pathlib import Path

import torch
from PIL import Image
from .data.geometry import Letterbox, center, xyxy
from .nano import tokenize


def rgb(image):
    w, h = image.size
    return torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).view(h,w,3).permute(2,0,1).float()/255


class DenseScreens(torch.utils.data.Dataset):
    def __init__(self, manifest, split):
        if split not in ("train", "synth_dev"):
            raise ValueError(split)
        path = Path(manifest)
        self.root = path.resolve().parent
        with path.open(encoding="utf-8-sig") as stream:
            self.rows = [r for r in map(json.loads, stream) if r["split"] == split]
        if not self.rows or not all(r["dense"] for r in self.rows):
            raise ValueError("Expected dense split")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        r = self.rows[index]
        path = (self.root/r["image"]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Outside data root")
        view = Letterbox((r["width"], r["height"]))
        with Image.open(path) as image:
            x = rgb(view.render(image))
        boxes = {e["id"]: xyxy(e["xyxy"], *view.original) for e in r["elements"]}
        return x, (r["screen_id"], view, boxes)


def collate(samples):
    images, info = zip(*samples)
    return torch.stack(images), info


def crop(image, box):
    l,t,r,b = box
    dx,dy = (r-l)*.1, (b-t)*.1
    x,y = math.floor(l-dx), math.floor(t-dy)
    x2,y2 = math.ceil(r+dx), math.ceil(b+dy)
    tile = Image.new("RGB", (x2-x, y2-y), (128,)*3)
    tile.paste(image, (-x,-y))
    return rgb(Letterbox(tile.size, (48,48)).render(tile))


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def prepare(image, proposals, prompt):
    """Single screen. Proposals from OCR/detection only, never from DenseScreens labels."""
    image = image.convert("RGB")
    w,h = image.size
    view = Letterbox(image.size)
    instruction, truncated = tokenize(prompt)
    q = norm(prompt)
    boxes, crops, ocr, extra = [], [], [], []
    for p in proposals:
        box = xyxy(p["xyxy"], w,h)
        boxes.append(view.project(box))
        crops.append(crop(image, box))
        text = p.get("text", "")
        ocr.append(tokenize(text,32)[0])
        label = norm(text)
        words = set(label.split())
        extra.append([v/d for v,d in zip(box,(w,h,w,h))]+[
            int("ocr" in p), int("det" in p), p.get("ocr",0.), p.get("det",0.),
            int(bool(label) and label in q), len(words.intersection(q.split()))/max(1,len(words))])
    k = len(boxes)
    return (rgb(view.render(image))[None], torch.tensor(boxes,dtype=torch.float32).reshape(1,k,4),
            torch.stack(crops)[None] if k else torch.empty(1,0,3,48,48),
            torch.tensor([instruction]), torch.tensor(ocr,dtype=torch.long).reshape(1,k,32),
            torch.tensor(extra,dtype=torch.float32).reshape(1,k,10),
            torch.ones(1,k,dtype=torch.bool)), truncated


def click(logits, proposals):
    if not torch.isfinite(logits).any():
        return None
    return center(proposals[int(logits.argmax())]["xyxy"])


def iou(a, b):
    w = max(0, min(a[2],b[2])-max(a[0],b[0]))
    h = max(0, min(a[3],b[3])-max(a[1],b[1]))
    area = lambda x: (x[2]-x[0])*(x[3]-x[1])
    return w*h/(area(a)+area(b)-w*h)


def merge_proposals(ocr, detector):
    """Validated original-pixel proposals, detector already NMS-filtered. Slice to K later."""
    from itertools import zip_longest

    def ordered(seq, key):
        return sorted(seq,key=lambda p:(-p[key],p["xyxy"][1],p["xyxy"][0]))

    out = []
    for pair in zip_longest(ordered(ocr,"ocr"),ordered(detector,"det")):
        for p in pair:
            if p is None:
                continue
            match = next((q for q in out if iou(p["xyxy"],q["xyxy"])>=.9),None)
            if match is None:
                out.append(dict(p))
            else:
                for key in ("ocr","det","text"):
                    if key in p:
                        match.setdefault(key,p[key])
    return out
