"""Detector objectives for decoded XYXY boxes. No box parametrization selected here."""
import torch
from torch.nn import functional as F


def area(size):
    return size.clamp_min(0).prod(-1)


def giou_loss(pred, target):
    """Aligned pairs, both in global pixels."""
    a,b = pred.float().chunk(2,-1)
    c,d = target.float().chunk(2,-1)
    if not ((b>a).all() and (d>c).all()):
        raise ValueError("Boxes must have strictly positive sizes")
    inter = area(torch.minimum(b,d)-torch.maximum(a,c))
    union = area(b-a)+area(d-c)-inter
    cover = area(torch.maximum(b,d)-torch.minimum(a,c))
    return 1-inter/union+(cover-union)/cover


def objectives(raw, targets, decode):
    """targets[stride] = (valid, xyxy), shapes BHW and BHW4. Zero boxes mean background.
    decode(raw_positive, centers_xy, stride) -> N x 4 global pixel corners.
    """
    obj = reg = 0.
    count = 0
    for stride, head in raw.items():
        valid, boxes = targets[stride]
        pos = boxes.ne(0).any(-1)
        if (pos & ~valid).any():
            raise ValueError("Positive in padding")
        logits = head[:,0].float()[valid]
        labels = pos[valid].float()
        ce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        alpha = .25*labels + .75*(1-labels)
        obj = obj + (alpha*(-torch.expm1(-ce)).square()*ce).sum()
        idx = pos.nonzero()
        count += len(idx)
        values = head[:,1:].movedim(1,-1)[pos].float()
        if len(idx):
            centers = (idx[:,[2,1]].float()+.5)*stride
            pred = decode(values, centers, stride)
            reg = reg + giou_loss(pred,boxes[pos]).sum()
        else:
            reg = reg + values.sum()
    return obj/max(count,1), reg/max(count,1)
