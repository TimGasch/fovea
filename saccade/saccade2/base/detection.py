"""Nano detector integration. Coordinates stay in global pixels until postprocessing."""
import torch
from torch.nn import functional as F
from .research.raster_synthetic import probe
from .nano_losses import objectives

STRIDES = (4, 8, 16)


def decode(values, centers, stride):
    """EXP-002 B. Last dimensions 4 and 2, respectively."""
    if values.dtype in (torch.float16, torch.bfloat16):
        values = values.float()
    mid = centers + values[..., :2] * stride
    half = F.softplus(values[..., 2:]) * (stride / 2)
    return torch.cat((mid-half, mid+half), dim=-1)


def valid_mask(view, stride):
    w, h = view.canvas
    left, top = view.offset
    width, height = view.size
    x = (torch.arange(w//stride)+.5)*stride
    y = (torch.arange(h//stride)+.5)*stride
    return ((x >= left) & (x < left+width))[None, :] & ((y >= top) & (y < top+height))[:, None]


def targets(info, device="cpu"):
    """Build dense target planes from EXP-001 B, preserving unmatched IDs."""
    planes = {}
    unmatched = []
    for s in STRIDES:
        valid = torch.stack([valid_mask(view, s) for _,view,_ in info])
        planes[s] = valid, torch.zeros((*valid.shape,4), dtype=torch.float32)
    for i,(sid,view,boxes) in enumerate(info):
        if view.canvas != (1024,640):
            raise ValueError("Detector expects the 1024 x 640 canvas")
        assignment = probe(view.original,boxes)
        owners = dict(assignment["original_cells"])
        for eid, rec in assignment["extra"].items():
            if rec["cell"] in owners:
                raise ValueError("Duplicate owner")
            owners[rec["cell"]] = eid
        unmatched.extend((sid,eid) for eid in assignment["unresolved"])
        projected = {k: torch.tensor(view.project(box),dtype=torch.float32) for k,box in boxes.items()}
        for (s,y,x), eid in owners.items():
            planes[s][1][i,y,x] = projected[eid]
    return {s:(mask.to(device),xyxy.to(device)) for s,(mask,xyxy) in planes.items()}, unmatched


def nms(boxes, scores, threshold=.7, limit=None):
    """Greedy NMS, with deterministic tie breaking by top, left, input order."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    order = torch.arange(len(scores),device=scores.device)
    for v,desc in ((boxes[:,0],False),(boxes[:,1],False),(scores,True)):
        order = order[v[order].argsort(descending=desc, stable=True)]
    areas = (boxes[:,2:]-boxes[:,:2]).prod(1)
    keep = []
    while order.numel():
        i, rest = order[0], order[1:]
        keep.append(int(i))
        if len(keep)==limit:
            break
        lo = torch.maximum(boxes[i,:2], boxes[rest,:2])
        hi = torch.minimum(boxes[i,2:], boxes[rest,2:])
        intersection = (hi-lo).clamp_min(0).prod(1)
        overlap = intersection/(areas[i]+areas[rest]-intersection)
        order = rest[overlap <= threshold]
    return keep


@torch.no_grad()
def proposals(raw, view, index=0, limit=None, min_score=0.):
    """Single screen, no target input. Optional limit after suppression for previews."""
    if not 0 <= min_score <= 1:
        raise ValueError("Invalid probability threshold")
    parts = []
    for s in STRIDES:
        plane = raw[s][index].movedim(0,-1).float().cpu()
        mask = valid_mask(view,s)
        if plane.shape != (*mask.shape,5) or not torch.isfinite(plane).all():
            raise ValueError("Invalid detector output")
        score = plane[...,0].sigmoid()
        use = mask & (score >= min_score)
        centers = (use.nonzero()[:,[1,0]]+.5)*s
        xyxy = decode(plane[use][:,1:],centers,s)
        if not torch.isfinite(xyxy).all():
            raise ValueError("Nonfinite box")
        original = (xyxy-xyxy.new_tensor(view.offset*2))/xyxy.new_tensor(view.scales*2)
        visible = torch.minimum(original.clamp_min(0),original.new_tensor(view.original*2))
        good = (visible[:,2:]>visible[:,:2]).all(1)
        parts.append((visible[good],score[use][good]))
    boxes,scores = [torch.cat(a) for a in zip(*parts)]
    return [dict(xyxy=boxes[i].tolist(),det=scores[i].item()) for i in nms(boxes,scores,limit=limit)]


def detector_pass(model, images, info, optimizer=None):
    """One batch. No optimizer means evaluation without BN updates."""
    training = optimizer is not None
    model.train(training)
    device = next(model.parameters()).device
    labels, missing = targets(info,device)
    if training:
        optimizer.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(training):
        raw, _ = model(images.to(device))
        obj, reg = objectives(raw,labels,decode)
        loss = obj+reg
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite loss")
        if training:
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError("Missing or nonfinite gradient")
            optimizer.step()
    return dict(loss=loss.item(), focal=obj.item(), giou=reg.item(), missing=missing)


def detector_epoch(model, loader, optimizer=None):
    """Run one split. Return per-batch logs and keep every unmatched target ID."""
    logs = []
    for images, info in loader:
        row = detector_pass(model, images, info, optimizer)
        row["screens"] = [s for s, _, _ in info]
        logs.append(row)
    if not logs:
        raise ValueError("Empty split")
    return logs
