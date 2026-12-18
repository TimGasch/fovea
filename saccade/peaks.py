"""Diagnostic for first-pass grounding, independent of the target annotations."""
import torch
from torch.nn import functional as F

from .model import STRIDE


@torch.no_grad()
def peak_points(logits, k=5, radius=2, *, return_scores=False):
    """Return [Q,k,2] canvas points. Suppress a square around each selected cell.

    Refine each point on the *original* 3x3 neighbourhood like logits_to_point.
    Missing peaks have NaN coordinates. No zoom or structure-dependent tuning.
    """
    if k < 1 or radius < 0:
        raise ValueError("k must be positive and radius nonnegative")
    q, h, w = logits.shape
    scores = logits.float().clone()
    grid_y = torch.arange(h, device=scores.device)[None, :, None]
    grid_x = torch.arange(w, device=scores.device)[None, None, :]
    points, values = [], []
    patch = F.pad(logits.float(), (1, 1, 1, 1), value=-torch.inf)
    offsets = torch.arange(-1, 2, device=scores.device)
    batch = torch.arange(q, device=scores.device)
    for _ in range(k):
        val, idx = scores.flatten(1).max(1)
        values.append(val)
        cy, cx = idx // w, idx % w
        yy = cy[:, None] + offsets + 1
        xx = cx[:, None] + offsets + 1
        p = patch[batch[:, None, None], yy[:, :, None], xx[:, None, :]]
        p = p.flatten(1).softmax(1).reshape(q, 3, 3)
        dx = (p.sum(1) * offsets).sum(1)
        dy = (p.sum(2) * offsets).sum(1)
        xy = (torch.stack((cx + dx, cy + dy), 1) + 0.5) * STRIDE
        points.append(xy.masked_fill(~val.isfinite()[:, None], torch.nan))
        near = ((grid_x - cx[:, None, None]).abs() <= radius) & ((grid_y - cy[:, None, None]).abs() <= radius)
        scores.masked_fill_(near, -torch.inf)
    coords = torch.stack(points, dim=1)
    return (coords, torch.stack(values, dim=1)) if return_scores else coords
