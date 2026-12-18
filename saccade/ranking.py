"""Optional frozen icon/text similarity and learned selection among K heatmap peaks."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torch import nn

from .icons import S
from .matching import WIDTH, WORD, match_features
from .peaks import peak_points

FEATURES = 5 + WIDTH["v2"]  # v1: logit gap, rank, two crop similarities, label present, matches
# v2 adds: icon-name hypothesis match at the point (4 match channels + namer confidence), normalised distance to
# the first peak, normalised candidate x/y on the canvas, and four direction-word flags of the instruction.
EXTRA_V2 = 5 + 1 + 2 + 4
# v3 adds a zoom check of every candidate: zoom available, crop peak log-prob, crop max element score, element score
# at the zoomed point, zoom shift (canvas widths), and that element score relative to the best candidate of the query.
ZOOM_EXTRA = 6
FEATURE_WIDTH = {"v1": FEATURES, "v2": FEATURES + EXTRA_V2, "v3": FEATURES + EXTRA_V2 + ZOOM_EXTRA}
ICON_CHANNELS = (1, 2, 5, 6)  # cover, dice, box-word share, query-word share (matching.match_features v2)
DIRECTION_WORDS = (
    ("top", "upper", "oben", "obere", "oberen"), ("bottom", "lower", "unten", "untere", "unteren"),
    ("left", "leftmost", "links", "linke", "linken"), ("right", "rightmost", "rechts", "rechte", "rechten"),
)


@dataclass
class Candidates:
    points: torch.Tensor   # original screenshot pixels, [Q,K,2]
    features: torch.Tensor  # [Q,K,F], CPU
    valid: torch.Tensor   # [Q,K]

    def targets(self, boxes):
        bounds = torch.as_tensor(boxes, dtype=self.points.dtype)[:, None]
        return self.valid & ((self.points >= bounds[..., :2]) & (self.points <= bounds[..., 2:])).all(-1)


@torch.no_grad()
def icon_similarity(namer, image, queries, points):
    """Cosine similarity with the instruction, without selecting a vocabulary name."""
    vectors, text = icon_embeddings(namer, image, queries, points)
    return (vectors * text[:, None, None, :]).sum(-1).cpu()


@torch.no_grad()
def icon_embeddings(namer, image, queries, points):
    """Normalised namer embeddings: crops [Q,K,2,D] (14 px and 28 px half-size around each point) and
    instructions [Q,D], on the namer's device (s2-visual-rank-01 keeps the full vectors)."""
    device = next(namer.parameters()).device
    text = namer.embed_txt(namer.encode_names(queries).to(device))
    crops = []
    # Keep both a tight view and a context view. Reuse equal crops between queries.
    crop_id, indices = {}, []
    for x, y in points.reshape(-1, 2).tolist():
        for half in (14, 28):
            key = (round(x), round(y), half)
            if key not in crop_id:
                cx, cy, r = key
                crop = image.crop((cx-r, cy-r, cx+r, cy+r)).resize((S, S), Image.BILINEAR)
                crop_id[key] = len(crops)
                crops.append(np.asarray(crop))
            indices.append(crop_id[key])
    pixels = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2)
    vectors = torch.cat([namer.embed_img(part.to(device)) for part in pixels.split(64)])
    vectors = vectors[torch.tensor(indices, device=device)].reshape(*points.shape[:2], 2, -1)
    return vectors, text


@torch.no_grad()
def candidates(full, scale, image, queries, tokens, namer):
    """Labels are canvas boxes. Never inspect the ground truth when generating candidates."""
    points, logits = peak_points(full, return_scores=True)
    return candidate_features(points, logits, scale, image, queries, tokens, namer)


@torch.no_grad()
def candidate_features(points, logits, scale, image, queries, tokens, namer, icons=(), version="v1"):
    """points/logits from peak_points (canvas px). tokens: exact labels only (OCR, UIA/DOM), canvas boxes.
    icons: icon-namer hypotheses (canvas box, name, confidence), used by version "v2" only.
    Shared by inference and the bench-format training/evaluation (training/scripts/ranker_bench.py)."""
    points, logits = points.cpu(), logits.cpu()
    pixels = points / scale
    valid = (torch.isfinite(pixels).all(-1) & (pixels >= 0).all(-1)
             & (pixels < torch.tensor(image.size)).all(-1) & logits.cpu().isfinite())
    clean = pixels.masked_fill(~valid[..., None], 0)
    similarity = icon_similarity(namer, image, queries, clean)
    match = torch.zeros((*valid.shape, WIDTH["v2"]))
    present = torch.zeros_like(valid)
    if tokens:
        boxes = torch.tensor([b for b, _, _ in tokens], dtype=torch.float32)
        features = match_features(queries, [t for _, t, _ in tokens], len(tokens), "v2")
        pos = points.cpu()[:, :, None, :]
        inside = ((pos >= boxes[:, :2]) & (pos <= boxes[:, 2:])).all(-1)
        present = inside.any(-1)
        match = (torch.from_numpy(features)[:, None] * inside[..., None]).amax(2)
    gap = (logits - logits[:, :1]).cpu().nan_to_num().clamp(-20, 0)
    ranks = torch.linspace(0, 1, valid.shape[1]).expand_as(gap)
    fields = [gap[..., None], ranks[..., None], similarity, present[..., None].float(), match]
    if version == "v2":
        fields += _extra_v2(points, valid, queries, icons)
    elif version != "v1":
        raise ValueError(f"unknown ranker feature version {version}")
    fields = torch.cat(fields, dim=-1)
    return Candidates(pixels, fields.masked_fill(~valid[..., None], 0), valid)


def _extra_v2(points, valid, queries, icons):
    from .model import CANVAS_H, CANVAS_W

    q, k = valid.shape
    icon_match = torch.zeros((q, k, len(ICON_CHANNELS) + 1))
    if icons:
        boxes = torch.tensor([b for b, _, _ in icons], dtype=torch.float32)
        conf = torch.tensor([float(c) for _, _, c in icons], dtype=torch.float32)
        feats = torch.from_numpy(match_features(queries, [t for _, t, _ in icons], len(icons), "v2"))
        feats = torch.cat((feats[..., list(ICON_CHANNELS)], conf.expand(q, -1)[..., None]), -1)  # [Q,I,5]
        pos = points[:, :, None, :]
        inside = ((pos >= boxes[:, :2]) & (pos <= boxes[:, 2:])).all(-1)  # [Q,K,I]
        icon_match = (feats[:, None] * inside[..., None]).amax(2)
    clean = points.nan_to_num(0.0)
    diag = (CANVAS_W ** 2 + CANVAS_H ** 2) ** 0.5
    dist = ((clean - clean[:, :1]).norm(dim=-1) / diag)[..., None]
    xy = clean / torch.tensor([CANVAS_W, CANVAS_H], dtype=torch.float32)
    flags = torch.tensor([[float(any(w in words for w in group)) for group in DIRECTION_WORDS]
                          for words in (set(WORD.findall(qq.lower())) for qq in queries)]).view(q, 1, -1)
    return [icon_match, dist, xy, flags.expand(q, k, -1)]


class PeakRanker(nn.Module):
    """Shared residual scorer. Before training, preserve the original peak order."""
    def __init__(self, features=FEATURES, hidden=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(features, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, valid):
        score = x[..., 0] + self.net(x).squeeze(-1)
        return score.masked_fill(~valid, -torch.inf)


def list_loss(scores, positive):
    """Maximise probability mass over all correct peaks. Omit uncovered targets."""
    covered = positive.any(dim=1)
    if not covered.any():
        return None
    logits = scores[covered]
    correct = logits.masked_fill(~positive[covered], -torch.inf)
    return (logits.logsumexp(1) - correct.logsumexp(1)).mean()


@torch.no_grad()
def choose(ranker, batch, original):
    scores = ranker(batch.features, batch.valid)
    idx = scores.argmax(1)
    selected = batch.points[torch.arange(len(idx)), idx]
    # No usable peak, or invalid learned output: defer to the unmodified heatmap point.
    usable = scores.amax(1).isfinite()
    return torch.where(usable[:, None], selected, original), torch.where(usable, idx + 1, 0)


def load_ranker(path, *, default_candidates=5):
    """Return the head, feature version and peak count. Older files omit the peak count."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    state = load_file(str(path))
    with safe_open(str(path), "pt") as f:
        meta = f.metadata() or {}
    width = state["net.0.weight"].shape[1]
    version = meta.get("features") or next(v for v, n in FEATURE_WIDTH.items() if n == width)
    if FEATURE_WIDTH[version] != width:
        raise ValueError(f"ranker width {width} does not match feature version {version}")
    head = PeakRanker(width, state["net.0.weight"].shape[0])
    head.load_state_dict(state)
    return head.eval(), version, int(meta.get("candidates", default_candidates))


def zoom_check(clp, cle, crop_point, point, zoomed, canvas_w, stride, w8, h8):
    """One candidate's zoom verification -> 5 values (the relative column is added by zoom_columns).
    clp / cle: crop click log-probabilities and element log-sigmoid scores, flat [H8*W8]; crop_point: zoomed point in
    crop-canvas px; point / zoomed: candidate before and after zoom in full-canvas px."""
    clp, cle = clp.reshape(-1).float(), cle.reshape(-1).float()
    xi = min(max(int(crop_point[0] // stride), 0), w8 - 1)
    yi = min(max(int(crop_point[1] // stride), 0), h8 - 1)
    shift = float(np.hypot(zoomed[0] - point[0], zoomed[1] - point[1])) / canvas_w
    # element scores arrive as log-sigmoid values close to 0; back to logits for a usable scale
    def logit(v):
        return float(np.clip(v - np.log(-np.expm1(min(v, -1e-7))), -12, 12))
    return torch.tensor([1.0, float(clp.max()), logit(float(cle.max())), logit(float(cle[yi * w8 + xi])), shift])


def zoom_columns(checks, valid):
    """checks: [Q,K,5] from zoom_check (zeros where not computed) -> [Q,K,6] with the relative element score."""
    checks = torch.as_tensor(checks, dtype=torch.float32)
    have = valid & (checks[..., 0] > 0)
    at = checks[..., 3].masked_fill(~have, -torch.inf)
    best = at.amax(1, keepdim=True)
    rel = torch.where(have, checks[..., 3] - best, torch.zeros_like(best).expand_as(at))
    return torch.cat([checks, rel[..., None]], -1).masked_fill(~have[..., None], 0)
