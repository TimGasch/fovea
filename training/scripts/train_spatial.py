"""Train a spatial ranker with synthetic row and column layouts only. CPU by default."""
import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.nn.functional import cross_entropy

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from saccade.spatial import ABOVE, BELOW, LEFT, NEAR, RIGHT, SpatialHead


def layouts(batch, choices, generator):
    """Each control belongs to one label in a repeated row or column of controls."""
    def uniform(*shape):
        return torch.rand(*shape, generator=generator)

    rel = torch.randint(0, 5, (batch,), generator=generator)
    truth = torch.randint(0, choices, (batch,), generator=generator)
    sign = torch.where((rel == LEFT) | (rel == ABOVE), -1, 1)
    horiz = (rel == LEFT) | (rel == RIGHT) | ((rel == NEAR) & (uniform(batch) < 0.5))
    # Settings rows: big horizontal offset, small vertical jitter. Web columns: vice versa.
    pitch = (0.25 + 0.7 * uniform(batch, 1)) / choices
    cross = (torch.arange(choices)[None] - truth[:, None] + 0.32 * (uniform(batch, choices) - 0.5)) * pitch
    along = (0.04 + 0.45 * uniform(batch, 1)) * sign[:, None]
    along = along + (uniform(batch, choices) - 0.5) * pitch * 0.35
    along = torch.where((rel == NEAR)[:, None], along.expand_as(cross) * 0.5, along)
    # Include distractors on the opposite side of the anchor.
    reverse = (uniform(batch, choices) < 0.3) & (torch.arange(choices)[None] != truth[:, None])
    along = torch.where(reverse, -along * 0.4, along)
    xy = torch.stack((along, cross), dim=-1)
    xy = torch.where(horiz[:, None, None], xy, xy.flip(-1))
    # For "near", proximity defines the target, independent of direction.
    truth = torch.where(rel == NEAR, xy.norm(dim=-1).argmin(1), truth)
    return xy, rel, truth


def train(steps, seed):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = SpatialHead()
    opt = torch.optim.AdamW(model.parameters(), lr=0.008)
    for step in range(steps):
        xy, rel, truth = layouts(128, 2 + step % 5, gen)
        loss = cross_entropy(model(xy, rel), truth)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    with torch.inference_mode():
        xy, rel, truth = layouts(4096, 7, torch.Generator().manual_seed(seed + 1))
        correct = model(xy, rel).argmax(1) == truth
        metrics = {"synthetic_n": len(truth), "synthetic_accuracy": correct.float().mean().item(),
                   "steps": steps, "seed": seed, "parameters": sum(p.numel() for p in model.parameters())}
    return model, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=403)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(1)
    head, report = train(args.steps, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(head.state_dict(), str(args.out), metadata={"training": json.dumps(report)})
    print(json.dumps(report, indent=2))
