"""Small Windows/web experiment on local OS-Atlas training rows. No benchmark inputs."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from saccade.ranking import PeakRanker, candidates, list_loss
from saccade.v2 import Saccade2, select_tokens
from training.scripts.split_checks import _names, validate_windows

SOURCES = {"win2": ("windows", "win", "win_images"), "web": ("web", "web", "web_images")}


def image_path(atlas, source, row):
    platform, group, folder = SOURCES[source]
    path = Path(row["png"].replace("\\", "/"))
    if (row["split"] != "train" or row["platform"] != platform or row["group"] != group
            or path.is_absolute() or path.drive or len(path.parts) != 2 or path.parts[0] != folder
            or (atlas / path).resolve().parent != (atlas / folder).resolve()):
        raise ValueError(f"Unexpected image source in {source}")
    return atlas / path


def sample(atlas, source, count, rng):
    """Shuffle metadata indices only. Keep the existing 1/40 holdout separate."""
    folder = atlas / source
    offsets = np.load(folder / "meta_off.npy", mmap_mode="r")
    blob = np.load(folder / "meta_blob.npy", mmap_mode="r")
    remaining = {"train": count, "validation": max(1, count // 4)}
    seen = set()
    indices = list(range(len(offsets) - 1))
    rng.shuffle(indices)
    for i in indices:
        row = json.loads(bytes(blob[offsets[i]:offsets[i+1]]))
        if row["split"] != "train" or not row["queries"]:
            continue
        path = image_path(atlas, source, row)
        part = "validation" if int(row["id"][:8], 16) % 40 == 0 else "train"
        key = path.name.casefold()
        if key in seen:
            raise ValueError("Duplicate screenshot in OS-Atlas sample pool")
        seen.add(key)
        if remaining[part]:
            if not path.is_file():
                raise FileNotFoundError(path)
            yield part, path, row
            remaining[part] -= 1
        if not any(remaining.values()):
            return
    raise ValueError(f"Not enough eligible {source} screenshots, missing {remaining}")


@torch.no_grad()
def extract(model, path, row, limit, rng):
    with Image.open(path) as raw:
        image = raw.convert("RGB")
    if image.size != tuple(row["orig_wh"]):
        raise ValueError("OS-Atlas image dimensions differ from cached dimensions")
    items = rng.sample(row["queries"], min(limit, len(row["queries"])))
    queries = [q["instr"] for q in items]
    boxes = torch.tensor([q["bbox"] for q in items], dtype=torch.float32) / row["scale"]
    # Re-run full OCR on the raw image, exactly like the inference pipeline.
    canvas, scale, ocr, icons = model._extract(image)
    tokens = select_tokens(ocr, icons, [], queries, model.icon_limit)
    result = []

    def observe(full, original):
        batch = candidates(full, scale, image, queries, ocr, model.icons.namer)
        result.append((batch.features, batch.valid, batch.targets(boxes)))
        return original

    model._ground(image, queries, canvas, scale, tokens, select=observe)
    if model.dev.type == "cuda" and torch.cuda.max_memory_reserved() >= 14 * 1024**3:
        raise RuntimeError("PyTorch reserved 14 GiB or more")
    return result[0]


def combine(rows):
    return tuple(torch.cat(group) for group in zip(*rows, strict=True))


def fit(head, train, epochs):
    features, valid, positive = train
    if not (positive.any(1) & (valid & ~positive).any(1)).any():
        raise ValueError("No queries with both correct and incorrect candidates")
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.003)
    head.train()
    for _ in range(epochs):
        for ix in torch.randperm(len(features)).split(64):
            loss = list_loss(head(features[ix], valid[ix]), positive[ix])
            if loss is None:
                continue
            if not torch.isfinite(loss):
                raise ValueError("Non-finite ranker loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    head.eval()


@torch.no_grad()
def metrics(head, data):
    features, valid, positive = data
    scores = head(features, valid)
    if not torch.isfinite(scores[valid]).all():
        raise ValueError("Non-finite ranker score")
    ranked = positive.gather(1, scores.argmax(1, keepdim=True)).flatten()
    first = positive[:, 0]
    return dict(n=len(first), first=int(first.sum()), ranked=int(ranked.sum()),
                top5=int(positive.any(1).sum()), gained=int((ranked & ~first).sum()),
                lost=int((first & ~ranked).sum()))


def without_similarity(data):
    features, valid, positive = data
    stripped = features.clone()
    stripped[..., 2:4] = 0
    return stripped, valid, positive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local 6M export")
    parser.add_argument("--storage", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--screens", type=int, default=32, help="Training screenshots per platform")
    parser.add_argument("--queries", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=403)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    if min(args.screens, args.queries, args.epochs) < 1:
        parser.error("Counts must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("PyTorch GPU unavailable. Check your ROCm environment.")
    if args.out.exists():
        parser.error("Specify a new output directory")
    if json.loads((args.model / "config.json").read_text(encoding="utf-8"))["preset"] != "sb":
        parser.error("Use the local 6M (sb) export")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    atlas = args.storage / "osatlas"
    validate_windows(atlas / "win2", _names(atlas / "train_names.txt"), _names(atlas / "hold_names.txt"))
    samples = {s: list(sample(atlas, s, args.screens, rng)) for s in SOURCES}
    model = Saccade2(args.model, device=args.device, zoom=False)
    train, validation = [], {}
    for source, rows in samples.items():
        val = []
        for i, (part, path, row) in enumerate(rows, 1):
            print(f"{source} {i}/{len(rows)}", flush=True)
            dest = val if part == "validation" else train
            dest.append(extract(model, path, row, args.queries, rng))
        validation[source] = combine(val)
    validation["all"] = combine(list(validation.values()))
    # Identical initialisation and batches. Isolate the two direct cosine features.
    full = combine(train)
    vision = {}
    for variant, transform in (("without_cosine", without_similarity), ("with_cosine", lambda x: x)):
        torch.manual_seed(args.seed)
        head = PeakRanker()
        fit(head, transform(full), args.epochs)
        vision[variant] = {s: metrics(head, transform(d)) for s, d in validation.items()}
    report = dict(assist=None, vision=vision,
                  seed=args.seed, screens_per_source=args.screens, epochs=args.epochs,
                  queries_per_screen=args.queries, zoom=False, train_queries=sum(len(t[0]) for t in train))
    args.out.mkdir(parents=True, exist_ok=False)
    save_file(head.state_dict(), str(args.out / "ranker.safetensors"), metadata={"base": "sb"})
    summary = json.dumps(report, indent=2)
    (args.out / "ranker.json").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
