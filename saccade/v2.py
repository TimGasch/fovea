"""Saccade-1.1 ranker inference. Explicit opt-in, local inference, no mouse actions."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file

from .matching import POSITION
from .pipeline import MAX_TOKENS, Hit, Saccade, _structure_tokens
from .peaks import peak_points
from .ranking import candidate_features, choose, load_ranker
from .spatial import Choice, SpatialHead, resolve
from .text import normalize, trigrams


@dataclass
class AlphaHit(Hit):
    """confidence is the original heatmap score, never a calibrated action probability."""
    spatial: Choice | None = None
    selected_peak: int | None = None


ICON_MIN_CONF = 0.2  # same selection as training (kftrain WithIcons) and Saccade-1 config "icons"


def select_tokens(ocr, icons, ui, queries, icon_limit=40, min_conf=ICON_MIN_CONF):
    """Keep independent icon and structure budgets. Boxes use canvas coordinates."""
    visual = sorted((t for t in icons if t[2] >= min_conf and t[1].strip()),
                    key=lambda t: -t[2])[:icon_limit]
    structure = []
    if ui:
        words = [normalize(q) for q in queries]
        terms = [trigrams(q) for q in words]
        def priority(item):
            name = normalize(item[1])
            grams = trigrams(name)
            return max((name == q, f" {name} " in f" {q} ", len(grams & g) / max(1, len(grams)))
                       for q, g in zip(words, terms))
        structure = sorted(ui, key=priority, reverse=True)[:40]
    return ocr[:MAX_TOKENS - len(visual) - len(structure)] + structure + visual


def trim_padding(args):
    """One image, packed valid tokens, arbitrary number of instructions."""
    ids, boxes, valid, queries, index, features = args
    k = max(1, int(valid[0].sum()))
    length = max(2, int((queries != 0).sum(1).max()))
    return [ids[:, :k], boxes[:, :k], valid[:, :k], queries[:, :length], index, features[:, :k]]


class Saccade2(Saccade):
    HF_ORG = "TimGasch"  # Hugging Face account (GitHub is TimGasch), same as Saccade-1

    def __init__(self, folder, device=None, ocr_gpu=False, *, spatial_weights=None,
                 icon_limit=40, zoom=True, ranker_weights=None):
        if not 0 <= icon_limit <= 40:
            raise ValueError("icon_limit must be between 0 and 40")
        super().__init__(folder, device=device, ocr_gpu=ocr_gpu)
        self.icon_limit = icon_limit
        self.zoom = zoom
        # ranker_weights: None = use the model folder's ranker (config "ranker"), if any; False = off; path = that file.
        self.ranker, self.ranker_version = None, None
        default_candidates = 5
        if ranker_weights is None and self.cfg.get("ranker"):
            default_candidates = self.cfg["ranker"].get("candidates", 5)
            ranker_weights = self.dir / self.cfg["ranker"]["file"]
        if ranker_weights:
            self.ranker, self.ranker_version, self.ranker_candidates = load_ranker(
                ranker_weights, default_candidates=default_candidates)
        self.use_spatial = True
        self.spatial = SpatialHead().eval()
        path = spatial_weights or Path(__file__).with_name("spatial_v2.safetensors")
        self.spatial.load_state_dict(load_file(str(path)))

    def _zoom_weight(self, query):
        if not self.zoom:
            return None
        return self.cfg["zoom_weight_positional" if POSITION.search(query) else "zoom_weight"]

    def _forward(self, img, args):
        return super()._forward(img, trim_padding(args))

    def _zoom_checks(self, img, scale, tokens, instrs, points, full, valid):
        from .ranking import zoom_columns

        checks = torch.zeros(*valid.shape, 5)
        if min(1.0, 2 * scale) > 1.15 * scale:
            pts = points.cpu().numpy()
            for i, q in enumerate(instrs):
                w = self._zoom_weight(q)
                w = self.cfg["zoom_weight"] if w is None else w
                for c in range(valid.shape[1]):
                    if valid[i, c]:
                        _, checks[i, c] = self._zoom(img, scale, tokens, q, pts[i, c].tolist(), full[i], w, check=True)
        return zoom_columns(checks, valid)

    def _run(self, img, instrs, structure):
        if not instrs:
            return []
        canvas, scale, ocr, icons = self._extract(img)
        enabled = [e for e in structure or [] if e.get("enabled", True)]
        ui = _structure_tokens(enabled, scale, img.size) if enabled else []
        tokens = select_tokens(ocr, icons, ui, instrs, self.icon_limit)
        if getattr(self, "ranker", None) is not None:
            # Exact labels the model actually received (budget-truncated OCR + structure), as in ranker_bench.
            visual = {id(t) for t in icons}
            labels = [t for t in tokens if id(t) not in visual]
            ranks = []

            def select(full, original):
                points, logits = peak_points(full, k=self.ranker_candidates, return_scores=True)
                # Same icon hypotheses as in training (kftrain WithIcons: confidence >= 0.2, at most 40).
                hyp = sorted((t for t in icons if t[2] >= ICON_MIN_CONF), key=lambda t: -t[2])[:40]
                v3 = self.ranker_version == "v3"
                batch = candidate_features(points, logits, scale, img, instrs, labels, self.icons.namer,
                                           icons=hyp, version="v2" if v3 else self.ranker_version)
                if v3:  # zoom check of every candidate (same as ranker_bench --zoom), then the learned choice
                    batch.features = torch.cat([batch.features, self._zoom_checks(img, scale, tokens, instrs, points,
                                                                                  full, batch.valid)], -1)
                points, indices = choose(self.ranker, batch, torch.from_numpy(original) / scale)
                ranks.extend(indices.tolist())
                return (points * scale).numpy()

            # The ranker picks among the top-K peaks before zoom.
            hits = self._ground(img, instrs, canvas, scale, tokens, select=select)
        else:
            hits, ranks = self._ground(img, instrs, canvas, scale, tokens), [None] * len(instrs)
        # The spatial head still resolves explicit relations ("'Run' near 'Name'") afterwards, with or without ranker.
        # Rerank actual labels only. Icon names are hypotheses, never exact references.
        results = []
        for hit, rank in zip(hits, ranks, strict=True):
            decision = resolve(self.spatial, hit.instruction, ocr + ui, scale, img.size) if getattr(self, "use_spatial", True) else None
            result = AlphaHit(**vars(hit), spatial=decision, selected_peak=rank)
            if decision is not None:
                result.x, result.y = decision.point
            results.append(result)
        return results


def main():
    """Read-only CLI. Live mode captures the primary Windows monitor."""
    import argparse
    import json
    import sys
    from dataclasses import asdict

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--live", action="store_true", help="Windows primary monitor and UI Automation")
    parser.add_argument("--model", default="TimGasch/saccade-1.1-6m")
    parser.add_argument("--ranker", type=Path, help="Local trained top-K head (.safetensors); default: the model's own")
    parser.add_argument("--no-ranker", action="store_true", help="Disable the top-K ranker (spatial alpha instead)")
    parser.add_argument("--no-zoom", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("queries", nargs="+")
    args = parser.parse_args()
    if args.live and sys.platform != "win32":
        parser.error("--live requires Windows")
    model = Saccade2.from_pretrained(args.model, device=args.device, zoom=not args.no_zoom,
                                     ranker_weights=False if args.no_ranker else args.ranker)
    image, structure = args.image, None
    if args.live:
        from .screen import capture
        from .uia import read_elements

        image, _ = capture()
        structure = read_elements()
    hits = model.locate(image, args.queries, structure=structure)
    print(json.dumps([asdict(hit) for hit in hits], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
