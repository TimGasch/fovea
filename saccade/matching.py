"""Versioned OCR matching shared by Saccade-2 training, evaluation and inference."""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
from torch import nn
from torch.nn import functional as F

from .text import InstructionMatcher, N_MATCH, ORDINAL, normalize, trigrams

EXTRA = ("box_words", "query_words", "idf_overlap", "best_word", "stem_overlap")
WIDTH = {"v1": N_MATCH, "v2": N_MATCH + len(EXTRA)}
WORD = re.compile(r"[^\W_]+")
POSITION = re.compile(
    r"\b(?:top|bottom|left|right|leftmost|rightmost|corner|upper|lower|edge|side|"
    r"middle|centre|center|oben|unten|links|rechts|mitte|ecke)\b", re.I
)


def _stem(word):
    # Conservative English and German inflections. Exact matching remains available.
    for suffix in ("ing", "ern", "en", "es", "ed", "s"):
        if len(word) >= len(suffix) + 4 and word.endswith(suffix):
            return word[:-len(suffix)]
    return word


def match_features(queries, texts, capacity, version="v1"):
    """Build [queries, slots, channels]. Compute document frequency once per screen."""
    if len(texts) > capacity:
        raise ValueError("Select text candidates before building match features")
    out = np.zeros((len(queries), capacity, WIDTH[version]), dtype=np.float32)
    if not texts:
        return out
    norm = list(map(normalize, texts))
    tri = [trigrams(t) if t else set() for t in norm]
    for i, query in enumerate(queries):
        out[i, :len(texts), :N_MATCH] = InstructionMatcher(query).features(norm, tri)
    if version == "v1":
        return out

    boxes = [set(WORD.findall(t)) for t in norm]
    stems = [{_stem(w) for w in words} for words in boxes]
    freq = Counter(w for words in boxes for w in words)
    log_n = math.log1p(len(boxes))
    idf = {w: 1 + log_n - math.log1p(n) for w, n in freq.items()}
    weights = [sum(idf[w] for w in box) for box in boxes]
    for i, query in enumerate(queries):
        words = set(WORD.findall(ORDINAL.sub(r"\1", normalize(query))))
        if not words:
            continue
        roots = {_stem(w) for w in words}
        query_weight = sum(idf.get(w, 1 + log_n) for w in words)
        for j, box in enumerate(boxes):
            if not box:
                continue
            common = words & box
            total = sum(idf[w] for w in common)
            out[i, j, N_MATCH:] = (
                len(common) / len(box),
                len(common) / len(words),
                2 * total / (query_weight + weights[j]),
                max((idf[w] for w in common), default=0.0) / (1 + log_n),
                2 * len(roots & stems[j]) / (len(roots) + len(stems[j])),
            )
    return out


def configure_matcher(model, version):
    """Expand all three paths before optimizer creation. Preserve V1 logits at step zero."""
    width = WIDTH[version]
    old = model.match_mem.in_features
    if old == width:
        return
    if old != N_MATCH or width < old:
        raise ValueError(f"Unsupported feature migration {old} -> {width}")
    delta = width - old
    # Zero padding avoids consuming RNG, so the two training arms keep identical data order.
    def pad(layer, key, dims):
        previous = getattr(layer, key)
        setattr(layer, key, nn.Parameter(F.pad(previous.detach(), dims), requires_grad=previous.requires_grad))

    pad(model.match_mem, "weight", (0, delta))
    pad(model.match_pix, "weight", (0, 0, 0, 0, 0, delta))
    pad(model.match_mix, "weight", (0, 0, 0, delta))
    pad(model.match_mix, "bias", (0, delta))
    model.match_mem.in_features = width
    model.match_pix.in_channels = width
    model.match_mix.out_features = width


def checkpoint_matcher(state):
    width = state["match_mem.weight"].shape[1]
    for name, size in WIDTH.items():
        if width == size:
            return name
    raise ValueError(f"Unknown text matcher width {width}")
