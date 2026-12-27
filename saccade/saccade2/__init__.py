"""Saccade-2: a system of small networks and rules. CPU only, screenshot pixels only, no mouse actions.

system/ and base/ are the frozen research code behind the published scores. Both model sizes use the same code.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import torch
from PIL import Image

from ..pipeline import Hit, Saccade
from .ocr import OCR


class Screen:
    """One screenshot. Further instructions on the same screen reuse the OCR and the symbol scores."""

    def __init__(self, model, image, ocr=None):
        self.model = model
        self.image = (image if isinstance(image, Image.Image) else Image.open(image)).convert("RGB")
        self.ocr = [tuple(o) for o in (model.ocr(self.image) if ocr is None else ocr)]
        self.state = model.extended(model.icon, self.image, self.ocr, model.taus, **model.options)

    def locate(self, instruction) -> Hit | None:
        """Click point in screenshot pixels, or None when no target was found."""
        m = self.model
        first = m.predict(m.base, self.image, self.ocr, instruction)
        point, stage = (tuple(map(int, first["point"])), first.get("source", "ranker")) if first else ((-1, -1), "ranker")
        point, stage = self.state.revise(instruction, point, stage)
        if point[0] < 0:
            return None
        return Hit(x=int(point[0]), y=int(point[1]), instruction=instruction, confidence=None, stage=stage)


class SaccadeTwo(Saccade):
    uses_structure = False

    def __init__(self, folder, device=None, threads=None):
        if device not in (None, "cpu"):
            raise ValueError("Saccade-2 runs on the CPU only, use device='cpu' or leave it out")
        from .base.predict import load_model, predict
        from .system import icon_net
        from .system.direct import load as core
        from .system.extended import Extended
        from .system.icon_names import load as names
        from .system.more_concepts import ALL

        warnings.filterwarnings("ignore", message="Converting a tensor", module=__name__)
        self.dir = Path(folder)
        self.cfg = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))
        self.dev = torch.device("cpu")
        if threads:
            torch.set_num_threads(threads)
        w, o = self.cfg["weights"], dict(self.cfg["options"])
        icon_net.BUDGET = self.cfg["budget"]
        self.extended, self.predict, self.taus = Extended, predict, o.pop("taus")
        self.base, self.icon = load_model(self.dir / w["base"]), icon_net.load(self.dir / w["icon"])
        more = icon_net.load(self.dir / w["more"], ALL)
        first, *others = [core(self.dir / p) for p in w["cores"]]
        o["core"] = dict(o["core"], nets=(*first, more), others=others)
        self.options = dict(o, more=more, second=icon_net.load(self.dir / w["second"], ALL), match=names(self.dir / w["match"]))
        self.ocr = OCR(self.dir / self.cfg["ocr"], threads or 4)

    def screen(self, image, ocr=None) -> Screen:
        return Screen(self, image, ocr)

    def locate(self, image, instructions, structure=None):
        """Like Saccade.locate, but an entry is None when no target was found. structure is not used by Saccade-2."""
        screen = self.screen(image)
        if isinstance(instructions, str):
            return screen.locate(instructions)
        return [screen.locate(i) for i in instructions]
