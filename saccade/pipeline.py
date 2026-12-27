"""Saccade inference: screenshot + instruction(s) -> click point(s) in screenshot pixels.

    from saccade import Saccade
    model = Saccade.from_pretrained("saccade-1-6m")          # Hugging Face id or a local folder
    hit = model.locate("screenshot.png", "the 'Save' button")
    print(hit.x, hit.y)

Steps (identical to the published evaluation):
  1. fit the screenshot into the 1024x640 canvas (uniform scale, top-left)
  2. OCR at full resolution (PP-OCRv5, up to 512 lines)
  3. icon tokens: element detector + icon namer for boxes without text
  4. optional structure tokens: names that Windows UI Automation / the browser already knows
  5. grounding network on the canvas (+ the colour-inverted canvas) -> heatmap -> point
  6. zoom pass: a crop at up to 2x resolution around the first guess, fused with the full-view heatmap
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
from PIL import Image

from .icons import Detector, IconTokens, Namer, _autocast
from .model import CANVAS_H, CANVAS_W, STRIDE, build_model, logits_to_point
from .ocr import OCR
from .matching import configure_matcher, match_features
from .text import encode

OCR_LEN, Q_LEN, MAX_TOKENS = 32, 384, 512
H8, W8 = CANVAS_H // STRIDE, CANVAS_W // STRIDE
# absolute-position words: meaningless inside a zoomed crop
POS_WORDS = re.compile(r"(top|bottom|left|right|corner|upper|lower|edge|side|middle|centre|center)", re.I)


@dataclass
class Hit:
    x: float  # click point in screenshot pixels
    y: float
    instruction: str
    confidence: float | None  # softmax mass of the chosen heatmap cell (0..1), a rough guide, not calibrated. None for Saccade-2
    first_guess: tuple = field(default=(0.0, 0.0), repr=False)
    stage: str | None = None  # Saccade-2: part of the system that decided


def _load_state(path: Path) -> dict:
    from safetensors.torch import load_file

    return load_file(str(path))


class Saccade:
    uses_structure = True  # whether locate() makes use of UI Automation / DOM names

    def __init__(self, folder: str | Path, device: str | None = None, ocr_gpu: bool = False):
        self.dir = Path(folder)
        self.cfg = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net = build_model(self.cfg["preset"]).to(self.dev).eval()
        configure_matcher(self.net, self.cfg.get("matcher", "v1"))
        self.net.load_state_dict(_load_state(self.dir / "model.safetensors"))
        det = Detector().to(self.dev).eval()
        det.load_state_dict(_load_state(self.dir / "detector.safetensors"))
        namer = Namer().to(self.dev).eval()
        namer.load_state_dict(_load_state(self.dir / "namer.safetensors"))
        vocab = json.loads((self.dir / "namer_vocab.json").read_text(encoding="utf-8"))
        ic = self.cfg["icons"]
        self.icons = IconTokens(det, namer, vocab, self.dev, thresh=ic["detector_threshold"], keep_junk=ic["keep_junk"])
        self.ocr = OCR(self.dir / "ocr", gpu=ocr_gpu)

    @classmethod
    def from_pretrained(cls, name_or_path: str, **kw) -> "Saccade":
        p = Path(name_or_path)
        if not p.exists():
            from huggingface_hub import snapshot_download

            repo = name_or_path if "/" in name_or_path else f"{cls.HF_ORG}/{name_or_path}"
            p = Path(snapshot_download(repo))
        if cls is Saccade:
            config = json.loads((p / "config.json").read_text(encoding="utf-8"))
            if config.get("version") == 2:
                from .saccade2 import SaccadeTwo
                return SaccadeTwo(p, **kw)
            if config.get("ranker"):
                from .v2 import Saccade2
                return Saccade2(p, **kw)
        return cls(p, **kw)

    HF_ORG = "TimGasch"  # Hugging Face account that hosts the models

    # ------------------------------------------------------------------ public API
    def locate(self, image, instructions, structure: list | None = None) -> Hit | list[Hit]:
        """image: path / PIL image. instructions: str or list of str (one screenshot, many instructions are cheap).
        structure: optional UI Automation / DOM elements [{"name": ..., "box": (x1,y1,x2,y2) in screenshot px}, ...]
        (see saccade.uia.read_elements) - the "structure assist" that helps most on real screens."""
        single = isinstance(instructions, str)
        instrs = [instructions] if single else list(instructions)
        img = Image.open(image).convert("RGB") if not isinstance(image, Image.Image) else image.convert("RGB")
        hits = self._run(img, instrs, structure)
        return hits[0] if single else hits

    # ------------------------------------------------------------------ internals
    def _extract(self, img: Image.Image):
        w, h = img.size
        s = min(CANVAS_W / w, CANVAS_H / h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
        canvas[:nh, :nw] = np.asarray(img.resize((nw, nh), Image.BILINEAR))
        ocr = [([b[0] * s, b[1] * s, b[2] * s, b[3] * s], t, p) for b, t, p in self.ocr(img)]
        icons = self.icons(canvas, img, s, ocr)
        return canvas, s, ocr, icons

    def _prepare(self, img: Image.Image, structure):
        canvas, s, ocr, icons = self._extract(img)
        mode = "structure" if structure else "vision"
        if structure:
            icons = _structure_tokens(structure, s, img.size) + icons
        sel = self.cfg["icons"][mode]
        min_conf, max_icons = (0.02, sel["topk"]) if sel["topk"] > 0 else (sel["min_conf"], sel["max_tokens"])
        icons = sorted([t for t in icons if t[2] >= min_conf], key=lambda t: -t[2])[:max_icons]
        tokens = ocr[: MAX_TOKENS - len(icons)] + icons
        return canvas, s, tokens

    def _run(self, img: Image.Image, instrs: list[str], structure) -> list[Hit]:
        return self._ground(img, instrs, *self._prepare(img, structure))

    def _zoom_weight(self, query):
        return self.cfg["zoom_weight_positional"] if POS_WORDS.search(query) else self.cfg["zoom_weight"]

    def _ground(self, img, instrs, canvas, s, tokens, *, select=None):
        texts = [t for _, t, _ in tokens]
        ids, box, valid = _token_arrays(tokens)
        qm = match_features(instrs, texts, MAX_TOKENS, self.cfg.get("matcher", "v1"))
        d = self.dev
        args = [torch.from_numpy(ids)[None].to(d), torch.from_numpy(box)[None].to(d), torch.from_numpy(valid)[None].to(d),
                torch.from_numpy(np.stack([encode(q, Q_LEN) for q in instrs])).to(d),
                torch.zeros(len(instrs), dtype=torch.long, device=d), torch.from_numpy(qm).to(d)]
        lp, le = self._forward(torch.from_numpy(canvas).permute(2, 0, 1)[None].to(d), args)
        full = (lp + self.cfg["beta"] * le).view(-1, H8, W8)
        observer = getattr(self, "_observe_full", None)
        if observer is not None:
            observer(full, s)
        pts = logits_to_point(full).cpu().numpy()
        chosen = pts if select is None else select(full, pts)
        probs = torch.softmax(full.flatten(1).float(), 1).max(1).values.cpu().numpy()
        zoomable = min(1.0, 2 * s) > 1.15 * s
        hits = []
        for j, q in enumerate(instrs):
            p = chosen[j].tolist()
            w = self._zoom_weight(q)
            p2 = p
            if zoomable and w is not None:
                p2 = self._zoom(img, s, tokens, q, p, full[j], w)
            hits.append(Hit(x=p2[0] / s, y=p2[1] / s, instruction=q, confidence=float(probs[j]),
                            first_guess=(float(pts[j, 0]) / s, float(pts[j, 1]) / s)))
        return hits

    def _forward(self, img, args):
        lps, lels = [], []
        with torch.no_grad(), _autocast(self.dev):
            for im in ([img, 255 - img] if self.cfg["tta"] else [img]):  # + colour-inverted view (dark mode)
                lo, el = self.net(im, *args)
                lps.append(torch.log_softmax(lo.float().flatten(1), 1))
                lels.append(Fn.logsigmoid(el.float()).flatten(1))
        return torch.logsumexp(torch.stack(lps), 0), torch.stack(lels).mean(0)

    def _zoom(self, img, s, tokens, instr, pt, full_j, w, check=False):
        w0, h0 = img.size
        s2 = min(1.0, 2 * s)
        cw, ch = round(CANVAS_W / s2), round(CANVAS_H / s2)
        cx, cy = pt[0] / s, pt[1] / s
        x0 = int(min(max(cx - cw / 2, 0), max(0, w0 - cw)))
        y0 = int(min(max(cy - ch / 2, 0), max(0, h0 - ch)))
        crop = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((CANVAS_W, CANVAS_H), Image.BILINEAR)
        fx, fy = CANVAS_W / cw, CANVAS_H / ch
        ctoks = []
        for b, t, p in tokens:
            nb = [(b[0] / s - x0) * fx, (b[1] / s - y0) * fy, (b[2] / s - x0) * fx, (b[3] / s - y0) * fy]
            if 0 <= (nb[0] + nb[2]) / 2 < CANVAS_W and 0 <= (nb[1] + nb[3]) / 2 < CANVAS_H and len(ctoks) < MAX_TOKENS:
                ctoks.append((nb, t, p))
        ids, box, valid = _token_arrays(ctoks)
        texts = [t for _, t, _ in ctoks]
        qm = match_features([instr], texts, MAX_TOKENS, self.cfg.get("matcher", "v1"))
        d = self.dev
        args = [torch.from_numpy(ids)[None].to(d), torch.from_numpy(box)[None].to(d), torch.from_numpy(valid)[None].to(d),
                torch.from_numpy(encode(instr, Q_LEN))[None].to(d), torch.zeros(1, dtype=torch.long, device=d),
                torch.from_numpy(qm).to(d)]
        clp, cle = self._forward(torch.from_numpy(np.asarray(crop).copy()).permute(2, 0, 1)[None].to(d), args)
        fl = torch.log_softmax(full_j.flatten().float(), 0).view(H8, W8).cpu().numpy()
        xs = ((np.arange(W8) + 0.5) * STRIDE / fx + x0) * s  # crop cell centre -> full canvas px
        ys = ((np.arange(H8) + 0.5) * STRIDE / fy + y0) * s
        xi = np.clip((xs / STRIDE).astype(int), 0, W8 - 1)
        yi = np.clip((ys / STRIDE).astype(int), 0, H8 - 1)
        fr = fl[np.ix_(yi, xi)]
        cp = logits_to_point(torch.from_numpy(clp.view(H8, W8).cpu().numpy() + w * fr)[None])[0].numpy()
        p2 = [float((cp[0] / fx + x0) * s), float((cp[1] / fy + y0) * s)]
        if check:
            from .ranking import zoom_check
            return p2, zoom_check(clp.cpu(), cle.cpu(), cp, pt, p2, CANVAS_W, STRIDE, W8, H8)
        return p2


def _token_arrays(tokens):
    ids = np.zeros((MAX_TOKENS, OCR_LEN), dtype=np.int16)
    ids[:, 0] = 1  # CLS in empty slots too: a fully padded row gives NaN in CPU attention (masked out anyway)
    box = np.zeros((MAX_TOKENS, 4), dtype=np.float32)
    valid = np.zeros(MAX_TOKENS, dtype=bool)
    for k, (b, t, _) in enumerate(tokens[:MAX_TOKENS]):
        ids[k] = encode(t, OCR_LEN)
        box[k] = [b[0] / CANVAS_W, b[1] / CANVAS_H, b[2] / CANVAS_W, b[3] / CANVAS_H]
        valid[k] = True
    return ids, np.clip(box, 0, 1), valid


def _structure_tokens(elems: list, s: float, size) -> list:
    """UI Automation / DOM elements in screenshot px -> tokens (same rules as saccade.uia.to_tokens)."""
    from .uia import to_tokens

    return to_tokens(elems, scale=s, size=size)
