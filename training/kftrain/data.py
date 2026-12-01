"""Dataset over the preprocessed memmap (see scripts/prep_m0.py)."""

from __future__ import annotations

import os
import pickle
import random
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .model import CANVAS_H, CANVAS_W, STRIDE
from .text import N_MATCH, InstructionMatcher, encode, normalize, trigrams


def render(boxes, idx, w):  # lazy import: memory.py needs scikit-learn only for building the index
    from .memory import render as _render

    return _render(boxes, idx, w)


def render_boxes(b, w):
    from .memory import render_boxes as _rb

    return _rb(b, w)

# absolute-position words: wrong inside a zoomed crop, so such instructions are skipped there
POS_WORDS = re.compile(r"(top|bottom|left|right|corner|upper|lower|edge|side|middle|centre|center)", re.I)


def png_path(m, data_root: Path) -> Path:
    if m.get("png"):
        return data_root / m["png"]
    return data_root / "raw/groundcua/images" / re.sub(r'[<>:"/\|?*]', "_", m["platform"]) / f"{m['id']}.png"


OCR_LEN = 32
Q_LEN = int(__import__("os").environ.get("KF_QLEN", 384))  # 128 for checkpoints trained before M2
MAX_OCR = int(os.environ.get("FOVEA_MAX_OCR", "128"))  # inference may raise it: dense 1440p screens have >128 lines
H8, W8 = CANVAS_H // STRIDE, CANVAS_W // STRIDE


class LazyMetas:
    """Per-image metadata stored as one JSON blob per image (meta_blob.bin + meta_off.npy).
    DataLoader workers keep only the offsets; an image's metadata is decoded on access.
    (A pickled list of 2.5M query dicts would be copied into every worker on Windows.)"""

    def __init__(self, data_dir: Path):
        self.dir = Path(data_dir)
        self.off = np.load(self.dir / "meta_off.npy")
        with open(self.dir / "meta_index.pkl", "rb") as f:
            self.light = pickle.load(f)  # small per-image dicts: id, platform, split, n_queries
        self._blob = None

    def __len__(self):
        return len(self.off) - 1

    def __getitem__(self, i):
        if self._blob is None:
            self._blob = np.load(self.dir / "meta_blob.npy", mmap_mode="r")
        import json

        return json.loads(bytes(self._blob[self.off[i]: self.off[i + 1]]).decode("utf-8"))

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_blob"] = None
        return d


class WithIcons:
    """Adds icon tokens (scripts/name_icons.py: detector box + predicted icon name) to each image's OCR list,
    so instruction text can match icon names like it matches OCR text."""

    def __init__(self, metas, path, min_conf: float = 0.2, max_icons: int = 40, topk: int = 0):
        self.metas, self.path, self.min_conf, self.max_icons = metas, str(path), min_conf, max_icons
        if topk > 0:  # rank-based: the k most confident names per image (floor 0.02), same count in train and test
            self.min_conf, self.max_icons = 0.02, topk
        self.light = getattr(metas, "light", None)
        self._tok = None

    def _tokens(self):
        if self._tok is None:
            with open(self.path, "rb") as f:
                self._tok = pickle.load(f)
        return self._tok

    def __len__(self):
        return len(self.metas)

    def __getitem__(self, i):
        m = self.metas[i]
        icons = [(b, n, c) for b, n, c in self._tokens().get(m["id"], []) if c >= self.min_conf]
        icons = sorted(icons, key=lambda t: -t[2])[: self.max_icons]
        return dict(m, ocr=list(m["ocr"])[: MAX_OCR - len(icons)] + icons, n_icons=len(icons))

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_tok"] = None
        return d


def load_meta(data_dir: str | Path, lazy: bool = False):
    d = Path(data_dir)
    if (d / "meta_off.npy").exists():
        lm = LazyMetas(d)
        return lm if lazy else list(lm)
    with open(d / "meta.pkl", "rb") as f:
        return pickle.load(f)


class M0Dataset(Dataset):
    def __init__(self, data_dir: str | Path, splits: tuple[str, ...], train: bool, q_per_img: int = 16,
                 ocr_drop: float = 0.2, invert_p: float = 0.2, holdout: str = "none", label_q: int = 0,
                 prior_path: str | Path | None = None, icon_path: str | Path | None = None, icon_conf: float = 0.2,
                 icon_topk: int = 0):
        """holdout: "exclude" drops, "only" keeps the ~2.5% validation slice of the images (chosen by id hash)."""
        self.data_dir = Path(data_dir)
        self.metas = load_meta(self.data_dir, lazy=True)
        if icon_path:
            self.metas = WithIcons(self.metas, icon_path, icon_conf, topk=icon_topk)
        light = self.metas.light if getattr(self.metas, "light", None) is not None else             [{"id": m["id"], "split": m["split"], "n_queries": len(m["queries"])} for m in self.metas]

        def is_val(m):
            return int(m["id"][:8], 16) % 40 == 0

        keep = {"none": lambda m: True, "exclude": lambda m: not is_val(m), "only": is_val}[holdout]
        self.index = [i for i, m in enumerate(light) if m["split"] in splits and m["n_queries"] and keep(m)]
        self.train = train
        self.q_per_img = q_per_img
        self.label_q = label_q
        self.prior_path = prior_path  # app-memory neighbour lists (scripts/precompute_prior.py)
        self._prior = None
        self.ocr_drop = ocr_drop
        self.invert_p = invert_p
        self._images = None  # opened lazily per worker
        cy = (np.arange(H8) + 0.5) * STRIDE
        cx = (np.arange(W8) + 0.5) * STRIDE
        self.cy, self.cx = cy[:, None], cx[None, :]

    @property
    def images(self):
        if self._images is None:
            self._images = np.load(self.data_dir / "images_u8.npy", mmap_mode="r")
        return self._images

    def read_image(self, idx: int) -> np.ndarray:
        """One canvas via a plain file read. Memmap reads of the 93 GB file pile up in each worker's working
        set (counted as used RAM on Windows); file reads land in the shared standby cache instead."""
        mm = self.images
        if getattr(self, "_fh", None) is None:
            self._fh = open(self.data_dir / "images_u8.npy", "rb", buffering=0)
        n = int(np.prod(mm.shape[1:]))
        buf = np.empty(mm.shape[1:], dtype=np.uint8)
        self._fh.seek(mm.offset + idx * n)
        self._fh.readinto(memoryview(buf).cast("B"))
        return buf

    def __len__(self):
        return len(self.index)

    def _ocr_arrays(self, ocr):
        ids = np.zeros((MAX_OCR, OCR_LEN), dtype=np.int16)
        box = np.zeros((MAX_OCR, 4), dtype=np.float32)
        valid = np.zeros(MAX_OCR, dtype=bool)
        items = ocr
        if self.train and self.ocr_drop > 0:
            items = [o for o in ocr if random.random() > self.ocr_drop]
        items = items[:MAX_OCR]
        for k, (b, t, _) in enumerate(items):
            ids[k] = encode(t, OCR_LEN)
            box[k] = [b[0] / CANVAS_W, b[1] / CANVAS_H, b[2] / CANVAS_W, b[3] / CANVAS_H]
            valid[k] = True
        return ids, np.clip(box, 0, 1), valid, [t for _, t, _ in items]

    @staticmethod
    def _match(qs, texts):
        """(Q, MAX_OCR, N_MATCH) string-similarity features between each instruction and each kept OCR box."""
        norm = [normalize(t) for t in texts]
        tri = [trigrams(t) if t else set() for t in norm]
        out = np.zeros((len(qs), MAX_OCR, N_MATCH), dtype=np.float32)
        for i, q in enumerate(qs):
            if texts:
                out[i, : len(texts)] = InstructionMatcher(q["instr"]).features(norm, tri)
        return out

    def _elem_target(self, elems):
        t = np.zeros((H8, W8), dtype=np.float32)
        for x1, y1, x2, y2 in elems:
            t[(self.cy >= y1) & (self.cy <= y2) & (self.cx >= x1) & (self.cx <= x2)] = 1.0
        return t

    def _icon_bank(self):
        if getattr(self, "_bank", None) is None:
            from .synth import IconBank

            self._bank = IconBank(self.data_dir.parent / "icons")
        return self._bank

    def _zoom_view(self, m):
        """Training view at up to 2x the canvas scale: a crop of the original PNG around a random target.
        Small icons are ~8 px on the full-screen canvas (scale ~0.53 for 1920x1080); the zoom pass at
        inference (eval_m1.py --zoom) looks at such crops."""
        from PIL import Image

        s = m["scale"]
        w0, h0 = m["orig_wh"]
        s2 = random.uniform(s, max(s, min(1.0, 2 * s)))
        if s2 < 1.15 * s:
            return None
        cands = [q for q in m["queries"] if not POS_WORDS.search(q["instr"])]
        if not cands:
            return None
        cw, ch = round(CANVAS_W / s2), round(CANVAS_H / s2)
        a = random.choice(cands)["bbox"]
        ax, ay = (a[0] + a[2]) / 2 / s, (a[1] + a[3]) / 2 / s
        x0 = int(min(max(ax - random.uniform(0.15, 0.85) * cw, 0), max(0, w0 - cw)))
        y0 = int(min(max(ay - random.uniform(0.15, 0.85) * ch, 0), max(0, h0 - ch)))
        try:
            im = Image.open(png_path(m, self.data_dir.parent)).convert("RGB")
        except OSError:
            return None
        im = im.crop((x0, y0, x0 + cw, y0 + ch)).resize((CANVAS_W, CANVAS_H), Image.BILINEAR)
        fx, fy = CANVAS_W / cw, CANVAS_H / ch

        def tr(b):  # canvas box of the full view -> canvas box of the crop, None if centre outside
            nb = [(b[0] / s - x0) * fx, (b[1] / s - y0) * fy, (b[2] / s - x0) * fx, (b[3] / s - y0) * fy]
            cx, cy = (nb[0] + nb[2]) / 2, (nb[1] + nb[3]) / 2
            if not (0 <= cx < CANVAS_W and 0 <= cy < CANVAS_H):
                return None
            return [max(nb[0], 0.0), max(nb[1], 0.0), min(nb[2], CANVAS_W - 1.0), min(nb[3], CANVAS_H - 1.0)]

        v = dict(m)
        v["queries"] = [dict(q, bbox=b) for q in cands if (b := tr(q["bbox"])) is not None]
        if not v["queries"]:
            return None
        v["ocr"] = [(b, t, p) for b0, t, p in m["ocr"] if (b := tr(b0)) is not None]
        v["elems"] = [b for b0 in m["elems"] if (b := tr(b0)) is not None]
        v["elem_labels"] = [(b, t) for b0, t in (m.get("elem_labels") or []) if (b := tr(b0)) is not None
                            and not POS_WORDS.search(t)]
        v["_zoom"] = True
        return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1), v

    def __getitem__(self, i):
        idx = self.index[i]
        m = self.metas[idx]
        zv = None
        if self.train and getattr(self, "zoom_p", 0.0) > 0 and random.random() < self.zoom_p:
            zv = self._zoom_view(m)
        if zv is not None:
            img, m = zv
        else:
            img = torch.from_numpy(self.read_image(idx)).permute(2, 0, 1)
        syn = []  # synthetic icon queries (kftrain/synth.py), never on zoomed crops
        if self.train and zv is None and getattr(self, "synth_p", 0.0) > 0 and random.random() < self.synth_p:
            bank = self._icon_bank()
            if bank:
                from .synth import paste_icons

                arr = img.permute(1, 2, 0).numpy().copy()
                syn, sboxes = paste_icons(arr, m, bank)
                if syn:
                    img = torch.from_numpy(arr).permute(2, 0, 1)

                    def hidden(b):
                        return any(not (b[2] < t[0] or b[0] > t[2] or b[3] < t[1] or b[1] > t[3]) for t in sboxes)

                    m = dict(m, ocr=[o for o in m["ocr"] if not hidden(o[0])], elems=list(m["elems"]) + sboxes)
                    syn = random.sample(syn, min(len(syn), getattr(self, "synth_q", 6)))
        if self.train and random.random() < self.invert_p:  # cheap dark-mode / theme augmentation
            img = 255 - img
        ocr_ids, ocr_box, ocr_valid, ocr_texts = self._ocr_arrays(m["ocr"])
        all_q = m["queries"]
        sel = list(range(len(all_q)))  # indices of instruction queries used (for the app-memory prior)
        n_lab = 0
        if self.train:
            labels = m.get("elem_labels") or []
            n_lab = min(getattr(self, "label_q", 0), len(labels))
            n_ins = self.q_per_img - n_lab - len(syn)
            hw = getattr(self, "hard_w", 0.0)
            if hw > 0 and len(all_q) > n_ins:  # oversample icon / functional / small-target instructions
                sc = m.get("scale", 1.0)
                w = np.array([(1 + hw * (q.get("kind") in ("icon", "functional")))
                              * (1 + hw * ((q["bbox"][2] - q["bbox"][0]) * (q["bbox"][3] - q["bbox"][1]) < 1024 * sc * sc))
                              for q in all_q], dtype=np.float64)
                sel = np.random.choice(len(all_q), n_ins, replace=False, p=w / w.sum()).tolist()
            else:
                sel = [random.randrange(len(all_q)) for _ in range(n_ins)] if len(all_q) < n_ins else random.sample(sel, n_ins)
        qs = [all_q[j] for j in sel]
        if n_lab:
            lw = getattr(self, "lure_w", 0.0)
            if lw > 0:  # anti-lure: prefer labels whose words also occur in ANOTHER text on the screen
                w = 1.0 + lw * np.array(lure_flags(labels, m["ocr"]), dtype=np.float64)
                pick = np.random.choice(len(labels), n_lab, replace=False, p=w / w.sum())
                qs = qs + [label_query(*labels[j]) for j in pick]
            else:
                qs = qs + [label_query(b, t) for b, t in random.sample(labels, n_lab)]
        pp = getattr(self, "para_p", 0.0)
        if self.train and pp > 0:  # embed short literal instructions in a sentence ("keyword in a sentence")
            qs = [paraphrase(q) if random.random() < pp else q for q in qs]
        qs = qs + syn
        prior = None
        if getattr(self, "prior_path", None) and m.get("_zoom"):  # crop: no memory prior
            prior = np.zeros((len(qs), H8, W8), dtype=np.float32)
        elif getattr(self, "prior_path", None):
            if self.prior.get("format") == "memmap":  # precompute_prior.py --memmap
                st = self.prior["start"][m["id"]]
                pidx = self.prior["boxes"][st: st + len(all_q)]
                pw = self.prior["w"][st: st + len(all_q)]
            else:
                pidx, pw = self.prior["topk"][m["id"]]
            boxes_fmt = self.prior.get("format") in ("boxes", "memmap")  # aligned per-query neighbour boxes (Q,K,4)
            k = pidx.shape[1]
            nb = np.zeros((len(qs), k, 4), dtype=np.float32) if boxes_fmt else np.zeros((len(qs), k), dtype=np.int32)
            w_q = np.zeros((len(qs), k), dtype=np.float32)
            nb[: len(sel)], w_q[: len(sel)] = pidx[sel], pw[sel]  # label queries get no prior
            # prior dropout: behave like an unknown app sometimes, so the model keeps working without
            # memory (held-out apps). Without it, text instructions on unseen apps dropped 86% -> 79%.
            if self.train and random.random() < getattr(self, "prior_drop", 0.3):
                w_q[:] = 0
            prior = render_boxes(nb, w_q) if boxes_fmt else render(self.prior["boxes"], nb, w_q)
        q_ids = np.stack([encode(q["instr"], Q_LEN) for q in qs])
        q_box = np.array([q["bbox"] for q in qs], dtype=np.float32)
        out = {
            "img": img,
            "ocr_ids": torch.from_numpy(ocr_ids),
            "ocr_box": torch.from_numpy(ocr_box),
            "ocr_valid": torch.from_numpy(ocr_valid),
            "elem": torch.from_numpy(self._elem_target(m["elems"])),
            # element map is only a full label when the per-image element JSON was downloaded
            "elem_w": torch.tensor(1.0 if m.get("elems_full", True) else 0.0),
            "q_ids": torch.from_numpy(q_ids),
            "q_box": torch.from_numpy(q_box),
            "q_match": torch.from_numpy(self._match(qs, ocr_texts)),
            "meta_idx": idx,
        }
        if prior is not None:
            out["q_prior"] = torch.from_numpy(prior.astype(np.float16))
        return out

    @property
    def prior(self):
        if getattr(self, "_prior", None) is None:
            with open(self.prior_path, "rb") as f:
                self._prior = pickle.load(f)
            if self._prior.get("format") == "memmap":
                base = Path(self.prior_path).parent
                self._prior["boxes"] = np.load(base / self._prior["boxes_file"], mmap_mode="r")
                self._prior["w"] = np.load(base / self._prior["w_file"], mmap_mode="r")
        return self._prior

    def __getstate__(self):  # workers re-open memmaps / prior lazily
        d = dict(self.__dict__)
        d["_images"] = None
        d["_prior"] = None
        d["_fh"] = None
        d["_bank"] = None
        return d


_WORD = re.compile(r"[^\W_]{3,}")


def lure_flags(labels, ocr) -> list:
    """Per label: True if another, different text on the same screen shares a word (>= 3 chars) with it, e.g. 'Save'
    vs 'Save as', 'Settings' vs 'Display settings': the cases where Fovea clicks the wrong element (failure analysis)."""
    norms = [normalize(t) for _, t in labels]
    owners = {}  # word -> distinct normalized texts containing it
    for n in set(norms) | {normalize(o[1]) for o in ocr}:
        for w in set(_WORD.findall(n)):
            owners.setdefault(w, set()).add(n)
    return [any(len(owners.get(w, ())) > 1 for w in set(_WORD.findall(n))) for n in norms]


_LABEL_TEMPLATES = ["{t}", "{t}", "click '{t}'", "click on {t}", "select the {t} element", "go to '{t}'"]


def label_query(box, text: str) -> dict:
    """Short instruction built from an annotated element label (GroundCUA element JSON, train images only)."""
    return {"instr": random.choice(_LABEL_TEMPLATES).format(t=text[:60]), "bbox": box, "kind": "label", "text": text}


# Generic sentence frames for literal element-text instructions. Written from everyday agent phrasing, deliberately
# NOT from benchmark instructions (owner rule: no benchmark-shaped tricks). The role word is random and often absent,
# so the model learns to find the element text inside a sentence rather than to trust the role word.
_PARA_VERBS = ["click", "click on", "press", "tap", "select", "choose", "hit", "open", "activate", "pick", "use"]
_PARA_ROLES = ["", "", "", "button", "option", "item", "entry", "link", "tab", "menu item", "field", "control"]
_PARA_FRAMES = [
    "{v} {t}", "{v} the {t} {r}", "{v} '{t}'", "please {v} {t}", "now {v} the {t} {r}", "{v} the {r} called {t}",
    "{v} the {r} that says {t}", "find {t} and {v} it", "i want to {v} {t}", "can you {v} the {t} {r}",
    "go ahead and {v} {t}", "{v} on the {t} {r} to continue", "next, {v} {t}", "{t} - {v} it", "{v} the \"{t}\" {r}",
    "locate the {t} {r} and {v} it", "{v} the {t} {r} in this window", "where is {t}? {v} it",
]
_CLICK_PREFIX = re.compile(r"^(click( on)?|tap|press|select)\s+", re.I)


def paraphrase(q: dict) -> dict:
    """Wrap a short literal instruction (OS-Atlas win/web, element labels) in a varied sentence; others unchanged."""
    if q.get("kind") not in ("win", "web", "label"):
        return q
    t = (q.get("text") or _CLICK_PREFIX.sub("", q["instr"])).strip()
    if not t or len(t) > 40 or len(t.split()) > 6:  # long texts are already sentence-like
        return q
    s = random.choice(_PARA_FRAMES).format(v=random.choice(_PARA_VERBS), t=t, r=random.choice(_PARA_ROLES))
    return dict(q, instr=" ".join(s.split()))


def collate(batch):
    out = {k: torch.stack([b[k] for b in batch]) for k in ("img", "ocr_ids", "ocr_box", "ocr_valid", "elem", "elem_w")}
    for k in ("q_ids", "q_box", "q_match"):
        out[k] = torch.cat([b[k] for b in batch])
    if any("q_prior" in b for b in batch):  # mixed datasets: sets without an app-memory prior get zeros
        out["q_prior"] = torch.cat([b["q_prior"] if "q_prior" in b else torch.zeros((len(b["q_ids"]), H8, W8), dtype=torch.float16)
                                    for b in batch])
    n_tok = int((out["q_ids"] != 0).sum(1).max())  # trim padding: most instructions are far below Q_LEN
    out["q_ids"] = out["q_ids"][:, : max(n_tok, 2)]
    out["img_index"] = torch.cat([torch.full((len(b["q_ids"]),), j, dtype=torch.long) for j, b in enumerate(batch)])
    out["meta_idx"] = [b["meta_idx"] for b in batch]
    return out


def click_target(q_box: torch.Tensor) -> torch.Tensor:
    """Soft target over the stride-8 grid: Gaussian centred in the box, zero outside. (Q,H8,W8)"""
    dev = q_box.device
    cy = ((torch.arange(H8, device=dev) + 0.5) * STRIDE).view(1, H8, 1)
    cx = ((torch.arange(W8, device=dev) + 0.5) * STRIDE).view(1, 1, W8)
    x1, y1, x2, y2 = (q_box[:, i].view(-1, 1, 1) for i in range(4))
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    sx = ((x2 - x1) / 4).clamp(min=STRIDE / 2)
    sy = ((y2 - y1) / 4).clamp(min=STRIDE / 2)
    g = torch.exp(-((cx - mx) ** 2 / (2 * sx**2) + (cy - my) ** 2 / (2 * sy**2)))
    inside = ((cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2)).float()
    t = g * inside
    empty = t.flatten(1).sum(1) == 0  # box smaller than a cell: fall back to the Gaussian alone
    t[empty] = g[empty]
    return t / t.flatten(1).sum(1).clamp(min=1e-8).view(-1, 1, 1)
