"""Preprocess the M0 subset into a memmap + metadata file.

For each screenshot:
  * letterbox-resize into a 1024x640 canvas (top-left aligned) -> images_u8.npy (N,640,1024,3)
  * run PP-OCRv5 (RapidOCR, Apache-2.0) on the original-resolution image, keep up to K boxes
  * scale element boxes (all annotated UI elements) and query boxes into canvas coords
Writes data/m0/images_u8.npy and data/m0/meta.pkl.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kftrain.model import CANVAS_H, CANVAS_W  # noqa: E402

MAX_OCR = 128
# Official PaddlePaddle PP-OCRv5 mobile ONNX models (Apache-2.0) from Hugging Face:
#   PaddlePaddle/PP-OCRv5_mobile_det_onnx, PaddlePaddle/PP-OCRv5_mobile_rec_onnx
OCR_DIR = Path("data/models/ppocrv5")
_ocr = None


def ensure_rec_keys() -> Path:
    """RapidOCR wants the recognizer's character list as a text file; it ships inside inference.yml."""
    keys = OCR_DIR / "rec_keys.txt"
    if not keys.exists():
        import yaml

        cfg = yaml.safe_load((OCR_DIR / "rec_inference.yml").read_text(encoding="utf-8"))
        chars = cfg["PostProcess"]["character_dict"]
        keys.write_text("\n".join(chars) + "\n", encoding="utf-8")
    return keys


def _init_ocr():
    global _ocr
    from rapidocr import ModelType, OCRVersion, RapidOCR

    _ocr = RapidOCR(
        params={
            "Global.log_level": "error",
            "Global.use_cls": False,
            "Det.ocr_version": OCRVersion.PPOCRV5,
            "Det.model_type": ModelType.MOBILE,
            "Det.model_path": str(OCR_DIR / "det_inference.onnx"),
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
            "Rec.model_path": str(OCR_DIR / "rec_inference.onnx"),
            "Rec.rec_keys_path": str(ensure_rec_keys()),
            "EngineConfig.onnxruntime.intra_op_num_threads": 2,
        }
    )


def run_ocr(img: Image.Image):
    res = _ocr(np.asarray(img))
    if res is None or res.boxes is None or len(res.boxes) == 0:
        return []
    out = []
    for quad, txt, score in zip(res.boxes, res.txts, res.scores):
        q = np.asarray(quad, dtype=np.float32)
        out.append(((float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())), txt, float(score)))
    out.sort(key=lambda t: -t[2])
    return out[:MAX_OCR]


def process(args):
    idx, row, root = args
    img = Image.open(root / row["png"]).convert("RGB")
    w, h = img.size
    s = min(CANVAS_W / w, CANVAS_H / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    canvas[:nh, :nw] = np.asarray(img.resize((nw, nh), Image.BILINEAR))

    def sc(b):
        return [b[0] * s, b[1] * s, b[2] * s, b[3] * s]

    ocr = [(sc(b), t, p) for b, t, p in run_ocr(img)]
    elems = []
    ann_path = root / row["ann"]
    if ann_path.exists():
        for e in json.loads(ann_path.read_text(encoding="utf-8")):
            if e.get("bbox"):
                elems.append(sc(e["bbox"]))
    queries = [{"instr": q["instr"], "bbox": sc(q["bbox"]), "kind": q["kind"], "text": q["text"]} for q in row["queries"]]
    meta = {
        "id": row["id"], "platform": row["platform"], "split": row["split"],
        "orig_wh": (w, h), "scale": s, "valid_wh": (nw, nh),
        "ocr": ocr, "elems": elems, "queries": queries,
    }
    return idx, canvas, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/m0")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2 - 1))
    ap.add_argument("--limit", type=int, default=0, help="only first N images (debug)")
    a = ap.parse_args()

    data = Path(a.data)
    rows = [json.loads(l) for l in open(data / "manifest.jsonl", encoding="utf-8")]
    if a.limit:
        rows = rows[: a.limit]
    n = len(rows)
    images = np.lib.format.open_memmap(data / "images_u8.npy", mode="w+", dtype=np.uint8, shape=(n, CANVAS_H, CANVAS_W, 3))
    metas = [None] * n
    jobs = [(i, r, data.parent) for i, r in enumerate(rows)]
    with Pool(a.workers, initializer=_init_ocr) as pool:
        for k, (i, canvas, meta) in enumerate(pool.imap_unordered(process, jobs, chunksize=4), 1):
            images[i] = canvas
            metas[i] = meta
            if k % 200 == 0 or k == n:
                print(f"{k}/{n} images", flush=True)
    images.flush()
    with open(data / "meta.pkl", "wb") as f:
        pickle.dump(metas, f)
    nocr = np.mean([len(m["ocr"]) for m in metas])
    nq = sum(len(m["queries"]) for m in metas)
    print(f"done: {n} images, {nq} queries, avg {nocr:.1f} OCR boxes/image")


if __name__ == "__main__":
    main()
