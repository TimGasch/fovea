"""Run PP-OCRv5 over all screenshots of a manifest and append results to a shared cache.

* Works while the download is still running: it rescans the planned manifest until the
  final manifest exists and every image in it is cached.
* Cache: data/ocr_cache.jsonl, one line per image: {"id", "ocr": [[x1,y1,x2,y2], text, score]...}
  in ORIGINAL pixel coordinates (independent of the training canvas size).
* --dml uses the GPU through ONNX Runtime DirectML (run from train/.venv-ocr).
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

MAX_OCR = int(os.environ.get("FOVEA_MAX_OCR", "512"))  # cache keeps up to 512 lines (dense 1440p screens have >128); training still truncates to 128
OCR_DIR = Path("data/models/ppocrv5")  # official PaddlePaddle PP-OCRv5 mobile ONNX (Apache-2.0)
_ocr = None


def ensure_rec_keys() -> Path:
    keys = OCR_DIR / "rec_keys.txt"
    if not keys.exists():
        import yaml

        cfg = yaml.safe_load((OCR_DIR / "rec_inference.yml").read_text(encoding="utf-8"))
        keys.write_text("\n".join(cfg["PostProcess"]["character_dict"]) + "\n", encoding="utf-8")
    return keys

_root = None


def _init(dml: bool, root: str):
    global _ocr, _root
    from rapidocr import ModelType, OCRVersion, RapidOCR

    _root = Path(root)
    params = {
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
        "Global.max_side_len": int(os.environ.get("FOVEA_OCR_MAXSIDE", "4000")),  # full resolution: RapidOCR default 2000 shrinks 1440p (dev set +4.5 pts)
    }
    if dml:
        params["EngineConfig.onnxruntime.use_dml"] = True
    _ocr = RapidOCR(params=params)


def _run(row):
    img = Image.open(_root / row["png"]).convert("RGB")
    res = _ocr(np.asarray(img))
    out = []
    if res is not None and res.boxes is not None:
        for quad, txt, score in zip(res.boxes, res.txts, res.scores):
            q = np.asarray(quad, dtype=np.float32)
            out.append([[float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())], txt, float(score)])
    out.sort(key=lambda t: -t[2])
    return {"id": row["id"], "ocr": out[:MAX_OCR]}


def load_cache(path: Path) -> dict:
    cache = {}
    if path.exists():
        for line in open(path, encoding="utf-8"):
            try:
                e = json.loads(line)
                cache[e["id"]] = e["ocr"]
            except json.JSONDecodeError:
                pass  # partial last line after an interruption
    return cache


def seed_from_meta(meta_pkl: Path, cache_path: Path, cache: dict) -> int:
    """Reuse OCR already computed by prep_m0 (canvas coords -> original coords)."""
    if not meta_pkl.exists():
        return 0
    metas = pickle.load(open(meta_pkl, "rb"))
    n = 0
    with open(cache_path, "a", encoding="utf-8") as f:
        for m in metas:
            if m["id"] in cache:
                continue
            s = m["scale"]
            ocr = [[[b[0] / s, b[1] / s, b[2] / s, b[3] / s], t, p] for b, t, p in m["ocr"]]
            cache[m["id"]] = ocr
            f.write(json.dumps({"id": m["id"], "ocr": ocr}, ensure_ascii=False) + "\n")
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/m1")
    ap.add_argument("--cache", default="data/ocr_cache.jsonl")
    ap.add_argument("--seed-meta", default="data/m0/meta.pkl")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dml", action="store_true")
    a = ap.parse_args()

    data, cache_path = Path(a.data), Path(a.cache)
    cache = load_cache(cache_path)
    print(f"cache: {len(cache)} images, seeded {seed_from_meta(Path(a.seed_meta), cache_path, cache)} from {a.seed_meta}", flush=True)

    with Pool(a.workers, initializer=_init, initargs=(a.dml, str(data.parent))) as pool, \
            open(cache_path, "a", encoding="utf-8") as f:
        t0, done = time.time(), 0
        while True:
            final = data / "manifest.jsonl"
            finished_download = final.exists()
            src = final if finished_download else data / "manifest_planned.jsonl"
            rows = [json.loads(l) for l in open(src, encoding="utf-8")]
            todo = [r for r in rows if r["id"] not in cache
                    and (data.parent / r["png"]).exists() and (data.parent / r["png"]).stat().st_size > 0]
            if not todo:
                if finished_download:
                    break
                time.sleep(30)
                continue
            for e in pool.imap_unordered(_run, todo, chunksize=2):
                cache[e["id"]] = e["ocr"]
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
                done += 1
                if done % 200 == 0:
                    f.flush()
                    print(f"{done} new | {done / (time.time() - t0):.2f} img/s | cached {len(cache)}/{len(rows)}", flush=True)
    print(f"done: {len(cache)} images cached", flush=True)


if __name__ == "__main__":
    main()
