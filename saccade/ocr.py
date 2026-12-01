"""Text detection + recognition with PP-OCRv5 mobile (PaddlePaddle, Apache-2.0) through RapidOCR / ONNX Runtime.

Runs at FULL resolution (RapidOCR would shrink images to 2000 px) and keeps up to 512 lines: on dense 1440p
screens the old 128-line cap dropped exactly the targets people asked for."""

from __future__ import annotations

from pathlib import Path

import numpy as np

MAX_LINES = 512


class OCR:
    def __init__(self, model_dir: str | Path, max_side: int = 4000, threads: int = 4, gpu: bool = False):
        from rapidocr import ModelType, OCRVersion, RapidOCR

        d = Path(model_dir)
        params = {
            "Global.log_level": "error",
            "Global.use_cls": False,
            "Global.max_side_len": max_side,
            "Det.ocr_version": OCRVersion.PPOCRV5,
            "Det.model_type": ModelType.MOBILE,
            "Det.model_path": str(d / "det_inference.onnx"),
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
            "Rec.model_path": str(d / "rec_inference.onnx"),
            "Rec.rec_keys_path": str(d / "rec_keys.txt"),
            "EngineConfig.onnxruntime.intra_op_num_threads": threads,
        }
        if gpu:
            params["EngineConfig.onnxruntime.use_dml"] = True  # DirectML (Windows, any GPU)
        self.engine = RapidOCR(params=params)

    def __call__(self, image) -> list:
        """PIL image -> [([x1,y1,x2,y2] original px, text, score), ...], most confident first, at most 512."""
        res = self.engine(np.asarray(image.convert("RGB")))
        out = []
        if res is not None and res.boxes is not None:
            for quad, txt, score in zip(res.boxes, res.txts, res.scores):
                q = np.asarray(quad, dtype=np.float32)
                out.append([[float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())],
                            txt, float(score)])
        out.sort(key=lambda t: -t[2])
        return out[:MAX_LINES]
