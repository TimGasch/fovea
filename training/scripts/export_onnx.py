"""Export the model as two ONNX graphs for the (later Rust) engine and check them against PyTorch.

  image_encoder.onnx : img_u8, ocr_ids, ocr_box, ocr_valid -> feat, elem, mem, mem_pad
  query_head.onnx    : feat, mem, mem_pad, q_ids          -> logits
The image is encoded once per screenshot, the query head runs once per instruction.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kftrain.data import MAX_OCR, OCR_LEN, Q_LEN  # noqa: E402
from kftrain.model import CANVAS_H, CANVAS_W, build_model  # noqa: E402
from kftrain.text import N_MATCH  # noqa: E402


class ImageEncoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, img, ocr_ids, ocr_box, ocr_valid):
        e = self.m.encode_image(img, ocr_ids, ocr_box, ocr_valid)
        return e["feat"], e["elem"], e["mem"], e["mem_pad"], e["ocr_mask"]


class QueryHead(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, feat, mem, mem_pad, ocr_mask, q_ids, q_match):
        idx = torch.zeros(q_ids.shape[0], dtype=torch.long, device=q_ids.device)
        enc = {"feat": feat, "mem": mem, "mem_pad": mem_pad, "ocr_mask": ocr_mask}
        return self.m.ground(enc, q_ids, idx, q_match)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/m0b/best.pt")
    ap.add_argument("--out", default="runs/m0b/onnx")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(a.ckpt, map_location="cpu")
    m = build_model(ck.get("size", "s")).eval()
    m.load_state_dict(ck["model"])
    img = torch.randint(0, 255, (1, 3, CANVAS_H, CANVAS_W), dtype=torch.uint8)
    ocr_ids = torch.randint(3, 120, (1, MAX_OCR, OCR_LEN), dtype=torch.int64)
    ocr_box = torch.rand(1, MAX_OCR, 4).sort(-1).values
    ocr_valid = torch.rand(1, MAX_OCR) > 0.5
    q_ids = torch.randint(3, 120, (3, Q_LEN), dtype=torch.int64)
    q_match = torch.rand(3, MAX_OCR, N_MATCH)

    enc = ImageEncoder(m)
    head = QueryHead(m)
    torch.onnx.export(enc, (img, ocr_ids, ocr_box, ocr_valid), out / "image_encoder.onnx", dynamo=False, opset_version=17,
                      input_names=["img", "ocr_ids", "ocr_box", "ocr_valid"],
                      output_names=["feat", "elem", "mem", "mem_pad", "ocr_mask"])
    with torch.no_grad():
        feat, elem, mem, mem_pad, ocr_mask = enc(img, ocr_ids, ocr_box, ocr_valid)
        ref = head(feat, mem, mem_pad, ocr_mask, q_ids, q_match)
    torch.onnx.export(head, (feat, mem, mem_pad, ocr_mask, q_ids, q_match), out / "query_head.onnx", dynamo=False,
                      opset_version=17, input_names=["feat", "mem", "mem_pad", "ocr_mask", "q_ids", "q_match"],
                      output_names=["logits"], dynamic_axes={"q_ids": {0: "q"}, "q_match": {0: "q"}, "logits": {0: "q"}})

    import onnxruntime as ort

    se = ort.InferenceSession(str(out / "image_encoder.onnx"), providers=["CPUExecutionProvider"])
    sq = ort.InferenceSession(str(out / "query_head.onnx"), providers=["CPUExecutionProvider"])
    f, _, mm, mp, om = se.run(None, {"img": img.numpy(), "ocr_ids": ocr_ids.numpy(), "ocr_box": ocr_box.numpy(),
                                     "ocr_valid": ocr_valid.numpy()})
    lo = sq.run(None, {"feat": f, "mem": mm, "mem_pad": mp, "ocr_mask": om, "q_ids": q_ids.numpy(),
                       "q_match": q_match.numpy()})[0]
    diff = float(np.abs(lo - ref.numpy()).max())
    same_argmax = bool((lo.reshape(3, -1).argmax(1) == ref.numpy().reshape(3, -1).argmax(1)).all())
    print(f"ONNX parity: max |diff| {diff:.2e}, same argmax: {same_argmax}")
    for p in sorted(out.glob("*.onnx")):
        print(f"  {p.name}: {p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
