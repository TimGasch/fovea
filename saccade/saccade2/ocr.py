"""PP-OCRv5 for Saccade-2, without rapidocr."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from scipy import ndimage as ndi


class OCR:
    """PP-OCRv5 mobile detection and recognition on onnxruntime. Horizontal text only."""

    def __init__(self, folder, threads=4):
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        o.log_severity_level = 3
        self.det, self.rec = (ort.InferenceSession(str(Path(folder)/f), o, providers=["CPUExecutionProvider"]) for f in ("det_inference.onnx", "rec_inference.onnx"))
        keys = (Path(folder)/"rec_keys.txt").read_text(encoding="utf8").split("\n")
        self.keys = [""]+(keys[:-1] if keys[-1] == "" else keys)+[" "]

    def boxes(self, a):
        h, w = a.shape[:2]
        H, W = max(32, round(h/32)*32), max(32, round(w/32)*32)
        x = np.asarray(Image.fromarray(a).resize((W, H), 2), np.float32)[:, :, ::-1]/127.5-1
        p = self.det.run(None, {self.det.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0, 0]
        ids, _ = ndi.label(ndi.binary_dilation(p > .3, np.ones((2, 2))), np.ones((3, 3)))
        out = []
        for i, s in enumerate(ndi.find_objects(ids), 1):
            t, l, b, r = s[0].start, s[1].start, s[0].stop, s[1].stop
            if min(b-t, r-l) < 3:
                continue
            m = ids[s] == i
            if p[s][m].mean() < .5:
                continue
            d = (b-t)*(r-l)*1.6/(2*(b-t+r-l))
            out.append((max(0, (l-d)*w/W), max(0, (t-d)*h/H), min(w, (r+d)*w/W), min(h, (b+d)*h/H)))
        return out

    def __call__(self, image):
        """List of ((left, top, right, bottom), text, confidence)."""
        a = np.asarray(image.convert("RGB"))
        B, out = self.boxes(a), []
        order = sorted(range(len(B)), key=lambda i: (B[i][2]-B[i][0])/(B[i][3]-B[i][1]))
        for k in range(0, len(order), 6):
            g = order[k:k+6]
            C = [Image.fromarray(a[int(B[i][1]):int(np.ceil(B[i][3])), int(B[i][0]):int(np.ceil(B[i][2]))]) for i in g]
            W = max(320, int(np.ceil(max(48*c.width/c.height for c in C))))
            x = np.zeros((len(g), 3, 48, W), np.float32)
            for j, c in enumerate(C):
                w = min(W, int(np.ceil(48*c.width/c.height)))
                x[j, :, :, :w] = (np.asarray(c.resize((w, 48), 2), np.float32)[:, :, ::-1]/127.5-1).transpose(2, 0, 1)
            P = self.rec.run(None, {self.rec.get_inputs()[0].name: x})[0]
            for j, i in enumerate(g):
                q, v = P[j].argmax(1), P[j].max(1)
                keep = (q > 0) & np.r_[True, q[1:] != q[:-1]]
                s = "".join(self.keys[c] for c in q[keep])
                if keep.any() and v[keep].mean() >= .5 and s.strip():
                    out.append(([float(u) for u in B[i]], s, float(v[keep].mean())))
        return sorted(out, key=lambda t: -t[2])[:512]
