"""Tiny GUI grounding model (~5M parameters), trained from scratch.

Image path (query independent, computed once per screenshot):
  ConvNeXt-style backbone (strides 4..32) -> context transformer over stride-32 tokens
  plus OCR tokens -> FPN down to stride 8 -> OCR text "splatted" into the stride-8 map
  -> per-pixel features F and an element-ness logit (foreground vs. background).

Query path (cheap, many queries per screenshot):
  byte-level text encoder -> decoder that cross-attends to image+OCR tokens -> query vector
  -> FiLM-modulated per-pixel MLP over F -> click heatmap logits at stride 8.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as Fn
from torch import nn
from torch.utils.checkpoint import checkpoint

# Activation checkpointing for training bigger presets within 16 GB VRAM (overflow into shared memory on Windows
# makes a step 4-8x slower). Modules with .ckpt = True recompute their activations in the backward pass.
def _maybe_ckpt(mod, fn, *args):
    if getattr(mod, "ckpt", False) and mod.training and torch.is_grad_enabled():
        return checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)

from .text import N_MATCH, VOCAB

CANVAS_H, CANVAS_W = 640, 1024
STRIDE = 8


class LN2d(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.b = nn.Parameter(torch.zeros(d))

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) * torch.rsqrt(s + 1e-6)
        return x * self.w[:, None, None] + self.b[:, None, None]


class ConvBlock(nn.Module):
    def __init__(self, d: int, exp: int = 3, k: int = 3):
        # 3x3 depthwise: on ROCm/MIOpen 7x7 depthwise backward is ~1.7x slower for little gain here
        super().__init__()
        self.dw = nn.Conv2d(d, d, k, padding=k // 2, groups=d)
        self.norm = LN2d(d)
        self.pw1 = nn.Conv2d(d, exp * d, 1)
        self.pw2 = nn.Conv2d(exp * d, d, 1)
        self.gamma = nn.Parameter(torch.full((d,), 0.1))

    def _f(self, x):
        y = self.pw2(Fn.gelu(self.pw1(self.norm(self.dw(x)))))
        return x + y * self.gamma[:, None, None]

    def forward(self, x):
        return _maybe_ckpt(self, self._f, x)


class Backbone(nn.Module):
    def __init__(self, dims=(32, 64, 128, 256), depths=(2, 2, 6, 2)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, dims[0], 4, 4), LN2d(dims[0]))
        self.stages = nn.ModuleList()
        self.downs = nn.ModuleList()
        for i, (d, n) in enumerate(zip(dims, depths)):
            if i > 0:
                self.downs.append(nn.Sequential(LN2d(dims[i - 1]), nn.Conv2d(dims[i - 1], d, 2, 2)))
            self.stages.append(nn.Sequential(*[ConvBlock(d) for _ in range(n)]))

    def forward(self, x):
        feats = []
        x = self.stem(x)
        for i, stage in enumerate(self.stages):
            if i > 0:
                x = self.downs[i - 1](x)
            x = stage(x)
            feats.append(x)
        return feats  # strides 4, 8, 16, 32


def sincos_2d(h: int, w: int, d: int, device) -> torch.Tensor:
    """Fixed 2D sin-cos position embedding, (h*w, d). Independent of aspect ratio."""
    ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h
    xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return sincos_coords(torch.stack([xx.flatten(), yy.flatten()], -1), d)


def sincos_coords(xy: torch.Tensor, d: int) -> torch.Tensor:
    """xy in [0,1], (..., k) -> (..., d) using d // (2k) frequencies per coordinate."""
    k = xy.shape[-1]
    nf = d // (2 * k)
    # arange instead of linspace: the ONNX exporter turns linspace into a float64 Range
    step = math.log(256.0) / max(nf - 1, 1)
    freqs = torch.exp(torch.arange(nf, device=xy.device, dtype=torch.float32) * step) * math.pi
    ang = xy[..., :, None].float() * freqs  # (..., k, nf)
    emb = torch.cat([ang.sin(), ang.cos()], -1).flatten(-2)  # (..., k*2*nf)
    if emb.shape[-1] < d:
        emb = Fn.pad(emb, (0, d - emb.shape[-1]))
    return emb


N_POS = 22


def pos_basis(h: int, w: int, device) -> torch.Tensor:
    """Smooth position features over the (h,w) grid: x, y, x^2, y^2, xy, sin/cos(k*pi*x|y) k=1..4, 1. (N_POS,h,w)"""
    ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h
    xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w
    y, x = ys.view(h, 1).expand(h, w), xs.view(1, w).expand(h, w)
    f = [x - 0.5, y - 0.5, (x - 0.5) ** 2, (y - 0.5) ** 2, (x - 0.5) * (y - 0.5)]
    for k in range(1, 5):
        f += [torch.sin(k * math.pi * x), torch.cos(k * math.pi * x), torch.sin(k * math.pi * y), torch.cos(k * math.pi * y)]
    f.append(torch.ones_like(x))
    return torch.stack(f, 0)


def load_compatible(model: nn.Module, state: dict) -> list[str]:
    """Load weights, copying the overlapping slice where shapes changed (e.g. longer text positions).
    Returns the names of parameters that were not (fully) loaded."""
    own = model.state_dict()
    fixed, notes = {}, []
    for k, v in own.items():
        if k not in state:
            notes.append(f"new:{k}")
            continue
        src = state[k]
        if src.shape == v.shape:
            fixed[k] = src
        elif src.ndim == v.ndim:
            t = v.clone()
            sl = tuple(slice(0, min(a, b)) for a, b in zip(src.shape, v.shape))
            t[sl] = src[sl]
            fixed[k] = t
            notes.append(f"partial:{k}{tuple(src.shape)}->{tuple(v.shape)}")
        else:
            notes.append(f"skip:{k}")
    model.load_state_dict(fixed, strict=False)
    return notes


class TextEncoder(nn.Module):
    def __init__(self, d: int = 128, layers: int = 3, max_len: int = 384):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(d, 4, 3 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, ids):  # (N, L) int -> tokens (N, L, d), pad mask (N, L)
        ids = ids.long()
        pad = ids == 0
        x = self.tok(ids) + self.pos.weight[: ids.shape[1]]
        return self.norm(self.enc(x, src_key_padding_mask=pad)), pad

    def pooled(self, ids):  # mean over non-pad tokens -> (N, d)
        x, pad = self(ids)
        keep = (~pad).unsqueeze(-1).float()
        return (x * keep).sum(1) / keep.sum(1).clamp(min=1.0)


class DecoderLayer(nn.Module):
    """Single-token (Perceiver-style) decoder layer: the query token cross-attends to
    image tokens, OCR tokens and its own instruction tokens. ~10x cheaper than decoding
    every instruction token."""

    def __init__(self, d: int, heads: int = 4, exp: int = 3):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ca = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, exp * d), nn.GELU(), nn.Linear(exp * d, d))

    def _f(self, q, mem, mem_pad):
        q = q + self.ca(self.n1(q), mem, mem, key_padding_mask=mem_pad, need_weights=False)[0]
        return q + self.mlp(self.n2(q))

    def forward(self, q, mem, mem_pad):
        return _maybe_ckpt(self, self._f, q, mem, mem_pad)


PRESETS = {
    # ~4.1M parameters (M0)
    "s": dict(dims=(32, 64, 128, 256), depths=(2, 2, 6, 2), d_ctx=192, d_txt=128, txt_layers=3, d_pix=96,
              ctx_layers=2, dec_layers=2),
    # ~6M: wider/deeper stride-16/32 backbone stages (visual capacity for icons), cheap 3rd decoder layer
    "sb": dict(dims=(32, 64, 192, 320), depths=(2, 2, 8, 2), d_ctx=192, d_txt=128, txt_layers=3, d_pix=96,
               ctx_layers=2, dec_layers=3),
    # more capacity only where it is cheap: deep backbone stages, text encoder, context + decoder
    "sm": dict(dims=(32, 64, 192, 320), depths=(2, 2, 8, 2), d_ctx=256, d_txt=192, txt_layers=4, d_pix=96,
               ctx_layers=3, dec_layers=3),
    # ~10M parameters (wide early stages: ~4x slower than "s" on the RX 7800 XT)
    "m": dict(dims=(48, 96, 192, 320), depths=(2, 2, 8, 2), d_ctx=256, d_txt=192, txt_layers=4, d_pix=128,
              ctx_layers=3, dec_layers=3),
    # Fovea Micro v2 candidates (limit 35M): capacity in the cheap stride-16/32 stages, context, decoder, text
    # ~21M
    "l": dict(dims=(32, 64, 256, 448), depths=(2, 2, 12, 3), d_ctx=320, d_txt=256, txt_layers=4, d_pix=128,
              ctx_layers=4, dec_layers=4),
    # ~29M
    "xl": dict(dims=(32, 64, 288, 512), depths=(2, 2, 14, 3), d_ctx=384, d_txt=256, txt_layers=5, d_pix=128,
               ctx_layers=4, dec_layers=4),
}


def build_model(size: str = "s") -> "GroundingModel":
    return GroundingModel(**PRESETS[size])


def set_checkpointing(model: nn.Module, on: bool = True) -> int:
    """Turn activation checkpointing on for all ConvBlocks and decoder layers; returns how many modules."""
    n = 0
    for m in model.modules():
        if isinstance(m, (ConvBlock, DecoderLayer)):
            m.ckpt = on
            n += 1
    return n


class GroundingModel(nn.Module):
    def __init__(self, dims=(32, 64, 128, 256), depths=(2, 2, 6, 2), d_ctx: int = 192, d_txt: int = 128,
                 txt_layers: int = 3, d_pix: int = 96, ctx_layers: int = 2, dec_layers: int = 2):
        super().__init__()
        self.backbone = Backbone(dims, depths)
        self.text = TextEncoder(d_txt, txt_layers)
        self.ctx_in = nn.Conv2d(dims[3], d_ctx, 1)
        self.ocr_in = nn.Linear(d_txt, d_ctx)
        self.ocr_box = nn.Linear(4, d_ctx)
        layer = nn.TransformerEncoderLayer(d_ctx, 4, 3 * d_ctx, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.ctx = nn.TransformerEncoder(layer, ctx_layers, enable_nested_tensor=False)
        self.ctx_norm = nn.LayerNorm(d_ctx)
        # FPN to stride 8
        self.lat32 = nn.Conv2d(d_ctx, d_pix, 1)
        self.lat16 = nn.Conv2d(dims[2], d_pix, 1)
        self.lat8 = nn.Conv2d(dims[1], d_pix, 1)
        self.smooth16 = nn.Conv2d(d_pix, d_pix, 3, padding=1)
        self.smooth8 = nn.Conv2d(d_pix, d_pix, 3, padding=1)
        self.ocr_splat = nn.Linear(d_txt, d_pix)
        self.pix = nn.Sequential(ConvBlock(d_pix), ConvBlock(d_pix), LN2d(d_pix))
        self.elem_head = nn.Conv2d(d_pix, 1, 1)
        # query path
        self.q_in = nn.Linear(d_txt, d_ctx)
        self.dec = nn.ModuleList([DecoderLayer(d_ctx) for _ in range(dec_layers)])
        self.q_norm = nn.LayerNorm(d_ctx)
        # per-query head works on a reduced copy of the pixel features (keeps Q x C x H x W small)
        d_q = d_pix // 2
        self.pix_q = nn.Conv2d(d_pix, d_q, 1)
        self.film = nn.Linear(d_ctx, 2 * d_q)
        self.q_out = nn.Linear(d_ctx, d_q)
        self.d_q = d_q
        # text-match prior (hand-written string similarity, see text.InstructionMatcher)
        self.match_mem = nn.Linear(N_MATCH, d_ctx)  # tells the decoder which OCR tokens match
        self.match_pix = nn.Conv2d(N_MATCH, d_q, 1)  # lets the pixel head combine match + visuals
        self.match_mix = nn.Linear(d_ctx, N_MATCH)  # query-dependent direct weight on the match map
        with torch.no_grad():
            self.match_mix.weight.mul_(0.1)
            self.match_mix.bias.copy_(torch.tensor([0.5, 0.5, 1.0, 1.0, 0.0])[:N_MATCH])
        # absolute screen position for the query head ("bottom left corner", "left toolbar"):
        # a smooth low-frequency basis over the grid -> (a) query-weighted additive logit map,
        # (b) extra pixel-head input. Both zero-initialised (old checkpoints start unchanged).
        self.pos_logit = nn.Linear(d_ctx, N_POS)
        self.pos_pix = nn.Conv2d(N_POS, d_q, 1)
        with torch.no_grad():
            for mod in (self.pos_logit, self.pos_pix):
                mod.weight.zero_()
                mod.bias.zero_()
        # app-memory prior (see memory.py): query-dependent trust + features for the pixel head.
        # Zero-initialised so a checkpoint trained without the prior starts unchanged.
        self.prior_mix = nn.Linear(d_ctx, 1)
        self.prior_pix = nn.Conv2d(2, d_q, 1)
        with torch.no_grad():
            self.prior_mix.weight.zero_()
            self.prior_mix.bias.fill_(0.3)
            self.prior_pix.weight.zero_()
            self.prior_pix.bias.zero_()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

    # ---------------------------------------------------------------- image path
    def encode_image(self, img_u8, ocr_ids, ocr_box, ocr_valid):
        """img_u8 (B,3,H,W) uint8/float, ocr_ids (B,K,L), ocr_box (B,K,4) normalized x1y1x2y2, ocr_valid (B,K) bool."""
        b, k, l = ocr_ids.shape
        x = (img_u8.float() - self.mean) / self.std
        f4, f8, f16, f32 = self.backbone(x)

        ocr_txt = self.text.pooled(ocr_ids.reshape(b * k, l)).reshape(b, k, -1)  # (B,K,d_txt)
        ocr_txt = ocr_txt * ocr_valid.unsqueeze(-1).to(ocr_txt.dtype)

        h32, w32 = f32.shape[-2:]
        img_tok = self.ctx_in(f32).flatten(2).transpose(1, 2) + sincos_2d(h32, w32, self.ctx_in.out_channels, x.device)
        cxcy = torch.stack([(ocr_box[..., 0] + ocr_box[..., 2]) / 2, (ocr_box[..., 1] + ocr_box[..., 3]) / 2], -1)
        ocr_tok = self.ocr_in(ocr_txt) + self.ocr_box(ocr_box) + sincos_coords(cxcy, self.ctx_in.out_channels)
        mem = torch.cat([img_tok, ocr_tok], 1)
        mem_pad = torch.cat([torch.zeros(b, h32 * w32, dtype=torch.bool, device=x.device), ~ocr_valid], 1)
        mem = self.ctx_norm(self.ctx(mem, src_key_padding_mask=mem_pad))

        c32 = mem[:, : h32 * w32].transpose(1, 2).reshape(b, -1, h32, w32)
        p = self.lat32(c32)
        p = self.smooth16(Fn.interpolate(p, size=f16.shape[-2:], mode="nearest") + self.lat16(f16))
        p = self.smooth8(Fn.interpolate(p, size=f8.shape[-2:], mode="nearest") + self.lat8(f8))
        emb = self.ocr_splat(ocr_txt)
        m = self._box_masks(ocr_box, ocr_valid, p.shape[-2:], emb.dtype)  # (B,K,H,W)
        p = p + torch.einsum("bkhw,bkc->bchw", m, emb) / m.sum(1, keepdim=True).clamp(min=1.0)
        feat = self.pix(p)
        return {"feat": self.pix_q(feat), "elem": self.elem_head(feat).squeeze(1), "mem": mem, "mem_pad": mem_pad,
                "ocr_mask": m.flatten(2)}

    @staticmethod
    def _box_masks(box, valid, hw, dtype):
        """Which stride-8 cells each OCR box covers: (B,K,H,W)."""
        h, w = hw
        ys = (torch.arange(h, device=box.device, dtype=torch.float32) + 0.5) / h
        xs = (torch.arange(w, device=box.device, dtype=torch.float32) + 0.5) / w
        box = box.float()
        my = (ys[None, None, :] >= box[..., 1:2]) & (ys[None, None, :] <= box[..., 3:4])  # (B,K,H)
        mx = (xs[None, None, :] >= box[..., 0:1]) & (xs[None, None, :] <= box[..., 2:3])  # (B,K,W)
        return (my.unsqueeze(-1) & mx.unsqueeze(-2) & valid[..., None, None]).to(dtype)

    @staticmethod
    def _match_map(q_match, ocr_mask, img_index):
        """Paint each query's per-box match features into the grid: (Q,F,H*W), mean over overlapping boxes."""
        qm = q_match.to(ocr_mask.dtype)
        if ocr_mask.shape[0] == 1:  # single screenshot (inference / ONNX)
            return torch.einsum("qkf,kn->qfn", qm, ocr_mask[0]) / ocr_mask[0].sum(0).clamp(min=1.0)
        out = qm.new_zeros(qm.shape[0], qm.shape[2], ocr_mask.shape[2])
        for b in torch.unique(img_index).tolist():
            sel = (img_index == b).nonzero().squeeze(1)
            mb = ocr_mask[b]
            out[sel] = (torch.einsum("qkf,kn->qfn", qm[sel], mb) / mb.sum(0).clamp(min=1.0)).to(out.dtype)
        return out

    # ---------------------------------------------------------------- query path
    def ground(self, enc, q_ids, img_index, q_match, q_prior=None):
        """q_ids (Q,L); img_index (Q,) screenshot of each query; q_match (Q,K,N_MATCH). Returns logits (Q,H8,W8)."""
        tok, pad = self.text(q_ids)
        t = self.q_in(tok)
        img_mem = enc["mem"][img_index]
        n_img = img_mem.shape[1] - q_match.shape[1]  # image tokens come first, then K OCR tokens
        img_mem = torch.cat([img_mem[:, :n_img], img_mem[:, n_img:] + self.match_mem(q_match.to(img_mem.dtype))], 1)
        mem = torch.cat([img_mem, t[:, 1:]], 1)
        mem_pad = torch.cat([enc["mem_pad"][img_index], pad[:, 1:]], 1)
        q = t[:, :1]  # CLS token
        for layer in self.dec:
            q = layer(q, mem, mem_pad)
        qv = self.q_norm(q[:, 0])
        gamma, beta = self.film(qv).chunk(2, -1)
        f = enc["feat"][img_index]  # (Q,C,H,W)
        hh, ww = f.shape[-2:]
        mm = self._match_map(q_match, enc["ocr_mask"], img_index).view(-1, q_match.shape[2], hh, ww)
        mm = mm.to(f.dtype)
        pos = pos_basis(hh, ww, f.device).to(f.dtype)  # (N_POS,H,W)
        pre = f * (1 + gamma[..., None, None]) + beta[..., None, None] + self.match_pix(mm) + self.pos_pix(pos[None])
        lprior = None
        if q_prior is not None:
            p = q_prior.float()
            known = (p.flatten(1).sum(1) > 0).float().view(-1, 1, 1)
            lprior = torch.log(p + 1e-4) * known
            feats = torch.stack([(p * 100).clamp(max=10), lprior / 10], 1).to(pre.dtype)
            pre = pre + self.prior_pix(feats)
        h = Fn.gelu(pre)
        logits = torch.einsum("qchw,qc->qhw", h, self.q_out(qv)) / math.sqrt(self.d_q)
        logits = logits + torch.einsum("qfhw,qf->qhw", mm, self.match_mix(qv))
        logits = logits + torch.einsum("phw,qp->qhw", pos.float(), self.pos_logit(qv).float()).to(logits.dtype)
        if lprior is not None:
            logits = logits + self.prior_mix(qv).view(-1, 1, 1) * lprior
        return logits

    def forward(self, img, ocr_ids, ocr_box, ocr_valid, q_ids, img_index, q_match, q_prior=None):
        enc = self.encode_image(img, ocr_ids, ocr_box, ocr_valid)
        return self.ground(enc, q_ids, img_index, q_match, q_prior), enc["elem"]


def logits_to_point(logits: torch.Tensor) -> torch.Tensor:
    """Argmax cell refined by a 3x3 soft-argmax. Returns canvas pixel coords (Q,2) as (x,y)."""
    q, h, w = logits.shape
    flat = logits.flatten(1).float()
    idx = flat.argmax(1)
    cy, cx = idx // w, idx % w
    pad = Fn.pad(logits.float(), (1, 1, 1, 1), value=float("-inf"))
    offs = torch.tensor([-1, 0, 1], device=logits.device)
    yy = (cy[:, None] + offs[None] + 1).clamp(0, h + 1)
    xx = (cx[:, None] + offs[None] + 1).clamp(0, w + 1)
    patch = pad[torch.arange(q, device=logits.device)[:, None, None], yy[:, :, None], xx[:, None, :]]  # (Q,3,3)
    p = torch.softmax(patch.flatten(1), 1).view(q, 3, 3)
    dy = (p.sum(2) * offs).sum(1)
    dx = (p.sum(1) * offs).sum(1)
    x = (cx.float() + dx + 0.5) * STRIDE
    y = (cy.float() + dy + 0.5) * STRIDE
    return torch.stack([x, y], 1)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
