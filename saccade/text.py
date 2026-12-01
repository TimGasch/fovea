"""Byte-level tokenizer: no vocabulary to train, handles any language and OCR noise."""

from __future__ import annotations

import re

import numpy as np

PAD, CLS = 0, 1
OFFSET = 2
VOCAB = 256 + OFFSET

_TRANS = str.maketrans({"`": "'", "‘": "'", "’": "'", "“": '"', "”": '"'})


def normalize(s: str) -> str:
    return " ".join(s.translate(_TRANS).lower().split())


QUOTED = re.compile(r"['\"]([^'\"]{1,80})['\"]")
NON_WORD = re.compile(r"[^\w]+")
ORDINAL = re.compile(r"\b(\d+)(?:st|nd|rd|th)\b")  # "19th" -> "19" so the whole-word check finds a bare "19" box
N_MATCH = 5  # contain, cover, dice, whole-word substring, instruction has a quoted phrase


def trigrams(s: str) -> set[str]:
    s = f" {s} "
    return {s[i : i + 3] for i in range(len(s) - 2)}


class InstructionMatcher:
    """Hand-written (non-learned) string similarity between an instruction and OCR texts.

    Gives the tiny model the "this OCR box says what the instruction says" signal directly,
    so it does not have to learn byte-level string equality from scratch.
    """

    def __init__(self, instr: str):
        ni = ORDINAL.sub(r"\1", normalize(instr))  # instruction side only; encode() keeps the raw text
        self.ti = trigrams(ni)
        quoted = QUOTED.findall(ni)
        self.has_quote = 1.0 if quoted else 0.0
        self.tq = trigrams(quoted[0]) if quoted else self.ti
        self.words = f" {NON_WORD.sub(' ', ni).strip()} "

    def features(self, ocr_norm: list[str], ocr_tri: list[set[str]]) -> np.ndarray:
        out = np.zeros((len(ocr_norm), N_MATCH), dtype=np.float32)
        for k, (nt, to) in enumerate(zip(ocr_norm, ocr_tri)):
            if not nt or not to:
                continue
            inter_q = len(to & self.tq)
            w = NON_WORD.sub(" ", nt).strip()
            out[k] = (
                len(to & self.ti) / len(to),
                inter_q / max(len(self.tq), 1),
                2 * inter_q / (len(to) + len(self.tq)),
                1.0 if len(w) >= 2 and f" {w} " in self.words else 0.0,
                self.has_quote,
            )
        return out


def encode(s: str, max_len: int) -> np.ndarray:
    """Return int16 ids of length max_len: [CLS, bytes..., PAD...]."""
    b = normalize(s).encode("utf-8")[: max_len - 1]
    out = np.zeros(max_len, dtype=np.int16)
    out[0] = CLS
    out[1 : 1 + len(b)] = np.frombuffer(b, dtype=np.uint8).astype(np.int16) + OFFSET
    return out
