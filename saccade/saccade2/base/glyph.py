"""Independent icon head. Inputs are tight, contrast-normalized glyphs."""
import torch
from torch import nn
from .nano import conv

NAMES="other close max restore plus search back forward up down refresh clock home settings star trash save undo menu dots mic camera copy start sliders backspace paint eraser mail heart lock play pause check folder user grid bell filter download".split()


class GlyphNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(conv(1,16),conv(16,24,stride=2),conv(24,40,stride=2),
            conv(40,48),nn.Flatten(),nn.Linear(768,96),nn.ReLU(),nn.Linear(96,len(NAMES)))

    def forward(self,x):
        return self.layers(x)
