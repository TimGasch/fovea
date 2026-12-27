"""Neighbours that are symbols (EXP-184): 'the icon right of the gear icon'. The core finds its anchor by text only, this adds the named symbol."""
import torch
from torch import nn


class Mark(nn.Module):
    def __init__(self, q=352, classes=255):
        super().__init__()
        self.name, self.gate = nn.Linear(q, classes), nn.Linear(q, 1)
        self.weight = nn.Parameter(torch.full((1,), -3.))  # used as softplus: always positive, 0.05 at the start

    def forward(self, q, sym):
        """q: B x 352, sym: K x 255. Returns what is added to the anchor scores, B x K."""
        return nn.functional.softplus(self.weight)*self.gate(q).sigmoid()*torch.log(self.name(q).softmax(1)@sym.T+1e-4)
