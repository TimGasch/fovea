"""Open-vocabulary symbol search. Image regions and names share one 128-d space. Trained on OS-Atlas only."""
import re
import numpy as np
import torch
from .weights_io import load as load_weights
from torch import nn
from torch.nn import functional as F
from .guided_rank import buckets
from .icon_net import IconNet, conv, crops, proposals
from .refine import clean

SIZE = 8192
NOUN = r"(?:button|icon|symbol|glyph|logo|tool|toggle|control|image|picture|arrow)s?"
CUT = re.compile(r",|\b(?:next to|beside|(?:to the )?(?:left|right) of|above|below|under|between|near|at|in|on|from|inside|within|with|for)\b")


def query(text):
    """Name part of an instruction."""
    s = " ".join(text.casefold().split())
    q = re.search(r"""(?:^|\s)['"‘“„](.+?)['"’”](?=\s|$|[,.])""", s)
    if q:
        return clean(q[1])
    s = re.sub(r"^(?:please )?(?:(?:click|tap|press)(?: on)?|select|choose) ", "", s)
    s = re.sub(r"^(?:the|a|an) ", "", s)
    s = re.sub(r"^(?:(?:small|little|big|large|tiny) )+", "", s)
    m = CUT.search(s, 1)
    s = s[:m.start()].strip() if m and m.start() > 1 else s
    s = re.sub(r"(?: (?:taskbar|toolbar|tray))?(?: "+NOUN+")+$", "", s)
    return clean(s)


class IconNames(nn.Module):
    def __init__(self, width=128, wide=False):
        super().__init__()
        if wide:  # about four times the capacity (EXP-160)
            self.body = nn.Sequential(conv(6, 64), conv(64, 64), conv(64, 128, stride=2), conv(128, 128), conv(128, 192), conv(192, 256, stride=2), conv(256, 256), conv(256, 288, stride=2))
            self.image = nn.Sequential(nn.Conv2d(4608, 384, 1), nn.ReLU(), nn.Dropout(.15), nn.Conv2d(384, width, 1))
        else:
            self.body = IconNet().body
            self.image = nn.Sequential(nn.Conv2d(2560, 256, 1), nn.ReLU(), nn.Dropout(.1), nn.Conv2d(256, width, 1))
        self.words = nn.Embedding(SIZE, 96, padding_idx=0)
        self.text = nn.Sequential(nn.Conv2d(96, 256, 1), nn.ReLU(), nn.Conv2d(256, width, 1))
        self.scale = nn.Parameter(torch.tensor(2.6))

    def look(self, x):
        x = self.body(x.float()/127.5-1)
        return F.normalize(self.image(x.reshape(len(x), -1, 1, 1)).flatten(1), dim=1)

    def say(self, ids):
        used = ids.ne(0).unsqueeze(-1)
        e = (self.words(ids)*used).sum(1)/used.sum(1).clamp_min(1)
        return F.normalize(self.text(e[:, :, None, None]).flatten(1), dim=1)


def ids(names):
    return torch.tensor([buckets(n, SIZE) for n in names])


def load(path):
    state = load_weights(path, map_location="cpu", weights_only=True)
    net = IconNames(wide="body.7.0.weight" in state["model"])
    net.load_state_dict(state["model"])
    return net.eval()


class Named:
    def __init__(self, net, image, ocr):
        self.net, self.image, self.ocr, self.e = net, image, ocr, None

    @torch.inference_mode()
    def find(self, name):
        """Point, probability among this screen's proposals, cosine similarity."""
        if self.e is None:
            self.boxes = proposals(self.image, self.ocr)
            x = torch.from_numpy(crops(self.image, self.boxes))
            self.e = torch.cat([self.net.look(b) for b in x.split(256)]) if len(x) else torch.zeros(0, 128)
        if not len(self.e) or len(name) < 2:
            return None
        s = (self.e@self.net.say(ids([name])).T)[:, 0]
        i = int(s.argmax())
        mid = (self.boxes[:, :2]+self.boxes[:, 2:])/2
        # Nested proposals of one control share their probability.
        p = (s*self.net.scale.exp()).softmax(0)
        p = float(p[torch.from_numpy(np.abs(mid-mid[i]).max(1) <= 12)].sum())
        return int(mid[i, 0]), int(mid[i, 1]), p, float(s[i])
