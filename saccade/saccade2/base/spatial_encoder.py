"""Small prompt-only spatial parser. No screenshots or task types at input."""
import re,zlib,torch
from .weights_io import load as load_weights
from torch import nn

CATEGORIES=[
    'none left right top bottom northwest northeast southwest southeast center'.split(),
    'none left right above below beside'.split(),
    'none near normal far'.split(),
    'none first second third fourth last'.split(),
    'none left right top bottom'.split()]
FIELDS=('zone','relation','distance','ordinal','origin')
WIDTHS=[len(a) for a in CATEGORIES]
LIMIT=24

def words(s):
    return re.findall(r'[^\W_]+',s.casefold())

def tokens(seq):
    return [1+zlib.crc32(w.encode('utf8'))%4095 for w in seq[:LIMIT]]+[0]*max(0,LIMIT-len(seq))

class SpatialEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.lookup=nn.Embedding(4096,64,padding_idx=0)
        self.body=nn.Sequential(nn.Conv2d(64,64,3,padding=1),nn.ReLU(),
                                nn.Conv2d(64,64,3,padding=1),nn.ReLU())
        self.classes=nn.Linear(64,sum(WIDTHS))
        self.anchor=nn.Linear(64,2)

    def forward(self,ids):
        x=self.lookup(ids).transpose(1,2).unsqueeze(2)
        h=self.body(x).squeeze(2).transpose(1,2)
        pool=h.masked_fill(ids.eq(0).unsqueeze(-1),-1e4).amax(1)
        return self.classes(pool).split(WIDTHS,-1),self.anchor(h)

    @torch.inference_mode()
    def parse(self,text):
        seq=words(text)
        if not seq or len(seq)>LIMIT:return None
        heads,anchor=self(torch.tensor([tokens(seq)]))
        result={}
        scores=[]
        for field,names,z in zip(FIELDS,CATEGORIES,heads):
            v,i=z.softmax(1).max(1)
            result[field]=names[int(i)]
            scores.append(float(v))
        result['anchor']=''
        if result['relation']!='none':
            values,tags=anchor[0,:len(seq)].softmax(1).max(1)
            indices=tags.nonzero().flatten().tolist()
            if not indices or indices!=list(range(indices[0],indices[-1]+1)):return None
            result['anchor']=' '.join(seq[i] for i in indices)
            scores.append(float(values.min()))
        result['confidence']=min(scores)
        return result

def load_encoder(path):
    model=SpatialEncoder()
    model.load_state_dict(load_weights(path,weights_only=True,map_location='cpu'))
    return model.eval()
