"""Read-only compact symbol descriptors. Only expand the requested group."""
from functools import lru_cache
from pathlib import Path
import numpy as np


class Compact:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as z:
            self.codes=z['codes']
            self.indices=z['indices']
            self.sizes=z['sizes']
            self.groups={str(k):slice(int(start),int(stop)) for k,start,stop in zip(z['names'],z['edges'][:-1],z['edges'][1:])}
        self.array_bytes=sum(a.nbytes for a in (self.codes,self.indices,self.sizes))

    def __contains__(self,key):
        return key in self.groups

    def __getitem__(self,key):
        group=self.groups[key]
        return self.codes[self.indices[group]].astype('float32')/255,self.sizes[group].astype('float32')


@lru_cache(maxsize=1)
def load_compact(path=None):
    return Compact(path or Path(__file__).with_name('icons.npz'))
