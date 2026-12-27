"""Preserve grammatical structure and copy label spans from original text."""
from .spatial_encoder import SpatialEncoder,words,tokens,LIMIT,FIELDS,CATEGORIES,load_encoder
import torch
from .weights_io import load as load_weights

LEX=set("""left right top bottom upper lower side corner center middle area screen display at the on in near of from to by above below under adjacent beside next far directly immediately just close between last first second third fourth fifth row group column toolbar button entry tab icon item link tile key control menu bar panel sidebar window this that these those located is click please choose press select open find go change save file for search my a an arrow pointing back new dialog language changes links rechts oben unten mitte der von neben oberhalb unterhalb weit direkt auf das die dem im am in symbol eintrag feld schaltfläche taste klick wähle drücke öffne bitte menü pfeil nach speichern einstellungen ändern datei""".split())
LEX.update("erste zweite dritte vierte fünfte letzte ersten zweiten dritten vierten fünften letzten erster zweiter dritter vierter letzter".split())
LEX.difference_update("display window menu bar sidebar close go change save file search back new dialog language changes speichern einstellungen ändern datei".split())
def ids(seq):
    return tokens([w if w in LEX else '<label>' for w in seq])

class LabelEncoder(SpatialEncoder):
    @torch.inference_mode()
    def parse(self,text):
        seq=words(text)
        if not seq or len(seq)>LIMIT:return None
        heads,anchor=self(torch.tensor([ids(seq)]))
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
    model=LabelEncoder()
    model.load_state_dict(load_weights(path,weights_only=True,map_location='cpu'))
    return model.eval()
