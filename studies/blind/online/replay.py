"""Replay counts and audit the hidden region at a fixed interior location."""
import json
import numpy as np
import run

class Recorder(run.Monitor):
    def __init__(self,*args):
        super().__init__(*args)
        self.log=[]
        histories.append(self.log)
        self.anchor=self.label[int((z_anchor+1)*len(self.label)/2)]
    def _step_validated(self,*args):
        res=super()._step_validated(*args)
        self.log.append(self.off[:,self.anchor].copy())
        return res

def delay(off,a,b,desired):
    selected=off[a-1]!=desired
    hit=off[a:b,selected]==desired
    ok=hit.any(0)
    return [int(selected.sum()),int((~ok).sum()),int(np.where(ok,hit.argmax(0),b-a).sum())]

if __name__=='__main__':
    assert __debug__
    run.init()
    run.Monitor=Recorder
    for line in (run.ROOT/'runs.jsonl').read_text().splitlines():
        row=json.loads(line)
        seed=row['seed']
        left,right=run.World(seed).cuts.tolist()
        z_anchor=.75*left+.25*right
        histories=[]
        res=run.trial(row['kind'],row['mode'],seed,run.fixtures(seed),0,row['steps'])
        assert all(v==row[k] for k,v in res.items() if k not in ('times','fit','total'))
        out={}
        for p,h in zip(run.PANELS,histories,strict=True):
            a=np.array(h)
            e=len(a)-240
            if p=='stable':
                out[p]=dict(ever=int(a.any(0).sum()))
            else:
                out[p]=dict(off=delay(a,224,e,True),back=delay(a,e,len(a),False))
        print(json.dumps(dict(kind=row['kind'],mode=row['mode'],seed=seed,anchor=z_anchor,**out)),flush=True)
