"""Replay every recorded deterministic result on CPU, using exact fit lengths instead of clocks."""
import json
from pathlib import Path
from run import Field, prepare, torch, train_one, steps, test
from confirm import assess

def main(refit=False):
    if not __debug__:
        raise ValueError('Enable assertions')
    root=Path(__file__).resolve().parent
    prepare()
    for name in ['rows','confirm']:
        records=[json.loads(s) for s in (root/(name+'.jsonl')).read_text().splitlines()]
        for d in records:
            seed=d['seed']
            mode=d.get('model')
            if mode=='pair-prior':
                assert d['results']==assess(None,seed)
                continue
            torch.manual_seed(seed)
            net=Field(d['rounds'] if mode is None else int(mode!='direct'))
            if mode=='frozen':
                net.scale.requires_grad_(False)
            if refit:
                opt=torch.optim.Adam(net.parameters(),lr=.012)
                for i in range(d.get('iterations',d.get('steps'))):
                    train_one(net,opt,seed,i)
                    if mode is None and i+1==steps:
                        assert d['fixed']==test(net,seed,True)
                assert d['params']=={k:v.tolist() for k,v in net.state_dict().items()}
            else:
                net.load_state_dict({k:torch.tensor(v) for k,v in d['params'].items()})
            if mode is None:
                assert d['timed']==test(net,seed,True)
            else:
                assert d['results']==assess(net,seed)
        print(name, len(records), 'reproduced',flush=True)

if __name__ == '__main__':
    import sys
    main('--refit' in sys.argv)
