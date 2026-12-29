"""Held-out worlds, separate decision and retention. Run from the stream directory."""
import sys,tempfile
from pathlib import Path
import experiment as e
e.SEEDS=range(49670,49678)
e.ARMS={b+tag:('moment',kind,mode,q) for b,kind in [('direct','freq'),('neural','net')]
        for tag,mode,q in [('8',4,8),('11',4,11),('mix',5,11)]}
original=e.score
def audit(data,out,arm,cfg):
    result=original(data,out,arm,cfg)
    for k,w,(y,_,area,_) in zip(e.SCENARIOS,out,data[2]):
        changed=((w>>22)&1)>0
        success=(((w&1).astype(int)*2-1)==y)
        sign=2*success.astype(int)-1
        result[k].update(overrides=int(changed.sum()),net=int(sign[changed].sum()),
                         localnet=int(sign[changed&area].sum()),temporary=int((area&changed).sum()))
    return result
e.score=audit
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        funs=e.build(tmp)
        for arg in sys.argv[1:]:
            phase=arg.split('-')[-1]
            assert phase in ['timed','fixed']
            name='second-'+phase+'.jsonl'
            if arg.startswith('replay-'):
                e.main(funs,phase,Path(tmp)/name,name)
            else:
                e.main(funs,phase,name)
