"""Follow-up after observing a large completion overrun on the largest direct job."""
import json
import sys
import torch
from clipr_discovery.trial import run, clock, elapsed


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out=dict(fixed=[],timed=[],budget=5.0)
    for k in [512,4096,16384]:
        def step(s,m,check=None):
            return run(s,K=k,h=k//4,method=m,check=check)
        for m in ['bands','tiled']:
            step(14,m)
        for i in range(16):
            pair=[]
            for j in range(2):
                m=['bands','tiled'][(i+j)%2]
                rec=step(827100+i,m)
                out['fixed'].append(dict(K=k,**rec))
                pair.append(rec)
            for field in ('prediction','oriented','confirmed','wins','discovery_reads','later_reads'):
                if pair[0][field]!=pair[1][field]:
                    raise ValueError((k,i,field))
        for rep in [0,1]:
            for j in [0,1]:
                m=['bands','tiled'][(rep+j)%2]
                start=clock()
                def guard():
                    if max(elapsed(start))>=out['budget']:
                        raise TimeoutError
                scores=[]
                try:
                    while True:
                        guard()
                        rec=step(8410000+rep*100000+len(scores),m,guard)
                        guard()
                        scores.append((rec['oriented'],rec['accepted'],rec['wins']))
                except TimeoutError:
                    time=elapsed(start)
                if not scores:
                    raise RuntimeError('No completed job')
                out['timed'].append(dict(K=k,rep=rep,method=m,done=len(scores),cpu_wall=time,
                         correct=sum(t[0] for t in scores),accepted=sum(t[1] for t in scores),
                         wins=sum(t[2] for t in scores),first=scores[:16]))
                print(k,m,len(scores),time,file=sys.stderr,flush=True)
    print(json.dumps(out,indent=1))


if __name__=='__main__':
    main()
