"""Run on a pinned CPU with one torch thread. Requires clipr-net-discovery."""
import sys
import json
import platform
import numpy as np
import torch
from clipr_discovery.trial import run, clock, elapsed, design, release, signs


def clean():
    hits = single = 0
    trials = 1024
    for s in range(66100, 66100+trials):
        kw = dict(K=64, h=32, rows=18, errors=0, noise=0.)
        r = run(s, **kw)
        hits += r['found']
        a, b = [np.random.default_rng(t) for t in np.random.SeedSequence(s).spawn(4)[:2]]
        target = tuple(map(int, a.integers(0,64,size=2)))
        orient = int(signs(a,(1,))[0])
        x,z,y = design(b,64,32,18,target,orient,0.)
        u = release(x[...,0]*z[...,0],y,2)
        # Always same observations. Sum correlation conditional on each single port.
        L = (x*u[...,None]).sum(1).reshape(2,2,32).sum(1)
        R = (z*u[...,None]).sum(1).reshape(2,2,32).sum(0)
        single += int((int(abs(L).argmax()),int(abs(R).argmax()))==target)
    return dict(n=trials,found=hits,single=single)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    n = 16
    cap=2.5
    out=dict(fixed=[],timed=[],controls=[],budget=cap,torch=str(torch.__version__),
             numpy=np.__version__,python=platform.python_version(),clean=clean())
    for K in (512,4096,16384):
        for method in ('dense','bands'):
            run(51,K=K,h=K//4,method=method)
        for i in range(n):
            pair=[]
            for m in range(2):
                method=('bands','dense')[(i+m)%2]
                result=run(128100+i,K=K,h=K//4,method=method)
                pair.append(result)
                out['fixed'].append(dict(K=K,**result))
            for field in ('prediction','oriented','confirmed','wins','discovery_reads','later_reads'):
                if pair[0][field]!=pair[1][field]:
                    raise ValueError((K,i,field))
        print('fixed',K,flush=True,file=sys.stderr)
        # Two paired rounds. Reverse order. Same seed prefix, no warm-up in the window.
        for rep in range(2):
            for m in range(2):
                method=('dense','bands')[(rep+m)%2]
                done=hits=accepted=score=0
                t=clock()
                while True:
                    rec=run(7100000+rep*100000+done,K=K,h=K//4,method=method)
                    time=elapsed(t)
                    if max(time)>cap:
                        break
                    done+=1
                    hits+=int(rec['oriented'])
                    accepted+=int(rec['accepted'])
                    score+=rec['wins']
                out['timed'].append(dict(K=K,method=method,rep=rep,done=done,correct=hits,
                   accepted=accepted,wins=score,cpu_wall=time))
        print('timed',K,flush=True,file=sys.stderr)
    for condition,d in [('stable',0),('stable',1),('stable',2),('stable',3),('absent',2),('reverse',2)]:
        rows=[run(s,errors=d,condition=condition) for s in range(24000,24128)]
        out['controls'].append(dict(condition=condition,d=d,n=len(rows),
                found=sum(t['found'] for t in rows),accepted=sum(t['accepted'] for t in rows),
                proposed=sum(t['prediction'] is not None for t in rows),
                wins=sum(t['wins'] for t in rows),compared=sum(t['compared'] for t in rows)))
    print(json.dumps(out,indent=1,allow_nan=False))


if __name__=='__main__':
    main()
