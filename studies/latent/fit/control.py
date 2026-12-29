"""Secondary cumulative estimation at matched total CPU, no test selection."""
import json
from pathlib import Path
import sys
from time import perf_counter, process_time
from run import generator, law, draw, sign, chosen, outer, score, audit, fingerprint, ResponseField, torch, N, timepair, SEEDS


@torch.no_grad()
def measure(seed, compressed, target, steps=None, tiny=False):
    start=process_time(),perf_counter()
    g=generator(seed)
    w=law(seed)
    moment=torch.zeros(4,64)
    counts=torch.zeros(4)
    k=0
    while True:
        b=draw(g,w)
        bit=b.feedback(b.cheap)
        moment.index_add_(0,b.query,outer(*b.pairs.unbind(2))*torch.where(bit,b.cheap,-b.cheap)[:,None])
        counts.index_add_(0,b.query,torch.ones_like(bit,dtype=torch.float))
        k+=1
        if (k>=steps if steps else timepair(start)[0]>=target):
            break
    m=(moment/counts[:,None]).view(4,8,8)
    if compressed:
        def proj(a):
            v=torch.linalg.svd(a.transpose(0,1).reshape(8,32),full_matrices=False).U[:,:3]
            return v@v.T
        m=proj(m)@m@proj(m.mT)
    reader=ResponseField('dense')
    reader.lift.weight.copy_(m.reshape(4,64))
    fit=timepair(start)
    n=512 if tiny else N
    hits=score(reader,w,seed,6,n)
    total=timepair(start)
    a=audit(reader,w,seed,6,n)
    assert hits==a[0]
    return dict(seed=seed,compressed=compressed,steps=k,train=fit,total=total,
                hits=hits,nominal=a,digest=fingerprint(reader))


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if len(sys.argv)>1:
        for r in map(json.loads,Path(sys.argv[1]).read_text().splitlines()):
            q=measure(r['seed'],r['compressed'],0,steps=r['steps'])
            assert all(q[x]==r[x] for x in ('steps','hits','nominal','digest'))
        print('control replay')
        return
    remain=[0.,0.]
    reserve=[.05,.05]
    for flag in (False,True):
        measure(500,flag,0,steps=10,tiny=True)
    for j,s in enumerate(SEEDS):
        for c in (False,True)[::1-2*(j%2)]:
            r=measure(s,c,2+remain[c]-reserve[c])
            remain[c]+=2.-r['total'][0]
            reserve[c]=r['total'][0]-r['train'][0]
            print(json.dumps(r,allow_nan=False),flush=True)


if __name__=='__main__':
    main()
