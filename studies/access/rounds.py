"""Out-of-length transfer. One cache per fitted policy, same four paid reads."""
from pathlib import Path
import json, gzip, sys
import torch
from contrast import Contrast
from collision import gen, perm, world, D, L, IX, P, read
from search import clock, since


def draw(g,b=128):
    cues=torch.randint(2,(4,b),generator=g)
    shifts=torch.randint(L,(4,b,1),generator=g)
    words=world[cues[...,None],(IX+shifts)%L]
    q=torch.randint(D,(b,),generator=g)
    maps=perm(g,D,b*3).reshape(3,b,D)
    signs=(perm(g,D,b)<D//2).long()*2-1
    answer=q
    for h in range(3):
        answer=read(maps[h],P[cues[h],answer])
    return (q,words),(*maps,signs),read(signs,P[cues[3],answer])


def choose(net,public,cells,r):
    q,x=public
    assert r in (1,2,3,4)
    obs={}
    rows={}
    # Only committed addresses are gathered. No result from the current round
    # can change another address in the same round.
    for j in range(r):
        for h in range(j,4,r):
            if h==0 or j:
                rows[h]=net(x[h],q if h==0 else obs[h-1]).argmax(-1)
            else:
                rows[h]=torch.zeros_like(q)
        for h in range(j,4,r):
            obs[h]=read(cells[h],rows[h])
    y=obs[3]
    for h in range(r,4,r):
        expected=net(x[h],obs[h-1]).argmax(-1)
        y=torch.where(expected==rows[h],y,-y)
    return y


@torch.no_grad()
def main(path):
    torch.set_num_threads(1)
    results=[]
    for seed in range(1639900,1639908):
        torch.manual_seed(seed)
        m=Contrast('triple')
        f=path/('contrast.triple%d.json.gz'%seed)
        s=json.loads(gzip.decompress(f.read_bytes()))
        m.load_state_dict({k:torch.tensor(s[k],dtype=v.dtype) for k,v in m.state_dict().items()})
        m.eval()
        # Check ALL 24 shifted words x 8 names before interpreting the bound.
        q=torch.arange(D)
        for c in (0,1):
            for j in range(L):
                assert torch.equal(m(world[c].roll(j).expand(D,L),q).argmax(-1),P[c])
        for k in range(4):
            r=1+(k+seed)%4
            g=gen(seed+65119)
            n=hits=0
            t=clock()
            while True:
                public,cells,correct=draw(g)
                score=int((choose(m,public,cells,r)==correct).sum())
                cost=since(t)
                if max(cost)>.24:
                    break
                hits+=score
                n+=len(correct)
                if n==4096:
                    prefix=hits
            assert n>=4096
            results.append(dict(seed=seed,r=r,correct=hits,count=n,head=prefix,cost=cost))
    print(json.dumps(results,indent=1))


if __name__=='__main__':
    main(Path(sys.argv[1]))
