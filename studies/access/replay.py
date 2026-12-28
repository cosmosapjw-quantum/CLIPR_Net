"""Recheck every trained hidden-context fit and archive only weights. CPU only."""
import json,sys,gzip
from pathlib import Path
import torch
import collision as c
import contrast
from search import gen,read

@torch.no_grad()
def paired(net,s):
    # Independent test stream. When concealed, substitute the reference word.
    g=gen(s+51801)
    counts=[0]*4
    for _ in range(32):
        w=c.scene(g)
        (a,b,q),path,y,_=w
        t=c.target(w)[0]
        for k in range(4):
            out=c.choose(net,(a if k&2 else c.world[0].expand_as(a),
                              b if k&1 else c.world[0].expand_as(b),q),path,y)[0]
            counts[k]+=int((out==t).sum())
    return counts

def protocol_test():
    model=c.Router('field')
    g=gen(101)
    a=c.scene(g)
    public,path,y,h=a
    # One sign can influence the reported bit. Perturb every other stored sign.
    # No intermediate target address may affect an action.
    now=c.issue(model,a,gen(7),False)
    changed=c.issue(model,(public,path,y,1-h),gen(7),False)
    assert torch.equal(changed[-1],now[-1]) and torch.equal(changed[1],now[1])
    rng=gen(7)
    i,_=c.sample(model(public[0],public[2]),rng)
    j,_=c.sample(model(public[1],read(path,i)),rng)
    mod=-y.clone()
    mod.scatter_(1,j[:,None],read(y,j)[:,None])
    path2=path.roll(1,1)
    path2.scatter_(1,i[:,None],read(path,i)[:,None])
    r=c.issue(model,(public,path2,mod,h),gen(7),False)
    assert torch.equal(now[-1],r[-1]) and torch.equal(now[1],r[1])
    delay=c.Delayed()
    assert delay.submit(a,False,now) is None
    assert delay.submit(a,False,r) is None
    assert torch.equal(delay.submit(a,False,r)[-1],(now[-1]==c.target(a)[0]).float())

def main(source,dest):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    protocol_test()
    dest.mkdir(exist_ok=True,parents=True)
    reports={}
    for fname,constructor in [('hidden',c.Router),('contrast',contrast.Contrast)]:
        data=json.loads((source/(fname+'.json')).read_text())
        for r in data['rows']:
            kind,s=r['kind'],r['seed']
            torch.manual_seed(s)
            m=constructor(kind)
            key=f'{fname}.{kind}{s}'
            path=source/(fname+'.json.'+kind+str(s)+'.pt')
            file=dest/(key+'.json.gz')
            if path.exists():
                state=torch.load(path,weights_only=True,map_location='cpu')
                packed=json.dumps({k:v.tolist() for k,v in state.items()},allow_nan=False).encode()
                file.write_bytes(gzip.compress(packed,mtime=0))
            data=json.loads(gzip.decompress(file.read_bytes()))
            state2={k:torch.tensor(data[k],dtype=v.dtype) for k,v in m.state_dict().items()}
            if path.exists():
                assert all(torch.equal(state[k],v) for k,v in state2.items())
            m.load_state_dict(state2)
            m.eval()
            assert c.probe(m,s)==r['end']
            if fname=='contrast':
                assert m.scale>0
                row=dict(index=m.index,scale=float(m.scale),paired=paired(m,s))
                if kind=='triple':
                    row['lags']=m.offsets.tolist()
                reports[key]=row
    print(json.dumps(reports,indent=1))

if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
