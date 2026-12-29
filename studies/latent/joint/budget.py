"""Actual combined CPU budget. No feedback from a timed evaluation is used in training."""
from stream import (source, targets, execute, READERS, ResponseField, outer, law, generator, draw,
                    sign, chosen, torch, perf_counter, process_time, rotate, fingerprint, json,
                    sys, ROOT, records)
from audit import interval
from statistics import mean

ARMS=[(k,m) for k in READERS for m in ('always','recent','adaptive')]
W=range(93100,93106)
PANELS=['reverse','brief']


def elapsed(t):
    return [process_time()-t[0],perf_counter()-t[1]]


def study(s,k,m,data,limit,iters=None):
    start=process_time(),perf_counter()
    torch.manual_seed(s+600000)
    w,g=law(s),generator(s)
    est=k=='compressed'
    net=ResponseField('dense' if est else k)
    if est:
        raw=torch.zeros(4,64)
        count=torch.zeros(4)
    else:
        opt=torch.optim.Adam(net.parameters(),lr=.006)
    step=0
    while True:
        b=draw(g,w)
        if est:
            d=b.cheap
        else:
            logits=chosen(net(b.pairs),b.query)
            d=sign(logits.detach())
        label=torch.where(b.feedback(d),d,-d)
        if est:
            raw.index_add_(0,b.query,outer(*b.pairs.unbind(2))*label[:,None])
            count.index_add_(0,b.query,torch.ones_like(d))
        else:
            opt.zero_grad(set_to_none=True)
            torch.nn.functional.softplus(-label*logits).mean().backward()
            opt.step()
        step+=1
        if (step>=iters if iters else process_time()-start[0]>=limit):
            break
    if est:
        with torch.no_grad():
            a=(raw/count.clamp_min(1)[:,None]).view(4,8,8)
            def proj(x):
                u=torch.linalg.svd(x.transpose(0,1).reshape(8,32),full_matrices=False).U[:,:3]
                return u@u.T
            net.lift.weight.copy_((proj(a)@a@proj(a.mT)).reshape(4,64))
    net.eval()
    fit=elapsed(start)
    out={}
    total=fit.copy()
    for panel,(x,j,r,y,end) in data.items():
        row=execute(s,net,x,j,r,y,m,end)[0]
        total=[a+b for a,b in zip(total,row['times'])]
        out[panel]={a:row[a] for a in ('hits','total','calls','trace')}
    return dict(seed=s,reader=k,mode=m,steps=step,times=total,fit=fit,weight=fingerprint(net),**out)


def sample(s):
    x,j,r,t,u=source(s)
    return {p:(x,j,r,*targets(p,j,r,t,u)) for p in PANELS}


def measure(replay=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    prev=iter(records(replay)) if replay else None
    debt=dict.fromkeys(ARMS,0.)
    reserve=dict.fromkeys(ARMS,.25)
    d=sample(600)
    for k,m in ARMS:
        study(600,k,m,d,0,5)
    for i,s in enumerate(W):
        data=sample(s)
        for a in rotate(ARMS,4*i):
            r=next(prev) if replay else {}
            x=study(s,*a,data,max(.1,1.5+debt[a]-reserve[a]),r.get('steps'))
            debt[a]+=1.5-x['times'][0]
            reserve[a]=x['times'][0]-x['fit'][0]
            if replay:
                assert all(x[k]==r[k] for k in x if k not in ('times','fit'))
            else:
                print(json.dumps(x,allow_nan=False),flush=True)
    if replay:
        assert next(prev,None) is None
        print('54 combined fits reproduced')


def summarize():
    rows=records(ROOT/'cost.jsonl')
    D={(r['seed'],r['reader'],r['mode']):r for r in rows}
    assert len(D)==len(rows)==54
    def accuracy(r,p):
        return r[p]['hits']*100/r[p]['total']
    results={}
    for k,m in ARMS:
        v=[D[s,k,m] for s in W]
        cpu,wall=map(sum,zip(*(r['times'] for r in v)))
        z=results[k+'_'+m]=dict(cpu=cpu,wall=wall,train=sum(r['fit'][0] for r in v),
            within=abs(cpu/9-1)<=.02,steps=sum(r['steps'] for r in v))
        for p in PANELS:
            z[p]=mean(accuracy(r,p) for r in v)
            if m=='adaptive':
                for other in ['always','recent']:
                    z[p+'_vs_'+other]=interval([accuracy(r,p)-accuracy(D[s,k,other],p)
                                                 for s,r in zip(W,v)])
    print(json.dumps(results,indent=1,allow_nan=False))


if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['--summary']:
        summarize()
    else:
        measure(ROOT/'cost.jsonl' if sys.argv[1:]==['--replay'] else None)
