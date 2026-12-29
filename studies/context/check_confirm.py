import json
from pathlib import Path
from audit import distribution
from certificate import verify_model, STATES, answer, target

def constructive(s):
    bits=[answer(s,(0,d,0)) for d in range(3)]
    four=answer(s,(1,1 if bits[0] else 2,0))
    five=answer(s,(1,0,0))
    u,=[d for d in range(3) if bits[d] and not bits[(d-1)%3]]
    six=answer(s,(2,(u+1)%3,0))
    return u,(1-bits[(u+1)%3],1-(five if u==2 else four),1-six)

def main():
    verify_model()
    assert all(constructive(s)==s for s in STATES)
    data=[json.loads(l) for l in Path(__file__).with_name("confirm.jsonl").read_text().splitlines()]
    result={}
    models=['direct','frozen','learned','pair-prior']
    rows={m:[d for d in data if d['model']==m] for m in models}
    for m,r in rows.items():
        assert [u['seed'] for u in r]==list(range(32110,32116))
        result[m]=dict(cpu=sum(d['elapsed'][0] for d in r),wall=sum(d['elapsed'][1] for d in r),
                       steps=sum(d.get('steps',0) for d in r),
                       **{k:sum(d['results'][k] for d in r) for k in r[0]['results']})
    for group in zip(*rows.values()):
        for k in ['empty','address','new']:
            assert len(set(d['results'][k] for d in group))==1
    for m,b in [('learned','direct'),('learned','frozen'),('frozen','direct')]:
        result[m+'-'+b]=distribution([100*(x['results']['missing']-y['results']['missing'])/
                  x['results']['empty'] for x,y in zip(rows[m],rows[b])])
    for k in ('cpu','wall'):
        t=[result[m][k] for m in models[:3]]
        result[k+'_ratio']=max(t)/min(t)
    return result

if __name__=='__main__':
    assert __debug__
    print(json.dumps(main(),indent=1,allow_nan=False))
