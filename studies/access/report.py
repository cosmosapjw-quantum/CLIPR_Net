"""Reconstruct both cost and effect estimates from the archived experiments."""
import json,sys,statistics
from pathlib import Path
from statistics import mean
from bounds import audit
from check_az import check

def read(p):
    return json.loads(Path(p).read_text())

def main(quartz):
    check(read('az.json'))
    out={'exact':audit()}
    assert out['exact']['differing']==24
    for name in ['learn','hidden','contrast']:
        d=read(name+'.json')
        rows=d.get('results',d.get('rows'))
        assert len(rows)==(32 if name=='hidden' else 24)
        kinds=sorted({r['kind'] for r in rows})
        out[name]={}
        for k in kinds:
            a=[r for r in rows if r['kind']==k]
            assert len({r['seed'] for r in a})==len(a)==8
            for r in a:
                assert r['updates']==r['issued']-2 and 'early' in r
                for p in ('static','live'):
                    assert len(r[p]['head'])==(32 if name=='learn' else 16)
                assert max(r.get('time',r.get('seconds')))>=d['train']
            def raw(x,z):
                return x[z]['8'] if name=='learn' else x[z]
            e={s:sum(raw(r,'end')[s] for r in a) for s in raw(a[0],'end')}
            if name!='hidden' or k=='triple':
                assert e['live']==32*d['batch']*8
            if name!='learn':
                assert e['shift_errors']==0
            x=dict(n=a[0].get('parameters',a[0].get('n')),updates=mean(r['updates'] for r in a),
                   common=e,early=sum(raw(r,'early')['live'] for r in a))
            for p in ('static','live'):
                times=[[r.get('time',r.get('seconds'))[i]+r[p].get('cost',r[p].get('seconds'))[i]
                        for i in [0,1]] for r in a]
                scores=[r[p]['wins']/r[p]['batches']/d['batch'] for r in a]
                x[p]=dict(batches=mean(r[p]['batches'] for r in a),score=mean(scores),
                          stdev=statistics.stdev(scores),clocks=list(map(mean,zip(*times))),
                          common_prefix=sum(sum(r[p]['head']) for r in a))
            out[name][k]=x
        out[name]['ratio']=[max(t)/min(t) for t in zip(*(v['live']['clocks'] for v in out[name].values()))]
    data=read('interventions.json')
    assert len(data)==24
    assert all(v['lags']==[1,3] for k,v in data.items() if 'triple' in k)
    vals=[list(map(sum,zip(*(v['paired'] for k,v in data.items() if model in k))))
          for model in ('conv','triple','field')]
    assert vals[0]==vals[1]==vals[2]
    a,b,c,d=vals[0]
    out['interventions']=dict(counts=vals[0],delta=(a-b-c+d)/32768)
    out['transfer']=[]
    x=read('rounds.json')
    t={v['seed']:v['time'] for v in read('contrast.json')['rows'] if v['kind']=='triple'}
    for r in range(1,5):
        u=[v for v in x if v['r']==r]
        assert len(u)==len({v['seed'] for v in u})==8
        out['transfer'].append(dict(r=r,head=sum(v['head'] for v in u),
            accuracy=mean(v['correct']/v['count'] for v in u),batches=mean(v['count']/128 for v in u),
            clocks=[mean(v['cost'][i]+t[v['seed']][i] for v in u) for i in [0,1]]))
    q=read(Path(quartz)/'tools/access/evidence/summary.json')
    assert q['games']==576
    out['quartz']={}
    for k,cell in q['cells'].items():
        out['quartz'][k]={}
        for n,v in cell['comparisons'].items():
            w,d,l=v['strict_wdl']
            assert w+d+l==96 and v['score']==(w+.5*d)/96 and v['matched']
            for a in v['cost'].values():
                assert a['total_ratio']<=1.05 and a['mean_ratio']<=1.10
                for i,u in enumerate(a['full']):
                    assert abs(u-a['base']-a['service'][i]-a['calibration'][i])<1e-8
            out['quartz'][k][n]=dict(wdl=[w,d,l],interval=v['ci'],cpu=v['cost']['cpu']['full'],wall=v['cost']['wall']['full'])
    print(json.dumps(out,indent=1))

if __name__=='__main__':
    main(sys.argv[1])
