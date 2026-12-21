"""Check release timing, pulse score replay and paired contrasts from GPU measurements."""
from pathlib import Path
from itertools import product
import numpy as np
import json
from board import B,T,D,Env

ROOT=Path(__file__).resolve().parent
MODES=['P','Log','Gain','Toll']
THRESHOLD={'Gain':0.,'Toll':.005}
SEEDS=[521,522,523]


def replay(x,deck):
    mode = x['mode']
    assert x['probes']==4096 == int(deck['probe'].sum())
    assert 0<=x['wins']<=B*T and x['dt']>0
    fit = x['training']
    assert fit['P']>0 and fit['F']>0
    cost=fit['P'] + (fit['F'] if mode!='P' else 0)
    assert abs(x['total'] - cost - x['dt']) < 1e-9
    flags=x['flags']
    assert len(flags)==T and all(bit in (0,1) for bit in flags)
    log=x['log']
    if mode in THRESHOLD:
        assert [k[0] for k in log]==list(range(0,T,8))
        for tr,n,diff,nonzero,terms in log:
            assert n==int(deck['probe'][tr].sum())
            assert 0<=nonzero<=diff<=n and abs(terms)<=diff+9*nonzero
        expected=[]
        for t in range(T):
            w=[(tr,n,score) for tr,n,_,_,score in log if tr+D<=t]
            expected.append(int(sum((.96**(w[-1][0]-tr))*(score-THRESHOLD[mode]*n)
                                    for tr,n,score in w)>0))
        assert flags==expected
    elif mode=='P':
        assert sum(flags)==0 and x['changes']==0 and not log
    else:
        assert all(flags[::8]) and not log
    calls=[bit or (mode in THRESHOLD and t%8==0) for t,bit in enumerate(flags)]
    assert sum(calls)==x['calls'] and sum(flags)==x['enabled']
    assert sum(bit and not prev for bit,prev in zip(calls,[0]+calls))==x['starts']
    assert 0<=x['changes']<=sum(B-int(deck['probe'][t].sum()) for t,on in enumerate(flags) if on)


def audit(rows):
    env=Env()
    assert len(rows)==48
    data={(x['seed'],x['test'],x['mode']):x for x in rows}
    for s,i in product(SEEDS,range(4)):
        test=50000+10*s+i
        deck=env.deck(test,2)
        for mode in MODES:
            x=data[s,test,mode]
            assert x['training']==data[s,test,'P']['training']
            replay(x,deck)
    print('Validated 48 episodes including 6144 pre-call flags based on delayed pulse scores.')
    print('Training cost by fit (P, F)',[(s, *(round(data[s,50000+10*s,'P']['training'][k],5)
                                           for k in ['P','F'])) for s in SEEDS])
    order=['wins','calls','starts','enabled','changes','dt','total']
    stats={}
    for mode in MODES:
        group=[data[s,50000+10*s+i,mode] for s,i in product(SEEDS,range(4))]
        vals=np.array([[x[k] for k in order] for x in group])
        vals[:,0]*=100/(B*T)
        stats[mode]=vals.reshape(3,4,-1).mean(1)
        print(mode,dict(zip(['win_percent']+order[1:],map(float,vals.mean(0).round(6)))))
        print('win percent, calls, elapsed, training included by fit')
        print(stats[mode][:,[0,1,5,6]].round(6))
        if mode in THRESHOLD:
            print('pulse probes, disagreements, residual terms with nonzero weight',
                  np.array([k[1:4] for x in group for k in x['log']]).sum(0))
    for a,b in [('Log','P'),('Gain','P'),('Gain','Log'),('Toll','P'),('Toll','Log'),('Toll','Gain')]:
        delta=(stats[a]-stats[b])[:,[0,1,5,6]]
        center=delta.mean(0)
        width=4.30265272975*delta.std(0,ddof=1)/np.sqrt(3)
        print(a,'-',b,'mean, descriptive paired t2 intervals across training seeds')
        print(np.stack([center,center-width,center+width],1).round(6))


if __name__=='__main__':
    audit(json.loads((ROOT/'gpu.json').read_text())['runs'])
