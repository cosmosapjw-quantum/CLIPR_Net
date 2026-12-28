"""Recount game outcomes and calculate two-ply gain using a separate line scanner."""
import json,gzip,sys
from pathlib import Path
import numpy as np
from scipy.stats import sem,t
from .boards import audit_states,rival
D=Path(__file__).resolve().parents[2]/'production/omission'
ARMS=('direct','attention','revise')

def win(b,i,n):
    y,x=divmod(i,n)
    for dy,dx in [(0,1),(1,0),(1,1),(-1,1)]:
        z=1
        for step in (1,-1):
            u,v=y+step*dy,x+step*dx
            while 0<=u<n and 0<=v<n and b[n*u+v]==b[i]:
                z+=1
                u+=step*dy;v+=step*dx
        if z>=4:return True
    return False

def two(b,n):
    b=b.tolist()
    legal=[i for i,c in enumerate(b) if not c]
    threats=set()
    for i in legal:
        b[i]=-1
        if win(b,i,n):threats.add(i)
        b[i]=0
    z=[-2]*len(b)
    for i in legal:
        b[i]=1
        z[i]=1 if win(b,i,n) else -int(bool(threats-{i}))
        b[i]=0
    return z

def replay(moves,results,seed,n,pairs):
    k=n*n
    assert len(moves)==len(results)==pairs*6
    rng=np.random.default_rng(seed+1001)
    op=rng.random((pairs,k)).argsort(1)[:,:2]
    for i,(row,r) in enumerate(zip(moves,results)):
        assert len(row)==k and row[:2]==list(op[(i//2)%pairs])
        b=[0]*k
        done=False
        z=0
        for j,m in enumerate(row):
            if done:
                assert m==-1
                continue
            assert 0<=m<k and b[m]==0
            b[m]=(-1)**j
            if win(b,m,n):
                z=b[m]*(-1)**(i%2)
                done=True
        assert z==r
    m=len(results)
    paths=np.array(moves)
    b=np.zeros((m,k),np.int8)
    for j in range(k):
        ix=np.where(paths[:,j]>=0)[0]
        if j>=2:
            noise=rng.random((m,k))
            for mode in range(3):
                jj=ix[(ix%2!=j%2)&(ix//(2*pairs)==mode)]
                if len(jj):
                    assert np.array_equal(paths[jj,j],rival(b[jj],n,mode,noise[jj]))
        b[ix,paths[ix,j]]=1
        b[ix]*=-1

def paired(x):
    a=x.mean()
    h=t.ppf(.975,len(x)-1)*sem(x)
    return [float(a),float(a-h),float(a+h)]
def verify(folder,plan):
    if not __debug__:raise RuntimeError("enable assertions")
    ns=plan['states']
    ps=plan['pairs']
    rows=[]
    assert len(list(folder.glob('*.json.gz')))==6*len(plan['seeds'])
    for s in plan['seeds']:
        for n in (5,7):
            seed=s+10000*n
            b=audit_states(n,ns,seed+7001)
            q=np.array([two(row,n) for row in b])
            idx=np.arange(ns)
            for arm in ARMS:
                with gzip.open(folder/f'{s}_{n}_{arm}.json.gz') as f:r=json.load(f)
                assert (r['n'],r['seed'],r['arm'])==(n,seed,arm)
                assert 0<r['shared']<r['training']<r['cpu'] and np.isclose(r["training"]+r["arena"]+r["probe"],r["cpu"])
                assert r["steps"]>0 and r["training"]>=plan["seconds"]-plan["reserve"][str(n)][arm]
                replay(r['moves'],r['rewards'],seed,n,ps)
                sel=np.array(r['candidates'])
                assert sel.shape==(ns,4) and sel.min()>=0 and sel.max()<n*n
                assert (b[idx[:,None],sel]==0).all() and (np.diff(np.sort(sel[:,:3],1),axis=1)>0).all()
                a,d,e,f=sel.T
                assert ((a==f)|(d==f)|(e==f)).all()
                if arm=='direct':
                    base=sel[:,:2].copy()
                    ck=r['old']
                    replay(r['checks']['base_moves'],r['checks']['base_games'],seed,n,ps)
                assert r['old']==ck and np.array_equal(sel[:,:2],base)
                old=np.maximum(q[idx,a],q[idx,d])
                best=q.max(1)
                new=q[idx,e]
                chosen=q[idx,f]
                gain=np.maximum(0,new-old)
                vals=[best-old,gain,e==f,chosen-q[idx,a],(chosen>old)&(e==f),chosen<q[idx,a],best-chosen]
                keys=['room','gain','outsider','selected_gain','rescue','harm','loss']
                assert dict(zip(keys,[int(z.sum()) for z in vals]))==r['metrics']
                r.update({k:v.mean() for k,v in zip(keys,vals)})
                r["score"]=(1+np.mean(r["rewards"]))/2
                rows.append(r)
    def tab(n,arm):
        return [r for r in rows if r["n"]==n and r["arm"]==arm]
    def row(n,a):
        rr=tab(n,a)
        obj={k:float(np.mean([r[k] for r in rr])) for k in ["shared","steps","training","cpu","wall","diagnostic_cpu","arena","probe","score",*keys]}
        obj["params"]=rr[0]["params"]
        obj["vs"]=((1+np.array([r["rewards"] for r in rr]).reshape(-1,3,2*ps).mean((0,2)))/2).tolist()
        for k in ('cpu','wall'):
            obj[k+"_median"],obj[k+"_p90"]=np.quantile([r[k] for r in rr],[.5,.9]).tolist()
        if a=="direct":
            obj["incumbent_score"]=(1+np.mean([r["checks"]["base_games"] for r in rr]))/2
        if a=="revise":
            obj["controls"]={k:[sum(r['checks'][k][p] for r in rr)/len(rr)/ns for p in ('gain','changed','selected_gain')] for k in ('off','once','permute','cached')}
            for k in ("tv","interaction_participation"):
                obj[k]=np.mean([r['checks'][k] for r in rr])
        return obj
    tables={str(n):{a:row(n,a) for a in ARMS} for n in (5,7)}
    ratios={}
    for n,z in tables.items():
        ratios[n]={}
        for k in ("cpu","wall"):
            costs=np.array([[x[k+"_median"],x[k+"_p90"]] for x in z.values()])
            ratios[n][k]=(costs.max(0)/costs.min(0)).tolist()
    ok={k:all(r[k][0]<=plan["median_ratio"] and r[k][1]<=plan["p90_ratio"] for r in ratios.values()) for k in ("cpu","wall")}
    misses=sum(x["cpu"]>plan["cpu_cap"] for x in rows)
    ok["cpu"]=ok["cpu"] and misses==0
    def series(k,a):
        return np.mean([[r[k] for r in tab(n,a)] for n in (5,7)],axis=0)
    comparisons={a:{k:paired(series(k,"revise")-series(k,a)) for k in ["score",*keys]} for a in ARMS[:2]}
    return dict(models=len(rows),games=len(rows)*6*ps,incumbent_games=len(rows)*2*ps,positions=ns*len(rows)//3,
                elapsed=sum(r["wall"] for r in rows),total_cpu=sum(r["cpu"] for r in rows),
                sizes=tables,ratios=ratios,eligible=ok,cap_misses=misses,delta_vs=comparisons,
                joint_success=bool(ok["cpu"] and all(comparisons['direct'][k][1]>0 for k in ("gain","score"))))

if __name__=="__main__":
    print(json.dumps(verify(Path(sys.argv[1]) if len(sys.argv)>1 else D/'runs',json.loads((D/'lock.json').read_text())),allow_nan=False,indent=2))
