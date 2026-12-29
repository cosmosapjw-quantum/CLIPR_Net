"""Post-design timing sensitivity. Same rolling answers with a 256 x 28 lookup."""
import json
from statistics import median
from run import *
from aggregate import ci


def benchmark(tmp):
    code=(HERE.parents[2]/'extensions/discovery/src/clipr_discovery/diagnostic.cpp').read_text()
    old='m[j-1]+=edges.vote(j,x)*y-edges.vote(j,ring[p])*targets[p];'
    new='m[j-1]+=products[x][j-1]*y-products[ring[p]][j-1]*targets[p];'
    assert code.count(old)==1
    lookup="""const auto products=[] {
        array<Stats,256> a{};
        for(int x=0;x<256;x++)for(int j=1;j<=28;j++)a[x][j-1]=edges.vote(j,x);
        return a;
    }();
    """
    path=tmp/'accelerated.cpp'
    path.write_text(code.replace(old,new).replace('struct Event',lookup+'struct Event'))
    so=tmp/'accelerated.so'
    subprocess.run(['g++','-std=c++17','-fPIC','-shared','-O3',str(path),'-o',str(so)],check=True)
    fn=ct.CDLL(str(so)).scan
    fn.argtypes=compile_lib(tmp/'original.so').argtypes
    fn.restype=None
    rows=list(map(json.loads,open('fixed.jsonl')))
    values=[]
    for seed in SEEDS:
        sim=World(seed)
        x,laws=task(sim,seed)
        cfg,_,_=fit(sim,seed,'moment',clock(),0,384)
        out=np.empty((5,N,T),np.uint32)
        rng=np.random.default_rng(5812+seed)
        modes=['rolling','error','select','full','info','random','top']
        record={k:[] for k in modes}
        for rep in range(10):
            for k in rng.permutation(modes):
                begin=clock()
                execute(fn,cfg,k,x,laws,out)
                end=clock()
                if not rep:
                    expected=next(r for r in rows if r['seed']==seed and r['mode']==k and r['kind']=='moment')
                    assert expected['trace']==sha(out)
                else:
                    record[k].append(((end-begin)*1e3).tolist())
        values.append(record)
    def time(k,i):
        return [median(l[i] for l in r[k]) for r in values]
    result={'data':values,'summary':{}}
    for k in modes:
        q=result['summary'][k]={}
        for i,m in enumerate(('cpu','wall')):
            t=time(k,i)
            q[m]=ci(t)
            q[m+'_diff_select']=ci([a-b for a,b in zip(time('select',i),t)])
    print(json.dumps(result,indent=1))

if __name__=='__main__':
    init()
    with tempfile.TemporaryDirectory() as tmp:
        benchmark(Path(tmp))
