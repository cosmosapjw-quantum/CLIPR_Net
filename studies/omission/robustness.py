"""Seed-level sensitivity and cost accounting. No new model selection."""
from .recount import paired,D
import json, gzip
from itertools import product
from scipy.stats import t
import numpy as np

def main():
    out=[]
    for i,prefix in enumerate(['','second_','common_']):
        cfg=json.loads((D/(prefix+'lock.json')).read_bytes())
        summary={}
        cells={}
        arms=['direct','attention','revise'] if not i else ['local','unrestricted','product']
        for a in arms:
            rows=[]
            for s in cfg['seeds']:
                sizes=[]
                for n in ([9] if i==2 else [5,7]):
                    f=D/(prefix+'runs')/f'{s}_{n}_{a}.json.gz'
                    r=json.loads(gzip.decompress(f.read_bytes()))
                    v=np.array(r['rewards']).reshape(3,-1)
                    obs=(1+v.mean(1))/2
                    g=r['audit' if i else 'metrics'].get('gain',0)/cfg['states']
                    sizes.append([obs.mean(),g,*obs,r['cpu'],r['wall'],r['cpu']+r['diag' if i else 'diagnostic_cpu']])
                rows.append(sizes)
            cells[a]=np.array(rows)
        for a in arms[:-1]:
            for j,endpoint in enumerate(['score','gain','random','priority','line']):
                if a=='unrestricted' and j==1:
                    continue
                z=(cells[arms[-1]]-cells[a])[:,:,j].mean(1)
                flips=np.array(list(product([-1,1],repeat=len(z))))@z
                half=float(t.ppf(1-.025/3,len(z)-1)*z.std(ddof=1)/np.sqrt(len(z)))
                loo=(z.sum()-z)/(len(z)-1)
                summary[a+'_'+endpoint]=dict(contrast=z.tolist(),ci=paired(z),
                    plus=int((z>0).sum()),minus=int((z<0).sum()),
                    low_three=z.mean()-half,high_three=z.mean()+half,
                    symmetric_tail=float(np.mean(abs(flips)>=abs(z.sum())-1.e-12)),
                    loo=[loo.min(),loo.max()])
        for a in arms:
            x=cells[a]
            summary[a+'_bill']=x[:,:,5:].sum((0,1)).tolist()
        for k in range(x.shape[1]):
            h=np.array([np.quantile(cells[a][:,k,7],[.5,.9]) for a in arms])
            summary['with_diag_ratio_'+str(k)]=(h.max(0)/h.min(0)).tolist()
        out.append(summary)
    print(json.dumps(out,indent=2,allow_nan=False))

if __name__=='__main__':
    main()
