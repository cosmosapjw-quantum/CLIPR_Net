"""Post-run finite-board audit. Host rounding may change tied opening decisions."""
from experiment_value import HERE, train, a, g, np
import json
rows={}
diffs={}
for seed in a.SEEDS:
    env=a.load(seed)
    p,q,v=env
    m,fit,_=train(seed,env)
    states=a.TEST
    gap=np.abs(np.array(p)-np.array(q)).sum(1)
    labels=gap>np.quantile(gap[a.TRAIN],.75)
    selected=m(a.X[states])[0].argmax(1).numpy()
    scores=[]
    for j in range(3):
        z,_=a.play(seed,'audit',env,states,np.full(len(states),j))
        scores.append(z[:,2])
    rows[str(seed)]=np.column_stack((states,labels[states],selected,*scores)).astype(np.int16)
    with np.load(a.HERE/'results'/'records.npz') as logs:
        k=logs[f'{seed}.R_final'][:,1]
        old=logs[f'{seed}.R_final'][:,2]
        diffs[seed]=dict(train_result=int((fit[:,2]!=logs[f'{seed}.uniform'][:,2]).sum()),
                         learned_splits=int((selected!=k).sum()),
                         prior_split_outcome=int((np.choose(k,scores)!=old).sum()))
    print(seed, diffs[seed],flush=True)
np.savez_compressed(HERE/'after.npz',**rows)
(HERE/'comparison.json').write_text(json.dumps(diffs,indent=2)+'\n')
