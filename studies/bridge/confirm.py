"""Fresh six-seed comparison after the initial time mismatch. CPU only."""
import sys
import json
import torch
from run import run, baseline

if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    # No primary seed or world enters selection. Only first-panel CPU times
    # were used to predict calibration/evaluation time before the fresh run.
    cost = {'direct':.34862,'transport':.19938}
    remainder = {k:0. for k in cost}
    for k in cost:
        run(7,k,0,steps=12,small=True)
    for j,s in enumerate(range(74400,74406)):
        for k in ('transport','direct')[::1-2*(j%2)]:
            budget = 4. + remainder[k]
            res = run(s,k,budget,reserve=cost[k],project=True)
            remainder[k] = budget - res['times'][-1][0]
            res['budget'] = budget
            print(json.dumps(res, allow_nan=False),flush=True)
        print(json.dumps(baseline(s)),flush=True)
    print(remainder,file=sys.stderr)
