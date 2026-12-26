"""Development cost experiment. One CPU thread, fixed horizon and real wall cap.

The warm process charges scene generation, initialization, all releases,
updates, replay, evaluation, and extra diagnostics. Every policy reserves the
same fraction for its final decision. A deadline miss invalidates the budget
comparison, even if the offending task scored well.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import random
import time

import numpy as np
import torch
from torch import nn

from studies.arch.autonomous_roles import Direct, Roles, released, evaluate, update


class Quadratic(nn.Module):
    """Gauge-free alternative: all symmetric 2 x 2 forms for both contexts.

    If H = sum x_i x_i^T/(n-1) for centered x, the role model contracts
    A H A^T against a learned head. Cyclicity of trace puts all of that
    dependence in three entries of H. Separate heads subsume these forms.
    """

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2, 3, 2))
        self.bias = nn.Parameter(torch.zeros(2))

    def forward(self, x, c):
        y = x - x.mean(1, keepdim=True)
        h = y.transpose(1, 2) @ y / (y.size(1)-1)
        f = torch.stack([h[:, 0, 0], h[:, 0, 1], h[:, 1, 1]], dim=1)
        return (f[:, :, None] * self.weight[c]).sum(1) + self.bias


MODELS = dict(direct=Direct, roles=Roles, quadratic=Quadratic)


def trial(name, seed, overlap, null, budget_ms, rounds=160, batch=64, delay=2, n_test=2048):
    if not math.isfinite(budget_ms) or budget_ms <= 0:
        raise ValueError("invalid budget")
    start = time.perf_counter()
    train_end = start + .94 * budget_ms/1000
    torch.manual_seed(seed+3_000_000)
    model = MODELS[name]()
    opt = torch.optim.Adam(model.parameters(), lr=.025)
    history = []
    for arrival, issue, x, c, a, y in released(seed, overlap, rounds, batch, delay, null):
        if arrival != issue+delay:
            raise RuntimeError("bad release")
        history.append((x, c, a, y))
        update(model, opt, *history[-1])
    # Same number of unique actions. No wait loops or new labels.
    extra = 0
    while time.perf_counter() < train_end:
        update(model, opt, *history[extra % len(history)])
        extra += 1
    split = time.perf_counter()
    model.eval()
    result = evaluate(model, seed, overlap, n_test, null)
    end = time.perf_counter()
    elapsed = 1000*(end-start)
    return dict(model=name, seed=seed, overlap=overlap, null=null, train_reads=rounds*batch,
                delay_batches=delay, updates=rounds+extra, replay=extra,
                train_ms=1000*(split-start), total_ms=elapsed, budget_ms=budget_ms,
                missed=elapsed > budget_ms or split > train_end+.006*budget_ms/1000,
                **result)


def summarize(records):
    groups = defaultdict(dict)
    for r in records:
        key = r['overlap'], r['null'], r['seed']
        if r['model'] in groups[key]:
            raise ValueError("duplicate")
        groups[key][r['model']] = r
    if not groups or any(set(v) != set(MODELS) for v in groups.values()):
        raise ValueError("incomplete comparison")
    conditions = sorted(set(k[:2] for k in groups))
    seeds = {k[2] for k in groups}
    if len(groups) != len(conditions)*len(seeds):
        raise ValueError("missing seed")
    for field in ('train_reads','test_reads','delay_batches','budget_ms'):
        if len({r[field] for r in records}) != 1:
            raise ValueError("unequal "+field)
    out = []
    for rho, null in conditions:
        pairs = [groups[rho,null,s] for s in sorted(seeds)]
        time_ms = np.array([[p[m]['total_ms'] for m in MODELS] for p in pairs])
        if not np.isfinite(time_ms).all() or np.min(time_ms) <= 0:
            raise ValueError("invalid clock")
        q = np.quantile(time_ms,[.5,.9],axis=0)
        ratios = q.max(axis=1)/q.min(axis=1)
        misses = sum(int(r['missed'] or r['total_ms'] > r['budget_ms']) for p in pairs for r in p.values())
        ok = bool(len(pairs)>=3 and not misses and ratios[0]<=1.05 and ratios[1]<=1.10)
        out.append(dict(overlap=rho,null=null,n=len(pairs),median_ratio=ratios[0],p90_ratio=ratios[1],
                        misses=misses, matched=ok,
                        means={m:{k:float(np.mean([p[m][k] for p in pairs])) for k in
                                  ('accuracy','updates','total_ms')} for m in MODELS}))
    return out


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--budget-ms',type=float,default=300.)
    cli.add_argument('--count',type=int,default=6)
    args=cli.parse_args()
    if args.count<1:
        cli.error("count must be positive")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for name in MODELS:
        trial(name,26012100,.4,False,3.,rounds=2,n_test=64)
    seeds=list(range(26012701,26012701+args.count))
    conditions=[(0.,False),(.7,False),(1.,False),(0.,True)]
    cases=[(s,r,n) for s in seeds for r,n in conditions]
    random.Random(26012001).shuffle(cases)
    rows=[]
    for j,(s,r,n) in enumerate(cases):
        for i in range(3):
            name=list(MODELS)[(i+j)%3]
            rows.append(trial(name,s,r,n,args.budget_ms))
    print(json.dumps(dict(scope="unlocked CPU budget pilot", promotion_allowed=False,
                          torch_version=str(torch.__version__), rows=rows, summary=summarize(rows)),
                     allow_nan=False,sort_keys=True))


if __name__ == "__main__":
    main()
