"""Online pre-query gate. The only outcomes passed to the learner are delayed single bits."""
import collections
import hashlib
import json
import lzma
from pathlib import Path
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent/'azsleep').is_dir() else HERE.parent/'prior'
sys.path.insert(0, str(ROOT / 'azsleep'))
from experiment import train, a, g, torch, N, M, B

MODES = ['six', 'all', 'high', 'pooled', 'conditional']
LIMIT = 1.5

def choose(mode, group, perm, recent):
    """Return selected row ids; no allocator outputs available at this point."""
    if mode == 'six':
        return np.empty(0, dtype=int)
    if mode == 'all':
        return np.arange(N)
    if mode == 'high':
        active = group.astype(bool)
    else:
        total = sum(recent, start=np.zeros(2, dtype=int))
        active = (total[group] > 0 if mode == 'conditional'
                  else np.full(N, total.sum() > 0))
    active[perm[:M]] = True
    active[perm[M:2*M]] = False
    return np.flatnonzero(active)

def resolve(first, last, p, q, states, splits, swap):
    # Only this environment can see the hidden order of opening priors.
    left, right = (q, p) if swap else (p, q)
    out = np.empty(N, dtype=np.int8)
    for i, (s, j) in enumerate(zip(states, splits, strict=True)):
        s = int(s)
        k = 3 * (int(j) + 1)
        _, l = first(s, left[s], 12-k)
        _, r = first(s, right[s], k)
        counts = [x+y for x, y in zip(l, r)]
        out[i] = g.play(last, s, counts.index(max(counts)))
    return out

def run(seed, mode):
    t0 = time.process_time()
    w0 = time.perf_counter()
    env = a.load(seed)
    p, q, v = env
    if mode != 'six':
        model, _, _ = train(seed, env)
    tree, tail = g.Search(p, v), g.Search(p, v)
    monitor = mode in ('high', 'conditional', 'pooled')
    stratified = mode in ('high', 'conditional')
    g0 = time.process_time()
    if stratified:
        size = np.abs(np.array(p)[a.TRAIN] - np.array(q)[a.TRAIN]).sum(1)
        threshold = np.quantile(size, .75)
        px, qx = np.array(p), np.array(q)
    gate = time.process_time() - g0
    routed = 0.
    pending = collections.deque()
    recent = collections.deque(maxlen=6)
    history = []
    digest = hashlib.sha256()
    rng = np.random.default_rng(seed + 319800)
    prep = time.process_time()-t0
    for block in range(B):
        states, perm = rng.choice(a.TEST, N), rng.permutation(N)
        start = time.process_time()
        if pending and pending[0][0] == block:
            _, groups, y = pending.popleft()
            if mode in ('conditional','pooled'):
                signed = y.copy()
                signed[M:] *= -1
                recent.append(np.bincount(groups, weights=signed, minlength=2).astype(int))
        group = np.zeros(N, dtype=int)
        if stratified:
            group = (np.abs(px[states]-qx[states]).sum(1) > threshold).astype(int)
        ii = choose(mode, group, perm, recent)
        j = np.ones(N, dtype=np.int8)
        gate += time.process_time() - start
        start = time.process_time()
        if len(ii):
            j[ii] = model(a.X[states[ii]])[0].argmax(1).numpy()
        routed += time.process_time() - start
        scores = resolve(tree, tail, p, q, states, j, 12 <= block%36 < 24)
        if monitor:
            pending.append((block+2, group[perm[:2*M]], scores[perm[:2*M]]))
        flags = np.zeros(N, dtype=np.int8)
        flags[ii] = 1
        digest.update(flags.tobytes()+j.tobytes()+scores.tobytes())
        history.append([int((scores>0).sum()),len(ii),time.process_time()-t0,time.perf_counter()-w0])
    assert tree.sims == 12*N*B
    return dict(mode=mode, seed=seed, prep=prep, gate=gate, routed=routed,
                tail_sims=tail.sims, digest=digest.hexdigest(), blocks=history)

if __name__ == '__main__':
    torch.optim.Adam(a.Selector(True).parameters()).zero_grad()
    records = []
    for seed in a.SEEDS:
        for label in np.random.default_rng(seed + 8020).permutation(MODES):
            r = run(seed, str(label))
            records.append(r)
            print(seed, label, r['blocks'][-1], flush=True)
    data = json.dumps(records, separators=(',',':')).encode()
    (HERE/'times.json.xz').write_bytes(lzma.compress(data))
