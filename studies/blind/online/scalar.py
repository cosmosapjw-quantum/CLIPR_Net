"""Independent discrete audit of one-answer, lag-two selection and local resets.

The reference stores an epoch for each stream/segment, leaving all pending
events intact. Its comparator sees the signed outcome only after the lag.
The implementation under test sees the delayed correctness bit alone.
"""
import importlib.util
from itertools import combinations
from pathlib import Path

import numpy as np

src = Path(__file__).resolve().parents[3] / "extensions/discovery/src/clipr_discovery/monitor.py"
spec = importlib.util.spec_from_file_location("monitor_under_test", src)
monitor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(monitor)
PAIRS = list(combinations(range(8), 2))


def vote(w, signs, witness):
    def edge(k):
        i, j = PAIRS[k]
        return int(signs[i]) * int(signs[j])
    if witness:
        k = max(range(28), key=lambda idx: abs(int(w[idx])))
        return edge(k) if w[k] >= 0 else -edge(k)
    return 1 if sum(int(w[k])*edge(k) for k in range(28)) >= 0 else -1


def test(mode):
    streams, horizon = 7, 512
    gen = np.random.default_rng(7088)
    rng = np.random.default_rng(416)
    weights = gen.integers(-3, 4, size=(96, 28)).astype(float)
    # Include both exact zero ties and signed-dominant coefficients.
    weights[::11] = 0
    weights[1::11, 0] = -100
    seg = [0]*29 + [1]*43 + [2]*24
    gate = monitor.Monitor(weights, np.asarray(seg), streams, mode, 416)
    regions = [0]*96 if mode == 'pooled' else seg
    epoch = [[0]*3 for _ in range(streams)]
    score = [[0]*3 for _ in range(streams)]
    queue, feedback = [], []
    stale = triggered = suspended = skipped = 0
    for t in range(horizon):
        names = np.asarray([gen.permutation(8) for _ in range(streams)])
        x = 2*gen.integers(0, 2, size=(streams, 8))-1
        z = gen.uniform(-1, 1, size=streams)
        fallback = 2*gen.integers(0, 2, size=streams)-1
        if t >= 2:
            for i, (g, version, check, y) in enumerate(queue[t-2]):
                if check is None or mode == 'always':
                    continue
                if version != epoch[i][g]:
                    stale += 1
                    continue
                wrong = check != y
                direction = 1 if wrong else -1
                if version % 2:
                    direction *= -1
                score[i][g] = max(0, score[i][g]+direction)
                if score[i][g] == 9:
                    score[i][g] = 0
                    epoch[i][g] += 1
                    triggered += 1
        out = gate.step(names, x, z, fallback, None if t < 2 else feedback[t-2])
        answers, paid, thin, states = out
        draws = rng.random(streams)
        records, bits = [], []
        for i in range(streams):
            b = int(48*(1+z[i]))
            g = regions[b]
            version = epoch[i][g]
            off = version % 2 == 1
            use = (not off or mode == 'orient' or (mode == 'probe' and draws[i] < .25))
            small = off and mode in ('passive', 'pooled')
            signs = dict(zip(names[i],x[i]))
            # The environment specifies an independent potential outcome,
            # which is not supplied to the tested controller.
            d = vote(weights[b], signs, False)
            y = -d if ((t + 9*i + 17*g)//130)%2 == 0 else d
            check = d if use else vote(weights[b], signs, True) if small else None
            answer = -d if off and mode == 'orient' else d if use else fallback[i]
            assert ((answer, use, small, off) ==
                    (answers[i], paid[i], thin[i], states[i])), (t, i, mode)
            assert list(gate.score[i]) == score[i][:gate.score.shape[1]]
            assert list(gate.off[i]) == [s%2 == 1 for s in epoch[i][:gate.off.shape[1]]]
            suspended += int(off)
            skipped += int(not use)
            records.append((g,version,check,y))
            bits.append(answer == y)
        queue.append(records)
        feedback.append(np.array(bits, dtype=bool))
    if mode != 'always':
        assert min(stale,triggered,suspended) > 0
    assert (skipped == 0) == (mode in ('always','orient'))
    return streams*horizon, triggered, stale, suspended, skipped


if __name__ == '__main__':
    assert __debug__
    print("mode rows switches discarded_old_epoch off_visits skipped_full")
    for rule in ('always','orient','probe','passive','pooled'):
        print(rule, *test(rule))
