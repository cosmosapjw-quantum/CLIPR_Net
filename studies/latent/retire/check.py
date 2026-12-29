"""Check the delayed vector path against suffix products and a scalar history."""
from math import prod
import numpy as np
from clipr_discovery.retire import Gate


def reference(paid, opportunities, success, coins, mode):
    on = True
    comparisons = []
    begin = 0
    state = []
    for t in range(len(coins)):
        old = t-2
        if old >= begin and paid[old] and opportunities[old]:
            comparisons.append(bool(success[old]))
            if mode == 'recent':
                wins = sum(comparisons[-8:])
                flip = len(comparisons)>=8 and (wins<=3 if on else wins>=5)
            else:
                odds = [(4/7 if b else 2.) for b in comparisons]
                longest = max(prod(odds[k:]) if on else 1/prod(odds[k:])
                              for k in range(len(odds)))
                flip = longest >= (5120 if on else 16)
            if flip:
                on = not on
                begin=t
                comparisons.clear()
        state.append(on)
        paid[t] = on or coins[t]<.25
    return state


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    n, steps = 8, 280
    rng=np.random.default_rng(7127)
    alternate = rng.random((steps,n))<.71
    correct = rng.random((steps,n)) < np.repeat([.8,.08,.93,.15],70)[:,None]
    uniform = np.random.default_rng(42).random((steps,n))
    for mode in ('adaptive','recent'):
        g=Gate(n, seed=42, mode=mode)
        active = np.empty_like(alternate)
        picks = np.empty_like(alternate)
        for t in range(steps):
            picks[t]=g.choose(None if t<2 else correct[t-2])
            active[t]=g.active
            g.commit(np.where(alternate[t] & picks[t],-1,1),np.ones(n))
        for i in range(n):
            logs = np.empty(steps,dtype=bool)
            answer = reference(logs, alternate[:,i], correct[:,i], uniform[:,i], mode)
            assert np.array_equal(answer,active[:,i]) and np.array_equal(logs,picks[:,i])
        print(mode,steps*n,'paid and state decisions match')


if __name__ == '__main__':
    main()
