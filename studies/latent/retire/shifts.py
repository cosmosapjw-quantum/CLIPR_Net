"""Stationary, transient and enduring loss of an otherwise perfect law."""
import json

import numpy as np
from clipr_discovery.retire import Gate


def latency(state, start, stop, target):
    # Count from boundary, including a transition on its own tick.
    eligible = state[start - 1] != target
    hit = state[start:stop] == target
    censored = ~hit.any(0)
    d = np.where(censored, stop - start, hit.argmax(0))
    return {
        "unconditional": float(np.mean(d)),
        "eligible": int(eligible.sum()),
        "failures_in_eligible": int((eligible & censored).sum()),
        "capped_conditional": float(np.mean(d[eligible])) if eligible.any() else None,
    }


def run(a, s, r, coins, mode, probe=.25):
    T, n = s.shape
    stop = len(a) - 384
    target = np.where(2*coins - 1 < a[:, None]*s*.1 + r*.2, 1, -1)
    gate = Gate(n, seed=72521, mode=mode, probe=probe)
    correct = np.empty_like(target, dtype=bool)
    active = np.empty_like(correct)
    paid = np.empty_like(correct)
    for t in range(T):
        use = gate.choose(None if t<2 else correct[t-2])
        active[t] = gate.active
        paid[t] = use
        pred = r[t].copy()
        pred[use] = s[t, use]
        gate.commit(pred, r[t])
        correct[t] = pred == target[t]
    z = {
        "decisions": n*T, "correct": int(correct.sum()), "calls": int(paid.sum()),
        "false_off_256": int((~active[:256]).any(0).sum()),
        "accuracy": float(correct.mean()), "rate": float(paid.mean()),
        "block_accuracies": [float(h.mean()) for h in np.split(correct, [256,stop])],
    }
    if a[256]!=7:
        z["off"] = latency(active, 256, stop, False)
        z["on"] = latency(active, stop, T, True)
    return z


def evaluate():
    t = (896,2048)
    gen = np.random.default_rng(72520)
    signs = np.array([-1,1],dtype=np.int8)
    r = gen.choice(signs, size=t)
    s = gen.choice(signs, size=t)
    coins = gen.random(t)
    out = {}
    for name, value, length in (("steady",7,256),("absent",0,256),
                                ("reverse",-7,256),("brief",-7,16)):
        a = np.repeat([7,value,7],[256,length,384])
        runs = {}
        for mode in ("adaptive","always","never","recent","blind","no_probe","half_probe"):
            kind, probe = {"no_probe":("adaptive",0),
                           "half_probe":("adaptive",.5)}.get(mode,(mode,.25))
            runs[mode] = run(a,s[:len(a)],r[:len(a)],coins[:len(a)],kind,probe)
        assert runs["blind"] == runs["always"]
        assert runs["never"]["calls"] == 0
        assert runs["always"]["rate"] == 1
        for mode, expected in (("always", (.85,.5+.05*value,.85)),
                               ("never", (.6,.6,.6))):
            assert np.max(np.abs(np.array(runs[mode]["block_accuracies"])-expected))<.012
        out[name]=runs
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    print(json.dumps(evaluate(),sort_keys=True,indent=1,allow_nan=False))
