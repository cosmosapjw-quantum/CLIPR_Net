"""One stationary region after a withdrawal. One delayed binary report per row."""
import json
import numpy as np

N = 4096
SEED = 294610
B = 48
LEFT, RIGHT = np.triu_indices(8, 1)
PAIR = np.zeros((8, 8), np.int16)
PAIR[LEFT, RIGHT] = PAIR[RIGHT, LEFT] = np.arange(28)
U, V = np.triu_indices(4, 1)


def source(rng, n, h, polarity, noise=False):
    x = 2*rng.integers(2, size=(len(h), n, 8), dtype=np.int8)-1
    r = 2*rng.integers(2, size=(len(h), n), dtype=np.int8)-1
    votes = observe(x, h, polarity)
    mu = 72*np.sign(votes.sum(2))+18*votes[:, :, 0]+6*r
    if noise:
        mu[:] = 0
    y = np.where(rng.integers(200, size=r.shape) < 100+mu, 1, -1)
    # Fixed public policy. The receiver gets only r and delayed correctness.
    due = np.zeros((len(h), n+2), bool)
    due[:, 2:] = r == y
    return x, r, due


def observe(x, h, polarity):
    a = np.arange(len(h))[:, None, None]
    t = np.arange(x.shape[1])[None, :, None]
    return (x[a, t, LEFT[h][:, None, :]] * x[a, t, RIGHT[h][:, None, :]]
            * polarity[:, None, :])


def drain(r, due):
    # Complete batch. Access only after two trailing clock ticks.
    assert due.shape[1] == r.shape[1]+2 and not due[:, :2].any()
    return np.where(due[:, 2:], r, -r)


def dense(x, y):
    score = np.column_stack([(x[:, :, i]*x[:, :, j]*y).sum(1)
                             for i, j in zip(LEFT, RIGHT)])
    h = np.argsort(-np.abs(score), kind='stable')[:, :3]
    s = np.where(np.take_along_axis(score, h, axis=1) >= 0, 1, -1)
    return h, s


def pilot(x, y, fitted):
    h, s = fitted
    scores = (observe(x, h, s)*y[:, :, None]).sum(1)
    keep = np.argsort(-scores, kind='stable')[:, :2]
    anchors = np.take_along_axis(h, keep, axis=1)
    signs = np.take_along_axis(s, keep, axis=1)
    free = np.ones((len(h), 8), bool)
    free[np.arange(len(h))[:, None], LEFT[anchors]] = False
    free[np.arange(len(h))[:, None], RIGHT[anchors]] = False
    valid = free.sum(1) == 4
    a = np.argsort(~free, kind='stable')[:, :4]
    return (anchors, signs), PAIR[a[:, U], a[:, V]], valid


def entropy(p):
    return -p*np.log(p)-(1-p)*np.log1p(-p)


def tied_max(scores):
    """First index within 1e-11 of the row maximum, in score units."""
    return np.argmax(scores >= scores.max(axis=1, keepdims=True)-1e-11, axis=1)


def one(x, r, due, gate, candidates, adaptive):
    """Lag two. q follows only the reports already delivered."""
    n, ticks = gate.shape
    post = np.ones((n, 6, 2))/12
    count = np.zeros(n, dtype=int)
    waiting = [None, None]
    unit = np.log(2)-entropy(.86)
    for t in range(ticks+2):
        released = waiting[t % 2]
        if released is not None:
            ix, e, u = released
            y = np.where(due[ix, t], r[ix, t-2], -r[ix, t-2])
            z = .72*u*y
            post[ix, e, 0] *= 1+z
            post[ix, e, 1] *= 1-z
            post[ix] /= post[ix].sum((1, 2), keepdims=True)
        if t >= ticks:
            continue
        ix = np.flatnonzero(gate[:, t])
        if adaptive:
            q = post[ix]
            prob = .5+.36*(q[:, :, 0]-q[:, :, 1])
            information = entropy(prob)-np.log(2)+unit*(q[:, :, 0]+q[:, :, 1])
            e = tied_max(information)
        else:
            e = count[ix] % 6
        count[ix] += 1
        edge = candidates[ix, e]
        u = x[ix, t, LEFT[edge]]*x[ix, t, RIGHT[edge]]
        waiting[t % 2] = ix, e, u
    winner = tied_max(post.reshape(n, -1))
    return candidates[np.arange(n), winner//2], 1-2*(winner % 2), count


def structured(data, old, mode):
    x, r, due = data
    pilot_label = drain(r[:, :B], due[:, :B+2])
    a, pool, valid = pilot(x[:, :B], pilot_label, old)
    g = observe(x[:, B:], *a).sum(2) == 0
    g[~valid] = False
    cost = np.full(len(x), 3*B + 2*(x.shape[1]-B), dtype=int)
    if mode == 'six':
        i, j = np.where(g)
        e = pool[i]
        l = x[i[:, None], B+j[:, None], LEFT[e]]
        v = x[i[:, None], B+j[:, None], RIGHT[e]]
        val = drain(r, due)[i, B+j, None]
        score = np.zeros(pool.shape, dtype=np.int64)
        np.add.at(score, i, v*l*val)
        k = np.abs(score).argmax(1)
        h = pool[np.arange(len(x)), k]
        signs = np.where(score[np.arange(len(x)), k] >= 0, 1, -1)
        cost += 6*g.sum(1)
    else:
        lag = due[:, B:].copy()
        lag[:, :2] = False
        h, signs, count = one(x[:, B:], r[:, B:], lag, g, pool, mode == 'info')
        assert np.array_equal(count, g.sum(1))
        cost += count
    result = np.c_[a[0], h], np.c_[a[1], signs]
    if (~valid).any():
        fallback = dense(x[~valid], drain(r[~valid], due[~valid]))
        result[0][~valid] = fallback[0]
        result[1][~valid] = fallback[1]
        cost[~valid] += 28*x.shape[1]
    return result, cost, int((~valid).sum())


def code(h, s):
    return np.sort((h+1)*s, axis=1)


def validate(data, old, candidate):
    x, r, due = data
    previous = np.sign(observe(x, *old).sum(2))
    proposed = np.sign(observe(x, *candidate).sum(2))
    different = previous != proposed
    y = drain(r, due)
    included = different & (different.cumsum(1) <= 20)
    successes = ((y == proposed) & included).sum(1)
    return (included.sum(1) == 20) & (successes >= 15)


def design(rng, n):
    order = rng.random((n, 8)).argsort(axis=1)
    start = PAIR[order[:, 0:6:2], order[:, 1:6:2]]
    s = np.ones_like(start)
    replacement = start.copy()
    new_sign = s.copy()
    index = np.arange(n), rng.integers(1, 3, size=n)
    replacement[index] = PAIR[order[:, 6], order[:, 7]]
    new_sign[index] = 2*rng.integers(2, size=n)-1
    return (start, s), (replacement, new_sign)


def run(n=N):
    rng = np.random.default_rng(SEED)
    start, change = design(rng, n)
    x, r, due = source(rng, 512, *start)
    old = dense(x, drain(r, due))
    result = dict(seed=SEED, trials=n, old_exact=int((code(*old)==code(*start)).all(1).sum()),
                  validation_products=6*128, rows=[])
    for law, truth in (('replacement', change), ('stable', start), ('noise', start)):
        x, r, due = source(rng, 512, *truth, noise=law == 'noise')
        check = source(rng, 128, *truth, noise=law == 'noise')
        for budget in (64, 128, 256, 512):
            data = x[:, :budget], r[:, :budget], due[:, :budget+2]
            if law == 'replacement':
                a, _, _ = pilot(x[:, :B], drain(r[:, :B], due[:, :B+2]), old)
                good = (code(*a)[:, :, None] == code(*truth)[:, None, :]).any(2).all(1)
                result['anchors_correct'] = int(good.sum())
                joint = {}
            for mode in ('dense', 'six', 'cycle', 'info'):
                if mode == 'dense':
                    cand = dense(data[0], drain(*data[1:]))
                    cost, fallback = np.full(n, 28*budget), 0
                else:
                    cand, cost, fallback = structured(data, old, mode)
                passed = validate(check, old, cand)
                exact = (code(*truth)==code(*cand)).all(1)
                row = dict(law=law, budget=budget, mode=mode,
                           fallback=fallback, products=int(cost.sum()),
                           approved=int(passed.sum()))
                if law != 'noise':
                    row.update(exact=int(exact.sum()), approved_exact=int((passed & exact).sum()))
                if law == 'noise' and mode == 'dense':
                    # Deliberately invalid re-use for an offline bias diagnostic.
                    row.update(reused=int(validate(data, old, cand).sum()))
                if law == 'replacement':
                    joint[mode] = passed & exact
                    if mode in ('six', 'info'):
                        ref = joint['cycle' if mode=='info' else 'dense']
                        row['new_only'] = int((joint[mode] & ~ref).sum())
                        row['ref_only'] = int((ref & ~joint[mode]).sum())
                result['rows'].append(row)
    return result


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True, indent=1))
