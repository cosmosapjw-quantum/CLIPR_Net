"""Synthetic paid measurements. The private state never enters the estimators."""
from collections import deque
from dataclasses import asdict
from time import process_time_ns, perf_counter_ns
import numpy as np
from .model import fit


def clock():
    return process_time_ns(), perf_counter_ns()


def elapsed(start):
    return [(x-y)*1e-9 for x, y in zip(clock(), start)]


def signs(rng, shape):
    return rng.integers(0, 2, size=shape, dtype=np.int8)*2-1


def release(answers, target, lag):
    """Replay a phase of precommitted answers. The last lag bits are drained.

    No answer in this phase depends on a release from this phase.
    """
    if type(lag) is not int or lag < 0:
        raise ValueError("delay must be a nonnegative integer")
    if target.shape != answers.shape:
        raise ValueError("one target per answer required")
    a = answers.ravel().copy()
    y = target.ravel()
    pending = deque()
    logged = np.empty_like(a)
    for t in range(len(a) + lag):
        if t < len(a):
            pending.append(t)
        if pending and pending[0]+lag == t:
            j = pending.popleft()
            correct = int(a[j] == y[j])
            logged[j] = a[j]*(2*correct-1)
    return logged.reshape(answers.shape)


def design(rng, K, h, r, address, orientation, noise, absent=False):
    """Generate only paid inputs. Unseen factors marginalize to a fair label."""
    groups = K//h
    size = (groups**2, r, h)
    x, z = signs(rng, size), signs(rng, size)
    target = signs(rng, size[:2])
    i, j = address
    k = (i//h)*groups + j//h
    flip = np.where(rng.random(r)<noise, -1, 1)
    if not absent:
        target[k] = x[k, :, i%h]*z[k, :, j%h]*orientation*flip
    return x, z, target


def decide(rng, n, c, net, actual, orient, noise, lag):
    """The simulator may score an unobserved outcome. The policy only gets its reads."""
    latent = signs(rng, n)
    flip = np.where(rng.random(n)<noise, -1, 1)
    if c is None:
        pred = np.ones(n, dtype=np.int8)
    else:
        x, z = signs(rng, (2,n))
        pred = net.predict(x, z)
        if (c.left, c.right) == actual:
            latent = x*z
    y = orient * latent * flip
    return int((pred == release(pred, y, lag)).sum())


def run(seed, *, K=512, h=128, rows=60, errors=2, noise=0.01,
        method="bands", condition="stable", lag=2, check=None):
    """Train, confirm once, then serve. Return the audit after all choices close."""
    start = clock()
    if not (type(K) is type(h) is type(rows) is int and 1 <= h <= K
            and K % h == 0 and 1 <= rows <= 64 and 0 <= noise <= .5):
        raise ValueError("invalid task dimensions or noise")
    if condition not in ("stable", "reverse", "absent"):
        raise ValueError("invalid condition")
    a, b, c, e = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    truth = tuple(map(int, a.integers(0, K, size=2)))
    sign = int(signs(a, (1,))[0])
    x, z, secret = design(b, K, h, rows, truth, sign, noise, condition == "absent")
    answers = x[..., 0] * z[..., 0]
    released = release(answers, secret, lag)
    observed = elapsed(start)
    stamp = clock()
    screen, net = fit(x, z, released, errors=errors, method=method, check=check)
    fitted = elapsed(stamp)
    pair = screen.candidate
    active = truth if condition != "absent" else None
    orient = -sign if condition == "reverse" else sign
    confirm = decide(c, 32, pair, net, active, orient, noise, lag)
    accepted = pair is not None and confirm >= 30
    wins = decide(e, 512, pair if accepted else None, net, active, orient, noise, lag)
    cost = elapsed(start)
    return dict(seed=seed, method=method, condition=condition,
                prediction=asdict(pair) if pair else None,
                found=pair is not None and (pair.left, pair.right) == active,
                oriented=pair is not None and (pair.left, pair.right) == active and pair.sign == sign,
                confirmed=confirm, accepted=accepted, wins=wins,
                score=wins/512, compared=screen.verified, fallback=screen.fallback_blocks,
                exposures=int(secret.size), discovery_reads=int(2*x.size),
                later_reads=64*int(pair is not None)+1024*int(accepted),
                cpu_wall=cost, collection=observed, fit=fitted)
