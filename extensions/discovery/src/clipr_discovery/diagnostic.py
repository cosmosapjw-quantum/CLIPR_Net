"""Finite diagnostic channels for disjoint fair signs."""
import itertools
import numpy as np


def channels():
    """Log ratios [record, correctness, replacement] and best indices.
    0 correctness only, 1..6 vote alignment, 7..10 dissent/unanimity.
    """
    pmf = np.zeros((11, 2, 4))
    for a, b, c, fresh in itertools.product((-1, 1), repeat=4):
        old = [a, b, c]
        d = 1 if sum(old) > 0 else -1
        dissent = next((i for i, h in enumerate(old) if h != d), 3)
        codes = [0, 7+dissent] + [1+2*j+(v == d) for j, v in enumerate(old)]
        for i in range(4):
            current = old.copy()
            if i < 3:
                current[i] = fresh
            v = 1 if sum(current) > 0 else -1
            mean = d*(.72*v + .18*current[0])
            pmf[codes, :, i] += np.asarray([1-mean, 1+mean])/32.
    ratios = np.log(pmf[:, :, :3] / pmf[:, :, 3:])
    score = (pmf[1:7, :, :3]*ratios[1:7]).reshape(3, 4, 3).sum(axis=1)
    return np.ascontiguousarray(ratios), score.argmax(axis=0).astype(np.int32)


def compile_votes(field, labels):
    """Pool per region and take three disjoint signed pairs."""
    w, ids = np.asarray(field), np.asarray(labels)
    if (w.ndim != 2 or w.shape[1] != 28 or not np.isfinite(w).all()
            or not len(w) or ids.shape != (len(w),) or ids.dtype.kind not in 'iu'
            or not np.array_equal(np.unique(ids), np.arange(len(np.unique(ids))))):
        raise ValueError('require a finite 28-column field with contiguous region IDs')
    left, right = np.triu_indices(8, 1)
    result = []
    for k in np.unique(ids):
        x = w[ids == k].astype(float).mean(axis=0)
        used, votes = set(), []
        for j in np.argsort(-np.abs(x), kind='stable'):
            if left[j] in used or right[j] in used:
                continue
            used.update((left[j], right[j]))
            votes.append((j+1)*(1 if x[j] >= 0 else -1))
            if len(votes) == 3:
                break
        result.append(votes)
    return np.asarray(result, dtype=np.int32)
