"""Independent signed-pair reference. No access to simulator truths in fit."""
from itertools import combinations
import numpy as np

EDGES = np.asarray(list(combinations(range(8), 2)))
L, R = EDGES.T


def pair_features(names, values):
    names, values = np.asarray(names), np.asarray(values)
    if names.ndim != 2 or names.shape[1] != 8 or names.shape != values.shape:
        raise ValueError("one name and sign per object required")
    if names.dtype.kind not in "iu" or not np.all(np.sort(names, axis=1) == np.arange(8)):
        raise ValueError("require a permutation of names")
    if not np.all((values == -1) | (values == 1)):
        raise ValueError("require signs")
    x = np.empty(values.shape, dtype=np.int8)
    np.put_along_axis(x, names, values, axis=1)
    return x[:, L]*x[:, R]


def release(answer, reports):
    answer, reports = np.asarray(answer), np.asarray(reports)
    if answer.ndim != 1 or len(answer) == 0 or reports.shape != (len(answer)+2,):
        raise ValueError("an answer per trial and two delay ticks")
    if not np.all((answer == 1) | (answer == -1)):
        raise ValueError("invalid response")
    if not np.all(reports[:2] == -1) or not np.all((reports[2:] == 1) | (reports[2:] == 0)):
        raise ValueError("wrong delay or invalid report")
    return np.where(reports[2:] == 1, answer, -answer)


def fit(names, values, z, answer, reports, grid=128, alpha=.05):
    """Maximum reduction in residual, recursively split strictly above a threshold."""
    p = len(EDGES)
    n = len(answer)
    if not (0 < alpha < 1 and isinstance(grid, int) and grid > 1):
        raise ValueError("invalid calibration")
    if z.shape != (n,) or not np.all((z >= -1) & (z <= 1)) or len(values) != n:
        raise ValueError("mismatched observations or out of support")
    y = release(answer, reports)
    x = pair_features(names, values)
    cells = np.minimum(((z+1)*(.5*grid)).astype(int), grid-1)
    count = np.r_[0, np.cumsum(np.bincount(cells, minlength=grid))]
    vec = np.zeros((grid+1, p))
    for i in range(p):
        vec[1:, i] = np.bincount(cells, weights=x[:, i]*y, minlength=grid).cumsum()
    n_contrasts = (grid+1)*grid*(grid-1)//6
    penalty = 2*p*np.log(2*p*n_contrasts/alpha)
    threshold = 2*np.log(p*grid*(grid+1)/alpha)

    def split(i, k):
        m = count[k]-count[i]
        j = np.arange(i+1, k)
        j = j[(count[i] < count[j]) & (count[j] < count[k])]
        if len(j):
            nl = count[j]-count[i]
            nr = m-nl
            difference = (vec[j]-vec[i])/nl[:, None] - (vec[k]-vec[j])/nr[:, None]
            gains = (nl*nr/m)*np.square(difference).sum(1)
            t = gains.argmax()
            if gains[t] > penalty:
                return split(i, j[t]) + split(j[t], k)
        means = (vec[k]-vec[i])/m
        signed = np.where(np.abs(means) > np.sqrt(threshold/m), np.sign(means), 0)
        return [(2*k/grid-1, signed.astype(np.int8))]

    leaves = split(0, grid)
    return np.array([c for c, _ in leaves[:-1]]), np.stack([v for _, v in leaves])


def predict(model, names, values, z, cheap):
    cuts, signed = model
    graph = signed[np.searchsorted(cuts, z, side="right")]
    score = (graph*pair_features(names, values)).sum(1)
    return np.where(score == 0, cheap, np.sign(score)), graph
