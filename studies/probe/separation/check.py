"""Independent conditional-mean and reduced-state checks of stored channels."""
from decimal import Decimal as D, getcontext
from itertools import product
import json
from pathlib import Path

getcontext().prec = 48
F = (-1, 1)
ROOT = Path(__file__).parent
S = json.loads((ROOT/'channels.json').read_text(), parse_float=D)
edges = [[0,1], [2,3], [4,5], [6,7]]
old = [54, 36, 36, 0]


def k(a, b):
    """KL with means in percentage points."""
    return sum((100+s*a)*((100+s*a)/D(100+s*b)).ln() for s in F)/200


def visible(mu, ref, r):
    return sum(k(mu+6*t*r, ref+6*t*r) for t in F)/2


def reduced(h):
    a,b,c = h
    return 36*(a+b+c-a*b*c)+18*a


def full(mode, j):
    v = D(0)
    for hs in product(F, repeat=4):
        alt = list(hs[:3])
        alt[j] = hs[3] if mode == 'replace' else -hs[j]
        v += visible(reduced(alt), reduced(hs[:3]), 1)
    return v/16


def verify():
    diffs = []
    for i, edge in enumerate(S['products']):
        expected = old[edges.index(edge)] if edge in edges else 0
        assert 200*S['accuracy'][i] == 100+expected
    for mode, b in [('flip', [-9,9,9]), ('replace', [36,45,45])]:
        for j, row in enumerate(S[mode]):
            mean = old.copy()
            if mode == 'flip':
                mean[j] *= -1
            else:
                mean[3], mean[j] = mean[j], 0
            diffs.append(full(mode,j)-row['full'])
            for r, tag in enumerate(['','_r']):
                free = visible(b[j], 81, r)
                diffs.append(free-row['baseline'+tag])
                for i, edge in enumerate(S['products']):
                    if edge in edges:
                        w = edges.index(edge)
                        den = lambda t: D(1)+t*D(w<3)/2
                        joint = sum(den(t)*visible((b[j]+t*mean[w])/den(t),
                                                (81+t*old[w])/den(t),r)/2 for t in F)
                        marginal = k(mean[w], old[w])
                    else:
                        joint, marginal = free, 0
                    diffs.extend([joint-row['joint'+tag][i],
                                  joint-free-row['gain'+tag][i],
                                  marginal-row['marginal'][i]])
                    assert 0 <= row['gain'+tag][i] and row['joint'+tag][i] <= row['full']
            for field in ('joint', 'gain', 'marginal'):
                cert = S['robust'][mode][field]
                assert abs(sum(cert['observation_share'])-1)<D('1e-14')
                assert abs(sum(cert['adversary'])-1)<D('1e-14')
                pay = sum(row[field][S['products'].index(edge)]*p
                          for edge,p in zip(edges,cert['observation_share']))
                assert pay>=cert['upper']-D('1e-14')
                opp = sum(change[field][S['products'].index(edges[j])]*p
                          for change,p in zip(S[mode],cert['adversary']))
                assert opp<=cert['lower']+D('1e-14')
    err = max(map(abs,diffs))
    assert err < D('1e-11')
    print(len(diffs), 'comparisons, max absolute error',err)


if __name__=='__main__':
    verify()
