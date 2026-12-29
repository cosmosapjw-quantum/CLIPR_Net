"""CPU reference for the observable cross moment. No model fitting on audits."""
import json
import math
import numpy as np


def cross(x, z):
    return x.transpose(0, 2, 1) @ z / math.sqrt(x.shape[1])


def analytic(w, a, n, degree):
    """Two singular values. Integrate Beta(n/2,n/2) via change to angle."""
    u, s, vt = np.linalg.svd(w)
    assert s[2] < 1.e-12 and s[1] > 0
    g, ww = np.polynomial.legendre.leggauss(degree)
    angle = (1+g)*math.pi/4
    q = np.stack([np.sin(angle)**2, np.cos(angle)**2], 1)
    weight = ww*np.sin(2*angle)**(n-1)
    weight /= weight.sum()
    d = (weight / np.sqrt(q @ (s[:2]**2))) @ q
    factor = a*math.sqrt(2/math.pi)*math.sqrt(2/n)*math.gamma(n+.5)/math.gamma(n)
    return (u[:, :2]*(s[:2]*d*factor)) @ vt[:2]


def first_two(mats):
    f = np.concatenate(mats, 1)
    return np.linalg.svd(f, full_matrices=False)[0][:, :2]


def project(m, u, v):
    return [round(float(np.linalg.norm(first_two(t).T@frame)**2/2),6)
            for t, frame in ((m,u),(m.transpose(0,2,1),v))]


def cycle():
    rng = np.random.default_rng(752001)
    def orth(m):
        return np.linalg.qr(rng.normal(size=(m,m)))[0]
    u, v = orth(8)[:, :2], orth(8)[:, :2]
    a = orth(4).reshape(4,2,2)
    w = u @ a @ v.T
    p, q = orth(2), orth(2)
    shifted = (u@p) @ (p.T@a@q) @ (v@q).T
    assert np.allclose(shifted,w,atol=1e-14,rtol=0)
    # The first three responses cannot distinguish the last sign.
    wc = w.copy()
    wc[3] *= -1
    assert np.array_equal(wc[:3],w[:3]) and not np.allclose(wc,w)
    assert np.linalg.matrix_rank(u[:,:1] @ v[:,:1].T)==1
    # Paired scalar test, exogenous cheap sign independent of outcome noise.
    out = {}
    for n in (2,6,12):
        iso = u@v.T/math.sqrt(2)
        exact = .7*math.sqrt(2/math.pi/n)*math.gamma(n+.5)/math.gamma(n)
        assert abs(float((analytic(iso,.7,n,128)*iso).sum())-exact)<1.e-12
        truth = np.stack([analytic(m,.7,n,128) for m in w])
        check = np.stack([analytic(m,.7,n,64) for m in w])
        gap = np.max(np.abs(truth-check))
        assert gap<1.e-9 and project(truth,u,v)==[1.,1.]
        assert np.allclose(-truth[0],analytic(w[0],-.7,n,128))
        assert not analytic(w[1],0,n,128).any()
        M = np.zeros_like(w)
        cnt = np.zeros(4,int)
        snapshots, norms = {}, []
        for k in range(128):
            b = 1024
            x,z = rng.normal(size=(2,b,n,8))
            h = cross(x,z)
            if k==0:
                assert np.allclose(h,cross(x[:,::-1],z[:,::-1]))
                assert not np.allclose(h,cross(x,z[:,::-1]))
            j = rng.integers(4,size=b)
            r = rng.choice([-1,1],size=b)
            s = np.sign((h*w[j]).sum((1,2)))
            outcome = np.where(2*rng.random(b)-1<.7*s+.2*r,1,-1)
            # The binary response is reconstructible only after the queue drains.
            response = np.zeros(b+2,dtype=bool)
            response[2:] = outcome==r
            released = r*(2*response[2:].astype(int)-1)
            assert np.array_equal(outcome,released)
            for i in range(4):
                chosen = j==i
                cnt[i] += chosen.sum()
                M[i] += (h[chosen]*released[chosen,None,None]).sum(0)
            if k+1 in (2,16,128):
                learned = M/cnt[:,None,None]
                snapshots[str(sum(cnt))] = {
                    "left_right": project(learned,u,v),
                    "relative_error": round(float(np.linalg.norm(learned-truth)/np.linalg.norm(truth)),6)}
        # New bags. All four diagnostic labels stay outside estimation.
        x,z = rng.normal(size=(2,4096,n,8))
        h = cross(x,z).reshape(len(x),-1)
        ref = (h@w.reshape(4,-1).T)>0
        pred = (h@learned.reshape(4,-1).T)>0
        distortion=np.linalg.norm(truth-(truth*w).sum((1,2))[:,None,None]*w)
        assert distortion>1.e-6
        out[str(n)] = dict(projection=round(exact,9), moments=snapshots,
                           nonparallel_norm=round(float(distortion),7),
                           signs_correct=int((ref==pred).sum()), signs_tested=ref.size,
                           patterns_seen=len(np.unique(ref,axis=0)))
    return out


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(cycle(),sort_keys=True,indent=2))
