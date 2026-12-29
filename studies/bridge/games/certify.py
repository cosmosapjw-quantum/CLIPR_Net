"""Small independent check of winner, proxy, tail and observation restrictions."""
from itertools import permutations, product
from reversals import qr, increments, lock, delta, fit


def check():
    values = (0., .5, 1.)
    records = []
    tests = 0
    for w, rank in product(product(values, repeat=3), permutations(range(3))):
        if tuple(sorted(range(3), key=lambda i:(-w[i],rank[i]))) != (0,1,2):
            continue
        p = qr.Visible((1., w[0]-w[1]), w, rank)
        for x,y in product(values,repeat=2):
            obs = qr.Record(p,(x,y),())
            records.append(obs)
            a,b = obs.pattern()
            q = (min(w[0],x),min(w[1],y),w[2])
            g,h = increments(obs)
            assert (g,h)==(q[a]-q[0],max(q)-q[a])
            assert (a==0)==(min(x,w[0])>=w[1])
            for ref in product(values,repeat=3):
                if any(r>z for r,z in zip(ref,q)):
                    continue
                r = qr.Record(p,(x,y),ref)
                assert delta(r,a,b)==(h,ref[b]-ref[a],ref[b]-ref[a]-h)
                tests += 1
    coefs = fit(records)
    for r in records:
        # An unread second nominee or a sealed reference cannot change a plan.
        public = r.public
        altered = qr.Record(public,(r.nominee[0],1.-r.nominee[1]),(0.,0.,0.))
        assert lock([r,r],coefs)==lock([altered,altered],coefs)
    print('visible cases',len(records),'full references',tests)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    check()
