"""Independent integer calculation of the best binary answers with a paid map and sign."""
from itertools import product, combinations
from fractions import Fraction as F
import json

def count(s,deltas):
    return sum(all((x+d)%12 in s for d in deltas) for x in s)

def solve(n=8):
    # Without loss of generality condition on one observed cue at each stage.
    # Relabel inputs so the two putative decoders are identity and cyclic shift.
    # Query names are uniform. Observing i->j leaves n-1 equally probable
    # images elsewhere. For a known target use weight n-1 on j.
    choices=range(n)
    decoder=lambda c,k:(k-c)%n
    ans={}
    for u,v in product([0,1],repeat=2):
        first=[0] if u else [0,1]
        last=[0] if v else [0,1]
        values=[]
        for q in choices:
            best=0
            for i in choices:
                total=0
                for j in choices:
                    mass=[0]*n
                    for c,d in product(first,last):
                        for h in ([j]*(n-1) if decoder(c,q)==i else [m for m in choices if m!=j]):
                            mass[decoder(d,h)]+=1
                    # On a miss, sign success is (n/2-1)/(n-1) for copying,
                    # n/(2(n-1)) for inversion. Take best row AND best sign.
                    hits=[a*(n-1)+(sum(mass)-a)*(n//2-1) for a in mass]
                    total+=max(max(hits),sum(mass)*(n-1)-min(hits))
                best=max(best,total)
            values.append(F(best,n*(n-1)**2*len(first)*len(last)))
        assert len(set(values))==1
        ans[str(u)+str(v)]=values[0]
    return ans

def audit():
    a,b={0,1,4,6},{0,1,3,7}
    assert all(count(a,[d])==count(b,[d]) for d in range(12))
    assert (count(a,[1,4]),count(b,[1,4]))==(1,0)
    diff=[p for p in combinations(range(1,12),2) if count(a,p)!=count(b,p)]
    for n in [4,6,8,10]:
        v=solve(n)
        g=F(n-2,2*(n-1))
        assert v=={'00':(1+g*g)/2,'01':(1+g)/2,'10':(1+g)/2,'11':1}
        assert v['11']-v['01']-v['10']+v['00']==(1-g)**2/2
    return dict(differing=len(diff),scores={k:str(p) for k,p in solve().items()})

if __name__=='__main__':
    print(json.dumps(audit(),indent=1))
