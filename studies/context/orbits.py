"""Optimal allocation with known diagonals, noiseless chosen observations and independent reads.
Scores count correct signs in the uniformly weighted hidden orientation x target table.
"""
from itertools import permutations, combinations
from functools import lru_cache
import json

def evaluate(masks):
    A=tuple(tuple(2*((m>>j)&1)-1 for j in range(6)) for m in masks)
    group=[]
    for q in permutations(range(6)):
        perm=[tuple(row[j] for j in q) for row in A]
        if sorted(perm)==sorted(A):
            p=tuple(perm.index(row) for row in A)
            assert all(A[p[i]][q[j]]==A[i][j] for i in range(6) for j in range(6))
            group.append((p,q))
    N=len(group)
    # g relabels colour-1 symbol roles. Reveal a row of colour 1 against a column of 0.
    # Target tests a row of colour 0 against a column of 1.
    tests=sorted(set(sum(1<<k for k,(p,q) in enumerate(group) if A[p[i]][j]==1)
            for i in range(6) for j in range(6)))
    targets=[sum(1<<k for k,(p,q) in enumerate(group) if A[i][q[j]]==1)
             for i in range(6) for j in range(6)]
    allmask=(1<<N)-1
    assert all(t.bit_count()*2==N for t in targets)
    @lru_cache(None)
    def value(mask):
        return sum(max((mask&t).bit_count(),(mask&~t).bit_count()) for t in targets)
    @lru_cache(None)
    def adaptive(mask,b):
        if b==0 or mask.bit_count()<=1:
            return value(mask)
        best=value(mask)
        for t in tests:
            a=t&mask
            if a and a!=mask:
                best=max(best,adaptive(a,b-1)+adaptive(mask^a,b-1))
                if best==mask.bit_count()*36:
                    break
        return best
    def static(candidates):
        blocks=[allmask]
        for t in candidates:
            blocks=[w for s in blocks for w in (s&t,s&~t) if w]
        return sum(map(value,blocks))
    def optimum(b):
        best=0
        for cand in combinations(tests,b):
            best=max(best,static(cand))
            if best==36*N:break
        return best
    @lru_cache(None)
    def delayed(mask,pending,left):
        if not mask:
            return 0
        if not left and not pending:
            return value(mask)
        if not left or len(pending)==3:
            t=pending[0]
            return (delayed(mask&t,pending[1:],left)+
                    delayed(mask&~t,pending[1:],left))
        # Restrict each available question to surviving hypotheses. Canonicalize complement.
        best=delayed(mask,pending,0)
        if best==36*mask.bit_count():
            return best
        choices={min(t&mask,mask&~t) for t in tests}-{0}
        for t in sorted(choices):
            if t in pending:
                continue
            best=max(best,delayed(mask,pending+(t,),left-1))
            if best==36*mask.bit_count():break
        return best
    result=[]
    for b in range(len(tests)+1):
        s=optimum(b)
        a=adaptive(allmask,b)
        assert s<=a<=36*N
        d=delayed(allmask,(),b) if b<=6 else None
        if d is not None:assert s<=d<=a
        result.append(dict(b=b,static=s,adaptive=a,lag2=d))
        if s==36*N:break
    return dict(group=N,distinct_tests=len(tests),denominator=N*36,scores=result)

if __name__=='__main__':
    print(json.dumps(evaluate([7,11,28,44,49,50]),indent=1))
