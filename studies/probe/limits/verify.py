"""Independent short paths and first-passage checks for calibrated.py."""
from itertools import product
from fractions import Fraction
import numpy as np
from calibrated import Agent, exact, fixed

assert exact()==dict(null=[.77,.68,.68,.455],b=[.77,.5,.68,.455],
                     c=[.77,.68,.5,.455],flip=[.77,.32,.68,.455])
n = 12
paths = np.asarray(list(product((0,1),repeat=n)),dtype=bool)
for num in (136,100,64,91):
    # Exhaustive fixed-arm paths, integer arithmetic.
    mass=0
    for string in paths.tolist():
        wins=0
        for i,bit in enumerate(string,1):
            wins+=bit
            if 25**i>=20*34**wins*16**(i-wins):
                k=sum(string)
                mass+=num**k*(200-num)**(n-k)
                break
    assert abs(mass/200**n-fixed(num/200,n))<1e-13

# Compare every selected index, stop time and mixture mean for a delayed
# adaptive policy with exact pathwise arithmetic. d=g=1, C=B.
agent=Agent('adaptive',len(paths))
choices=[]
unit=np.ones(len(paths),dtype=np.int8)
for t in range(n+2):
    if t>=2:
        agent.release(t,choices[t-2],unit,unit,paths[:,t-2])
    if t<n:
        choices.append(agent.choose(t))
indexed=np.array(choices).T
total=0
cross=0
for i,bits in enumerate(paths.tolist()):
    w=[Fraction(1),Fraction(1)]
    pending=[]
    when=258
    for t in range(n+2):
        if t>=2:
            arm=pending[t-2]
            w[arm]*=Fraction(25,34 if bits[t-2] else 16)
            if sum(w)>=40:
                when=min(when,t)
        if t<n:
            arm=1 if w[1]>w[0] else 0
            if t%4==0:
                arm=int(t%8!=0)
            pending.append(arm)
    assert when==agent.when[i] and pending==indexed[i].tolist()
    k=sum(bits)
    probability=Fraction(17**k*8**(n-k),25**n)
    total+=sum(w)*probability/2
    if when<258:
        cross+=probability
assert total==1 and 0<cross<Fraction(1,20)
print('adaptive paths',len(paths),'choices',n*len(paths),'mean wealth',total,'null hit',float(cross))
