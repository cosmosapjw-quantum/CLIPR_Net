"""Frozen player, no shadow allocator. Clock is single-process CPU; track elapsed as well."""
from pathlib import Path
import sys
ME=Path(__file__).resolve().parent
sys.path.insert(0,str(ME.parent/'azopen'))
import run as a

from run import torch,np,g
N=96; M=12; B=72


def train(seed,env):
    rng=np.random.default_rng(30000+seed)
    s=rng.choice(a.TRAIN,4096)
    j=rng.integers(0,3,4096)
    data,cost=a.play(seed,'train',env,s,j)
    ix=np.vstack([rng.integers(0,n,(80,128)) for n in (2048,4096)])
    y=torch.tensor((3*np.eye(3)[j]-1)*data[:,2:3])
    torch.manual_seed(seed);m=a.Selector(True)
    opt=torch.optim.Adam(m.parameters(),lr=.005,weight_decay=.0005,foreach=False)
    for sel in ix:
        p,_=m(a.X[s[sel]])
        loss=(p-y[sel]).square().sum(1).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return m.eval().requires_grad_(False),data,cost
