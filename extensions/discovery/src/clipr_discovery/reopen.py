"""Likelihood calibration on a learned signed matching, in a binary task."""
import numpy as np
import torch
from torch import nn

def patterns():
    return 2*((torch.arange(16)[:,None]>>torch.arange(4))%2).float()-1

def indices(inputs):
    return ((inputs>0).long()*torch.tensor([1,2,4,8])).sum(1)

class Response(nn.Module):
    """Exchangeable weak roles and equivariance under joint sign reversal."""
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(3,16),nn.SiLU(),nn.Linear(16,1))

    def forward(self,h):
        u=torch.stack((h[:,0],h[:,1]+h[:,2],h[:,3]),1)
        return ((self.layers(u)-self.layers(-u))*.5).flatten()

def direct(counts):
    """Laplace predictive probabilities after grouping by the two symmetries."""
    if counts.shape!=(2,16) or not torch.isfinite(counts).all() or (counts<0).any():
        raise ValueError('expected finite nonnegative counts of shape (2,16)')
    x=patterns()
    aligned=counts[1]+counts[0].flip(0)
    group=(x[:,0,None]==x[:,0])&(x[:,3,None]==x[:,3])
    w=x[:,1]+x[:,2]
    total=(group&(w[:,None]==w)).to(aligned)@aligned
    return (1+total)/(2+total+total.flip(0))

def table(p):
    p=np.asarray(p,dtype=np.float64)
    if p.shape!=(16,) or not np.isfinite(p).all() or not ((0<=p)&(p<=1)).all():
        raise ValueError('expected 16 Bernoulli probabilities')
    return np.rint(1e6*np.log(np.clip(np.stack((1-p,p)),1e-5,1-1e-5))).astype(np.int32)
