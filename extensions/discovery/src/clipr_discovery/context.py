"""Discover one pair per batch member. The learner sees no latent role or truth table."""
import numpy as np
import torch
from torch import nn


def locate(x, y, symbols=12):
    """Integer x[batch, trials, 2, ports], sign y[batch, trials]. First maximum in row order."""
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 4 or x.shape[2] != 2 or min(x.shape) < 1 or y.shape != x.shape[:2]:
        raise ValueError("expected a nonempty pair of banks and one label per trial")
    if type(symbols) is not int or symbols < 2 or x.dtype.kind not in 'iu' or x.min()<0 or x.max()>=symbols:
        raise ValueError("invalid alphabet")
    if y.dtype.kind not in 'ifu' or not np.all((y==1)|(y==-1)):
        raise ValueError("labels must be signs")
    b,n,_,k = x.shape
    x = x.astype(np.int64,copy=False)
    cells = x[:,:,0,:,None]*symbols+x[:,:,1,None,:]
    offset = np.arange(b*k*k).reshape(b,1,k,k)*symbols**2
    idx = (cells+offset).ravel()
    length = b*k*k*symbols**2
    count = np.bincount(idx,minlength=length).reshape(b,k*k,-1)
    signed = np.bincount(idx,np.repeat(y.ravel(),k*k),minlength=length).reshape(b,k*k,-1)
    score = (signed**2/np.maximum(1,count)).sum(-1)
    win = score.argmax(1)
    t = np.arange(b)
    return (np.stack(divmod(win,k),1),
            torch.tensor(np.stack((signed[t,win],count[t,win]),1),dtype=torch.float32)
            .reshape(b,2,symbols,symbols))


def tr(a):
    return a.transpose(-1,-2)


def off(a):
    return a - torch.diag_embed(a.diagonal(dim1=-2,dim2=-1))


def moments(x):
    r = off(x@tr(x))
    h = x.abs()
    n = off(h@tr(h))
    return r, n


def transport(x, r, n, pars):
    # Conditional weights for irreplaceable evidence, positive and reversed profiles.
    gain, overlap = pars
    same = gain*r + overlap*n
    opp = -gain*r + overlap*n
    def weights(a):
        return off(a.masked_fill(torch.eye(a.shape[-1],device=x.device,dtype=torch.bool),-torch.inf)
                   .softmax(-1))
    return weights(same), weights(opp)


class Field(nn.Module):
    """Direct conditional statistics or 1/2 rounds of tied, context-dependent profile attention."""
    def __init__(self, rounds=0):
        super().__init__()
        if type(rounds) is not int or rounds not in (0,1,2):
            raise ValueError("choose zero, one or two rounds")
        self.rounds = rounds
        self.head = nn.Sequential(nn.Linear(12,24),nn.SiLU(),nn.Linear(24,1))
        if rounds:
            self.scale = nn.Parameter(torch.tensor([0.8,-0.35]))
        if rounds == 2:
            self.blend = nn.Parameter(torch.tensor([1.,-1.,0.]))

    def forward(self, stats, *, exchange=False, trace=False):
        """Return logits over raw symbol pairs, with optional first/last learned affinities."""
        if stats.ndim!=4 or stats.shape[1]!=2 or stats.shape[2]!=stats.shape[3] or stats.shape[2]<2:
            raise ValueError("require [items, 2, alphabet, alphabet]")
        s, n = stats.unbind(1)
        x = s.tanh()
        f = [x, s.asinh(), n.log1p(), -x.sum(2,True).expand_as(x)/3,
             -x.sum(1,True).expand_as(x)/3]
        a, u = moments(x)
        b, v = moments(tr(x))
        # Balance and three-edge evidence are available even to the direct model.
        f += [(a@x)/12, ((a/(1+u))@x)/3, (x@tr(b/(1+v)))/3]
        history = []
        if self.rounds == 0:
            # Strong direct baseline. Higher polynomial moments of profile correlation.
            for r, m, z, reverse in [(a,u,x,False),(b,v,tr(x),True)]:
                for power in [2,3]:
                    d = ((r/(1+m)).pow(power)@z)
                    f.append(tr(d) if reverse else d)
        else:
            q=x
            for step in range(self.rounds):
                if step:
                    a,u=moments(q)
                    b,v=moments(tr(q))
                A,U = transport(q,a,u,self.scale)
                B,V = transport(tr(q),b,v,self.scale)
                if exchange:
                    if len(q)%2:
                        raise ValueError("exchange requires paired contexts")
                    order=torch.arange(len(q),device=q.device)^1
                    A,B,U,V=(t[order] for t in (A,B,U,V))
                if trace:
                    history.append((A,B,U,V))
                l, r = A@x, x@tr(B)
                neg = (U@x + x@tr(V))/2
                both = l@tr(B)
                if step+1<self.rounds:
                    w = self.blend
                    q = (s + w[0]*(l+r)/2 + w[1]*neg + w[2]*both).tanh()
            f.extend([l,r,neg,both])
        out = self.head(torch.stack(f,-1)).squeeze(-1)
        return (out,history) if trace else out
