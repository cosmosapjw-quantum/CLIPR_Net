"""Research readers of eight persistent identities, with no known links or cuts."""
import numpy as np
import torch
from torch import nn

G=96
KINDS=('direct','se','attention','both','raw','moment')


def ordered(names,values):
    """Names must be a permutation of 0..7 on each row."""
    if names.ndim!=2 or names.shape[1]!=8 or names.shape!=values.shape:
        raise ValueError("need eight named signs")
    if not torch.all(names.sort(1).values==torch.arange(8,device=names.device)):
        raise ValueError("missing or repeated identity")
    return torch.empty_like(values).scatter_(1,names,values)


def cell(z):
    return ((z+1)*(G/2)).long().clamp(0,G-1)


def regions(w,price=2.):
    """Exact penalized least squares on the finite grid. No region count is given."""
    a=np.asarray(w,dtype=np.float64)
    if a.shape!=(G,28) or not np.isfinite(a).all() or price<0:
        raise ValueError("invalid response field")
    a=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1.e-12)
    u=np.vstack((np.zeros((1,28)),np.cumsum(a,axis=0)))
    cost=np.zeros(G+1)
    start=np.zeros(G+1,dtype=int)
    cost[0]=-price
    for j in range(1,G+1):
        d=u[j]-u[:j]
        # The sum of squared row norms cancels between partitions.
        c=cost[:j]+price-np.einsum('ij,ij->i',d,d)/np.arange(j,0,-1)
        i=int(c.argmin())
        cost[j],start[j]=c[i],i
    cuts=[]
    j=G
    while start[j]:
        j=int(start[j])
        cuts.append(j)
    return np.searchsorted(cuts[::-1],np.arange(G),side='right')


class Reader(nn.Module):
    """Map an unordered observation and scalar context to one binary logit."""
    def __init__(self,kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError("unsupported reader")
        self.kind=kind
        self.register_buffer('grid',(torch.arange(G)[:,None]+.5)*2/G-1)
        self.register_buffer('edges',torch.triu_indices(8,8,1))
        if kind=='moment':
            self.register_buffer('sums',torch.zeros(G,28))
            self.register_buffer('n',torch.zeros(G,1))
        elif kind=='raw':
            self.mlp=nn.Sequential(nn.Linear(9,96),nn.SiLU(),nn.Linear(96,64),
                                   nn.SiLU(),nn.Linear(64,1))
        else:
            self.stem=nn.Sequential(nn.Linear(1,48),nn.SiLU(),nn.Linear(48,96))
            self.out=nn.Linear(12,8)
            if kind in ('se','both'):
                self.se=nn.Sequential(nn.Linear(12,4),nn.SiLU(),nn.Linear(4,12),nn.Sigmoid())
            if kind in ('attention','both'):
                self.attn=nn.Linear(12,36,bias=False)

    def products(self,x):
        i,j=self.edges
        return x.index_select(1,i)*x.index_select(1,j)

    def field(self,flat=''):
        if self.kind=='moment':
            return self.sums/self.n.clamp_min(1)
        if self.kind=='raw':
            idx=torch.arange(256,device=self.grid.device)[:,None]
            x=2*((idx>>torch.arange(8,device=idx.device))%2).float()-1
            a=torch.cat((x[None].expand(G,-1,-1),self.grid[:,None].expand(-1,256,-1)),2)
            return self.mlp(a).squeeze(-1)@self.products(x)/256
        h=self.stem(self.grid).view(G,8,12)
        if hasattr(self,'se'):
            g=self.se(h.mean(1))
            if flat=='se':
                g=g.mean(1,keepdim=True)
            h=h*g[:,None]
        if hasattr(self,'attn'):
            q,k,v=self.attn(h).chunk(3,-1)
            prob=torch.softmax((q@k.transpose(1,2))/(12**.5),dim=-1)
            if flat=='attention':
                prob=torch.full_like(prob,1./8)
            h=h+prob@v
        mat=self.out(h)
        i,j=self.edges
        return .5*(mat[:,i,j]+mat[:,j,i])

    def forward(self,names,values,z):
        x=ordered(names,values)
        ix=cell(z)
        if self.kind=='raw':
            return self.mlp(torch.cat((x,self.grid[ix]),1)).squeeze(1)
        return (self.products(x)*self.field()[ix]).sum(1)
