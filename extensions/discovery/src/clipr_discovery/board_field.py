"""Opt-in square-board probe. The forward path has no shortlist or queried coordinates."""
import math
import torch
from torch import nn
from torch.nn import functional as F


FAMILIES=('cnn', 'graph', 'transformer', 'capsule', 'capsule_se', 'capsule_attn')


class BoardField(nn.Module):
    """One score per board site. Inputs have own, other, row and column planes."""
    def __init__(self, family, side, *, fused=False):
        super().__init__()
        if family not in FAMILIES or type(side) is not int or side < 2:
            raise ValueError("unknown architecture or invalid side")
        self.family=family
        self.side=side
        self.fused=fused
        self.caps=family.startswith('capsule')
        if family in ('graph', 'transformer'):
            self.stem=nn.Linear(4,12)
        else:
            self.stem=nn.Sequential(nn.Conv2d(4,12,3,padding=1), nn.SiLU())
        if family=='cnn':
            self.block=nn.Sequential(nn.Conv2d(12,12,3,padding=1), nn.SiLU(),
                                     nn.Conv2d(12,12,3,padding=1))
        if family=='graph':
            self.layers=nn.ModuleList([nn.Linear(24,12) for _ in range(2)])
            p=torch.arange(side**2)
            z=torch.stack([p//side,p%side],1)
            a=(z[:,None,:]-z[None,:,:]).abs().amax(2).eq(1).float()
            self.register_buffer('adj',a/a.sum(1,keepdim=True))
        if family in ('transformer','capsule_attn'):
            self.norm=nn.LayerNorm(12)
            self.qkv=nn.Linear(12,36)
            self.out=nn.Linear(12,12)
        if family=='transformer':
            self.ff=nn.Sequential(nn.LayerNorm(12),nn.Linear(12,24),nn.SiLU(),
                                  nn.Linear(24,12))
        if self.caps:
            self.prior=nn.Linear(12,3)
            self.vote=nn.Linear(12,12)
            if family=='capsule_se':
                self.se=nn.Sequential(nn.Linear(12,4),nn.SiLU(),nn.Linear(4,12),nn.Sigmoid())
        self.head=nn.Sequential(nn.Linear(16 if self.caps else 12,12),
                                nn.SiLU(), nn.Linear(12,1,bias=False))

    def _attend(self,x,flat):
        b,n,d=x.shape
        q,k,v=self.qkv(self.norm(x)).view(b,n,3,2,6).permute(2,0,3,1,4)
        if self.fused and not flat:
            y=F.scaled_dot_product_attention(q,k,v)
        else:
            weights=(q@k.transpose(-2,-1)/math.sqrt(6)).softmax(-1)
            if flat:
                weights=torch.full_like(weights,1/n)
            y=weights@v
        return x+self.out(y.transpose(1,2).reshape(b,n,d))

    def _lift(self,x):
        b,n,d=x.shape
        votes=self.vote(x).view(b,n,3,4)
        logits=self.prior(x)
        for step in range(2):
            weights=logits.softmax(-1)
            s=(votes*weights[...,None]).sum(1)/math.sqrt(n)
            length=torch.linalg.vector_norm(s,dim=-1,keepdim=True)
            field=length*s/(1+length.square())
            if not step:
                logits=logits+(votes*field[:,None]).sum(-1)
        return weights@field

    def forward(self,board,intervention=None):
        if board.ndim!=4 or board.shape[1:]!=(4,self.side,self.side):
            raise ValueError("expected [batch,4,side,side]")
        if intervention not in (None,'flat','no_lift'):
            raise ValueError("unknown intervention")
        if intervention=='flat' and self.family not in ('capsule_attn','capsule_se','transformer'):
            raise ValueError("no gate to flatten")
        if intervention=='no_lift' and not self.caps:
            raise ValueError("no field to ablate")
        if self.family in ('graph','transformer'):
            x=self.stem(board.flatten(2).transpose(1,2))
            if self.family=='graph':
                for layer in self.layers:
                    x=x+F.silu(layer(torch.cat((x,self.adj@x),2)))
        else:
            x=self.stem(board)
            if self.family=='cnn':
                x=x+self.block(x)
            x=x.flatten(2).transpose(1,2)
        if self.family in ('transformer','capsule_attn'):
            x=self._attend(x,intervention=='flat')
            if self.family=='transformer':
                x=x+self.ff(x)
        if self.family=='capsule_se':
            gates=self.se(x.mean(1))
            if intervention=='flat':
                gates=gates.mean(1,keepdim=True)
            x=x*gates[:,None,:]
        if self.caps:
            lift=self._lift(x)
            x=torch.cat((x,torch.zeros_like(lift) if intervention=='no_lift' else lift),2)
        return self.head(x).squeeze(-1)


def margin(scores,pair):
    """One ordered comparison of two precomputed site scores per board."""
    v=scores.gather(1,pair)
    return v[:,0]-v[:,1]
