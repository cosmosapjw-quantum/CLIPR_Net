"""Scores for a learned proposal. No game rules enter this module."""
import torch
from torch import nn
import torch.nn.functional as F

def planes(x):
    return torch.stack((x.eq(1), x.eq(-1), x.eq(0)),1).float()

class Initial(nn.Module):
    def __init__(self):
        super().__init__()
        self.score=nn.Sequential(nn.Conv2d(3,12,3,padding=1),nn.SiLU(),nn.Conv2d(12,1,3,padding=1))
    def forward(self,x):
        return self.score(x).flatten(1)

class Propose(nn.Module):
    def __init__(self,mode,width=20):
        super().__init__()
        assert mode in ('direct','attention','revise')
        self.mode=mode
        self.stem=nn.Conv2d(3,width,3,padding=1)
        self.ops=nn.ModuleList([nn.Conv2d(width,width,3,padding=1) for _ in range(4)])
        gen=torch.Generator().manual_seed(671)
        self.skip=[int(torch.randint(i,(1,),generator=gen)) for i in range(1,4)]
        self.head=nn.Sequential(nn.Linear(2*width,width),nn.SiLU(),nn.Linear(width,1))
        if mode!='direct':
            self.votes=nn.Linear(width,2*8+width)
            self.lift=nn.Linear(width,width)
            self.gate=nn.Linear(width,width)

    def forward(self,x,intervene=None,inspect=False):
        h=[F.silu(self.stem(x))]
        for i,op in enumerate(self.ops):
            z=h[-1] if i==0 else .5*(h[-1]+h[self.skip[i-1]])
            h.append(h[-1]+F.silu(op(z)))
        origin=h[-1].flatten(2).transpose(1,2)
        v=origin
        record=[]
        if self.mode!='direct' and intervene!='off':
            mask=torch.eye(v.size(1),dtype=torch.bool,device=v.device)
            for tick in range(1 if self.mode=='attention' or intervene=='once' else 2):
                q,k,u=torch.split(self.votes(v),(8,8,v.size(-1)),dim=-1)
                if intervene=='permute':
                    k=k.roll(1,dims=1)
                if tick==0 or intervene!='cached':
                    a=(q@k.transpose(1,2)/8**.5).masked_fill(mask,-torch.inf).softmax(-1)
                pred=a@u
                if self.mode=='attention':
                    v=origin+self.lift(pred)*self.gate(origin).sigmoid()
                else:
                    v=origin+self.lift(u-pred)*self.gate(pred).sigmoid()
                if inspect:
                    record.append((q,k,a,pred))
        logits=self.head(torch.cat((v,v.mean(1,keepdim=True).expand_as(v)),dim=-1)).squeeze(-1)
        return (logits,record) if inspect else logits

def menu(old,new,legal):
    available=legal.clone()
    actions=[]
    for scores in (old,old,new):
        j=scores.masked_fill(~available,-torch.inf).argmax(-1,keepdim=True)
        actions.append(torch.where(available.any(-1,keepdim=True),j,-1))
        available.scatter_(1,j,False)
    return torch.cat(actions,1),new.masked_fill(available|~legal,-torch.inf).argmax(-1)
