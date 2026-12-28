"""Diagnostic after observing failures of end-to-end training. No test-time fitting."""
import sys, json
import torch
from torch import nn
import collision as c

Base=c.Router


class Contrast(nn.Module):
    """Unlabelled contrast calibration, with a frozen encoder and a learned policy."""
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.net=Base(kind)
        self.net.table=nn.Identity()
        self.net.requires_grad_(False)
        self.src=self.net.src if kind in ('conv','field') else None
        # No indices, hidden roles, signs or maps supplied to the learner.
        x=c.scene(c.gen(torch.initial_seed()+70111))[0][0]
        if kind=='triple':
            h=c.features(x,kind)
        else:
            h=self.net(x,None)
        lo,hi=h.amin(0),h.amax(0)
        self.index=int((hi-lo).argmax())
        self.register_buffer('mid',(lo+hi)[self.index]/2)
        self.register_buffer('scale',(hi-lo)[self.index]/2)
        self.head=nn.Linear(1,c.D*c.D)
        if kind=='triple':
            self.register_buffer('offsets',c.tri[self.index].clone())
            self.register_buffer('u',c.t1[self.index].clone())
            self.register_buffer('v',c.t2[self.index].clone())

    def forward(self,x,name,mode='live'):
        if self.kind=='triple':
            value=(x*x[:,self.u]*x[:,self.v]).sum(1)
        else:
            value=self.net(x,None,mode)[:,self.index]
        z=(value-self.mid)/self.scale.clamp_min(1e-6)
        return self.head(z[:,None]).view(-1,c.D,c.D)[torch.arange(len(x)),name]


def main():
    c.Router=Contrast
    c.ARMS=('triple','conv','field')
    c.SEEDS=range(1639900,1639908)
    c.main(sys.argv[1])


if __name__=='__main__':
    main()
