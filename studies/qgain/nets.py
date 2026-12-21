"""Quartz dual small nets. rel=1 for free cell pairs, otherwise a channel mixer."""
import torch
from torch import nn

class Mix(nn.Module):
    def __init__(self,rel):
        super().__init__()
        self.rel = bool(rel)
        self.qkv = nn.Linear(9,27)
    def forward(self,x):
        q,k,v = self.qkv(x).chunk(3,-1)
        if self.rel:
            a = torch.softmax(q @ k.transpose(1,2) / 3.,-1)
            return x + a @ v
        a = torch.softmax(q.transpose(1,2) @ k / 3.,-1)
        return x + v @ a.transpose(1,2)

class Pattern(nn.Module):
    def __init__(self,rel):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(17,24,3,padding=1),nn.SiLU(),
                                  nn.Conv2d(24,24,3,padding=1),nn.SiLU(),
                                  nn.Conv2d(24,9,1))
        self.mix = Mix(rel)
        self.head = nn.Sequential(nn.Flatten(),nn.Linear(81,48),nn.SiLU(),nn.Linear(48,9))
    def forward(self,x):
        return self.head(self.mix(self.conv(x).flatten(2).transpose(1,2)))

class Feedback(nn.Module):
    def __init__(self,rel):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(8,9),nn.SiLU())
        self.mix = Mix(rel)
        self.head = nn.Sequential(nn.Flatten(),nn.Linear(81,9))
    def forward(self,x):
        return x[:,:,0] + self.head(self.mix(self.inp(x)))
