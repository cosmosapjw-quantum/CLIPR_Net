"""Optional algebraic readout of the attention module with uniform weights."""
from run import torch
from torch.nn import functional as F
@torch.no_grad()
def forward(m,x):
    h=m.a(x).tanh()
    mean_v=F.linear(h.mean(1),m.qkv.weight[16:],m.qkv.bias[16:])
    shared=F.linear(mean_v,m.b.weight[:,16:],m.b.bias)
    local=F.linear(h,m.b.weight[:,:16])
    return m.c((local+shared[:,None,:]).tanh().mean(1))
