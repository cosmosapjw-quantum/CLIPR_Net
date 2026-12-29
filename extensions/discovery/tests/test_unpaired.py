import torch
import numpy as np
import pytest
from clipr_discovery.unpaired import G, KINDS, Reader, ordered, regions, cell

def test_partition():
    a=np.zeros((G,28))
    assert not regions(a).any()
    a[:30,1]=1
    a[30:,2]=-1
    assert np.array_equal(regions(a),np.arange(G)>=30)
    assert np.array_equal(regions(a*7),regions(a))
    with pytest.raises(ValueError):
        regions(a*np.nan)
    assert cell(torch.tensor([-1.,1.])).tolist()==[0,G-1]

def test_set():
    torch.manual_seed(3289)
    i=torch.arange(8)[None].expand(32,-1)
    x=torch.randint(2,i.shape).float()*2-1
    z=torch.rand(32)*2-1
    for k in KINDS:
        f=Reader(k)
        d=f(i,x,z)
        torch.testing.assert_close(d,f(i.roll(1,1),x.roll(1,1),z))
        if k!='moment':
            d.square().mean().backward()
            assert all(torch.isfinite(v.grad).all() for v in f.parameters())
    with pytest.raises(ValueError):
        ordered(i*0,x)
