from importlib.resources import files
import numpy as np
import pytest
import torch
from clipr_discovery.reopen import Response, patterns, indices, direct, table

def test_symmetry():
    h=patterns()
    assert torch.equal(indices(h),torch.arange(16))
    net=Response()
    assert torch.equal(net(h),-net(-h))
    assert torch.equal(net(h),net(h[:,[0,2,1,3]]))
    net(h).square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
    assert files("clipr_discovery").joinpath("reopen.cpp").is_file()

def test_pooling():
    c=torch.zeros(2,16)
    assert (direct(c)==.5).all()
    c[1,2]=3
    p=direct(c)
    assert p[4]==.8 and p[2]==.8 and p[13]==.2
    logs=table(p)
    assert logs.flags.c_contiguous and logs.dtype==np.int32
    assert np.abs(np.exp(logs[1]/1e6)-p.numpy()).max()<6e-7

def test_invalid():
    for x in [np.zeros(15),np.full(16,np.nan),np.ones(16)*1.1]:
        with pytest.raises(ValueError):
            table(x)
    with pytest.raises(ValueError):
        direct(-torch.ones(2,16))
