import numpy as np
import pytest
from clipr_discovery.monitor import Monitor

def test_validated_public_input_and_delay():
    w=np.ones((96,28))
    gate=Monitor(w,np.zeros(96),2,"passive",12)
    x=np.ones((2,8))
    ctx=np.zeros(2)
    good=np.tile(np.arange(8),(2,1))
    args=(x,ctx,np.ones(2),None)
    with pytest.raises(ValueError):
        gate.step(good*0,*args)
    with pytest.raises(ValueError):
        gate.step(good,x,ctx,np.zeros(2),None)
    assert gate.t==0
    for i in range(11):
        d,use,single,off=gate.step(good,x,ctx,-np.ones(2),None if i<2 else np.zeros(2,dtype=bool))
        assert (use^single).all()
        assert (off==(i==10)).all()
    assert not use.any() and single.all() and (d==-1).all()
