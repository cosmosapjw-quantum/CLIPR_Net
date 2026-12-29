import numpy as np
import pytest
from importlib.resources import files
from clipr_discovery.diagnostic import channels, compile_votes


def test_conditioning():
    ratios, best = channels()
    assert np.array_equal(best, [0,2,1])
    assert ratios.shape == (11,2,3)
    assert ratios.flags.c_contiguous and ratios.dtype==np.float64
    np.testing.assert_allclose(np.exp(ratios[0,1]), [.68/.905,.725/.905,.725/.905])
    assert files("clipr_discovery").joinpath("diagnostic.cpp").is_file()


def test_roles():
    a=np.zeros((2,28))
    a[0,[0,1,13,22]]=[-5,4,-3,1]
    a[1,[0,13,22]]=[1,5,-4]
    assert compile_votes(a,[0,1]).tolist()==[[-1,-14,23],[14,-23,1]]
    with pytest.raises(ValueError):
        compile_votes(a,[0,2])
    with pytest.raises(ValueError):
        compile_votes(a*np.nan,[0,1])
