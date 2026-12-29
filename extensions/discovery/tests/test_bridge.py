import itertools
import pytest
import torch

from clipr_discovery.bridge import Direct, Transport, allocate, exact_rates, menus, solve


def test_completion_and_reflection():
    # Every 8-edge assignment including zero-margin alternating ambiguity.
    y=torch.tensor(list(itertools.product((-1.,1.),repeat=8)))
    b=(y+y.roll(1,1))*.5
    reports=torch.zeros_like(b)
    reports[:,0]=y[:,0]
    assert torch.equal(solve(b, reports).sign(),y)
    assert solve(b, 0*reports).eq(0).sum()==16
    net=Transport()
    with torch.no_grad():
        net.link.fill_(-1.)
    assert torch.equal(net(b,reports).sign(),y)
    for reader in (Direct(),net,solve):
        f=reader(b,reports)
        assert torch.allclose(reader(b.roll(3,1),reports.roll(3,1)),f.roll(3,1),atol=1e-6)
        assert torch.allclose(reader(b.roll(-1,1).flip(1),reports.flip(1)),f.flip(1),atol=1e-6)


def test_noisy_majority_and_degenerate():
    z=torch.zeros(1,8)
    a=z.clone()
    a[0,:3]=torch.tensor([1.,1.,1.])
    assert solve(z,a)[0,0]==1
    a[:,2]=0
    assert solve(z,a).eq(0).all()
    b=z.clone()
    b[:,0]=1
    with pytest.raises(ValueError):
        solve(b,a)
    with pytest.raises(ValueError):
        exact_rates(.6)
    with pytest.raises(ValueError):
        Direct()(z[:,:7],a[:,:7])
    with pytest.raises(ValueError):
        allocate(torch.tensor([[0,-1,0]]),[4,8,12],exact_rates())
    assert exact_rates(.5)[1].eq(.5).all()
    assert exact_rates(0)[0,1]==1


def test_selection_and_population():
    states=torch.tensor(list(itertools.product(range(4),repeat=3)))
    w=torch.tensor([4,8,12])
    rates=exact_rates()
    a=allocate(states,w,rates)
    assert len(menus())==10 and a.sum()==88
    assert (rates[states,a]*w).sum().item()==2719/2
    assert allocate(states,w,rates,4).sum()==0
    assert allocate(torch.tensor([[0,3,1]]),w,rates).tolist()==[[0,0,2]]
    assert allocate(torch.tensor([[0,3,1]]),w,rates,.25).tolist()==[[1,0,0]]


def test_skip_and_gradient():
    net=Transport()
    b=torch.zeros(5,12)
    y=net(b,b)
    assert (y==0).all()
    y.sum().backward()
    assert net.link.grad==0
    b[:,1]=1
    net(b,b).sum().backward()
    assert net.link.grad.abs()>0


def test_one_route():
    from clipr_discovery.bridge import one_path
    h=torch.tensor([[0,2,1],[2,2,2],[0,0,0]])
    pinned=torch.tensor([[0,3,0],[4,8,12],[0,0,0]])
    c,k,g=one_path(h,[4,8,12],pinned,exact_rates())
    assert c.tolist()==[2,-1,2] and k.tolist()==[2,0,1]
    assert g.tolist()==[4.125,0,3.]
    assert one_path(h,[4,8,12],pinned,exact_rates(),activation=6)[0].max()==-1
