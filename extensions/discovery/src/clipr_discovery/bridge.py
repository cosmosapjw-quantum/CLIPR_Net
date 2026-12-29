"""Inference on degree-two response graphs. Ordered cycle edges are indexed mod L.

Vertex i lies between edges i-1 and i. Its public number is their mean.
Nonzero entries of reports are signed measurements, not exact constraints.
Applications supply the ordered mask. No game or engine data enter this module.
"""
from itertools import product
import torch
from torch import nn


def menus():
    """Three components and at most two new probes. Cheapest ties first."""
    return sorted((m for m in product(range(3), repeat=3) if sum(m) <= 2),
                  key=lambda m: (sum(m), m))


def exact_rates(p=0.25):
    """Correctness by presence of a pin, prior report, new reports (0,1,2)."""
    if not 0 <= p <= 0.5:
        raise ValueError("symmetric error probability must lie in [0, 1/2]")
    a = 1 - p
    return torch.tensor([[.5, a, a], [a, a, 1-3*p*p+2*p**3],
                         [1., 1., 1.], [1., 1., 1.]], dtype=torch.float64)


def allocate(state, weights, rates, price=0.0):
    """Maximize predicted correct targets minus price for each new reading."""
    if (state.ndim != 2 or state.shape[1] != 3 or state.dtype != torch.long
            or ((state < 0) | (state > 3)).any() or rates.shape != (4, 3)
            or not torch.isfinite(rates).all() or not 0 <= price < float('inf')):
        raise ValueError("invalid states, prices or calibration")
    choices = torch.tensor(menus(), device=state.device)
    w = torch.as_tensor(weights, device=state.device, dtype=torch.float64)
    if w.shape != (3,) or not torch.isfinite(w).all() or (w < 0).any():
        raise ValueError("need three nonnegative weights")
    gains = (rates - rates[:, :1]).to(state.device, torch.float64)
    score = (gains[state[:, None, :], choices[None]] * w).sum(-1)
    return choices[(score - price*choices.sum(-1).double()).argmax(1)]


def _check(b, reports):
    if (b.ndim != 2 or reports.shape != b.shape or b.shape[1] < 6 or
            b.shape[1] % 2 or not b.is_floating_point() or reports.dtype != b.dtype
            or b.device != reports.device):
        raise ValueError("two matching float arrays, one even cycle of length >=6 per row")


def solve(b, reports):
    """Exact forced completion or orientation vote, an untrained control.

    A zero is a tie. Reject incompatible aggregate observations.
    """
    _check(b, reports)
    if not ((b == 0) | (b.abs() == 1)).all() or not (
            (reports == 0) | (reports.abs() == 1)).all():
        raise ValueError("invalid observation")
    cols = torch.arange(b.shape[1], device=b.device)
    parity = (1 - 2 * (cols % 2)).to(b)
    # Last nonzero vertex in the cyclic order, by one parallel prefix scan.
    hit = torch.where(b.ne(0), cols, -1).cummax(1).values
    latest = torch.where(hit < 0, hit[:, -1:], hit).clamp_min(0)
    pinned = (b * parity).gather(1, latest) * parity
    if not torch.equal(pinned + pinned.roll(1, 1), 2*b):
        raise ValueError("inconsistent vertex means")
    vote = (reports * parity).sum(1, keepdim=True) * parity
    return torch.where(hit[:, -1:] >= 0, pinned, vote)


class Direct(nn.Module):
    """A global nonlinear map over both directed views, without an iteration."""
    def __init__(self, width=32, limit=20):
        super().__init__()
        if limit < 6 or limit % 2:
            raise ValueError("need an even receptive field")
        self.limit = limit
        self.map = nn.Sequential(nn.Linear(2*limit, width), nn.SiLU(),
                                 nn.Linear(width, 1))

    def forward(self, b, reports):
        _check(b, reports)
        n, length = b.shape
        if length > self.limit:
            raise ValueError("direct receptive field exceeded")
        # For every target, aligned outgoing and incoming cyclic sequences.
        i = torch.arange(length, device=b.device)
        d = torch.arange(self.limit//2, device=b.device)[None]
        def view(direction):
            j = i[:, None] + direction*d
            return torch.stack((b[:, (j + (direction == 1)) % length],
                                reports[:, (j + direction) % length]), -1).reshape(n, length, -1)
        # Keep ten steps both ways. Short cycles wrap around instead of
        # activating previously unused input weights at larger test lengths.
        u, v = view(1), view(-1)
        x = torch.cat((torch.cat((u,v),-1), torch.cat((v,u),-1)))
        a, c = self.map(x).squeeze(-1).chunk(2)
        return (a + c) * .5


class Transport(nn.Module):
    """Shared directed recurrence with a learned sign, range and two gains.

    Evidence is emitted by a forced pair or an old/new measurement.
    When a pin exists, use only exact data. With neither source skip the scan.
    """
    def __init__(self):
        super().__init__()
        self.link = nn.Parameter(torch.zeros(()))
        self.gains = nn.Parameter(torch.zeros(2))

    def forward(self, b, reports):
        _check(b, reports)
        locked = b.ne(0).any(1)
        live = locked | reports.ne(0).any(1)
        keep = torch.where(live)[0]
        if keep.numel() == 0:
            return b.new_zeros(b.shape) + 0*self.link
        block = b[keep]
        reading = reports[keep]
        fixed = locked[keep, None]
        gains = self.gains.exp()
        signal = torch.where(fixed, block * gains[0], reading * gains[1])
        # A combined two-direction scan. Reverse also the incidence convention.
        other = torch.where(fixed, signal.roll(-1, 1), signal).flip(1)
        source = torch.cat((signal, other))
        clear = torch.cat((fixed, fixed)) & (source != 0)
        weight = self.link.clamp(-1., 1.) * (~clear)
        msg = source
        for _ in range(1, b.shape[1]):
            msg = source + weight * msg.roll(1, 1)
        a, c = msg.chunk(2)
        return b.new_zeros(b.shape).index_copy(0, keep, .5*(a+c.flip(1)))


def one_path(state, weights, touched, rates, price=0., activation=0., largest=False):
    """Choose at most one nonlocal completion and up to two probes on it.

    Only unsigned evidence is used here. touched counts targets adjacent to
    an exact pin. Other targets use a fixed tie guess when a path stays off.
    Returns component index (-1 means skip), number of probes and gross gain.
    """
    if (state.ndim != 2 or state.size(1) != 3 or state.dtype != torch.long
            or ((state < 0) | (state > 3)).any() or touched.shape != state.shape
            or rates.shape != (4,3) or not 0 <= price < float('inf')
            or not 0 <= activation < float('inf')):
        raise ValueError("invalid mask, rates or prices")
    w = torch.as_tensor(weights, dtype=torch.float64, device=state.device)
    if (w.shape != (3,) or not torch.isfinite(w).all() or (w<=0).any()
            or not torch.isfinite(touched).all() or not torch.isfinite(rates).all()
            or ((touched < 0) | (touched > w)).any()
            or ((state<2) & (touched>0)).any()):
        raise ValueError("invalid counts")
    gain = w[None,:,None] * (rates.to(w)[state]-.5) - .5*touched[...,None]
    # Sort by read count before argmax and let zero utility choose no work.
    net = gain - price*torch.arange(3,device=w.device,dtype=w.dtype) - activation
    if largest:
        only = torch.arange(3,device=w.device) == w.argmax()
        net = net.masked_fill(~only[None,:,None],-torch.inf)
    flat = net.transpose(1,2).reshape(len(state),9)
    value, which = flat.max(1)
    k, c = which//3, which%3
    keep = value > 0
    delta = gain[torch.arange(len(which),device=w.device),c,k]
    return torch.where(keep,c,-1), torch.where(keep,k,0), torch.where(keep,delta,0)
