"""General board model: a direct path and a relational branch that can be skipped per row.

Every row first pays for the trunk and the direct head. The relational branch
(static wiring, capsule votes, content-role binding, ALIN messages, held-out
reconstruction, signed response and local correction) can run on a subset.
Each component has its own switch in
:class:`BoardConfig`, so one intervention can be studied at a time.

Two guarantees are available.

* ``select=None`` runs every row. For a configuration that the research
  model :class:`clipr_net.model.CliprBoard` also offers, parameters, outputs and
  gradients are identical to it. On CUDA, gradient identity requires
  ``torch.use_deterministic_algorithms(True)`` because ``gather`` backward
  atomics (ALIN) and cuDNN convolution weight gradients are nondeterministic
  under default settings; ``torch.backends.cudnn.deterministic = True`` alone is
  insufficient for relational configurations with ALIN (set
  ``CUBLAS_WORKSPACE_CONFIG`` for general GEMMs on CUDA).
* With ``bound=eps`` the correction before addition is bounded by eps in
  the logit dtype. Rounded endpoints certify the winner of each skipped row.
  A rounded sum minus its base can exceed eps. For deterministic dense
  decisions on the same input batch, use ``select="strict"``. Partial gathers
  in ``"certified"`` can change arithmetic on executed rows, including ALIN
  neighbour choices. No mode guarantees dense training after skipping.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from .contract import ContractError
from .cost import NULL
from .model import squash

__all__ = ["BoardConfig", "NumericalError", "RelationalBoard", "decide", "sfl_loss"]

LEGACY = {
    "mlp": dict(trunk="mlp", relational=False),
    "cnn": dict(relational=False),
    "plain": dict(residual=False, relational=False),
    "full": {},
    "chain": dict(wiring="chain"),
    "flat": dict(neighbors="uniform"),
    "unbound": dict(binding=False),
    "nohr": dict(hr=False, crs=False, lc=False),
}


class NumericalError(ArithmeticError):
    """Non-finite direct-path logit, or relational branch staying non-finite after
    fallback rows were zeroed (update on a zeroed row or corrected logit on a kept row)."""


@dataclass(frozen=True)
class BoardConfig:
    """Shape and independent switches of a :class:`RelationalBoard`.

    residual    skip connection around the second convolution block
    relational  build the relational branch at all
    wiring      ``dag``: learned gates to a sampled earlier state; ``chain``: none
    votes       one agreement step that reassigns roles from capsule votes
    binding     content-role binding; off pools content uniformly over roles
    alin        messages between role slots
    neighbors   ``top2``: input-dependent neighbours; ``uniform``: all, equal weight
    hr          held-out reconstruction of each site from the other sites
    crs         signed response of each site, relative to HR when present
    lc          learned gate on the signed correction
    bound       if set, bound the raw correction in the logit dtype before addition
    """

    in_channels: int
    height: int
    width: int
    outputs: int
    hidden: int = 12
    roles: int = 4
    trunk: str = "cnn"
    residual: bool = True
    relational: bool = True
    wiring: str = "dag"
    votes: bool = True
    binding: bool = True
    alin: bool = True
    neighbors: str = "top2"
    hr: bool = True
    crs: bool = True
    lc: bool = True
    bound: float | None = None
    seed: int = 17

    def __post_init__(self):
        sizes = (self.in_channels, self.height, self.width, self.outputs)
        if any(not isinstance(v, int) or v < 1 for v in sizes):
            raise ContractError("channels, height, width and outputs must be positive integers")
        if self.height * self.width < 2 or self.hidden < 2 or self.roles < 2:
            raise ContractError("at least two sites, two channels and two roles are required")
        if self.trunk not in ("cnn", "mlp") or self.wiring not in ("dag", "chain"):
            raise ContractError("unknown trunk or wiring")
        if self.neighbors not in ("top2", "uniform"):
            raise ContractError("unknown neighbour rule")
        if self.trunk == "mlp" and self.relational:
            raise ContractError("the MLP trunk has no site states for a relational branch")
        if self.bound is not None and not (math.isfinite(self.bound) and self.bound > 0):
            raise ContractError("bound must be positive and finite")

    @classmethod
    def legacy(cls, in_channels, height, width, outputs, style, hidden=12, seed=17):
        """The configuration equal to ``CliprBoard(..., style)``."""
        if style not in LEGACY:
            raise ContractError(f"unknown style {style!r}")
        return cls(in_channels, height, width, outputs, hidden=hidden, seed=seed, **LEGACY[style])

    def with_(self, **changes):
        return replace(self, **changes)


class RelationalBoard(nn.Module):
    """Input ``B x C x H x W``. Output ``B x outputs`` logits."""

    def __init__(self, config: BoardConfig):
        super().__init__()
        self.config = c = config
        self.n = n = c.height * c.width
        self.dim = d = c.hidden
        self.size = (c.in_channels, c.height, c.width)
        self.fallbacks = 0
        if c.trunk == "mlp":
            self.mlp = nn.Sequential(
                nn.Flatten(), nn.Linear(n * c.in_channels, 64), nn.SiLU(),
                nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, c.outputs),
            )
            return
        kernel = (1, 3) if c.height == 1 else (3, 3)
        pad = (kernel[0] // 2, 1)
        # Creation order matches CliprBoard so that a shared seed gives shared weights.
        self.stem = nn.Conv2d(c.in_channels, d, kernel, padding=pad)
        self.res = nn.Sequential(nn.Conv2d(d, d, kernel, padding=pad), nn.SiLU(), nn.Conv2d(d, d, 1))
        self.base = nn.Sequential(nn.Flatten(), nn.Linear(n * d, 32), nn.SiLU(), nn.Linear(32, c.outputs))
        if not c.relational:
            return
        rng = random.Random(c.seed)
        self.parents = (0, rng.randrange(2), rng.randrange(3))
        self.wire = nn.ModuleList(nn.Linear(d, d) for _ in self.parents)
        self.edge_logits = nn.Parameter(torch.zeros(len(self.parents)))
        self.cap = nn.Linear(d, 2 * d + 1)
        self.role = nn.Linear(d, c.roles)
        if c.votes:
            self.vote = nn.Linear(d, d)
        if c.alin:
            self.att = nn.Linear(d, 3 * d)
            self.msg = nn.Linear(2 * d, d)
        self.decode = nn.Linear(d, d)
        if c.hr:
            self.hr = nn.Linear(c.in_channels, c.in_channels)
        if c.crs:
            self.direction = nn.Linear(c.in_channels, d, bias=False)
            if c.lc:
                self.lc = nn.Linear(d, d)
        self.correction = nn.Linear(d * n, c.outputs)

    # ---------------------------------------------------------------- parts
    def paid(self):
        """Modules that belong to the relational branch only."""
        names = ("wire", "cap", "role", "vote", "att", "msg", "decode", "hr", "direction", "lc", "correction")
        return {k: getattr(self, k) for k in names if hasattr(self, k)}

    def check(self, x):
        if not isinstance(x, torch.Tensor) or x.dim() != 4 or tuple(x.shape[1:]) != self.size:
            raise ContractError("expected BCHW with the configured shape")
        if not x.is_floating_point():
            raise ContractError("expected a floating point input")
        param = next(self.parameters(), None)
        if param is not None:
            if x.device != param.device:
                raise ContractError(f"input device {x.device} does not match model device {param.device}")
            if x.dtype != param.dtype:
                raise ContractError(f"input dtype {x.dtype} does not match model dtype {param.dtype}")
        if not torch.isfinite(x).all():
            raise ContractError("input has a non-finite entry")
        return x

    def trunk(self, x):
        """Direct path. Returns site states (``None`` for the MLP) and base logits."""
        if self.config.trunk == "mlp":
            return None, self.mlp(x)
        h = F.silu(self.stem(x))
        h = F.silu(self.res(h) + (h if self.config.residual else 0))
        return h, self.base(h)

    def held_out(self, x):
        a = x.flatten(2).transpose(1, 2)
        return self.hr((a.sum(1, keepdim=True) - a) / (self.n - 1))

    def relate(self, x, h):
        """Relational branch on the given rows. Returns the logit update and details."""
        c, d = self.config, self.dim
        states = [h.flatten(2).transpose(1, 2)]
        states.append(F.silu(states[0]))
        gates = self.edge_logits.sigmoid()
        for j, op in enumerate(self.wire):
            prev = states[-1]
            if c.wiring == "dag":
                prev = prev + gates[j] * (states[self.parents[j]] - prev)
            states.append(F.silu(op(prev)))
        a0 = states[0] + states[-1]
        content, role, amp = self.cap(a0).split([d, d, 1], dim=-1)
        q = F.silu(content)
        logits = self.role(role)
        activation = amp.sigmoid()
        if c.votes:
            u = self.vote(q)
            initial = squash((activation * logits.softmax(-1)).transpose(1, 2) @ u)
            w = (logits + u @ initial.transpose(1, 2)).softmax(-1)
        else:
            w = logits.softmax(-1)
        field = (activation * w).transpose(1, 2) @ q
        if not c.binding:
            field = (activation * q).sum(1, keepdim=True).expand(-1, c.roles, -1) / c.roles
        z = squash(field)
        aux = {"role": w, "field": field}
        if c.alin:
            query, key, value = self.att(z).chunk(3, dim=-1)
            score = query @ key.transpose(1, 2) / math.sqrt(d)
            if c.neighbors == "uniform":
                idx = torch.arange(c.roles, device=x.device).view(1, 1, -1)
                idx = idx.expand(x.shape[0], c.roles, c.roles)
                probs = torch.full_like(score, 1 / c.roles)
            else:
                top, idx = score.topk(2, dim=-1)
                probs = top.softmax(-1)
            sent = torch.gather(value, 1, idx.flatten(1).unsqueeze(-1).expand(-1, -1, d))
            sent = sent.reshape(*idx.shape, d)
            receiver = z.unsqueeze(2).expand(-1, -1, idx.shape[-1], -1)
            messages = F.silu(self.msg(torch.cat((receiver, sent), dim=-1)))
            z = z + (probs.unsqueeze(-1) * messages).sum(2)
            aux.update(index=idx, weight=probs)
        rel = self.decode(w @ z)
        if c.hr:
            aux["prediction"] = self.held_out(x)
        if c.crs:
            target = x.flatten(2).transpose(1, 2)
            signed = self.direction(target - aux["prediction"] if c.hr else target)
            aux["crs"] = signed
            if c.lc:
                aux["gate"] = adj = self.lc(a0).sigmoid()
                rel = rel + adj * (signed + rel * signed)
            else:
                rel = rel + (signed + rel * signed)
        update = self.correction(rel.flatten(1))
        if c.bound is not None:
            _check_bound(c.bound, update.dtype)
            update = c.bound * torch.tanh(update).clamp(-1, 1)
        return update, aux

    # ------------------------------------------------------------ selection
    def uncertain(self, base, legal=None, default_logit=None):
        """Rows whose decision could change under an update bounded by ``bound``.

        The decision is the largest logit among legal outputs and, if
        ``default_logit`` is given, a fixed alternative that receives no update.
        A row is certain when the winner's lower end exceeds every other upper end.
        Monotonicity of rounded addition gives these endpoints in the base dtype.
        Ties stay uncertain. This test says nothing about gathered rows.
        """
        eps = self.config.bound
        if eps is None:
            raise ContractError("certified selection needs a bounded update")
        _check_bound(eps, base.dtype)
        value, error = _candidates(base.detach(), legal, default_logit, eps)
        best = value.argmax(1, keepdim=True)
        low = (value - error).gather(1, best)
        high = (value + error).scatter(1, best, -math.inf)
        return torch.nonzero(~(low > high.max(1, keepdim=True).values).flatten()).flatten()

    def _rows(self, select, base, legal, default_logit):
        if select is None:
            return None
        if isinstance(select, str):
            if select not in ("certified", "strict"):
                raise ContractError(f"unknown selection {select!r}")
            if not self.config.relational:
                _candidates(base.detach(), legal, default_logit, 0.0)
                return torch.empty(0, dtype=torch.long, device=base.device)
            return self.uncertain(base, legal, default_logit)
        rows = torch.as_tensor(select, device=base.device)
        if rows.dtype == torch.bool:
            if rows.shape != (len(base),):
                raise ContractError("a selection mask needs one entry per row")
            return torch.nonzero(rows).flatten()
        if rows.dim() > 1:
            raise ContractError("selected indices must be 0-D or 1-D")
        if rows.numel() and (rows.is_floating_point() or rows.is_complex()):
            raise ContractError("selected indices must be integers")
        rows = rows.long().flatten()
        if rows.numel() and (rows.min() < 0 or rows.max() >= len(base)):
            raise ContractError("selected row outside the batch")
        if rows.unique().numel() != rows.numel():
            raise ContractError("a row may be selected once")
        return rows

    def forward(self, x, select=None, *, legal=None, default_logit=None, details=False,
                meter=NULL, dense_above=None):
        """Logits. ``select`` is ``None`` (dense), row indices, a mask or a mode.

        ``meter`` (a :class:`clipr_net.cost.Meter`) is charged the phases check,
        trunk, select, gather, relate and scatter with the rows each one handled.

        ``"strict"`` skips an all-certain batch. Otherwise it uses the same
        full batch as dense execution, assuming deterministic kernels and
        identical precision, inputs and weights for the reference.

        ``"certified"`` certifies skips only. It gathers the uncertain rows
        unless their fraction exceeds ``dense_above``. A near tie triggers a
        charged dense retry. This precaution cannot bound arbitrary changes
        in the gathered computation. Explicit indices or masks never retry.

        In details, ``rows`` records selection, ``executed_rows`` indexes
        the final branch tensors, and ``hr_rows`` gives the HR target mapping
        when a prediction exists. None means the whole batch in input order.
        A retry charges both attempts, retains
        dense branch tensors and applies corrections only to selected rows.
        Fallback rows act as unselected rows (direct logits, absent from
        ``executed_rows``, ``hr_rows`` and branch tensors; a second charged
        ``relate`` pass isolates them). ``fallbacks`` counts each falling-back
        row of the returned logits once per call.
        """
        with meter.phase("check", x.shape[0] if isinstance(x, torch.Tensor) and x.dim() else 0):
            x = self.check(x)
        n = x.shape[0]
        with meter.phase("trunk", n):
            h, base = self.trunk(x)
            if not torch.isfinite(base).all():
                raise NumericalError("non-finite logit on the direct path")
        if not self.config.relational:
            if dense_above is not None and not 0 <= dense_above <= 1:
                raise ContractError("dense_above must be a fraction in [0, 1]")
            rows = self._rows(select, base, legal, default_logit)
            if not details:
                return base
            empty = torch.empty(0, dtype=torch.long, device=base.device)
            return base.clone(), {"base": base, "rows": rows, "executed_rows": empty, "dense_retry": False}
        with meter.phase("select", n):
            if dense_above is not None and not 0 <= dense_above <= 1:
                raise ContractError("dense_above must be a fraction in [0, 1]")
            rows = self._rows(select, base, legal, default_logit)
            everything = rows is None or (
                rows.numel() == n and bool((rows == torch.arange(n, device=rows.device)).all())
            )
            if not everything and isinstance(select, str):
                if select == "strict":
                    everything = rows.numel() > 0
                elif dense_above is not None:
                    everything = rows.numel() > dense_above * n
        aux = {"base": base, "rows": rows, "executed_rows": None if everything else rows,
               "dense_retry": False}
        if everything:  # no gather: identical arithmetic to the dense pass
            provisional, more, bad, any_bad, _ = self._attempt(x, h, base, meter)
            out, more = self._finish_branch(x, h, base, bad, any_bad, provisional, more, meter)
            if any_bad:
                all_bad = bool(bad.all())
                aux["executed_rows"] = (
                    torch.empty(0, dtype=torch.long, device=base.device)
                    if all_bad else torch.arange(n, device=base.device)[~bad]
                )
                if all_bad and details:
                    out = base.clone()
                self.fallbacks += int(bad.sum())
        elif rows.numel() == 0:
            out, more = (base.clone() if details else base), {}
        else:
            k = rows.numel()
            with meter.phase("gather", k):
                xs, hs = x.index_select(0, rows), h.index_select(0, rows)
                bs = base.index_select(0, rows)
            provisional, more, bad, any_bad, retry = self._attempt(
                xs, hs, bs, meter, check_tie=True, select=select,
                legal=legal, rows=rows, default_logit=default_logit,
            )
            aux["dense_retry"] = retry
            if retry:
                provisional, more, bad_all, any_bad_all, _ = self._attempt(x, h, base, meter)
                out_all, more = self._finish_branch(x, h, base, bad_all, any_bad_all, provisional, more, meter)
                corrected = out_all.index_select(0, rows)
                if not any_bad_all:
                    aux["executed_rows"] = None
                elif bool(bad_all.all()):
                    aux["executed_rows"] = torch.empty(0, dtype=torch.long, device=base.device)
                else:
                    aux["executed_rows"] = torch.arange(n, device=base.device)[~bad_all]
                if any_bad_all:
                    self.fallbacks += int(bad_all.index_select(0, rows).sum())
            else:
                corrected, more = self._finish_branch(xs, hs, bs, bad, any_bad, provisional, more, meter)
                if any_bad:
                    all_bad = bool(bad.all())
                    aux["executed_rows"] = (
                        torch.empty(0, dtype=torch.long, device=base.device) if all_bad else rows[~bad]
                    )
                    self.fallbacks += int(bad.sum())
            with meter.phase("scatter", k):
                out = base.index_copy(0, rows, corrected)
        aux.update(more)
        if "prediction" in more:
            aux["hr_rows"] = aux["executed_rows"]
        return (out, aux) if details else out

    def _attempt(self, x, h, base, meter, *, check_tie=False, select=None,
                 legal=None, rows=None, default_logit=None):
        """Phase A of one branch evaluation; keeps fallback-free calls identical."""
        with meter.phase("relate", x.shape[0]):
            update, more = self.relate(x, h)
            corrected = base + update
            bad = ~torch.isfinite(corrected).all(-1)
            any_bad = bool(bad.any())
            provisional = torch.where(bad[:, None], base, corrected) if any_bad else corrected
            retry = False
            if check_tie and isinstance(select, str):
                mask = None if legal is None else torch.as_tensor(legal, device=x.device)[rows]
                retry = _near_tie(provisional, mask, default_logit, self.config.bound)
        return provisional, more, bad, any_bad, retry

    def _finish_branch(self, x, h, base, bad, any_bad, provisional, more, meter):
        """Skip phase B when clean or all bad; otherwise isolate fallback rows."""
        if not any_bad:
            return provisional, more
        if bool(bad.all()):
            return base, {}
        with meter.phase("relate", x.shape[0]):
            row_mask = bad[:, None, None, None]
            x0 = x.masked_fill(row_mask, 0)
            h0 = h.masked_fill(row_mask, 0)
            update2, more2 = self.relate(x0, h0)
            corrected2 = base + update2
            if not torch.isfinite(update2[bad]).all():
                raise NumericalError("relational branch remained non-finite on zeroed fallback rows")
            keep_mask = ~bad
            if not torch.isfinite(corrected2[keep_mask]).all():
                raise NumericalError(
                    "relational branch produced non-finite corrected logits after fallback rows were zeroed"
                )
            out = torch.where(bad[:, None], base, corrected2)
            keep = torch.nonzero(keep_mask).flatten()
            more_out = {key: val.index_select(0, keep) for key, val in more2.items()}
        return out, more_out


def _check_bound(eps, dtype):
    if not dtype.is_floating_point or not torch.finfo(dtype).tiny <= eps <= torch.finfo(dtype).max:
        raise ContractError("bound must be in the normal finite range of the logit dtype")


def _near_tie(logits, legal, default_logit, bound):
    """Heuristic only. A change of batch shape can also cross a top-k boundary."""
    values, _ = _candidates(logits.detach(), legal, default_logit, 0.0)
    if values.shape[1] < 2:
        return False
    first, second = values.topk(2, dim=1).values.unbind(1)
    scale = first.abs().clamp_min(max(1.0, bound))
    return bool(((first - second) <= 32 * torch.finfo(values.dtype).eps * scale).any())


def _candidates(base, legal, default_logit, eps):
    if not base.is_floating_point() or not torch.isfinite(base).all():
        raise ContractError("candidate logits must be finite floating point values")
    value = base
    error = torch.full_like(base, eps)
    if legal is not None:
        legal = torch.as_tensor(legal, device=base.device)
        if legal.shape != base.shape or legal.dtype != torch.bool:
            raise ContractError("legal must be a boolean tensor shaped like the logits")
        if not legal.any(1).all() and default_logit is None:
            raise ContractError("a row has no legal action")
        value = value.masked_fill(~legal, -math.inf)
        error = error.masked_fill(~legal, 0.0)
    if default_logit is not None:
        if not abs(float(default_logit)) <= torch.finfo(base.dtype).max:
            raise ContractError("default logit must be finite in the logit dtype")
        first = torch.full_like(value[:, :1], float(default_logit))
        value = torch.cat((first, value), 1)
        error = torch.cat((torch.zeros_like(first), error), 1)
    return value, error


def decide(logits, legal=None, default_logit=None):
    """Chosen action per row. With a default, index 0 is the default and output ``k``
    is action ``k + 1``; ties go to the lower index, so the default wins ties."""
    value, _ = _candidates(logits.detach(), legal, default_logit, 0.0)
    return value.argmax(1)


def sfl_loss(logits, aux, index, label, grid=None, base_weight=0.25, hr_weight=0.10):
    """Shared fit loss on read addresses: BCE of the corrected and direct logits
    plus the held-out reconstruction error when present.

    ``index`` (outputs x m) holds the row of each read and ``label`` its bit.
    """
    loss = F.binary_cross_entropy_with_logits(logits.T.gather(1, index), label)
    if "role" not in aux:
        return loss
    loss = loss + base_weight * F.binary_cross_entropy_with_logits(aux["base"].T.gather(1, index), label)
    if "prediction" in aux and grid is not None:
        target = grid.flatten(2).transpose(1, 2)
        rows = aux.get("hr_rows", aux.get("executed_rows", aux.get("rows")))
        if rows is not None:
            target = target.index_select(0, rows)
        if aux["prediction"].shape != target.shape:
            raise ContractError("held-out prediction and executed grid rows must align")
        loss = loss + hr_weight * F.mse_loss(aux["prediction"], target)
    return loss
