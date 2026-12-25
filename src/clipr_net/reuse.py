"""One-fit screening and bounded storage for the public six-bit experiment."""

import math
import numbers
from dataclasses import dataclass, field
from math import log, sqrt
from time import perf_counter as clock
import numpy as np
import torch
from .decision import BASE, CUBE, action, proposal, recover
from .locked import fit, run_trial
from .world import X, B, block, world

POLICIES = ("direct", "cv", "always", "proxy", "fresh", "ttl", "reuse")


def lifetime(strength, survival, fee=0.0, cap=15):
    """Count profitable future steps under a geometric excess model."""
    if not (
        0 <= strength <= 0.5
        and 0 <= survival <= 1
        and 0 <= fee <= 1
        and isinstance(cap, int)
        and 0 <= cap <= 10000
    ):
        raise ValueError("invalid retention inputs")
    return sum(strength * survival**h > 0.10 + fee for h in range(1, cap + 1))


@dataclass
class Bank:
    previous: np.ndarray | None = None
    seen: int = 0
    matches: int = 0
    # Key: arm, signed character, observed values of the retained bits.
    memory: dict = field(default_factory=dict)

    def screen(self, x, y, d):
        proxy, masks = proposal(x, y)
        strength = np.abs(proxy[:, 0] - 0.5)
        signed = np.where(proxy[:, 0] > 0.5, masks, -masks)
        valid = strength > (0.10 + sqrt(log(126) / (2 * x.shape[1])))
        now = np.where(valid, signed, 0)
        if self.previous is not None:
            ok = self.previous != 0
            self.seen += int(ok.sum())
            self.matches += int(((now == self.previous) & ok).sum())
        self.previous = now
        rho = (self.matches + 0.5) / (self.seen + 1)
        horizons = np.array(
            [lifetime(float(b), rho) if good else 0 for b, good in zip(strength, valid)]
        )
        candidate = action(np.where(valid[:, None], proxy, 0.5))
        # A tie between equivalent promising arms cannot justify a paid override.
        mu = np.vstack([np.full(64, BASE), proxy])
        ask = (candidate > 0) & (mu[candidate, CUBE] > np.maximum(BASE, mu[d, CUBE]))
        return candidate, ask, now, horizons, rho

    def apply(self, scores, x, y, t, mode):
        """No teacher probabilities or phase labels are accepted.

        Ticks must be non-decreasing: screen evidence and ``rho`` are cumulative
        and are not rolled back, so a replay needs a new ``Bank``. An ``apply``
        that raises leaves the ``Bank`` unchanged.
        """
        if mode not in ("fresh", "proxy", "reuse", "ttl"):
            raise ValueError("unknown screen")
        prev = None if self.previous is None else self.previous.copy()
        seen, matches = self.seen, self.matches
        mem = dict(self.memory)
        try:
            d = action(scores)
            c, ask, now, h, rho = self.screen(x, y, d)
            chosen = d.copy()
            calls = unique = hits = 0
            age = 0
            if mode == "proxy":
                chosen[ask] = c[ask]
            else:
                for a in range(4):
                    loc = np.flatnonzero(ask & (c == a + 1))
                    if not loc.size:
                        continue
                    mask = abs(int(now[a]))
                    keys = loc & mask
                    for v in np.unique(keys):
                        rows = loc[keys == v]
                        unique += 1
                        key = (a, int(now[a]), int(v))
                        entry = self.memory.get(key)
                        if entry is not None and entry[0] <= t <= entry[1]:
                            hits += 1
                            age += t - entry[0]
                            accept = entry[2]
                        else:
                            # The only paid reconstruction, evaluated on a miss.
                            calls += 1
                            accept = conditional(scores[a], mask, v) > BASE
                            duration = (
                                int(h[a])
                                if mode == "reuse"
                                else (3 if mode == "ttl" else 0)
                            )
                            if duration:
                                self.memory[key] = (t, t + duration, accept)
                        if accept:
                            chosen[rows] = a + 1
            self.memory = {k: v for k, v in self.memory.items() if v[1] > t}
        except BaseException:
            self.previous = prev
            self.seen = seen
            self.matches = matches
            self.memory = mem
            raise
        return (
            chosen,
            dict(
                active=int(ask.sum()),
                requests=unique,
                calls=calls,
                hits=hits,
                age=age,
                h=int(h.sum()),
                arms=int((now != 0).sum()),
                rho=rho,
                storage=len(self.memory),
            ),
            ask,
        )


def conditional(s, mask, value):
    return float(s[(CUBE & mask) == value].mean(dtype=np.float64))


def trial(seed, kind, style, mode, budget=0.8, steps=0):
    """Stop training against a common cumulative target and retain actual elapsed time."""
    if (
        type(seed) is not int
        or seed < 0
        or type(steps) is not int
        or steps < 0
        or not isinstance(budget, numbers.Real)
        or isinstance(budget, bool)
        or not math.isfinite(budget)
        or not (0 < budget <= 3600)
        or kind not in ("mixed", "mux", "reverse")
        or mode not in POLICIES
        or style not in ("mlp", "full", "cnn")
    ):
        raise ValueError("invalid trial")
    if mode == "cv":
        v = run_trial(seed, kind, style, "adjust", budget, steps)
        records = []
        for row in v["rows"]:
            d, r, _ = np.frombuffer(
                bytes.fromhex(row["tables"]), dtype="uint8"
            ).reshape(3, 64)
            records.append(
                dict(
                    hits=row["hits"],
                    table=(r if row["take"] else d).tobytes().hex(),
                    steps=sum(row["updates"]),
                    fits=len(row["updates"]),
                )
            )
        return dict(
            seed=seed,
            kind=kind,
            style=style,
            mode=mode,
            seconds=v["elapsed"],
            rows=records,
        )
    start = clock()
    p, cuts = world(seed, kind)
    grid = torch.from_numpy(X.reshape(64, 1, 2, 3))
    table = np.zeros(64, dtype=int)
    bank = Bank()
    records = []
    audit = []
    for b in range(B):
        x, y, correct = block(seed, b, table, p, cuts)
        rec = dict(
            hits=correct, table=table.astype("uint8").tobytes().hex(), steps=0, fits=0
        )
        records.append(rec)
        if b == B - 1:
            break
        scores, _, k = fit(
            x,
            y,
            grid,
            style,
            seed * 1000 + 10 * b + 2,
            steps,
            start + budget * (b + 1) / (B - 1),
        )
        rec.update(steps=k, fits=1)
        mark = clock()
        d = action(scores)
        if mode == "direct":
            table = d
        elif mode == "always":
            table = action(recover(scores, proposal(x, y)[1]))
        else:
            table, meta, ask = bank.apply(scores, x, y, b + 1, mode)
            rec["gate"] = meta
            # References for read-only retrospective diagnostics after timing.
            audit.append((b + 1, scores, x, y, d, ask, table))
        rec["head_us"] = round((clock() - mark) * 1e6, 2)
    elapsed = clock() - start
    return dict(
        seed=seed,
        kind=kind,
        style=style,
        mode=mode,
        seconds=elapsed,
        rows=records,
        check=diagnose(audit, p, cuts),
    )


def diagnose(history, p, cuts):
    """Only after the entire trial. Integrate over all contexts and all times."""
    from .world import T

    totals = np.zeros(8, dtype=int)
    for b, s, x, y, d, ask, table in history:
        # Uniform context/time reference includes the randomized times, as an
        # opportunity diagnostic. It is distinct from deployed nonprobe returns.
        phase = np.searchsorted(cuts, np.arange(T) + T * b, side="right")
        counts = np.bincount(phase, minlength=len(p))
        price = np.tensordot(counts, np.rint(20 * p).astype("int64"), axes=1)
        full = action(recover(s, proposal(x, y)[1]))
        fresh = Bank().apply(s, x, y, b, "fresh")[0]
        delta = price[full, CUBE] - price[d, CUBE]
        won = delta > 0
        totals += np.array(
            [
                ask.sum(),
                won.sum(),
                (won & ask).sum(),
                (delta[~ask].clip(min=0)).sum(),
                (fresh != table).sum(),
                (price[table, CUBE] - price[fresh, CUBE]).sum(),
                (price[table, CUBE] - price[d, CUBE]).sum(),
                (table != d).sum(),
            ]
        )
    return totals.tolist()
