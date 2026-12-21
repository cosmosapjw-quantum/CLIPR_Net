"""Prospective action logs. Only matured randomized games enter the gate."""

import json
import lzma
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "azlock"))
from play_locked import a, fit, model_for, torch, g

N, B = 96, 72
WINDOWS = (1, 3, 9, 18)
MODES = ("equal", "mlp", "always", "lock", "short", "age", "reuse")
CAP = 2.0


class Window:
    """One version per trial. A new player or refit constructs a new Window."""

    def __init__(self):
        self.history = []
        self.loss = np.zeros(len(WINDOWS))
        self.pending = {}

    def reveal(self, b):
        if b not in self.pending:
            return
        issue, x, y, predictions = self.pending.pop(b)
        assert issue + 2 == b
        if x is None:
            self.history.append(y)
            return
        count = np.bincount(x, minlength=4)
        score = np.bincount(x, weights=y, minlength=4).astype(int)
        self.history.append(np.stack([count, score]))
        self.loss += ((predictions[:, x] - y) ** 2).sum(1)

    def predict(self):
        pred = np.zeros((len(WINDOWS), 4))
        if self.history:
            for j, h in enumerate(WINDOWS):
                count, score = np.sum(self.history[-h:], axis=0)
                pred[j] = score / np.maximum(count, 1)
        return pred


def cells(states, left, right):
    # Both root priors exist before the allocation stage. No allocator outputs here.
    pa = np.asarray([left[s] for s in states])
    pb = np.asarray([right[s] for s in states])
    return (
        2 * (pa.argmax(1) != pb.argmax(1)) + ((g.B[states] > 0).sum(1) >= 6)
    ).astype(int)


def trial(seed, mode):
    start, wall = time.process_time(), time.perf_counter()
    env = a.load(seed)
    p, q, v = env
    if mode != "equal":
        model, x = fit(seed, "mlp" if mode == "mlp" else "full", env)
    first, tail = g.Search(p, v), g.Search(p, v)
    controller = Window()
    adaptive = mode in ("short", "age", "reuse")
    # Key is (this frozen trial's head, this board in physical order).
    table = np.full(g.S, -1, dtype="int8") if mode == "reuse" else None
    rng = np.random.default_rng(seed + 987000)
    prep = time.process_time() - start
    log = []
    for b in range(B):
        states, perm = rng.choice(a.TEST, N), rng.permutation(N)
        left, right = (q, p) if 12 <= b % 36 < 24 else (p, q)
        controller.reveal(b)
        horizon = -1
        if adaptive:
            c = cells(states, left, right)
            forecasts = controller.predict()
            horizon = 0 if mode == "short" else int(np.argmin(controller.loss))
            use = forecasts[horizon, c] > 0
            if b % 4 == 0:
                use[perm[:48]] = True
                use[perm[48:]] = False
        elif mode == "lock":
            use = np.full(N, sum(controller.history[-6:]) > 0, dtype=bool)
            use[perm[:12]] = True
            use[perm[12:24]] = False
        else:
            use = np.full(N, mode != "equal", dtype=bool)
        split = np.ones(N, dtype="int8")
        selected = states[use]
        missing = selected
        if table is not None:
            missing = np.unique(selected[table[selected] < 0])
        if len(missing):
            with torch.inference_mode():
                j = model(x[missing]).argmax(1).numpy()
            if table is None:
                split[use] = j
            else:
                table[missing] = j
        if table is not None:
            split[use] = table[selected]
        assert (split >= 0).all()
        y = np.empty(N, dtype="int8")
        for i, (s, j) in enumerate(zip(states, split, strict=True)):
            k = 3 * (int(j) + 1)
            _, l = first(int(s), left[s], 12 - k)
            _, r = first(int(s), right[s], k)
            counts = [u + w for u, w in zip(l, r)]
            y[i] = g.play(tail, int(s), counts.index(max(counts)))
        if adaptive and b % 4 == 0:
            controller.pending[b + 2] = (b, c, y * np.where(use, 1, -1), forecasts)
        elif mode == "lock":
            controller.pending[b + 2] = (
                b,
                None,
                int(y[perm[:12]].sum() - y[perm[12:24]].sum()),
                None,
            )
        log.append(
            [
                horizon,
                int(use.sum()),
                len(missing),
                (split + 3 * (y > 0)).tobytes().hex(),
                time.process_time() - start,
                time.perf_counter() - wall,
            ]
        )
    assert first.sims == 12 * N * B and tail.sims == 12 * tail.calls
    return dict(seed=seed, mode=mode, prep=prep, tail=tail.sims, log=log)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for style in ("mlp", "full"):
        m = model_for(42, style)
        opt = torch.optim.Adam(m.parameters(), lr=0.004)
        m(torch.ones((128, 11, 1, 8), dtype=torch.float32)).square().mean().backward()
        opt.step()
    for out in ("games-a.xz", "games-b.xz"):
        if Path(out).exists():
            raise FileExistsError(out)
    runs = []
    for seed in a.SEEDS:
        for mode in np.random.default_rng(seed + 283).permutation(MODES):
            v = trial(seed, str(mode))
            runs.append(v)
            print(
                seed,
                mode,
                round(v["prep"], 3),
                [round(t, 3) for t in v["log"][-1][-2:]],
                flush=True,
            )
    save_runs(runs)


def save_runs(runs):
    """Narrow promoted integer bytes losslessly after all clocks have stopped."""
    assert len(runs) == 56
    for r in runs:
        for row in r["log"]:
            raw = bytes.fromhex(row[3])
            source = np.frombuffer(raw, dtype=f"i{len(raw) // N}")
            assert len(source) == N and np.all((0 <= source) & (source <= 5))
            row[3] = source.astype("uint8").tobytes().hex()
    for j, name in enumerate(("games-a.xz", "games-b.xz")):
        with lzma.open(name, "xt") as f:
            json.dump(
                dict(
                    torch=str(torch.__version__),
                    numpy=np.__version__,
                    python=sys.version.split()[0],
                    runs=runs[j * 28 : (j + 1) * 28],
                ),
                f,
                separators=(",", ":"),
            )


if __name__ == "__main__":
    main()
