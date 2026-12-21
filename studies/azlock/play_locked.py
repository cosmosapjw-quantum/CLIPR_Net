"""One delayed winner per game. No validation data or retrospective outcomes enter play."""

import collections
import json
import lzma
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "azopen"))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import run as a
from clipr_net.model import CliprBoard
from run import g, torch

N, BLOCKS = 96, 72
MODES = ["equal"] + [
    f"{style}_{kind}" for style in ("mlp", "cnn", "full") for kind in ("direct", "lock")
]


def model_for(seed, style):
    torch.manual_seed(seed)
    try:
        torch.set_default_dtype(torch.float32)
        model = CliprBoard(11, 1, 8, 3, style, width_hidden=12, seed=seed)
    finally:
        torch.set_default_dtype(torch.float64)
    return model.float()


def fit(seed, style, env):
    rng = np.random.default_rng(85000 + seed)
    state = rng.choice(a.TRAIN, 4096)
    j = rng.integers(0, 3, len(state))
    # Generate the entire nonadaptive log. No update until its last bit is released.
    log, _ = a.play(seed, "fit", env, state, j)
    ix = rng.integers(len(state), size=(64, 128))
    labels = torch.tensor((3 * np.eye(3)[j] - 1) * log[:, 2:3], dtype=torch.float32)
    model = model_for(seed, style)
    opt = torch.optim.Adam(model.parameters(), lr=0.004)
    tensor = a.X.transpose(1, 2).unsqueeze(2).float().contiguous()
    for batch in ix:
        z = model(tensor[state[batch]])
        assert z.shape == (128, 3)
        loss = (z - labels[batch]).square().sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if not torch.isfinite(loss):
        raise ArithmeticError("nonfinite loss")
    return model.eval().requires_grad_(False), tensor


def record(seed, mode):
    start, wall = time.process_time(), time.perf_counter()
    env = a.load(seed)
    p, q, v = env
    params = 0
    if mode != "equal":
        model, x = fit(seed, mode.split("_")[0], env)
        params = sum(w.numel() for w in model.parameters())
    first, tail = g.Search(p, v), g.Search(p, v)
    train_time = time.process_time() - start
    pending = collections.deque()
    recent = collections.deque(maxlen=6)
    rng = np.random.default_rng(seed + 730000)
    log = []
    for b in range(BLOCKS):
        states, perm = rng.choice(a.TEST, N), rng.permutation(N)
        if pending and pending[0][0] == b:
            _, old = pending.popleft()
            recent.append(int(old[:12].sum()) - int(old[12:].sum()))
            assert len(old) == 24
        decision = mode.endswith("direct") or (
            mode.endswith("lock") and sum(recent) > 0
        )
        # Commit to the gate before either this block's outputs or outcomes are seen.
        use = np.full(N, decision, dtype=bool)
        if mode.endswith("lock"):
            use[perm[:12]] = True
            use[perm[12:24]] = False
        split = np.ones(N, dtype=np.int8)
        if use.any():
            with torch.inference_mode():
                split[use] = model(x[states[use]]).argmax(1).numpy()
        y = np.empty(N, dtype=np.int8)
        left, right = (q, p) if 12 <= b % 36 < 24 else (p, q)
        for i, (s, j) in enumerate(zip(states, split, strict=True)):
            k = 3 * (int(j) + 1)
            _, l = first(int(s), left[s], 12 - k)
            _, r = first(int(s), right[s], k)
            counts = [u + w for u, w in zip(l, r)]
            y[i] = g.play(tail, int(s), counts.index(max(counts)))
        if mode.endswith("lock"):
            pending.append((b + 2, y[perm[:24]]))
        log.append(
            [
                int(decision),
                int(use.sum()),
                split.tolist(),
                y.tolist(),
                time.process_time() - start,
                time.perf_counter() - wall,
            ]
        )
    assert first.sims == N * 12 * BLOCKS and tail.sims == tail.calls * 12
    return {
        "seed": seed,
        "mode": mode,
        "params": params,
        "prep": train_time,
        "tail": tail.sims,
        "log": log,
    }


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # One warmup per shape, outside every run's timing. Game simulation stays float64.
    for style in ("mlp", "cnn", "full"):
        net = model_for(42, style)
        opt = torch.optim.Adam(net.parameters(), lr=0.004)
        z = net(torch.ones((128, 11, 1, 8), dtype=torch.float32))
        z.square().mean().backward()
        opt.step()
    runs = []
    for seed in a.SEEDS:
        for mode in np.random.default_rng(seed + 333).permutation(MODES):
            r = record(seed, str(mode))
            print(
                seed,
                mode,
                r["params"],
                round(r["prep"], 3),
                [round(s, 3) for s in r["log"][-1][-2:]],
                flush=True,
            )
            runs.append(r)
    raw = {
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "python": sys.version.split()[0],
        "runs": runs,
    }
    save(raw)


def save(raw):
    for i, part in enumerate(("a", "b")):
        group = dict(raw, runs=raw["runs"][i * 28 : (i + 1) * 28])
        (HERE / f"blocks-{part}.json.xz").write_bytes(
            lzma.compress(json.dumps(group, separators=(",", ":")).encode())
        )


if __name__ == "__main__":
    main()
