"""P7. The general search adapter on tic-tac-toe, judged by an exact solver.

    python studies/production/search_check.py OUT.json [--random 3] [--steps 400] [--device cpu]
    python studies/production/search_check.py --judge OUT.json

Network. A policy and value network is fitted to exact minimax targets on half
of the reachable positions and never sees the other half. A second network
without the relational branch is fitted in the same way.

Games. Every game starts from one of the 72 positions after two plies, so that
deterministic players meet different positions. From each opening the tested
player plays as the side to move and as the other side, against

optimal   exact minimax with a fixed tie rule: one game per opening and side
random    uniform over legal moves: ``--random`` seeded games per opening and
          side, with the same stream of draws for every tested player

Judge. The exact solver, which shares nothing with a network. A move is sound
when it keeps the game value of its position. A game is kept when the result
of the tested player is at least the value of the opening for its side. The
opening is the unit of analysis: rates are taken per opening and summarized
over the 72 openings, and two players are compared by their paired difference
per opening. ``--judge`` recomputes every summary from the recorded moves.

Controls.
equal simulations  search without a memo, with a memo per game and with a memo
                   per match must play identical moves
equal time         every search gets the same CPU seconds per move: the mean
                   CPU time per move of the relational network without a memo
                   at equal simulations on this host. The clock is the CPU time
                   of the process, so other jobs on the host do not eat into a
                   budget. A memo or a cheaper network may buy simulations;
                   what that buys is measured, not assumed.

Note: direct callers of ``fit()`` on CUDA must set
``CUBLAS_WORKSPACE_CONFIG=:4096:8`` before CUDA context initialization.
"""

import argparse
import hashlib
import json
import lzma
import os
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t as student

from clipr_net.board import BoardConfig, RelationalBoard
from clipr_net.cache import ExactMemo
from clipr_net.games import MNK, play_game, solve
from clipr_net.search import NetEvaluator, Search, greedy

GAME = MNK()
SIMS = 32
OPPONENTS = ("optimal", "random")
ORIGINAL_SEARCH_SHA = "e7776fd8f425d29546c63ea1ff64ae673ecd9dc08eea1f2f56dacd5bde2dec82"


def opened(path, mode):
    """Text file, XZ-compressed when the name ends in ``.xz``."""
    if not str(path).endswith(".xz"):
        return open(path, mode)
    return lzma.open(path, mode + "t", **({} if mode == "r" else {"preset": 9 | lzma.PRESET_EXTREME}))


def openings():
    start = GAME.initial()
    return [GAME.play(GAME.play(start, a), b) for a in range(9) for b in range(9) if a != b]


def targets():
    """Exact policy and value targets for every reachable position that is not finished."""
    _, table = solve(GAME)
    states, seen, stack = [], set(), [GAME.initial()]
    while stack:
        s = stack.pop()
        if s in seen or GAME.outcome(s) is not None:
            continue
        seen.add(s)
        states.append(s)
        stack.extend(GAME.play(s, int(a)) for a in np.flatnonzero(GAME.legal(s)))
    states.sort()
    x = np.stack([GAME.encode(s) for s in states])
    pi = np.zeros((len(states), GAME.actions), dtype=np.float32)
    value = np.zeros(len(states), dtype=np.float32)
    for i, s in enumerate(states):
        legal = np.flatnonzero(GAME.legal(s))
        after = np.array([-table[GAME.key(GAME.play(s, int(a)))] for a in legal])
        pi[i, legal[after == after.max()]] = 1 / (after == after.max()).sum()
        value[i] = table[GAME.key(s)]
    return states, x, pi, value, table


def _enable_cuda_determinism():
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def fit(x, pi, value, legal, train, config, steps, seed, device):
    if device.type == "cuda":
        _enable_cuda_determinism()
        torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)
    net = RelationalBoard(config).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    xt, pt, vt, lt = (torch.from_numpy(a[train]).to(device) for a in (x, pi, value, legal))
    for _ in range(steps):
        out = net(xt)
        logp = out[:, :-1].masked_fill(~lt, -1e9).log_softmax(1)
        loss = -(pt * logp).sum(1).mean() + (out[:, -1].tanh() - vt).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval().requires_grad_(False), float(loss.detach())


def schedule(streams):
    """Game order: opening, side of the tested player, opponent, stream."""
    return [(o, side, opp, r) for o in range(72) for side in (0, 1)
            for opp in OPPONENTS for r in range(1 if opp == "optimal" else streams)]


def match(make_player, table, streams, seed=7):
    """Play the whole schedule. Returns one string of moves per game."""
    starts, lines = openings(), []
    for o, side, opp, r in schedule(streams):
        rng = np.random.default_rng([seed, o, side, r])
        player = make_player()

        def other(state, opp=opp, rng=rng):
            legal = np.flatnonzero(GAME.legal(state))
            if opp == "random":
                return int(legal[int(rng.random() * len(legal))])
            return int(legal[int(np.argmax([-table[GAME.key(GAME.play(state, int(a)))] for a in legal]))])

        first, second = (player, other) if side == 0 else (other, player)
        lines.append("".join(map(str, play_game(GAME, first, second, state=starts[o])[1])))
    return lines


def judge(lines, table, streams):
    """Per opponent and opening: sound moves, moves, kept games and games of the tested player."""
    starts = openings()
    out = {opp: np.zeros((72, 4), dtype=np.int64) for opp in OPPONENTS}
    for (o, side, opp, _), line in zip(schedule(streams), lines, strict=True):
        state, cell = starts[o], out[opp][o]
        want = table[GAME.key(state)] * (1 if side == 0 else -1)
        for ply, ch in enumerate(line):
            after = GAME.play(state, int(ch))
            if ply % 2 == side:
                cell[0] += -table[GAME.key(after)] == table[GAME.key(state)]
                cell[1] += 1
            state = after
        result = GAME.outcome(state)
        assert result is not None, "a recorded game does not end"
        result *= 1 if len(line) % 2 == 0 else -1  # for the side that moved first
        cell[2] += (result if side == 0 else -result) >= want
        cell[3] += 1
    return out


def interval(values):
    a = np.asarray(values, dtype=np.float64)
    mean, sd = float(a.mean()), float(a.std(ddof=1))
    half = float(student.ppf(0.975, len(a) - 1) * sd / np.sqrt(len(a)))
    return dict(mean=mean, sd=sd, low=mean - half, high=mean + half, n=len(a))


def check_effort(name, counts, moves, *, archived=False):
    """Check measured work against move counts independently recovered by the judge."""
    if any(type(counts[k]) is not int or counts[k] < 0
           for k in ("tested_moves", "requests", "forwards", "simulations")):
        raise ValueError(f"invalid effort counts in {name}")
    requests, forwards = counts["requests"], counts["forwards"]
    if counts["tested_moves"] != moves or forwards > requests or ("+memo" not in name and forwards != requests):
        raise ValueError(f"effort mismatch in {name}")
    if name.startswith("policy/"):
        if archived and not requests and not forwards:
            warnings.warn(f"{name}: archived zero counters are unavailable, observed {moves} tested moves")
        elif requests != moves:
            raise ValueError(f"missing policy evaluations in {name}")
        if counts["simulations"]:
            raise ValueError("greedy policy cannot run simulations")
    elif name.startswith(f"search{SIMS}") and counts["simulations"] != SIMS * moves:
        raise ValueError(f"wrong simulation budget in {name}")


def summarize(record, *, archived=False):
    """Every table of the study from the recorded moves and the exact solver."""
    _, table = solve(GAME)
    streams = record["meta"]["random_streams"]
    cells, rates = {}, {}
    if record["moves"].keys() != record["effort"].keys():
        raise ValueError("missing or extra effort cells")
    for name, lines in record["moves"].items():
        judged = judge(lines, table, streams)
        check_effort(name, record["effort"][name], sum(int(c[:, 1].sum()) for c in judged.values()),
                     archived=archived)
        for opp, c in judged.items():
            rate = c[:, 0] / c[:, 1]
            rates[name, opp] = rate
            cells[f"{name}/{opp}"] = dict(
                sound_moves=int(c[:, 0].sum()), moves=int(c[:, 1].sum()),
                kept_games=int(c[:, 2].sum()), games=int(c[:, 3].sum()),
                openings_all_sound=int((c[:, 0] == c[:, 1]).sum()), sound_rate=interval(rate),
                distinct_games=len({(g[0], g[1], line) for g, line in zip(schedule(streams), lines) if g[2] == opp}),
            )
    contrasts = []
    for a, b in record["meta"]["contrasts"]:
        for opp in OPPONENTS:
            diff = rates[a, opp] - rates[b, opp]
            row = dict(a=a, b=b, opponent=opp, differ=int((diff != 0).sum()), **interval(diff))
            contrasts.append(row)
    return dict(cells=cells, contrasts=contrasts)


def rounded(obj):
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [rounded(v) for v in obj]
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output")
    ap.add_argument("--judge", action="store_true", help="recompute the summary of an existing record")
    ap.add_argument("--random", type=int, default=3, help="random-opponent games per opening and side")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if args.judge:
        with opened(args.output, "r") as f:
            record = json.load(f)
        archived = hashlib.sha256(Path(args.output).read_bytes()).hexdigest() == ORIGINAL_SEARCH_SHA
        again = rounded(summarize(record, archived=archived))
        if again != record["summary"]:
            sys.exit("the recorded summary does not follow from the recorded moves")
        print(json.dumps(again, indent=1, sort_keys=True))
        return
    if os.path.exists(args.output):
        sys.exit("choose a new output path")
    torch.set_num_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        _enable_cuda_determinism()
    states, x, pi, value, table = targets()
    legal = np.stack([GAME.legal(s) for s in states])
    rng = np.random.default_rng(20261221)
    train = np.sort(rng.permutation(len(states))[: len(states) // 2])
    held = np.setdiff1d(np.arange(len(states)), train)
    full = BoardConfig(3, 3, 3, GAME.actions + 1, hidden=16)
    nets, training = {}, {}
    for name, config in (("full", full), ("cnn", full.with_(relational=False)), ("bounded", full.with_(bound=1.0))):
        t = time.process_time()
        net, loss = fit(x, pi, value, legal, train, config, args.steps, 11, device)
        with torch.no_grad():
            out = net(torch.from_numpy(x).to(device)).cpu()
        choice = out[:, :-1].masked_fill(torch.from_numpy(~legal), -1e9).argmax(1).numpy()
        right = pi[np.arange(len(states)), choice] > 0
        training[name] = dict(loss=loss, seconds=time.process_time() - t, parameters=sum(p.numel() for p in net.parameters()),
                              sound_train=float(right[train].mean()), sound_held_out=float(right[held].mean()))
        nets[name] = net
    # Certified selection on the bounded model: rows dispatched and decisions kept.
    with torch.no_grad():
        xt, lt = torch.from_numpy(x).to(device), torch.from_numpy(legal).to(device)
        pad = torch.cat((lt, torch.zeros(len(lt), 1, dtype=torch.bool, device=device)), 1)  # policy outputs only
        dense = nets["bounded"](xt)
        lazy, aux = nets["bounded"](xt, "certified", legal=pad, details=True)
        same = bool((dense[:, :-1].masked_fill(~lt, -1e9).argmax(1) == lazy[:, :-1].masked_fill(~lt, -1e9).argmax(1)).all())
    certified = dict(positions=len(states), dispatched=int(aux["rows"].numel()), decisions_equal=same)

    moves, effort = {}, {}

    def play(label, model, memo=None, seconds=None, search=True):
        shared = ExactMemo(capacity=200000) if memo == "match" else None
        made, evaluators = [], []

        def make():
            store = ExactMemo() if memo == "game" else shared
            ev = NetEvaluator(GAME, nets[model], model, memo=store, device=device)
            evaluators.append(ev)  # greedy calls the evaluator directly, without a Search
            if not search:
                return greedy(ev)
            s = Search(GAME, ev, clock=time.process_time)
            made.append(s)
            return s.player(None if seconds else SIMS, seconds)

        cpu, wall = time.process_time(), time.perf_counter()
        lines = match(make, table, args.random)
        tested = sum((len(line) + (side == 0)) // 2 for (_, side, _, _), line in zip(schedule(args.random), lines))
        name = f"{label}/{model}"
        moves[name] = lines
        effort[name] = dict(cpu_seconds=time.process_time() - cpu, wall_seconds=time.perf_counter() - wall,
                            tested_moves=tested, simulations=sum(s.simulations for s in made),
                            forwards=sum(e.forwards for e in evaluators), requests=sum(e.requests for e in evaluators),
                            seconds_per_move=seconds)
        return lines

    for model in ("full", "cnn"):
        play("policy", model, search=False)
        a = play(f"search{SIMS}", model)
        b = play(f"search{SIMS}+memo-game", model, memo="game")
        c = play(f"search{SIMS}+memo-match", model, memo="match")
        assert a == b == c, "a memo changed a move at equal simulations"
    base = effort[f"search{SIMS}/full"]
    budget = base["cpu_seconds"] / base["tested_moves"]
    for model in ("full", "cnn"):
        play("time", model, seconds=budget)
        play("time+memo-match", model, memo="match", seconds=budget)
    contrasts = [(f"search{SIMS}/{m}", f"policy/{m}") for m in ("full", "cnn")]
    contrasts += [(f"search{SIMS}/full", f"search{SIMS}/cnn"), ("policy/full", "policy/cnn"),
                  ("time+memo-match/full", "time/full"), ("time+memo-match/cnn", "time/cnn"), ("time/full", "time/cnn")]
    cudnn_conv = getattr(torch.backends.cudnn, "conv", None)
    matmul = getattr(torch.backends.cuda, "matmul", None)
    record = dict(
        meta=dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                  device=str(device), random_streams=args.random, steps=args.steps, positions=len(states),
                  train_positions=len(train), simulations=SIMS, seconds_per_move=budget, contrasts=contrasts,
                  deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
                  cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                  cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
                  cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
                  matmul_fp32_precision=getattr(matmul, "fp32_precision", None),
                  cudnn_conv_fp32_precision=getattr(cudnn_conv, "fp32_precision", None)),
        training=training, certified=certified, effort=effort, moves=moves,
    )
    record["summary"] = rounded(summarize(record))
    with opened(args.output, "x") as f:
        json.dump(rounded(record), f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
