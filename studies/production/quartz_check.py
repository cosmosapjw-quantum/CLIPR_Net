"""P8. The QUARTZ adapter against a real server binary, judged by an exact solver.

    python studies/production/quartz_check.py OUT.json --binary PATH/mcts_demo
        [--iters 64] [--seed 7] [--evaluator MODEL --gpu-spec SPEC [--observer FILE]]
    python studies/production/quartz_check.py --judge OUT.json

The lane is ``tictactoe``; its rules are the same on both sides, and every
position can be solved. For each way that the server can serve the script asks

* every reachable position that is not finished, as a raw board, twice, with
  the round-trip time of each first request as seen by the client;
* every seventh position again as a move list, in the order that first reached
  it and in another order of the same moves;
* the 72 two-ply openings as games against exact minimax, from both sides.

It then runs every position twice through a memo whose slots are crowded on
purpose (a one-byte digest, so at most 256 slots for 4520 positions) and whose
every hit is asked again, and it records what the server does when a network
is requested and none is attached.

A request whose evaluator call fails with the server's typed error is asked
again, at most twice; the record counts the requests that needed it. Without
``--evaluator`` only the ways ``direct`` and ``cpu`` are run; that is also the
state of a host without CUDA. The record stores the version and the
SHA-256 of the binary and of the attached files, never a path. ``--judge``
recomputes the summary from the recorded moves with the solver alone.
"""

import argparse
import hashlib
import json
import lzma
import os
import platform
import sys
import tempfile
import time

import numpy as np

from clipr_net.cache import CacheCorrupt
from clipr_net.games import play_game, solve
from clipr_net.quartz import QuartzError, QuartzMemo, QuartzPlayer, QuartzServer, TicTacToe

TTT = TicTacToe()
GAME = TTT.game
RETRIES = 2  # a failed evaluator call is asked again at most twice; the record counts how often that was needed


def opened(path, mode):
    """Text file, XZ-compressed when the name ends in ``.xz``."""
    if not str(path).endswith(".xz"):
        return open(path, mode)
    return lzma.open(path, mode + "t", **({} if mode == "r" else {"preset": 9 | lzma.PRESET_EXTREME}))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reachable():
    """Every reachable unfinished position with one move order that leads to it, sorted."""
    seen, stack = {}, [(GAME.initial(), ())]
    while stack:
        state, line = stack.pop()
        if state in seen or GAME.outcome(state) is not None:
            continue
        seen[state] = line
        stack.extend((GAME.play(state, int(a)), (*line, int(a))) for a in np.flatnonzero(GAME.legal(state)))
    return sorted(seen.items())


def other_order(line):
    """The same position through another order of the same moves, or ``None``."""
    first, second = list(line[0::2]), list(line[1::2])
    for mine in (first[::-1], first):
        for theirs in (second[::-1], second):
            new = [m for pair in zip(mine, theirs) for m in pair] + mine[len(theirs):]
            if tuple(new) == line:
                continue
            state = GAME.initial()
            for cell in new:
                if GAME.outcome(state) is not None:
                    break  # this order ends the game on the way
                state = GAME.play(state, cell)
            else:
                return new
    return None


def openings():
    start = GAME.initial()
    return [GAME.play(GAME.play(start, a), b) for a in range(9) for b in range(9) if a != b]


def check_requests(data, positions):
    """Each single-key call contributes one unique key within its batch.

    Two calls per position yield one fresh evaluation and one verified hit.
    The server counter also covers retries in the history, game and memo passes.
    """
    memo = data["memo"]
    expected = dict(requests=2 * positions, unique=2 * positions, hits=positions,
                    computed=positions, verified=positions, evictions=0)
    if memo["corrupt"] is not False or any(type(memo[k]) is not int or memo[k] != v for k, v in expected.items()):
        raise ValueError("incomplete or inconsistent QUARTZ memo verification")
    game_moves = sum((len(line) + (i % 2 == 0)) // 2 for i, line in enumerate(data["games"]))
    minimum = 4 * positions + 2 * len(data["orders"]) + game_moves
    retried = data["retried_of_first_two_passes"]
    if not (type(retried) is int and 0 <= retried <= 2 * positions and type(data["requests"]) is int
            and minimum + retried <= data["requests"] <= minimum * (1 + RETRIES)):
        raise ValueError("inconsistent QUARTZ server request count")


def judge(record):
    """Summary of one record from its moves and the exact solver."""
    _, table = solve(GAME)
    states = [s for s, _ in reachable()]
    starts = openings()
    out = {}
    for way, data in record["ways"].items():
        check_requests(data, len(states))
        first, second = data["moves"], data["repeat"]
        legal = sum(bool(GAME.legal(s)[int(m)]) for s, m in zip(states, first, strict=True))
        sound = sum(-table[GAME.key(GAME.play(s, int(m)))] == table[GAME.key(s)] for s, m in zip(states, first))
        kept = 0
        for (o, side), line in zip([(o, side) for o in range(72) for side in (0, 1)], data["games"], strict=True):
            state = starts[o]
            want = table[GAME.key(state)] * (1 if side == 0 else -1)
            for cell in line:
                state = GAME.play(state, int(cell))
            result = GAME.outcome(state) * (1 if len(line) % 2 == 0 else -1)  # for the side that moved first
            kept += (result if side == 0 else -result) >= want
        out[way] = dict(
            positions=len(states), legal=int(legal), sound=int(sound),
            repeat_differs=sum(a != b for a, b in zip(first, second, strict=True)),
            orders_asked=len(data["orders"]),
            board_vs_history_differs=sum(int(first[i]) != same for i, same, _ in data["orders"]),
            order_differs=sum(same != other for _, same, other in data["orders"]),
            games=len(data["games"]), games_kept=int(kept),
        )
    later = record["ways"].get("direct after attaching")
    unchanged = None if later is None else later["moves"] == record["ways"]["direct"]["moves"]
    return dict(ways=out, direct_unchanged_by_attaching=unchanged)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--binary")
    ap.add_argument("--iters", type=int, default=64)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--evaluator", help="model file for configure_prod")
    ap.add_argument("--gpu-spec", help="gpu_spec for configure_prod, for example bin_io_fast_unix:/path/to.sock")
    ap.add_argument("--observer", help="neural CPU observer file for configure_prod")
    args = ap.parse_args()
    if args.judge:
        with opened(args.output, "r") as f:
            record = json.load(f)
        again = judge(record)
        if again != record["summary"]:
            sys.exit("the recorded summary does not follow from the recorded moves")
        print(json.dumps(again, indent=1, sort_keys=True))
        return
    if os.path.exists(args.output):
        sys.exit("choose a new output path")
    if not args.binary or bool(args.evaluator) != bool(args.gpu_spec) or (args.observer and not args.evaluator):
        sys.exit("give --binary; --evaluator and --gpu-spec go together; --observer needs both")
    control = dict(iters=args.iters, seed=args.seed)
    positions = reachable()
    _, table = solve(GAME)

    def best(state):
        legal = np.flatnonzero(GAME.legal(state))
        return int(legal[int(np.argmax([-table[GAME.key(GAME.play(state, int(a)))] for a in legal]))])

    ways, refused, attached = {}, {}, {}

    class _IdentityProxy:
        def __init__(self, server, expected_eval, expected_obs, expected_wd):
            self._server = server
            self._eval = expected_eval
            self._obs = expected_obs
            self._wd = expected_wd

        @property
        def requests(self):
            return self._server.requests

        @property
        def alive(self):
            return self._server.alive

        @property
        def memo_version(self):
            return self._server.memo_version

        def __getattr__(self, name):
            return getattr(self._server, name)

        def move(self, *margs, **mkwargs):
            out = self._server.move(*margs, **mkwargs)
            if out.get("evaluator_sha256") != self._eval:
                sys.exit("server move evaluator_sha256 mismatch")
            if out.get("observer_sha256") != self._obs:
                sys.exit("server move observer_sha256 mismatch")
            if self._wd is not None and out.get("weights_digest") != self._wd:
                sys.exit("server move weights_digest mismatch")
            return out

    def _extract_identity(cfg, require_observer):
        if not isinstance(cfg, dict):
            sys.exit("configure reply must be a JSON object")
        eval_sha = cfg.get("evaluator_sha256")
        if type(eval_sha) is not str or not eval_sha:
            sys.exit("configure reply missing evaluator_sha256")
        obs_sha = None
        if require_observer:
            obs_sha = cfg.get("observer_sha256")
            if type(obs_sha) is not str or not obs_sha:
                sys.exit("configure reply missing observer_sha256")
        wd = cfg.get("weights_digest")
        if wd is not None and not ((type(wd) is str and wd) or type(wd) is int):
            sys.exit("configure reply has invalid weights_digest")
        return eval_sha, obs_sha, wd

    with tempfile.TemporaryDirectory() as scratch, QuartzServer(args.binary, cwd=scratch, timeout=60) as q:
        def survey(way, label=None, client=q):
            start, sent = time.perf_counter(), client.requests
            moves, waits, served, retried = [], [], [], 0
            for s, _ in positions:
                tick = time.perf_counter()
                out = client.move(TTT.name, way=way, retries=RETRIES, **TTT.position(s), **control)
                waits.append(1000 * (time.perf_counter() - tick))
                served.append(out.get("request_wall_ms", out.get("wall_ms")))
                moves.append(out["move"])
                retried += out["clipr_retries"] > 0
            latency = dict(zip(("p50", "p95", "p99"), (round(float(v), 4) for v in np.percentile(waits, (50, 95, 99)))))
            latency.update(max=round(max(waits), 4), mean=round(float(np.mean(waits)), 4),
                           server_mean=None if None in served else round(float(np.mean(served)), 4))
            repeat = []
            for s, _ in positions:
                out = client.move(TTT.name, way=way, retries=RETRIES, **TTT.position(s), **control)
                repeat.append(out["move"])
                retried += out["clipr_retries"] > 0
            orders = []
            for i, (_, line) in enumerate(positions):
                new = other_order(line) if i % 7 == 0 else None
                if new is not None:
                    orders.append([i] + [int(client.move(TTT.name, way=way, moves=list(history), retries=RETRIES, **control)["move"])
                                         for history in (line, new)])
            player = QuartzPlayer(client, TTT, way=way, retries=RETRIES, **control)
            games = []
            for start_state in openings():
                for side in (0, 1):
                    pair = (player, best) if side == 0 else (best, player)
                    games.append("".join(map(str, play_game(GAME, *pair, state=start_state)[1])))
            memo = QuartzMemo(client, verify=1.0, digest=lambda key: hashlib.sha256(key).digest()[:1], retries=RETRIES)  # 256 slots
            corrupt = False
            try:
                for s, _ in positions:
                    for _ in range(2):  # the second request is a hit, and every hit is asked again
                        memo.move(TTT.name, way=way, **TTT.position(s), **control)
            except CacheCorrupt:
                corrupt = True
            ways[label or way] = dict(moves="".join(map(str, moves)), repeat="".join(map(str, repeat)),
                             orders=orders, games=games,
                             memo=dict(memo.stats, corrupt=corrupt), requests=client.requests - sent,
                             round_trip_ms=latency, retried_of_first_two_passes=int(retried),
                             seconds=round(time.perf_counter() - start, 3))

        def refusals(label):
            got = {}
            for way in ("gpu", "both"):
                try:
                    q.move(TTT.name, way=way, retries=RETRIES, **TTT.position(GAME.initial()), **control)
                    got[way] = "served"
                except QuartzError as error:
                    got[way] = dict(error=error.code, alive=q.alive)
                    if error.code == "evaluator_not_loaded":
                        safe = q.move(TTT.name, way=way, fallback=True, **TTT.position(GAME.initial()), **control)
                        got[way]["fallback"] = safe["clipr_way"]
            refused[label] = got

        refusals("nothing attached")
        survey("direct")
        survey("cpu")
        if args.evaluator:
            fields = dict(gpu_spec=args.gpu_spec, evaluator_path=args.evaluator, require_evaluator=True, clear_cache=True)
            cfg = q.configure(TTT.name, **fields)
            eval_sha, _, wd = _extract_identity(cfg, require_observer=False)
            attached["evaluator_sha256"] = eval_sha
            attached["weights_digest"] = wd
            refusals("evaluator attached")
            survey("gpu", client=_IdentityProxy(q, eval_sha, None, wd))
            if args.observer:
                cfg = q.configure(TTT.name, **fields, observer_path=args.observer)
                eval_sha, obs_sha, wd = _extract_identity(cfg, require_observer=True)
                attached["evaluator_sha256"] = eval_sha
                attached["observer_sha256"] = obs_sha
                attached["weights_digest"] = wd
                survey("both", client=_IdentityProxy(q, eval_sha, obs_sha, wd))
            survey("direct", "direct after attaching")
        info, identity = dict(q.info), q.identity
    record = dict(
        meta=dict(server=info, binary_sha256=identity.rsplit("/", 1)[1], python=platform.python_version(),
                  numpy=np.__version__, lane=TTT.name, **control, attached=attached),
        refused=refused, ways=ways,
    )
    record["summary"] = judge(record)
    with opened(args.output, "x") as f:
        json.dump(record, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
