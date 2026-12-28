"""Terminal feedback for CLIPR's existing Quartz GPU pattern network.

The original behavior is uniform on legal actions. For the chosen action A
and its eventual mover-relative game result Z in {-1, 0, 1}, replace the
one-hot imitation loss by -(1+Z) log pi(A|X). Its population minimizer
is proportional to 1 + E[Z|X,A] over legal moves if the total is positive.
When every action loses there is no policy signal. The value loss is unchanged.
No counterfactual outcome, expert policy, minimax target or role is supplied.

This is an exploratory fixed-example, fixed-update comparison. Timings include
data generation, training, serialization, reloading and the CPU policy arena.
Optional QZ173 trials are separate, fixed virtual-clock integration checks.
"""
import argparse
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from clipr_net.games import MNK
from clipr_net.quartz import QuartzServer, observed_way
from clipr_net.quartz_gpu import (DEFAULT_ARCH_CFG, build_clipr_quartz_net,
    configure_deterministic_runtime, encode_mnk_tictactoe_planes,
    generate_legal_selfplay_targets, load_canonical_weights,
    paired_quartz_gpu_server, save_canonical_weights, sha256_file)

ARMS = ('imitation', 'terminal')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def objective(logits, value, legal, action, outcome, arm):
    """Only the chosen action receives an observed label."""
    require(arm in ARMS, 'unknown arm')
    logp = torch.log_softmax(logits.masked_fill(~legal, -1e9), dim=1)
    weight = 1 + outcome * int(arm == 'terminal')
    return -(weight * (action * logp).sum(1)).mean() + torch.nn.functional.mse_loss(value, outcome)


def train(path, seed, games, epochs, arm):
    require(games > 0 and epochs > 0 and arm in ARMS, "training configuration")
    configure_deterministic_runtime(seed, use_cuda=False)
    raw = generate_legal_selfplay_targets(seed=seed, n_games=games)
    data_hash = sha256(b''.join(array.tobytes() for array in raw)).hexdigest()
    x, legal, action, result = map(torch.from_numpy, raw)
    x = x.reshape(-1, 17, 3, 3)
    require(bool(((action.sum(1) == 1) & ((action * legal).sum(1) == 1)).all()), 'illegal target')
    model = build_clipr_quartz_net()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001)
    gen = torch.Generator().manual_seed(seed+17)
    updates = 0
    for _ in range(epochs):
        for idx in torch.randperm(len(x), generator=gen).split(64):
            logits, value = model(x[idx])
            loss = objective(logits, value, legal[idx], action[idx], result[idx], arm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            updates += 1
    meta = dict(seed=seed, arm=arm, n_games=games, n_positions=len(x), epochs=epochs,
                batch_size=64, updates=updates, arch_cfg=dict(DEFAULT_ARCH_CFG),
                optimizer='AdamW', lr=.002, weight_decay=.0001, train_device='cpu',
                train_sha256=data_hash, minimax_used=False, quartz_gen2_used=False)
    digest, _ = save_canonical_weights(path, model.state_dict(), meta)
    return dict(meta, weights_sha256=digest)


def policy_arena(path, seed, pairs):
    """Direct greedy legal policy vs uniform, paired by RNG and color, no search."""
    require(pairs >= 1, 'empty arena')
    weights, meta, digest, _ = load_canonical_weights(path)
    model = build_clipr_quartz_net(meta['arch_cfg'])
    model.load_state_dict(weights, strict=True)
    model.eval()
    game = MNK(3, 3, 3)
    states = [game.initial() for _ in range(2*pairs)]
    traces = [[] for _ in states]
    draws = np.random.default_rng(seed).random((pairs, 5))
    for ply in range(9):
        queue = []
        for j, s in enumerate(states):
            if game.outcome(s) is not None:
                continue
            if ply%2 == j%2:
                queue.append(j)
            else:
                valid = np.flatnonzero(game.legal(s))
                mv = int(valid[int(draws[j//2, ply//2] * len(valid))])
                traces[j].append(mv)
                states[j] = game.play(s, mv)
        if queue:
            encoded = np.stack([encode_mnk_tictactoe_planes(states[j], traces[j]) for j in queue])
            legal = np.stack([game.legal(states[j]) for j in queue])
            with torch.inference_mode():
                scores, _ = model(torch.from_numpy(encoded).reshape(-1, 17, 3, 3))
                require(torch.isfinite(scores).all().item(), 'nonfinite score')
                decisions = scores.masked_fill(~torch.from_numpy(legal), -torch.inf).argmax(1).tolist()
            for j, mv in zip(queue, decisions):
                traces[j].append(mv)
                states[j] = game.play(states[j], mv)
    outcomes = [int(game.outcome(s)) * (-1)**(len(traces[j])+j) for j, s in enumerate(states)]
    return dict(seed=seed, digest=digest, scores=outcomes,
                wdl=[outcomes.count(x) for x in (1,0,-1)], score=(1+mean(outcomes))/2,
                moves=traces, policy_plies=sum((len(s)+1-j%2)//2 for j,s in enumerate(traces)))


def live_arena(path, seed, pairs):
    """Two independent servers, clearing caches between games. No fallback."""
    binary = Path(os.environ['QUARTZ_BIN']).resolve(strict=True)
    require(torch.cuda.is_available() and pairs > 0, 'CUDA required')
    path = path.resolve(strict=True)
    game = MNK(3, 3, 3)
    digest = sha256_file(path)
    rows = []
    env = dict(os.environ, OMP_NUM_THREADS='1', RAYON_NUM_THREADS='1',
               Q170_CACHE_FAST='1', QUARTZ173_PROD='1')
    with TemporaryDirectory(prefix='qg_') as tmp, QuartzServer(binary, env=env, cwd=tmp, timeout=15.) as cpu:
        with paired_quartz_gpu_server(binary, path, cwd=tmp) as (worker, gpu, conf):
            require(conf['evaluator_sha256'] == digest, 'GPU weights mismatch')
            before = worker.stats()['live_gpu_forwards']
            for i in range(2*pairs):
                cpu.configure('tictactoe', clear_cache=True)
                gpu.configure('tictactoe', clear_cache=True)
                state, moves, calls = game.initial(), [], []
                while game.outcome(state) is None:
                    learner = len(moves)%2 == i%2
                    way = 'gpu' if learner else 'cpu'
                    srv = gpu if learner else cpu
                    key = int(seed+10*i+len(moves))
                    t0 = perf_counter()
                    reply = srv.move('tictactoe', way=way, moves=list(moves),
                                     seed=key, iters=64, virtual_clock_blocks=4)
                    elapsed = (perf_counter()-t0)*1000
                    mv = int(reply['move'])
                    require(0 <= mv < 9 and game.legal(state)[mv], 'illegal engine move')
                    require(observed_way(reply) == way, 'unexpected engine route')
                    if learner:
                        require(reply.get('evaluator_sha256') == digest, 'unexpected evaluator')
                    calls.append(dict(way=way, seed=key, move=mv, wall_ms=elapsed,
                                      sims=reply.get('sims_total'), miss=reply.get('deadline_miss')))
                    moves.append(mv)
                    state = game.play(state, mv)
                result = int(game.outcome(state)) * (-1)**(len(moves)+i)
                rows.append(dict(color=1+i%2, calls=calls, outcome=result))
            forwards = worker.stats()['live_gpu_forwards']-before
            require(forwards > 0, 'no live GPU forwards')
    outcomes = [r['outcome'] for r in rows]
    return dict(binary_sha256=sha256_file(binary), weights_sha256=digest, gpu_forwards=forwards,
                virtual_clock_blocks=4, policy_device=torch.cuda.get_device_name(0),
                wdl=[outcomes.count(x) for x in (1,0,-1)], score=(1+mean(outcomes))/2, rows=rows)


def compare(rows):
    groups = {}
    times = {arm: [] for arm in ARMS}
    for r in rows:
        by_seed = groups.setdefault(r['seed'], {})
        require(r['arm'] not in by_seed and r['weights_sha256']==r['policy']['digest'], 'duplicate or stale')
        by_seed[r['arm']] = r
        times[r['arm']].append(r['total_ms'])
    delta = []
    for pair in groups.values():
        require(set(pair)==set(ARMS), 'unpaired')
        a,b = (pair[k] for k in ARMS)
        for k in ('updates','train_sha256','n_positions','n_games','epochs','arch_cfg'):
            require(a[k]==b[k], 'unmatched '+k)
        require(a['policy']['seed']==b['policy']['seed'] and
                len(a['policy']['scores'])==len(b['policy']['scores']), 'arena mismatch')
        delta.append(b['policy']['score']-a['policy']['score'])
    q = np.quantile(list(times.values()), [.5,.9], axis=1)
    ratio = q.max(1)/q.min(1)
    p = sum(abs(sum(x*s for x,s in zip(delta,signs))) >= abs(sum(delta))-1e-12
            for signs in product((-1,1),repeat=len(delta))) / 2**len(delta)
    return dict(seed_deltas=delta, mean_delta=mean(delta),
                sign_flip_p_if_exchangeable=p, median_ratio=ratio[0], p90_ratio=ratio[1],
                median_ms={arm:median(t) for arm,t in times.items()},
                mean_scores={arm:mean(v[arm]['policy']['score'] for v in groups.values()) for arm in ARMS},
                comparable_observed_times=bool(len(delta)>=3 and ratio[0]<=1.05 and ratio[1]<=1.10),
                fixed_time_cap=False, superiority_claimed=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--seeds', type=int, default=4)
    cli.add_argument('--games', type=int, default=256)
    cli.add_argument('--epochs', type=int, default=4)
    cli.add_argument('--pairs', type=int, default=128)
    cli.add_argument('--live-pairs', type=int, default=0)
    args = cli.parse_args()
    require(1<=args.seeds<=14 and min(args.games,args.epochs,args.pairs)>0 and args.live_pairs>=0,
            'invalid design')
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory() as folder:
        for arm in ARMS:
            path = Path(folder)/'warm.clprw'
            train(path, 51071000, 8, 1, arm)
            policy_arena(path, 51081000, 8)
    rows = []
    for i in range(args.seeds):
        for arm in ARMS[::(-1 if i%2 else 1)]:
            path = args.output/f'{arm}_{i}.clprw'
            start = perf_counter()
            row = train(path, 51071001+i, args.games, args.epochs, arm)
            split = perf_counter()
            outcome = policy_arena(path, 51081001+i, args.pairs)
            end = perf_counter()
            rows.append(dict(row, policy=outcome, file=path.name, train_ms=1000*(split-start),
                             eval_ms=1000*(end-split), total_ms=1000*(end-start)))
    report = dict(torch=str(torch.__version__), numpy=np.__version__, cpu_threads=torch.get_num_threads(),
                  purpose='exploratory fixed-update policy comparison', rows=rows, summary=compare(rows))
    (args.output/'study.json').write_text(json.dumps(report,allow_nan=False,sort_keys=True)+'\n')
    print(json.dumps(report['summary'],sort_keys=True),flush=True)
    if args.live_pairs:
        live = {arm:live_arena(args.output/f'{arm}_0.clprw',51091001,args.live_pairs) for arm in ARMS}
        (args.output/'live.json').write_text(json.dumps(live,allow_nan=False,sort_keys=True)+'\n')
        print(json.dumps({k:(v['wdl'],v['gpu_forwards']) for k,v in live.items()}))


if __name__ == '__main__':
    main()
