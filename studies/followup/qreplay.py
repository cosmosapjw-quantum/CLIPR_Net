"""Independent retrospective audit of rc2 Q1/A1. No package or engine imports.

Scores reflect recorded play. The 3x3 perfect-play oracle is *only* a post-hoc
diagnostic. Its values and any other arm's data must never enter a policy.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
from itertools import product
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2] / 'production/rc2/validation'
OPEN = [()] + [(i,) for i in range(9)] + [(0, 4), (4, 0), (0, 8), (2, 4), (1, 4), (4, 2)]
OPP = ('seeded_uniform_legal', 'quartz_direct_opp')
QARMS = ('timed_base_cpu', 'cpu_ctrl_active', 'cpu_ctrl_observe', 'gpu_pattern',
         'cpu_plus_gpu_active', 'cpu_plus_gpu_observe', 'quartz_gen2_ref',
         'bridge_direct_i64', 'bridge_cpu_vcb4_i64', 'bridge_cpu_obs_vcb4_i64',
         'bridge_cpu_act_vcb4_i64')
GAMES = {'mnk_3x3_3_diagnostic': (3, 3), 'mnk_4x4_3': (4, 3),
         'mnk_4x4_3_blocked': (4, 3), 'mnk_5x5_4': (5, 4), 'ring_6': (6, 0), 'ring_8': (8, 0)}
TIC = 'mnk_3x3_3_diagnostic'


def require(value, message):
    if not value:
        raise ValueError(message)


def read(root, node, stem):
    p = root / node
    s = json.loads((p / 'summary.json').read_bytes())
    raw = (p / (stem + '.jsonl')).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == s[stem + '_jsonl_sha256'], 'raw digest')
    return s, [json.loads(row) for row in raw.splitlines()]


def start(name):
    n, k = GAMES[name]
    if not k:
        return (2,) * n
    return tuple(3 if name.endswith('blocked') and i in (5, 10) else 0 for i in range(n*n))


def play(name, board, move, ply):
    """Result is absolute, +1 means the opening player won."""
    n, k = GAMES[name]
    x = list(board)
    require(type(move) is int and 0 <= move < len(x), "move index")
    if not k:
        require(x[move] > 0, "ring depletion")
        x[move] -= 1
        if x[move-1] and x[(move+1) % n]:
            x[(move + (1 if x[move] else -1)) % n] -= 1
        return tuple(x), None if any(x) else (-1)**ply
    require(x[move] == 0, "occupied")
    x[move] = 1 + ply % 2
    for u, v in ((1, 0), (0, 1), (1, 1), (-1, 1)):
        length = 1
        for d in (-1, 1):
            a, b = divmod(move, n)
            a, b = a+d*u, b+d*v
            while 0 <= a < n and 0 <= b < n and x[a*n+b] == x[move]:
                length += 1
                a, b = a+d*u, b+d*v
        if length >= k:
            return tuple(x), (-1)**ply
    return tuple(x), None if 0 in x else 0


@lru_cache(None)
def q_values(board):
    """Minimax value after each move, from the current player's perspective."""
    ply = 9-board.count(0)
    scores = {}
    for i, cell in enumerate(board):
        if not cell:
            nxt, z = play(TIC, board, i, ply)
            scores[i] = z*(-1)**ply if z is not None else -max(q_values(nxt).values())
    return scores


def cluster(differences):
    """One paired mean per training block. Enumerate all block bootstrap draws.

    The discrete range is descriptive. The two-sided sign test requires
    independent, sign-exchangeable block effects under the null. With three
    blocks its smallest possible p is .25, not evidence of equivalence.
    """
    n = len(differences)
    require(1 <= n <= 6, "unsupported number of blocks")
    observed = mean(differences)
    boot = sorted(mean(draw) for draw in product(differences, repeat=n))
    p = sum(abs(sum(x*s for x, s in zip(differences, signs))) >= abs(sum(differences))-1e-12
            for signs in product((-1, 1), repeat=n)) / (2**n)
    return dict(blocks=differences, mean=observed,
                block_bootstrap_p025_p975=[boot[int(.025*len(boot))], boot[int(.975*len(boot))]],
                two_sided_sign_flip_if_exchangeable=p)


def q_audit(summary, rows):
    require(max(q_values(start(TIC)).values()) == 0, "oracle")
    arms = defaultdict(dict)
    moves = defaultdict(Counter)
    for r in rows:
        if r['record_type'] != 'game':
            continue
        name = r['arm']
        b, i, side = r['block'], r['opening_idx'], r['arm_color']
        key = (b, r['opponent'], i, side)
        require(key not in arms[name] and tuple(r['opening']) == OPEN[i]
                and r['moves'][:len(OPEN[i])] == r['opening'], "slot or opening")
        board, z, own = start(TIC), None, 0
        for ply, mv in enumerate(r['moves']):
            require(z is None, "continued past terminal")
            if ply >= len(OPEN[i]) and 1+ply%2 == side:
                own += 1
                score = q_values(board)
                loss = max(score.values())-score[mv]
                moves[name]['consequential'] += int(len(set(score.values())) > 1)
                moves[name]['mistakes'] += int(loss > 0)
                moves[name]['minimax_loss_halfpoints'] += loss
            board, z = play(TIC, board, mv, ply)
        require(z is not None and own == r['arm_moves'] and len(r['moves']) == r['total_plies']
                and r['score'] == (1 + z*(3-2*side))/2, "terminal score or move count")
        require(r['result'] == {1:'win', .5:'draw', 0:'loss'}[r['score']], "result")
        require(r['cpu_interventions'] == r['withdraw_interventions']+r['early_stop_interventions'],
                "intervention count")
        arms[name][key] = r
    expected = set(product(range(3), OPP, range(len(OPEN)), (1, 2)))
    require(set(arms) == set(QARMS) and all(set(v) == expected for v in arms.values()), "arm coverage")
    out = {}
    for name in QARMS:
        v = arms[name]
        track = 'equal_sim_bridge' if name.startswith('bridge') else 'equal_wall'
        s = summary[track+'_track']['arms'][name]
        for k, r in v.items():
            ref = arms['timed_base_cpu'][k]
            require((r['track'], r['game_seed'], r['opp_seed']) ==
                    (track, ref['game_seed'], ref['opp_seed']), "unpaired seed")
        wdl = [sum(r['score'] == score for r in v.values()) for score in (1, .5, 0)]
        require(wdl == [s[k] for k in ('wins','draws','losses')], "summary WDL")
        counts = {}
        for k, field in [('arm_moves','total_moves'),('srv_misses','server_deadline_misses'),
                         ('wall_overruns','wall_deadline_overruns'),('fallbacks','fallbacks'),
                         ('overruns','combined_overruns'),('withdraw_interventions','withdraw_interventions'),
                         ('early_stop_interventions','early_stop_interventions'),
                         ('early_stop_noop','early_stop_noop_under_budget')]:
            counts[k] = sum(r[k] for r in v.values())
            require(counts[k] == s[field], "summary count "+k)
        target = {'cpu_plus_gpu_active':'cpu', 'bridge_cpu_act_vcb4_i64':'direct'}.get(name)
        switched = s['effective_way_counts'].get(target, 0) if target else 0
        if target:
            require(switched == counts['withdraw_interventions'] and counts['fallbacks'] == 0,
                    "switch count must be unconfounded by fallback")
        out[name] = dict(wdl=wdl, score=mean(r['score'] for r in v.values()),
                         measured_game_move_ms=sum(r['wall_ms_sum'] for r in v.values()),
                         aggregate_route_changes_consistent_with_withdrawal=switched,
                         **counts, **moves[name])
    contrasts = {}
    for a, ref in [('cpu_ctrl_active','timed_base_cpu'), ('cpu_ctrl_observe','timed_base_cpu'),
                   ('gpu_pattern','timed_base_cpu'), ('cpu_plus_gpu_active','gpu_pattern'),
                   ('cpu_plus_gpu_observe','gpu_pattern'), ('bridge_cpu_act_vcb4_i64','bridge_cpu_vcb4_i64')]:
        results = cluster([mean(arms[a][k]['score']-arms[ref][k]['score'] for k in expected if k[0] == b)
                           for b in range(3)])
        changes = Counter()
        for key in sorted(expected):
            left, right = (arms[arm][key]['moves'] for arm in (a, ref))
            state = start(TIC)
            for ply, (x, y) in enumerate(zip(left, right)):
                if x != y:
                    if 1+ply%2 != key[-1]:
                        changes["opponent_changed"] += 1
                    else:
                        # Both actions were chosen on the same board. Later states
                        # can diverge and are excluded from this contrast.
                        v = q_values(state)
                        delta = v[x] - v[y]
                        changes['better' if delta > 0 else 'worse' if delta < 0 else 'tied'] += 1
                    break
                state, _ = play(TIC, state, x, ply)
        results['different_games'] = sum(changes.values())
        results['first_divergence_minimax'] = dict(changes)
        contrasts[a+' minus '+ref] = results
    return dict(games=sum(map(len,arms.values())), arms=out, contrasts=contrasts,
                limitation="Per-move timing and routing absent from the archive. Route changes are "
                           "aggregate checks only. Minimax diagnostics are conditional on visited states.")


@lru_cache(None)
def openings(name):
    first = {start(name)}
    order = first
    for ply in (0, 1):
        order = {play(name, board, i, ply)[0] for board in order for i, x in enumerate(board)
                 if (x > 0 if name.startswith('ring') else x == 0)}
    return first | order


def a_audit(summary, rows):
    paired, matches = {}, defaultdict(list)
    selfplay = set()
    for r in rows:
        if r['record_type'] == 'meta':
            continue
        game = r['game']
        board = tuple(r.get('opening', start(game)))
        require(board in openings(game), 'illegal opening')
        z = None
        for ply, mv in enumerate(r['moves']):
            require(z is None, 'after terminal')
            board,z = play(game, board, mv, ply)
        require(z is not None, "truncated record")
        if r['phase'] == 'selfplay':
            require(r['first_result'] == z and len(r['moves']) == r['plies'], 'selfplay')
            selfplay.add((r['device'], r['seed'], game, r['gen'], r['game_idx']))
            continue
        first = r['contender_first']
        require(type(first) is bool and z*(1 if first else -1) == r['score_contender'], 'arena score')
        require((game == TIC) == r['diagnostic_only'], 'transfer boundary')
        key = (r['device'],r['phase'],r['opponent'],r['seed'],game,r['pair_idx'],first)
        require(key not in paired, 'duplicate game')
        paired[key] = r['opening']
        matches[key[:3]].append(r)
    require(len(selfplay)==1600 and len(paired)==2600 and
            all(paired[(*k[:-1], not k[-1])] == val for k,val in paired.items()), 'game coverage')
    out = {}
    for (dev, phase, opp), group in sorted(matches.items()):
        if phase != 'wall_equal_'+dev:
            continue
        s = summary[dev+'_slice']
        report = s['equal_wall_time_summary'][opp]
        wdl = [sum(r['score_contender']==x for r in group) for x in (1,0,-1)]
        require(wdl == [report[k] for k in ('wins','draws','losses')], "aggregate WDL")
        deltas, ratios = [], []
        for rec in s['per_seed']:
            sub = [r for r in group if r['seed']==rec['seed']]
            require(len(sub)==(60 if dev=='cpu' else 40), 'seed coverage')
            deltas.append(mean(r['score_contender'] for r in sub)/2)
            times = rec['wall_opponents'][opp]
            require(0 <= times['az_eval_wall_s']-sum(r['contender_wall_s'] for r in sub) < .1
                    and -1e-6 <= times['base_total_wall_s']-sum(r['opponent_wall_s'] for r in sub) < .1,
                    'unexplained raw timing difference')
            observed = (rec['train_wall_s']+times['az_eval_wall_s'])/times['base_total_wall_s']
            require(abs(observed-times['actual_time_ratio'])<2e-6, 'time ratio')
            # Sensitivity only: assign *all* evaluation ledger union time outside
            # opponent moves/setup to AZ, including pre-action value probes.
            ratios.append((rec['train_wall_s']+times['eval_ledger_union_wall_ms']/1000
                           - times['base_total_wall_s'])/times['base_total_wall_s'])
        out[dev+' vs '+opp] = dict(wdl=wdl, score=.5+mean(deltas),
                                  per_training_seed_score_minus_half=cluster(deltas),
                                  all_union_residual_charged_to_az_ratios=ratios)
    return dict(selfplay=len(selfplay), arena=len(paired), equal_wall=out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=ROOT)
    root = cli.parse_args().root
    print(json.dumps(dict(Q1=q_audit(*read(root,'Q1','factorial')),
                          A1=a_audit(*read(root,'A1','arena'))), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
