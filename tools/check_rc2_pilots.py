"""Independent replay of corrected CPU labels, Quartz games and AZ time pilots."""
import argparse
import csv
import gzip
import math
from itertools import groupby
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
import lzma
from pathlib import Path

MNK = {'mnk_4x4_3': (4, 3), 'mnk_5x5_4': (5, 4),
       'mnk_4x4_3_blocked': (4, 3), 'mnk_3x3_3_diagnostic': (3, 3)}


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def start(name):
    if name in ('ring_6', 'ring_8'):
        return (2,) * int(name[-1])
    n, _ = MNK[name]
    b = [0] * (n * n)
    if name.endswith('_blocked'):
        b[5] = b[10] = 3
    return tuple(b)


def play(name, state, move, ply):
    """Return next state and signed terminal result for the player who opened."""
    b = list(state)
    require(type(move) is int and 0 <= move < len(b), 'bad index')
    sign = (-1) ** ply
    if name.startswith('ring_'):
        require(b[move] > 0, 'empty ring site')
        direction = 1 if b[move] == 2 else -1
        b[move] -= 1
        if b[move - 1] and b[(move + 1) % len(b)]:
            b[(move + direction) % len(b)] -= 1
        return tuple(b), (sign if sum(b) == 0 else None)
    n, k = MNK[name]
    require(b[move] == 0, 'occupied or forbidden site')
    b[move] = 1 + ply % 2
    row, col = divmod(move, n)
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        run = 1
        for step in (1, -1):
            for t in range(1, k):
                r, c = row + step * dr * t, col + step * dc * t
                if not (0 <= r < n and 0 <= c < n and b[r*n+c] == b[move]):
                    break
                run += 1
        if run >= k:
            return tuple(b), sign
    return tuple(b), (None if 0 in b else 0)


@lru_cache(None)
def legal_openings(name):
    """The archive permits an initial position or exactly two legal plies."""
    first = start(name)
    states = {first}
    for ply in (0, 1):
        following = set()
        for b in states:
            for i, cell in enumerate(b):
                if (cell > 0 if name.startswith('ring_') else cell == 0):
                    after, result = play(name, b, i, ply)
                    if result is None:
                        following.add(after)
        states = following
    return states | {first}


def replay(entry):
    name = entry['game']
    state = tuple(entry.get('opening', start(name)))
    require(state in legal_openings(name), 'opening not reachable')
    term = None
    for ply, move in enumerate(entry['moves']):
        require(term is None, 'continued after terminal')
        state, term = play(name, state, move, ply)
    require(term is not None, 'truncated game')
    if entry['phase'] == 'selfplay':
        require(term == entry['first_result'] and entry['plies'] == len(entry['moves']), 'selfplay mismatch')
    else:
        term *= 1 if entry['contender_first'] else -1
        require(term == entry['score_contender'], 'arena mismatch')
    return term


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def terminal(moves):
    """Absolute outcome from the first player's perspective, no engine imports."""
    state = (0,)*9
    result = None
    for k, move in enumerate(moves):
        require(result is None, "after terminal")
        state, result = play("mnk_3x3_3_diagnostic",state,move,k)
    require(result is not None,"incomplete")
    return result


def check_labels(folder):
    meta = read(folder / "controller.json")
    require(meta["rollouts_sha256"] == digest(folder / "rollouts.json"),"trajectory hash")
    rows = read(folder / "rollouts.json")
    require([r["issued_tick"] for r in rows] == list(range(210)), "issue index")
    used = 0
    games = Counter()
    ids = set()
    for gid, group in groupby(rows, key=lambda r: r["game_id"]):
        require(gid not in ids,"game split")
        ids.add(gid)
        episodes = list(group)
        end = episodes[-1]
        moves = end["move_path"]+[end["chosen_move"]]
        score = terminal(moves)
        games[score]+=1
        require(len(episodes)==len(moves)-1,"missing state")
        for k,r in enumerate(episodes,1):
            i = r["issued_tick"]
            require(moves[:k]==r["move_path"] and r["chosen_move"]==moves[k],"played action")
            require(r["proposed_move"] in set(range(9))-set(moves[:k]),"illegal proposal")
            require(r["legal_count"]==9-k and r["propensity"]==1/(9-k),"propensity")
            z = score*(-1)**k
            v = r["root_value"]
            require(-1<=v<=1 and r["released_outcome"]==z and r["ply"]==k,"frame")
            require(r["game_end_tick"]==end["issued_tick"]+1 and
                    r["release_tick"]==end["issued_tick"]+1+(1,2,4)[i%3] and
                    r["receipt_missing"]==(i%5==4),"clock")
            require(r["audit_error_bit"]==int(abs(z-v)>.90) and
                    r["audit_withdraw_label"]==int(r["block0_overrun"] or r["deadline_miss"] or abs(z-v)>1.05)
                    and r["audit_stop_label"]==int(r["early_stopped"] or abs(v)>=.75),"derived label")
            used+=int(r["release_tick"]<=147 and not r["receipt_missing"])
    require(games=={1:27,-1:4,0:1} and used==114,"prefix")
    require(meta["training"]["training_data"]["dataset_sha256"]==
            "6401d0c5cf6b47601d7f601173ab9261fbeb605d8183be47d2df0dc0801625ff", "independent correction")
    return dict(label_rows=len(rows),used=used,episodes=len(ids))


def check_factor(folder):
    data=read(folder/"parity.json")
    file=folder/"games.json.gz"
    require(digest(file)==data["replay"]["sha256"],"game hash")
    games=json.loads(gzip.decompress(file.read_bytes()))
    with (folder/"four_way.csv").open() as f:
        rows=list(csv.DictReader(f))
    require(set(games)==set(data["arms"]) and len(rows)==3*len(games),"missing arm")
    answer={}
    for name,group in games.items():
        counts=defaultdict(Counter)
        seen=set()
        for slot in group["slot_records"]:
            opp,idx,side=slot["opponent"],slot["opening_idx"],slot["arm_color"]
            key=(opp,idx,side)
            require(key not in seen and side in (1,2),"bad slot")
            seen.add(key)
            moves=slot["moves"]
            opening=data["protocol"]["openings"][idx]
            require(moves[:len(opening)]==opening,"opening")
            value=terminal(moves)*(3-2*side)
            require(slot["score"]==(value+1)/2,"game score")
            for target in (opp,"all_matched"):
                counts[target][value]+=1
        require(len(seen)==64,"horizon")
        for opp,c in counts.items():
            row,=[r for r in rows if r["arm"]==name and r["opponent"]==opp]
            report=data["arms"][name]["by_opponent"][opp]
            for result,field in [(1,"wins"),(0,"draws"),(-1,"losses")]:
                require(c[result]==int(row[field])==report[field],"WDL discrepancy")
        answer[name]=[counts["all_matched"][k] for k in [1,0,-1]]
    return answer


def check_wall(folder,device):
    report=read(folder/f"wall_{device}.json")
    raw=folder/f"wall_{device}.xz"
    require(digest(raw)==report["games_xz_sha256"],"archive")
    data=json.loads(lzma.decompress(raw.read_bytes()))
    require(digest(folder/"selfplay_lock.json")==report["selfplay_lock_sha256"]==
            data["selfplay_lock_sha256"],"protocol")
    wdl=Counter()
    seen=set()
    for g in data["records"]:
        result=replay(g)
        if g["phase"]!="selfplay":
            key=(g["game"],g["pair_idx"],g["contender_first"])
            require(key not in seen,"duplicate")
            seen.add(key)
            wdl[result]+=1
    require(len(seen)==report["completed"]==report["horizon_games"],"horizon")
    require(all((game,i,not first) in seen for game,i,first in seen),"unpaired")
    for result,f in [(1,"wins"),(0,"draws"),(-1,"losses")]:
        require(wdl[result]==sum(g[f] for g in report["games"].values()),"match count")
    ratio=(report["train_wall_s"]+report["az_eval_wall_s"])/report["base_total_wall_s"]
    require(math.isclose(ratio,report["actual_time_ratio"]) and
            (.95<=ratio<=1.05)==report["matched_time"] and report["selfplay_contract_violations"]==0,"budget")
    return dict(games=len(seen),ratio=ratio,wdl=[wdl[k] for k in (1,0,-1)])


def check_budget(data):
    """Audit the archived six-seed CPU experiment without importing its trainer."""
    models = ("direct", "roles", "quadratic")
    seeds = range(26012701, 26012707)
    conditions = [(0., False), (0., True), (.7, False), (1., False)]
    expected = {(rho, null, s, m) for rho, null in conditions for s in seeds for m in models}
    require(data["promotion_allowed"] is False, "pilot promoted")
    rows = {}
    for r in data["rows"]:
        key = r["overlap"], r["null"], r["seed"], r["model"]
        require(type(r["null"]) is bool and key in expected and key not in rows, "unpaired trial")
        require((r["train_reads"], r["test_reads"], r["delay_batches"], r["budget_ms"]) ==
                (10240, 2048, 2, 300.), "unequal exposure or budget")
        require(type(r["replay"]) is int and r["replay"] >= 0 and
                r["updates"] == 160 + r["replay"], "update count")
        require(type(r["hits"]) is int and 0 <= r["hits"] <= 2048 and
                r["accuracy"] == r["hits"]/2048, "accuracy")
        for field in ("view_consistency", "intervention_flip", "arm1_rate"):
            require(0 <= r[field] <= 1 and (2048*r[field]) % 1 == 0, "diagnostic rate")
        require(0 < r["train_ms"] <= r["total_ms"] < math.inf, "clock")
        # 94% training allocation with 0.6% grace, plus a strict end-to-end limit.
        late = r["train_ms"] > 283.8 or r["total_ms"] > 300.
        require(r["missed"] is late, "deadline flag")
        rows[key] = r
    require(set(rows) == expected, "missing model, seed or condition")
    summaries = {(s["overlap"], s["null"]): s for s in data["summary"]}
    require(set(summaries) == set(conditions) and len(data["summary"]) == 4, "summary coverage")
    results = []
    for rho, null in conditions:
        s = summaries[rho, null]
        require(s["n"] == len(seeds) and set(s["means"]) == set(models), "summary labels")
        medians, p90s, misses = [], [], 0
        for m in models:
            arm = [rows[rho, null, seed, m] for seed in seeds]
            times = sorted(r["total_ms"] for r in arm)
            medians.append((times[2] + times[3])/2)
            p90s.append((times[4] + times[5])/2)  # linear quantile index (6-1)*.9
            misses += sum(r["missed"] for r in arm)
            for metric in ("accuracy", "total_ms", "updates"):
                mean = math.fsum(r[metric] for r in arm)/len(arm)
                require(math.isclose(s["means"][m][metric], mean, rel_tol=1e-12), "mean")
        med, tail = (max(t)/min(t) for t in (medians, p90s))
        matched = misses == 0 and med <= 1.05 and tail <= 1.10
        require(math.isclose(s["median_ratio"], med, rel_tol=1e-12) and
                math.isclose(s["p90_ratio"], tail, rel_tol=1e-12) and
                s["misses"] == misses and s["matched"] is matched, "budget summary")
        results.append(dict(overlap=rho, null=null, matched=matched, misses=misses))
    return results


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1]/"production/rc2/pilots")
    p=cli.parse_args().root
    print(json.dumps(dict(budget=check_budget(read(p/"budget.json")),
                          labels=check_labels(p/"qfinal"),quartz=check_factor(p/"factor"),
                          arena={d:check_wall(p/"az",d) for d in ("cpu","cuda")}),
                     indent=2,sort_keys=True))


if __name__=="__main__":
    main()
