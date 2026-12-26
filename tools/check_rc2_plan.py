"""Validate the RC2 research graph and evidence without granting publication."""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'production/rc2/plan.json'
SCOPED = frozenset('F1 F2 F3 F4 F5 F6 J1 R1 R2'.split())
OPEN = frozenset('L1 B1 R3 R4 J2 R5 A1 Q1 D1 P1 P2 P3 Z1'.split())


def require(condition, why):
    if not condition:
        raise ValueError(why)


def artifact(root, name):
    p = (root / name).resolve()
    require(not Path(name).is_absolute() and p.is_relative_to(root.resolve())
            and p.is_file() and p.stat().st_size, 'missing or unsafe evidence '+name)
    return p


def validate(plan, root=ROOT):
    require(plan['schema'] == 1 and plan['target'] == '1.3.0rc2' and
            plan['publication'] == 'held_before_tag', 'wrong scope or publication status')
    nodes = {r['id']: r for r in plan['nodes']}
    require(len(nodes) == len(plan['nodes']) and set(nodes) == SCOPED | OPEN, 'node inventory')
    closed, deps = set(), {}
    for i, n in nodes.items():
        for field in ('objective', 'procedure', 'accept', 'on_failure', 'evidence'):
            require(isinstance(n[field], str) and n[field].strip(), 'missing '+field)
        d = set(n['depends'])
        require(len(d) == len(n['depends']) and d <= nodes.keys() and i not in d, 'bad dependency '+i)
        deps[i] = d
        if i in SCOPED:
            require(n['status'] == 'scoped', 'pilot must stay scoped')
            artifact(root, n['evidence'])
            closed.add(i)
            continue
        require(n['status'] in ('planned', 'blocked', 'reviewed'), 'unsupported state')
        require(n['evidence'].startswith('production/rc2/validation/'+i+'/')
                and '..' not in Path(n['evidence']).parts, 'wrong node path')
        if n['status'] == 'reviewed':
            payload = artifact(root, n['evidence'])
            r = json.loads(artifact(root, str(Path(n['evidence']).with_name('review.json'))).read_text())
            require(r['node'] == i and r['accepted'] is True and r['reviewer'].strip()
                    and re.fullmatch('[0-9a-f]{40}', r['source_commit'])
                    and r['scope'].strip() and r['limitations'].strip()
                    and r['sha256'] == hashlib.sha256(payload.read_bytes()).hexdigest(),
                    'unbound review '+i)
            closed.add(i)
    visited = set()
    while len(visited) < len(nodes):
        layer = {k for k, d in deps.items() if k not in visited and d <= visited}
        require(layer, 'cycle')
        visited |= layer
    require(nodes.keys()-set.union(*deps.values()) == {'Z1'}, 'orphan branch')
    for edge in ('F1>F3', 'F2>F3', 'F3>F4', 'F1>F5', 'F4>F6', 'F5>F6',
                 'F2>J1', 'F2>R1', 'R1>R2', 'L1>B1', 'L1>R3', 'R3>R4',
                 'B1>R4', 'J1>J2', 'B1>J2', 'R4>R5', 'J2>R5', 'B1>A1',
                 'F5>A1', 'B1>Q1', 'F4>Q1', 'P1>P2', 'P1>P3'):
        parent, child = edge.split('>')
        require(parent in deps[child], 'missing edge '+edge)
    require(deps['L1'] >= {'F6','J1','R2'} and deps['D1'] >= {'R5','A1','Q1'}
            and deps['Z1'] >= {'P2','P3'} and deps['P1'] >= {'D1'}, 'missing mandatory gate')
    require(all(deps[k] <= closed for k in closed), 'unreviewed dependency')
    return dict(total=len(nodes), scoped=len(SCOPED), reviewed=len(closed-SCOPED),
                ready=sorted(k for k, d in deps.items() if nodes[k]['status']=='planned' and d <= closed),
                blocked=sorted(k for k, n in nodes.items() if n['status']=='blocked'),
                remaining=sorted(nodes.keys()-closed), publication=plan['publication'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    result = validate(json.loads(PLAN.read_text()))
    print(json.dumps(result, indent=2))
    if args.require_complete and result['remaining']:
        raise SystemExit(1)
