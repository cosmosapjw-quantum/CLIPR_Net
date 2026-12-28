"""Independent exact controls. No Quartz or neural modules are imported."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, permutations, product
import json


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def solve(game, root, keep=None):
    """A finite exact tree returns the value and all optimal retained handles.

    The game advertises kind(s), legal(s), step(s, a) and payoff(s).
    The kinds 'max' and 'min' refer to a single consistent root frame.
    A declared chance position must supply probability(s, a) as a Fraction.
    Hidden states, cycles and simultaneous moves are outside the contract.
    """
    active = set()

    def visit(s, first):
        kind = game.kind(s)
        if kind == 'terminal':
            require(not first or keep is None, 'terminal has no selectable actions')
            return game.payoff(s), frozenset()
        require(kind in ('max', 'min', 'chance'), 'unsupported state information')
        require(not first or kind == 'max', 'need a root decision')
        require(s not in active, 'cycle needs an explicit rule or state expansion')
        active.add(s)
        ids = tuple(game.legal(s))
        require(ids and len(ids) == len(set(ids)), 'invalid legal handles')
        if first and keep is not None:
            subset = tuple(keep)
            subset_set = set(subset)
            require(subset and len(subset) == len(subset_set) and subset_set <= set(ids),
                    'invalid retained handles')
            ids = tuple(a for a in ids if a in subset_set)
        if kind == 'chance':
            prob = {a: game.probability(s, a) for a in ids}
            require(min(prob.values()) >= 0 and sum(prob.values()) == 1, 'invalid law')
        # Every successor is requested only after filtering the root.
        values = {a: visit(game.step(s, a), False)[0] for a in ids}
        active.remove(s)
        if kind == 'chance':
            return sum(prob[a] * values[a] for a in ids), frozenset()
        best = (max if kind == 'max' else min)(values.values())
        return best, frozenset(a for a, v in values.items() if v == best)

    return visit(root, True)


def max_loss(intervals, choice):
    """Sharp for a Cartesian family of possible complete action values."""
    require(choice in intervals and all(l <= u for l, u in intervals.values()),
            'invalid interval or action')
    lower = intervals[choice][0]
    return max([0] + [u - lower for a, (_, u) in intervals.items() if a != choice])


LABELS = ('pass', 79001, ('edge', -4))
REPLIES = (('child', 97), 'pass')
ROOT = -1
VALUES = (-1, 0, 1)


class Fixture:
    """A traversable game. Instrument effects inside step, not at the caller."""
    def __init__(self, actors, outcomes, labels=LABELS, reverse=False, allowed=None):
        self.actors = actors
        self.outcomes = outcomes
        self.root_ids = dict(zip(labels, range(3)))
        self.reverse = reverse
        self.allowed = allowed
        self.trace = []

    def kind(self, s):
        if s == ROOT:
            return 'max'
        return self.actors[s] if s < 3 else 'terminal'

    def payoff(self, s):
        return self.outcomes[s-3]

    def legal(self, s):
        ids = tuple(self.root_ids) if s == ROOT else REPLIES
        return ids[::-1] if self.reverse else ids

    def probability(self, s, a):
        return F(3, 4) if a == REPLIES[0] else F(1, 4)

    def step(self, s, a):
        self.trace.append((s, a))
        if s == ROOT:
            require(self.allowed is None or a in self.allowed, 'omitted branch touched')
            return self.root_ids[a]
        return 3+2*s+REPLIES.index(a)


def exhaustive_games():
    counts = Counter()
    by_size = {k: Counter() for k in (1, 2, 3)}
    for actors in product(('min', 'max'), repeat=3):
        for terminal in product(VALUES, repeat=6):
            counts['trees'] += 1
            # Independent closed form. The reference obtains no successor states.
            q = [(min if owner == 'min' else max)(terminal[2*i:2*i+2])
                 for i, owner in enumerate(actors)]
            for k, row in by_size.items():
                for indices in combinations(range(3), k):
                    best = max(q[i] for i in indices)
                    loss = max(q)-best
                    row['decisions'] += 1
                    row['strict_losses'] += int(loss > 0)
                    row['total_loss'] += loss
                    row['saved_transitions'] += 3 * (3-k)
                    for j, labels in enumerate(permutations(LABELS)):
                        subset = tuple(labels[i] for i in indices)
                        game = Fixture(actors, terminal, labels, j % 2 == 1, subset)
                        actual = solve(game, ROOT, subset)
                        opt = frozenset(labels[i] for i in indices if q[i] == best)
                        require(actual == (best, opt), 'value or transport mismatch')
                        require(len(game.trace) == 3*k, 'edge count mismatch')
                        require({a for s, a in game.trace if s == ROOT} == set(subset),
                                'incorrect root support')
                        require({(s,a) for s,a in game.trace if s != ROOT} ==
                                set(product(indices, REPLIES)), 'reply mask leakage')
                        counts['transported_runs'] += 1
    return dict(counts=counts, by_size=by_size)


def exhaustive_intervals():
    result = Counter()
    pairs = list(combinations_with_replacement(VALUES, 2))
    for bounds in product(pairs, repeat=3):
        result['boxes'] += 1
        feasible = [[x for x in VALUES if l <= x <= u] for l, u in bounds]
        for i, a in enumerate(LABELS):
            result['decisions'] += 1
            gap = max_loss(dict(zip(LABELS, bounds)), a)
            brute = max(max(q)-q[i] for q in product(*feasible))
            require(gap == brute, 'incomplete certificate')
            result['guaranteed'] += int(gap == 0)
    return result


def adversarial_checks():
    # Alternatives 1 and 2 agree on both continuations. The unvisited third
    # option is either a certain loss or a certain win.
    pair = [Fixture(['min']*3, (0, 0, -1, -1, w, w), allowed=LABELS[:2]) for w in (-1, 1)]
    first = [solve(g, ROOT, LABELS[:2]) for g in pair]
    require(first[0] == first[1] and pair[0].trace == pair[1].trace, 'visible evidence changed')
    best = [solve(Fixture(g.actors, g.outcomes), ROOT)[1] for g in pair]
    require(best[0].isdisjoint(best[1]), 'no ambiguity')
    # Repeated turns, then a nonuniform chance branch. Use both signs.
    extra = (1, -1, 0, 0, -1, -1)
    keep = LABELS[:2]
    right = solve(Fixture(('max','min','min'), extra), ROOT, keep)
    wrong = solve(Fixture(('min','min','min'), extra), ROOT, keep)
    require(right[1] == {'pass'} and wrong[1] == {79001}, 'turn order')
    event = (-1, 1, 0, 0, -1, -1)
    true_chance = solve(Fixture(('chance','min','min'), event), ROOT, keep)
    assume_max = solve(Fixture(('max','min','min'), event), ROOT, keep)
    require(true_chance[1] == {79001} and assume_max[1] == {'pass'}, 'chance law')
    # Concealed fair sign. Every pure guess has expected payoff zero.
    payoff = ((1, -1),(-1, 1))
    honest = max(F(sum(column),2) for column in zip(*payoff))
    leaked = F(sum(max(row) for row in payoff),2)
    # Matching pennies. Opposite mixing of the same matrix bounds value from
    # above and below at zero. A sequential opponent sees the realized action.
    sequential = max(min(row) for row in payoff)
    lower = min(F(sum(col),2) for col in zip(*payoff))
    upper = max(F(sum(row),2) for row in payoff)
    require(honest == lower == upper == 0 and sequential == -1 and leaked == 1,
            'hidden state or joint action')
    return dict(indistinguishable_pair_success_limit=0.5,
                retained_observations=len(pair[0].trace),extra_turn_choice_changed=True,
                chance_choice_changed=True,hidden_valid_value=float(honest),
                hidden_leaking_value=float(leaked),simultaneous_value=float(lower),
                sequentialized_value=sequential)


if __name__ == '__main__':
    print(json.dumps(dict(scope='independent synthetic oracle only',
                          games=exhaustive_games(), intervals=exhaustive_intervals(),
                          controls=adversarial_checks()), indent=2))
