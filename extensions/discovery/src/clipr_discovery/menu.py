"""Choice reachability under optional, independent, non-increasing corrections."""
from math import isfinite
from collections.abc import Callable, Iterable, Sequence


def reachable(values: Sequence[float], eligible: Iterable[int],
              inspect: Callable[[int], float]) -> tuple[int, ...]:
    """Return attainable winners in initial order. Call inspect for just one reply score.

    A reply can lower only its own score. Ties favor the original first maximizer
    then smaller original indices. Class-coupled decisions need a further check.
    """
    w = tuple(map(float, values))
    if not w or not all(map(isfinite, w)):
        raise ValueError("finite nonempty scores required")
    valid = set(eligible)
    if not all(type(j) is int and 0 <= j < len(w) for j in valid):
        raise ValueError("invalid eligible indices")
    order = sorted(range(len(w)), key=lambda j: (-w[j], j))
    out = order[:1]
    blocker = (-float("inf"), False, 0)
    for current, nxt in zip(order, order[1:]):
        target = (w[nxt], False, -nxt)
        if current not in valid or blocker >= target:
            break
        z = float(inspect(current))
        if not isfinite(z):
            raise ValueError("reply score must be finite")
        blocker = max((min(z, w[current]), current == order[0], -current), blocker)
        if blocker >= target:
            break
        out.append(nxt)
    return tuple(out)
