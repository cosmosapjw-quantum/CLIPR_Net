"""Collect root values INSIDE search; never populate the cache with a free probe."""
from clipr_net.search import Search


def timed_players(game,evaluator,seconds,c_puct):
    observed=[]
    def make(pair,color):
        turn_values=[]
        observed.append(turn_values)
        def move(state):
            first=True
            def capture(s):
                nonlocal first
                result=evaluator(s)
                if first:
                    if s != state:
                        raise RuntimeError("expected root first")
                    turn_values.append(float(result[1]))
                    first=False
                return result
            result=Search(game,capture,c_puct=c_puct).run(state,seconds=seconds)
            if first:
                raise RuntimeError("missing root")
            return result.action
        return move
    return make,observed


def attribute(captured,records,calibration):
    if len(captured)!=len(records):
        raise ValueError("missing paired game")
    for values,game in zip(captured,records):
        first=game["contender_first"]
        if len(values)!=len(game["moves"][0 if first else 1::2]):
            raise ValueError("missing root score")
        calibration["v"].extend(values)
        calibration["z"].extend([float(game["score_contender"])]*len(values))
