"""After the initial reversal, assess the same policies on a separate seed block."""
from pathlib import Path
import json
from collections import Counter
if __package__:
    from . import challenge as c
else:
    import challenge as c


def run():
    rows=dict(retired=[],unrestricted=[])
    for seed in range(63691001,63691065):
        f=c.discover(seed)
        for k,mode in (("retired",True),("unrestricted",False)):
            rows[k].append(c.trial(seed,f,True,retire=mode))
    stats={k:dict(summary=c.summary(r)["switch"],paths=dict(Counter(
        ','.join(str(j[2]) for j in x['changes']) for x in r))) for k,r in rows.items()}
    return dict(rows=rows,stats=stats)


if __name__=='__main__':
    obj=run()
    (Path(__file__).resolve().parent/'fresh.json').write_text(json.dumps(obj,separators=(',',':'))+'\n')
    print(json.dumps(obj['stats'],indent=2))
