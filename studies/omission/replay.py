"""Refit with the recorded optimizer counts, never with the recorded scores."""
from . import train,second
from .recount import D
import gzip
import json
import torch

def verify():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    out = []
    for module, prefix in [(train,''),(second,'second_')]:
        cfg = json.loads((D/(prefix+'lock.json')).read_text())
        for s in cfg['seeds']:
            for n in (5,7):
                for a in module.ARMS:
                    f = D/(prefix+'runs')/f'{s}_{n}_{a}.json.gz'
                    row = json.loads(gzip.decompress(f.read_bytes()))
                    kw = {'replay' if module is train else 'fixed':row['steps']}
                    result = module.run(n, s+10000*n, a, 0, cfg['pairs'], cfg['states'], **kw)
                    skip = {'cpu','wall','shared','arena','training','probe','diagnostic_cpu','diag','fit'}
                    bad = sorted(k for k in (set(row)|set(result))-skip if row[k]!=result[k])
                    print(f.name, bad, file=__import__('sys').stderr,flush=True)
                    out.append(dict(file=f.name, hash=result['model'], mismatches=bad))
    print(json.dumps(out,indent=1))
    if any(r['mismatches'] for r in out):
        raise ValueError("refit mismatch")

if __name__ == '__main__':
    verify()
