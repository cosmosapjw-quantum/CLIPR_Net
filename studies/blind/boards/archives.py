"""Pinned observations. Reconstruct public planes independently of eligible queries."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'context/games'))
import quartz_roles as archive


def grid(moves,side,rules):
    board,to_play=rules._start(side),1
    for j in moves:
        if j<side*side:
            if side==8:
                for p in rules._othello(board,to_play)[j]:
                    board[p]=to_play
            board[j]=to_play
        to_play*=-1
    a=np.asarray(board,dtype=np.int8).reshape(side,side)*to_play
    z=np.linspace(-1,1,side,dtype=np.float32)
    row,col=np.meshgrid(z,z,indexing='ij')
    return np.stack((a==1,a==-1,row,col),0).astype(np.float32)


def compare(data,side,g,test):
    choices=[r for r in data if 0<=r["key"]<side*side and r['total']>=4]
    if len(choices)<2:
        return None
    assert len(set(r['key'] for r in choices))==len(choices)
    i,j=g.choice(len(choices),2,replace=False)
    a,b=choices[i],choices[j]
    for opt in (a,b):
        assert len(opt['values'])==(opt['total'] if test else 4)
        assert min(map(archive.f32,opt['values'][:4]))==archive.f32(opt['w'])
    tie=int(g.integers(2))*2-1
    def scores(k):
        d=min(map(archive.f32,a['values'][:k]))-min(map(archive.f32,b['values'][:k]))
        return (1 if d>0 else -1 if d<0 else tie), int(d!=0)
    return [a['key'],b['key']],scores(4),scores(None) if test else (0,0)


def digest(*arr):
    return hashlib.sha256(b''.join(a.detach().numpy().tobytes() for a in arr)).hexdigest()


def load(quartz,tag):
    root=Path(quartz)/'tools'
    side={'g15':15,'o8':8}[tag]
    rules=archive.rules_from(root)
    seen=set()
    panels=[]
    notes={}
    for test in (False,True):
        kind='access' if test else 'reply'
        g=np.random.default_rng(37000+10*side+int(test))
        manifest=archive.checked(root/kind/'SHA256SUMS',archive.MANIFESTS[kind]).decode()
        pins={k:v for v,k in map(str.split,manifest.splitlines())}
        boards=[]
        queries=[]
        partial=[]
        full=[]
        repeated=ineligible=0
        for s in archive.SEEDS:
            fname=f'{tag}-{s}-'+('reference.jsonl.gz' if test else 'fit.json')
            raw=archive.checked(root/kind/'evidence'/fname,pins['./evidence/'+fname])
            if test:
                entries=[(a['moves'],a['v']) for a in map(json.loads,gzip.decompress(raw).splitlines())]
            else:
                entries=json.loads(raw)['examples']
            assert len(entries)==(128 if test else 64)
            for moves,candidates in entries:
                key=archive.canonical(moves,side,rules)
                if key in seen:
                    repeated+=1
                    continue
                seen.add(key)
                item=compare(candidates,side,g,test)
                if item is None:
                    ineligible+=1
                    continue
                q,y,f=item
                x=grid(moves,side,rules)
                assert x[:2].reshape(2,-1)[:,q].sum()==0
                a=(x[0]-x[1]).astype(np.int8)
                assert min(np.rot90(w,t).tobytes() for w in (a,a.T) for t in range(4))==key
                boards.append(x)
                queries.append(q)
                partial.append(y)
                full.append(f)
        panel=tuple(torch.tensor(np.asarray(v)) for v in (boards,queries,partial,full))
        n=len(boards)
        signs=panel[2][:,0]
        notes[kind]=dict(n=n,repeated=repeated,ineligible=ineligible,
                       positives=int((signs>0).sum()),strict=int(panel[2][:,1].sum()),
                       identity=digest(*panel))
        if test:
            fsign=panel[3][:,0]
            mask=panel[2][:,1].bool() & panel[3][:,1].bool()
            notes[kind].update(full_positives=int((fsign>0).sum()),
                        full_strict=int(panel[3][:,1].sum()),both_strict=int(mask.sum()),
                        inversions=int(((fsign!=signs)&mask).sum()))
        else:
            assert not panel[3].any()
        panels.append(panel)
    return panels, notes


if __name__=='__main__':
    for game in ('g15','o8'):
        print(game,load(sys.argv[1],game)[1])
