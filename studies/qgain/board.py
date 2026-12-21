"""Independent exhaustive three-by-three game with current-player inputs."""
import numpy as np

B, T, D = 128, 256, 2


def catalog():
    boards, records, edges, ends = [], {}, [], []
    grid = np.arange(9).reshape(3,3)
    lines = [*grid, *grid.T, grid.diagonal(), np.fliplr(grid).diagonal()]
    def insert(b, who):
        key = tuple(b)
        if key in records:
            return records[key]
        i = len(boards)
        boards.append(b)
        records[key] = i
        edges.append([-1]*9)
        win = any(abs(b[line].sum()) == 3 for line in lines)
        free = np.flatnonzero(b==0)
        ends.append(-who if win else (np.nan if len(free) else 0))
        if not win:
            for j in free:
                c = b.copy()
                c[j] = who
                edges[i][j] = insert(c,-who)
        return i
    insert(np.zeros(9,dtype=int),1)
    return np.array(boards), np.array(edges,dtype=np.int32), np.array(ends)


def split(boards, movable):
    views = boards[movable].reshape(-1,3,3)
    codes = np.stack([np.rot90(g,k,(1,2)).reshape(-1,9) @ (3**np.arange(8,-1,-1))
                      for g in [views,views.swapaxes(1,2)] for k in range(4)])
    _, orbit = np.unique(codes.min(0),return_inverse=True)
    order = np.random.default_rng(1402).permutation(orbit.max()+1)
    return [np.concatenate([movable[orbit==o] for o in group])
            for group in np.split(order,[355,474])]


class Env:
    def __init__(self):
        self.boards, self.e, self.end = catalog()
        self.side = 1-2*self.boards.sum(1)
        self.mask = self.e>=0
        self.moves = np.sort(np.where(self.mask,np.arange(9),9),1)
        self.n = self.mask.sum(1)
        self.x = np.zeros((len(self.boards),17,3,3),np.float32)
        values = (self.boards*self.side[:,None]).reshape(-1,3,3)
        self.x[:,0] = values>0
        self.x[:,1] = values<0
        self.x[:,16] = self.side[:,None,None]>0
        self.ids = split(self.boards,np.flatnonzero(self.n>=2))
        assert [len(self.side), self.n.sum(), np.isfinite(self.end).sum()] == [5478,16167,958]
        assert list(map(len,self.ids))==[2573,860,865]
    def play(self,r,a,tape,mode):
        who=self.side[r]
        cur=self.e[r,a]
        assert cur.min()>=0
        m=len(r)
        t=0
        while len(j:=np.flatnonzero(np.isnan(self.end[cur]))):
            idx=cur[j];n=self.n[idx]
            same=who[j]==self.side[idx]
            pos=np.where(same,(n*tape[j,t]).astype(int),mode[j]*(n-1))
            cur[j]=self.e[idx,self.moves[idx,pos]]
            assert cur.min()>=0
            t+=1;m+=len(j)
        return (who*self.end[cur]>0).astype(np.float32),m
    def deck(self,seed,part):
        rng=np.random.default_rng(50*seed+part)
        r=rng.choice(self.ids[part],(T,B))
        t=np.arange(T)[:,None]
        a,b=[rng.integers(k-12,k+13,B) for k in (85,171)]
        mode=(rng.integers(0,2,B)+(t>=a)+(t>=b))%2
        age=np.where(t<b,t-a,t-b)
        probe=(t%8==rng.integers(0,8,(T//8,B))[t[:,0]//8])
        assert (probe.sum(0)==T//8).all()
        u=self.moves[r,rng.integers(self.n[r])]
        return dict(r=r,mode=mode,tape=rng.random((T,B,8)),u=u,probe=probe,
                    early=(age>=0)&(age<16))
