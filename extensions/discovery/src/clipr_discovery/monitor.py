"""Delayed control of a frozen unordered-pair response. NumPy CPU implementation."""
import numpy as np

MODES=('always','probe','passive','orient','pooled')


class Monitor:
    """One vector of simultaneous independent examples. One bit per stream at lag two.

    w and partition are produced on training data. Names in step must be unique
    integers 0 through 7 on each row and signs must be +1 or -1. No hidden
    boundary or change flag is used. An outcome must be independent of the action.
    """
    def __init__(self,w,partition,n,mode,seed):
        self.w=np.array(w,copy=True)
        if (self.w.ndim!=2 or self.w.shape[1]!=28 or not np.isfinite(self.w).all()
                or mode not in MODES or n<=0):
            raise ValueError("invalid field or mode")
        _,self.label=np.unique(np.asarray(partition),return_inverse=True)
        if self.label.shape!=(len(w),):
            raise ValueError("expected one segment index per row")
        if mode=='pooled':
            self.label.fill(0)
        self.mode=mode
        self.i,self.j=np.triu_indices(8,1)
        self.best=abs(self.w).argmax(1)
        self.rng=np.random.default_rng(seed)
        self.idx=np.arange(n)
        self.score=np.zeros((n,1+int(self.label.max())),dtype=np.int16)
        self.off=np.zeros_like(self.score,dtype=bool)
        self.pending=[None,None]
        self.t=0

    def _update(self,feedback):
        if self.t<2:
            if feedback is not None:
                raise ValueError('early bit')
            return
        c=np.asarray(feedback)
        if c.dtype!=np.bool_ or c.shape!=self.idx.shape:
            raise ValueError("invalid delayed correctness")
        if self.mode=='always':
            return
        u=self.t%2
        region,valid,compare,emitted=self.pending[u]
        hit=(compare==emitted)==c
        key=self.idx,region
        delta=np.where(hit==self.off[key],1,-1)
        score=np.maximum(0,self.score[key]+delta*valid)
        change=score>=9
        self.score[key]=np.where(change,0,score)
        self.off[key]^=change
        k,available,_,_=self.pending[1-u]
        available &= ~(change & (k==region))

    def step(self,names,x,z,r,feedback):
        """Validate an external row before updating any pending evidence."""
        names,x,z,r=map(np.asarray,(names,x,z,r))
        n=len(self.idx)
        if (names.shape!=(n,8) or x.shape!=names.shape or names.dtype.kind not in 'iu'
                or not (np.sort(names,axis=1)==np.arange(8)).all()
                or z.shape!=(n,) or r.shape!=(n,) or z.dtype.kind not in 'fiu'
                or not np.isfinite(z).all() or (np.abs(z.astype(float))>1).any()
                or x.dtype.kind not in 'fi' or r.dtype.kind not in 'fi'
                or not ((x==1)|(x==-1)).all() or not ((r==1)|(r==-1)).all()):
            raise ValueError("invalid observation")
        return self._step_validated(names,x,z,r,feedback)

    def _step_validated(self,names,x,z,r,feedback):
        """Internal fast path for generator-validated fixtures only."""
        self._update(feedback)
        b=np.clip(((z+1)*(len(self.w)/2)).astype(np.int64),0,len(self.w)-1)
        region=self.label[b]
        off=self.off[self.idx,region]
        use=~off
        if self.mode=='probe':
            use=use | (self.rng.random(len(z))<.25)
        if self.mode=='orient':
            use=np.ones_like(off)
        if self.mode in ('passive','pooled'):
            witness=off.copy()
        else:
            witness=np.zeros_like(off)
        # Restore public names independently of the order of presentation.
        ordered=np.empty_like(x)
        ordered[self.idx[:,None],names]=x
        emitted=r.copy()
        compare=np.zeros_like(r)
        paid=self.idx[use]
        if paid.size:
            vals=ordered[paid]
            values=(self.w[b[paid]]*vals[:,self.i]*vals[:,self.j]).sum(1)
            d=np.where(values>=0,1.,-1.)
            compare[paid]=d
            emitted[paid]=d
        if self.mode=='orient':
            emitted[off]*=-1
        thin=self.idx[witness]
        if thin.size:
            ix=b[thin]
            e=self.best[ix]
            compare[thin]=np.where(self.w[ix,e]>=0,1,-1)*ordered[thin,self.i[e]]*ordered[thin,self.j[e]]
        self.pending[self.t%2]=(region,use|witness,compare,emitted.copy())
        self.t+=1
        return emitted,use,witness,off
