"""Only the simulator uses the hidden ports, cell labels or role maps."""
import numpy as np
import torch
from clipr_discovery.context import locate

def release(a,y,lag):
    """Vectorized logical queue for a single precommitted phase, drained in full."""
    report=np.zeros(a.size+lag,dtype=bool)
    report[lag:]=(a==y).ravel()
    return np.where(report[lag:].reshape(a.shape),a,-a)

MASKS = np.array([[7,11,21,42,52,56],[7,11,21,44,50,56],[7,11,28,44,49,50]])
LAWS = 2*((MASKS[:,:,None] >> np.arange(6)) & 1)-1


def world(seed, contexts, n, queries, mode='test'):
    g=np.random.default_rng(seed)
    b=contexts
    h=np.arange(b)
    target=g.integers(0,8,size=(b,2))
    code=g.random((b,2,8,12)).argsort(-1)
    raw=code[h[:,None],np.arange(2),target].argsort(-1)
    role=raw%6
    kind=g.integers(0,2,size=b) if mode=='train' else np.full(b,2)
    F=LAWS[kind[:,None,None],role[:,0,:,None],role[:,1,None,:]]
    if mode=='unique':
        role=raw
        F=2*(((raw[:,0,:,None]-raw[:,1,None,:])%12)<6).astype(int)-1
    if mode=='source':
        F=LAWS[(h%2)[:,None,None],role[:,0,:,None],role[:,1,None,:]]
    def panel(t,query):
        if mode in ('bridge','split'):
            if query:
                colors=np.ones((b,t,2),dtype=int)
                if mode=='split':
                    colors[:,:,0]=0
            elif mode=='bridge':
                colors=np.array([[0,0],[0,1],[1,0]])[g.integers(3,size=(b,t))]
            else:
                colors=np.repeat(g.integers(2,size=(b,t,1)),2,axis=-1)
            z=colors[:,:,:,None]*6+g.integers(6,size=(b,t,2,8))
            X=code[h[:,None,None,None],np.arange(2)[None,None,:,None],np.arange(8),z]
        else:
            X=g.integers(12,size=(b,t,2,8))
        a=X[h[:,None],np.arange(t),0,target[:,0,None]]
        j=X[h[:,None],np.arange(t),1,target[:,1,None]]
        y=F[h[:,None],a,j]*np.where(g.random((b,t))<.05,-1,1)
        return X,y,a*12+j
    x,y,cells=panel(n,False)
    addr,stats=locate(x,release(np.ones_like(y),y,2))
    xq,yq,cq=panel(queries,True)
    pair=xq[h[:,None,None],np.arange(queries)[None,:,None],np.arange(2),addr[:,None,:]]
    index=torch.from_numpy(pair[:,:,0]*12+pair[:,:,1])
    def histogram(cell):
        return np.bincount((cell+h[:,None]*144).ravel(),minlength=b*144).reshape(b,12,12)
    H=histogram(cells)
    j,k=cq//12,cq%12
    empty=(H[h[:,None],j,k]==0)&(H.sum(2)[h[:,None],j]>0)&(H.sum(1)[h[:,None],k]>0)
    def latent(c):
        return role[h[:,None],0,c//12]*12+role[h[:,None],1,c%12]
    virgin=histogram(latent(cells)).reshape(b,144)[h[:,None],latent(cq)]==0
    return stats,index,yq,(F,role,(target==addr).all(1),empty,virgin)


def feedback(logit,index,y):
    logits=logit.flatten(1).gather(1,index)
    answer=np.where(logits.detach().numpy()>=0,1,-1)
    labels=release(answer,y,2)
    return logits,torch.from_numpy(labels).float(),answer==labels
