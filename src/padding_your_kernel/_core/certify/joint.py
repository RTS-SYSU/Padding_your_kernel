"""Single-slice pressure AFTER enforcing per-group tag ways.

Each entry v[w,t,g] counts distinct tags for choice t of warp w in group g.
Contributions must be disjoint between warps. Shared labels require separate
accounting before this can be used. NumPy is needed only for price search.
"""
from dataclasses import dataclass
from itertools import product
from math import prod

from ..parametric import _integer


@dataclass(frozen=True)
class Joint:
    lower: int
    upper: int
    choices: tuple
    scale: int
    prices: tuple
    residual: int

    @property
    def exact(self):
        return self.lower==self.upper


def value(counts,cap,choices):
    return sum(min(b,sum(counts[w][i][g] for w,i in enumerate(choices)))
               for g,b in enumerate(cap))


def _reduced(counts,cap,candidate,scale,prices):
    """Exclude every option whose dual slack alone exceeds the allowance."""
    weighted=[[sum(a*b for a,b in zip(v,prices)) for v in warp] for warp in counts]
    best=list(map(max,weighted))
    cost=sum(best)+sum(b*(scale-p) for b,p in zip(cap,prices))
    allowance=cost-(candidate+1)*scale
    keep=[[j for j,x in enumerate(row) if hi-x<=allowance] for row,hi in zip(weighted,best)]
    return cost//scale,keep


def verify(counts,cap,proof):
    """Independent integer replay. No optimisation routine is trusted."""
    if (not _integer(proof.scale,1) or len(proof.prices)!=len(cap)
            or any(not _integer(x) or x>proof.scale for x in proof.prices)
            or len(proof.choices)!=len(counts) or not counts or not cap
            or any(not _integer(x) for x in cap)
            or any(not _integer(t) or t>=len(warp) for t,warp in zip(proof.choices,counts))
            or any(len(v)!=len(cap) or any(not _integer(x) for x in v) for w in counts for v in w)
            or value(counts,cap,proof.choices)!=proof.lower):
        return False
    bound,keep=_reduced(counts,cap,proof.lower,proof.scale,proof.prices)
    if proof.upper<proof.lower:
        return False
    if proof.upper==bound:
        return True
    return (proof.exact and prod(map(len,keep))<=proof.residual and
            all(value(counts,cap,z)<=proof.lower for z in product(*keep)))


def clipped_peak(counts,cap,*,iterations=128,limit=20000):
    """Integer certificates, including a finite-work fallback.

    Coordinate search constructs a feasible lower witness. Group prices
    supply valid upper bounds for every iterate, without a trained weight.
    A remaining gap may be closed by a reduced exact search.
    """
    import numpy as np
    a=np.asarray(counts)
    b=np.asarray(cap)
    if (not _integer(iterations,1) or not _integer(limit) or a.ndim!=3
            or b.shape!=a.shape[2:] or not all(a.shape)
            or any(v.dtype.kind not in "ui" or v.min()<0 for v in (a,b))):
        raise ValueError("expected nonnegative integer warp x choice x group counts")
    n,m,g=a.shape
    scale=512
    bound0=(int(a.max())*n+int(b.max())+1)
    if bound0**2*(g+1)*scale > 2**62:
        raise ValueError("integer product outside safe working range")
    a=a.astype(np.int64,copy=False)
    b=b.astype(np.int64,copy=False)
    price=np.full(g,scale,dtype=np.int64)
    best=-1
    ceiling=None
    for step in range(iterations):
        score=a@price
        picks=score.argmax(axis=1)
        loads=a[np.arange(n),picks].sum(axis=0)
        cost=int(score.max(axis=1).sum()+(scale-price)@b)
        if ceiling is None or cost<ceiling:
            ceiling,witness=cost,tuple(price.tolist())
        if ceiling//scale<=best:
            break
        # Each accepted change strictly increases a finite integer objective.
        if step<12 or step%10==0:
            cur=loads.copy()
            while True:
                moved=False
                for w in range(n):
                    left=cur-a[w,picks[w]]
                    gain=np.minimum(left+a[w],b).sum(axis=1)
                    if gain[picks[w]]<gain.max():
                        moved=True
                        picks[w]=gain.argmax()
                        cur=left+a[w,picks[w]]
                if not moved:
                    break
            total=int(np.minimum(cur,b).sum())
            if total>best:
                best,path=total,tuple(picks.tolist())
            if best>=ceiling//scale:
                break
        norm=max(1,int((b-loads)@(b-loads)))
        step_size=max(1,(cost-best*scale+norm//2)//norm)
        price=np.clip(price+step_size*(b-loads),0,scale)
    upper=ceiling//scale
    residual=0
    if best<upper:
        scores=a@np.asarray(witness)
        allowance=int(ceiling)-(best+1)*scale
        keep=[np.flatnonzero(v.max()-v<=allowance).tolist() for v in scores]
        size=prod(map(len,keep))
        if size<=limit:
            residual=size
            for indices in product(*keep):
                total=int(np.minimum(a[np.arange(n),indices].sum(axis=0),b).sum())
                if total>best:
                    best,path=total,indices
                if best==upper:
                    break
            upper=best
    return Joint(best,upper,path,scale,witness,residual)
