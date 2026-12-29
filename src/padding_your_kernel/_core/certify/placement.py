"""Slot and tag placement for a common set of logical reuse positions.

Multiple positions may share one line on either side. A negative judgement
returns the actual positions, not just a numerical overload. This is an
ideal simultaneous placement question, not an assertion about replacement.
"""
from collections import Counter,defaultdict,deque
from dataclasses import dataclass
from itertools import combinations

from ..parametric import _integer


@dataclass(frozen=True)
class Quotas:
    """Each tag belongs to one set, each set belongs to one slice."""
    group: dict
    owner: dict
    ways: dict
    slots: dict

    def __post_init__(self):
        if (not all(g in self.ways and g in self.owner and self.owner[g] in self.slots
                    for g in self.group.values())
                or not all(_integer(i) for i in [*self.ways.values(),*self.slots.values()])):
            raise ValueError("missing or invalid group or slice quota")

    def where(self,tag):
        g=self.group[tag]
        return g,self.owner[g]

    def fits(self,tags):
        groups,slices=Counter(),Counter()
        for tag in set(tags):
            g,s=self.where(tag)
            groups[g]+=1
            slices[s]+=1
            if groups[g]>self.ways[g] or slices[s]>self.slots[s]:
                return False
        return True


@dataclass(frozen=True)
class Inclusion:
    holds: bool | None
    resource: tuple | None = None
    witness: tuple = ()
    branches: int = 0
    reason: str = ""


def _flow(edges,old,reserved,stop):
    """Unit residual cover through slice -> group -> new tag.

    Assumption: each unreserved old tag reaches only one uncovered new tag.
    Multiple old tags in a group reaching the same new tag are equivalent.
    """
    used_g,used_s=Counter(),Counter()
    for a in reserved:
        g,s=old.where(a)
        used_g[g]+=1
        used_s[s]+=1
    graph=defaultdict(dict)
    root,sink=object(),object()
    def link(i,j,capacity):
        if j not in graph[i]:
            graph[i][j]=capacity
            graph[j][i]=0
    choose={}
    for a,b in edges:
        g,s=old.where(a)
        gi,si,bi=("group",g),("slice",s),("tag",b)
        link(root,si,old.slots[s]-used_s[s])
        link(si,gi,old.ways[g]-used_g[g])
        link(gi,bi,1)
        link(bi,sink,1)
        choose[gi,bi]=(a,b)
    for _ in range(max(0,stop)):
        parent={root:None}
        q=deque([root])
        while q and sink not in parent:
            u=q.popleft()
            for v,c in graph[u].items():
                if c>0 and v not in parent:
                    parent[v]=u
                    q.append(v)
        if sink not in parent:
            break
        u=sink
        while u is not root:
            t=parent[u]
            graph[t][u]-=1
            graph[u][t]+=1
            u=t
    return [edge for (g,b),edge in choose.items() if graph[b][g]]


def _weighted(neighbors,old):
    """No merges: old tag value = its number of distinct new tags."""
    grouped=defaultdict(list)
    sliced=defaultdict(list)
    for a in neighbors:
        grouped[old.group[a]].append(a)
    def best(rows,n):
        return sorted(rows,key=lambda x:-len(neighbors[x]))[:n]
    for g,tags in grouped.items():
        sliced[old.owner[g]].extend(best(tags,old.ways[g]))
    return [(a,b) for s,tags in sliced.items() for a in best(tags,old.slots[s]) for b in neighbors[a]]


def _violation(edges,old,capacity,budget):
    need=capacity+1
    neighbors=defaultdict(dict)
    reverse=defaultdict(dict)
    for a,b in edges:
        neighbors[a][b]=True
        reverse[b][a]=True
    if len(reverse)<need:
        return True,[],0,"under quota"
    if old.fits(neighbors):
        return False,[(next(iter(aa)),b) for b,aa in reverse.items()][:need],0,"reference fits"
    if all(len(aa)==1 for aa in reverse.values()):
        z=_weighted(neighbors,old)
        return len(z)<need,z[:need],0,"weighted rank"
    split=[a for a,v in neighbors.items() if len(v)>1]
    singleton=[(a,next(iter(v))) for a,v in neighbors.items() if len(v)==1]
    tested=0
    for size in range(min(len(split),need)+1):
        for chosen in combinations(split,size):
            if split and tested>=budget:
                return None,[],tested,"split limit"
            tested+=int(bool(split))
            if not old.fits(chosen):
                continue
            by_target={b:a for a in chosen for b in neighbors[a]}
            z=[(a,b) for b,a in by_target.items()]
            if len(z)<need:
                z+=_flow(((a,b) for a,b in singleton if b not in by_target),old,chosen,need-len(z))
            if len(z)>=need:
                return False,z[:need],tested,"split + flow" if split else "flow"
    return True,[],tested,"split + flow" if split else "flow"


def includes(before,after,old,new,*,limit=4096):
    """Are all simultaneously retainable reference subsets retainable after?

    before and after map exactly the same logical position keys to tags.
    Missing correspondences must be reported separately by the caller.
    """
    if before.keys()!=after.keys() or not _integer(limit):
        raise ValueError("common logical positions and nonnegative search limit required")
    pools=defaultdict(dict)
    for k,a in before.items():
        b=after[k]
        old.where(a)
        g,s=new.where(b)
        for key in (("group",g,new.ways[g]),("slice",s,new.slots[s])):
            pools[key].setdefault((a,b),k)
    remaining=limit
    unresolved=None
    for key,edges in pools.items():
        if len(edges)<=key[2]:
            continue
        ok,cut,used,reason=_violation(edges,old,key[2],remaining)
        remaining-=used
        if ok is False:
            ids=tuple(edges[e] for e in cut)
            if not old.fits(before[k] for k in ids) or new.fits(after[k] for k in ids):
                raise ArithmeticError("invalid containment witness")
            return Inclusion(False,key,ids,limit-remaining,reason)
        if ok is None:
            unresolved=key
    if unresolved:
        return Inclusion(None,unresolved,(),limit-remaining,"split limit")
    return Inclusion(True,branches=limit-remaining,reason="all quotas checked")
