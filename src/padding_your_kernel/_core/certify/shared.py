"""Exact distinct-label peaks for shared and warp-private read streams.

The common part of a choice must be identical in every warp and disjoint
between choices. Private labels must be disjoint across warps and from
the common part. An alternative is a column, a phase or any finite key.
"""
from dataclasses import dataclass
from ..parametric import _integer


def _matching(gain):
    """Rectangular assignment, with one zero-gain idle column per row.

    Successive minimum reduced cost augmentations (Hungarian algorithm).
    Returns a genuine matching, including dummy choices, for verification.
    """
    n,m=len(gain),len(gain[0])
    r=m+n
    u,v=[0]*(n+1),[0]*(r+1)
    matched,prev=[0]*(r+1),[0]*(r+1)
    for row in range(1,n+1):
        matched[0]=row
        seen=[False]*(r+1)
        distance=[float("inf")]*(r+1)
        j=0
        while matched[j]:
            seen[j]=True
            i=matched[j]
            target=0
            delta=float("inf")
            for k in range(1,r+1):
                if seen[k]:
                    continue
                cost= -gain[i-1][k-1] if k<=m else 0
                slack=cost-u[i]-v[k]
                if slack<distance[k]:
                    distance[k]=slack
                    prev[k]=j
                if distance[k]<delta:
                    delta,target=distance[k],k
            for k in range(r+1):
                if seen[k]:
                    u[matched[k]]+=delta
                    v[k]-=delta
                else:
                    distance[k]-=delta
            j=target
        while j:
            k=prev[j]
            matched[j]=matched[k]
            j=k
    assignment=[None]*n
    for j in range(1,m+1):
        if matched[j]:
            assignment[matched[j]-1]=j-1
    return assignment


@dataclass(frozen=True)
class Peak:
    exact: int
    naive: int
    choices: tuple


def bonus(common,private):
    """Maximise sum of one bonus per occupied column + one local value per warp."""
    n,m=len(private),len(common)
    if (not n or not m or any(len(v)!=m for v in private)
            or any(not _integer(i) for i in common)
            or any(not _integer(i) for v in private for i in v)):
        raise ValueError("expected nonempty integer common and private capacities")
    best=[max(row) for row in private]
    gain=[[x+y-b for x,y in zip(common,row)] for row,b in zip(private,best)]
    assignment=_matching(gain)
    value=sum(best)+sum(gain[w][j] for w,j in enumerate(assignment) if j is not None)
    choices=tuple(j if j is not None else row.index(b)
                  for j,row,b in zip(assignment,private,best))
    reached=sum(common[t] for t in set(choices))+sum(row[j] for row,j in zip(private,choices))
    naive=sum(max(row)+b for row,b in zip(gain,best))
    if not value==reached<=naive:
        raise ArithmeticError("invalid matching witness")
    return Peak(value,naive,choices)


def shared_peak(families):
    """Check the actual distinct labels before using an assignment.

    families[warp][choice] must be a set or frozenset. For nonfactorable
    families use positions.cover on the original sets.
    """
    n=len(families)
    if not n or not families[0] or any(len(f)!=len(families[0]) for f in families):
        raise ValueError("nonrectangular alternatives")
    shared=[frozenset.intersection(*map(frozenset,g)) for g in zip(*families)] if n>1 else [
        frozenset() for _ in families[0]]
    union=frozenset().union(*shared)
    if sum(map(len,shared))!=len(union):
        raise ValueError("common labels repeat across alternatives")
    local=[]
    used=set(union)
    for f in families:
        extra=[frozenset(v)-c for v,c in zip(f,shared)]
        labels=frozenset().union(*extra)
        if not labels.isdisjoint(used):
            raise ValueError("unsupported private overlap")
        used.update(labels)
        local.append(list(map(len,extra)))
    answer=bonus(list(map(len,shared)),local)
    if len(frozenset().union(*(v[j] for v,j in zip(families,answer.choices))))!=answer.exact:
        raise ArithmeticError("label witness differs")
    return answer
