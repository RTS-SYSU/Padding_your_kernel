"""From mandatory use positions to CTA address-union witnesses."""
from collections import Counter
from dataclasses import dataclass
from heapq import heappop,heappush

from .windows import thresholds
from ..parametric import _integer


def maximal(order, handover=True, *, active=None, late=True):
    """Maximal canonical windows as positions in dynamic target issue order.

    A suppressed read is not a possible intermediate target. Edges through
    non-target instructions remain encoded by absolute use positions.
    """
    kept = tuple(range(len(order.issue))) if active is None else tuple(active)
    if any(not _integer(i) or i>=len(order.issue) for i in kept) or any(
            i>=j for i,j in zip(kept,kept[1:])):
        raise ValueError("active positions must be a strictly increasing subset")
    end = order.deadlines(late)
    issue = [order.issue[i] for i in kept]
    stop = thresholds(issue,[end[i] for i in kept],handover)
    live,heap = {},[]
    for j,k in enumerate(kept):
        while heap and heap[0][0]<=issue[j]:
            _,x = heappop(heap)
            del live[x]
        live[k] = None
        heappush(heap,(stop[j],k))
        # The next issue strictly enlarges this window unless somebody expires.
        if j+1==len(kept) or heap[0][0]<=issue[j+1]:
            yield tuple(live)


@dataclass(frozen=True)
class Bound:
    """Achieved lower and certified upper in *distinct labels*, with witness."""
    lower: int
    upper: int
    choices: tuple
    method: str

    @property
    def exact(self):
        return self.lower==self.upper


def cover(families, *, limit=100000):
    """Merge independent warps exactly, with a safe limit on DP transitions.

    Each family maps a set of physical IDs to one witness. A missing family
    would be ambiguous. Supply {frozenset(): None} for an idle warp.
    """
    families=tuple(families)
    if not _integer(limit):
        raise ValueError("nonnegative DP budget required")
    if any(not v for v in families):
        raise ValueError("each warp must have at least one option")
    supports = [frozenset().union(*v.keys()) for v in families]
    remaining = Counter(x for support in supports for x in support)
    upper = min(len(remaining),sum(max(map(len,v)) for v in families))
    seen = set()
    greedy = []
    for v in families:
        choice = max(v,key=lambda z:len(z-seen))
        greedy.append(v[choice])
        seen.update(choice)
    if len(seen)==upper:
        return Bound(upper,upper,tuple(greedy),"union bound attained")
    # Retain only labels that can reappear. For each boundary keep the
    # best count of forgotten labels and an explicit attaining choice.
    states = {frozenset():(0,())}
    for v,support in zip(families,supports):
        limit -= len(states)*len(v)
        if limit<0:
            return Bound(len(seen),upper,tuple(greedy),"bounded union")
        for x in support:
            remaining[x]-=1
            if not remaining[x]:
                del remaining[x]
        future = remaining.keys()
        new = {}
        for old,(n,path) in states.items():
            for labels,witness in v.items():
                z = old|labels
                keep = frozenset(z & future)
                value = n+len(z)-len(keep)
                if keep not in new or value>new[keep][0]:
                    new[keep] = value,path+(witness,)
        states = new
    value,path = states[frozenset()]
    return Bound(value,value,path,"exact union DP")


def merge(orders, labels, handover=True, *, late=True, limit=100000):
    """One arbitrary masked CTA. Each LD carries its actual labels for this layout.

    orders[w] is its ReadOrder, labels[w][k] are labels of logical target read k.
    With missing mandatory uses, late=True/False supplies the two extremal orders.
    """
    if len(orders)!=len(labels):
        raise ValueError("need one order per warp")
    families = []
    for order,rows in zip(orders,labels):
        if len(rows)!=len(order.ordinal):
            raise ValueError("need one label set per projected target read")
        active = [i for i,k in enumerate(order.ordinal) if rows[k]]
        family = {}
        for win in maximal(order,handover,active=active,late=late):
            z = frozenset().union(*(rows[order.ordinal[i]] for i in win))
            family.setdefault(z,win)
        families.append(family or {frozenset():None})
    return cover(families,limit=limit)
