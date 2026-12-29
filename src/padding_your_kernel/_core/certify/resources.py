"""Per-event positions and conditional retention using actual address IDs."""
from collections import Counter
from dataclasses import dataclass

from .placement import Quotas,includes
from .windows import placement
from ..parametric import DEFAULT_UNITS,_integer


def _peak(values):
    return max(Counter(values).values(),default=0)


@dataclass(frozen=True)
class Resources:
    """Calibrated or hypothetical single-domain grouping of tags.

    route(line ID) returns (validity domain, local group). owner(g) returns
    the tag slice. Supply a separate Resources instance per hardware model.
    Quotas are line units. The code never assigns a throughput to a slot.
    """
    route: object
    owner: object
    ways: int
    slots: tuple
    units: object = DEFAULT_UNITS

    def __post_init__(self):
        if (not _integer(self.ways,1) or not self.slots or not all(_integer(s) for s in self.slots)
                or not callable(self.route) or not callable(self.owner)):
            raise ValueError("invalid hardware assumptions")

    @property
    def width(self):
        return self.units.line_bytes//self.units.sector_bytes

    def quotas(self,tags):
        groups,owners,domains={},{},set()
        for tag in set(tags):
            if not _integer(tag):
                raise ValueError("nonnegative IDs required")
            domain,g = self.route(tag)
            domains.add(domain)
            groups[tag]=g
            s=self.owner(g)
            if not _integer(s) or s>=len(self.slots):
                raise ValueError("route without corresponding slice")
            owners[g]=s
        if len(domains)>1:
            raise ValueError("resource labels cannot be compared across calibration domains")
        return Quotas(groups,owners,{g:self.ways for g in owners},dict(enumerate(self.slots)))

    def describe(self,sectors):
        ids=frozenset(sectors)
        tags={s//self.width for s in ids}
        q=self.quotas(tags)
        groups=Counter(q.group.values())
        by_slice=Counter()
        admitted=Counter()
        for g,n in groups.items():
            by_slice[q.owner[g]]+=n
            admitted[q.owner[g]]+=min(n,self.ways)
        ways=sum(admitted.values())
        joint=sum(min(v,self.slots[k]) for k,v in admitted.items())
        kept,partial=placement(ids,self.width,q.group.get,q.owner.get,q.ways,q.slots)
        return dict(sectors=len(ids),lines=len(tags),
                    max_slot=_peak(s%self.width for s in ids),
                    max_group=max(groups.values(),default=0),
                    max_slice=max(by_slice.values(),default=0),
                    group_deficit=len(tags)-ways,joint_deficit=len(tags)-joint,
                    unplaced_sectors_full_lines=len(ids)-kept,
                    unplaced_sectors_partial=len(ids)-partial)

    def gap(self,old_first,old_next,new_first,new_next,*,limit=4096):
        """Use explicit logical position IDs that survive to the next read.

        Inputs map the same proposed logical joins to sector IDs before
        and after a cut, in both layouts. The two endpoints may have
        different lane IDs. Only surviving joins can be compared for
        placement. This does not infer completion, reuse, or hits from Q.
        """
        if not all(d.keys()==old_first.keys() for d in (old_next,new_first,new_next)):
            raise ValueError("a common logical domain is required")
        before={k for k,v in old_first.items() if v==old_next[k]}
        after={k for k,v in new_first.items() if v==new_next[k]}
        common=before & after
        old={k:s//self.width for k,s in old_first.items() if k in common}
        new={k:s//self.width for k,s in new_first.items() if k in common}
        u,v=self.quotas(old.values()),self.quotas(new.values())
        return dict(common=len(common),lost=len(before-after),gained=len(after-before),
                    old=self.describe(old_first[k] for k in before),
                    new=self.describe(new_first[k] for k in after),
                    forward=includes(old,new,u,v,limit=limit),
                    reverse=includes(new,old,v,u,limit=limit))
