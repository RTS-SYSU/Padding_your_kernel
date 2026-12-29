"""In-order warp issue bounds. No device service times, hardware queue or profiles.

A cut k is after instructions [0,k) and before k. All positions are dynamic
instruction indices, not PCs. The first required issue is inclusive at a cut.
"""
from dataclasses import dataclass
from typing import NamedTuple

from .parametric import DEFAULT_UNITS, Requests, WarpOp, _integer


@dataclass(frozen=True)
class Issue:
    op: WarpOp | None = None
    # First issue requiring LD data or requiring ST to have read its source.
    need: int | None = None
    # First issue requiring ST completion at the chosen service boundary.
    complete: int | None = None


class Cut(NamedTuple):
    index: int
    marks: Requests            # LD result and ST source, in instructions
    sectors: Requests          # original sector counts for those instructions
    writes: int                # ST completion, in instructions
    write_sectors: int
    no_returns: tuple          # indexed by number of unresolved LDs
    no_admission: tuple        # also disallow issuing new memory instructions
    deadlines: tuple           # (distance, sectors) for each possibly live LD


def cuts(trace, pads, *, sector_bytes=DEFAULT_UNITS.sector_bytes):
    """Yield bounds in one forward sweep after a backward deadline pass.

    The caller supplies one valid predicated path per warp. Omit inactive
    memory accesses (keep an Issue() placeholder if an instruction issues).
    Map Matrix objects to padding. Unknown demands stay live to the end.
    """
    size = len(trace)
    next_read = [size]*(size+1)
    next_memory = [size]*(size+1)
    for i in reversed(range(size)):
        inst = trace[i]
        if not isinstance(inst, Issue):
            raise ValueError("expected Issue")
        op = inst.op
        for end in (inst.need,inst.complete):
            if end is not None and (not _integer(end,i+1) or end >= size or op is None):
                raise ValueError("deadline must be a later instruction in this trace")
        if inst.complete is not None and op.kind != "st":
            raise ValueError("completion applies only to stores")
        next_read[i], next_memory[i] = next_read[i+1], next_memory[i+1]
        if op is not None:
            next_memory[i] = i
            if op.kind == "ld" and inst.need is not None:
                next_read[i] = min(next_read[i],inst.need)

    live = {}
    releases = {}
    sources = source_sectors = stores = store_sectors = 0
    for k in range(size+1):
        # To issue k all demands at k must be met. At this cut they need
        # not be met yet. Keeping q loads with the latest deadlines maximizes
        # progress when no more data return, including for newly issued LDs.
        due = sorted(live.values(), reverse=True)
        work = [next_read[k]-k]
        work.extend(min(end,next_read[k])-k for end,_ in due)
        yield Cut(k,Requests(len(due),sources),Requests(sum(q for _,q in due),source_sectors),
                  stores,store_sectors,tuple(work),
                  tuple(min(x,next_memory[k]-k) for x in work),
                  tuple((end-k,q) for end,q in due))
        if k==size:
            break
        for kind,i,q in releases.pop(k,()):
            if kind=="ld":
                del live[i]
            elif kind=="source":
                sources -= 1
                source_sectors -= q
            else:
                stores -= 1
                store_sectors -= q
        inst = trace[k]
        op = inst.op
        if op is None:
            continue
        if op.matrix not in pads:
            raise ValueError("missing layout")
        q = len(op.touched(pads[op.matrix], sector_bytes))
        if not q:
            raise ValueError("omit inactive access")
        end = inst.need if inst.need is not None else size
        if op.kind=="ld":
            live[k] = (end,q)
            releases.setdefault(end,[]).append(("ld",k,q))
        else:
            # Completion implies source capture. The converse does not hold.
            done = inst.complete if inst.complete is not None else size
            sources += 1
            source_sectors += q
            stores += 1
            store_sectors += q
            releases.setdefault(min(end,done),[]).append(("source",k,q))
            releases.setdefault(done,[]).append(("store",k,q))
