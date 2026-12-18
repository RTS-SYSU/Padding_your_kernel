"""Virtual translation windows on the existing scalar access expression.

Only the target's active reads enter this projection. Neither page size nor
lookup order is inferred from the GPU. Every conditional miss count is for
one explicit model, never an observed TLB or DRAM event.
"""
from bisect import bisect_left
from collections import Counter, defaultdict
from graphlib import TopologicalSorter

from .parametric import WarpOp, _integer
from .cache_events import _rect_runs, _template
from .cache_mapping import _settings


def _conditions(raw):
    cfg = dict(capacity=None, initial_hits=None, order="unknown",
               interference=None, external_windows=None)
    if not isinstance(raw, dict) or raw.keys()-cfg.keys()-{"window_bytes"}:
        raise ValueError("expected translation window and optional LRU conditions")
    cfg.update(raw)
    if not _integer(cfg.get("window_bytes"), 1):
        raise ValueError("window_bytes must be a positive integer")
    if cfg["order"] not in ("unknown", "warp"):
        raise ValueError("order must be unknown or warp")
    cap = cfg["capacity"]
    if cap is not None and not _integer(cap, 1):
        raise ValueError("capacity must count positive LRU entries")
    for key in ("initial_hits", "interference", "external_windows"):
        if cfg[key] is not None and (cap is None or not _integer(cfg[key])):
            raise ValueError(f"{key} needs capacity and a nonnegative integer")
    if cfg["interference"] is not None and cfg["order"] != "warp":
        raise ValueError("adjacent interference requires ordered warp lookups")
    return cfg


def _read_template(launch, m, cta, pitches, scale):
    """Reuse the layer-2 lane projection and exact run boundaries.

    In element-aligned windows the first byte suffices. Otherwise expand
    each scalar to its bytes so every straddled window is included.
    """
    phases = []
    for count, stride, ops in _template(launch, m, cta, pitches):
        loads = defaultdict(list)
        for w, k, kind, pair, shifts in ops:
            if kind != "ld":
                continue
            if scale != 1:
                pair = tuple(tuple(x*scale+j for x in side for j in range(scale))
                             for side in pair)
                shifts = tuple(tuple(x*scale for x in shift) for shift in shifts)
            loads[w].append((w, k, kind, pair, shifts))
        # Only intra-warp order matters. Independent splits avoid cutting
        # all other warps at every window boundary of one lane.
        phases.extend((count, stride, subset) for subset in loads.values())
    return phases


def _blocks(launch, m, pitches, base, window):
    bx, by = launch.block
    gx, gy = launch.grid
    x0, x1, y0, y1 = launch.domain
    scale = m.element_bytes if window % m.element_bytes else 1
    unit = m.element_bytes // scale
    templates = {}
    for cy in range(gy):
        y = cy*by
        for cx in range(gx):
            x = cx*bx
            key = (max(0,x0-x), min(bx,x1-x), max(0,y0-y), min(by,y1-y))
            if key[0] >= key[1] or key[2] >= key[3]:
                yield ()
                continue
            if key not in templates:
                templates[key] = _read_template(launch,m,(cx,cy),pitches,scale)
            yield _rect_runs(templates[key],x,y,base//unit,window//unit,False)


def _steps(steps, matrix, pitches, base, window):
    size = matrix.element_bytes
    for step in steps:
        loads = []
        for w, op in step:
            if (not _integer(w) or w >= 32 or not isinstance(op,WarpOp)
                    or op.matrix != matrix):
                raise ValueError("expected a warp and target instruction")
            if op.kind != "ld":
                continue
            coords = {x for x in op.coords if x is not None}
            if not coords:
                continue
            pair = []
            for pitch in pitches:
                pages = set()
                for r,c in coords:
                    start = base+size*(r*pitch+c)
                    pages.update(range(start//window,(start+size-1)//window+1))
                pair.append(pages)
            loads.append((w,None,"ld",pair))
        yield 1,1,loads


def _gaps(groups, private, size):
    """Count distinct windows strictly between groups, then add endpoints.

    One Fenwick tree tracks the last group index of every distinct window.
    Before group j, the union for (i,j) consists of last indices > i.
    For [i,j] also count indices equal to i and members of j last seen
    before i, then remove the repeated window itself.
    """
    previous = set()
    starts = 0
    for pages,weight in groups:
        common = pages & previous
        starts += len(pages)-len(common)
        if common:
            hi = len(previous)+len(pages)-len(common)-1
            own = len(common & private)
            if own:
                yield True,0,hi,True,weight*own
            if own < len(common):
                yield True,0,hi,False,weight*(len(common)-own)
        previous = pages
    # Every window occupies just one contiguous interval in this case.
    if starts == size:
        return

    tree = [0]*(len(groups)+1)
    last = {}

    def add(i, value):
        while i < len(tree):
            tree[i] += value
            i += i & -i

    def prefix(i):
        n = 0
        while i:
            n += tree[i]
            i -= i & -i
        return n

    for j,(pages,weight) in enumerate(groups,1):
        prev = None
        for v in pages:
            i = last.get(v,0)
            if i and i < j-1:
                if prev is None:
                    prev = sorted(last.get(q,0) for q in pages)
                inner = len(last)-prefix(i)
                outer = len(last)-prefix(i-1)+bisect_left(prev,i)-1
                yield False,inner,outer,v in private,weight
        for i,count in Counter(last.get(v,0) for v in pages).items():
            if i:
                add(i,-count)
        last.update(dict.fromkeys(pages,j))
        add(j,len(pages))


def _side(pitch, cfg):
    conditioned = cfg["capacity"] is not None
    return dict(pitch=pitch, P_I=0, P_W=0, P_B=0, P_K=0, gamma=0,
                cta_windows=[], cta_warp_windows=[], cta_touches=[], gap_histogram=None,
                cta_misses=[] if conditioned else None,
                misses=[0,0] if conditioned else None)


def _cta(side, cfg, reach, ordered, touches, union, histogram):
    """Each CTA gets its own domain. No warp-to-warp order is supplied."""
    owners = Counter(v for pages in reach.values() for v in pages)
    union.update(owners.keys())
    distinct, local = len(owners), sum(owners.values())
    side["P_I"] += touches
    side["P_W"] += local
    side["P_B"] += distinct
    side["gamma"] = max(side["gamma"], max(owners.values(),default=0))
    side["cta_windows"].append(distinct)
    side["cta_touches"].append(touches)
    side["cta_warp_windows"].append(local)

    cap = cfg["capacity"]
    other = cfg["external_windows"]
    adjacent = cfg["interference"]
    hits = forced = 0
    for w,groups in ordered.items():
        # All distinct pages reachable outside this warp, including shared
        # target pages. Counting the repeated page here is conservative.
        private = {v for v in reach[w] if owners[v]==1}
        extra = None if other is None else distinct-len(private)+other
        for near,lo,hi,exclusive,n in _gaps(groups,private,len(reach[w])):
            histogram[near,lo,hi,exclusive] += n
            if cap is None:
                continue
            # The adjacent interference cap says nothing about longer gaps.
            inserted = extra
            if near and adjacent is not None:
                inserted = adjacent if extra is None else min(extra,adjacent)
            if inserted is not None and hi+inserted < cap:
                hits += n
            elif lo >= cap and exclusive:
                # A shared page could have been refreshed by another warp.
                forced += n
    if cap is None:
        return
    inherited = cfg["initial_hits"]
    warm = cap if inherited is None else min(cap,inherited)
    low = max(0,distinct-warm)+forced
    high = touches-hits
    if other is not None and distinct+other <= cap:
        # Under full residency, this includes cross-warp hits in any order.
        high = distinct
    if not 0 <= low <= high <= touches:
        raise ValueError("inconsistent translation constraints")
    side["cta_misses"].append([low,high])
    side["misses"][0] += low
    side["misses"][1] += high


def _report(blocks, pitches, base, cfg):
    sides = [_side(p,cfg) for p in pitches]
    unions = (set(),set())
    histograms = (Counter(), Counter())
    in_order = cfg["order"] == "warp"
    for block in blocks:
        reach = (defaultdict(set),defaultdict(set))
        records = (defaultdict(list),defaultdict(list))
        touches = [0,0]
        for n,_,loads in block:
            pattern = (defaultdict(list),defaultdict(list))
            for w,_,_,pair in loads:
                for k,pages in enumerate(pair[:2]):
                    reach[k][w].update(pages)
                    touches[k] += n*len(pages)
                    if in_order:
                        pattern[k][w].append(pages)
            # A whole step may contain several different reads. Repeat
            # the *sequence*, not each instruction separately. From the
            # second copy on, all predecessors are within this or the
            # preceding copy. Skipping identical interior copies changes
            # neither the union nor adjacency at either boundary.
            for k,warps in enumerate(pattern):
                for w,groups in warps.items():
                    records[k][w].extend((pages,1) for pages in groups)
                    if n>1:
                        records[k][w].extend((pages,n-1) for pages in groups)
        for k,side in enumerate(sides):
            _cta(side,cfg,reach[k],records[k],touches[k],unions[k],histograms[k])
    for side,union,hist in zip(sides,unions,histograms):
        side["P_K"] = len(union)
        if in_order:
            if sum(hist.values()) != side["P_I"]-side["P_W"]:
                raise ValueError("warp first and repeated window counts disagree")
            side["gap_histogram"] = [
                dict(adjacent=near,minimum=lo,maximum=hi,private=private,count=n)
                for (near,lo,hi,private),n in sorted(hist.items())]
    result = dict(applicable=bool(sides[0]["P_I"]), base=base, conditions=cfg,
                  scope="target_reads", baseline=sides[0], candidate=sides[1])
    if not result["applicable"]:
        result["reason"] = "no_target_read"
    if cfg["capacity"] is not None:
        result["model"] = "conditional_cta_private_fully_associative_lru"
        result["assumptions"] = [
            "one_lookup_and_update_per_distinct_window_in_each_warp_read",
            "no_unmodeled_same_window_supply_prefetch_invalidation_or_inflight_merging",
            "one_translation_entry_per_window",
        ]
        x,y = (side["misses"] for side in sides)
        result["miss_delta"] = [y[0]-x[1],y[1]-x[0]]
    return result


def translation_report(launch, target, pad, *, conditions, base=None, baseline_pad=0):
    """Project one target's reads onto a specified virtual window size.

    window_bytes alone gives address facts. capacity enables a conditional
    fully associative LRU domain per physical CTA, initially arbitrary unless
    initial_hits bounds the number of first hits per CTA (zero means cold).
    order='warp' assumes the logical read groups are served and updated in
    order within each warp. Only then may interference bound the distinct
    other windows inserted between adjacent groups with the same window.
    external_windows bounds all distinct non-target windows per CTA. There
    is no default bound on either source of interference or on service order.
    """
    m = launch.matrices[target]
    base,pitches = _settings(m,pad,baseline_pad,base,None,None)
    cfg = _conditions(conditions)
    return _report(_blocks(launch,m,pitches,base,cfg["window_bytes"]),pitches,base,cfg)


def masked_translation(matrix, pad, blocks, *, conditions, base=None, baseline_pad=0):
    """As translation_report, with the physical blocks of masked_mapping.

    Each block supplies steps containing (warp index, target WarpOp) pairs.
    Inactive operations and writes generate no target read lookups.
    """
    base,pitches = _settings(matrix,pad,baseline_pad,base,None,None)
    cfg = _conditions(conditions)
    runs = (_steps(block,matrix,pitches,base,cfg["window_bytes"]) for block in blocks)
    return _report(runs,pitches,base,cfg)


def translation_predecessors(windows, before, *, capacity, initial_hits=None,
                             external_windows=None):
    """Inspect an explicit partial order of lookup/update events in one domain.

    windows[i] names the virtual window of event i. Each (i,j) in before
    certifies i before j. List all possible same-window updates, including
    those by other warps. Leave unordered windows of one instruction free.
    Suitable for small order witnesses. The launch path avoids all pairs
    using a last-occurrence tree when each warp supplies a chain of groups.
    """
    if not _integer(capacity,1) or any(
            n is not None and not _integer(n) for n in (initial_hits,external_windows)):
        raise ValueError("expected positive capacity and nonnegative bounds")
    pages = tuple(windows)
    if not all(_integer(v) for v in pages):
        raise ValueError("invalid virtual window id")
    indices = range(len(pages))
    predecessors = [set() for _ in pages]
    successors = [set() for _ in pages]
    same = defaultdict(set)
    for i,v in enumerate(pages):
        same[v].add(i)
    for i,j in before:
        if not (_integer(i) and i in indices and _integer(j) and j in indices):
            raise ValueError("invalid event index")
        predecessors[j].add(i)
    order = TopologicalSorter(dict(enumerate(predecessors)))
    for j in order.static_order():
        for i in tuple(predecessors[j]):
            predecessors[j].update(predecessors[i])
        for i in predecessors[j]:
            successors[i].add(j)
    events = []
    universe = set(indices)
    for g,v in enumerate(pages):
        first = not predecessors[g].intersection(same[v])
        candidates = []
        all_hit = not first
        all_miss = not first or initial_hits == 0
        for f in sorted(same[v]-successors[g]-{g}):
            required = successors[f] & predecessors[g]
            if required.intersection(same[v]):
                continue
            possible = universe-predecessors[f]-successors[g]
            lo = len({pages[i] for i in required})
            hi = len({pages[i] for i in possible}-{v})
            candidates.append(dict(event=f,minimum=lo,maximum=hi))
            all_miss &= lo >= capacity
            all_hit &= external_windows is not None and hi+external_windows < capacity
        status = "miss" if all_miss else "hit" if all_hit else "unknown"
        events.append(dict(window=v,may_be_first=first,predecessors=candidates,status=status))
    return events
