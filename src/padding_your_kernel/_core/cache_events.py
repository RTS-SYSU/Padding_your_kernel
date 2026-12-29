"""Two sources for the same per-CTA stream of coalesced target requests.

Each run is (repetitions, memory-ordinal stride, instructions). An instruction
is (warp, first memory ordinal, kind, sectors with paired lane groups).
Runs never cross a phase. They do not assert issue or service order.
"""
from collections import Counter
from itertools import product

from .parametric import WarpOp, _integer


def memory_order(slots,n,stores):
    """Bind each memory ordinal to one actual issue and first use."""
    order = {}
    for index,(ordinal,end,complete) in enumerate(slots):
        if ordinal is None:
            if end is not None or complete is not None:
                raise ValueError("deadline without a memory instruction")
            continue
        if not _integer(ordinal) or ordinal in order:
            raise ValueError("invalid memory ordinal")
        if end is not None and (not _integer(end,index+1) or end>=len(slots)):
            raise ValueError("invalid first use")
        if complete is not None and (ordinal not in stores or not _integer(complete,index+1)
                                     or complete>=len(slots)):
            raise ValueError("invalid store completion")
        order[ordinal] = index,end
    if set(order)!=set(range(n)):
        raise ValueError("path must cover the complete modeled stream")
    return order


def _sectors(a, b, match):
    """An exact match needs the same lane set, not just equal group sizes.

    Each entry corresponds to a distinct logical coordinate. Lanes sharing
    that coordinate always move together. In the two-way incidence graph
    a sector pair represents identical lanes iff both degrees equal one.
    """
    if not match:
        return set(a),set(b),None
    pairs = set(zip(a,b,strict=True))
    old = Counter(x for x,_ in pairs)
    new = Counter(y for _,y in pairs)
    if len(old) != len(pairs) or len(new) != len(pairs):
        pairs = {(x,y) for x,y in pairs if old[x] == new[y] == 1}
    return set(old),set(new),pairs


def _serial(order, reads):
    """Only a reduction criterion. An overlap still permits individual cuts."""
    if not order:
        return False
    previous, seen = None, False
    for ordinal in reads:
        i, need = order[ordinal]
        if seen and (previous is None or previous > i):
            return False
        previous, seen = need, True
    return seen


def _axis(lo, hi, width, varies):
    """Merge interior blocks only on axes absent from every target index."""
    first, last = lo//width, (hi-1)//width
    if varies or first == last:
        for b in range(first, last+1):
            yield b, 1
    else:
        yield first, 1
        if last > first+1:
            yield first+1, last-first-1
        yield last, 1


def _template(launch, m, cta, pitches):
    """Keep all actual warp membership. Translate templates before mapping."""
    bx, by = launch.block
    ox, oy = cta[0]*bx, cta[1]*by
    warps = []
    for w in range(launch.warps):
        lanes = [(xy[0]-ox, xy[1]-oy) for xy in launch.lanes(cta,w) if xy is not None]
        if lanes:
            warps.append((w,lanes))
    phases = []
    for phase in launch.phases:
        ops = []
        for k, op in enumerate(phase.ops):
            if op.matrix != m:
                continue
            def shift(axis):
                dr,dc = op.shift(axis)
                return tuple(dr*p+dc for p in pitches)
            offsets = shift("x"),shift("y"),shift("t")
            for w, lanes in warps:
                points = {op.point(x,y,0) for x,y in lanes}
                starts = tuple(tuple(r*p+c for r,c in points) for p in pitches)
                ops.append((w,k,op.kind,starts,offsets))
        phases.append((phase.count,len(phase.ops),ops))
    return phases


def _lengths(count, q, streams):
    """Stop a run as soon as any lane of either layout changes sector.

    The test repeats modulo q steps. This period only finds boundaries.
    Neither the sector IDs nor the XOR group IDs are reused across a shift.
    """
    if count == 1:
        yield 0, 1
        return
    changing = set()
    for _,_,_,pair in streams:
        for starts, step in pair:
            if step >= q:
                for t in range(count):
                    yield t, 1
                return
            if step:
                changing.update((z % q,step) for z in starts)
    if not changing:
        yield 0, count
        return
    jumps = {}
    t = 0
    while t < count:
        if t % q not in jumps:
            jumps[t % q] = min(1 + (q-1-(r+t*s)%q)//s for r,s in changing)
        n = min(count-t, jumps[t % q])
        yield t,n
        t += n


def _rect_runs(phases, x, y, origin, q, match):
    ordinal = 0
    for count,stride,ops in phases:
        streams = []
        for w,k,kind,starts,(dx,dy,dt) in ops:
            pair = []
            for j,offsets in enumerate(starts):
                add = origin + x*dx[j] + y*dy[j]
                pair.append((tuple(add+v for v in offsets), dt[j]))
            streams.append((w,k,kind,pair))
        for t,n in _lengths(count, q, streams):
            out = []
            for w,k,kind,pair in streams:
                (a,sa),(b,sb) = pair
                sectors = _sectors(((z+t*sa)//q for z in a), ((z+t*sb)//q for z in b),
                                   match and kind=="ld")
                out.append((w,ordinal+t*stride+k,kind,sectors))
            yield n,stride,out
        ordinal += count*stride


def rectangular_blocks(launch, target, pitches, base, slots, *, correspond=False):
    """Generate one complete block at a time, without constructing a grid trace."""
    m = launch.matrices[target]
    order, serial = None, False
    if slots is not None:
        n = 0
        stores, reads = set(), []
        for phase in launch.phases:
            for t in range(phase.count):
                for op in phase.ops:
                    if op.kind == "st":
                        stores.add(n)
                    elif op.matrix == m:
                        reads.append(n)
                    n += 1
        order = memory_order(slots,n,stores)
        serial = _serial(order,reads)
    ops = [op for phase in launch.phases for op in phase.ops if op.matrix == m]
    x0,x1,y0,y1 = launch.domain
    bx,by = launch.block
    xs = _axis(x0,x1,bx,any(any(op.shift("x")) for op in ops))
    ys = _axis(y0,y1,by,any(any(op.shift("y")) for op in ops))
    templates = {}
    for (cy,ny),(cx,nx) in product(ys,xs):
        x,y = cx*bx,cy*by
        clip = (max(0,x0-x),min(bx,x1-x),max(0,y0-y),min(by,y1-y))
        if clip not in templates:
            templates[clip] = _template(launch,m,(cx,cy),pitches)
        runs = _rect_runs(templates[clip],x,y,base//m.element_bytes,m.words_per_unit(32),
                          correspond or order is not None)
        yield cy*launch.grid[0]+cx, nx*ny, runs, (order,serial)


def masked_blocks(matrix, blocks, pitches, base, paths, *, correspond=False):
    """Explicit physical blocks, each an iterable of ordered logical steps.

    The ordinal of an active target operation is local to its warp. Fully
    predicated-off instructions do not take an ordinal. A supplied slot
    list retains any issued non-target instructions as placeholders.
    """
    if paths is None:
        paths = {}
    if not isinstance(paths,dict) or any(
        not isinstance(key,tuple) or len(key)!=2 or not _integer(key[0])
        or not _integer(key[1]) or key[1]>=32 for key in paths):
        raise ValueError("expected paths keyed by (physical block index, warp)")
    pending = set(paths)
    origin = base//matrix.element_bytes
    q = matrix.words_per_unit(32)
    for b,block in enumerate(blocks):
        runs, kinds = [], {}
        for step in block:
            out = []
            for w,op in step:
                if (not _integer(w) or w >= 32 or not isinstance(op,WarpOp)
                        or op.matrix != matrix):
                    raise ValueError("expected a warp and target instruction")
                coords = {pos for pos in op.coords if pos is not None}
                if not coords:
                    continue
                stream = kinds.setdefault(w,[])
                pair = _sectors(((origin+r*pitches[0]+c)//q for r,c in coords),
                                ((origin+r*pitches[1]+c)//q for r,c in coords),
                                (correspond or (b,w) in paths) and op.kind=="ld")
                out.append((w,len(stream),op.kind,pair))
                stream.append(op.kind)
            runs.append((1,1,out))
        orders = {}
        for w,stream in kinds.items():
            if (b,w) not in paths:
                continue
            stores = {k for k,kind in enumerate(stream) if kind=="st"}
            order = memory_order(paths[b,w],len(stream),stores)
            serial = _serial(order, (k for k in range(len(stream)) if k not in stores))
            orders[w] = order,serial
            pending.remove((b,w))
        yield b,1,runs,orders
    if pending:
        raise ValueError("path for an absent physical block or inactive warp")
