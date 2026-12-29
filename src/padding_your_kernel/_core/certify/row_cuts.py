"""Optional array reduction of layer-2 cuts. No kernel or device names.

Rows use disjoint tags across warps. A second geometry has a shared
panel: assignment, not addition of the individual maxima, is required.
"""
from collections import Counter
from dataclasses import asdict

import numpy as np

from .competition import implication, positions, summary
from .joint import clipped_peak, verify
from .shared import bonus


def histogram(values, n, active=None):
    """Last-axis counts with the row identity intact."""
    flat = values.reshape(-1, values.shape[-1])
    index = np.arange(len(flat), dtype=np.int64)[:,None] * n + flat
    if active is not None:
        index = index[active.reshape(flat.shape)]
    return np.bincount(index.ravel(), minlength=len(flat)*n).reshape(*values.shape[:-1], n)


def _gaps(cols, aligned, q, u):
    # Aligned rows agree on both endpoints and within-line slot at every
    # column. One pair per line suffices even for independent slot maxima.
    counts, sample = Counter(), {}
    for i, (a,b) in enumerate(zip(cols,cols[1:])):
        if aligned and a//u != b//u:
            continue
        key = a//q if aligned else i
        counts[key] += 1
        sample.setdefault(key, (a,b))
    return [(*sample[k], n) for k,n in counts.items()]


class Routing:
    def __init__(self, mapping, hw, matrix, base):
        self.hw, self.mapping = hw, mapping
        self.owner = np.array([mapping.slice_id(g) for g in range(mapping.groups)])
        self.slices = len(hw.slots)
        self.q = matrix.words_per_unit(mapping.line_bytes)
        self.u = matrix.words_per_unit(32)
        self.base = base // matrix.element_bytes

    def codes(self, tags):
        m = self.mapping
        if m.window_bytes:
            tags = tags % (m.window_bytes // m.line_bytes)
        g = tags % m.groups
        if m.xor_masks:
            high = tags // m.groups
            for i,mask in enumerate(m.xor_masks):
                g ^= ((high >> i) & 1) * mask
        return g

    def project(self, rows, pitch, cols):
        a,b = (np.asarray(x, dtype=np.int64)[None,:,None] for x in list(zip(*cols))[:2])
        address = self.base + np.maximum(rows[:,None,:],0) * pitch + a
        active = (rows[:,None,:] >= 0) & (address//self.u == (address+b-a)//self.u)
        tags = address // self.q
        return tags, self.codes(tags), (address//self.u) % self.hw.width, active

    def pressure(self, dest, groups, slots, mask, weight):
        by_group = histogram(groups, self.mapping.groups, mask)
        by_slice = histogram(self.owner[groups], self.slices, mask)
        by_slot = histogram(slots, self.hw.width, mask)
        total = by_slice.sum(axis=-1)
        excess = np.maximum(by_group - self.hw.ways, 0)
        deficit = excess.sum(axis=-1)
        assigned = by_slice - excess @ np.eye(self.slices, dtype=np.int64)[self.owner]
        joint = total - np.minimum(assigned, self.hw.slots).sum(axis=-1)
        for key, value in (("nonempty_cuts", total>0), ("reuse_sectors",total),
                           ("group_unplaced",deficit), ("group_overfull_cuts",deficit>0),
                           ("joint_unplaced",joint), ("joint_cuts",joint>0)):
            dest[key] += int((value * weight).sum())
        for key, value in (("max_group",by_group), ("max_slice",by_slice),
                           ("max_slot",by_slot), ("after_ways",assigned), ("peak_tags",total)):
            dest[key] = max(dest[key], int(value.max()))
        return joint > 0

    def independent(self, state, groups, slots, active, columns, first):
        lanes = min(groups.shape[-1], 32)
        shape = (*groups.shape[:-1], groups.shape[-1]//lanes, lanes)
        valid = active.reshape(shape)
        for k,ids,n in (("group",groups,self.mapping.groups),
                        ("slice",self.owner[groups],self.slices), ("slot",slots,self.hw.width)):
            count = histogram(ids.reshape(shape),n,valid)
            summed = count.max(axis=1).sum(axis=1)
            best = int(summed.max())
            if best > state.get(k, {}).get("peak", 0):
                i,g = map(int, np.unravel_index(summed.argmax(), summed.shape))
                ids = count[i,:,:,g].argmax(axis=0)
                state[k] = dict(peak=best, block=[first+i,0], resource=g,
                                columns=[columns[j][:2] for j in ids])

    def _local(self, block, rows, pitch, cols, mapping):
        warp = min(32, block)
        for x in range((rows+block-1)//block):
            index = x*block + np.arange(block)[None,:]
            _, groups, _, mask = self.project(np.where(index<rows,index,-1), pitch, cols)
            shape = (len(cols), block//warp, warp)
            hist = histogram(groups.reshape(shape), mapping.groups, mask.reshape(shape)).transpose(1,0,2)
            for h in range(self.slices):
                v = hist[:,:,self.owner == h]
                if v.shape[2]:
                    yield x,h,v

    def clipped(self, launch, m, pitch, cols, low, high):
        """Clip once by group, then test the slice quota. Never add two deficits."""
        upper = low
        proof = None
        if low < high:
            gaps = _gaps(cols, pitch%self.q == 0, self.q, self.u)
            for x,h,counts in self._local(launch.block[0], m.rows, pitch, gaps, self.mapping):
                if int(counts.sum(axis=2).max(axis=1).sum()) <= low:
                    continue
                ways = [self.hw.ways]*counts.shape[2]
                cert = clipped_peak(counts, ways)
                if not verify(counts.tolist(), ways, cert):
                    raise ArithmeticError("invalid clipped-pressure witness")
                upper = max(upper, cert.upper)
                if cert.lower > low:
                    low = cert.lower
                    proof = dict(block=[x,0], resource=h, peak=low,
                                 columns=[gaps[j][:2] for j in cert.choices],
                                 prices=list(cert.prices), scale=cert.scale, residual=cert.residual)
                if low == high:
                    break
        return low, min(high, upper), proof


def _peaks(shared, private, overlap, classes, gaps):
    """Use two upper bounds before solving the distinct-label assignment."""
    gy,n,m = private.shape
    counts = histogram(shared,classes)
    any_y = histogram(private,classes) > 0
    rows = np.arange(m)
    best = naive = -1
    proof = None
    for bx,x in enumerate(counts):
        mask = ~overlap[bx]
        upper = np.sort(x,axis=0)[-n:].sum(axis=0)[None,:] + any_y.sum(axis=1)*mask[:,None]
        high = x.max(axis=0)
        gain = histogram(private, classes, x[rows, private] == high[private]) > 0
        loose = n*high[None,:] + gain.sum(axis=1)*mask[:,None]
        naive = max(naive,int(loose.max()))
        upper = np.minimum(upper,loose)
        while int(upper.max()) > best:
            by,g = map(int,np.unravel_index(upper.argmax(),upper.shape))
            local = ((private[by] == g) & mask[by]).astype(int)
            cert = bonus(x[:,g].tolist(),local.tolist())
            if cert.naive != int(loose[by,g]) or cert.exact > int(upper[by,g]):
                raise ArithmeticError("invalid assignment bound")
            if cert.exact > best:
                best = cert.exact
                proof = dict(peak=best,block=[bx,by],resource=g,
                             columns=[gaps[j][:2] for j in cert.choices])
            upper[by,g] = -1
    return dict(proof, sum_of_maxima=naive)


def _shared(route, launch, m, pitch, gaps):
    """Every warp reads the same x panel and one private or overlapping y row."""
    bx,by = launch.block
    gx,gy = launch.grid
    q = route.q
    # An aligned stride can contain a partial logical line. Only include
    # lines with a real adjacent pair in the same sector, including tails.
    offsets = np.asarray([a//q for a,_,_ in gaps], dtype=np.int64)
    lines = route.base//q + np.arange(m.rows)[:,None]*(pitch//q) + offsets
    groups = route.codes(lines)
    overlap = np.arange(gx)[:,None] == (np.arange(gy)*by//bx)[None,:]
    out = {}
    for key,ids,n in (("group",groups,route.mapping.groups),
                      ("slice",route.owner[groups],route.slices)):
        public = ids.reshape(gx,bx,-1).transpose(0,2,1)
        private = ids.reshape(gy,by,-1)
        out[key] = _peaks(public,private,overlap,n,gaps)
    outside = int(not overlap.all())
    full = bonus([bx]*len(gaps),[[outside]*len(gaps) for _ in range(by)])
    i,j = map(int,np.argwhere(~overlap)[0]) if outside else (0,0)
    out["slot"] = dict(block=[i,j],resource=0,peak=full.exact,sum_of_maxima=full.naive,
                       columns=[gaps[t][:2] for t in full.choices])
    return out


def _replay(route, launch, kind, pitches, side, key, w, outcomes):
    """Read actual endpoints again. Never sum multiple claims on one tag."""
    old, new = ({},{}), ({},{})
    for warp, (a,b) in enumerate(w["columns"]):
        xy = [v for v in launch.lanes(tuple(w["block"]), warp) if v is not None]
        rows = {x for x,_ in xy}
        if kind == "shared":
            rows.update(y for _,y in xy)
        for row in sorted(rows):
            position = warp,row,a,b
            for pitch, (first,last) in zip(pitches,(old,new)):
                addr = route.base + row*pitch
                first[position] = (addr+a)//route.u
                last[position] = (addr+b)//route.u
    hw = route.hw
    check = hw.gap(*old,*new)
    start, end = (old,new)[side]
    sectors = {s for k,s in start.items() if end[k] == s}
    groups = Counter(hw.route(t)[1] for t in {z//hw.width for z in sectors})
    slots = Counter(s%hw.width for s in sectors)
    slices, clipped = Counter(), Counter()
    for g,n in groups.items():
        slices[hw.owner(g)] += n
        clipped[hw.owner(g)] += min(n,hw.ways)
    values = dict(group=groups, slot=slots, slice=slices, after_ways=clipped)[key]
    if values[w["resource"]] != w["peak"] or max(values.values(), default=0) != w["peak"]:
        raise ArithmeticError("resource witness disagrees with distinct physical addresses")
    for direction in outcomes:
        claim = check[direction]
        if claim.holds is False and outcomes[direction]["holds"] is not False:
            outcomes[direction] = dict(asdict(claim), at=dict(block=w["block"],
                                       columns=w["columns"], metric=key, side=side))
    return max(clipped.values(), default=0)


def _rows(launch, m, kind):
    bx,by = launch.block
    gx,gy = launch.grid
    if kind == "rows":
        ids = np.arange(((m.rows+bx-1)//bx)*bx).reshape(-1,bx)
        return np.where(ids < m.rows, ids, -1)
    ids = np.arange(gx*gy)
    x = (ids%gx)[:,None]*bx + np.arange(bx)
    y = (ids//gx)[:,None]*by + np.arange(by)
    same = (x[:,0,None] <= y) & (y <= x[:,-1,None])
    return np.column_stack((x, np.where(same, -1, y)))


def analyse(launch, m, pitches, base, mapping, hw, kind, columns):
    """Return None outside the reduction domain. Caller uses explicit coordinates."""
    # Limit the dense histograms before materializing owner and slice arrays.
    width = max(mapping.groups, len(hw.slots), hw.width)
    if width > 2048:
        return None
    route = Routing(mapping, hw, m, base)
    q,u = route.q,route.u
    bx,by = launch.block
    gx,gy = launch.grid
    aligned = all(p%q == 0 for p in pitches)
    if (m.width < q or base%mapping.line_bytes or
            max(hw.slots) > 2**60 or
            max(pitches)*m.rows + route.base >= 2**62 or hw.ways > 2**28):
        return None
    if kind == "rows":
        # At each inter-warp boundary the next row begins on a new line.
        if by != 1 or (bx >= 32 and (bx%32 or (32 % q and not aligned))):
            return None
    elif (bx != 32 or bx%by or gx*bx != m.rows or gy*by != m.rows or not aligned
          or columns != tuple(range(m.width)) or u < 2 or gx*gy > 100000):
        return None
    gaps = _gaps(columns, aligned, q, u)
    if (not gaps or len(gaps)*bx > 2000000 or len(gaps)*width*launch.warps > 6000000 or
            (kind == "shared" and len(gaps)*gy*by*width > 24000000)):
        return None
    sides = [summary(),summary()]
    states = [{},{}]
    both = positions()
    blocks = _rows(launch, m, kind)
    weight = np.array([v for _,_,v in gaps])
    step = max(1,min(300000//(len(gaps)*blocks.shape[1]),
                     1200000//(len(gaps)*width*launch.warps)))
    for first in range(0,len(blocks),step):
        rows = blocks[first:first+step]
        pair = [route.project(rows,p,gaps) for p in pitches]
        old, new = pair[0][-1],pair[1][-1]
        common = old & new
        for key,mask in (("common",common), ("lost",old & ~new), ("gained",new & ~old)):
            both[key] += int((mask.sum(axis=-1) * weight).sum())
        for j,(tags,g,slots,active) in enumerate(pair):
            overloaded = route.pressure(sides[j], g, slots, active, weight)
            if kind == "rows":
                route.independent(states[j],g,slots,active,gaps,first)
            direction = both["forward" if j else "reverse"]
            if direction["holds"] is False:
                continue
            for i,t in np.argwhere(overloaded):
                mask = common[i,t]
                if mask.any():
                    k = first+int(i)
                    where = dict(block=[k%gx,k//gx], columns=gaps[t][:2])
                    implication(direction, hw, rows[i,mask].tolist(),
                                pair[1-j][0][i,t,mask].tolist(), tags[i,t,mask].tolist(), where)
                if direction["holds"] is False:
                    break
    if not both["common"]:
        for d in ("forward","reverse"):
            both[d]["holds"] = None
    if not all(side["reuse_sectors"] == both["common"] + both[k]
               for side,k in zip(sides,("lost","gained"))):
        raise ArithmeticError("unmatched synchronized positions")
    if not all(s["nonempty_cuts"] for s in sides):
        return None
    directions = {k:dict(holds=None) for k in ("forward","reverse")}
    for j,pitch in enumerate(pitches):
        if kind == "shared":
            states[j] = _shared(route, launch, m, pitch, gaps)
        record = states[j]
        low = max(_replay(route,launch,kind,pitches,j,k,v,directions) for k,v in record.items())
        high = record["slice"]["peak"]
        low = max(low,sides[j]["after_ways"])
        witness = None
        if low < high and kind == "rows":
            low,high,witness = route.clipped(launch,m,pitch,columns,low,high)
            if witness:
                _replay(route,launch,kind,pitches,j,"after_ways",witness,directions)
        if not low <= high <= record["slice"]["peak"]:
            raise ArithmeticError("joint placement exceeds raw capacity pressure")
        record["after_ways"] = dict(bounds=[low,high], witness=witness,
                                   slice_overflow=("possible" if low > hw.slots[0] else
                                                   "excluded" if high <= hw.slots[0] else "open"))
        direction = "forward" if j else "reverse"
        if (both["common"] and record["group"]["peak"] <= hw.ways
                and record["slice"]["peak"] <= hw.slots[0]):
            directions[direction] = dict(holds=True, reason="all cuts fit")
        elif both[direction]["holds"] is False and directions[direction]["holds"] is None:
            directions[direction] = dict(both[direction], reason="aligned counterexample")
    return dict(positions=both, baseline=sides[0], candidate=sides[1],
                cuts=len(blocks)*(len(columns)-1),
                independent=dict(baseline=states[0], candidate=states[1], **directions))
