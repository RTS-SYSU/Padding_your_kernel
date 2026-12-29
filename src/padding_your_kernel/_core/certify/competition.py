"""Layer 2 only. Compare the same repeated sectors under actual address routing.

A cut is a pair of adjacent read batches. It is never a measured miss. A
common warp-local batch number does not assert barrier synchronisation.
"""
from collections import Counter
from dataclasses import asdict
from itertools import product

from ..parametric import Granularity, _integer
from .placement import includes
from .positions import maximal
from .resources import Resources


class Instructions:
    """Keep instruction multiplicities and separate tag pressure from data slots."""
    fields = ("sectors", "lines", "slot", "slice", "group")

    def __init__(self, mapping):
        self.mapping = mapping
        self.n = self.crossing = self.unresolved = 0
        self.metrics = {k: dict(peak=[0, 0], total=[0, 0], fewer=0, more=0)
                        for k in self.fields}

    def _usage(self, sectors):
        hw = self.mapping
        width = hw.line_bytes // 32
        tags = {s//width for s in sectors}
        loaded = Counter(hw._code(t) for t in tags)
        if len({k//hw.groups for k in loaded}) > 1:
            return None
        slices = Counter()
        for g, n in loaded.items():
            slices[hw.slice_id(g % hw.groups)] += n
        return (len(sectors), len(tags), max(Counter(s%width for s in sectors).values(), default=0),
                max(slices.values(), default=0), max(loaded.values(), default=0))

    def add(self, sectors, copies):
        a, b = map(self._usage, sectors)
        self.n += copies
        if a is None or b is None:
            self.unresolved += copies
            return
        lo = hi = False
        for name, x, y in zip(self.fields, a, b):
            r = self.metrics[name]
            for i, v in enumerate((x, y)):
                r["peak"][i] = max(v, r["peak"][i])
                r["total"][i] += v * copies
            if x > y:
                r["fewer"] += copies
                lo = True
            elif x < y:
                r["more"] += copies
                hi = True
        if lo and hi:
            self.crossing += copies

    def report(self):
        return dict(read_instructions=self.n, crossing=self.crossing,
                    cross_domain_unresolved=self.unresolved, metrics=self.metrics)


def hardware(mapping, capacity):
    """No slice limit unless explicitly given. A redundant bound is exact."""
    line = mapping.line_bytes
    if capacity is not None and not _integer(capacity):
        raise ValueError("slice capacity must be a nonnegative integer")
    slots = mapping.groups * mapping.ways if capacity is None else capacity
    return Resources(lambda t: mapping.key(t*line), mapping.slice_id, mapping.ways,
                     (slots,) * (1 << len(mapping.slice_masks)), Granularity(32, line))


def summary():
    return dict(nonempty_cuts=0, reuse_sectors=0, peak_tags=0, max_group=0,
                max_slice=0, max_slot=0, after_ways=0, group_unplaced=0,
                joint_unplaced=0, joint_cuts=0, group_overfull_cuts=0)


def positions():
    return dict(common=0, lost=0, gained=0, unmatched_cuts=0,
                forward=dict(holds=True), reverse=dict(holds=True))


def implication(out, hw, keys, left, right, where):
    if out["holds"] is False:
        return
    a = dict(zip(keys, left, strict=True))
    b = dict(zip(keys, right, strict=True))
    before, after = hw.quotas(a.values()), hw.quotas(b.values())
    proof = includes(a, b, before, after)
    if proof.holds is not True:
        out.update(asdict(proof), at=where, source_tags=[a[k] for k in proof.witness],
                   target_tags=[b[k] for k in proof.witness])


def _read_batches(launch, m, order):
    """Return only *proved* ordered antichains. The rest are declared cuts."""
    if order is not None and None not in order.need:
        stream = order.bind(launch, m)
        groups = list(maximal(order, False))
        if ([j for group in groups for j in group] == list(range(len(stream)))
                and all(max(order.need[j] for j in g) <= order.issue[h[0]]
                        for g, h in zip(groups, groups[1:]))):
            return "warp_order", [[stream[order.ordinal[i]] for i in g] for g in groups]
    out = []
    for phase in launch.phases:
        ops = [op for op in phase.ops if op.kind == "ld" and op.matrix == m]
        if ops:
            out.extend([(op, t) for op in ops] for t in range(phase.count))
    return "declared_steps", out


def _strands(groups):
    """Return actual columns only for a proved common row or two-axis cut."""
    if len(groups) < 2:
        return None
    kind, cols = None, []
    for group in groups:
        if any(op.row not in ("x", "y") or op.col != "t" or op.dr for op,t in group):
            return None
        axes = sorted(op.row for op, _ in group)
        label = "rows" if axes == ["x"] else "shared" if axes == ["x", "y"] else None
        x = {t + op.dc for op, t in group}
        if not label or kind not in (None, label) or len(x) != 1:
            return None
        kind = label
        cols.append(x.pop())
    return kind, tuple(cols)


def _counts(m, pitches, base, rows, columns):
    """A sector equality depends only on the simultaneous row residues."""
    u = m.words_per_unit(32)
    b = base // m.element_bytes
    common = lost = gained = 0
    for r, copies in rows:
        a, c = ((b+r*p) % u for p in pitches)
        x, y = [sum((z+i)//u == (z+j)//u for i,j in zip(columns,columns[1:]))
                for z in (a, c)]
        both = x if a == c else sum((a+i)//u == (a+j)//u and (c+i)//u == (c+j)//u
                                    for i,j in zip(columns,columns[1:]))
        common += copies*both
        lost += copies*(x-both)
        gained += copies*(y-both)
    return dict(common=common, lost=lost, gained=gained)


def _multiplicity(launch, kind, m):
    x0,x1,y0,y1 = launch.domain
    bx,by = launch.block
    u = m.words_per_unit(32)
    if min(x0, y0) < 0 or x0 or y0 or x1 != m.rows or m.width < u:
        return None
    if kind == "rows" and y1 == 1:
        copies = 1
    elif kind == "shared" and y1 == m.rows:
        # Count each logical row once per CTA, including diagonal blocks.
        copies = (x1+bx-1)//bx + (y1+by-1)//by - 1
    else:
        return None
    return [(r, copies * (1 + (m.rows-r-1)//u)) for r in range(min(u, m.rows))]


def _usage(hw, sectors, side, weight):
    if not sectors:
        return False
    ids = {s//hw.width for s in sectors}
    groups = Counter(hw.route(t)[1] for t in ids)
    raw, admitted = Counter(), Counter()
    for g,n in groups.items():
        h = hw.owner(g)
        raw[h] += n
        admitted[h] += min(n, hw.ways)
    deficit = len(ids) - sum(admitted.values())
    joint = len(ids) - sum(min(n, hw.slots[h]) for h,n in admitted.items())
    side["nonempty_cuts"] += weight
    side["reuse_sectors"] += weight*len(sectors)
    side["group_overfull_cuts"] += weight*bool(deficit)
    side["group_unplaced"] += weight*deficit
    side["joint_unplaced"] += weight*joint
    side["joint_cuts"] += weight*bool(joint)
    for k,v in (("peak_tags",len(ids)), ("max_group",max(groups.values())),
                ("max_slice",max(raw.values())), ("after_ways",max(admitted.values())),
                ("max_slot",max(Counter(x%hw.width for x in sectors).values()))):
        side[k] = max(side[k], v)
    return bool(joint)


class RepeatedSupport:
    """One test per CTA, independent of the issue order.

    A sector belongs to the support if at least two distinct unit occurrences
    touch it. Test the feasibility of storing this entire set as a hypothetical
    demand. Do not infer that these intervals ever overlap in time.
    """

    def __init__(self, mapping, capacity):
        self.hw = hardware(mapping, capacity)
        self.sides = [summary(), summary()]
        self.both = positions()
        self.total = 0
        self.histogram = [Counter(), Counter()]

    def add(self, records, block, copies):
        counts = [Counter(), Counter()]
        pairs = set()
        complete = True
        for events in records.values():
            for span, _, (a, b, paired) in events:
                for counter, sectors in zip(counts, (a, b), strict=True):
                    for z in sectors:
                        counter[z] += span.count
                if paired is None or len(paired) != len(a) or len(paired) != len(b):
                    complete = False
                else:
                    pairs.update(paired)
        repeated = [{z for z, n in row.items() if n > 1} for row in counts]
        self.total += copies
        # n occurrences of a sector give exactly n-1 later occurrences in
        # every total service order. Every read tag in that CTA could compete.
        # This histogram itself does not certify fill, refresh or replacement.
        for hist, row in zip(self.histogram, counts, strict=True):
            owner = {z // self.hw.width: self.hw.route(z // self.hw.width) for z in row}
            groups = Counter(owner.values())
            for z, n in row.items():
                if n > 1:
                    hist[groups[owner[z // self.hw.width]]] += copies * (n - 1)
        bad = [_usage(self.hw, values, side, copies)
               for values, side in zip(repeated, self.sides, strict=True)]
        if not complete or any(len(row) != len(pairs) for row in counts):
            self.both["unmatched_cuts"] += copies
            return
        common = sorted((x, y) for x, y in pairs if x in repeated[0] and y in repeated[1])
        self.both["common"] += copies * len(common)
        self.both["lost"] += copies * (len(repeated[0]) - len(common))
        self.both["gained"] += copies * (len(repeated[1]) - len(common))
        for i, direction in enumerate(("forward", "reverse")):
            if bad[1-i] and common:
                old, new = ([v[j] // self.hw.width for v in common] for j in (i, 1-i))
                implication(self.both[direction], self.hw, common, old, new, dict(block=block))

    def report(self, mapping, capacity, writes):
        if self.both["unmatched_cuts"] or not self.both["common"]:
            for direction in ("forward", "reverse"):
                if self.both[direction]["holds"] is True:
                    self.both[direction]["holds"] = None
        return dict(status="evaluated", basis="cta_repeated_support", alignment=None,
                    scope="unit_occurrences", order_required=False, simultaneous_required=False,
                    cta_group_histogram=None if writes else [sorted(h.items()) for h in self.histogram],
                    line_bytes=mapping.line_bytes, sector_bytes=32, groups=mapping.groups,
                    ways=mapping.ways, slices=len(self.hw.slots), slice_capacity=capacity,
                    writes_present=writes, positions=self.both, baseline=self.sides[0],
                    candidate=self.sides[1], cuts=self.total, independent=None)


def _aligned(blocks, hw, m, pitches, base):
    """Coordinate fallback for arbitrary scalar and explicitly masked batches.

    Compare bijective sector positions. If a sector splits or merges at
    either endpoint, preserve both exact side counts and mark that cut
    unmatched. Never call an unmatched sector a lost or gained position.
    """
    sides = [summary(), summary()]
    both = positions()
    b, u = base // m.element_bytes, m.words_per_unit(32)
    cuts = 0
    for cta, copies, batches in blocks:
        previous = None
        for step, points in enumerate(batches):
            pairs = {((b+r*pitches[0]+c)//u, (b+r*pitches[1]+c)//u) for r,c in points}
            if not pairs:
                continue
            ids = [{z[i] for z in pairs} for i in range(2)]
            bijective = len(pairs) == len(ids[0]) == len(ids[1])
            if previous is not None:
                old, last, good = previous
                same = [x & y for x,y in zip(last, ids)]
                cuts += copies
                bad = [_usage(hw, v, s, copies) for v,s in zip(same, sides)]
                if not good or not bijective:
                    both["unmatched_cuts"] += copies
                else:
                    common = sorted(old & pairs)
                    both["common"] += copies*len(common)
                    both["lost"] += copies*(len(same[0])-len(common))
                    both["gained"] += copies*(len(same[1])-len(common))
                    for i, key in enumerate(("forward","reverse")):
                        if bad[1-i] and common:
                            left, right = ([v[j]//hw.width for v in common] for j in (i,1-i))
                            implication(both[key], hw, common, left, right, dict(block=cta, step=step))
            previous = pairs, ids, bijective
    if both["unmatched_cuts"] or not both["common"]:
        for key in ("forward","reverse"):
            if both[key]["holds"] is True:
                both[key]["holds"] = None
    return dict(positions=both, baseline=sides[0], candidate=sides[1],
                cuts=cuts, independent=None)


def _rectangles(launch, groups):
    x0,x1,y0,y1 = launch.domain
    bx,by = launch.block
    for y,x in product(range(y0//by, (y1-1)//by+1),range(x0//bx, (x1-1)//bx+1)):
        cta = (x,y)
        lanes = [v for w in range(launch.warps) for v in launch.lanes(cta,w) if v is not None]
        yield cta, 1, ({op.point(*v, t) for op,t in group for v in lanes} for group in groups)


def _explicit(blocks, m):
    for i, block in enumerate(blocks):
        yield i, 1, ({pt for _,op in batch if op.kind == "ld" and op.matrix == m
                      for pt in op.coords if pt is not None} for batch in block)


def competition(launch, matrix, pad, *, order=None, blocks=None, mapping=None,
                slice_capacity=None, base=None, baseline_pad=0, ordered_batches=False):
    """Evaluate only the supplied hardware hypothesis, after layout selection."""
    m = matrix
    base = m.base if base is None else base
    if (not all(_integer(i) for i in (base, pad, baseline_pad)) or base % m.element_bytes
            or (launch is None) == (blocks is None)):
        raise ValueError("one aligned target projection is required")
    pitches = m.width+baseline_pad, m.width+pad
    if launch is not None:
        basis, groups = _read_batches(launch, m, order)
        mixed = any(op.matrix == m and op.kind == "st" for p in launch.phases for op in p.ops)
    else:
        basis, groups, mixed = "cta_barriers" if ordered_batches else "declared_steps", [], None
    out = dict(basis=basis, scope="target_reads_only", writes_present=mixed, base=base,
               pitches=list(pitches), slice_capacity=slice_capacity,
               alignment="barrier" if basis == "cta_barriers" else "conditional",
               positions=None, independent=None)
    if launch and len(groups) < 2:
        out["status"] = "no_batch_boundary" if groups else "no_target_read"
        return out
    spec = _strands(groups)
    if spec:
        kind, columns = spec
        rows = _multiplicity(launch, kind, m)
        # The row reduction assumes the two ends cannot join across
        # different rows. A large jump in column can violate this.
        u = m.words_per_unit(32)
        if rows and all(abs(a-b) <= min(pitches)-u for a,b in zip(columns,columns[1:])):
            out["positions"] = _counts(m, pitches, base, rows, columns)
    if mapping is None:
        return dict(out, status="mapping_required")
    hw = hardware(mapping, slice_capacity)
    out.update(line_bytes=mapping.line_bytes, sector_bytes=32, groups=mapping.groups,
               ways=mapping.ways, slices=len(hw.slots))
    # Local group names in different calibration windows cannot be joined.
    end = base + m.element_bytes * ((m.rows-1)*max(pitches)+m.width) - 1
    if mapping.key(base)[0] != mapping.key(end)[0]:
        return dict(out, status="cross_domain")
    detail = None
    reason = "outside_reduction" if basis == "warp_order" else "no_independent_order"
    if spec and out["positions"] and basis == "warp_order":
        try:
            from .row_cuts import analyse
        except ModuleNotFoundError as exc:
            if exc.name != "numpy":
                raise
            reason = "numpy_unavailable"
        else:
            detail = analyse(launch, m, pitches, base, mapping, hw, kind, columns)
    if detail is None:
        source = _rectangles(launch, groups) if launch else _explicit(blocks, m)
        detail = _aligned(source, hw, m, pitches, base)
    if out["positions"] and any(out["positions"][k] != detail["positions"][k]
                                for k in ("lost","gained","common")):
        raise ArithmeticError("common position counts disagree with physical projection")
    out.update(detail, status="evaluated",
               independent_status="available" if detail["independent"] else reason)
    return out


def describe_pressure(pressure):
    """Read-instruction counts use occurrences, distinct from reuse boundaries."""
    if not pressure or not pressure["read_instructions"]:
        return ""
    r = pressure["metrics"]
    unknown = pressure["cross_domain_unresolved"]
    count = pressure["read_instructions"] - unknown
    text = ""
    if count:
        peaks = "、".join(f"{name} {r[k]['peak'][0]} → {r[k]['peak'][1]}"
                         for k,name in (("group","同组行数"), ("slice","同片行数"),
                                        ("slot","同行内位置的 sector 数")))
        text = f"按 {count:,} 个目标读请求逐个计算，峰值为{peaks}。"
        if pressure["crossing"]:
            text += f"其中 {pressure['crossing']:,} 个请求的资源指标有升有降。"
    if unknown:
        text += f"另有 {unknown:,} 条读指令跨标定窗口，未计入峰值。"
    return text


def describe_joint(result):
    """Short wording shared by the two report renderers."""
    if not result:
        return ""
    if result.get("basis") == "cta_repeated_support":
        a, b = result["baseline"], result["candidate"]
        return (f"按块汇总目标读中至少出现两次的不同扇区，合计 {a['reuse_sectors']:,} → {b['reuse_sectors']:,}。"
                f"若每块的这批标签要同时保留，放不下的块数为 {a['joint_cuts']:,} → {b['joint_cuts']:,}。"
                "未假定访问顺序或同时驻留。")
    note = ""
    p = result.get("positions")
    if p is not None:
        if p.get("unmatched_cuts"):
            note += f"另有 {p['unmatched_cuts']:,} 个截面存在 sector 重组，以下只计可对应的截面。"
        note += (f"按相邻读批次对齐，重复位置共同 {p['common']:,} 个，"
                 f"消失 {p['lost']:,} 个，新增 {p['gained']:,} 个。")
    if result["status"] == "cross_domain":
        return note + "地址跨越标定窗口，无法统一组号和分片号。"
    if result["status"] == "no_batch_boundary":
        return "未确认两批读之间的交接边界。"
    if result["status"] != "evaluated":
        return note
    a,b = result["baseline"], result["candidate"]
    note += f"齐步时同组行数峰值 {a['max_group']:,} → {b['max_group']:,}。"
    if result["slice_capacity"] is not None:
        note += (f"在每片 {result['slice_capacity']:,} 行的假设下，"
                 f"无法同时放下的截面数 {a['joint_cuts']:,} → {b['joint_cuts']:,}。")
    independent = result["independent"]
    if independent:
        old,new = independent["baseline"],independent["candidate"]
        def peak(side):
            lo,hi = side["after_ways"]["bounds"]
            return str(lo) if lo == hi else f"[{lo}, {hi}]"
        note += (f"允许 warp 独立推进时，同组峰值 {old['group']['peak']} → {new['group']['peak']}，"
                 f"计入路数后单片峰值 {peak(old)} → {peak(new)} 行。")
    elif result.get("independent_status") == "numpy_unavailable":
        note += "未安装 NumPy，未计算 warp 独立进度的峰值。"
    elif result.get("independent_status") == "outside_reduction":
        note += "此投影只比较对齐批次，未求独立推进的峰值。"
    if (p or {}).get("common"):
        check = independent or p
        fwd, rev = (check[k]["holds"] for k in ("forward", "reverse"))
        if fwd is False and rev is False:
            note += "两种布局都存在另一侧无法保留的复用位置组合。"
        elif fwd is False:
            note += "已找到原布局能保留、候选放不下的共同复用位置组合。"
        elif rev is False:
            note += "已找到候选能保留、原布局放不下的共同复用位置组合。"
        elif fwd and rev:
            note += "两种布局在共同位置上可同时保留的组合相同。"
    if result["writes_present"]:
        note += "只分析目标读，未计入写入干扰。"
    return note + "以上反映放置条件，不能直接换算为缺失或时间。"


def repeat_histogram(launch, m, order, joint, mapping):
    """Count full-CTA same-set tags for eligible read-only adjacent gaps.

    Every repeated position must end at its own target sector request,
    after the previous result was required. No scheduling is reconstructed.
    """
    if (not joint or joint["status"] != "evaluated" or joint["writes_present"]
            or joint["basis"] != "warp_order" or order is None):
        return None
    _, groups = _read_batches(launch, m, order)
    strand = _strands(groups)
    if not strand or strand[0] != "rows":
        return None
    _, cols = strand
    q,u = (m.words_per_unit(n) for n in (mapping.line_bytes, 32))
    if (launch.domain != (0, m.rows, 0, 1) or m.width < u or
            any(y != x+1 for x,y in zip(cols, cols[1:]))):
        return None
    b, block = joint["base"] // m.element_bytes, launch.block[0]
    records = []
    for pitch, key in zip(joint["pitches"], ("baseline", "candidate")):
        hist = Counter()
        for start in range(0,m.rows,block):
            tags = set()
            weights = Counter()
            for r in range(start,min(start+block,m.rows)):
                left, right = b+r*pitch+cols[0], b+r*pitch+cols[-1]
                for tag in range(left//q, right//q+1):
                    lo, hi = max(left, tag*q), min(right,(tag+1)*q-1)
                    tags.add(tag)
                    weights[tag] += hi-lo-(hi//u-lo//u)
            owners = {tag:mapping._code(tag) for tag in tags}
            sizes = Counter(owners.values())
            for tag, n in weights.items():
                if n:
                    hist[sizes[owners[tag]]] += n
        if sum(hist.values()) != joint[key]["reuse_sectors"]:
            raise ArithmeticError("repeat gap histogram does not cover the same positions")
        records.append(sorted(hist.items()))
    return records


def outside_bound(histogram, eviction_min, misses, touches):
    """Conditional minimum number of missing gaps requiring other tags.

    misses is an independently certified lower bound for target-sector
    misses, touches the target request count. The user must establish a
    fill/refresh on the first access and no other invalidation route.
    """
    if not (_integer(eviction_min, 1) and _integer(misses) and _integer(touches, misses)
            and all(_integer(n,1) and _integer(freq) for n,freq in histogram)):
        raise ValueError("invalid replacement or target coverage parameters")
    r = sum(freq for _,freq in histogram)
    if r > touches:
        raise ValueError("more repeat endpoints than requests")
    required = max(0, misses - (touches - r))
    gaps = burden = 0
    rest = required
    for n, freq in sorted(histogram, reverse=True):
        taken = min(freq, rest)
        outside = max(0, eviction_min+1-n)
        gaps += taken * (outside > 0)
        burden += taken * outside
        rest -= taken
    return dict(repeats=r, repeat_misses_min=required, eviction_min=eviction_min,
                external_gaps_min=gaps, tag_gap_pairs_min=burden,
                requires="valid fill and refresh, same-group displacement only")


def outside_pair(hist, k, cache, flows):
    """Join a specific qualified counter order to that same address projection."""
    if hist is None or not cache.get("qualified") or k is None:
        return None
    return {side:outside_bound(h, k, cache[key]["target_l1_miss"][0],
                               flows["ld"]["32"][side]["touches"])
            for side,key,h in zip(("baseline","candidate"),("baseline","compared"),hist,strict=True)}
