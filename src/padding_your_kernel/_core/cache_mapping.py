"""Conditional L1 placement and repeat positions from scalar access events.

Only byte addresses and an optional common instruction path enter this module.
A static shortage in a CTA step is not a miss count. Only certified
retention intervals support a conditional count of missing sectors.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

from .parametric import _integer
from .certify.competition import Instructions, RepeatedSupport
from .cache_events import masked_blocks, rectangular_blocks
from .cache_intervals import Span, block_positions, common_repeats, warp_reuse


@lru_cache(maxsize=8192)
def _fold(high, masks):
    code = 0
    for mask in masks:
        if high & 1:
            code ^= mask
        high >>= 1
    return code




@dataclass(frozen=True)
class CacheMap:
    """Whole 32 B sectors per line and line index modulo groups, with optional relative XOR routing.

    The first XOR mask corresponds to the low bit of line // groups.
    Each slice bit is the parity of the masked group code, low bit first.
    A finite window means group IDs are comparable only within that window.
    """
    groups: int
    ways: int
    window_bytes: int | None = None
    xor_masks: tuple[int, ...] = ()
    slice_masks: tuple[int, ...] = ()
    line_bytes: int = 128

    @property
    def sectors_per_line(self):
        return self.line_bytes // 32

    def __post_init__(self):
        if not (_integer(self.groups, 1) and _integer(self.ways, 1)):
            raise ValueError("expected positive group and way counts")
        if not _integer(self.line_bytes, 32) or self.line_bytes % 32:
            raise ValueError("line_bytes must be a positive multiple of 32")
        if self.window_bytes is not None and (
                not _integer(self.window_bytes, self.line_bytes) or self.window_bytes % self.line_bytes):
            raise ValueError("the alignment window must contain whole cache lines")
        for masks in (self.xor_masks, self.slice_masks):
            if not isinstance(masks, tuple) or any(
                    not _integer(m) or m >= self.groups for m in masks):
                raise ValueError("invalid cache mapping bit masks")
        if self.xor_masks and self.groups & (self.groups-1):
            raise ValueError("XOR mapping requires a power-of-two group count")
        # Slice reports contain one cell per slice. Reject unbounded
        # output before constructing the per-slice arrays.
        if len(self.slice_masks) > 11:
            raise ValueError("slice reports support at most 2048 slices")
        if 1 << len(self.slice_masks) > self.groups:
            raise ValueError("more slices than groups")

    def _code(self, line):
        window, offset = (0, line) if self.window_bytes is None else divmod(
            line, self.window_bytes // self.line_bytes)
        high, group = divmod(offset, self.groups)
        if self.xor_masks:
            group ^= _fold(high, self.xor_masks)
        return window*self.groups + group

    def key(self, address):
        """Return (window, local group) for a byte address."""
        if not _integer(address):
            raise ValueError("expected a nonnegative byte address")
        return divmod(self._code(address // self.line_bytes), self.groups)

    def slice_id(self, group):
        return sum(((group & mask).bit_count() & 1) << i
                   for i, mask in enumerate(self.slice_masks))


def _bounds(counts, mapping):
    """Bound sum [n_g - ways]+ over unknown local-to-global permutations."""
    m, k = mapping.groups, mapping.ways
    local = sum(n-k for n in counts.values() if n > k)
    if not counts or min(counts)//m == max(counts)//m:
        return local, local
    windows = defaultdict(list)
    for code, n in counts.items():
        windows[code//m].append(n)
    if len(windows) != 2:
        total = sum(counts.values())
        return max(local, total-m*k), max(0, total-k)
    # Two windows. The extra shortage is the sum, for t=1..k, of the
    # intersections {a >= t} and {b >= k+1-t}. Opposite and equal sort
    # orders attain all respective minima and maxima simultaneously.
    a, b = windows.values()
    lo = hi = local
    for t in range(max(1, k+1-max(b)), min(k, max(a))+1):
        x = sum(n >= t for n in a)
        y = sum(n >= k+1-t for n in b)
        lo += max(0, x+y-m)
        hi += min(x, y)
    return lo, hi


def placement(addresses, mapping, *, slice_capacity=None):
    """Count distinct line tags at byte addresses in one cache domain.

    Optional slice_capacity is in equal full-line slots per slice. Across
    windows only the tag shortage is reported, without inventing slice IDs.
    """
    if slice_capacity is not None and not _integer(slice_capacity):
        raise ValueError("expected a nonnegative number of full-line slots per slice")
    lines = set()
    for address in addresses:
        if not _integer(address):
            raise ValueError("expected nonnegative byte addresses")
        lines.add(address // mapping.line_bytes)
    return _line_placement(lines, mapping, slice_capacity)


def _line_placement(lines, mapping, slice_capacity):
    counts = Counter(mapping._code(line) for line in lines)
    windows = len({code//mapping.groups for code in counts})
    result = dict(lines=len(lines), windows=windows, tag_deficit=list(_bounds(counts, mapping)),
                  slice_counts=None, slice_deficits=None, joint_deficit=None, max_group=None)
    if windows <= 1:
        sizes = [0] * (1 << len(mapping.slice_masks))
        excesses = [0] * len(sizes)
        for code, n in counts.items():
            s = mapping.slice_id(code % mapping.groups)
            sizes[s] += n
            excesses[s] += max(0, n-mapping.ways)
        result.update(slice_counts=sizes, slice_deficits=excesses,
                      max_group=max(counts.values(), default=0))
        if slice_capacity is not None:
            result["joint_deficit"] = sum(max(e, n-slice_capacity)
                                          for n, e in zip(sizes, excesses))
    return result


def _static(mapping):
    return dict(positions=0, peak_bytes=0, first_cta=None,
                tag_deficit_sum=[0,0] if mapping else None,
                tag_deficit_peak=[0,0] if mapping else None)


def _side(pitch, mapping, thresholds):
    return dict(**_static(mapping), pitch=pitch, first_positions=0,
                repeat_positions=0, certified_repeats=0, cut_lower=None,
                cta_first_positions=0, cta_repeat_positions=0,
                position_lower=[0]*len(thresholds) if mapping else None,
                position_upper=[0]*len(thresholds) if mapping else None,
                block_position_upper=[0]*len(thresholds) if mapping else None,
                cta_position_upper=[0]*len(thresholds) if mapping else None,
                adjacent=_static(mapping), stores=_static(mapping))


def _changes(mapping):
    if mapping is None:
        return None
    return dict(smaller=0, same=0, larger=0, unresolved=0)


def _accumulate(scope, lines, count, mapping, capacity):
    scope["positions"] += count
    scope["peak_bytes"] = max(scope["peak_bytes"], (mapping.line_bytes if mapping else 128)*len(lines))
    if mapping is None:
        return None
    if scope["first_cta"] is None:
        first = _line_placement(lines, mapping, capacity)
        scope["first_cta"] = first
        bounds = first["tag_deficit"]
    else:
        bounds = _bounds(Counter(mapping._code(t) for t in lines), mapping)
    for i,v in enumerate(bounds):
        scope["tag_deficit_sum"][i] += count*v
        scope["tag_deficit_peak"][i] = max(scope["tag_deficit_peak"][i],v)
    return bounds


def _compare(scopes, lines, count, mapping, capacity, changes, equal=None):
    a = _accumulate(scopes[0], lines[0], count, mapping, capacity)
    b = _accumulate(scopes[1], lines[1], count, mapping, capacity)
    if not mapping:
        return
    if b[1] < a[0]:
        name = "smaller"
    elif b[0] > a[1]:
        name = "larger"
    elif a[0] == a[1] == b[0] == b[1] or lines[0] == lines[1]:
        name = "same"
    else:
        name = "unresolved"
    changes[name] += count
    if equal is not None and len(lines[0]) == len(lines[1]):
        equal[name] += count
        return name


def _example(block, step, pair, mapping):
    """Record one checkable equal-size comparison without retaining a trace."""
    def describe(lines):
        counts = Counter(mapping._code(t) for t in lines)
        detail = dict(tag_deficit=list(_bounds(counts,mapping)), local_overflow=None)
        # The total may be forced by a cross-window bound alone. Only a
        # single-window group can supply a definite list of colliding tags.
        code = min((g for g,n in counts.items() if n > mapping.ways),default=None)
        if code is not None:
            w,g = divmod(code,mapping.groups)
            addresses = sorted(mapping.line_bytes*t for t in lines if mapping._code(t)==code)
            detail["local_overflow"] = dict(window=w,group=g,lines=counts[code],
                                             line_addresses=addresses[:mapping.ways+1])
        return detail
    return dict(block=block,step=step,lines=len(pair[0]),
                baseline=describe(pair[0]),candidate=describe(pair[1]))


def _flag(pair):
    a,b = map(len,pair)
    return 1 if a > b else 2 if b > a else 0


def _settings(m, pad, baseline_pad, base, mapping, capacity):
    if base is None:
        base = m.base
    if not all(_integer(n) for n in (pad,baseline_pad,base)) or base % m.element_bytes:
        raise ValueError("invalid pad or unaligned scalar base")
    if mapping is not None and not isinstance(mapping,CacheMap):
        raise ValueError("expected a CacheMap or None")
    if capacity is not None and (mapping is None or not _integer(capacity)):
        raise ValueError("slice capacity requires a mapping and a nonnegative line count")
    return base, (m.width+baseline_pad, m.width+pad)


def _evaluate(blocks, base, pitches, mapping, capacity, *, by_request=False):
    """Collect static CTA placements and independent warp service-rank bounds."""
    sectors_per_line = mapping.sectors_per_line if mapping else 128 // 32
    thresholds = [] if not mapping else [q for q in range(mapping.ways+1,mapping.ways-2,-1) if q >= 2]
    sides = [_side(p,mapping,thresholds) for p in pitches]
    support = RepeatedSupport(mapping, capacity) if by_request else None
    adjacent = [s["adjacent"] for s in sides]
    stores = [s["stores"] for s in sides]
    single, same_size, window, writes = (_changes(mapping) for _ in range(4))
    covered = [0,0]
    active = verified = serial_count = common = 0
    examples = {}
    usage = Instructions(mapping) if mapping else None
    for block,copies,runs,orders in blocks:
        records = defaultdict(list)
        previous = (set(),set())
        before = None
        step = 0
        for count,stride,ops in runs:
            span = Span(count,stride)
            reads = (set(),set())
            store_lines = (set(),set())
            for warp,ordinal,kind,pair in ops:
                if kind == "ld":
                    if usage is not None:
                        usage.add(pair[:2], copies*count)
                    records[warp].append((span,ordinal,pair))
                    dest = reads
                else:
                    dest = store_lines
                if by_request:
                    lines = [{z//sectors_per_line for z in row} for row in pair[:2]]
                    if kind == "ld":
                        change = _compare(sides, lines, copies*count, mapping, capacity, single, same_size)
                        if change in ("smaller", "larger") and change not in examples:
                            detail = _example(block, ordinal, lines, mapping)
                            detail["request"] = detail.pop("step")
                            detail["warp"] = warp
                            examples[change] = detail
                    else:
                        _compare(stores, lines, copies*count, mapping, capacity, writes)
                    continue
                for j,sectors in enumerate(pair[:2]):
                    dest[j].update(z//sectors_per_line for z in sectors)
            if by_request:
                continue
            if store_lines[0]:
                _compare(stores,store_lines,copies*count,mapping,capacity,writes)
            if reads[0]:
                change = _compare(sides,reads,copies*count,mapping,capacity,single,same_size)
                if change in ("smaller","larger") and change not in examples:
                    examples[change] = _example(block,step,reads,mapping)
                union = (reads[0] | previous[0], reads[1] | previous[1])
                span.first = _flag(union)
                if before is not None:
                    before.last = span.first
                _compare(adjacent,union,copies,mapping,capacity,window)
                if count > 1:
                    span.inside = _flag(reads)
                    _compare(adjacent,reads,copies*(count-1),mapping,capacity,window)
            # Empty logical steps separate windows, but do not erase reuse.
            previous, before = reads,span
            step += count
        if by_request and records:
            support.add(records, block, copies)
        for w,events in records.items():
            order,serial = orders.get(w,(None,False)) if isinstance(orders,dict) else orders
            active += copies
            if order is not None:
                verified += copies
                common += copies*common_repeats(events,order,serial)
            if serial:
                serial_count += copies
            for j,side in enumerate(sides):
                first,repeat,marked,cert,cut,lower,upper = warp_reuse(
                    events,order,j,mapping,thresholds,serial=serial)
                side["first_positions"] += copies*first
                side["repeat_positions"] += copies*repeat
                side["certified_repeats"] += copies*cert
                covered[j] += copies*marked
                if mapping:
                    if order is not None:
                        side["cut_lower"] = (side["cut_lower"] or 0) + copies*cut
                    for k in range(len(thresholds)):
                        side["position_lower"][k] += copies*lower[k]
                        side["position_upper"][k] += copies*upper[k]
        for j,side in enumerate(sides):
            distinct, warp, cta = block_positions(records,j,mapping,thresholds)
            side["cta_first_positions"] += copies*distinct
            for k in range(len(thresholds)):
                side["block_position_upper"][k] += copies*warp[k]
                side["cta_position_upper"][k] += copies*cta[k]
    if not active and not stores[0]["positions"]:
        raise ValueError("no active target accesses")
    for j,s in enumerate(sides):
        r = s["repeat_positions"]
        shared = s["first_positions"] - s["cta_first_positions"]
        s["cta_repeat_positions"] = r + shared
        if shared < 0:
            raise ValueError("CTA sector count exceeds sum over warps")
        if not (0 <= common <= r and 0 <= covered[j] <= r
                and 0 <= (s["cut_lower"] or 0) <= s["certified_repeats"] <= r):
            raise ValueError("repeat positions inconsistent with service bounds")
        if mapping:
            for k,limit in enumerate(s["block_position_upper"]):
                s["position_upper"][k] = min(s["position_upper"][k],limit)
                if not 0 <= s["position_lower"][k] <= s["position_upper"][k] <= limit <= r:
                    raise ValueError("same-group position bounds inconsistent")
                if not 0 <= s["cta_position_upper"][k]-limit <= shared:
                    raise ValueError("inconsistent same-group bound for CTA-shared reads")
    description = None if mapping is None else dict(
        groups=mapping.groups, ways=mapping.ways, line_bytes=mapping.line_bytes,
        window_bytes=mapping.window_bytes,
        xor_masks=list(mapping.xor_masks),slice_masks=list(mapping.slice_masks))
    result = dict(applicable=True, base=base, mapping=description, slice_capacity=capacity,
                instruction_pressure=usage.report() if usage else None,
                position_unit="cta_step", position_thresholds=thresholds,
                read_warps=active, verified_warps=verified,
                ordered_reads=bool(active and serial_count==active),
                common_repeats=common if verified else None,
                baseline=sides[0], candidate=sides[1],
                window_repeat_capacity=dict(smaller=covered[0],larger=covered[1]),
                deficit_changes=single, equal_size_changes=same_size, equal_size_examples=examples,
                adjacent_changes=window, store_changes=writes,
                cut_condition="service-rank cuts, no intervening supply, each absence counted")

    if by_request:
        for side in sides:
            del side["adjacent"]
        for key in ("adjacent_changes", "window_repeat_capacity", "cut_condition"):
            del result[key]
        result["position_unit"] = "warp_request"
        result["joint_reuse"] = support.report(mapping, capacity, bool(stores[0]["positions"]))
    return result


def access_mapping(launch, target, pad, *, mapping=None, base=None,
                   slice_capacity=None, slots=None, baseline_pad=0, by_request=False):
    """One independent target allocation, all modeled scalar access expressions.

    A supplied slots tuple must be valid for every active warp. Without this
    assertion all read orders are possible. Layouts may use two nonzero pads.
    """
    m = launch.matrices[target]
    base,pitches = _settings(m,pad,baseline_pad,base,mapping,slice_capacity)
    if by_request and (slots is not None or mapping is None or mapping.window_bytes is not None):
        raise ValueError("unordered comparison requires one global map and no supplied slots")
    blocks = rectangular_blocks(launch,target,pitches,base,slots,correspond=by_request)
    return _evaluate(blocks,base,pitches,mapping,slice_capacity,by_request=by_request)


def masked_mapping(matrix, pad, blocks, *, mapping=None, base=None,
                   slice_capacity=None, paths=None, baseline_pad=0, by_request=False):
    """Physical blocks of steps of (warp index, target WarpOp) pairs.

    Key each supplied path by (block index, warp). Memory ordinals in its
    slots enumerate active target LDs and STs in that warp's logical order.
    Unspecified warps retain order-free bounds. No block is a representative.
    """
    base,pitches = _settings(matrix,pad,baseline_pad,base,mapping,slice_capacity)
    if by_request and (paths is not None or mapping is None or mapping.window_bytes is not None):
        raise ValueError("unordered comparison requires one global map and no supplied paths")
    events = masked_blocks(matrix,blocks,pitches,base,paths,correspond=by_request)
    return _evaluate(events,base,pitches,mapping,slice_capacity,by_request=by_request)
