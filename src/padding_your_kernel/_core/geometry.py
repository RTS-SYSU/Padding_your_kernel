"""Read-only analysis of two layouts. No kernel names, rankings or timings."""
from collections import Counter, defaultdict
from itertools import chain
from .concentration import excess
from .grouping import _ctas, footprint, warp_groups
from .parametric import WarpOp, _integer
from . import partition


def _merge(ranges):
    """Closed intervals of element or sector IDs, not bytes."""
    result = []
    for lo, hi in sorted(ranges):
        if result and lo <= result[-1][1]+1:
            result[-1] = (result[-1][0], max(hi, result[-1][1]))
        else:
            result.append((lo, hi))
    return result


def _size(ranges):
    return sum(b-a+1 for a,b in ranges)


def _intervals(lanes, ops):
    """Exact image of a warp's access projections, one logical row at a time."""
    rows = set()
    for op, count in ops:
        origins = {op.point(*lane, 0) for lane in lanes if lane is not None}
        if op.row == "t" and op.col != "t":
            cols = _merge((j,j) for _,j in origins)
            rows.update((i,a,b) for i in range(op.dr,op.dr+count) for a,b in cols)
        elif op.row == "t":
            rows.update((r+t,j+t,j+t) for r,j in origins for t in range(count))
        else:
            length = count if op.col == "t" else 1
            rows.update((r,j,j+length-1) for r,j in origins)
    return rows


def _sectors(matrix, pad, rows):
    origin = matrix.base//matrix.element_bytes
    stride = matrix.width+pad
    q = matrix.words_per_unit(32)
    return _merge(((origin+r*stride+a)//q, (origin+r*stride+b)//q) for r,a,b in rows)


def _lines(intervals):
    return _merge((a//4,b//4) for a,b in intervals)


def _flow(counts, scoped, unique):
    # S >= W >= B >= F follows from nested unions, per direction.
    result = {}
    for i,side in enumerate(("baseline","candidate")):
        s = sum(pair[i]*n for pair,n in counts.items())
        w,b = scoped[i]
        f = unique[i]
        if not s >= w >= b >= f >= 0:
            raise ValueError("inconsistent instruction, warp, block or launch union")
        result[side] = dict(touches=s, unique=f, within_warp=s-w,
                            across_warps_in_block=w-b, across_blocks=b-f)
    result["delta"] = {k:v-result["baseline"][k] for k,v in result["candidate"].items()}
    result["instructions"] = dict(
        fewer=sum(n for (a,b),n in counts.items() if a>b),
        same=sum(n for (a,b),n in counts.items() if a==b),
        more=sum(n for (a,b),n in counts.items() if a<b),
        removed=sum((a-b)*n for (a,b),n in counts.items() if a>b),
        added=sum((b-a)*n for (a,b),n in counts.items() if a<b),
        transitions=[[a,b,n] for (a,b),n in sorted(counts.items())])
    return result


def _buckets(counts,flows):
    """Histogram of the frozen D per instruction, before the maximum.

    A virtual bucket number is not a service queue. Keep LD and ST apart.
    """
    result = {}
    for k in flows:
        pairs = counts[k,"D"]
        expected = sum(n for _,_,n in flows[k]["32"]["instructions"]["transitions"])
        if sum(pairs.values())!=expected:
            raise ValueError("bucket and sector counts cover different instructions")
        result[k] = [[a,b,n] for (a,b),n in sorted(pairs.items())]
    return result


def rectangular(launch, target, pad):
    """Retain actual CTA/warp grouping even when the selector compresses instructions."""
    if not _integer(pad):
        raise ValueError("invalid pad")
    m = launch.matrices[target]
    ops = [(op,p.count) for p in launch.phases for op in p.ops if op.matrix == m]
    changes = defaultdict(Counter)
    for op,n in warp_groups(launch,m).items():
        lines = tuple(op.touched(p,128) for p in (0,pad))
        changes[op.kind,32][tuple(len(op.touched(p)) for p in (0,pad))] += n
        changes[op.kind,128][tuple(map(len,lines))] += n
        changes[op.kind,"D"][tuple(map(excess,lines))] += n
    flows = {}
    for kind in sorted({op.kind for op,_ in ops}):
        group = [(op,n) for op,n in ops if op.kind == kind]
        # Only coalesce CTAs translating every access by a common whole-line shift.
        # The launch union must still use the real coordinates of every block.
        scoped = {g:[[0,0],[0,0]] for g in (32,128)}
        for cta,n in _ctas(launch,[op for op,_ in group],m.words_per_unit(128)):
            warps = [_intervals(launch.lanes(cta,w),group) for w in range(launch.warps)]
            for i,p in enumerate((0,pad)):
                sectors = [_sectors(m,p,rows) for rows in warps]
                for g,unions in ((32,sectors),(128,list(map(_lines,sectors)))):
                    scoped[g][i][0] += n*sum(map(_size,unions))
                    scoped[g][i][1] += n*_size(_merge(chain.from_iterable(unions)))
        full = [footprint(launch,m,p,kind) for p in (0,pad)]
        flows[kind] = {str(g):_flow(changes[kind,g],scoped[g],[f[g] for f in full])
                       for g in (32,128)}
    return dict(flows=flows,buckets=_buckets(changes,flows),
                virtual_4k=[footprint(launch,m,p)[4096] for p in (0,pad)],
                partitions=partition.projections(launch,m,pad,flows))


def masked(matrix, pad, blocks):
    """One iterable per physical CTA, each yielding (warp_id, target WarpOp).

    All occurrences and all real coordinates are required, not representatives.
    """
    if not _integer(pad):
        raise ValueError("invalid pad")
    counts = defaultdict(Counter)
    scoped = defaultdict(lambda:[[0,0],[0,0]])
    full = defaultdict(lambda:[[],[]])
    intervals = defaultdict(list)
    for block in blocks:
        local = defaultdict(set)
        positions = defaultdict(set)
        for warp,op in block:
            if not (_integer(warp) and warp < 32 and isinstance(op,WarpOp) and op.matrix==matrix):
                raise ValueError("invalid warp or target")
            if not any(v is not None for v in op.coords):
                continue
            k = op.kind
            for pos in op.coords:
                if pos is not None:
                    positions[k,pos[0]].add(pos[1])
            pair = (op.touched(0),op.touched(pad))
            for i,sectors in enumerate(pair):
                local[k,i,warp].update(sectors)
            counts[k,32][tuple(map(len,pair))] += 1
            lines = tuple({s//4 for s in sectors} for sectors in pair)
            counts[k,128][tuple(map(len,lines))] += 1
            counts[k,"D"][tuple(map(excess,lines))] += 1
        cta = defaultdict(set)
        for (k,row),cols in positions.items():
            intervals[k].extend((row,a,b) for a,b in _merge((c,c) for c in cols))
        for (k,i,_),union in local.items():
            scoped[k,32][i][0] += len(union)
            scoped[k,128][i][0] += len({s//4 for s in union})
            cta[k,i].update(union)
        for (k,i),union in cta.items():
            scoped[k,32][i][1] += len(union)
            scoped[k,128][i][1] += len({s//4 for s in union})
            full[k][i].extend(_merge((s,s) for s in union))
    if not counts:
        raise ValueError("no active target")
    flows = {k:{str(g):_flow(counts[k,g],scoped[k,g],[_size(merge(x)) for x in full[k]])
                for g,merge in ((32,_merge),(128,_lines))} for k in full}
    windows = [_size(_merge((a//128,b//128) for k in full for a,b in full[k][i]))
               for i in (0,1)]
    return dict(flows=flows,buckets=_buckets(counts,flows),virtual_4k=windows,
                partitions=partition.coordinates(matrix,pad,intervals,flows))


def describe(geometry, selection):
    """Use one accounting and evidence schema for regular and explicit masks."""
    flows = geometry["flows"]
    if selection and "buckets" in geometry:
        if (selection["bucket_bytes"],selection["window_bytes"])!=(256,4096):
            raise ValueError("explanation requires the frozen virtual bucket parameters")
        scores = {v["first"]:v["excess"] for v in selection["concentration"]}
        for i,p in enumerate((0,selection["pad"])):
            if p in scores and max(row[i] for rows in geometry["buckets"].values()
                                    for row in rows)!=scores[p]:
                raise ValueError("per-instruction bucket maximum disagrees with D")
    l1,l2,l3 = [],[],[]
    for k,units in flows.items():
        op = {"ld":"读","st":"写"}[k]
        for g,field in (("32","sectors"),("128","lines")):
            f = units[g]
            a,b,d = f["baseline"],f["candidate"],f["delta"]
            if selection:
                for v,key in ((a,"baseline"),(b,"selected")):
                    if v["touches"] != selection[key]["warp_"+field+"_"+k]:
                        raise ValueError("projection disagrees with V")
            l1.append(f"{op} {g} B 触及 {a['touches']}→{b['touches']}。")
            l2.append(f"{op} {g} B 独立区间 {a['unique']}→{b['unique']}，重复变化 "
                      f"{d['within_warp']:+}、{d['across_warps_in_block']:+}、{d['across_blocks']:+}。")
            t = f["instructions"]
            l3.append(f"{op} {g} B 触及数减少、持平、增加各 {t['fewer']}、{t['same']}、{t['more']} 条。")
    x,y = geometry["virtual_4k"]
    return ["".join(l1), "重复触及按 warp 内、块内跨 warp、跨块列出。"+"".join(l2)+"重复触及不代表命中或写回。",
              "".join(l3)+"静态指令变化不能换算为等待周期。",
              f"虚拟 4 KiB 窗口 {x}→{y}，物理映射与 DRAM 服务未定。"]
