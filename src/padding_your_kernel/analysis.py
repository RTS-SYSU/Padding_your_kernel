"""Compute a layout and explain its access counts for one catalog entry."""
from collections import Counter
from itertools import chain
from math import gcd

from ._core.geometry import describe, masked, rectangular
from ._core.concentration import BalancedReference, refine
from ._core.grouping import Groups, warp_groups
from ._core.model import Access, Launch, Matrix, Phase
from ._core.parametric import RequestProfile, Requests, WarpOp
from ._core.unified import Geometry, select_geometry


CAPACITY = 89 * 1024


def _rectangular(case, matrix):
    if case["ops"] == "rgb":
        # dwt2d's block b = 4*row + segment. Preserve the row phase for
        # every segment instead of projecting all 4096 blocks onto row 0.
        return Launch((256, 1), (4, 1024), (0, 1024, 0, 1024),
                      (Phase(1, (Access(matrix, "st", "y", "x"),)),))
    phases = []
    for count, *ops in case["ops"]:
        if case["name"] == "ADI":
            # Reference image: one of the three source-level reads of A is reused.
            ops = ops[:2]
        phases.append(Phase(count, tuple(Access(matrix, *op) for op in ops)))
    return Launch(tuple(case["block"]), tuple(case["grid"]), tuple(case["domain"]), tuple(phases))


def _mixed(launch, m, limits):
    """Two intersecting streams. Count each thread's sector union in O(rows)."""
    n, a = m.width, m.base // m.element_bytes
    warps = warp_groups(launch, m)
    sector, line = RequestProfile(m), RequestProfile(m, 128)
    for op, copies in warps.items():
        sector.add(op, copies)
        line.add(op, copies)

    def geometry(p, capacity):
        stride = n + p
        if n == m.rows:
            # SYRK/SYR2K access rows x and y. Diagonal threads have one
            # row. Both orders of adjacent rows can share the boundary.
            spans = sum((i + n - 1)//8 - i//8 + 1 for i in range(a, a + n*stride, stride))
            shared = sum((i + n - 1)//8 == (i + stride)//8
                         for i in range(a, a + (n - 1)*stride, stride))
            count = (2*n - 1)*spans - 2*shared
        else:
            # streamcluster reads columns 0 and x in each successive row.
            count = 2*n*m.rows
            for r in range(m.rows):
                count -= 8 - (a + r*stride) % 8
                if r + 1 < m.rows:
                    count -= max(0, (a + (r + 1)*stride) % 8 - p)
        return Geometry(sector.requests(p), Requests(count, 0), line.requests(p),
                        max(0, peak(p) - capacity))

    def peak(p):
        bx, by = launch.block
        stride = n + p
        if n == m.rows:
            # Two successive columns in rows x and y. Disjoint x/y ranges,
            # both starting at multiples of 32, achieve both boundary maxima.
            period = 32 // gcd(stride, 32)
            return 128*sum(k + (k + period - 1)//period for k in (bx, by))
        # streamcluster uses 512-wide blocks. A non-edge block has one
        # independent broadcast line plus the contiguous run in each row.
        def lines(r):
            return 2 + ((a + r*stride) % 32 + bx - 1)//32
        return 128*max(lines(r) + lines(r + 1) for r in range(m.rows - 1))

    primary = select_geometry(m, geometry, **limits)
    return refine(m, primary, warps), peak


def _blocks(case, m, *, representatives):
    """Fixed nonrectangular CTA coordinates, preserving inactive lane slots."""
    kind = case["ops"]
    bx, by = case["block"]
    gx, gy = case["grid"]

    def groups(size, period):
        # Interior displacements by a multiple of 64 elements preserve
        # 32/128 B counts, and only rotate whole 256 B buckets.
        return Counter(1 + (i-1) % period if representatives and period and 0 < i < size-1
                       else i for i in range(size))

    def step(direction, points):
        for u in range(0, len(points), 32):
            lanes = tuple(points[u:u + 32])
            if any(p is not None for p in lanes):
                yield u//32, WarpOp(m, direction, lanes)

    def block(i, j):
        if kind == "overlap":
            # hotspot, 2-point halo and 12 by 12 interior.
            yield tuple(step("ld", [(r, c) if 0 <= r < m.rows and 0 <= c < m.width else None
                                    for r in range(j*12 - 2, j*12 - 2 + by)
                                    for c in range(i*12 - 2, i*12 - 2 + bx)]))
        elif kind == "shrinking":
            # pathfinder, one 20-step pyramid with shrinking active range.
            for t in range(20):
                yield tuple(step("ld", [(t, col) if t < u < bx-1-t and 0 <= col < m.width
                                         else None for u, col in enumerate(range(i*216-20, i*216-20+bx))]))
        elif kind == "templates":
            for start in range(0, 2601, bx):
                yield tuple(step("st", [(51*i + u//51, u % 51)
                                        for u in range(start, min(start + bx, 2601))]))
        elif kind == "dilate":
            yield tuple(step("st", [(u % m.rows, u // m.rows) for u in range(i*bx, (i+1)*bx)]))
        else:
            raise ValueError("未定义的目标访存投影")

    period = {"overlap": 16, "shrinking": 8}.get(kind)
    for j, rows in groups(gy, period).items():
        for i, cols in groups(gx, period).items():
            yield block(i, j), rows*cols


def _explicit(case, matrix, limits):
    ref = BalancedReference(matrix)
    for steps, copies in _blocks(case, matrix, representatives=True):
        ref.add_cta(steps, copies)
    v = ref.select(**limits)
    # Recompute the untruncated Q for both layouts as well as E in V.
    def peak(p):
        high = 0
        for steps, _ in _blocks(case, matrix, representatives=True):
            previous = set()
            for ops in steps:
                points = set()
                for _, op in ops:
                    if op.kind == "ld":
                        points.update(op.touched(p, 128))
                high = max(high, len(points | previous))
                previous = points
        return high*128

    real_blocks = (chain.from_iterable(steps) for steps, _ in _blocks(case, matrix, representatives=False))
    return v, peak, masked(matrix, v["pad"], real_blocks)


_COST_LABELS = {
    "warp_sectors_ld": "逐指令 32 B 读触及", "warp_sectors_st": "逐指令 32 B 写触及",
    "thread_sectors_ld": "逐线程独立 32 B 读", "thread_sectors_st": "逐线程独立 32 B 写",
    "warp_lines_ld": "逐指令 128 B 读触及", "warp_lines_st": "逐指令 128 B 写触及",
    "excess_bytes": "读窗口超额（B）",
}


def _reason(v, d0):
    if not v["max_pad"]:
        return "预算为 0，只有原始布局可选。"
    if v["improved"]:
        primary = "、".join(f"{_COST_LABELS[k]} {v['baseline'][k]:,} → {v['selected'][k]:,}"
                            for k in v["improved"])
        return f"{primary}，其他访问指标没有增加。"
    if not v["pad"]:
        primary = "紧凑布局已达到七项主指标各自的最小值" if v["common_minimum"] else "改善部分主指标会使其他主指标变差"
        return primary + "。没有找到能同时降低局部地址集中度的等价布局，保留 pad0。"
    return (f"七项访问指标与 pad0 相同，局部虚拟桶集中度从 {d0} 降至 {v['min_excess']}。"
            "改选仅有地址分布依据，仍可能减速。")


def _path(case):
    # These observations are structural properties of the representative
    # stages, never attributions to a measured stall or to the current binary.
    name = case["name"]
    if name in ("MVT", "BICG", "ATAX", "GEMVER", "GESUMMV"):
        text = "线程沿行读取矩阵并累加，读结果供乘法或乘加使用。"
        if name == "GESUMMV":
            text += "另一路矩阵读也可能影响等待。"
        return text
    return {
        "ADI": "目标读参与乘法，X、B 另有前一列到后一列的递推依赖。",
        "SYRK": "同一轮的广播读与跨行读共同参与累积，无法单独区分两路等待。",
        "SYR2K": "同一轮包括两路矩阵的乘法和累积，另一个矩阵保持原布局。",
        "kmeans": "线程读取同一点的各特征，读结果交给转置写回。",
        "pathfinder": "第一个金字塔的 20 步中有效线程逐步减少，存在行间递推与块内同步。",
        "hotspot": "块间有重叠读区，读入后仍有共享内存计算与块内同步。",
        "GEMM": "目标矩阵 B 的读参与内积，累积结果写回 C。",
        "JACOBI2D": "每个有效输出依赖中心及四个相邻位置。",
        "particlefilter": "这里按源码的目标读写次数计数，实际执行还受数据相关分支影响。",
    }.get(name, "没有逐条核实当前镜像的指令依赖路径。")


def _not_applicable(case):
    note = case.get("note") or "此阶段没有可独立调整的矩阵行距"
    return dict(pad=None, selection=None, d0=None, peak_bytes=None, virtual_4k=None,
                geometry=None, reason=f"{note}。仅验证原布局，不进行补量比较。",
                layers=[f"{note}，无法构造补量前后的目标读写对照。",
                        "没有第二种行距，不能计算缓存复用变化。",
                        "单一布局无法比较执行等待和发射变化。",
                        "没有布局对照，无法判断行距对地址翻译和 DRAM 服务的影响。"])


def _baseline_layers(case, m, geometry, score, peak):
    """There is only one physical layout. Do not imply a measured zero delta."""
    first, second = [], []
    for kind, flow in geometry["flows"].items():
        op = "读" if kind == "ld" else "写"
        sizes = [flow[g]["baseline"] for g in ("32", "128")]
        first.append(f"{op}触及 {sizes[0]['touches']:,} 个 sector、{sizes[1]['touches']:,} 个缓存行区间。")
        second.append(f"独立{op}区间共 {sizes[0]['unique']:,} 个 sector、{sizes[1]['unique']:,} 个缓存行。")
    q = (f"相邻步骤目标读窗口峰值 Q 为 {peak:,} B，参考容量 {CAPACITY//1024} KiB。"
         if "ld" in geometry["flows"] else "目标仅写入。")
    return [
        f"目标 {m.name}，保留 pad0。" + "".join(first) + f"虚拟桶集中度 D 为 {score}。",
        q + "".join(second) + "独立区间数不能直接换算为缓存缺失。",
        _path(case) + "仅有一种布局，无法比较执行等待与发射变化。",
        f"目标触及 {geometry['virtual_4k'][0]:,} 个虚拟 4 KiB 窗口，未增加存储。"
        "没有行距对照，地址翻译影响未定。",
    ]


def analyze(case, max_pad=64):
    """Compute a fresh selector result and static evidence for the given launch."""
    if case.get("target") is None:
        return _not_applicable(case)

    matrix = Matrix(case["target"], *case["shape"], base=case.get("base", 0))
    limits = dict(max_pad=max_pad, capacity_bytes=CAPACITY)
    if isinstance(case["ops"], str) and case["ops"] != "rgb":
        v, peak, geometry = _explicit(case, matrix, limits)
    else:
        launch = _rectangular(case, matrix)
        if case["name"] in ("SYRK", "SYR2K", "streamcluster"):
            v, peak = _mixed(launch, matrix, limits)
        else:
            groups = Groups(launch, matrix)
            primary = select_geometry(matrix, groups.geometry, **limits)
            v, peak = refine(matrix, primary, groups.warps), groups.peak
        geometry = rectangular(launch, matrix.name, v["pad"])

    pad = v["pad"]
    layers = describe(geometry, v)
    before = max(row[0] for ops in geometry["buckets"].values() for row in ops)
    peaks = [peak(0), peak(pad)]
    if any(max(0, q - CAPACITY) != v[side]["excess_bytes"]
           for q, side in zip(peaks, ("baseline", "selected"))):
        raise ValueError("读窗口大小与所选布局不一致")
    if pad:
        layers[0] = (f"目标 {matrix.name}，pad0 → pad{pad}。" + layers[0]
                     + f"虚拟桶集中度 D 为 {before} → {v['min_excess']}。")
        if "ld" in geometry["flows"]:
            layers[1] = (f"相邻步骤的目标读窗口峰值 Q 为 {peaks[0]:,} → {peaks[1]:,} B，"
                         f"参考容量 {CAPACITY//1024} KiB。" + layers[1])
        else:
            layers[1] = "目标仅写入，不对写流量推断读缓存命中。" + layers[1]
        scores = Counter()
        for rows in geometry["buckets"].values():
            for old, new, count in rows:
                scores[(new > old) - (new < old)] += count
        layers[2] = (_path(case) + f"目标 warp 指令中，局部集中度下降 {scores[-1]:,} 条、"
                     f"持平 {scores[0]:,} 条、增加 {scores[1]:,} 条。" + layers[2])
        layers[3] += f"按每行分配补量计算，目标额外占用 {pad*matrix.rows*matrix.element_bytes:,} B。"
    else:
        layers = _baseline_layers(case, matrix, geometry, before, peaks[0])
    if case["name"] == "myocyte":
        layers[0] = "只计必经访问，未覆盖自适应求解中的全部访问。" + layers[0]
    elif case["name"] == "ADI":
        layers[0] += "按已核验的参考镜像，每列计两条 A 读。"
    return dict(pad=pad, selection=v, d0=before, peak_bytes=peaks,
                virtual_4k=geometry["virtual_4k"], geometry=geometry,
                reason=_reason(v, before), layers=layers)
