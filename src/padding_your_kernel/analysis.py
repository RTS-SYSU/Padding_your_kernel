"""Only coordinate maps enter selection. Measurements never rerank a layout."""

from itertools import chain

from ._core.geometry import describe, masked, rectangular
from ._core.scalar_maps import grouped
from ._core.access_input import MaskedLaunch, parse_description
from ._core.model import Matrix
from ._core.parametric import DEFAULT_UNITS, Granularity
from .expression import access_input, calculate


def _launch(case, matrix):
    data = access_input(case)
    data = {k: data[k] for k in ("matrix", "block", "grid", "domain", "accesses")}
    data["matrix"]["base"] = matrix.base
    launch, actual = parse_description(grouped(data))
    if actual != matrix:
        raise ValueError("目标地址与访存表达式不一致。")
    return launch


def _bound(case, matrix):
    launch = _launch(case, matrix)
    if isinstance(launch, MaskedLaunch):
        raise ValueError("需要逐块展开带掩码的访存表达式。")
    return launch, None


def _blocks(case, matrix):
    for _, steps in _launch(case, matrix).physical():
        yield steps


def _not_applicable(case):
    note = case.get("note") or "此阶段没有可独立调整的矩阵行距"
    return dict(pad=None, selection=None, access_proof=dict(status="not_applicable", label="不适用"),
                access_input=None, pitch_elements=None, projection=None, stability=None, virtual_4k=None,
                geometry=None, reason=f"{note}。仅验证原布局，不进行补量比较。",
                layers=[f"{note}，无法构造补量前后的目标读写对照。",
                        "没有第二种行距，不能计算缓存复用变化。",
                        "单一布局无法比较执行等待和发射变化。",
                        "没有布局对照，无法判断行距对地址翻译和 DRAM 服务的影响。"])


def _baseline_layers(m, geometry, window):
    """There is only one physical layout. Do not imply a measured zero delta."""
    first, second = [], []
    for kind, flow in geometry["flows"].items():
        op = "读" if kind == "ld" else "写"
        sizes = [flow[g]["baseline"] for g in ("32", "128")]
        first.append(f"{op}触及 {sizes[0]['touches']:,} 个 sector、{sizes[1]['touches']:,} 个缓存行区间。")
        second.append(f"独立{op}区间共 {sizes[0]['unique']:,} 个 sector、{sizes[1]['unique']:,} 个缓存行。")
    q = (window
         if "ld" in geometry["flows"] else "目标仅写入。")
    return [
        f"目标 {m.name}，保留 pad0。" + "".join(first),
        q + "".join(second) + "独立区间数不能直接换算为缓存缺失。",
         "仅有一种布局，无法比较执行等待与发射变化。",
        f"目标触及 {geometry['virtual_4k'][0]:,} 个虚拟 4 KiB 窗口，未增加存储。",
    ]


def _interval(layout):
    lo, hi = layout["peak_bounds_B"]
    return f"{lo:,} B" if lo == hi else f"[{lo:,}, {hi:,}] B"


def analyze(case, max_pad=64, *, sector_bytes=DEFAULT_UNITS.sector_bytes,
            line_bytes=DEFAULT_UNITS.line_bytes):
    if case.get("target") is None:
        return _not_applicable(case)
    units = Granularity(sector_bytes, line_bytes)
    result = calculate(access_input(case, max_pad=max_pad, units=units))
    pad = result["pad"]
    matrix = Matrix(case["target"], *case["shape"], base=case.get("base", 0))
    launch = _launch(case, matrix)
    explicit = isinstance(launch, MaskedLaunch)
    if explicit:
        blocks = (chain.from_iterable(steps) for _, steps in launch.physical())
        geometry = masked(matrix, pad, blocks)
    else:
        geometry = rectangular(launch, matrix.name, pad)
    layouts = result["stability"]["layouts"]
    if units == DEFAULT_UNITS:
        for kind, flow in geometry["flows"].items():
            for layout, side in zip((layouts[0], layouts[-1]), ("baseline","candidate"), strict=True):
                for g,offset in (("32",0),("128",4)):
                    if flow[g][side]["touches"] != layout["six"][offset + (kind=="st")]:
                        raise ArithmeticError("四层与选值的单位重数投影不一致")
    values = " → ".join(_interval(x) for x in (layouts if pad else layouts[:1]))
    window = f"以 {line_bytes} B 行计算，覆盖全部目标读的窗口族，其峰值 Q 的界为 {values}。"
    if pad:
        layers = describe(geometry)
        layers[0] = f"目标 {matrix.name}，pad0 → pad{pad}。" + layers[0]
        layers[1] = (window if "ld" in geometry["flows"] else "目标仅写入。") + layers[1]
        layers[3] += f"按行分配额外占用 {pad*matrix.rows*matrix.element_bytes:,} B。"
    else:
        layers = _baseline_layers(matrix, geometry, window)
    layers[0] += "触及量按每个映射实例的单位贡献列示，未推定机器指令重数。"
    result.update(
        projection=dict(scope="scalar_maps", masked=explicit),
        window_model=result["stability"]["model"],
        peak_bounds_bytes=[x["peak_bounds_B"] for x in layouts],
        virtual_4k=geometry["virtual_4k"], geometry=geometry,
        reason="".join(result["access_proof"]["notes"]), layers=layers)
    return result
