"""Inputs shared by the web server, CLI and isolated CUDA workers."""
from functools import lru_cache
import re

from . import __version__
from ._core.parametric import DEFAULT_UNITS, Granularity
from .launches import configure, describe, load_cases

VERSION = __version__
INPUTS = {"preset", "rows", "width", "max_pad", "block", "grid", "base", "conditions",
          "sector_bytes", "line_bytes", "k", "slice"}


@lru_cache(maxsize=1)
def _catalog():
    cases = load_cases()
    return cases, {name.lower(): name for name in cases}


def __getattr__(key):
    # Keep the public metadata imports lazy for access-only installations.
    if key in ("CATALOG", "NAMES"):
        return _catalog()[int(key == "NAMES")]
    raise AttributeError(key)


def presets():
    out = {}
    for name, c in _catalog()[0].items():
        spec = describe(c)
        rows, width = c["shape"] or (None, None)
        out[name] = dict(**spec, kernel=c["kernel"], target=c["target"], rows=rows,
                         width=width, suite="Rodinia" if c["tree"] == "R" else "PolyBench/GPU",
                         dtype=c.get("dtype"), note=c.get("note", ""),
                         source=c.get("source", ""))
    return out


def integer(value, field, lo=1, hi=2**31-1):
    if isinstance(value, str) and re.fullmatch("[0-9]{1,20}", value):
        value = int(value)
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{field} 必须是 {lo} 到 {hi} 之间的整数。")
    return value


def xy(value, field):
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"{field} 必须包含两个维度。")
        return [integer(v, field) for v in value]
    return [integer(value, field), 1]


def prepare(values, *, live=False):
    if isinstance(values, dict) and ("accesses" in values or "matrix" in values):
        raise ValueError("自定义访存表达式仅支持静态选值，不能提交给真机任务或混入预设。")
    if not isinstance(values, dict) or set(values) - INPUTS:
        raise ValueError("只能提交算子、矩阵尺寸、阶段参数、补量上限、基址、启动参数、选值粒度和四层解释条件。")
    cases, names = _catalog()
    preset = values.get("preset")
    if not isinstance(preset, str) or preset.lower() not in names:
        raise ValueError("请选择清单中的算子。")
    name = names[preset.lower()]
    c = cases[name]
    rows, width = c["shape"] or (None, None)
    dimensions = [values.get("rows", rows), values.get("width", width)]
    if c["target"]:
        rows, width = [integer(x, "矩阵尺寸") for x in dimensions]
    elif dimensions != [None, None]:
        raise ValueError("该阶段没有可调整的二维矩阵。")
    pad = integer(values.get("max_pad", 64), "补量上限", 0, 64)
    sector = integer(values.get("sector_bytes", DEFAULT_UNITS.sector_bytes), "选值扇区大小")
    line = integer(values.get("line_bytes", DEFAULT_UNITS.line_bytes), "选值缓存行大小")
    # Every target in the workbench catalogue uses four-byte elements.
    try:
        units = Granularity(sector, line)
        units.validate(4, line)
    except ValueError as exc:
        raise ValueError("选值扇区须为 4 B 的整数倍，缓存行须为扇区的整数倍。") from exc
    base = values.get("base", 0)
    if isinstance(base, str) and re.fullmatch("0[xX][0-9a-fA-F]{1,16}", base):
        base = int(base, 16)
    base = integer(base, "基址", 0, 2**64-1)
    if base % 4 or (rows and base + 4*rows*(width+pad) > 2**64):
        raise ValueError("矩阵基址须按 4 B 对齐，且分配范围不能溢出。")
    if live and 4096 % line:
        raise ValueError("真机分配只保证 4 KiB 对齐。请用能整除该对齐量的行大小执行配对。")
    if live and base % 4096:
        raise ValueError("真机分配按 4 KiB 对齐。请将基址设为 0 或 4096 的倍数后重算。")
    block = xy(values.get("block", c["block"]), "block")
    grid = values.get("grid")
    if grid not in (None, ""):
        grid = xy(grid, "grid")
    else:
        grid = None
    k = integer(values["k"], "当前列 k", 0) if "k" in values else None
    plane = integer(values["slice"], "切片 i") if "slice" in values else None
    case = dict(configure(c, rows, width, block, grid, k=k, slice_index=plane), base=base)
    params = dict(preset=name, rows=rows, width=width, base=base, max_pad=pad,
                  block=list(case["block"]), grid=list(case["grid"]))
    if name == "GRAMSCHM":
        params["k"] = case["args"][-1]
    elif name == "3DCONV":
        params["slice"] = case["args"][-1]
    if units != DEFAULT_UNITS:
        params.update(sector_bytes=units.sector_bytes, line_bytes=units.line_bytes)
    if "conditions" in values:
        from .layers import validate_conditions
        conditions = validate_conditions(values["conditions"])
        if conditions:
            params["conditions"] = conditions
    return case, params


def _compute(case, params):
    from .analysis import analyze
    from .layers import static_report
    result = analyze(case, params["max_pad"],
                     sector_bytes=params.get("sector_bytes", DEFAULT_UNITS.sector_bytes),
                     line_bytes=params.get("line_bytes", DEFAULT_UNITS.line_bytes))
    static_report(case, result, params.get("conditions", {}))
    if len(result["layers"]) != 4:
        raise RuntimeError("四层分析不完整。")
    return dict(**result, parameters=params,
                kernel=case["kernel"], target=case["target"],
                source=case["source"], source_sha256=case["sha256"], note=case.get("note", ""),
                version=VERSION)


def export_accesses(values):
    """A preset is only an adapter from an allowed launch to plain coordinates."""
    from .expression import access_input
    case, params = prepare(values)
    if case["target"] is None:
        raise ValueError("该阶段没有可独立调整的目标行距。")
    units = Granularity(params.get("sector_bytes", DEFAULT_UNITS.sector_bytes),
                        params.get("line_bytes", DEFAULT_UNITS.line_bytes))
    return access_input(case, max_pad=params["max_pad"], units=units)


def is_expression(values):
    return isinstance(values, dict) and ("accesses" in values or "matrix" in values)


def analyze(values):
    if is_expression(values):
        from .expression import calculate
        return dict(calculate(values), version=VERSION)
    return _compute(*prepare(values))
