"""Inputs shared by the web server, CLI and isolated CUDA workers."""
from functools import lru_cache
import json
import re

from . import __version__
from .launches import configure, describe, load_cases

VERSION = __version__
CATALOG = load_cases()
NAMES = {name.lower(): name for name in CATALOG}
INPUTS = {"preset", "rows", "width", "max_pad", "block", "grid", "base", "conditions"}


def presets():
    out = {}
    for name, c in CATALOG.items():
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
    if not isinstance(values, dict) or set(values) - INPUTS:
        raise ValueError("只能提交算子、矩阵尺寸、补量上限、基址和启动参数。")
    preset = values.get("preset")
    if not isinstance(preset, str) or preset.lower() not in NAMES:
        raise ValueError("请选择清单中的算子。")
    name = NAMES[preset.lower()]
    c = CATALOG[name]
    rows, width = c["shape"] or (None, None)
    dimensions = [values.get("rows", rows), values.get("width", width)]
    if c["target"]:
        rows, width = [integer(x, "矩阵尺寸") for x in dimensions]
    elif dimensions != [None, None]:
        raise ValueError("该阶段没有可调整的二维矩阵。")
    pad = integer(values.get("max_pad", 64), "补量上限", 0, 64)
    base = values.get("base", 0)
    if isinstance(base, str) and re.fullmatch("0[xX][0-9a-fA-F]{1,16}", base):
        base = int(base, 16)
    base = integer(base, "基址", 0, 2**64-1)
    if base % 4 or (rows and base + 4*rows*(width+pad) > 2**64):
        raise ValueError("矩阵基址须按 4 B 对齐，且分配范围不能溢出。")
    if live and base % 4096:
        raise ValueError("真机分配按 4 KiB 对齐。请将基址设为 0 或 4096 的倍数后重算。")
    block = xy(values.get("block", c["block"]), "block")
    grid = values.get("grid")
    if grid not in (None, ""):
        grid = xy(grid, "grid")
    else:
        grid = None
    case = dict(configure(c, rows, width, block, grid), base=base)
    params = dict(preset=name, rows=rows, width=width, base=base, max_pad=pad,
                  block=list(case["block"]), grid=list(case["grid"]))
    if "conditions" in values:
        from .layers import validate_conditions
        conditions = validate_conditions(values["conditions"])
        if conditions:
            params["conditions"] = conditions
    return case, params


@lru_cache(maxsize=48)
def _compute(canonical):
    from .analysis import analyze
    case, params = prepare(json.loads(canonical))
    from .layers import pre_run, static_report
    result = analyze(case, params["max_pad"])
    static_report(case, result, params.get("conditions", {}))
    if len(result["layers"]) != 4:
        raise RuntimeError("四层分析不完整。")
    return dict(**result, pre_run=pre_run(result), parameters=params,
                kernel=case["kernel"], target=case["target"],
                source=case["source"], source_sha256=case["sha256"], note=case.get("note", ""),
                version=VERSION, capacity_kib=89)


def analyze(values):
    _, params = prepare(values)
    # Cache only reproducible static calculations. Measurements are never reused.
    return _compute(json.dumps(params, sort_keys=True))
