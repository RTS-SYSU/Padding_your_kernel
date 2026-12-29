"""Trusted dataset stage descriptors and their permitted CUDA launches.

Launches come from metadata. CUDA code is loaded only by the worker. An HTTP
request can choose a stage and integer parameters only. Some kernels assume
exact coverage or use a block-size-dependent shared-memory mapping.
"""
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import re


# Upper bounds for interactive use, including the second GESUMMV matrix.
MAX_DIM = 8192
MAX_ELEMENTS = 32 * 1024 * 1024
MAX_X_THREADS = 1 << 20
MAX_XY_THREADS = 1 << 25
GUARD_WORDS = 4096  # shared with device.py, includes srad's edge prefetch

# The output index is a row; these five independent kernels support
# rectangular inputs after separating their row guard from the column loop.
_ROW_INPUT = {
    "MVT": "vy",
    "ATAX": "vx",
    "BICG": "vp",
    "GEMVER": "vx",
    "GESUMMV": "vx",
}
_GUARDED_1D = set(_ROW_INPUT) | {
    "ADI", "CORR", "COVAR", "GRAMSCHM", "LU", "gaussian", "kmeans",
}
# No bounds check on tid. Every thread must map to one valid element.
_EXACT_1D = {"cfd", "huffman", "hybridsort"}
_TILED = {
    "2DCONV", "2MM", "3DCONV", "3MM", "DOITGEN", "FDTD-2D", "GEMM",
    "JACOBI2D", "SYRK", "SYR2K", "hotspot3D",
}
_BLOCKS_1D = (128, 256, 512, 1024, 64, 32)
_BLOCKS_2D = ((32, 8), (16, 16), (16, 8), (8, 8), (32, 4), (32, 16), (64, 4))
_DUAL = {"SYRK", "SYR2K"}
_DUAL_MAX_SUM = 40
_RESIZABLE = set(_ROW_INPUT) | {"GRAMSCHM", "srad"}


@lru_cache(maxsize=1)
def _catalog():
    return json.loads(Path(__file__).with_name("catalog.json").read_bytes())


def load_cases():
    """Return an independent copy so callers cannot mutate launch metadata."""
    return deepcopy(_catalog())


def _ceil(n, d):
    return (n + d - 1) // d


def _extent(c):
    """Exclusive grid coverage, in execution coordinates, not target shape."""
    _, nx, _, ny = c["domain"]
    # Boundary cells outside the active domain are not output threads.
    # E.g. the last active coordinate of a 256-wide 3DCONV slice is 254.
    return [nx, ny]


def _policy(c):
    name = c["name"]
    axes = 1 if name in _GUARDED_1D or name in _EXACT_1D else 2 if name in _TILED else 0
    if name in _EXACT_1D or name in {"hotspot3D", "srad"}:
        rule = "exact"
    else:
        rule = "cover" if axes else "fixed"
    return dict(axes=axes, grid_rule=rule,
                extent=_extent(c) if rule != "fixed" else None,
                max_threads=MAX_X_THREADS if axes == 1 else MAX_XY_THREADS,
                block_sum=_DUAL_MAX_SUM if name in _DUAL else None)


def _stage_parameter(c):
    if c["name"] == "GRAMSCHM":
        return dict(key="k", label="当前列 k", default=c["args"][-1],
                    min=0, max=c["shape"][1] - 1)
    if c["name"] == "3DCONV":
        return dict(key="slice", label="切片 i", default=c["args"][-1],
                    min=1, max=c["args"][0] - 2)
    return None


def _launches(c):
    """Convenience examples only. They are not the custom launch allowlist."""
    name = c["name"]
    yield {"block": list(c["block"]), "grid": list(c["grid"])}
    if name in _GUARDED_1D or name in _EXACT_1D:
        count = c["domain"][1]
        for size in _BLOCKS_1D:
            if size == c["block"][0] or (name in _EXACT_1D and count % size):
                continue
            yield {"block": [size, 1], "grid": [_ceil(count, size), 1]}
    elif name in _TILED:
        nx, ny = _extent(c)
        for bx, by in _BLOCKS_2D:
            if [bx, by] == c["block"]:
                continue
            if name in _DUAL and bx + by > _DUAL_MAX_SUM:
                continue
            if name == "hotspot3D" and (nx % bx or ny % by):
                continue
            yield {"block": [bx, by], "grid": [_ceil(nx, bx), _ceil(ny, by)]}


def describe(case):
    """The original launch stays first. Share constraints with the editor."""
    name = case["name"]
    policy = _policy(case)
    if name == "srad":
        reason = ("共享内存固定为 16×16，边界判断要求每轴至少 2 个块。行列须为 16 的倍数，"
                  f"宽度至多 {GUARD_WORDS}，行数至多 {MAX_DIM}。Grid 随尺寸精确匹配。")
    elif name == "GRAMSCHM":
        reason = "单列归一化，行数须不小于宽度。列号从 0 开始，须小于宽度。Grid 覆盖所有行。"
    elif name in _ROW_INPUT:
        reason = "每个线程处理一行。Grid 至少覆盖所有行，可额外启动有边界保护的线程。"
    elif name in _GUARDED_1D:
        reason = "尺寸由数据集固定。可调整一维启动，Grid 至少覆盖有效域。"
    elif name in _EXACT_1D:
        reason = f"尺寸固定，核没有尾部越界检查。Block X 须整除 {case['domain'][1]:,}，Grid 自动精确覆盖。"
    elif name == "hotspot3D":
        reason = "每块处理多个平面，核没有尾部越界检查。Block X、Y 须分别整除平面宽度和高度。"
    elif name in _TILED:
        reason = "尺寸由数据集固定。可自定义二维 Block，Grid 需覆盖计算区域。"
        if name in _DUAL:
            reason += f"工具对双投影的分析要求 Block X + Y ≤ {_DUAL_MAX_SUM}。"
        if name == "3DCONV":
            reason += "每次只处理一个内部切片，首尾两片为边界。"
    elif case["target"] is None:
        reason = "没有独立矩阵行距，Padding 不适用。只支持原始配置和输出校验。"
    else:
        reason = "当前工具仅核验了原始线程映射和缓冲区，尺寸与启动配置固定。"
    if name in _RESIZABLE and name != "srad":
        reason += f"行列各至多 {MAX_DIM}，总元素数至多 {MAX_ELEMENTS:,}。"
    return dict(launches=list(_launches(case)), resizable=name in _RESIZABLE,
                custom_launch=bool(policy["axes"]), policy=policy,
                stage_parameter=_stage_parameter(case),
                min_dim=32 if name == "srad" else 1, step=16 if name == "srad" else 1,
                max_width=GUARD_WORDS if name == "srad" else MAX_DIM,
                max_dim=MAX_DIM, max_elements=MAX_ELEMENTS, reason=reason)


def _pair(value, label):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(type(v) is not int or v < 1 for v in value)):
        raise ValueError(f"{label} 的两个维度必须是正整数。")
    return list(value)


def _row_source(source, rows, width, name):
    """Specialize only the catalog's PolyBench dimension constants.

    MVT/GEMVER/GESUMMV use N for both the row guard and the inner loop.
    Keep N for the guard and switch the column loop and *unpadded* stride
    (including GESUMMV's B) to NY. ATAX/BICG already separate NX and NY.
    """
    head, body = source.split('extern "C"', 1)
    if name == "GRAMSCHM":
        # Both the reference and pitched kernels index q and r with NJ.
        # Only the guard uses NI. Both macro pairs must be present.
        def gram_dimension(match):
            return match[1] + str(rows if match[2] == "NI" else width)
        head, count = re.subn(r"(?m)^(#define (?:_PB_)?(NI|NJ) )\d+\b", gram_dimension, head)
        if count != 4:
            raise ValueError("核模板的 NI、NJ 维度与预期不符。")
        return head + 'extern "C"' + body

    def dimension(match):
        return match[1] + str(width if match[2] == "NY" else rows)
    head = re.sub(r"(?m)^(#define (?:_PB_)?(NX|NY|N) )\d+\b", dimension, head)
    if name in ("MVT", "GEMVER", "GESUMMV"):
        body, count = re.subn(r"(\bj\s*<\s*)(_PB_)?N\b", r"\1\2NY", body)
        if count != 1:
            raise ValueError("核模板的列循环与预期不符。")
        body = re.sub(r"(\bi\s*\*\s*)N\b", r"\1NY", body)
    return head + 'extern "C"' + body


def _reshape(c, rows, width):
    if c["shape"] is None:
        if rows is not None or width is not None:
            raise ValueError("此阶段没有可编辑的二维矩阵。")
        return
    rows = c["shape"][0] if rows is None else rows
    width = c["shape"][1] if width is None else width
    shape = _pair([rows, width], "矩阵")
    if shape == c["shape"]:
        return
    name = c["name"]
    if name not in _RESIZABLE:
        raise ValueError("此算子只支持数据集中的原始矩阵尺寸。")
    if max(shape) > MAX_DIM or rows * width > MAX_ELEMENTS:
        raise ValueError(f"行列数各不超过 {MAX_DIM}，总元素数不超过 {MAX_ELEMENTS}。")
    c["shape"] = shape
    if name == "srad":
        # Opposite edges use if / else if. A one-block axis would apply
        # only the first correction. J also prefetches one row on each side.
        if min(shape) < 32 or width % 16 or rows % 16 or width > GUARD_WORDS:
            raise ValueError(f"srad 行列须为 16 的倍数且至少为 32，边界预读要求宽度 ≤ {GUARD_WORDS}。")
        c["domain"] = [0, width, 0, rows]
        c["args"][-3:-1] = [width, rows]
        for key in c["buffers"]:
            c["buffers"][key] = shape.copy() if key == c["target"] else width * rows
        return
    c["domain"] = [0, rows, 0, 1]
    c["buffers"][c["target"]] = shape.copy()
    if name == "GRAMSCHM":
        if rows < width:
            raise ValueError("GRAMSCHM 的薄 QR 输入要求行数不小于宽度。")
        c["args"][:2] = shape
        c["buffers"].update(q=rows * width, r=width * width)
        return
    c["ops"][0][0] = width
    c["buffers"][_ROW_INPUT[name]] = width
    for key in c["outputs"]:
        c["buffers"][key] = rows
    if name == "GESUMMV":
        c["buffers"]["B"] = rows * width
    if name == "BICG":
        c["args"][:2] = shape
    if name in ("GEMVER", "GESUMMV"):
        c["args"][0] = rows


def with_sources(case, root=None):
    """Load original sources only after validating the requested shape and launch."""
    from .datasets import extract
    name = case["name"]
    original = _catalog()[name]
    sources = extract(original, root)
    if original["shape"] != case["shape"] and name != "srad":
        rows, width = case["shape"]
        for key in ("code", "reference"):
            sources[key] = _row_source(sources[key], rows, width, name)
    return dict(case, **sources)


def _set_position(c, k, slice_index):
    """Specialize both the live argument and the corresponding coordinate."""
    for key, value in (("k", k), ("slice", slice_index)):
        if value is None:
            continue
        param = _stage_parameter(c)
        if not param or key != param["key"]:
            raise ValueError(f"{c['name']} 不支持参数 {key}。")
        if type(value) is not int or not param["min"] <= value <= param["max"]:
            raise ValueError(f"{param['label']} 须为 {param['min']} 到 {param['max']} 之间的整数。")
        c["args"][-1] = value
        if key == "k":
            c["ops"][0][1][2] = value
            c["note"] = f"k={value}"
        else:
            c["ops"][0][1][3] = value * c["args"][1]
            if value != param["default"]:
                c["note"] = f"内部切片 i={value}"


def _resolve_grid(c, block, grid, original):
    policy = _policy(c)
    axes = policy["axes"]
    if axes == 0 and block != c["block"]:
        raise ValueError(f"该阶段的 Block 固定为 {c['block'][0]} × {c['block'][1]}。")
    if policy["grid_rule"] == "fixed":
        if grid is not None and grid != c["grid"]:
            raise ValueError("该阶段仅支持原始 Grid。")
        return c["grid"]
    if axes == 1 and (block[1] != 1 or (grid and grid[1] != 1)):
        raise ValueError("该阶段只能用一维线程块与网格。")
    if policy["block_sum"] and sum(block) > policy["block_sum"]:
        raise ValueError(f"当前工具的双投影分析要求 Block X + Y ≤ {_DUAL_MAX_SUM}。")
    nx, ny = policy["extent"]
    bx, by = block
    needed = [_ceil(nx, bx), _ceil(ny, by)]
    if policy["grid_rule"] == "exact":
        if nx % bx or ny % by:
            raise ValueError(f"核无尾部保护，Block 须逐轴整除 {nx} × {ny}。")
        if grid and grid != needed:
            raise ValueError(f"须精确覆盖，Grid 应为 {needed[0]} × {needed[1]}。")
    if grid is None:
        # Dataset overlaunch (kmeans) survives a round trip. Request the
        # minimum explicitly to opt into automatic coverage for that block.
        grid = c["grid"] if original else needed
    if grid[0] < needed[0] or grid[1] < needed[1]:
        raise ValueError(f"Grid 覆盖不足，X 至少为 {needed[0]}，Y 至少为 {needed[1]}。")
    if grid[1] > 65535 or grid[0] * grid[1] * bx * by > policy["max_threads"]:
        raise ValueError(f"Grid Y 至多 65535，工作台总线程数上限为 {policy['max_threads']:,}。")
    return grid


def configure(case, rows=None, width=None, block=None, grid=None, *, k=None, slice_index=None):
    """Return a new, bounds-checked catalog recipe for analysis and execution."""
    name = case.get("name") if isinstance(case, dict) else None
    if not isinstance(name, str) or name not in _catalog():
        raise ValueError("未知的数据集算子。")
    c = deepcopy(_catalog()[name])
    original_shape = c["shape"]
    _reshape(c, rows, width)
    _set_position(c, k, slice_index)
    block = _pair(c["block"] if block is None else block, "block")
    if block[0] * block[1] > 1024:
        raise ValueError("每个线程块最多 1024 个线程。")
    if grid is not None:
        grid = _pair(grid, "grid")
    grid = _resolve_grid(c, block, grid, c["shape"] == original_shape and block == c["block"])
    c.update(block=block, grid=grid)
    return c
