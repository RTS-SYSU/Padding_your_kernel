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


@lru_cache(maxsize=1)
def _catalog():
    return json.loads(Path(__file__).with_name("catalog.json").read_bytes())


def load_cases():
    """Return an independent copy so callers cannot mutate launch metadata."""
    return deepcopy(_catalog())


def _ceil(n, d):
    return (n + d - 1) // d


def _launches(c):
    name = c["name"]
    yield {"block": list(c["block"]), "grid": list(c["grid"])}
    if name in _GUARDED_1D or name in _EXACT_1D:
        count = c["domain"][1]
        for size in _BLOCKS_1D:
            if size == c["block"][0] or (name in _EXACT_1D and count % size):
                continue
            yield {"block": [size, 1], "grid": [_ceil(count, size), 1]}
    elif name in _TILED:
        # Convolution/Jacobi exclude the outside row and column in the
        # model's active rectangle. 3DCONV launches one 2-D slice.
        _, nx, _, ny = c["domain"]
        if name in ("2DCONV", "3DCONV", "JACOBI2D"):
            nx += 1
            ny += 1
        for bx, by in _BLOCKS_2D:
            if [bx, by] == c["block"]:
                continue
            # The two-projection SYRK capacity bound uses bx + by <= 40.
            if name in ("SYRK", "SYR2K") and bx + by > 40:
                continue
            if name == "hotspot3D" and (nx % bx or ny % by):
                continue
            yield {"block": [bx, by], "grid": [_ceil(nx, bx), _ceil(ny, by)]}


def describe(case):
    """Only expose shape and launch options compatible with the stage."""
    name = case["name"]
    resizable = name in _ROW_INPUT
    custom = name in _GUARDED_1D
    if resizable:
        reason = ("每个线程处理一行，网格需覆盖所有行。可改行列数，各不超过 "
                  f"{MAX_DIM}，总元素数不超过 {MAX_ELEMENTS:,}。")
    elif custom:
        reason = "固定数据集尺寸。可调整一维启动，网格需覆盖整个有效域。"
    elif name in _EXACT_1D:
        reason = "该核没有尾部越界检查，仅提供线程数恰好覆盖数据的启动。"
    elif name in _TILED:
        reason = "固定数据集尺寸。可选择二维线程块，网格按有效计算区域匹配。"
    elif case["target"] is None:
        reason = "该阶段没有独立矩阵行距。使用原始配置检查执行和输出。"
    else:
        reason = "此阶段的线程映射和缓冲区按原启动定义，仅提供已核验配置。"
    return dict(launches=list(_launches(case)), resizable=resizable, custom_launch=custom,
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
    if name not in _ROW_INPUT:
        raise ValueError("此算子只支持数据集中的原始矩阵尺寸。")
    if max(shape) > MAX_DIM or rows * width > MAX_ELEMENTS:
        raise ValueError(f"行列数各不超过 {MAX_DIM}，总元素数不超过 {MAX_ELEMENTS}。")
    c["shape"] = shape
    c["domain"] = [0, rows, 0, 1]
    c["ops"][0][0] = width
    c["buffers"][c["target"]] = shape.copy()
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
    if original["shape"] != case["shape"]:
        rows, width = case["shape"]
        for key in ("code", "reference"):
            sources[key] = _row_source(sources[key], rows, width, name)
    return dict(case, **sources)


def configure(case, rows=None, width=None, block=None, grid=None):
    """Return a new, bounds-checked catalog recipe for analysis and execution."""
    name = case.get("name") if isinstance(case, dict) else None
    if not isinstance(name, str) or name not in _catalog():
        raise ValueError("未知的数据集算子。")
    c = deepcopy(_catalog()[name])
    original_shape = c["shape"]
    _reshape(c, rows, width)
    block = _pair(c["block"] if block is None else block, "block")
    if block[0] * block[1] > 1024:
        raise ValueError("每个线程块最多 1024 个线程。")
    if grid is not None:
        grid = _pair(grid, "grid")
    if name in _GUARDED_1D:
        needed = _ceil(c["domain"][1], block[0])
        if grid is None:
            # Preserve a dataset's original overlaunch (e.g. kmeans).
            grid = c["grid"] if c["shape"] == original_shape and block == c["block"] else [needed, 1]
        if block[1] != 1 or grid[1] != 1:
            raise ValueError("该阶段只能用一维线程块与网格。")
        if grid[0] < needed:
            raise ValueError(f"网格未覆盖有效域，至少需要 {needed} 个线程块。")
        if grid[0] * block[0] > MAX_X_THREADS:
            raise ValueError(f"一维启动总线程数不能超过 {MAX_X_THREADS}。")
    else:
        valid = next((v for v in _launches(c) if v["block"] == block), None)
        if valid is None or (grid is not None and grid != valid["grid"]):
            raise ValueError("该启动与数据集的线程映射不符，请选择提供的预设。")
        grid = valid["grid"]
    c.update(block=block, grid=grid)
    return c
