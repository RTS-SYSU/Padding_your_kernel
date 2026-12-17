"""Extract a single PolyBench/GPU CUDA stage from the local source file."""
import re

from ._source import function


# The stride macro depends on the selected operand, even for square inputs.
_STRIDE = {
    "2DCONV": "NJ", "2MM": "NJ", "3DCONV": "NK", "3MM": "NJ", "ADI": "N",
    "ATAX": "NY", "BICG": "NY", "CORR": "M", "COVAR": "M", "DOITGEN": "NP",
    "FDTD-2D": "NY", "GEMM": "NJ", "GEMVER": "N", "GESUMMV": "N",
    "GRAMSCHM": "NJ", "JACOBI2D": "N", "LU": "N", "MVT": "N",
    "SYR2K": "NJ", "SYRK": "NJ",
}


def polybench(case, source):
    """Use the original stage as the reference, then add one pitch argument."""
    name = case["name"]
    body = function(source, case["kernel"])
    header = "typedef float DATA_TYPE;\n"
    if name == "JACOBI1D":
        length = case["grid"][0] * case["block"][0]
        return {"code": header + f'#define _PB_N {length}\nextern "C" {body}\n'}

    size = case["shape"][1]
    for key in "N M NX NY NI NJ NK NL NM NQ NP NR".split():
        header += f"#define {key} {size}\n#define _PB_{key} {size}\n"
    # CORR uses the single-precision variant of the normalization macro.
    header += "#define FLOAT_N 3214212.01" + ("f" if name == "CORR" else "")
    header += '\n\n\nextern "C" '
    stride = re.compile(r"\b" + _STRIDE[name] + r"\b")
    subscript = r"\b" + re.escape(case["target"]) + r"\s*\[[^\]]+\]"
    pitched = re.sub(subscript, lambda m: stride.sub("pitch", m[0]), body)
    if pitched == body:
        raise ValueError(f"{name} 的目标矩阵下标与预期不符。")
    pitched = pitched.replace(")", ", int pitch)", 1)
    return {"code": header + pitched + "\n", "reference": header + body}
