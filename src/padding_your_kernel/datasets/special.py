"""Load Rodinia stages that need extra declarations, source files or inputs."""
import re
import struct

from ._source import function


_NO_PITCH = {
    "b+tree": ("cuda/b+tree/kernel/kernel_gpu_cuda.cu", "findK"),
    "bfs": ("cuda/bfs/kernel2.cu", "Kernel2"),
    "lavaMD": ("cuda/lavaMD/kernel/kernel_gpu_cuda.cu", "kernel_gpu_cuda"),
    "mummergpu": ("cuda/mummergpu/src/mummergpu_kernel.cu", "mummergpuKernel"),
    "nn": ("cuda/nn/nn_cuda.cu", "euclid"),
}


def _tree(header):
    declarations = ["#define DEFAULT_ORDER 256"]
    for key in ("knode", "record"):
        match = re.search(r"typedef struct " + key + r"\s*\{[^}]*\}\s*" + key + ";", header)
        if not match:
            raise ValueError(f"b+tree common.h missing {key}")
        declarations.append(match[0])
    return "\n".join(declarations)


def _mummer(source):
    def section(start, end):
        first = source.index(start)
        return source[first:source.index(end, first)]

    text = (
        "// 2026-12-17: adapted Rodinia mummergpu for single-query NVRTC execution without textures.\n"
        "#define FORWARD 0\n"
    )
    text += section("#ifdef  n__DEVICE_EMULATION__", "#if REORDER_TREE\ntexture")
    text += section("struct __align__(8) _MatchCoord", "#if TWO_LEVEL_CHILD_TREE\n#define CHILD_THRESH")
    text += section("#define MKI(", "__device__ char getRef")
    for key in ("getRef", "getNode", "getChildren", "set_result"):
        text += function(source, key, "__device__") + "\n"
    return text + "\n#define SET_RESULT set_result\n#define PRINTNODES(s,e)\n"


def _fp32(text, size):
    values = text.split()
    if len(values) != size:
        raise ValueError(f"myocyte expected {size} values, got {len(values)}")
    return [struct.unpack("<f", struct.pack("<f", float(value)))[0] for value in values]


def _myocyte(read):
    files = ["define.c"] + [name + "_2.cu" for name in (
        "kernel_fin", "kernel_ecc", "kernel_cam", "kernel", "embedded_fehlberg_7_8", "solver"
    )]
    source = "\n".join(read("cuda/myocyte/" + file) for file in files)
    reference = re.sub(r"//[^\n]*|#include <math\.h>", "", source)
    signature = "__global__ void solver_2"
    reference = reference.replace(signature, 'extern "C" ' + signature)
    code = re.sub(r'(extern "C" __global__ void solver_2\([^)]*)\)', r"\1,int pitch)", reference)
    code = code.replace("tid*(xmax+1)+k", "tid*pitch+k")
    if code.count("pitch") != 2:
        raise ValueError("myocyte solver_2 has an unexpected layout")
    return dict(code=code, reference=reference,
                start=_fp32(read("data/myocyte/y.txt"), 91),
                params=_fp32(read("data/myocyte/params.txt"), 16))


def _heartwall(source):
    points = {}
    for key, axis in (("R", "Row"), ("C", "Col")):
        pattern = r"common\.(?:endo|epi)" + axis + r"\[\s*\d+\]\s*=\s*(\d+)"
        values = [int(v) for v in re.findall(pattern, source)]
        if len(values) != 51 or min(values) <= 26 or max(values) >= 998:
            raise ValueError(f"heartwall invalid {axis} coordinates")
        points[key] = values
    return dict(points=points)


def special(name, read):
    """Read paths relative to Rodinia-3.1. Heartwall needs the main adapter too."""
    if name == "heartwall":
        return _heartwall(read("cuda/heartwall/main.cu"))
    if name == "myocyte":
        return _myocyte(read)
    if name not in _NO_PITCH:
        return None

    path, kernel = _NO_PITCH[name]
    source = read(path)
    if name == "b+tree":
        header = _tree(read("cuda/b+tree/common.h"))
    elif name == "lavaMD":
        text = read("cuda/lavaMD/main.h")
        end = "} dim_str;"
        header = text[:text.index(end) + len(end)]
    elif name == "mummergpu":
        header = _mummer(source)
    elif name == "bfs":
        header = "#define MAX_THREADS_PER_BLOCK 512"
    else:
        header = "struct LatLong {float lat,lng;};"
    return dict(code=header + '\nextern "C" ' + function(source, kernel) + "\n", reference=None)
