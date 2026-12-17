"""Apply pitch substitutions to a local Rodinia 3.1 source file."""
import re

from ._source import function
from .special import special


_BOUNDS = "#define IN_RANGE(x,a,b) ((x)>=(a)&&(x)<=(b))\n#define MIN(a,b) ((a)<=(b)?(a):(b))\n"
_PREFIX = {
    "cfd": "#define NVAR 5\n__constant__ float ff_variable[5]={1.4f,1.68f,0,0,3.508f};",
    "hybridsort": "#define DIVISIONS 1024\n#define BUCKET_BLOCK_MEMORY 1024",
    "backprop": "#define WIDTH 16\n#define HEIGHT 16",
    "lud": "#define BLOCK_SIZE 16",
    "nw": "#define BLOCK_SIZE 16",
    "srad": "#define BLOCK_SIZE 16",
    "hotspot": _BOUNDS + "#define BLOCK_SIZE 16",
    "pathfinder": _BOUNDS + "#define BLOCK_SIZE 256\n#define HALO 1",
    "streamcluster": "struct Point{float weight;float *coord;long assign;float cost;};",
    "particlefilter": "#define INT_MAX 2147483647",
    "dwt2d": "#define THREADS 256\ntypedef int T;",
    "heartwall": "#define NUMBER_THREADS 256\ntypedef float fp;",
}

# Only the selected allocation changes stride. Leave other operands untouched.
_EDITS = {
    "gaussian": [("a_cuda+Size", "a_cuda+pitch")],
    "hybridsort": [("d_prefixoffsets[i]", "d_prefixoffsets[(i/DIVISIONS)*pitch+tid]")],
    "lud": [("matrix_dim+offset", "pitch+offset"), ("+= matrix_dim", "+= pitch")],
    "backprop": [("( hid + 1 )", "pitch")],
    "hotspot3D": [("p[c]", "p[(c/nx)*pitch+i]")],
    "nw": [("referrence[index + cols * ty]",
            "referrence[(BLOCK_SIZE*b_index_y+1+ty)*pitch+BLOCK_SIZE*b_index_x+tx+1]")],
    "hotspot": [("power[index]", "power[pitch*loadYidx+loadXidx]")],
    "pathfinder": [("cols*(startStep+i)", "pitch*(startStep+i)")],
    "srad": [("C_cuda[index]", "C_cuda[(16*by+ty)*pitch+16*bx+tx]")],
    "streamcluster": [("tid, x, num, dim", "tid, x, pitch, dim")],
    "particlefilter": [("ind[i * countOnes", "ind[i * pitch"),
                       ("calcLikelihoodSum(I, ind, countOnes, i)", "calcLikelihoodSum(I, ind, countOnes, i,pitch)")],
    "huffman": [("tid * original_num_block_elements", "tid * pitch")],
    "dwt2d": [("storeComponents(d_r,", "storeComponents(d_r+(gX/1024)*(pitch-1024),")],
    "heartwall": [("&d_unique[bx].d_T[d_unique[bx].in_pointer]", "T+bx*51*pitch"),
                  ("d_unique[bx].d_tRowLoc", "tr"), ("d_unique[bx].d_tColLoc", "tc"),
                  ("d_unique[bx].d_Row", "R"), ("d_unique[bx].d_Col", "C"),
                  ("d_unique[bx].point_no", "bx"), ("d_common_change.frame_no", "0"),
                  ("d_common_change.d_frame", "frame"), ("d_common.no_frames", "20"),
                  ("d_common.in_elem", "2601"), ("col*d_common.in_rows+row", "col*pitch+row"),
                  ("d_common.in_rows", "51"), ("d_common.frame_rows", "1024")],
    "leukocyte": [("int pitch)", "cudaTextureObject_t t_img, int pitch)"),
                  ("tex1Dfetch(", "tex1Dfetch<float>("), ("dilated[(i * img_n)", "dilated[(i * pitch)")],
}


def _helpers(name, source):
    if name == "nw":
        return function(source, "maximum", "__device__").replace("__host__", "")
    if name == "streamcluster":
        return function(source, "d_dist", "__device__")
    if name == "dwt2d":
        offset = source.index("void storeComponents(int") - 12
        return function(source[offset:], "storeComponents", "__device__")
    if name == "particlefilter":
        names = ("dev_round_double", "d_randu", "d_randn", "calcLikelihoodSum")
        text = "\n".join(function(source, fn, "__device__") for fn in names)
        return text.replace("int numOnes, int index", "int numOnes, int index,int stride").replace(
            "index * numOnes", "index * stride")
    return ""


def rodinia(case, read):
    name = case["name"]
    extra = special(name, read) or {}
    if "code" in extra:
        return extra
    source = read(case["source"].split("/", 1)[1])
    prefix = _PREFIX.get(name, "")
    if name == "leukocyte":
        disk = ",".join(str(int(i*i + j*j <= 144)) for i in range(-12, 13) for j in range(-12, 13))
        prefix = "__constant__ float c_strel[625]={" + disk + "};"
    head = prefix + "\n" + _helpers(name, source) + '\nextern "C" '
    original = function(source, case["kernel"]).replace("__global__ static", "__global__")
    if name == "heartwall":
        # Only the first frame uses this flattened template layout.
        body = original.split("if(d_common_change.frame_no != 0)")[0] + "}"
        body = body.replace("kernel()", "kernel(float* frame,float* T,int* R,int* C,int* tr,int* tc,int pitch)")
    else:
        body = original.replace(")", ", int pitch)", 1)
    if name in ("cfd", "kmeans"):
        token = "nelr" if name == "cfd" else "nfeatures"
        pattern = r"\b" + re.escape(case["target"]) + r"\s*\[[^\]]+\]"
        body = re.sub(pattern, lambda m: re.sub(r"\b" + token + r"\b", "pitch", m[0]), body)
    else:
        for before, after in _EDITS[name]:
            if before not in body:
                raise ValueError(f"{name} 行距替换失败。")
            body = body.replace(before, after)
    if body.count("pitch") < 2:
        raise ValueError(f"{name} 未采用指定行距。")
    return dict(extra, code=head + body + "\n",
                reference=head + original if case["has_reference"] else None)
