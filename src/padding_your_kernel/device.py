"""Execute one trusted catalog case in a fresh process.

The caller supplies a validated, server-side case, never user-provided CUDA
source. A nonzero candidate gets eight paired rounds, three events per layout.
Only the target kernel falls between the events.
"""

import ctypes as ct
from hashlib import sha256
import math
import random

import numpy as np

from .cuda_driver import Driver, i32, ptr, u64
from .launches import GUARD_WORDS as GUARD


MAGIC = 0x53AE21C7
SCRUB = 128 << 20
SCRUBBER = ('extern "C" __global__ void scrub(unsigned *x,unsigned v)'
            '{int i=blockIdx.x*256+threadIdx.x; x[i]=v+i;}')


def _check(ok, where):
    if not ok:
        raise RuntimeError(f"CUDA 结果校验失败：{where}")


def _initial(c, seed):
    """Exactly the retained input generator, treating storage as words."""
    name = c["name"]
    gen = np.random.default_rng(seed)
    vals = {}
    for key, shape in c["buffers"].items():
        n = shape if isinstance(shape, int) else math.prod(shape)
        if c["dtype"] == "f4":
            v = gen.random(n, dtype=np.float32)*0.25 + 0.125
        else:
            v = gen.integers(1, 10, n, dtype=c["dtype"])
        vals[key] = v.view(np.uint32)

    def replace(key, values, dtype):
        a = np.ascontiguousarray(values, dtype=dtype).view("u4").ravel()
        _check(a.size == vals[key].size, key)
        vals[key] = a

    if name == "ADI":
        vals["B"].view("f4")[:] += 4
    elif name == "lud":
        vals["m"].view("f4").reshape(256, 256).flat[::257] += 16
    elif name == "huffman":
        vals["out"].fill(0)
        vals["size"].fill(4096)
        replace("pos", np.arange(1024)*4096 + 1, "u4")
        vals["srcData"][:] = gen.integers(0, 2**32, 262144, dtype="u4")
    elif name == "streamcluster":
        v = vals["points"].reshape(-1, 6)
        v.fill(0)
        v[:, 0].view("f4")[:] = 1.
        v[:, 5].view("f4")[:] = 4.
        for key in ("centers", "switch", "work"):
            vals[key].fill(0)
    elif name == "particlefilter":
        for key in ("X", "Y", "xj", "yj", "CDF", "like", "u", "weights", "sums"):
            vals[key].view("f8").fill(64. if key in ("xj", "yj") else 0.)
        vals["I"].view("u1")[:] = gen.integers(145, 184, 163840, dtype="u1")
        replace("seed", np.arange(1000) + seed, "i4")
        replace("objxy", [(a, b) for a in range(-4, 5) for b in range(-4, 5)
                         if a*a + b*b < 25], "i4")
    elif name == "heartwall":
        for key in ("R", "C"):
            coords = c["points"][key]
            _check(min(coords) > 26 and max(coords) < 998, key)
            replace(key, coords, "i4")
    return vals


def _timed(driver, events, kernel, args, c):
    if events is None:
        kernel.launch(args, c["grid"], c["block"])
        driver.sync()
        return None
    start, stop = events
    driver.call("cuEventRecord", (ptr, ptr), start, None)
    kernel.launch(args, c["grid"], c["block"])
    driver.call("cuEventRecord", (ptr, ptr), stop, None)
    driver.call("cuEventSynchronize", (ptr,), stop)
    ms = ct.c_float()
    driver.call("cuEventElapsedTime", (ptr, ptr, ptr), ct.byref(ms), start, stop)
    _check(math.isfinite(ms.value) and ms.value >= 0, "event")
    return ms.value * 1000


def _validate_initial(c, key, values, original):
    name = c["name"]
    if key not in c["outputs"]:
        _check(np.array_equal(original, values), f"{name}/{key} 输入发生变化")
        return
    _check(not np.array_equal(original, values), f"{name}/{key} 未产生输出")
    if name == "particlefilter":
        if key == "ind":
            _check(np.all((values > 0) & (values < 163840)), "particlefilter/ind")
        elif key != "seed":
            _check(np.isfinite(values.view("f8")).all(), key)
    elif c["dtype"] == "f4" and name not in ("heartwall", "streamcluster"):
        _check(np.isfinite(values.view("f4")).all(), f"{name}/{key}")


def _matrix_setup(g, events, c, layouts, record):
    """One allocation and reference for the approved layouts in this process."""
    rows, width = c["shape"]
    pad = max(layouts)
    target = c["target"]
    name = c["name"]
    _check(0 < rows*(width + pad) < 2**31, "矩阵物理跨度")
    scrub = g.compile(SCRUBBER, "scrub")
    trash = g.alloc(SCRUB)
    kernel = g.compile(c["code"], c["kernel"])
    ref = g.compile(c["reference"], c["kernel"]) if c.get("reference") else None
    record.update(cubin=kernel.digest, original=ref.digest if ref else None)
    arrays = _initial(c, record["seed"])
    record["input_sha256"] = {key: sha256(values).hexdigest() for key, values in arrays.items()}
    dev, sizes, reset = {}, {}, {}
    for key, array in arrays.items():
        size = rows*(width + pad) if key == target else array.size
        sizes[key] = size
        mem = g.alloc(4*(size + 2*GUARD) + 4096)
        dev[key] = ((mem+4095)//4096)*4096 + 4*GUARD
        full = np.full(size+2*GUARD, MAGIC, "u4")
        for p in layouts if key == target else [0]:
            if key == target:
                full[GUARD:-GUARD].fill(MAGIC)
                logical = full[GUARD:GUARD+rows*(width+p)].reshape(rows, width+p)
                logical[:, :width] = array.reshape(rows, width)
            else:
                full[GUARD:-GUARD] = array
            if key == target or key in c["outputs"]:
                backing = g.alloc(full.nbytes)
                g.write(backing, full)
                reset[key, p] = backing, full.nbytes
            else:
                g.write(dev[key]-4*GUARD, full)

    record["bases"] = dev.copy()
    if name == "leukocyte":
        dev["texture"] = g.texture(dev["image"], arrays["image"].nbytes)
    args = [u64(dev[k]) if isinstance(k, str) else
            ct.c_float(k) if isinstance(k, float) else i32(k) for k in c["args"]]
    expected = {}

    def launch(p, raw=False, *, setup=None):
        for key in dict.fromkeys([target, *c["outputs"]]):
            g.copy(dev[key]-4*GUARD, *reset[key, p if key == target else 0])
        scrub.launch([u64(trash), i32(record["checks"])], [SCRUB//1024, 1], [256, 1])
        g.sync()
        us = _timed(g, events, ref if raw else kernel,
                    args if raw else [*args, i32(width+p)], setup or c)
        for key, array in arrays.items():
            d = dev[key]
            if key != target and key not in c["outputs"]:
                if record["checks"] == 0:
                    _check(np.all(g.read(d-4*GUARD, GUARD, "u4") == MAGIC), key)
                    _check(np.all(g.read(d+4*sizes[key], GUARD, "u4") == MAGIC), key)
                continue
            full = g.read(d-4*GUARD, sizes[key]+2*GUARD, "u4")
            end = rows*(width+p) if key == target else sizes[key]
            _check(np.all(full[:GUARD] == MAGIC) and np.all(full[GUARD+end:] == MAGIC),
                   f"{name}/{key} 边界 pad{p}")
            values = full[GUARD:GUARD+end]
            if key == target:
                tab = values.reshape(rows, width+p)
                _check(np.all(tab[:, width:] == MAGIC), f"{key} 行尾 pad{p}")
                values = tab[:, :width].ravel()
            if key not in expected:
                _check(p == 0, "基准顺序")
                _validate_initial(c, key, values, array)
                expected[key] = values.copy()
            _check(np.array_equal(values, expected[key]), f"{name}/{key} 输出不匹配 pad{p}")
        record["checks"] += 1
        return us

    return launch, expected


def _matrix(g, events, c, pad, record, profile_order=None):
    layouts = [0,pad] if pad else [0]
    launch,expected = _matrix_setup(g,events,c,layouts,record)
    if record["original"]:
        launch(0, raw=True)
    elif profile_order and profile_order[0] != 0:
        # Establish expected output even for the four stages with no reference.
        # This extra pad0 launch is excluded by the profiler's filtered skip.
        launch(0)
    record["warmup"] = {str(p): launch(p) for p in (profile_order or layouts)}
    record["output"] = {k: sha256(expected[k]).hexdigest() for k in c["outputs"]}
    if pad and profile_order is None:
        order = [False, True]*4
        random.Random(record["seed"]).shuffle(order)
        for reverse in order:
            pair = layouts[::-1] if reverse else layouts
            times = {str(p): [launch(p) for _ in range(3)] for p in pair}
            record["events"].append(dict(order=pair, us=times))


def _myocyte(g, events, c, record):
    arrays = [np.zeros((32, n), dtype="f4") for n in (2, 182, 18, 3, 91, 91, 91, 91, 13*91)]
    arrays[1][:, :91] = c["start"]
    # The upstream file reader repeats the last temporary on two EOFs.
    arrays[2][:] = np.pad(np.array(c["params"], dtype="f4"), (0, 2), mode="edge")
    bases = [g.alloc(a.nbytes + 12288) for a in arrays]
    dev = [(p+4095)//4096*4096+4096 for p in bases]
    args = [i32(32), i32(1)] + [u64(d) for d in dev]
    for key in ("reference", "code"):
        kernel = g.compile(c[key], c["kernel"])
        for d, a in zip(dev, arrays):
            g.write(d-4096, np.pad(a.ravel(), 1024, constant_values=-731.25))
        raw = key == "reference"
        us = _timed(g, events, kernel, args if raw else [*args, i32(2)], c)
        values = []
        for d, a in zip(dev, arrays):
            full = g.read(d-4096, a.size+2048, "f4")
            _check(np.all(full[:1024] == -731.25) and np.all(full[-1024:] == -731.25),
                   "myocyte 边界")
            values.append(full[1024:-1024].reshape(a.shape))
        for v in values[:2]:
            _check(np.isfinite(v).all() and np.all(v == v[0]), "myocyte 多任务一致性")
        _check(np.all(values[0][:, 1] >= 1) and np.any(values[1][:, 91:] != 0), "myocyte")
        hashes = [sha256(a).hexdigest() for a in values]
        if raw:
            record.update(original=kernel.digest, output=hashes)
        else:
            _check(hashes == record["output"], "myocyte 与原始布局的比对")
            record.update(cubin=kernel.digest, warmup={"0": us})
        record["checks"] += 1


def _example(name):
    """Inputs and independent references for stages with no matrix pitch."""
    z = np.zeros
    if name == "JACOBI1D":
        x = np.arange(4096, dtype="f4")
        y = (x.astype("f8")*3*0.33333).astype("f4")
        y[[0, -1]] = 0
        return [i32(4096), x, z(4096, "f4")], {2: y}
    if name == "nn":
        xy = np.array([[3., 4.], [5., 12.], [8., 15.]], "f4")
        return [xy, z(3, "f4"), i32(3), ct.c_float(0), ct.c_float(0)], {1: [5., 13., 17.]}
    if name == "bfs":
        mask = z(512, "u1")
        mask[41] = 1
        return ([z(512, "u1"), mask, z(512, "u1"), z(1, "u1"), i32(512)],
                {0: mask, 1: z(512, "u1"), 2: mask, 3: [1]})
    if name == "b+tree":
        tree = z((2, 517), "i4")
        tree[0, 1:258] = 1
        tree[1, 1:258] = np.arange(257)
        tree[:, 258:515] = np.arange(257)
        tree[1, 515] = 1
        tree[:, 516] = 255
        args = [ct.c_long(1), tree, ct.c_long(2), np.arange(257, dtype="i4")+10,
                z(1, "i4"), z(1, "i4"), np.array([7], "i4"), z(1, "i4")]
        return args, {7: [17]}
    if name == "lavaMD":
        pos = z((100, 4), "f8")
        pos[:, 0] = 0.5
        pos[:, 1] = 1.
        expected = pos*0
        expected[:, 0] = 100.
        dims = (i32*9)(0, 0, 0, 1, 1, 544, 100, 3200, 800)
        args = [ct.c_double(0.5), dims, z(136, "i4"), pos, np.ones(100, "f8"), z((100, 4), "f8")]
        return args, {5: expected}
    if name == "mummergpu":
        nodes = z((3, 16), "u1")
        nodes[2, 6] = nodes[2, 9] = 1
        children = z((3, 16), "u1")
        children[1, 0] = 2
        word = np.array([113, 65, 0], "u1")
        args = [z(2, "i4"), word, nodes, children, word.copy(), z(1, "i4"),
                np.ones(1, "i4"), i32(1), i32(1)]
        return args, {0: [2, 1]}
    raise ValueError(f"未定义原布局输入 {name}")


def _no_pitch(g, events, c, record):
    args, expected = _example(c["name"])
    kernel = g.compile(c["code"], c["kernel"])
    params, allocated = [], {}
    for i, v in enumerate(args):
        if isinstance(v, np.ndarray):
            a = np.pad(v.ravel().view("u1"), 256, constant_values=211)
            d = g.alloc(a.nbytes)
            g.write(d, a)
            allocated[i] = d
            params.append(u64(d+256))
        else:
            params.append(v)
    us = _timed(g, events, kernel, params, c)
    outputs = {}
    for i, d in allocated.items():
        orig = args[i]
        raw = g.read(d, orig.nbytes+512, "u1")
        _check((raw[:256] == 211).all() and (raw[-256:] == 211).all(), c["name"])
        v = raw[256:-256].view(orig.dtype).reshape(orig.shape)
        if i in expected:
            np.testing.assert_allclose(v, expected[i], rtol=2e-7, atol=0)
            outputs[str(i)] = sha256(v).hexdigest()
    record.update(cubin=kernel.digest, warmup={"0": us}, checks=1, output=outputs)


def trial(case, pad, index, profile_order=None):
    """One selected stage and seed. None denotes a stage without a tunable row stride."""
    if type(index) is not int or index not in (0, 1, 2):
        raise ValueError("invalid process index")
    if case["target"] is None:
        if pad is not None:
            raise ValueError("该阶段没有独立行距。")
    elif type(pad) is not int or pad < 0 or (case["name"] == "myocyte" and pad):
        raise ValueError("该阶段的补量超出支持范围。")
    with Driver() as g:
        record = dict(name=case["name"], seed=42001+index, device=g.metadata(),
                      checks=0, events=[], grid=case["grid"], block=case["block"], pad=pad)
        events = (g.event(), g.event()) if profile_order is None else None
        if pad is None:
            _no_pitch(g, events, case, record)
        elif case["name"] == "myocyte":
            _myocyte(g, events, case, record)
        else:
            _matrix(g, events, case, pad, record, profile_order)
        return record
