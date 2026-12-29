"""Reconstruct a declared multiset of issued scalar instructions.

Unlike unordered input to selection, two identical loads here are two
instructions. Declarations come from a separate examination of the issued
image. This module consumes neither the measured sector totals nor time.
"""

from collections import Counter

from ._core.access_input import MaskedLaunch, fields, pair, parse_description, require
from ._core.block_signatures import families
from ._core.parametric import RequestProfile, _integer
from ._core.request_geometry import _warp_coefficients

# Units of the l1tex sectors in counters.METRICS, independent of the selector.
_SECTOR = 32


def _stream(launch, matrix, alignment=_SECTOR):
    if not isinstance(launch, MaskedLaunch):
        yield from _warp_coefficients(launch, matrix, alignment).items()
        return
    for family in families(launch, matrix.words_per_unit(alignment)):
        for step in launch.steps(*family.block):
            for _, op in step:
                # WarpOp validates the representative. A signed translation
                # can place another active block outside the allocation.
                rows, cols = zip(*(p for p in op.coords if p is not None))
                family.check(matrix, (min(rows), min(cols)), (max(rows), max(cols)))
                yield op, family.copies


def transitions(launch, matrix, pad):
    """Keep layout-paired sector and line labels at warp granularity."""
    counts = {"ld": Counter(), "st": Counter()}
    for op, n in _stream(launch, matrix, 128):
        key = tuple(
            len(op.touched(p, unit)) for p in (0, pad) for unit in (_SECTOR, 128)
        )
        if not min(key):
            raise ArithmeticError("empty group in instruction projection")
        counts[op.kind][key] += n
    return counts


def _operand(header, name, base, item, *, retain=False):
    fields(item, ("rows", "width", "element_bytes", "phases"), ("domain", "fixed_pad"))
    target = name == header["target"]
    require(
        not target or "fixed_pad" not in item, "target pitch comes from the capture"
    )
    fixed = item.get("fixed_pad", 0)
    require(_integer(fixed), "invalid fixed pitch increment")
    if target:
        shape = header.get("shape")
        if not shape and header.get("parameters"):
            h = header["parameters"]
            shape = [h["rows"], h["width"]]
        require(
            shape and [item["rows"], item["width"]] == list(shape),
            "target shape missing or different",
        )
    layout = [0, header["pad"]] if target else [fixed, fixed]
    m = dict(
        name=name, base=base, **{k: item[k] for k in ("rows", "width", "element_bytes")}
    )
    data = dict(
        matrix=m, grid=header["grid"], block=header["block"], phases=item["phases"]
    )
    if "domain" in item:
        data["domain"] = item["domain"]
    launch, matrix = parse_description(data)
    end = base + matrix.element_bytes * matrix.rows * (matrix.width + max(layout))
    require(end <= 2**64, "address range overflows")
    count = RequestProfile(matrix, _SECTOR)
    dynamic = dict(ld=0, st=0)
    for op, n in _stream(launch, matrix):
        dynamic[op.kind] += n
        count.add(op, n)
    sectors = [count.requests(p) for p in layout]
    result = dict(
        base=base,
        pitches=[matrix.width + p for p in layout],
        warp_instructions=dynamic,
        ld=[x.ld for x in sectors],
        st=[x.st for x in sectors],
    )
    if retain and target:
        result["element_bytes"] = matrix.element_bytes
        result["transitions"] = {
            d: [list(k) + [c[k]] for k in sorted(c)]
            for d, c in transitions(launch, matrix, header["pad"]).items()
            if c
        }
    return result, end


def project(header, declaration, *, retain=False):
    """Return (T,O,target ST,other ST) for zero and the selected layout.

    Scoped to disjoint dense allocations. A checked image hash binds a
    declaration to the image but does not establish the declaration's truth.
    """
    fields(
        declaration,
        ("source", "cubin", "kernel", "target", "pad", "block", "grid", "operands"),
    )
    require(
        isinstance(declaration["source"], str) and declaration["source"].strip(),
        "identify instruction evidence",
    )
    require(_integer(declaration["pad"], 1), "invalid projected layout")
    for key in ("block", "grid"):
        pair(declaration, key)
    for key in ("cubin", "kernel", "target", "pad", "block", "grid"):
        require(
            header.get(key) == declaration[key],
            "instruction identity mismatch for " + key,
        )
    target = header["target"]
    bases, specs = header.get("bases"), declaration["operands"]
    require(
        isinstance(bases, dict)
        and isinstance(specs, dict)
        and specs.keys() == bases.keys()
        and target in bases
        and all(isinstance(k, str) and k and _integer(v, 1) for k, v in bases.items()),
        "declare every captured allocation",
    )
    columns = [[0] * 4 for _ in range(2)]
    operands, previous = {}, 0
    for name, base in sorted(bases.items(), key=lambda x: x[1]):
        require(base >= previous, "overlapping declared allocations")
        row, previous = _operand(header, name, base, specs[name], retain=retain)
        operands[name] = row
        j = int(name != target)
        for i, c in enumerate(columns):
            c[j] += row["ld"][i]
            c[j + 2] += row["st"][i]
    return dict(
        source=declaration["source"],
        sector_bytes=_SECTOR,
        operands=operands,
        issued=dict(zip(("0", str(header["pad"])), columns)),
        scope="conditional_on_declared_scalar_instructions_and_active_lanes",
    )
