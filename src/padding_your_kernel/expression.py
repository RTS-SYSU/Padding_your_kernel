"""Translate a source description into a standalone scalar-access input.

This is the only interface between preset-specific coordinate conventions and
the anonymous solver. There are no choices, order hints or measurement fields.
"""

from ._core.map_io import audit, calculate
from ._core.map_selection import select_maps, unordered
from ._core.parametric import DEFAULT_UNITS

__all__ = ["access_input", "audit", "calculate", "select_maps"]


def _special(kind, shape, block, args):
    """Existing nonrectangular source conventions as coordinate expressions."""
    rows, width = shape
    nx, ny = block
    count = 1
    if kind == "overlap":
        # Horizontal and vertical halos come from launch arguments.
        hx, hy = args[6:8]
        item = dict(kind="ld", row=f"y - (2*by+1)*{hy}", col=f"x - (2*bx+1)*{hx}", clip=True)
    elif kind == "shrinking":
        count, start, border = args[0], args[6], args[7]
        item = dict(
            kind="ld",
            row=f"t + {start}",
            col=f"x - (2*bx+1)*{border}",
            where="t < tx < block_x - 1 - t",
            clip=True,
        )
    elif kind == "templates":
        # One square per CTA. Last iteration may leave lane holes.
        if rows % width:
            raise ValueError("expected stacked square templates")
        count = (width * width + nx * ny - 1) // (nx * ny)
        idx = "(u + t*block_x*block_y)"
        item = dict(kind="st", row=f"bx*W + {idx}//W", col=f"{idx}%W", where=f"{idx} < W*W")
    elif kind == "dilate":
        item = dict(kind="st", row="x%R", col="x//R")
    elif kind == "rgb":
        item = dict(kind="st", row="x//W", col="x%W")
    else:
        raise ValueError("unknown source coordinate convention")
    return [dict(count=count, ops=[item])]


def _description(case):
    """Take only shape, original operations, predicate, launch and address data."""
    if case["target"] is None:
        raise ValueError("no independent pitch")
    rows, width = case["shape"]
    m = dict(
        name=case["target"],
        rows=rows,
        width=width,
        base=case.get("base", 0),
        element_bytes=4,
    )
    phases = []
    ops = case["ops"]
    if isinstance(ops, str):
        phases = _special(ops, (rows, width), case["block"], case["args"])
    else:
        for n, *operations in ops:
            items = []
            for op in operations:
                if not 3 <= len(op) <= 5:
                    raise ValueError("invalid coordinates")
                items.append(dict(zip(("kind", "row", "col", "dr", "dc"), op)))
            phases.append(dict(count=n, ops=items))
    return dict(matrix=m, block=case["block"], grid=case["grid"], domain=case["domain"], phases=phases)


def access_input(case, *, max_pad=64, units=DEFAULT_UNITS):
    """The entire preset-to-selector boundary. Exportable as an independent JSON file."""
    data = unordered(_description(case))
    return dict(
        data,
        sector_bytes=units.sector_bytes,
        line_bytes=units.line_bytes,
        max_pad=max_pad,
    )
