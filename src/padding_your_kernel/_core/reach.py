"""Distinct target read sectors and conditional L1 source constraints.

Only for verified post-run projections. Uses the anonymous address map again,
without inferring cache state, initial residency or first-touch behavior.
"""

from fractions import Fraction
from .access_input import MaskedLaunch, parse_description
from .counts.envelope import Problem
from .margins import MODELS, pair
from .scalar_maps import grouped


def _spans(launch):
    x, u, y, v = launch.domain
    for phase in launch.phases:
        for op in phase.ops:
            if op.kind != "ld":
                continue
            a, left = op.point(x, y, 0)
            b, h = op.point(u - 1, v - 1, phase.count - 1)
            if op.row == op.col and isinstance(op.row, str):
                for r in range(a, b + 1):
                    yield r, left + r - a, left + r - a
            else:
                for r in range(a, b + 1):
                    yield r, left, h


def _union(spans):
    right, count = -1, 0
    for x, y in sorted(spans):
        count += max(0, y - max(x, right + 1) + 1)
        right = max(right, y)
    return count


def labels(cfg, sector_bytes, pads):
    """Distinct labels over the whole launch, never a sum of CTA footprints."""
    parts = grouped(
        {
            k: cfg[k]
            for k in ("block", "grid", "matrix", "domain", "accesses")
            if k in cfg
        }
    )
    m = parts["matrix"] = dict(parts["matrix"])
    if isinstance(x := m.get("base"), str):
        m["base"] = int(x, 16 if x.lower().startswith("0x") else 10)
    launch, target = parse_description(parts)
    base = target.base // target.element_bytes
    q = target.words_per_unit(sector_bytes)
    pitches = [target.width + pad for pad in pads]
    if not isinstance(launch, MaskedLaunch):
        spans = set(_spans(launch))
        return [
            _union(
                ((base + r * pitch + a) // q, (base + r * pitch + b) // q)
                for r, a, b in spans
            )
            for pitch in pitches
        ]
    sets = [set() for _ in pitches]
    x0, x1, y0, y1 = launch.domain
    nx, ny = launch.block
    for by in range(y0 // ny, (y1 - 1) // ny + 1):
        for bx in range(x0 // nx, (x1 - 1) // nx + 1):
            for step in launch.steps(bx, by):
                for _, op in step:
                    if op.kind == "ld":
                        points = set(op.coords) - {None}
                        for pitch, seen in zip(pitches, sets, strict=True):
                            seen.update((base + r * pitch + c) // q for r, c in points)
    return [len(s) for s in sets]


def floor_for_change(different, boxes, a, b):
    """Sharp min max unmatched labels given a <= m_1 - m_0 <= b."""
    (l0, u0), (l1, u1) = boxes
    f0, f1 = different
    if a > b or max(a, l1 - u0) > min(b, u1 - l0):
        return None
    k = max(0, f0 - u0, f1 - u1, f1 - u0 - b, f0 - u1 + a)
    m0 = max(l0, f0 - k, l1 - b, f1 - k - b)
    m1 = max(l1, f1 - k, m0 + a)
    if not (m0 <= u0 and m1 <= u1 and a <= m1 - m0 <= b):
        raise ArithmeticError("invalid distinct-label witness")
    return dict(minimum=k, m=[m0, m1])


def requirements(different, touches, boxes, delta_m):
    if any(f > t for f, t in zip(different, touches, strict=True)):
        raise ValueError("distinct read sectors exceed projected touches")
    f0, f1 = different
    (l0, u0), (l1, u1) = boxes
    return dict(
        distinct=different,
        repeats=[t - f for f, t in zip(different, touches, strict=True)],
        unmatched_floor=[max(0, f0 - u0), max(0, f1 - u1)],
        if_every_label_misses=(
            [max(l1, f1) - u0, u1 - max(l0, f0)] if f0 <= u0 and f1 <= u1 else None
        ),
        necessary_for={
            name: floor_for_change(different, boxes, a, b)
            for name, (a, b) in {
                "target_falls": (l1 - u0, -1),
                "target_equal": (0, 0),
                "target_rises": (1, u1 - l0),
                "other_equal": (delta_m, delta_m),
            }.items()
        },
    )


def _lowest(different, boxes, test):
    """The family [max(l,F-K),u] is nested, so exact integer bisection applies."""
    left = max([0] + [f - u for f, (_, u) in zip(different, boxes, strict=True)])
    right = max([0] + [f - low for f, (low, _) in zip(different, boxes, strict=True)])

    def witness(k):
        return test(
            [[max(low, f - k), u] for f, (low, u) in zip(different, boxes, strict=True)]
        )

    while left < right:
        mid = (left + right) // 2
        if witness(mid) is not None:
            right = mid
        else:
            left = mid + 1
    m = witness(left)
    if (
        m is None
        or max([0] + [f - x for f, x in zip(different, m, strict=True)]) != left
    ):
        raise ArithmeticError("missing optimal distinct-label witness")
    return dict(minimum=left, m=m)


def joint_requirements(v, miss, fitted):
    """Use the SAME c* for fixed-layout and joint requirements on E,L."""
    fixed = [
        [v[k][i] for k in MODELS["split_L2"] if k not in ("m", "o")] for i in range(4)
    ]
    report = {}
    for name, fit in fitted.items():
        c = 1 - Fraction(*fit["result"]["gap"])

        def run(indices):
            def sub(seq):
                return [seq[i] for i in indices]

            def test(boxes):
                prob = Problem(
                    sub(fixed),
                    {k: sub(v[k]) for k in ("E", "L")},
                    bounds=boxes,
                    totals=sub(v["M"]),
                    monotone=name == "monotone",
                )
                return prob._admissible(c)

            return _lowest(sub(v["F"]), sub(miss), test)

        a, b = run((0, 2)), run((1, 3))
        full = run((0, 1, 2, 3))
        floor = max(a["minimum"], b["minimum"])
        if floor > full["minimum"]:
            raise ArithmeticError("merging layouts relaxed a constraint")
        report[name] = dict(
            c=pair(c),
            at_exact_counts=c == 1,
            fixed_zero=a,
            fixed_pad=b,
            joint=full,
            extra=full["minimum"] - floor,
        )
    return report
