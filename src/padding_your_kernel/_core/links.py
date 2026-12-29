"""Post-selection evidence gates, separate from pad ranking and timing."""

from types import SimpleNamespace

from .access_input import MaskedLaunch, parse_description
from .api import digest
from .binding import verify
from .block_coverage import blocks, _count
from .scalar_maps import grouped


def check_binding(selection, record, binding):
    if binding is None:
        return dict(status="not_supplied", dynamic_trace=False)
    try:
        return verify(selection, record, binding)
    except (ValueError, OverflowError, TypeError, RecursionError) as exc:
        rejected = dict(status="rejected", reason=str(exc), dynamic_trace=False)
        if (
            isinstance(binding, (tuple, list))
            and binding
            and isinstance(binding[0], dict)
        ):
            rejected["proof_sha256"] = digest(binding[0])
        return rejected


def transfer(issued, status):
    """Never alter the observation's own grouping flag or source projection."""
    issued["as_declared"] = bool(issued.get("logical_link"))
    if not issued.get("total_matches"):
        level = issued["excluded"]
    elif not issued["logical_totals_match"]:
        level = "logical_target_mismatch"
    elif status == "rejected":
        level = "binding_rejected"
    elif status == "static_checked":
        level = "static_checked"
    elif issued["as_declared"]:
        level = "declaration_only"
    else:
        level = "totals_only"
    issued["correspondence"] = level
    issued["logical_link"] = level in ("static_checked", "declaration_only")


def block_reads(selection):
    """B_r on the two pitches. Independent of the stored decision audit."""
    cfg = selection["access_input"]
    data = grouped(
        {
            k: cfg[k]
            for k in ("block", "grid", "matrix", "domain", "accesses")
            if k in cfg
        }
    )
    m = data["matrix"] = dict(data["matrix"])
    if isinstance(val := m.get("base"), str):
        m["base"] = int(val, 16 if val.lower().startswith("0x") else 10)
    launch, matrix = parse_description(data)
    base = matrix.base // matrix.element_bytes
    pitches = [matrix.width, selection["pitch_elements"]]
    line = selection["line_bytes"]
    s = matrix.words_per_unit(selection["sector_bytes"])
    obj = SimpleNamespace(
        matrix=matrix, launch=launch, q=matrix.words_per_unit(line), line=line
    )
    result = [0, 0]
    if isinstance(launch, MaskedLaunch):
        x0, x1, y0, y1 = launch.domain
        nx, ny = launch.block
        for by in range(y0 // ny, (y1 - 1) // ny + 1):
            for bx in range(x0 // nx, (x1 - 1) // nx + 1):
                pts = set()
                for step in launch.steps(bx, by):
                    for _, op in step:
                        if op.kind == "ld":
                            pts.update(op.coords)
                pts.discard(None)
                for j, w in enumerate(pitches):
                    result[j] += len({(base + r * w + c) // s for r, c in pts})
    else:
        for _, copies, (reads, _) in blocks(obj):
            for j, w in enumerate(pitches):
                result[j] += copies * _count(reads, base, w, s)
    return result


def first_touch(row, distinct, footprints):
    """Sharp one-variable projections, never bounds on silicon latency."""
    t = row["values"]["T"]
    m = row["cache"]["target_misses"]
    points = []
    for count, f, b, (lo, hi) in zip(t, distinct, footprints, m, strict=True):
        if not (0 <= f <= b <= count and 0 <= lo <= hi <= count):
            raise ArithmeticError("invalid target count partition")
        points.append(
            dict(
                T=count,
                global_distinct=f,
                block_distinct=b,
                cross_block_first_repeats=b - f,
                later=count - b,
                first_hits=[max(0, b - hi), min(b, count - lo)],
                later_misses=[max(0, lo - b), min(count - b, hi)],
                later_misses_minus_first_hits=[lo - b, hi - b],
            )
        )
    d = footprints[1] - footprints[0]
    return dict(
        basis=row["global_requests"]["correspondence"],
        layouts=points,
        block_delta=d,
        net_delta=[x - d for x in row["cache"]["target_delta"]],
    )


def summary(data):
    """Do not turn missing data into a failed test or an elapsed-time claim."""
    joint = data["joint"]
    elapsed = data["timing"]["direction"]
    by_order = {}
    for name in ("forward", "reverse"):
        row = data["orders"].get(name, {"excluded": "no_capture"})
        if "excluded" in row:
            by_order[name] = dict(excluded=row["excluded"])
            continue
        g, cache, wait, service = (
            row[k] for k in ("global_requests", "cache", "execution", "service")
        )
        by_order[name] = dict(
            timed=row["timed_identity"],
            requests=g["correspondence"],
            target_misses=cache.get("target_delta", cache.get("excluded")),
            waiting=wait.get("sign", wait.get("excluded")),
            service=service.get(
                "increased_read_demand_with_slowdown",
                service.get("stop", service.get("excluded")),
            ),
        )
    out = dict(
        timing=elapsed,
        by_order=by_order,
        binding=data["binding"]["status"],
        latency="unidentified",
        attribution="no_causal_allocation",
    )
    if "excluded" in joint:
        return dict(out, excluded=joint["excluded"])
    a, b = by_order.values()
    target = joint["directions"]["m"]["status"]
    tested = all(type(o["service"]) is bool for o in (a, b))
    wait = (
        "not_time_linked"
        if not joint["timed_identity"]
        else "timing_unresolved"
        if elapsed == "unresolved"
        else "missing_counts"
        if any(type(o["waiting"]) is not int for o in (a, b))
        else "direction_supported"
        if joint["wait_support"]
        else "no_joint_support"
    )
    return dict(
        out,
        timed_identity=joint["timed_identity"],
        static_correspondence=all(x["requests"] == "static_checked" for x in (a, b)),
        source_sums_match=all(
            data["orders"][k]["global_requests"].get("total_matches", False)
            for k in ("forward", "reverse")
        ),
        target_miss_direction=target,
        waiting_vs_time=wait,
        fixed_issue_support=joint["fixed_issue_support"],
        read_service=(
            "not_tested"
            if not tested
            else "supported"
            if joint["higher_service_demand"]
            else "tested_not_supported"
        ),
    )
