"""Post-run links for a vetted padding_your_kernel.diagnostics.diagnose result.

This module has no selector imports. Units and proofs are given in math.md.
"""

from fractions import Fraction

if __package__:
    from . import spatial
    from .envelope import Problem
    from .routes import coverage, sources
else:
    import spatial
    from envelope import Problem
    from routes import coverage, sources

OBS = dict(
    G="global_read",
    S="global_write",
    M="l1_miss",
    J="issue",
    B="active",
    A="warps",
    L="waiting",
    Q="l2_read",
    D="l2_miss",
    DR="dram_read",
    DW="dram_write",
)
MODES = ("forward", "reverse")
# Column names are public metadata, also used by the independent checker.
COLUMNS = {
    "requests": ["J", "G", "S"],
    "L1": ["J", "G", "S", "M"],
    "L2": ["J", "G", "S", "M", "Q", "D"],
    "hits": ["J", "G", "S", "M", "Q", "D", "G-M", "Q-D"],
    "traffic": ["J", "G", "S", "M", "Q", "D", "G-M", "Q-D", "DR", "DW"],
    "target": ["J", "T", "O", "S", "m"],
    "split": ["J", "T", "O", "S", "m", "o"],
    "split_L2": ["J", "T", "O", "S", "m", "o", "Q", "D", "Q-D"],
}


def check(test, message):
    if not test:
        raise ValueError(message)


def sign(i):
    return (i > 0) - (i < 0)


def ratio(x):
    return [x.numerator, x.denominator]


def delta(pair):
    return pair[1] - pair[0]


def bounds(B, J, A, L, U):
    """Projection of scheduler-cycle bins; totals and capacity only."""
    check(
        all(type(k) is int and k >= 0 for k in (B, J, A, L, U)) and U > 0,
        "bad cycle counts",
    )
    n = A - L
    check(J <= B <= A <= B * U and n >= J, "infeasible activity")
    return [max(0, B - n), min(B - J, L, B - (n + U - 1) // U)]


def _exposure(row, values):
    schedule = row.get("scheduler", {})
    if not schedule.get("available"):
        return dict(excluded=schedule.get("reason", "no_scheduler"))
    check(not delta(values["J"]), "comparison needs equal issue counts")
    device = schedule["device"]
    c, units = [], []
    for i, name in enumerate(("baseline", "compared")):
        unit = device[name]["u"]
        b = bounds(*(values[k][i] for k in ("B", "J", "A", "L")), unit)
        check(device[name]["totals"]["W"] == b, "inconsistent all-long envelope")
        units.append(unit)
        c.append(b)
    a, b = c
    dc = [b[0] - a[1], b[1] - a[0]]
    de = delta(values["E"])
    dn = [de - dc[1], de - dc[0]]
    guaranteed = max(0, dc[0] if de > 0 else -dc[1] if de < 0 else 0)
    return dict(
        C=c, U=units, delta_C=dc, delta_E_minus_C=dn, aligned_min=guaranteed, delta_E=de
    )


def _pair(row):
    v = {}
    for key, raw in OBS.items():
        a = row["counters"].get(raw)
        if a is None or None in a:
            continue
        check(len(a) == 2 and all(type(x) is int and x >= 0 for x in a), raw)
        v[key] = list(a)
    check({"J", "B", "L", "G", "S", "M"} <= v.keys(), "missing main counters")
    v["E"] = [x - y for x, y in zip(v["B"], v["J"])]
    check(v["E"] == row["wait"]["E"] and min(v["J"]) > 0, "inconsistent issue counts")
    check(
        all(v[k] == row["observations"][k] for k in ("J", "L", "E", "M", "G"))
        and v["S"] == row["observations"]["W"],
        "counter source mismatch",
    )
    boxes = {}
    account = row["issued"]
    if "count_box" in account:
        check(
            all(z.get("read") and z.get("write") for z in account["matched"]),
            "unverified source",
        )
        for k in ("T", "O"):
            v[k] = row["observations"][k]
        check(v["G"] == [x + y for x, y in zip(v["T"], v["O"])], "unbalanced reads")
        boxes["count"] = account["count_box"]
        if "conditional_box" in account:
            boxes["first"] = account["conditional_box"]
    for high, low in (("G", "M"), ("Q", "D"), ("Q", "M")):
        if high in v and low in v:
            z = [a - b for a, b in zip(v[high], v[low])]
            check(
                (high, low) == ("Q", "M") or min(z) >= 0,
                "miss count exceeds lookup count",
            )
            v[high + "-" + low] = z
    if "Q-D" in v:
        check(
            all(v["M"][i] == v["Q-D"][i] + v["D"][i] - v["Q-M"][i] for i in (0, 1)),
            "cache flow identity",
        )
    return v, boxes


def _problem(values, boxes, cols, name, ordered):
    n = len(values["E"])
    fixed = [[values[k][i] for k in cols if k not in ("m", "o")] for i in range(n)]
    return Problem(
        fixed,
        {k: values[k] for k in ("E", "L")},
        bounds=boxes.get(name),
        totals=values["M"] if "o" in cols else None,
        monotone=ordered,
    )


def _facing(problem, exposure):
    """Best-case coverage of the all-long change in the direction of E."""
    high = int(exposure["delta_E"] > 0)
    low = 1 - high
    c = exposure["C"]
    r = problem.maximum_scale(high, low)
    excess = 0 if r is None else max(0, c[high][0] - r * c[low][1])
    return dict(high=high, growth=None if r is None else ratio(r), beyond=ratio(excess))


def evaluate(values, boxes, exposure=None, *, labels=None, proofs=False):
    """Same rule for one or two orders. No target result without issued evidence."""
    answers = {}
    for model, cols in COLUMNS.items():
        if any(k not in values and k not in ("m", "o") for k in cols):
            continue
        for name in boxes if "m" in cols else ("whole",):
            key = model if name != "first" else "first_" + model
            out = answers[key] = {}
            for k, ordered in (("monotone", True), ("bounded", False)):
                problem = _problem(values, boxes, cols, name, ordered)
                sol = problem.solve(explain=proofs)
                if exposure and exposure.get("delta_E"):
                    sol["all_long"] = _facing(problem, exposure)
                if problem.totals is not None:
                    if sol["compatible"]:
                        sol["sources"] = sources(problem, proofs=proofs)
                    if name == "count" and labels is not None and "D" in values:
                        sol["cover"] = coverage(
                            problem, labels, values["D"], proofs=proofs
                        )
                out[k] = sol
            check(
                Fraction(*out["monotone"]["gap"]) <= Fraction(*out["bounded"]["gap"]),
                "relaxation made fit worse",
            )
    return answers


def _first_labels(row, values, pad):
    first = row.get("projection", {}).get("first")
    if not first or "T" not in values:
        return None
    # The sealed adapter keys by pad. The intervention builder uses a
    # two-row sequence in canonical order. Both go through issued_evidence.
    table = [first["0"], first[str(pad)]] if isinstance(first, dict) else first
    labels = [list(t[:2]) for t in table]
    check(
        len(labels) == 2
        and all(
            len(t) == 2
            and all(
                type(t[i]) is int and 0 <= t[i] <= values[k][idx]
                for i, k in enumerate(("T", "O"))
            )
            for idx, t in enumerate(labels)
        ),
        "invalid first-touch declaration",
    )
    return labels


def _separation(values):
    """All four observed cross-layout comparisons, without pooling orders."""
    result = {}
    for k, v in values.items():
        a, b = v[::2], v[1::2]
        w = [min(b) - max(a), max(b) - min(a)]
        result[k] = dict(
            interval=w,
            sign=int(w[0] > 0) - int(w[1] < 0),
            reversal=(v[1] - v[0]) * (v[3] - v[2]) < 0,
        )
    return result


def link(report, *, proofs=False):
    """Consume a fresh dev3 diagnose() report; do not accept arbitrary counter files."""
    check(
        report.get("convention") == "canonical_pad0_then_selected"
        and report.get("selection_affected") is False,
        "unknown upstream convention",
    )
    pad = report["identity"]["pad"]
    check(type(pad) is int and pad > 0, "must compare to pad0")
    check(
        report["orders"] and report["orders"].keys() <= set(MODES), "invalid order set"
    )
    result = dict(identity=report["identity"], orders={}, selection_affected=False)
    if report.get("timing"):
        t = report["timing"]
        result["timing"] = {
            k: t.get(k)
            for k in (
                "direction",
                "speedup",
                "rounds",
                "input_digest_verified",
                "records_sha256",
                "counter_addresses",
            )
        }
        result["timing"]["reference_verified"] = report.get("timing_reference_verified")
        result["timing"]["all_replacements_direction"] = t.get("sensitivity", {}).get(
            "all_replacements_direction"
        )
    for key in ("request_binding", "projection_sha256", "instructions_sha256"):
        if key in report:
            result[key] = report[key]
    clean = []
    for mode in MODES:
        if mode not in report["orders"]:
            continue
        row = report["orders"][mode]
        check(
            row["order"] == ([0, pad] if mode == "forward" else [pad, 0]), "wrong order"
        )
        a = result["orders"][mode] = {
            k: row.get(k)
            for k in (
                "hashes",
                "order",
                "bases",
                "passes",
                "restores",
                "timer_addresses",
                "source_excluded",
                "read_class",
                "wait",
                "issued",
            )
        }
        if "projection" in row:
            a["projection"] = row["projection"]
        if "excluded" in row:
            a["excluded"] = row["excluded"]
            continue
        check(a["passes"] == [1, 1] and a["restores"] == [0, 0], "unqualified counts")
        v, boxes = _pair(row)
        a.update(
            values=v,
            boxes=boxes,
            change={k: delta(r) for k, r in v.items()},
            exposure=_exposure(row, v),
        )
        labels = _first_labels(row, v, pad)
        if labels is not None:
            a["labels"] = labels
        a["models"] = evaluate(v, boxes, a["exposure"], labels=labels, proofs=proofs)
        a["spatial"] = spatial.assess(
            spatial.extract(row, v), v, boxes, COLUMNS, a["models"], a["exposure"]
        )
        clean.append(a)
    same = report.get("contrast", {}).get("equal_bases")
    result["comparable"] = len(clean) == 2 and same is True
    result["wait_summary"] = report["wait_summary"]
    if len(clean) != 2:
        result["joint"] = dict(excluded="unqualified_or_absent_order")
        return result
    a, b = clean
    common = {k: v + b["values"][k] for k, v in a["values"].items() if k in b["values"]}
    result["order_reversals"] = [
        k for k, x in _separation(common).items() if x["reversal"]
    ]
    if same is not True:
        result["joint"] = dict(excluded="different_or_unknown_bases")
        return result
    check(a["bases"] and a["bases"] == b["bases"], "missing common bases")
    boxes = {k: v + b["boxes"][k] for k, v in a["boxes"].items() if k in b["boxes"]}
    labels = a["labels"] + b["labels"] if "labels" in a and "labels" in b else None
    joint = result["joint"] = dict(
        points=["forward_0", "forward_p", "reverse_0", "reverse_p"],
        separation=_separation(common),
        models=evaluate(common, boxes, labels=labels, proofs=proofs),
    )
    joint["spatial"] = spatial.assess(
        spatial.merge(a["spatial"], b["spatial"]),
        common,
        boxes,
        COLUMNS,
        joint["models"],
    )
    for model, fits in joint["models"].items():
        for k, sol in fits.items():
            lo = max(Fraction(*r["models"][model][k]["gap"]) for r in clean)
            gap = Fraction(*sol["gap"])
            check(gap >= lo, "joint gap cannot be smaller")
            sol["only_together"] = bool(gap and not lo)
            if "cover" in sol and "minimum" in sol["cover"]:
                q = max(r["models"][model][k]["cover"]["minimum"] for r in clean)
                check(sol["cover"]["minimum"] >= q, "smaller common label deficit")
                sol["cover"]["additional_joint"] = sol["cover"]["minimum"] - q
    exp = [r["exposure"] for r in clean]
    if all("C" in e for e in exp):
        lo = min(e["C"][1][0] for e in exp) - max(e["C"][0][1] for e in exp)
        hi = max(e["C"][1][1] for e in exp) - min(e["C"][0][0] for e in exp)
        joint["delta_C"] = [lo, hi]
    return result
