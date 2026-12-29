"""Sensitivity of the existing triplicate, paired CUDA event protocol.

All operations below are descriptive.  They do not change the measured
direction or supply a feature to the static selector.
"""

from fractions import Fraction
from itertools import product
from statistics import median


def _encode(x):
    return [x.numerator, x.denominator]


def _direction(values):
    return (
        "faster" if max(values) < 1 else "slower" if min(values) > 1 else "unresolved"
    )


def _triplet(raw):
    # Retain event indices, including when measured times are tied.
    if not isinstance(raw, list) or len(raw) != 3:
        raise ValueError("expected three positive CUDA event times")
    if not all(type(x) in (int, float) and 0 < x < float("inf") for x in raw):
        raise ValueError("expected three positive CUDA event times")
    return sorted((Fraction(v), i) for i, v in enumerate(raw))


def _adverse(row, pad, increase):
    """Exact adverse ratios for costs 0, 1, 2 within one round.

    Change at most one event on each side. Either endpoint of each
    median is attained by replacing its middle observation with an
    observed endpoint. At unit cost, only the more adverse side matters.
    """
    a, b = row
    x, i = a[1]
    y, j = b[1]
    z, _ = a[0 if increase else 2]
    w, _ = b[2 if increase else 0]
    base = (0, i, z)
    candidate = (pad, j, w)
    pick = max if increase else min
    single = pick(((y / z, [base]), (w / x, [candidate])), key=lambda r: r[0])
    return [(y / x, []), single, (w / z, [base, candidate])]


def _minimum(pairs, pad, increase):
    """Least changed raw readings to break one strict process sign."""
    options = [_adverse(pair, pad, increase) for pair in pairs]
    best = 2 * len(options) + 1
    witness = None
    # With the measured protocol n=8, so at most 3**8 combinations.
    # Keep the original round identity for a verifiable minimizing edit.
    for actions in product(range(3), repeat=len(options)):
        price = sum(actions)
        if price >= best:
            continue
        picked = [row[k] for row, k in zip(options, actions, strict=True)]
        v = median(item[0] for item in picked)
        if (increase and v < 1) or (not increase and v > 1):
            continue
        edits = [
            dict(round=i, pad=p, event=j, us=_encode(value))
            for i, (_, replacements) in enumerate(picked)
            for p, j, value in replacements
        ]
        best = price
        witness = dict(edits=edits, resulting_ratio=_encode(v))
        if best == 1:
            break
    return witness


def sensitivity(pad, records, direction):
    """Sharp ranges conditional on retaining two readings in each triplet.

    Called after receipt validation. Ratios are padded time / baseline time.
    The sign of the process median saving is the sign of 1 - median(ratio).
    Exact here refers to the input numbers, including binary floats.
    """
    if type(pad) is not int or pad <= 0 or len(records) != 3:
        raise ValueError("expected three paired processes and a positive pad")
    data = []
    for rec in records:
        events = rec["events"]
        if len(events) != 8 or any(
            sum(e["order"] == order for e in events) != 4
            for order in ([0, pad], [pad, 0])
        ):
            raise ValueError("expected balanced paired orders")
        pairs = [tuple(_triplet(e["us"][str(p)]) for p in (0, pad)) for e in events]
        mid = [b[1][0] / a[1][0] for a, b in pairs]
        low = median(b[0][0] / a[2][0] for a, b in pairs)
        high = median(b[2][0] / a[0][0] for a, b in pairs)
        by_order = [
            median(v for e, v in zip(events, mid, strict=True) if e["order"][0] == p)
            for p in (0, pad)
        ]
        data.append((rec["seed"], pairs, median(mid), low, high, by_order))
    exact = _direction([r[2] for r in data])
    split = _direction([v for r in data for v in r[-1]])
    uniform = _direction([v for r in data for v in r[3:5]])
    processes = []
    for seed, pairs, ratio, low, high, ordered in data:
        row = dict(
            seed=seed,
            median=_encode(ratio),
            range=[_encode(low), _encode(high)],
            baseline_first=_encode(ordered[0]),
            candidate_first=_encode(ordered[1]),
        )
        if (exact == "faster" and high >= 1) or (exact == "slower" and low <= 1):
            result = _minimum(pairs, pad, exact == "faster")
            if not result or not result["edits"]:
                raise ArithmeticError("missing adverse event witness")
            row["break_witness"] = result
        processes.append(row)
    minimum = min(
        (len(r["break_witness"]["edits"]) for r in processes if "break_witness" in r),
        default=None,
    )
    return dict(
        scope="at_most_one_arbitrary_positive_replacement_per_layout_triplet",
        quantity="process_median_of_candidate_time_over_baseline_time",
        encoding="numerator_positive_denominator_zero_based_event_and_round",
        exact_direction=exact,
        matches_reported=exact == direction,
        split_order_direction=split,
        all_replacements_direction=uniform,
        minimum_replacements=minimum,
        processes=processes,
    )
