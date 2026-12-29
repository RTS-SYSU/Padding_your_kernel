"""Can this fixed design reject any nonnegative pair of E and L responses?

One exact feasibility query, shared across any auxiliary response boxes.
This is a property of a specified finite model, not a statistical power test.
"""

from fractions import Fraction

from .counts.envelope import Problem


def universal(fixed, bounds, totals, monotone):
    """Return an antichain allocation, [] without a split, or None.

    An ordered pair must be separated in *both* directions. With bounded
    growth the separating coordinate must be positive against zero.
    """
    n = len(fixed)
    if monotone:
        ranks = list(range(1, n + 1))
    else:
        # Every finite comparison factor is smaller than this integer.
        base = 1 + max(1, max(totals or [0]), *(max(row, default=0) for row in fixed))
        ranks = [base**i for i in range(n)]
    p = Problem(
        fixed,
        {"up": ranks, "down": ranks[::-1]},
        bounds=bounds,
        totals=totals,
        monotone=monotone,
    )
    return p._admissible(Fraction(1))


def classify(out, witness, monotone):
    """Distinguish loss of comparisons, exact fit and two kinds of rejection."""
    fits = out["result"]["compatible"]
    if witness is not None and not fits:
        raise ArithmeticError("an unrestricted design rejected an observation")
    item = dict(
        test="coordinate_order" if monotone else "positive_support_inclusion",
        unrestricted=witness is not None,
        allocation=witness,
    )
    if fits:
        status = "unrestricted" if witness is not None else "constrained_fit"
    elif "layout" not in out:
        status = "pair_rejected"
    else:
        fixed = [
            i for i in ("fixed_zero", "fixed_pad") if out["pair_epsilon"][i][0] > 0
        ]
        status = "fixed_rejected" if fixed else "joint_only_rejected"
        item["fixed_rejections"] = fixed
        item["extra_required"] = out["layout"]["extra"][0] > 0
    item["status"] = status
    return item


def annotate(models, values, miss):
    """Annotate existing fits without modifying their data, tolerances or flags."""
    cache = {}
    for variants in models.values():
        for rule, out in variants.items():
            key = (tuple(out["columns"]), rule)
            mono = rule == "monotone"
            if key not in cache:
                cols = [k for k in out["columns"] if k not in ("m", "o")]
                split = "m" in out["columns"]
                cache[key] = universal(
                    list(zip(*(values[k] for k in cols), strict=True)),
                    miss if split else None,
                    values["M"] if split else None,
                    mono,
                )
            out["discrimination"] = classify(out, cache[key], mono)


def transitions(models, increments):
    """Which previously binding comparisons vanished when columns were added?"""
    for change in increments:
        rule = change["rule"]
        left, right = [
            models[change[s]][rule]["discrimination"] for s in ("before", "after")
        ]
        if left["unrestricted"]:
            raise ArithmeticError("an unrestricted model cannot require relaxation")
        change["after_status"] = right["status"]
    # Also flag exact -> exact losses, invisible in the relaxation alone.
    lost = []
    for left, x in models.items():
        for right, y in models.items():
            a, b = (name.partition("_EL")[2] for name in (left, right))
            if a != b:
                continue
            for rule, small in x.items():
                big = y[rule]
                c, d = (set(k["columns"]) for k in (small, big))
                if not c < d:
                    continue
                # Only cover relations. Do not count the same loss twice on a chain.
                if any(
                    name.partition("_EL")[2] == a and c < set(v[rule]["columns"]) < d
                    for name, v in models.items()
                ):
                    continue
                p, q = (k["discrimination"] for k in (small, big))
                if p["unrestricted"] and not q["unrestricted"]:
                    raise ArithmeticError("nested model gained a constraint")
                if not p["unrestricted"] and q["unrestricted"]:
                    lost.append(
                        dict(
                            before=left,
                            after=right,
                            rule=rule,
                            before_status=p["status"],
                            added=sorted(d - c),
                        )
                    )
    return lost
