"""Order consistency with no unit prices or response curves.

Compare one common isotone response with unrestricted determinism.
An exact finite check suffices. There are only four observations: two
layouts in each order. Work and identity are checked by the caller.
"""

from itertools import permutations, product

from ._core.response import MODELS


def _least(box, edges):
    """Least integer solution to x[j] >= x[i] + d, or an infeasible system.

    Starting from all lower bounds, longest simple paths have at most
    n-1 edges. A strict increase on pass n implies a positive cycle.
    """
    x = [a for a, _ in box]
    for _ in box:
        changed = False
        for i, j, d in edges:
            if x[i] + d > x[j]:
                x[j] = x[i] + d
                if x[j] > box[j][1]:
                    return None
                changed = True
        if not changed:
            return x
    return None


def _solve(box, required):
    if any(not choices for choices in required):
        return None
    for edges in product(*sorted(required)):
        m = _least(box, edges)
        if m is not None:
            return m
    return None


def _alternatives(model, misses, i, j):
    """What must strictly increase from observation j to observation i?"""
    if model == "split" and misses[i] > misses[j]:
        return None  # At least one component grows for every split.
    choices = []
    if model in ("target", "split"):
        choices.append((j, i, 1))
    if model in ("other", "split"):
        choices.append((i, j, misses[j] - misses[i] + 1))
    return tuple(sorted(choices))


def _requirements(columns, misses, model, E, L, monotone):
    background = columns + ([misses] if model == "total" else [])
    for i, j in permutations(range(len(misses)), 2):
        if any(z[i] > z[j] or (not monotone and z[i] != z[j]) for z in background):
            continue
        # If z_i <= z_j, even the optimally shifted observations
        # disagree exactly when Y_i - Y_j exceeds twice its radius.
        r, s = (max(0, (y[i] - y[j] + 1) // 2) for y in (E, L))
        if not (r or s):
            continue
        choices = _alternatives(model, misses, i, j)
        if not monotone and choices is not None:
            # Same input alone forces the same output. Any strict
            # difference, in either direction, avoids a collision.
            opposite = _alternatives(model, misses, j, i)
            if opposite is None:
                continue
            choices = tuple(sorted(set(choices + opposite)))
        if choices is not None:
            yield (i, j, r, s, choices)


def _points(columns, misses, model, m):
    inputs = list(columns)
    if model == "total":
        inputs.append(misses)
    if model in ("target", "split"):
        inputs.append(m)
    if model in ("other", "split"):
        inputs.append([v - x for v, x in zip(misses, m, strict=True)])
    return list(zip(*inputs, strict=True))


def _response(points, y, r, monotone):
    """Least possible shifted values from the downward closures."""
    z = [
        max(
            0,
            max(
                y[i]
                for i, p in enumerate(points)
                if (
                    p == q
                    or (monotone and all(a <= b for a, b in zip(p, q, strict=True)))
                )
            )
            - r,
        )
        for q in points
    ]
    if max(abs(a - b) for a, b in zip(y, z, strict=True)) > r:
        raise ArithmeticError("invalid isotone witness")
    return z


def check(columns, misses, box, E, L, model, *, monotone=True):
    """All Pareto-minimal integer radii (cycles, warp cycles), never pooled.

    For an observation in a comparable pair, the largest necessary
    correction is the ceiling of half their inversion. As one radius
    increases, the other can only decrease along the feasible frontier.
    """
    if model not in MODELS or not 1 <= len(misses) <= 4 or not columns:
        raise ValueError("one to four observations and a declared model required")
    if not all(len(x) == len(misses) for x in [*columns, box, E, L]) or not all(
        0 <= a <= b <= m for (a, b), m in zip(box, misses, strict=True)
    ):
        raise ValueError("inconsistent observations")
    pairs = list(_requirements(list(columns), misses, model, E, L, monotone))

    def find(idle_radius, wait_radius, scope):
        return _solve(
            box,
            {
                choices
                for i, j, r, s, choices in pairs
                if i in scope and j in scope and (r > idle_radius or s > wait_radius)
            },
        )

    scope = list(range(len(misses)))
    frontier = []
    heights = sorted({0} | {s for _, _, _, s, _ in pairs})
    k = len(heights) - 1
    for idle_radius in sorted({0} | {r for _, _, r, _, _ in pairs}):
        m = find(idle_radius, heights[k], scope)
        if m is None:
            continue
        while k:
            next_m = find(idle_radius, heights[k - 1], scope)
            if next_m is None:
                break
            k, m = k - 1, next_m
        wait_radius = heights[k]
        points = _points(columns, misses, model, m)
        item = dict(
            radius=[idle_radius, wait_radius],
            E=_response(points, E, idle_radius, monotone),
            L=_response(points, L, wait_radius, monotone),
        )
        if model in ("target", "split", "other"):
            item.update(target=m, other=[v - x for v, x in zip(misses, m, strict=True)])
        frontier.append(item)
        if not k:
            break
        k -= 1
    if not frontier:
        raise ArithmeticError("large correction must remove all inversions")
    result = dict(compatible=frontier[0]["radius"] == [0, 0], frontier=frontier)
    if not result["compatible"]:
        # One inclusion-minimal inconsistent subset, not necessarily unique.
        subset = scope
        for i in reversed(scope):
            smaller = [j for j in subset if j != i]
            if find(0, 0, smaller) is None:
                subset = smaller
        result.update(
            conflict=subset,
            requirements=[
                dict(
                    higher=i,
                    lower=j,
                    radius_if_comparable=[r, s],
                    one_of=list(map(list, choices)),
                )
                for i, j, r, s, choices in pairs
                if i in subset and j in subset
            ],
        )
    return result


def _group(rows, keys, bound, names):
    def flatten(key):
        return [v for r in rows for v in r["observations"][key]]

    columns = [flatten(k) for k in keys]
    M, E, L = map(flatten, ("M", "E", "L"))
    box = (
        [[0, m] for m in M]
        if bound == "whole"
        else [
            v
            for r in rows
            for v in r["issued"]["conditional_box" if bound == "first" else "count_box"]
        ]
    )
    out = {}
    for model in names:
        item = check(columns, M, box, E, L, model)
        original = [r[bound][model]["all_monotone"] for r in rows]
        # Same order alone reduces exactly to the existing two-point test.
        for sl, old in zip((slice(2), slice(2, 4)), original, strict=True):
            sub = check([c[sl] for c in columns], M[sl], box[sl], E[sl], L[sl], model)
            if sub["compatible"] != old:
                raise ArithmeticError("two-point and order tests disagree")
        if item["compatible"] and not all(original):
            raise ArithmeticError("joint implies both projections")
        item.update(
            per_order=original,
            excluded_only_together=all(original) and not item["compatible"],
        )
        if not item["compatible"]:
            weaker = check(columns, M, box, E, L, model, monotone=False)
            weaker["per_order"] = [
                check(
                    [c[sl] for c in columns],
                    M[sl],
                    box[sl],
                    E[sl],
                    L[sl],
                    model,
                    monotone=False,
                )["compatible"]
                for sl in (slice(2), slice(2, 4))
            ]
            if not all(
                a <= b for a, b in zip(original, weaker["per_order"], strict=True)
            ):
                raise ArithmeticError("monotonicity implies equal-input consistency")
            if any(
                not any(
                    all(a <= b for a, b in zip(v["radius"], w["radius"], strict=True))
                    for v in weaker["frontier"]
                )
                for w in item["frontier"]
            ):
                raise ArithmeticError(
                    "nonmonotone radii cannot require larger corrections"
                )
            item["deterministic"] = weaker
        item["equal_input_compatible"] = (
            item["compatible"] or item["deterministic"]["compatible"]
        )
        out[model] = item
    return dict(background=list(keys), bounds=box, models=out)


def across_orders(rows, *, equal_bases):
    """Consume identity-checked reports in canonical layout order."""
    if set(rows) != {"forward", "reverse"}:
        return dict(excluded="two_orders_required")
    pair = [rows[k] for k in ("forward", "reverse")]
    if any("excluded" in r or "whole" not in r for r in pair):
        return dict(excluded="unqualified_order")
    if equal_bases is not True:
        return dict(excluded="absolute_addresses_differ_or_unknown")
    out = dict(
        assumption="one_componentwise_nondecreasing_function_per_response_across_orders",
        points=["forward_0", "forward_p", "reverse_0", "reverse_p"],
        units=["cycles", "warp_cycles"],
        whole=_group(pair, ("J", "G", "W"), "whole", ("base", "total")),
    )
    if all("count" in r for r in pair):
        for bound in ("count", "first"):
            if all(bound in r for r in pair):
                out[bound] = _group(pair, ("J", "T", "O", "W"), bound, MODELS)
    else:
        out["sources_excluded"] = "two_eligible_source_projections_required"
    return out
