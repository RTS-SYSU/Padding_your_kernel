"""One finite decision rule. Budgets, applicable partial orders, then storage."""

from .index_demand import no_worse
from .transport import upper_deficit


def _cheaper(obj, a, b):
    i, j = obj.index(a), obj.index(b)
    return obj.a[i] != obj.a[j] and obj.requests.better_or_equal(i, j)


def violation(obj, a, b):
    """If V(a) <= V(b) fails, one nondecreasing charge certifies it."""
    i, j = obj.index(a), obj.index(b)
    if obj.requests.better_or_equal(i, j):
        return None
    for key, x, y in zip(obj.fields, obj.a[j], obj.a[i], strict=True):
        if y > x:
            return dict(axis=key, before=x, after=y)
    before, after = obj.requests.histogram(j), obj.requests.histogram(i)
    for kind, role in sorted(before):
        key = kind, role
        cut = upper_deficit(before[key], after[key])
        if cut["minimum_unmatched"]:
            return dict(axis="upward_set", kind=kind, role=role, **cut)
    raise ArithmeticError("no V obstruction")


def _strict(obj, q, p):
    if not no_worse(obj.index_score(q), obj.index_score(p)):
        return False
    return obj.reads.comparison(p, q, remember=False)["strict"]


def _groups(obj, front, resource):
    """Exact equivalence suffices. No demand class alone stands for its D."""
    groups = {}
    for p in front:
        key = (obj.index(p),)
        if resource:
            key += (obj.index_score(p),)
            if obj.reads.has_reads:
                for geometry in obj.geometries:
                    a = obj.reads.profile(p, geometry)
                    key += ((frozenset(a.layouts), tuple(a.prefix)),)
        groups.setdefault(key, []).append(p)
    return groups


def rank(obj, stage, costs):
    """Only evaluate a second order on the survivors of the first."""
    if not costs:
        return 0
    if stage not in ("V", "R", "H", "supplement"):
        raise ValueError("unknown stage")
    low = min(costs.values())
    front = sorted(p for p in costs if costs[p] == low)
    lost = {}
    for reason, use, beats in (
        ("V", stage in ("V", "supplement"), _cheaper),
        ("R", stage != "V", _strict),
    ):
        if not use or len(front) < 2:
            continue
        # Compare one representative per exact class. Keep every tied integer.
        groups = _groups(obj, front, reason == "R").values()
        reps = {group[0]: group for group in groups}
        survivors = []
        for p in reps:
            better = next((q for q in survivors if beats(obj, q, p)), None)
            if better is not None:
                lost.update(dict.fromkeys(reps[p], (reason, better)))
                continue
            kept = []
            for q in survivors:
                if beats(obj, p, q):
                    lost.update(dict.fromkeys(reps[q], (reason, p)))
                else:
                    kept.append(q)
            survivors = kept + [p]
        front = sorted(x for p in survivors for x in reps[p])
    winner = front[0]
    obj.decisions[stage] = (winner, costs, lost, front)
    return winner


def trace(obj):
    """Distinguish equivalent alternatives, incomparable costs and the convention."""
    stages = []
    for stage, (winner, costs, lost, front) in obj.decisions.items():
        rows = []
        for p in sorted(costs):
            row = dict(pad=p, allowance_lines=costs[p])
            if p == winner:
                row.update(reason="chosen")
            elif costs[p] > costs[winner]:
                row.update(reason="allowance", by=winner, other_lines=costs[winner])
            elif p in lost:
                reason, by = lost[p]
                row.update(reason=reason, by=by)
                if reason == "V":
                    row["strict"] = violation(obj, p, by)
                else:
                    row["strict"] = obj.reads.comparison(p, by)
                    if stage == "supplement":
                        # A survivor of V pruning may be incomparable on V.
                        row.update(
                            V_loss=violation(obj, p, by), V_gain=violation(obj, by, p)
                        )
            else:
                if p < winner:
                    raise ArithmeticError("nonminimal surviving representative")
                row.update(
                    reason="storage",
                    by=winner,
                    extra_bytes=(p - winner)
                    * obj.matrix.rows
                    * obj.matrix.element_bytes,
                )
                if stage in ("V", "supplement"):
                    row.update(
                        V_loss=violation(obj, p, winner),
                        V_gain=violation(obj, winner, p),
                    )
                if stage != "V":
                    row["R"] = obj.reads.comparison(winner, p)
                    if row["R"]["increase"]:
                        reverse = obj.reads.comparison(p, winner)
                        if reverse["increase"]:
                            row["opposing_limits"] = [
                                row["R"]["increase"][0],
                                reverse["increase"][0],
                            ]
            rows.append(row)
        stages.append(dict(stage=stage, chosen=winner, frontier=front, rows=rows))
    return stages
