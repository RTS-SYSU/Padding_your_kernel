"""Two local equivalence relations on logical points, per CTA and direction."""

from .incidence import blocks


def points(rows):
    """Only the sole owner, or -1 when there are multiple logical requests."""
    owners = {"ld": {}, "st": {}}
    for key, (_, kind, coords, n) in enumerate(rows):
        side = owners[kind]
        for xy in set(coords) - {None}:
            side[xy] = key if n == 1 and xy not in side else -1
    for direction, side in owners.items():
        if len(side) > 1:
            coords = sorted(side)
            yield direction, coords, [side[pt] for pt in coords]


def groups(tags, owner, ratio):
    """Shared sectors and the portion of each line between its extreme shared points."""
    sectors, lines = [], []
    i = shared = 0
    last = None
    while i < len(tags):
        tag = tags[i]
        name = owner[i]
        active = name < 0
        j = i + 1
        while j < len(tags) and tags[j] == tag:
            active |= owner[j] != name
            j += 1
        if active:
            shared += j - i
            sectors.append((i, j - 1))
            label = tag // ratio
            if label == last:
                lines[-1] = (lines[-1][0], j - 1)
            else:
                lines.append((i, j - 1))
            last = label
        i = j
    return (sectors, lines), shared


def _pair(i, active, owner):
    if owner[i] < 0:
        return [i, i]
    lo, hi = active
    return [i, next(t for t in range(lo, hi + 1) if owner[t] != owner[i])]


def split(shape, other, owner, ratio):
    """Find a strict comparison by the endpoints of an old class.

    Two different sole owners are sufficient. If the two endpoints have the
    same sole owner, a third point in that shared sector connects them.
    """
    sectors, lines = shape
    for i, j in sectors:
        if other[i] == other[j]:
            continue
        if owner[i] >= 0 and owner[i] == owner[j]:
            _, k = _pair(i, (i, j), owner)
            if other[i] != other[k]:
                j = k
            else:
                i = k
        return "sector", [[i, j]]
    for i, j in lines:
        if other[i] // ratio == other[j] // ratio:
            continue
        first = next(r for r in sectors if r[0] == i)
        last = next(r for r in sectors if r[1] == j)
        return "line", [_pair(i, first, owner), _pair(j, last, owner)]
    return None


def _witness(block, kind, coords, failure):
    unit, pairs = failure
    return dict(
        block=list(block),
        kind=kind,
        unit=unit,
        pairs=[[list(coords[x]), list(coords[y])] for x, y in pairs],
    )


def compare(obj, indices):
    """Compare each indicated demand class with zero, once per CTA type.

    A lost relation gives an immediate counterexample. Positive witnesses
    only qualify after checking all represented blocks in both directions.
    """
    u = obj.matrix.words_per_unit(obj.units.sector_bytes)
    ratio = obj.q // u
    result = {
        p: dict(status="equal", merged_classes=[0] * 4) for p in sorted(set(indices))
    }
    live = set(result)
    if not live:
        return result
    for block, copies, rows in blocks(obj, 1):
        for kind, coords, owner in points(rows):
            base = [obj.base + r * obj.matrix.width + c for r, c in coords]
            ref = [v // u for v in base]
            old, a = groups(ref, owner, ratio)
            for p in sorted(live):
                record = result[p]
                tags = [
                    (v + r * p) // u for v, (r, _) in zip(base, coords, strict=True)
                ]
                failure = split(old, tags, owner, ratio)
                if failure:
                    result[p] = dict(
                        status="lost", loss=_witness(block, kind, coords, failure)
                    )
                    live.remove(p)
                    continue
                new, b = groups(tags, owner, ratio)
                deltas = [
                    b - a + len(x) - len(y) for x, y in zip(old, new, strict=True)
                ]
                if min(deltas) < 0:
                    raise ArithmeticError("invalid coarsening")
                if any(deltas):
                    for j, delta in enumerate(deltas):
                        record["merged_classes"][2 * j + (kind == "st")] += (
                            copies * delta
                        )
                    if record["status"] == "equal":
                        proof = split(new, ref, owner, ratio)
                        if proof is None:
                            raise ArithmeticError("missing co-location witness")
                        record.update(
                            status="strict", gain=_witness(block, kind, coords, proof)
                        )
            if not live:
                return result
    return result
