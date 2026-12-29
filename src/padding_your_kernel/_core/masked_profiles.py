"""Accumulate masked projections once, preserving the identity each proof uses."""

from collections import Counter, defaultdict

from .block_signatures import families
from .parametric import WarpOp
from .read_positions import _group
from .read_runs import compressed


def _shape(coords, q):
    r, c = (min(p[i] for p in coords if p is not None) // q * q for i in (0, 1))
    return tuple(None if p is None else (p[0] - r, p[1] - c) for p in coords)


def collect(obj, counter):
    launch = obj.launch
    obj.masked_ctas = []
    obj.masked_incidence = []
    obj.masked_roles = [Counter() for _, ops in launch.phases for _ in ops]
    obj.read_copies = Counter()
    obj.masked_families = []
    if not compressed(obj, counter):
        _explicit(obj, counter)
    if not obj.masked_ctas:
        raise ValueError("no active target accesses")
    for role in obj.masked_roles:
        for op, n in role.items():
            counter.add(op, n)


def _explicit(obj, counter):
    normalized = {}
    launch, q = obj.launch, obj.q
    writes = any(op.kind == "st" for _, ops in launch.phases for op in ops)
    for family in families(launch, q, keep_members=writes):
        n = family.copies
        requests, threads = Counter(), defaultdict(set)
        # A broadcast coordinate need be stored only once in the same CTA.
        coords = {}
        for step in launch.steps(*family.block, with_roles=True):
            same = defaultdict(list)
            for w, op, role in step:
                pts = tuple(
                    coords.setdefault(p, p) if p is not None else None
                    for p in op.coords
                )
                raw = WarpOp(obj.matrix, op.kind, pts)
                requests[w, raw] += 1
                for lane, pt in enumerate(pts):
                    if pt is not None:
                        threads[w, lane, op.kind].add(pt)
                if op.kind == "ld":
                    same[role].append(frozenset(pts) - {None})
                key = op.kind, _shape(pts, q)
                if key not in normalized:
                    normalized[key] = WarpOp(obj.matrix, *key)
                obj.masked_roles[role][normalized[key]] += n
            for warps in same.values():
                _group(warps, q, n, obj.read_copies)
        if not coords:
            continue
        low = min(coords)[0], min(c for _, c in coords)
        high = max(coords)[0], max(c for _, c in coords)
        family.check(obj.matrix, low, high)
        for (_, _, kind), points in threads.items():
            counter.threads.add_group(kind, points, n)
        obj.masked_families.append(family)
        obj.masked_ctas.append(family.block)
        obj.masked_reads.append(
            tuple(dict.fromkeys(op for _, op in requests if op.kind == "ld"))
        )
        obj.masked_incidence.append((family.block, n, requests))
