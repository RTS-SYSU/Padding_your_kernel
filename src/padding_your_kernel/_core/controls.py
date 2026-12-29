"""Static, read-only comparisons after the deterministic decision is complete."""

from collections import defaultdict

from .index_demand import data, dominates, no_worse
from .map_selection import FIELDS
from .parametric import _integer
from .transport import upper_deficit
from .request_order import shortage


def proposals(width, sector, line):
    """Pitch-only comparisons. They never change P_max or round down a request."""
    return {
        "unchanged": 0,
        "one_element": 1,
        "sector_aligned": (-width) % sector,
        "line_aligned": (-width) % line,
        "one_line": line,
        "odd_lines": (line - width) % (2 * line),
    }


def _order(obj, i):
    v = obj.requests.better_or_equal(i, 0)
    six, old = obj.a[i], obj.a[0]
    out = dict(
        allowed=v,
        relation=("equivalent" if six == old else "strict") if v else "failed",
        per_request=obj.requests.pointwise(i),
        six=list(six),
    )
    if not v:
        rises = {k: [a, b] for k, a, b in zip(FIELDS, old, six, strict=True) if b > a}
        if rises:
            out["increases"] = rises
        else:
            before, after = obj.requests.histogram(0), obj.requests.histogram(i)
            for group in sorted(before):
                failed = shortage(before[group], after[group])
                if failed:
                    out["unmatched_role"] = dict(
                        direction=group[0], role=group[1], **failed
                    )
                    break
            if "unmatched_role" not in out:
                raise ArithmeticError("missing transport counterexample")
    return out


def _witness(obj, row):
    v = row.get("V", {})
    if "unmatched_role" in v:
        role = v["unmatched_role"]
        key = role["direction"], role["role"]
        before = obj.requests.histogram(0)[key]
        after = obj.requests.histogram(obj.index(row["pad"]))[key]
        gap = upper_deficit(before, after)
        if gap["minimum_unmatched"] <= 0:
            raise ArithmeticError("matching and upward-closed bound disagree")
        return dict(type="role_deficit", direction=key[0], role=key[1], **gap)
    q = row["Q0"]
    if q.get("allowed") is not False:
        return None
    # State the observed obstruction separately from any allowance used
    # by H or the supplemental proofs. Never impute the missing curves.
    if q.get("placement"):
        place = q["placement"]
        family = max(("mod", "permutation"), key=lambda k: place[k]["max_delta"])
        if "per_geometry" in place:
            idx, entry = max(enumerate(place["per_geometry"]),
                             key=lambda pair: pair[1][family]["max_delta"])
            item = entry[family]
        else:
            idx, item = 0, place[family]
        return dict(
            type="placement_deficit", geometry=idx,
            family=family,
            minimum_uniform_allowance_lines=item["max_delta"],
            ways=item["ways"],
            slice_lines=item["slice_lines"],
            baseline=item["before"],
            candidate=item["after"],
        )
    curve = q["cardinality"]
    bound = curve.get("witness_delta", curve.get("max_delta"))
    return dict(
        type="cardinality_deficit",
        at=curve["at"],
        allowance_lower_bound_lines=bound,
        exact_for_cardinality=curve["method"] != "full",
    )


def _relation(candidate, reference):
    if candidate == reference:
        return "equal"
    if dominates(candidate, reference):
        return "strict"
    if no_worse(candidate, reference):
        return "binary_only"
    return "unprotected"


def _obstruction(proof, p):
    full = proof["obstruction"]["full"]
    sizes = full["max_lines_by_pad"]
    q = full["separated_period"]
    i = p if p < q else q + p % q
    return dict(
        allowed=False,
        cardinality=dict(
            method="full",
            at="full",
            base_lines=sizes[0],
            candidate_lines=sizes[i],
            witness_delta=sizes[i] - sizes[0],
            block=full["blocks"][full["witness_index_by_pad"][i]],
        ),
    )


def _check(obj, proof, p):
    """Record only the first failing V/Q0 guard. Do not reject the other branches."""
    if obj is None:
        if p:
            # Every distinct CTA line occurs in at least one read request.
            # A sum over *actual copies* may therefore refute V as well.
            full = proof["obstruction"]["full"]
            period = full["separated_period"]
            i = p if p < period else period + p % period
            lo = full["read_line_total_lower_by_pad"][i]
            old = full["baseline_warp_lines"]
            v = dict(baseline_warp_lines=old, candidate_warp_lines_lower=lo)
            if lo > old:
                v.update(allowed=False, relation="failed", method="sum_of_CTA_unions")
                return dict(first="V", V=v, Q0=_obstruction(proof, p), omitted="D")
            v.update(allowed=None, relation="unresolved", method="lower_bound_only")
            return dict(first="Q", V=v, Q0=_obstruction(proof, p), omitted="D")
        return dict(
            first="identity", Q0=dict(allowed=True), D=proof["resource_D"]["base"]
        )
    i = obj.index(p)
    v = _order(obj, i)
    score = obj.index_score(p)
    base = obj.index_score(0)
    primary = proof["primary_pad"]
    relative = _relation(score, obj.index_score(primary))
    equal = obj.requests.equivalent(i, obj.index(primary))
    item = dict(
        V=v,
        D=data(score),
        D_vs_base=_relation(score, base),
        D_vs_primary=relative,
        V_tied_with_primary=equal,
        strict_D_candidate=False,
    )
    if not v["allowed"]:
        return dict(item, first="V", Q0=dict(omitted="failed_V"))
    ok, metric, tests = obj.reads.assess(p)
    item["Q0"] = dict(allowed=ok, cardinality=metric, placement=tests)
    if not ok:
        return dict(item, first="placement" if tests else "Q")
    item["R_candidate"] = p in proof["distribution"]["choices"] and p != primary
    item["strict_D_candidate"] = item["R_candidate"] and relative == "strict"
    if p == 0:
        step = "identity"
    elif v["relation"] == "strict":
        step = "V_strict"
    else:
        step = "D_" + item["D_vs_base"]
    return dict(item, first=step)


def comparisons(obj, result, config, requested):
    """Re-use the completed solution, including the conservative mixed certificate."""
    maximum, pad = result["max_pad"], result["pad"]
    proof = result["access_proof"]
    m = config["matrix"]
    size, width, rows = m.get("element_bytes", 4), m["width"], m["rows"]
    line, sector = proof["line_elements"], result["sector_bytes"] // size
    rules = proposals(width, sector, line)
    labels = defaultdict(list)
    excluded = {}
    for k, p in rules.items():
        if p <= maximum:
            labels[p].append(k)
        else:
            excluded[k] = p
    for p in requested:
        if not _integer(p) or p > maximum:
            raise ValueError("comparison pad outside [0, max_pad]")
        if "requested" not in labels[p]:
            labels[p].append("requested")
    labels[pad].append("selected")
    entries = []
    for p in sorted(labels):
        record = _check(obj, proof, p)
        entries.append(
            dict(
                pad=p,
                pitch_elements=width + p,
                extra_storage_bytes=p * rows * size,
                rules=labels[p],
                **record,
            )
        )
    witnesses = [
        dict(pad=row["pad"], **proof_item)
        for row in entries
        if (proof_item := _witness(obj, row)) is not None
    ]
    return dict(
        rules=rules,
        outside_limit=excluded,
        rows=entries,
        witnesses=witnesses,
        decisions=proof.get("decisions", []),
        selected=dict(
            pad=pad, reasons=proof["reasons"], allowance_lines=proof["allowance_lines"]
        ),
        scope="comparison_to_pad0_under_V_Q0_D_only",
        warning="Failing V or Q0 does not decide the bounded-cost branches or GPU time.",
    )
