"""Can one integer retain specific guarantees across launches of one map?

A post-selection comparison only. This module never supplies a pad to a
kernel, combines measured times, or proposes an alternative ranking.
"""

import ast
from collections import Counter
from hashlib import sha256
import json

from .expression import audit


def _identity(cfg):
    """Sufficient test for identical coordinates. Parsing has already succeeded."""
    spec = dict(cfg)
    spec["matrix"] = {k: v for k, v in cfg["matrix"].items() if k != "name"}
    bx, by = spec.pop("block")
    gx, gy = spec.pop("grid")
    spec.setdefault("domain", [0, gx * bx, 0, gy * by])
    for op in spec["accesses"]:
        for key in ("row", "col", "where"):
            term = op.get(key)
            if isinstance(term, str):
                try:
                    tree = ast.parse(term.strip(), mode="eval")
                except SyntaxError as e:
                    raise ValueError("cannot certify a common global map") from e
                if any(
                    isinstance(node, ast.Name)
                    and node.id not in {"x", "y", "t", "R", "W"}
                    for node in ast.walk(tree)
                ):
                    raise ValueError(
                        "use global coordinates and a fixed domain for a launch comparison"
                    )
    return json.dumps(
        spec, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _common(sets):
    """Output a lower bound on disagreement and one irreducible obstruction."""
    counts = Counter(x for s in sets for x in set(s))
    matched = max(counts.values(), default=0)
    overlap = sorted(x for x, n in counts.items() if n == len(sets))
    minimum = len(sets) - matched
    result = dict(common=overlap, minimum_conflicts=minimum)
    if not overlap:
        indices = list(range(len(sets)))
        for i in reversed(range(len(sets))):
            remaining = [j for j in indices if j != i]
            if remaining and not set.intersection(*(set(sets[j]) for j in remaining)):
                indices = remaining
        result["conflict"] = indices
    return result


def _active(view):
    proof = view["access_proof"]
    trace = view["comparisons"]["decisions"]
    pad = view["pad"]
    if trace:
        final = trace[-1]
        frontier = final["frontier"]
        if final["chosen"] != pad or not frontier or min(frontier) != pad:
            raise ArithmeticError("the last ranking does not certify this output")
        stage = final["stage"]
    else:
        if pad or not proof.get("obstruction"):
            raise ArithmeticError("absent ranking without a full obstruction")
        stage, frontier = "obstruction", [0]
    c = view["access_input"]
    return dict(
        grid=list(c["grid"]),
        block=list(c["block"]),
        pad=pad,
        reasons=proof["reasons"],
        last_stage=stage,
        frontier=frontier,
        allowance_lines=proof["allowance_lines"],
        D=proof["resource_D"]["selected"],
    )


def _d_increases(before, after):
    """One witness per D family. Every declared geometry must pass."""
    if "per_geometry" not in before:
        return {k: [a, after[k]] for k, a in before.items() if after[k] > a}
    hits = {}
    if after["binary"] > before["binary"]:
        hits["binary"] = [before["binary"], after["binary"]]
    for left, right in zip(before["per_geometry"], after["per_geometry"], strict=True):
        for k, v in left.items():
            if right[k] > v:
                hits.setdefault(k, [v, right[k]])
    return hits


def _dominance_check(views):
    """All common pads preserving tied V, Q0 and componentwise selected D.

    In a positive D decision any such pad strictly improves baseline D
    by transitivity. Reopen proposals rejected by the local H comparison
    against zero. Only a launch used to bound this search must have an
    unreduced domain. Every retained value is checked on all launches.
    """
    supported = []
    for i, view in enumerate(views):
        p = view["access_proof"]
        if (
            p["primary_pad"] != 0
            or p["allowance_lines"]
            or p["reasons"] not in ([], ["D"])
            or (view["pad"] and p["search_limit"] != view["max_pad"])
        ):
            return dict(
                excluded="requires_zero_primary_zero_allowance_D_or_identity_and_full_range"
            )
        if view["pad"]:
            if p["reasons"] != ["D"] or p["reference_pad"] != view["pad"]:
                raise ArithmeticError("invalid D certificate")
            removed = {r["pad"] for r in p["zero_comparison"]["excluded"]}
            values = sorted((set(p["distribution"]["choices"]) | removed) - {0})
            if view["pad"] not in values:
                raise ArithmeticError("D winner is absent from its domain")
            supported.append(dict(index=i, positive_proposals=values))
    if not supported:
        return dict(excluded="identity_already_common")
    candidates = sorted(
        set.intersection(*(set(x["positive_proposals"]) for x in supported))
    )
    result = dict(
        necessary_domains=supported, candidates=candidates, checks=[], common=[]
    )
    if not candidates:
        return result
    for i, view in enumerate(views):
        old = view["access_proof"]
        controls = view["comparisons"]
        if not set(candidates) <= {r["pad"] for r in controls["rows"]}:
            more = audit(view["access_input"], candidates)
            if more["access_proof"] != old:
                raise ArithmeticError("additional controls changed the proof")
            controls = more["comparisons"]
        bypad = {r["pad"]: r for r in controls["rows"]}
        gaps = {r["pad"]: r for r in controls["witnesses"]}
        for value in candidates:
            r = bypad[value]
            v = r.get("V", {}).get("relation")
            q = r.get("Q0", {}).get("allowed")
            d = r.get("D")
            reasons = []
            if v == "failed" or v == "strict":
                reasons.append("V")
            if q is False:
                reasons.append("Q0")
            increase = _d_increases(old["resource_D"]["selected"], d) if d else {}
            if increase:
                reasons.append("D")
            if not reasons and (v != "equivalent" or not q or not d):
                raise ArithmeticError(
                    "incomplete comparison cannot certify a common pad"
                )
            item = dict(index=i, pad=value, V=v, Q0=q, D=d, failed=reasons)
            if increase:
                item["D_increases"] = increase
            if value in gaps:
                item["witness"] = gaps[value]
            result["checks"].append(item)
    failed = {x["pad"] for x in result["checks"] if x["failed"]}
    result["common"] = [p for p in candidates if p not in failed]
    return result


def _compare_verified(views):
    if len(views) < 2:
        raise ValueError("two or more distinct launches required")
    fixed = {_identity(r["access_input"]) for r in views}
    if len(fixed) != 1:
        raise ValueError("the target map, effective domain and model must be identical")
    rows = [_active(r) for r in views]
    if len({(tuple(r["grid"]), tuple(r["block"])) for r in rows}) != len(rows):
        raise ValueError("duplicate launch")
    matrix = views[0]["access_input"]["matrix"]
    return dict(
        fixed_input_sha256=sha256(fixed.pop()).hexdigest(),
        max_pad=views[0]["max_pad"],
        bytes_per_extra_element=matrix["rows"] * matrix.get("element_bytes", 4),
        launches=rows,
        decisions=_common([[r["pad"]] for r in rows]),
        before_integer=_common([r["frontier"] for r in rows]),
        tied_V_Q0_and_selected_D=_dominance_check(views),
        scope="fixed_global_target_map_not_runtime_or_all_feasible_pads",
        selection_affected=False,
    )


_RESOURCE_TESTS = (
    "placement_mod",
    "placement_permutation",
    "binary",
    "group_mod",
    "slice_mod",
    "group_xor",
    "slice_xor",
)


def _cover(failures):
    """All inclusion-minimal sets of retained conditions excluding every pad."""
    from itertools import combinations

    if not failures:
        raise ArithmeticError("pad0 must retain V and coverage")

    def viable(active):
        return sorted(p for p, tests in failures.items() if active.isdisjoint(tests))

    family = []
    examples = []
    for n in range(1, len(_RESOURCE_TESTS) + 1):
        for items in combinations(_RESOURCE_TESTS, n):
            chosen = frozenset(items)
            if any(base <= chosen for base in family) or viable(chosen):
                continue
            family.append(chosen)
            # Every immediate subset of this minimal obstruction admits a pad.
            examples.append(
                dict(
                    required=list(items),
                    drop={k: min(viable(chosen - {k})) for k in items},
                )
            )
    return dict(
        common=viable(set(_RESOURCE_TESTS)),
        without_placement=viable(set(_RESOURCE_TESTS[2:])),
        minimal_conflicts=examples,
    )


def _obligations(views, common):
    """Reopen the entire integer domain after freezing the chosen D bounds."""
    if "common" not in common:
        return dict(excluded=common["excluded"])
    if common["common"]:
        return dict(
            feasible_even_with_all_tests=common["common"][0], minimal_conflicts=[]
        )
    domain = range(views[0]["max_pad"] + 1)
    failures = {p: {} for p in domain}
    excluded = {}
    for i, view in enumerate(views):
        # The original D proposals cannot be used as a search domain when
        # testing necessity: they already require the full set of guards.
        full = audit(view["access_input"], list(domain))
        proof = view["access_proof"]
        if full["access_proof"] != proof:
            raise ArithmeticError("comparison changed the original selection")
        chosen = proof["resource_D"]["selected"]
        rows = full["comparisons"]["rows"]
        if [r["pad"] for r in rows] != list(domain):
            raise ArithmeticError("missing layout in full comparison")
        for row in rows:
            p = row["pad"]
            v = row.get("V", {}).get("relation")
            q = row["Q0"]
            if v in ("failed", "strict"):
                excluded.setdefault(p, dict(index=i, reason="V", relation=v))
                continue
            if row["first"] == "Q" and q.get("allowed") is False:
                excluded.setdefault(
                    p, dict(index=i, reason="coverage", bound=q["cardinality"])
                )
                continue
            if (p and v != "equivalent") or "allowed" not in q or not row.get("D"):
                raise ArithmeticError("missing V, coverage or D comparison")
            for field, (bound, value) in _d_increases(chosen, row["D"]).items():
                failures[p].setdefault(field, dict(index=i, selected=bound, candidate=value))
            tests = q.get("placement")
            failed = False
            if tests:
                for name in ("mod", "permutation"):
                    cell = tests[name]
                    if cell["max_delta"] > 0:
                        if "per_geometry" in tests:
                            idx, witness = max(enumerate(tests["per_geometry"]),
                                               key=lambda item: item[1][name]["max_delta"])
                            cell = dict(geometry=idx, **witness[name])
                        failures[p].setdefault("placement_" + name, dict(index=i, **cell))
                        failed = True
            if failed == q["allowed"]:
                raise ArithmeticError("inconsistent placement witness")
    pools = {p: r for p, r in failures.items() if p not in excluded}
    result = _cover(pools)
    if result["common"] != common["common"]:
        raise ArithmeticError("two full-domain checks disagree")
    result.update(
        mandatory=["V_equivalent_to_baseline", "coverage_no_worse_than_baseline"],
        tests=list(_RESOURCE_TESTS),
        excluded=[dict(pad=p, **excluded[p]) for p in sorted(excluded)],
        failures=[dict(pad=p, witnesses=row) for p, row in sorted(pools.items())],
    )
    return result


def compare(configs, *, minimal=False):
    """Compare a sequence of anonymous scalar maps, differing only by launch."""
    if not isinstance(configs, (list, tuple)) or not all(
        isinstance(c, dict) for c in configs
    ):
        raise ValueError("provide a sequence of exported scalar maps")
    views = [audit(c) for c in configs]
    result = _compare_verified(views)
    if minimal:
        result["obligations"] = _obligations(views, result["tied_V_Q0_and_selected_D"])
    return result


def menu(preset, *, minimal=False):
    """Use every original launch listed for a preset with an independent pitch."""
    from .model import export_accesses, presets

    item = presets().get(preset)
    if not item or not item["target"]:
        raise ValueError("choose a preset with one independent target")
    return compare(
        [export_accesses(dict(preset=preset, **launch)) for launch in item["launches"]],
        minimal=minimal,
    )
