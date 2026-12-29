"""Selection from anonymous requests. Based on the pinned dev3 map_selection."""

import json
from collections import Counter
from types import SimpleNamespace

from .access_input import MaskedLaunch, parse_description, require
from .common_windows import violation
from .index_demand import (
    DEFAULT_CACHE,
    data as resource_data,
    no_worse,
    physical,
)
from .masked_profiles import collect
from .mixed_window import obstruction
from .request_order import RequestOrder
from .ranking import rank, trace, violation as v_failure
from .resources import Reads, separated_period
from .low_bits import discrepancy, modulus_bound
from .parametric import DEFAULT_UNITS, Granularity, _integer
from .positive_counts import signatures
from .request_geometry import Coefficients, cta_upper
from .read_positions import refine
from .position_zero import screen
from . import block_coverage
from .ownership import write_proofs
from .position_order import position_proofs
from .position_cost import minimum_proofs, scan
from .scalar_maps import grouped


FIELDS = (
    "warp_sectors_ld",
    "warp_sectors_st",
    "thread_sectors_ld",
    "thread_sectors_st",
    "warp_lines_ld",
    "warp_lines_st",
)


def _validated(parts, units, max_pad):
    launch, m = parse_description(parts)
    require(
        m.base + m.rows * (m.width + max_pad) * m.element_bytes <= 2**64,
        "invalid storage or allocation",
    )
    units.validate(m.element_bytes, units.line_bytes)
    return launch, m


class _Problem:
    fields = FIELDS

    def __init__(self, parts, units, max_pad, geometries=(DEFAULT_CACHE,), *, parsed=None):
        self.geometries = geometries
        # Only the uniform capacity upper bound uses this single summary.
        self.hardware = max(
            geometries,
            key=lambda h: h.groups * h.ways,
            default=SimpleNamespace(groups=0, ways=0),
        )
        launch, m = parsed or _validated(parts, units, max_pad)
        self.launch, self.matrix, self.units = launch, m, units
        self.max_pad = max_pad
        self.line = units.line_bytes
        self.q = q = m.words_per_unit(self.line)
        self.base = m.base // m.element_bytes
        self.masked_reads = []
        if isinstance(launch, MaskedLaunch):
            counter = Coefficients(m, units)
            collect(self, counter)
        else:
            counter = Coefficients.rectangular(launch, m, units)
        self.warps = counter.warps
        self.shapes = {tuple(sorted(set(op.coords) - {None})) for op in self.warps}
        self.k = modulus_bound(max(map(len, self.shapes), default=0))
        self.reads = Reads(self)
        self.period = separated_period(self)
        self.limit = min(max_pad, q + self.period["period_elements"] - 1)
        # At p >= q no two distinct rows share a label. All cardinalities
        # then repeat modulo q. D may still change on every whole-line lift.
        self.a = counter.table(min(self.limit, 2 * q - 1))
        groups = tuple(sorted(signatures(self)))
        self.columns = [
            (row[2], row[3], *(v for _, seq in groups for v in seq[p]))
            for p, row in enumerate(self.a)
        ]
        self.max_read = [
            max((seq[p][1] for kind, seq in groups if kind == "ld"), default=0)
            for p in range(len(self.a))
        ]
        self.requests = RequestOrder(self)
        self.physical_scores = {}
        self.exclusions = {}
        self.scores = {}
        self.windows = {0: None}
        self.distribution = {}
        self.decisions = {}

    def index(self, p):
        return p if p < self.q else self.q + p % self.q

    def lifts(self, i):
        """Every physical pitch with this demand signature, in ascending order."""
        return (i,) if i < self.q else range(i, self.limit + 1, self.q)

    def score(self, p):
        if p not in self.scores:
            self.scores[p] = discrepancy(
                self.shapes, self.base, self.matrix.width + p, self.q
            )
        return self.scores[p]

    def allowed(self, p):
        i = self.index(p)
        if i not in self.windows:
            if getattr(self.reads, "injective", False):
                self.windows[i] = None
            else:
                self.windows[i] = violation(
                    self.launch, self.matrix, self.line, self.masked_reads, i
                )
        return self.windows[i] is None

    def index_score(self, p):
        if p not in self.physical_scores:
            self.physical_scores[p] = physical(self, p)
        return self.physical_scores[p]

    def admissible(self, p):
        ok, metric, tests = self.reads.assess(p)
        if not ok:
            reason = "placement" if tests else "cardinality"
            # Give a concrete counterexample for each guard that fired.
            # These witnesses never participate in the choice.
            if reason not in self.exclusions or p < self.exclusions[reason]["pad"]:
                item = dict(
                    pad=p,
                    cardinality=metric,
                    resource_D=resource_data(self.index_score(p)),
                )
                if tests:
                    item["placement"] = tests
                self.exclusions[reason] = item
        return ok

    def reference(self):
        """Pareto on role distributions, then physical discrepancy within ties.

        A strictly cheaper V has a smaller coordinate total. Equal totals
        together with dominance imply equal distributions. This lets us
        postpone all tests for V ties until the primary is known. Different
        lifts share V and line equalities, not the resource assignment.
        """
        order = self.requests
        base = self.a[0]
        first = {}
        for i in range(1, len(self.a)):
            if self.a[i] == base or not order.better_or_equal(i, 0):
                continue
            for p in self.lifts(i):
                if self.admissible(p):
                    first[i] = p
                    break
        primary = rank(self, "V", dict.fromkeys([0, *first.values()], 0))
        return primary, self.distribute(primary)

    def distribute(self, primary):
        """Only a stricter named Q or D coordinate can move the V representative."""
        ref = self.index(primary)
        initial = self.index_score(primary)
        choices = [primary]
        counts = Counter()
        for p in range(primary + 1, self.limit + 1):
            i = self.index(p)
            if not self.requests.equivalent(i, ref):
                continue
            counts["ties"] += 1
            if self.score(p) > initial[0] or not no_worse(self.index_score(p), initial):
                counts["D_increased"] += 1
            elif self.reads.comparison(primary, p)["strict"]:
                choices.append(p)
            else:
                counts["no_joint_improvement"] += 1
        choices, self.zero_comparison = screen(self, primary, choices)
        self.distribution = dict(reason="Q_D_after_H_zero", choices=choices, **counts)
        return rank(self, "R", dict.fromkeys(choices, 0))

    def audit(self):
        """Account for every integer in the reduced primary domain, including zeros."""
        rows = []
        primary = self.decisions["V"][0]
        excluded = {r["pad"]: j for j, r in enumerate(self.zero_comparison["excluded"])}
        for p in range(self.limit + 1):
            i = self.index(p)
            fail = v_failure(self, p, 0)
            row = dict(pad=p, demand_class=i)
            if fail is not None:
                row.update(status="fails_V", witness=fail)
            else:
                ok, metric, tests = self.reads.assess(p)
                if not ok:
                    row.update(status="fails_Q", witness=tests or metric)
                elif not self.requests.equivalent(i, self.index(primary)):
                    row.update(status="admitted_other_V", six=list(self.a[i]))
                else:
                    r = self.reads.comparison(primary, p)
                    row.update(
                        status=(
                            "V_representative"
                            if p == primary
                            else "strict_R"
                            if r["strict"]
                            else "R_increased"
                            if r["increase"]
                            else "no_named_gain"
                        ),
                        R=r,
                    )
            if p in excluded:
                if row["status"] != "strict_R":
                    raise ArithmeticError("ineligible zero exclusion")
                row.update(raw_status=row["status"], status="excluded_by_H_zero",
                           zero_certificate_index=excluded[p])
            rows.append(row)
        return dict(
            primary_domain=rows,
            block_footprint=block_coverage.diagnosis(self),
            counts=dict(Counter(row["status"] for row in rows)),
            tail_covered_by_period=self.max_pad - self.limit,
        )

    def choose(self):
        """One final integer, with both the comparison point and the certificate."""
        primary, reference = self.reference()
        selected, positions = refine(self, reference)
        return primary, selected, positions

    def layouts(self, selected):
        """Diagnostic peak bounds for any family covering every target read.

        These enclosures never rank layouts. The upper bound is the CTA
        footprint (or a bounding box), the lower bound a single request.
        """
        pads = tuple(dict.fromkeys((0, selected)))
        if not isinstance(self.launch, MaskedLaunch):
            upper = cta_upper(
                self.launch, self.matrix, self.line, self.index(selected) + 1
            )
        result = []
        for p in pads:
            i = self.index(p)
            lo = self.max_read[i] * self.line
            if isinstance(self.launch, MaskedLaunch):
                hi = self.line * self.reads.full(i)
            else:
                hi = upper[i]
            result.append(
                dict(
                    pad=p,
                    six=list(self.a[i]),
                    D=self.score(p),
                    peak_bounds_B=[lo, hi],
                    resource_D=resource_data(self.index_score(p)),
                )
            )
        return result


def _supplement(obj):
    """Pool equal-count, simultaneous-minimum and exclusive-write witnesses.

    All geometric minima are established on their full domains before the
    remaining guards. More than one witness for a pad gives it no extra vote.
    """
    equal, omega, work = scan(obj)
    pos_checks, regular = position_proofs(obj, equal)
    owner_checks, writers = write_proofs(obj)
    audit, joint = minimum_proofs(obj, omega)
    eligible = dict(regular)
    for pad, row in joint.items():
        if (
            pad not in eligible
            or row["allowance_lines"] < eligible[pad]["allowance_lines"]
        ):
            eligible[pad] = dict(
                row, minima=audit["minimum"], repeated_lines_preserved=True
            )
    # A write-only input cannot produce a pure read witness. Keep both
    # position and ownership witnesses if both hold for a pure write.
    records = {}
    for pool in (eligible, writers):
        for pad, row in pool.items():
            records.setdefault(pad, {})[row["gain"]] = row
    costs = {
        pad: min(t["allowance_lines"] for t in rows.values())
        for pad, rows in records.items()
    }
    pad = rank(obj, "supplement", costs)
    budget = costs.get(pad, 0)
    winners = {
        k: t for k, t in records.get(pad, {}).items() if t["allowance_lines"] == budget
    }
    return pad, dict(
        witnesses=winners,
        candidates=[
            dict(
                pad=p,
                allowance_lines=costs[p],
                reasons=sorted(records[p]),
                resource_D=resource_data(obj.index_score(p)),
            )
            for p in sorted(records)
        ],
        joint_minimum=audit.get("minimum"),
        position_eligibility=pos_checks,
        joint_eligibility=audit.get("eligible", []),
        write_eligibility=owner_checks,
        position_scan=work,
    )


def _read_certificate(obj, p, positions, witnesses):
    """Separate the proved allowance from a measured or exact window difference."""
    if not witnesses or not obj.reads.has_reads:
        return obj.reads.proof(p, positions)
    cert = witnesses["position"]
    b = cert["allowance_lines"]
    # A coordinate or split bound is already a proof for every request subset.
    # A positive bound need not be attained by a union of complete requests.
    common = not b or obj.allowed(p)
    lower = 0
    if not common:
        x, y = obj.windows[obj.index(p)]
        lower = (y - x) * obj.line
    upper = 0 if common else b * obj.line
    if not 0 <= lower <= upper:
        raise ArithmeticError("invalid position allowance")
    return dict(
        cardinality=dict(
            method=cert.get("method", "equal_counts"),
            upper_delta=b,
            base_lines=obj.reads.full(0),
            candidate_lines=obj.reads.full(p),
        ),
        placement=cert["placement"],
        allowance_lines=b,
        all_common=common,
        lower_B=lower,
        upper_B=upper,
        threshold_B=0 if common else None,
    )


def solve(data, units=DEFAULT_UNITS, max_pad=64, geometries=(DEFAULT_CACHE,)):
    """Return the decision and its local state for optional post-selection checks."""
    require(
        isinstance(units, Granularity) and _integer(max_pad),
        "invalid units or padding budget",
    )
    parts = grouped(data)
    launch, matrix = _validated(parts, units, max_pad)
    if isinstance(launch, MaskedLaunch):
        forced = obstruction(launch, units, max_pad, geometries=geometries)
        if forced is not None:
            return _forced(parts, matrix, units, max_pad, geometries, *forced), None
    obj = _Problem(parts, units, max_pad, geometries, parsed=(launch, matrix))
    primary, selected, positions = obj.choose()
    ref = positions["reference_pad"]
    extra = None
    if positions["changed"] or ref:
        p = selected
        reasons = (
            ["H"]
            if positions["changed"]
            else (["V"] if primary else obj.reads.comparison(primary, p)["gains"])
        )
    else:
        p, extra = _supplement(obj)
        reasons = sorted(extra["witnesses"])
    p, footprint = block_coverage.decide(obj, p)
    if footprint and p:
        reasons = [footprint["reason"]]
    witnesses = extra["witnesses"] if extra else {}
    if not 0 <= p <= max_pad or bool(p) != bool(reasons):
        raise ArithmeticError("missing strict reason for selection")
    layouts = obj.layouts(p)
    v = obj.requests.proof(obj.index(p))
    q = _read_certificate(obj, p, positions, witnesses)
    if not v["thread_totals"] or (not witnesses and not v["role_transport"]):
        raise ArithmeticError("request protection failed")
    d = {
        name: resource_data(obj.index_score(x))
        for name, x in (
            ("base", 0),
            ("primary", primary),
            ("reference", ref),
            ("selected", p),
        )
    }
    method = (
        footprint["reason"] if footprint and p
        else "replicated_positions"
        if positions["changed"]
        else witnesses["position"].get("method", "position")
        if "position" in witnesses
        else "exclusive_write"
        if witnesses
        else "common_windows"
        if v["per_request"] and q["all_common"]
        else "resource_envelopes"
    )
    result = _report(
        parts,
        obj.matrix,
        units,
        max_pad,
        layouts,
        primary,
        selected,
        positions,
        extra,
        reasons,
        v,
        q,
        d,
        method,
        obj.k,
        obj.distribution,
        obj,
    )
    if footprint:
        proof = result["access_proof"]
        proof["block_footprint"] = footprint
        if p:
            proof["decisions"].append(dict(
                stage=footprint["reason"], chosen=p, frontier=footprint["frontier"],
                rows=block_coverage.review(obj)["decisions"]))
    if obj.exclusions:
        result["access_proof"]["resource_exclusions"] = obj.exclusions
    return result, obj


def _forced(parts, matrix, units, max_pad, geometries, layout, evidence, k):
    v = dict(
        per_request=True,
        role_transport=True,
        thread_totals=True,
        grew_sectors=0,
        grew_lines=0,
        ratio="inf",
        mask_ratio="inf",
    )
    q = dict(
        cardinality=dict(method="identical_layout", max_delta=0),
        placement=None,
        allowance_lines=0,
        all_common=True,
        threshold_lines=0,
        threshold_B=0,
        lower_B=0,
        upper_B=0,
    )
    d = {
        key: layout["resource_D"]
        for key in ("base", "primary", "reference", "selected")
    }
    positions = dict(
        reference_pad=0,
        reference_D=layout["D"],
        changed=False,
        reason="not_read_only",
        sector_elements=matrix.words_per_unit(units.sector_bytes),
        positions_per_line=units.line_bytes // units.sector_bytes,
    )
    out = _report(
        parts,
        matrix,
        units,
        max_pad,
        [layout],
        0,
        0,
        positions,
        None,
        [],
        v,
        q,
        d,
        evidence["method"],
        k,
        dict(reason="full_window_obstruction", choices=[0]),
        geometries=geometries,
    )
    out["access_proof"]["obstruction"] = evidence
    return out


def _report(
    parts,
    matrix,
    units,
    max_pad,
    layouts,
    primary,
    selected,
    positions,
    extra,
    reasons,
    v,
    q,
    d,
    method,
    k,
    distribution,
    obj=None,
    geometries=None,
):
    p, ref = layouts[-1]["pad"], positions["reference_pad"]
    if obj is not None:
        geometries = obj.geometries
    lower, upper = q["lower_B"], q["upper_B"]
    line_elements = matrix.words_per_unit(units.line_bytes)
    limit = obj.limit if obj else min(max_pad, 2 * line_elements - 1)
    changes = [
        dict(component=field, baseline=old, selected=new)
        for field, old, new in zip(
            FIELDS, layouts[0]["six"], layouts[-1]["six"], strict=True
        )
        if new < old
    ]
    proof = dict(
        status="proved",
        method=method,
        certificate=method,
        maps=sum(len(s["ops"]) for s in parts["phases"]),
        primary_pad=primary,
        reference_pad=ref,
        primary_opportunity=dict(
            exists=ref != 0,
            witness_pad=ref or None,
            direction="V" if primary else "R" if ref else None,
            exhaustive_negative=ref == 0,
            scope="V_strict_with_Q_or_V_equal_with_strict_R_after_H_zero",
        ),
        after_H=selected,
        strict_gain=reasons[0] if reasons else None,
        reasons=reasons,
        search_limit=limit,
        line_elements=line_elements,
        max_modulus=k,
        geometries=[h.data() for h in geometries],
        geometry_fields=list(FIELDS),
        domain=dict(
            multiplicity="logical_requests_per_map",
            windows="all_cardinalities_across_ctas",
            capacity="all_uniform_available_budgets",
            indexing=(
                "modulo_and_band_permutations"
                if geometries
                else "no_physical_declaration"
            ),
        ),
        V=v,
        Q=q,
        positions=positions,
        supplement=extra,
        resource_D=d,
        D0=layouts[0]["D"],
        D=layouts[-1]["D"],
        distribution=distribution,
        unit_improvements=changes,
        allowance_lines=q["allowance_lines"],
        allowance_bytes=q["allowance_lines"] * units.line_bytes,
        extra_storage_bytes=p * matrix.rows * matrix.element_bytes,
        all_common_line_windows=q["all_common"],
        window_delta_B=lower if lower == upper else None,
        window_delta_lower_B=lower,
        window_delta_upper_B=upper,
    )
    selection = dict(
        pad=p,
        max_pad=max_pad,
        rule="V+(Q,D)+H/C+block:local_zero",
        proof=method,
        sector_bytes=units.sector_bytes,
        line_bytes=units.line_bytes,
    )
    stability = dict(
        model=method,
        choice=p,
        layouts=layouts,
        per_request=v["per_request"],
        all_common_line_windows=q["all_common"],
        threshold_B=q["threshold_B"],
        window_delta_upper_B=upper,
        sector_bytes=units.sector_bytes,
        line_bytes=units.line_bytes,
    )
    if obj:
        proof["zero_comparison"] = obj.zero_comparison
        proof["period"] = obj.period
        proof["decisions"] = trace(obj)
        proof["reference_change"] = obj.reads.comparison(primary, ref)
        proof["selected_to_zero"] = obj.reads.comparison(0, p)
        proof["request_witness"] = dict(
            decrease=v_failure(obj, 0, p), increase=v_failure(obj, p, 0)
        )
        proof["curve_methods"] = {
            str(i): value for i, value in sorted(obj.reads.curve_proof.items())
        }
    return dict(
        matrix=matrix.name,
        pad=p,
        pitch_elements=matrix.width + p,
        basis="access_maps",
        sector_bytes=units.sector_bytes,
        line_bytes=units.line_bytes,
        max_pad=max_pad,
        access_proof=proof,
        selection=selection,
        stability=stability,
        fixed_geometry=layouts,
    )


def unordered(stream):
    """Discard phase order and exact repetitions, preserving masks and domains."""
    maps = {}
    for part in stream["phases"]:
        for op in part["ops"]:
            item = dict(op, extent=part["count"])
            key = json.dumps(
                item, sort_keys=True, ensure_ascii=False, separators=(",", ":")
            )
            maps[key] = item
    return dict(
        **{k: v for k, v in stream.items() if k != "phases"},
        accesses=[maps[k] for k in sorted(maps)],
    )


def select_maps(data, *, units=DEFAULT_UNITS, max_pad=64):
    """One deterministic integer for an independent scalar target."""
    return solve(data, units, max_pad)[0]
