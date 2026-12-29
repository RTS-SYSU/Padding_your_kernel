"""Read the final decision without reopening the search or changing a comparison."""

from .api import digest


def _comparison(row, winner, stage):
    """A surviving rival relative to the chosen integer at this stage only."""
    kinds = []
    out = dict(relative_to=winner["pad"])
    if stage in ("co_location", "block_footprint"):
        for key in ("growth", "totals"):
            diff = [x - y for x, y in zip(row[key], winner[key], strict=True)]
            out[key + "_delta"] = diff
            if any(diff):
                if not min(diff) < 0 < max(diff):
                    raise ArithmeticError("ordered block rivals on one frontier")
                kinds.append(key + "_incomparable")
        out["relations"] = kinds or ["same_growth_and_totals"]
        return out
    if row.get("V_gain") and row.get("V_loss"):
        kinds.append("V_incomparable")
        # The loss certificate is for rival <= winner. The other is reversed.
        out["V"] = dict(
            rival_le_choice_fails=row["V_loss"],
            choice_le_rival_fails=row["V_gain"],
        )
    if stage == "V":
        out["relations"] = kinds or ["same_V"]
        return out
    r = row["R"]
    if r["baseline"] != winner["pad"] or r["candidate"] != row["pad"]:
        raise ArithmeticError("mismatched rival orientation")
    up, down = r["increase"], r["decrease"]
    # A failed forward test may have stopped before the reverse witness.
    if up and not down and row.get("opposing_limits"):
        rev = row["opposing_limits"][1]
        down = [dict(rev, before=rev["after"], after=rev["before"])]
    axes = {v["axis"] for v in up + down}
    if up and down:
        kinds.append("QD_incomparable" if axes == {"Q", "D"} else "R_incomparable")
    elif axes == {"binary"}:
        kinds.append("binary_only")
    elif axes:
        # Do not infer equivalence from a one-directional, incomplete record.
        kinds.append("other_resource_witness")
    out["resource"] = dict(
        cheaper_for_rival=down, dearer_for_rival=up, scope=r["cardinality_scope"]
    )
    out["relations"] = kinds or ["same_VR"]
    return out


def _step(stage, step, per_pad, candidates):
    rows = {r["pad"]: r for r in step["rows"]}
    p, frontier = step["chosen"], step["frontier"]
    if p != min(frontier) or len(rows) != len(step["rows"]):
        raise ArithmeticError("invalid frontier")
    winner = rows[p]
    alternatives = []
    counts = {}
    decisions = []
    for q, r in rows.items():
        reason = r["reason"]
        counts[reason] = counts.get(reason, 0) + 1
        item = dict(pad=q, reason=reason)
        if "by" in r:
            item["by"] = r["by"]
        if stage == "supplement":
            item["certificates"] = candidates[q]
        if "allowance_lines" in r:
            item["allowance_lines"] = r["allowance_lines"]
        if reason == "storage":
            delta = (q - p) * per_pad
            if delta <= 0 or delta != r.get("extra_bytes", delta):
                raise ArithmeticError("wrong storage contrast")
            alternatives.append(
                dict(pad=q, more_bytes=delta, **_comparison(r, winner, stage))
            )
        elif reason not in ("chosen", "minimum"):
            item["witness"] = {
                k: r[k]
                for k in (
                    "strict",
                    "V_loss",
                    "V_gain",
                    "other_lines",
                    "growth",
                    "totals",
                )
                if k in r
            }
        decisions.append(item)
    if set(frontier) != {a["pad"] for a in alternatives} | {p}:
        raise ArithmeticError("incomplete storage comparison")
    return dict(
        stage=stage,
        chosen=p,
        frontier=frontier,
        decision="storage" if alternatives else "single",
        counts=counts,
        rivals=alternatives,
        considered=decisions,
    )


def describe(selection):
    """A reason for qualification and a reason for the particular integer."""
    if selection.get("status") == "not_applicable":
        return dict(status="not_applicable", pad=None)
    a = selection["access_proof"]
    m = selection["access_input"]["matrix"]
    per_pad = m["rows"] * m.get("element_bytes", 4)
    p = selection["pad"]
    if per_pad * p != a["extra_storage_bytes"]:
        raise ArithmeticError("inconsistent allocation")
    sup = a.get("supplement") or {}
    candidates = {x["pad"]: x["reasons"] for x in sup.get("candidates", [])}
    steps = [_step(s["stage"], s, per_pad, candidates) for s in a.get("decisions", [])]
    if p and (not steps or steps[-1]["chosen"] != p):
        raise ArithmeticError("final choice not justified")
    zero = [
        dict(scope=name, pad=x["pad"])
        for name, group in (("R", a), ("block", a.get("block_footprint", {})))
        for x in group.get("zero_comparison", {}).get("excluded", [])
    ]
    r = a.get("selected_to_zero", {})
    front = steps[-1] if p else {}
    q = a["Q"]
    v = a.get("request_witness", {})
    relative = dict(
        selected_le_zero_fails=v.get("increase"),
        zero_le_selected_fails=v.get("decrease"),
        six_delta={
            k: y - x
            for k, x, y in zip(
                a["geometry_fields"],
                selection["fixed_geometry"][0]["six"],
                selection["fixed_geometry"][-1]["six"],
                strict=True,
            )
        },
        resource=r,
    )
    support = {}
    if a["positions"]["changed"]:
        support["H"] = a["positions"]["strict_witnesses"]
    for key, value in sup.get("witnesses", {}).items():
        if key == "position":
            support[key] = value["strict"]
        elif key == "exclusive_write":
            support[key] = dict(
                peak=[
                    sup["write_eligibility"]["baseline"]["lines"]["peak"],
                    value["ownership"]["lines"]["peak"],
                ]
            )
    block = a.get("block_footprint")
    if block and block["choice"]:
        support[block["reason"]] = dict(
            axes=block["axes"],
            baseline=block["baseline"],
            selected=block["selected"]["totals"],
            growth=block["growth"],
            cap=block["upper_bound"],
            merge=block.get("local_witness"),
        )
    if "V" in a["reasons"]:
        support["V"] = a["unit_improvements"]
    for key in ("Q", "D"):
        if key in a["reasons"]:
            support[key] = [w for w in r["decrease"] if w["axis"] == key]
    if set(support) != set(a["reasons"]) or any(not x for x in support.values()):
        raise ArithmeticError("unaccounted structural improvement")
    return dict(
        status=selection["decision"],
        pad=p,
        input_sha256=selection["input_sha256"],
        proof_sha256=digest(a),
        primary=a["primary_pad"],
        reference=a["reference_pad"],
        pool=front.get("stage", "zero"),
        reasons=a["reasons"],
        qualification=support,
        choice=front.get("decision", "keep_zero"),
        frontier=front.get("frontier", [0]),
        selected_vs_zero=relative,
        storage_bytes=per_pad * p,
        read_line_allowance=q["allowance_lines"],
        common_subset_growth_bounds_B=[q["lower_B"], q["upper_B"]],
        steps=steps,
        excluded_by_zero=zero,
        scope=dict(
            max_pad=selection["max_pad"],
            representatives_up_to=a["search_limit"],
            period=a.get("period"),
            obstruction=a.get("obstruction"),
            considered_means="stage_representatives_only",
        ),
    )
