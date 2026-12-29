"""Offline paired evidence. Read local NCU output and never invoke a CUDA worker."""

import hashlib
import json
from math import prod
from pathlib import Path
import re

from ._core.access_input import fields, require
from ._core.map_io import loads
from ._core.parametric import _integer
from .counters import parse_csv
from .order_consistency import across_orders
from .timing_bounds import sensitivity
from .evidence import analyze_order, order_contrast, order_envelope
from .layers import _execution, _source_error, _service

_ID = (
    "name",
    "target",
    "kernel",
    "grid",
    "block",
    "pad",
    "device",
    "cubin",
    "seed",
    "input_sha256",
    "output",
)


def _digest(value):
    return hashlib.sha256(value).hexdigest()


def _json_hash(obj):
    return _digest(
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    )


def _sha(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-fA-F]{64}", value))


def _hashes(items):
    return (
        isinstance(items, dict)
        and bool(items)
        and all(isinstance(k, str) and k and _sha(v) for k, v in items.items())
    )


def _capture(log, csv=None):
    text = log.decode("utf-8-sig")
    hashes = dict(log_sha256=_digest(log))
    if csv is not None:
        require(
            not any(s.startswith('"') for s in text.splitlines()),
            "duplicate CSV source",
        )
        text += "\n" + csv.decode("utf-8-sig")
        hashes["csv_sha256"] = _digest(csv)
    lines = [
        s.split(" ", 1)[1]
        for s in text.splitlines()
        if s.startswith(("CHECKED ", "PYK_PROFILE "))
    ]
    require(
        len(lines) == 1 and "==ERROR==" not in text,
        "expected one successful worker receipt",
    )
    h = loads(lines[0])
    require(isinstance(h, dict), "invalid worker receipt")
    if h.get("parameters") is not None:
        # Older package captures store the launch identity via the preset.
        from .model import prepare

        case, params = prepare(h["parameters"])
        require(
            h.get("name") == case["name"]
            and h.get("grid") == list(case["grid"])
            and h.get("block") == list(case["block"])
            and h.get("pad", 0) <= params["max_pad"]
            and h.get("kernel", case["kernel"]) == case["kernel"]
            and h.get("target", case["target"]) == case["target"]
            and h.get("shape", case["shape"]) == case["shape"],
            "preset launch mismatch",
        )
        h.update(kernel=case["kernel"], target=case["target"])
    require(
        all(k in h and h[k] is not None for k in _ID), "incomplete capture identity"
    )
    p = h["pad"]
    require(
        _integer(p, 1) and _integer(h.get("pid"), 1) and _integer(h.get("checks"), 2),
        "expected checked pad0 and positive candidate",
    )
    require(
        isinstance(h["device"], dict)
        and h["device"].get("compute_capability")
        and all(
            isinstance(h[k], str) and h[k]
            for k in ("kernel", "name", "target", "cubin")
        )
        and _sha(h["cubin"])
        and _hashes(h["input_sha256"])
        and _hashes(h["output"])
        and (h.get("original") is None or _sha(h["original"]))
        and _integer(h["seed"]),
        "missing device, binary, input or output identity",
    )
    # A subset of equal base addresses is not evidence that all operand
    # positions were held fixed. Missing addresses still allow single-order tests.
    inputs = h["input_sha256"]
    require(
        h["target"] in inputs and inputs.keys() >= h["output"].keys(),
        "incomplete input allocation identities",
    )
    if h.get("bases") is not None:
        require(_valid_bases(h["bases"], inputs), "incomplete capture addresses")
    warmup = h.get("warmup")
    require(
        isinstance(warmup, dict)
        and set(warmup) == {"0", str(p)}
        and all(v is None for v in warmup.values())
        and h.get("events") == [],
        "unverified capture order or timing mixed into profiling",
    )
    order = h.get("profile_order", list(map(int, warmup)))
    require(
        isinstance(order, list)
        and all(_integer(x) for x in order)
        and order in ([0, p], [p, 0])
        and list(map(str, order)) == list(warmup),
        "profile order disagrees with layout warmup",
    )
    if "original" in h:
        require(
            h["checks"] == 2 + int(bool(h["original"]) or order[0] != 0),
            "incomplete profile checks",
        )
    counts = parse_csv(text, h, h, order)
    cells = [counts[str(i)] for i in (0, p)]
    return dict(
        receipt=h,
        mode="forward" if order[0] == 0 else "reverse",
        order=order,
        hashes=hashes,
        cells=cells,
    )


def read_capture(path):
    """Accept combined logs or the workbench's sibling .log and .csv files."""
    path = Path(path)
    log = path.read_bytes()
    csv = None
    if (
        not any(line.startswith(b'"') for line in log.splitlines())
        and path.suffix == ".log"
    ):
        csv = path.with_suffix(".csv").read_bytes()
    try:
        return _capture(log, csv)
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("invalid capture metadata or counter columns") from exc


def _projection(capture, source):
    """Totals must come from a separately declared source for this binary and capture."""
    p = capture["receipt"]["pad"]
    fields(
        source,
        ("source", "hashes", "issued"),
        ("first", "first_source", "transitions", "transition_source"),
    )
    require(
        isinstance(source["source"], str) and source["source"].strip(),
        "identify the independent instruction projection",
    )
    require(
        source["hashes"] == capture["hashes"], "projection and capture hashes differ"
    )

    def pair(key, size):
        data = fields(source[key], ("0", str(p)))
        rows = [data[k] for k in ("0", str(p))]
        require(
            all(
                isinstance(v, (tuple, list))
                and len(v) == size
                and all(_integer(t) for t in v)
                for v in rows
            ),
            "invalid " + key + " counts",
        )
        return rows

    issued = pair("issued", 4)
    require(
        ("first" in source) == ("first_source" in source),
        "identify the first-access premises",
    )
    require(
        ("transitions" in source) == ("transition_source" in source),
        "identify paired transition evidence",
    )
    if "transitions" in source:
        from .pair_labels import validate_transitions

        require(
            isinstance(source["transition_source"], str)
            and source["transition_source"].strip(),
            "missing transition evidence",
        )
        validate_transitions(source["transitions"], issued)
    first = None
    if "first" in source:
        require(
            isinstance(source["first_source"], str) and source["first_source"].strip(),
            "missing first-access premises",
        )
        first = pair("first", 3)
    return issued, first


def _valid_bases(bases, inputs):
    return (
        isinstance(bases, dict)
        and bases.keys() == inputs.keys()
        and all(_integer(x, 1) and x < 2**64 for x in bases.values())
    )


def _addresses(a, b):
    """Address equality and equal byte phases are separate observations."""
    if not a or not b:
        return dict(equal_bases=None, equal_mod_4096=None)
    if not (
        isinstance(a, dict)
        and isinstance(b, dict)
        and all(_integer(v) for v in (*a.values(), *b.values()))
    ):
        raise ValueError("invalid device addresses")
    equal_phase = a.keys() == b.keys() and all(
        (v - b[k]) % 4096 == 0 for k, v in a.items()
    )
    return dict(equal_bases=a == b, equal_mod_4096=equal_phase)


def _timing(h, records):
    """Require the same launch and image, with one seed also used for the counters."""
    from .live import summarize

    require(
        isinstance(records, list)
        and len(records) == 3
        and all(isinstance(x, dict) for x in records),
        "expected three timing process records",
    )
    for row in records:
        for k in ("name", "pad", "grid", "block", "device", "cubin"):
            require(h[k] == row.get(k), "timing and counters differ in " + k)
        require(
            _integer(row.get("seed"))
            and _integer(row.get("checks"), 50 + int(bool(h.get("original"))))
            and _hashes(row.get("output"))
            and ("input_sha256" not in row or _hashes(row["input_sha256"])),
            "missing timing verification",
        )
        require(
            row["output"].keys() == h["output"].keys()
            and (
                "input_sha256" not in row
                or row["input_sha256"].keys() == h["input_sha256"].keys()
            )
            and (
                row.get("bases") is None
                or _valid_bases(row["bases"], h["input_sha256"])
            ),
            "incomplete timing allocation identities",
        )
        if "events" in row:
            require(
                isinstance(row["events"], list)
                and all(
                    isinstance(e, dict)
                    and isinstance(e.get("us"), dict)
                    and set(e["us"]) == {"0", str(h["pad"])}
                    and isinstance(e.get("order"), list)
                    and all(_integer(x) for x in e["order"])
                    for e in row["events"]
                ),
                "invalid timing layouts",
            )
        for k in ("kernel", "target", "shape", "code_sha256", "parameters", "original"):
            if k in h and k in row:
                require(h[k] == row[k], "timing and counters differ in " + k)
    matching = [r for r in records if r.get("seed") == h["seed"]]
    require(
        len(matching) == 1 and matching[0].get("output") == h["output"],
        "no matching seed and output in the timing records",
    )
    seed = matching[0]
    if "input_sha256" in seed:
        require(seed["input_sha256"] == h["input_sha256"], "timing input mismatch")
    try:
        info = summarize(h["pad"], records)
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("invalid timing receipt") from exc
    return dict(
        direction=info["direction"],
        speedup=info["speedup"],
        rounds=info["rounds"],
        records_sha256=_json_hash(records),
        sensitivity=sensitivity(h["pad"], records, info["direction"]),
        input_digest_verified="input_sha256" in seed,
        matching_seed=h["seed"],
        counter_addresses=_addresses(seed.get("bases"), h.get("bases")),
    )


def _contrast(forward, reverse):
    a, b = forward["receipt"], reverse["receipt"]
    addresses = _addresses(a.get("bases"), b.get("bases"))
    metrics = order_contrast(forward["cells"], reverse["cells"])
    envelope = order_envelope(
        forward["cells"], reverse["cells"], equal_bases=addresses["equal_bases"]
    )
    return dict(
        **addresses,
        metrics=metrics,
        envelope=envelope,
        caveats=[k for k, v in metrics.items() if v["opposite"]],
        interpretation="address_change_or_unverified"
        if addresses["equal_bases"] is not True
        else "order_effect_not_isolated"
        if any(v["opposite"] for v in metrics.values())
        else "traffic_only",
    )


def _shape(receipt):
    params = receipt.get("parameters") or {}
    return receipt.get("shape") or [params.get("rows"), params.get("width")]


def diagnose(
    paths,
    *,
    projection=None,
    records=None,
    instructions=None,
    config=None,
    fold_grid_z=False,
):
    """Check one or two local logs. Optional files are independent post-run evidence."""
    require(
        isinstance(paths, (list, tuple)) and 1 <= len(paths) <= 2,
        "expected one or two NCU logs",
    )
    require(
        instructions is None or projection is None,
        "use instructions or a projection, not both",
    )
    require(
        type(fold_grid_z) is bool and (config is not None or not fold_grid_z),
        "grid folding needs an explicit selection input",
    )
    if config is not None:
        from .expression import audit

        selection = audit(config)
    captures = [read_capture(p) for p in paths]
    h = captures[0]["receipt"]
    by_order = {c["mode"]: c for c in captures}
    require(len(by_order) == len(captures), "duplicate capture order")
    for c in captures[1:]:
        for k in (*_ID, "shape", "code_sha256", "parameters", "original"):
            require(h.get(k) == c["receipt"].get(k), "counter captures differ in " + k)
    issued = {}
    if projection is not None:
        fields(projection, ("cubin", "pad", "orders"))
        require(
            projection["cubin"] == h["cubin"]
            and _integer(projection["pad"], 1)
            and projection["pad"] == h["pad"],
            "projection binary or layout mismatch",
        )
        issued = projection["orders"]
        require(
            isinstance(issued, dict) and issued and issued.keys() <= by_order.keys(),
            "projection refers to an absent capture order",
        )
    reconstructed = {}
    if instructions is not None:
        from .instructions import project

        for name, capture in by_order.items():
            rebuilt = project(
                capture["receipt"], instructions, retain=config is not None
            )
            reconstructed[name] = rebuilt
            issued[name] = dict(
                source=rebuilt["source"],
                hashes=capture["hashes"],
                issued=rebuilt["issued"],
            )
            detail = rebuilt["operands"][h["target"]].get("transitions")
            if detail:
                issued[name].update(
                    transitions=detail, transition_source=rebuilt["source"]
                )
    summary = _timing(h, records) if records is not None else None
    direction = summary["direction"] if summary else "unresolved"
    out = dict(
        identity={k: h[k] for k in _ID},
        timing=summary,
        orders={},
        convention="canonical_pad0_then_selected",
        selection_affected=False,
    )
    if summary:
        out["timing_reference_verified"] = bool(h.get("original")) and all(
            r.get("original") == h["original"] for r in records
        )
    if projection is not None:
        out["projection_sha256"] = _json_hash(projection)
    if instructions is not None:
        out["instructions_sha256"] = _json_hash(instructions)
    grid, warps = prod(h["grid"]), (prod(h["block"]) + 31) // 32
    clean = []
    for mode in ("forward", "reverse"):
        if mode not in by_order:
            continue
        capture = by_order[mode]
        cells = capture["cells"]
        problem = _source_error(cells, grid)
        proposal = issued.get(mode)
        counts, first = (
            _projection(capture, proposal) if mode in issued else (None, None)
        )
        row = analyze_order(
            cells, direction, issued=counts, first=first, excluded=problem
        )
        row.update(
            hashes=capture["hashes"],
            order=capture["order"],
            bases=capture["receipt"].get("bases"),
            restores=[cell.get("restores") for cell in cells],
            passes=[cell.get("passes") for cell in cells],
            counters={
                k: [x.get(k) for x in cells]
                for k in (
                    "global_read",
                    "global_write",
                    "l1_miss",
                    "active",
                    "issue",
                    "warps",
                    "waiting",
                    "l2_read",
                    "l2_miss",
                    "dram_read",
                    "dram_write",
                )
            },
        )
        if proposal is not None:
            row["projection"] = proposal
        if mode in reconstructed:
            row["reconstruction"] = reconstructed[mode]
        if summary:
            row["timer_addresses"] = _addresses(
                next(t for t in records if t["seed"] == h["seed"]).get("bases"),
                row["bases"],
            )
        if "excluded" not in row:
            clean.append(capture)
            sched = _execution(mode, cells, grid, warps, False)
            account = row["issued"]
            cache = (
                dict(counts=dict(target_delta=account["count_delta"]))
                if "count_delta" in account
                else dict(excluded=[account["excluded"]])
            )
            row["service"] = _service(mode, cells, sched, cache, direction, None)
            row["scheduler"] = sched
        out["orders"][mode] = row
    if len(clean) == 2:
        out["contrast"] = _contrast(*clean)
    out["common_response"] = across_orders(
        out["orders"], equal_bases=out.get("contrast", {}).get("equal_bases")
    )
    out["wait_summary"] = dict(
        eligible=len(clean),
        support=sum(r["wait"]["support"] for r in out["orders"].values()),
        strict_support=sum(r["wait"]["strict_support"] for r in out["orders"].values()),
    )
    if config is not None:
        from .binding import compare

        out["selection"] = selection
        out["request_binding"] = compare(
            selection, out, shape=_shape(h), fold_grid_z=fold_grid_z
        )
    return out
