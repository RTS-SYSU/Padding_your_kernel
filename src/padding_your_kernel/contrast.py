"""Offline launch contrast and an opt-in, fixed-layout GPU validation.

Both decisions are made before a CUDA context is created. The benchmark
takes a catalogue name and a menu index. No caller-provided pitch, source,
personalized mapping, or timing can change the comparison.
"""

from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path
import random
from statistics import median
import subprocess
import sys

from .expression import audit
from .model import export_accesses, prepare, presets


def _digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode()).hexdigest()


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _fixed(record):
    return {k: v for k, v in record.items() if k not in ("block", "grid")}


def plan(preset, launch):
    """Compare menu entry zero to another entry at identical default input."""
    default, params = prepare(dict(preset=preset), live=True)
    name = params["preset"]
    menu = presets()[name]["launches"]
    _require(
        type(launch) is int and 0 < launch < len(menu),
        "expected a nondefault launch index",
    )
    _require(
        default["target"] and default["has_reference"],
        "need a pitch and a reference kernel",
    )
    _require(
        menu[0] == {k: params[k] for k in ("grid", "block")},
        "first launch is not the default",
    )
    cases = [prepare(dict(preset=name, **menu[i]), live=True) for i in (0, launch)]
    _require(
        _fixed(cases[0][0]) == _fixed(cases[1][0]),
        "launch changes the kernel arguments or work",
    )
    configs = [export_accesses(p) for c, p in cases]
    _require(
        _fixed(configs[0]) == _fixed(configs[1]), "launch changes the access expression"
    )
    arms, layouts = [], {0}
    for i, (_, p), cfg in zip((0, launch), cases, configs):
        result = audit(cfg)
        proof = result["access_proof"]
        _require(proof["status"] == "proved", "no selection certificate")
        checks = result["comparisons"]
        odd = checks["rules"]["odd_lines"]
        if odd <= p["max_pad"]:
            layouts.add(odd)
        layouts.add(result["pad"])
        arms.append(
            dict(
                index=i,
                parameters=p,
                access_sha256=_digest(cfg),
                pad=result["pad"],
                odd_lines=odd,
                primary=proof["primary_pad"],
                reference=proof["reference_pad"],
                reasons=proof["reasons"],
                budget=proof["allowance_lines"],
                controls=checks["rows"],
            )
        )
    return dict(
        schema=1,
        preset=name,
        launch=launch,
        arms=arms,
        layouts=sorted(layouts),
        kernel=default["kernel"],
        target=default["target"],
        shape=default["shape"],
        buffers=sorted(default["buffers"]),
        outputs=sorted(default["outputs"]),
        map_sha256=_digest(_fixed(configs[0])),
        source_sha256=default["sha256"],
    )


def _schedule(layouts, index):
    """Balance every pair within a process and all permutations over three."""
    _require(type(index) is int and index in range(3), "invalid process index")
    _require(
        2 <= len(layouts) <= 4 and layouts == sorted(set(layouts)),
        "need 2 to 4 distinct layouts",
    )
    pairs = [s for s in permutations(layouts) if s[0] < s[-1]]
    deck = pairs * (12 // len(pairs))
    random.Random(42001).shuffle(deck)
    group = [list(t) for s in deck[4 * index : 4 * index + 4] for t in (s, s[::-1])]
    launches = [[0, 1], [1, 0]] * 4
    rng = random.Random(42001 + index)
    rng.shuffle(group)
    rng.shuffle(launches)
    return list(zip(launches, group))


def _trial(preset, launch, index, plan_sha256):
    if not __debug__:
        raise RuntimeError("verification requires Python without -O")
    study = plan(preset, launch)
    _require(_digest(study) == plan_sha256, "selection changed since the plan")
    layouts = study["layouts"]
    schedule = _schedule(layouts, index)
    from .cuda_driver import Driver
    from .device import _matrix_setup
    from .launches import with_sources

    cases = [
        with_sources(prepare(a["parameters"], live=True)[0]) for a in study["arms"]
    ]
    _require(_fixed(cases[0]) == _fixed(cases[1]), "sources, arguments or work differ")
    with Driver() as g:
        record = dict(
            name=study["preset"],
            seed=42001 + index,
            checks=0,
            device=g.metadata(),
            plan_sha256=plan_sha256,
            events=[],
            warmup=[],
        )
        run, expected = _matrix_setup(
            g, (g.event(), g.event()), cases[0], layouts, record
        )
        for c in cases:
            run(0, raw=True, setup=c)
            record["warmup"].append({str(p): run(p, setup=c) for p in layouts})
        record["output"] = {
            k: sha256(expected[k]).hexdigest() for k in study["outputs"]
        }
        for launch_order, order in schedule:
            us = [{}, {}]
            for i in launch_order:
                for p in order:
                    us[i][str(p)] = [run(p, setup=cases[i]) for _ in range(3)]
            record["events"].append(dict(order=order, launch_order=launch_order, us=us))
        return record


def _sha(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def _verify(study, row, index):
    from .live import _times

    layouts = study["layouts"]
    schedule = _schedule(layouts, index)
    _require(
        isinstance(row, dict)
        and row.get("plan_sha256") == _digest(study)
        and row.get("name") == study["preset"]
        and row.get("seed") == 42001 + index,
        "incorrect study, process or seed",
    )
    _require(
        row.get("checks") == 2 * (1 + 25 * len(layouts))
        and _sha(row.get("cubin"))
        and _sha(row.get("original"))
        and isinstance(row.get("device"), dict)
        and row["device"],
        "incomplete reference, image, device or checks",
    )
    for k, keys in (("input_sha256", study["buffers"]), ("output", study["outputs"])):
        hashes = row.get(k)
        _require(
            isinstance(hashes, dict)
            and sorted(hashes) == keys
            and all(map(_sha, hashes.values())),
            "incomplete digest list " + k,
        )
    bases = row.get("bases")
    _require(
        isinstance(bases, dict)
        and sorted(bases) == study["buffers"]
        and all(type(b) is int and 0 < b < 2**64 for b in bases.values())
        and len(set(bases.values())) == len(bases)
        and bases[study["target"]] % 4096 == 0,
        "missing, aliased or misaligned operands",
    )
    _require(
        isinstance(row.get("events"), list) and len(row["events"]) == len(schedule),
        "incomplete rounds",
    )
    keys = set(map(str, layouts))

    def check_pair(pair, warmup):
        _require(isinstance(pair, list) and len(pair) == 2, "missing launch")
        for arm in pair:
            _require(
                isinstance(arm, dict) and arm.keys() == keys, "missing or extra layout"
            )
            for values in arm.values():
                samples = [values] * 3 if warmup else values
                _require(isinstance(samples, list), "invalid event samples")
                _times(samples)

    check_pair(row.get("warmup"), True)
    for ev, (launches, order) in zip(row["events"], schedule):
        _require(
            isinstance(ev, dict)
            and ev.get("order") == order
            and ev.get("launch_order") == launches
            and all(type(p) is int for p in ev["order"] + ev["launch_order"]),
            "incorrect order",
        )
        check_pair(ev.get("us"), False)


def run_process(study, index):
    """A fresh driver context for each input, with a trusted launch menu."""
    from .datasets import worker_env

    _schedule(study["layouts"], index)
    req = dict(
        preset=study["preset"],
        launch=study["launch"],
        index=index,
        plan_sha256=_digest(study),
    )
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        job = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-m", "padding_your_kernel.contrast"],
            input=json.dumps(req),
            cwd=Path(__file__).resolve().parents[1],
            encoding="utf8",
            capture_output=True,
            timeout=600,
            env=worker_env(),
            creationflags=flags,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("incomplete GPU comparison, timed out") from exc
    if job.returncode:
        raise RuntimeError("GPU contrast failed. " + (job.stderr or job.stdout)[-950:])
    row = json.loads(job.stdout)
    _verify(study, row, index)
    return row


def _checked(study, records):
    _require(
        isinstance(records, list) and len(records) == 3,
        "expected three ordered processes",
    )
    for i, row in enumerate(records):
        _verify(study, row, i)
        _require(
            all(row[k] == records[0][k] for k in ("device", "cubin", "original")),
            "device or image differs between processes",
        )


def paired_records(study, records, arm):
    """Project only the selected nonzero layout and zero for diagnose()."""
    _checked(study, records)
    _require(type(arm) is int and arm in (0, 1), "expected arm 0 or 1")
    p = study["arms"][arm]["pad"]
    _require(p > 0, "no selected nonzero layout for this launch")
    params = study["arms"][arm]["parameters"]
    result = []
    for r in records:
        rows = [
            dict(
                order=[v for v in e["order"] if v in (0, p)],
                us={str(v): e["us"][arm][str(v)] for v in (0, p)},
            )
            for e in r["events"]
        ]
        keep = {
            k: r[k]
            for k in (
                "name",
                "seed",
                "device",
                "bases",
                "cubin",
                "original",
                "input_sha256",
                "output",
                "plan_sha256",
                "checks",
            )
        }
        result.append(
            dict(
                keep,
                parameters=params,
                pad=p,
                grid=params["grid"],
                block=params["block"],
                kernel=study["kernel"],
                target=study["target"],
                shape=study["shape"],
                events=rows,
                contrast_sha256=_digest(r),
            )
        )
    return result


def summarize(study, records):
    """Keep each process, layout order and paired launch ratio identifiable."""
    from .live import _times, _timing

    _checked(study, records)

    def times(ev, i, p):
        return _times(ev["us"][i][str(p)])

    comparisons, interactions = [], []
    for a, b in combinations(study["layouts"], 2):
        for i in (0, 1):
            groups = [
                [(times(e, i, a), times(e, i, b)) for e in r["events"]] for r in records
            ]
            pairs = [point for g in groups for point in g]
            by_order = [[], []]
            for g, r in zip(groups, records):
                for (x, y), ev in zip(g, r["events"]):
                    by_order[int(ev["order"].index(a) > ev["order"].index(b))].append(
                        x / y
                    )
            comparisons.append(
                dict(
                    arm=i,
                    baseline=a,
                    candidate=b,
                    rounds=len(pairs),
                    baseline_us=median(x for x, y in pairs),
                    candidate_us=median(y for x, y in pairs),
                    speedup=median(x / y for x, y in pairs),
                    saved_pct=median(100 * (x - y) / x for x, y in pairs),
                    baseline_first=median(by_order[0]),
                    candidate_first=median(by_order[1]),
                    **_timing(groups),
                )
            )
        if a:
            continue
        # Same round, input, launch order and layout sequence. Never pool
        # different launches as independent observations of the same effect.
        ratios = [
            [
                (times(e, 1, a) / times(e, 1, b)) / (times(e, 0, a) / times(e, 0, b))
                for e in r["events"]
            ]
            for r in records
        ]
        values = [median(g) for g in ratios]
        sequence = [[], []]
        for g, r in zip(ratios, records):
            for x, ev in zip(g, r["events"]):
                sequence[ev["launch_order"][0]].append(x)
        direction = (
            "higher"
            if min(values) > 1
            else "lower"
            if max(values) < 1
            else "unresolved"
        )
        interactions.append(
            dict(
                pad=b,
                ratio=median(x for g in ratios for x in g),
                process=values,
                default_first=median(sequence[0]),
                other_first=median(sequence[1]),
                direction=direction,
            )
        )
    return dict(
        processes=3,
        rounds=24,
        checks=sum(r["checks"] for r in records),
        device=records[0]["device"],
        comparisons=comparisons,
        interactions=interactions,
        selection_affected=False,
        records_sha256=_digest(records),
    )


def compare(preset, launch, *, replay=None, progress=lambda message: None):
    study = plan(preset, launch)
    if replay is None:
        rows = []
        for i in range(3):
            progress(f"GPU {i + 1}/3 · {study['layouts']}")
            rows.append(run_process(study, i))
    else:
        _require(
            isinstance(replay, dict) and replay.get("plan") == study,
            "plan differs from current solver",
        )
        rows = replay.get("records")
    return dict(plan=study, records=rows, summary=summarize(study, rows))


if __name__ == "__main__":
    try:
        request = json.load(sys.stdin)
        print(json.dumps(_trial(**request), allow_nan=False))
    except Exception as exc:
        sys.exit(f"{type(exc).__name__} {exc or 'verification failed'}")
