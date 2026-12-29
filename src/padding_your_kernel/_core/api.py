"""Strict JSON entry points. The selector is independent of every observation."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key}")
        result[key] = value
    return result


def _invalid(number):
    raise ValueError(f"invalid number {number}")


def loads(text):
    return json.loads(text, object_pairs_hook=_object, parse_constant=_invalid)


def read(path):
    data = sys.stdin.buffer.read() if str(path) == "-" else Path(path).read_bytes()
    return loads(data.decode("utf-8-sig"))


def digest(obj):
    raw = json.dumps(
        obj, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def problem(config):
    from .access_input import fields, require
    from .index_demand import DEFAULT_CACHE, canonical
    from .map_selection import solve
    from .parametric import Granularity
    from .scalar_maps import grouped

    if isinstance(config, dict) and config.get("independent_pitch") is False:
        fields(config, ("independent_pitch",))
        return dict(
            pad=None, status="not_applicable", reason="no_independent_pitch"
        ), None
    fields(
        config,
        ("matrix", "block", "grid", "accesses"),
        ("domain", "sector_bytes", "line_bytes", "max_pad", "geometries"),
    )
    require(isinstance(config["matrix"], dict), "matrix object required")
    m = dict(config["matrix"])
    addr = m.get("base")
    if isinstance(addr, str):
        require(
            re.fullmatch(r"[0-9]{1,20}|0[xX][0-9a-fA-F]{1,16}", addr),
            "invalid base address",
        )
        m["base"] = int(addr, 16 if "x" in addr.lower() else 10)
    m.setdefault("base", 0)
    m.setdefault("element_bytes", 4)
    units = Granularity(config.get("sector_bytes", 32), config.get("line_bytes", 128))
    declared = config.get("geometries", [DEFAULT_CACHE.data()])
    geometries = canonical(declared)
    data = {
        k: config[k] for k in ("block", "grid", "accesses", "domain") if k in config
    }
    data["matrix"] = m
    limit = config.get("max_pad", 64)
    result, obj = solve(data, units, limit, geometries)
    norm = grouped(data)
    norm["matrix"] = {k: v for k, v in m.items() if k != "name"}
    norm.setdefault(
        "domain",
        [0, data["block"][0] * data["grid"][0], 0, data["block"][1] * data["grid"][1]],
    )
    norm.update(
        geometries=[h.data() for h in geometries],
        max_pad=limit,
        line_bytes=units.line_bytes,
        sector_bytes=units.sector_bytes,
    )
    result.update(
        status="selected",
        input_sha256=digest(norm),
        geometry_basis="declared" if "geometries" in config else "reference",
        access_input=config,
    )
    return result, obj


def selected_problem(config, audit=False):
    result, obj = problem(config)
    proof = result.get("access_proof")
    if proof:
        if result["pad"]:
            decision = "certified_change"
        elif proof.get("zero_comparison", {}).get("excluded"):
            decision = "positive_witnesses_excluded"
        elif proof.get("block_footprint", {}).get("zero_comparison", {}).get("excluded"):
            decision = "footprint_witnesses_excluded"
        elif result["max_pad"] == 0:
            decision = "only_zero_in_domain"
        elif "obstruction" in proof:
            decision = "positive_read_obstruction"
        else:
            decision = "no_selected_strict_change"
        result["decision"] = decision
        if audit:
            result["audit"] = (
                obj.audit() if obj else dict(obstruction=proof["obstruction"])
            )
    return result, obj


def select(config, audit=False):
    return selected_problem(config, audit)[0]


def explain(config, record, binding=None):
    """Public Python entry point. Recreate the decision before reading the evidence."""
    from .evidence import explain as diagnose

    return diagnose(select(config), record, binding)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("select", "explain"):
        command = actions.add_parser(name)
        command.add_argument("config", help="anonymous scalar JSON or - for stdin")
        command.add_argument("-o", "--output", help="write UTF-8 output to a file")
        command.add_argument(
            "--markdown",
            action="store_true",
            help="render a Chinese report instead of JSON",
        )
        if name == "select":
            command.add_argument("--candidates", action="store_true",
                                 help="add qualification and stage-by-stage decisions")
            command.add_argument(
                "--audit",
                action="store_true",
                help="include reduced primary domain and block witnesses",
            )
        else:
            command.add_argument("record", help="matched post-run observation JSON")
            command.add_argument("--binding", nargs=3, metavar=("PROOF", "IMAGE", "SASS"),
                                 help="check a conditional static instruction mapping")
    a = parser.parse_args(argv)
    try:
        files = [a.config] + ([a.record] if a.action == "explain" else [])
        if a.action == "explain" and a.binding:
            if "-" in a.binding:
                raise ValueError("binding materials require explicit files")
            files.extend(a.binding)
        if a.output and any(
            Path(a.output).resolve() == Path(f).resolve() for f in files if f != "-"
        ):
            raise ValueError("output must not overwrite an input")
        if a.action == "select":
            result = select(read(a.config), audit=a.audit)
            if a.candidates:
                from .decision import describe
                result["rationale"] = describe(result)
        else:
            if a.config == a.record == "-":
                raise ValueError("two inputs require at least one file")
            binding = None
            if a.binding:
                proof, image, listing = a.binding
                binding = (read(proof), Path(image).read_bytes(), Path(listing).read_bytes())
            result = explain(read(a.config), read(a.record), binding)
        if a.markdown:
            from .render import report

            out = report(a.action, result)
        else:
            out = (
                json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            )
        if a.output:
            Path(a.output).write_text(out, encoding="utf8", newline="\n")
        else:
            sys.stdout.buffer.write(out.encode("utf8"))
    except (OSError, ValueError, RecursionError, OverflowError, TypeError) as exc:
        parser.error(str(exc))
