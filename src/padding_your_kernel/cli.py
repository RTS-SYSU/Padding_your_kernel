"""Choose matrix row padding or run a CUDA kernel on a local NVIDIA GPU."""
import argparse
import json
from pathlib import Path
import sys

from .model import analyze, presets, export_accesses, is_expression, prepare, xy
from ._core.map_io import read_config


def _progress(message):
    print(message, file=sys.stderr, flush=True)


def _profile_all():
    from .live import profile
    names = presets()
    rows = []
    for i, name in enumerate(names, 1):
        _progress(f"[{i}/{len(names)}] {name}")
        try:
            config = dict(preset=name)
            counters = profile(config, _progress)["counters"]
            row = {k: v for k, v in counters.items() if k not in ("rows", "samples")}
            _progress(f"{name} {row['status']} · {row['message']}")
        except Exception as exc:
            row = dict(status="error", message=str(exc) or type(exc).__name__)
            _progress(f"{name} error · {row['message']}")
        rows.append(dict(preset=name, **row))
    return rows


def main():
    # Windows pipes may default to a code page that cannot encode Chinese JSON.
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] in (["select"], ["explain"]):
        from ._core.api import main as from_maps
        return from_maps(sys.argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list the 44 supported CUDA stages")
    commands.add_parser("select", help="select from an anonymous map with optional frontier and proof")
    commands.add_parser("explain", help="verify a paired observation and derive all four layers offline")
    check = commands.add_parser("check-data", help="verify local benchmark files without running CUDA")
    check.add_argument("preset", nargs="?")
    server = commands.add_parser("serve", help="open the local HTTP workbench")
    server.add_argument("--port",type=int,default=8765)
    launches = commands.add_parser("launch-audit", help="compare certificates across launches of the same map")
    launches.add_argument("--minimal", action="store_true",help="prove minimal conflicting conditions after selection")
    launches.add_argument("preset", nargs="?", help="use all declared launches of one preset")
    launches.add_argument("--configs", type=Path, nargs="+", help="maps with identical global accesses and different launches")
    contrast = commands.add_parser("contrast", help="compare two catalogue launches with fixed, balanced layouts")
    contrast.add_argument("preset")
    contrast.add_argument("--launch", type=int, required=True, help="nonzero menu index from list")
    comparison = contrast.add_mutually_exclusive_group(required=True)
    comparison.add_argument("--plan", action="store_true", help="show the offline launch comparison")
    comparison.add_argument("--measure", action="store_true", help="opt in to a checked GPU contrast")
    comparison.add_argument("--replay", type=Path, help="verify and summarize a saved contrast offline")
    diagnosis = commands.add_parser("diagnose", help="replay one or both NCU capture orders offline")
    diagnosis.add_argument("logs", nargs="+", type=Path, help="combined NCU log or split workbench .log")
    diagnosis.add_argument("--html",type=Path,help="also create a standalone local report (.html)")
    diagnosis.add_argument("--config",type=Path,help="select from the corresponding scalar map and compare projected sectors")
    diagnosis.add_argument("--fold-grid-z",action="store_true",help="declare by'=by+grid_y*bz in the map (block_z must be one)")
    evidence = diagnosis.add_mutually_exclusive_group()
    evidence.add_argument("--instructions", type=Path, help="issued scalar instructions per allocation")
    evidence.add_argument("--projection", type=Path, help="independent issued counts and optional first-hit assumptions")
    diagnosis.add_argument("--timing", type=Path, help="run JSON or a JSON array of three process receipts")
    for action, help_text in (("analyze", "static selection"), ("run", "GPU validation"),
                              ("profile", "collect NCU counters without paired timing")):
        cmd = commands.add_parser(action, help=help_text)
        if action == "analyze":
            cmd.add_argument("--html",type=Path,help="audit and create a standalone local report (.html)")
            mode = cmd.add_mutually_exclusive_group()
            mode.add_argument("--audit", action="store_true", help="explain deterministic pitch controls after selection")
            mode.add_argument("--compare", type=int, nargs="+", metavar="PAD", help="audit standard controls and these candidate paddings")
            mode.add_argument("--export-accesses", action="store_true", help="export the preset as standalone access JSON")
        if action == "profile":
            cmd.add_argument("--all", action="store_true", help="all default presets, no overrides")
        cmd.add_argument("preset", nargs="?")
        cmd.add_argument("--config",type=Path, help="preset or scalar access JSON file, or - for stdin")
        cmd.add_argument("--conditions",type=Path,
                         help="JSON file of explanation conditions, replacing config.conditions")
        for name in ("rows","width","max-pad"):
            cmd.add_argument("--"+name,type=int)
        cmd.add_argument("--k", type=int, help="zero-based column of GRAMSCHM")
        cmd.add_argument("--slice", type=int, help="interior slice index of 3DCONV")
        cmd.add_argument("--sector-bytes", type=int, help="Selection sector size in bytes (default 32)")
        cmd.add_argument("--line-bytes", type=int, help="Selection cache line size in bytes (default 128)")
        cmd.add_argument("--base")
        for name in ("grid","block"):
            cmd.add_argument("--"+name,nargs="+",type=int,help="X [Y]")
    args = vars(parser.parse_args())
    action = args.pop("command")
    html = args.pop("html", None)
    if action == "check-data":
        from .datasets import check_data
        return check_data(args["preset"])
    if action == "serve":
        from .server import serve
        return serve(args["port"])
    try:
        if action == "launch-audit":
            from .launch_audit import compare, menu
            if bool(args["configs"]) == bool(args["preset"]):
                parser.error("choose either a preset or --configs MAP1 MAP2 ...")
            result = (compare([read_config(p) for p in args["configs"]],minimal=args["minimal"])
                      if args["configs"] else menu(args["preset"],minimal=args["minimal"]))
        elif action == "contrast":
            from .contrast import compare, plan
            if args["plan"]:
                result = plan(args["preset"],args["launch"])
            else:
                prior = read_config(args["replay"]) if args["replay"] else None
                if not args["measure"] and not isinstance(prior,dict):
                    raise ValueError("expected contrast JSON")
                result = compare(args["preset"],args["launch"],replay=prior,progress=_progress)
        elif action == "diagnose":
            from .diagnostics import diagnose
            instructions = read_config(args["instructions"]) if args["instructions"] else None
            if args["instructions"] and not isinstance(instructions,dict):
                raise ValueError("expected an instruction declaration")
            projection = read_config(args["projection"]) if args["projection"] else None
            timing = read_config(args["timing"]) if args["timing"] else None
            if args["projection"] and not isinstance(projection, dict):
                raise ValueError("projection must be an object")
            if args["timing"]:
                if isinstance(timing,dict):
                    timing = timing.get("records")
                if not isinstance(timing,list):
                    raise ValueError("expected timing records")
            config = read_config(args["config"]) if args["config"] else None
            if args["config"] and not isinstance(config,dict):
                raise ValueError("expected an anonymous selection input")
            result = diagnose(args["logs"], projection=projection,records=timing,instructions=instructions,
                              config=config,fold_grid_z=args["fold_grid_z"])
        elif action == "list":
            result = presets()
        elif action == "profile" and args.pop("all"):
            if any(v is not None for v in args.values()):
                parser.error("profile --all uses default presets and cannot take overrides")
            result = _profile_all()
        else:
            path = args.pop("config")
            config = read_config(path) if path else {}
            if not isinstance(config,dict):
                raise ValueError("config must be an object")
            conditions = args.pop("conditions")
            if conditions:
                config["conditions"] = read_config(conditions)
            export = args.pop("export_accesses", False)
            comparisons = args.pop("compare", None)
            if export and html:
                parser.error("--export-accesses cannot be combined with --html")
            audit = args.pop("audit", False) or html is not None
            for key in ("grid","block"):
                if args[key] and len(args[key]) == 1:
                    args[key] = args[key][0]
            if is_expression(config):
                if not isinstance(config.get("matrix"), dict):
                    raise ValueError("matrix must be an object")
                for key in ("grid", "block"):
                    if args[key] is not None:
                        args[key] = xy(args[key], key)
                for key in ("rows", "width", "base"):
                    v = args.pop(key)
                    if v is not None:
                        config["matrix"][key] = v
            config.update({k:v for k,v in args.items() if v is not None})
            if action == "run":
                from .live import measure
                result = measure(config, _progress)
            elif action == "profile":
                from .live import profile
                result = profile(config, _progress)
            elif audit or comparisons is not None:
                from .expression import audit as audit_map
                if not is_expression(config) and prepare(config)[0]["target"] is None:
                    if comparisons is not None:
                        raise ValueError("该阶段没有可独立调整的目标行距。")
                    result = analyze(config)
                else:
                    result = audit_map(config if is_expression(config) else export_accesses(config),
                                       comparisons or ())
            else:
                result = export_accesses(config) if export else analyze(config)
        if html:
            from .report import write
            write(html,result,name=config.get("preset") if action=="analyze" else None)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        if action == "profile":
            rows = result if isinstance(result, list) else [result["counters"]]
            if any(r["status"] != "ok" or r.get("archive_error") for r in rows):
                raise SystemExit(1)
    except (ValueError, RuntimeError, OSError, RecursionError) as exc:
        parser.error(str(exc))
