"""Choose matrix row padding or run a CUDA kernel on a local NVIDIA GPU."""
import argparse
import json
from pathlib import Path
import sys

from .model import analyze, presets


def _progress(message):
    print(message, file=sys.stderr, flush=True)


def _profile_all():
    from .live import profile
    names = presets()
    rows = []
    for i, name in enumerate(names, 1):
        _progress(f"[{i}/{len(names)}] {name}")
        try:
            counters = profile({"preset": name}, _progress)["counters"]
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
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list the 44 supported CUDA stages")
    check = commands.add_parser("check-data", help="verify local benchmark files without running CUDA")
    check.add_argument("preset", nargs="?")
    server = commands.add_parser("serve", help="open the local HTTP workbench")
    server.add_argument("--port",type=int,default=8765)
    for action, help_text in (("analyze", "static selection"), ("run", "GPU validation"),
                              ("profile", "collect NCU counters without paired timing")):
        cmd = commands.add_parser(action, help=help_text)
        if action == "profile":
            cmd.add_argument("--all", action="store_true", help="all default presets, no overrides")
        cmd.add_argument("preset", nargs="?")
        cmd.add_argument("--config",type=Path)
        cmd.add_argument("--conditions",type=Path,
                         help="JSON file of explanation conditions, replacing config.conditions")
        for name in ("rows","width","max-pad"):
            cmd.add_argument("--"+name,type=int)
        cmd.add_argument("--base")
        for name in ("grid","block"):
            cmd.add_argument("--"+name,nargs="+",type=int,help="X [Y]")
    args = vars(parser.parse_args())
    action = args.pop("command")
    if action == "check-data":
        from .datasets import check_data
        return check_data(args["preset"])
    if action == "serve":
        from .server import serve
        return serve(args["port"])
    try:
        if action == "list":
            result = presets()
        elif action == "profile" and args.pop("all"):
            if any(v is not None for v in args.values()):
                parser.error("profile --all uses default presets and cannot take overrides")
            result = _profile_all()
        else:
            path = args.pop("config")
            config = json.loads(path.read_text(encoding="utf-8-sig")) if path else {}
            if not isinstance(config,dict):
                raise ValueError("config must be an object")
            conditions = args.pop("conditions")
            if conditions:
                config["conditions"] = json.loads(conditions.read_text(encoding="utf-8-sig"))
            for key in ("grid","block"):
                if args[key] and len(args[key]) == 1:
                    args[key] = args[key][0]
            config.update({k:v for k,v in args.items() if v is not None})
            if action == "run":
                from .live import measure
                result = measure(config, _progress)
            elif action == "profile":
                from .live import profile
                result = profile(config, _progress)
            else:
                result = analyze(config)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        if action == "profile":
            rows = result if isinstance(result, list) else [result["counters"]]
            if any(r["status"] != "ok" or r.get("archive_error") for r in rows):
                raise SystemExit(1)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
