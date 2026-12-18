"""Choose matrix row padding or run a CUDA kernel on a local NVIDIA GPU."""
import argparse
import json
from pathlib import Path
import sys

from .model import analyze, presets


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
    for action in ("analyze", "run"):
        cmd = commands.add_parser(action, help="static selection" if action=="analyze" else "GPU validation")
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
                result = measure(config, lambda message: print(message, file=sys.stderr, flush=True))
            else:
                result = analyze(config)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
