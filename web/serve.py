"""Run the existing workbench directly from a source checkout."""
import argparse
from pathlib import Path
import sys

if __name__ == "__main__":
    src = Path(__file__).resolve().parents[1] / "src"
    if (src / "padding_your_kernel").is_dir():
        sys.path.insert(0, str(src))
    from padding_your_kernel.server import serve
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--check-data", nargs="?", const="", metavar="PRESET",
                        help="check local benchmark files and exit, optionally for one stage")
    args = parser.parse_args()
    if args.check_data is not None:
        from padding_your_kernel.datasets import check_data
        check_data(args.check_data or None)
    else:
        serve(args.port)
