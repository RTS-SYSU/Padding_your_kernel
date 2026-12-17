"""One CUDA context per independent process. Only the bundled catalogue is executable."""
import base64
import json
import os
import sys
from .model import prepare


def main():
    if not __debug__:
        raise RuntimeError("校验不能在 Python -O 模式下运行。")
    profiling = len(sys.argv) == 3 and sys.argv[1] == "--profile"
    request = (json.loads(base64.urlsafe_b64decode(sys.argv[2]))
               if profiling else json.load(sys.stdin))
    case, params = prepare(request["parameters"], live=True)
    pad, index = request["pad"], request["index"]
    if type(index) is not int or index not in (0, 1, 2):
        raise ValueError("invalid process index")
    if (case["target"] and (type(pad) is not int or not 0 <= pad <= params["max_pad"])) or (
            not case["target"] and pad is not None):
        raise ValueError("invalid layout")
    order = request.get("order") if profiling else None
    if profiling and order not in ([[0,pad],[pad,0]] if pad else [[0]]):
        raise ValueError("invalid profiling order")
    from .launches import with_sources
    case = with_sources(case)
    from .device import trial
    record = trial(case, pad, index, order)
    if profiling:
        record["pid"] = os.getpid()
        print("PYK_PROFILE ", end="")
    print(json.dumps(record, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except ImportError as exc:
        sys.exit(f"真机依赖不可用。请在服务的 Python 环境安装 numpy。{exc}")
    except Exception as exc:
        sys.exit(f"{type(exc).__name__} {exc or 'GPU 输出或边界检查失败。'}")
