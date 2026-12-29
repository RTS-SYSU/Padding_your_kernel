"""Read user-installed benchmarks on demand, outside the web request payload."""
from hashlib import sha256
import os
from pathlib import Path
import re

from .polybench import polybench
from .rodinia import rodinia


MISSING_DATASET = "当前目录下没有 dataset。请将 dataset 文件夹放在 Padding_your_kernel 目录下。"


def dataset_dir():
    """A checkout owns its dataset, even when launched from another directory."""
    checkout = Path(__file__).resolve().parents[3]
    if (checkout / "web" / "serve.py").is_file():
        return checkout / "dataset"
    # Installed workers run from site-packages. Keep the launching directory.
    return Path(os.environ.get("_PYK_WORKER_ROOT") or Path.cwd()) / "dataset"


def worker_env():
    return dict(os.environ, _PYK_WORKER_ROOT=str(dataset_dir().parent))


def _verified(path, digest):
    try:
        raw = path.read_bytes()
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"缺少数据集文件 {path}。请按 README 检查 dataset 下的目录结构和文件版本。"
        ) from exc
    # Some Rodinia files mix CRLF and CRCRLF. Git can also convert line endings.
    canonical = re.sub(rb"\r+\n", b"\n", raw)
    if sha256(canonical).hexdigest() != digest:
        raise ValueError(f"数据集文件校验失败 {path}。请使用 README 指定的版本。")
    return canonical.decode("utf-8", errors="replace")


def extract(case, root=None):
    """Build the selected template in memory. Only catalog paths are accepted."""
    directory = dataset_dir() if root is None else Path(root)
    if not directory.is_dir():
        raise RuntimeError(MISSING_DATASET)
    suite, source = case["source"].split("/", 1)
    hashes = {source: case["sha256"], **case.get("dependencies", {})}

    def read(relative):
        return _verified(directory / suite / relative, hashes[relative])

    if case["tree"] == "R":
        result = rodinia(case, read)
    else:
        result = polybench(case, read(source))
    if not result.get("code") or bool(result.get("reference")) != case["has_reference"]:
        raise ValueError(f"{case['name']} 的本地核函数或参考核不完整。")
    return result


def check_data(preset):
    """Validate a single local stage or both suites without touching CUDA."""
    from ..model import CATALOG, NAMES
    if preset is None:
        names = list(CATALOG)
    elif preset.lower() in NAMES:
        names = [NAMES[preset.lower()]]
    else:
        raise SystemExit(f"未知算子 {preset}")
    root = dataset_dir()
    if not root.is_dir():
        raise SystemExit(MISSING_DATASET)
    print(f"Dataset: {root}")
    failures = []
    for name in names:
        try:
            extract(CATALOG[name], root)
        except (OSError, ValueError, RuntimeError) as exc:
            failures.append(f"{name}  {exc}")
    print(f"{len(names) - len(failures)}/{len(names)} stages ready")
    if failures:
        raise SystemExit("\n".join(failures))
