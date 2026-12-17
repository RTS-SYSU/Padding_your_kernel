"""Read user-installed benchmarks on demand, outside the web request payload."""
from hashlib import sha256
import os
from pathlib import Path
import re

from .polybench import polybench
from .rodinia import rodinia


def dataset_dir():
    """Respect explicit paths even when they are missing or incomplete."""
    explicit = os.environ.get("PYK_DATASET_DIR")
    if explicit:
        return Path(explicit).expanduser().resolve()
    default = Path.cwd() / "dataset"
    checkout = Path(__file__).resolve().parents[3]
    if not default.is_dir() and (checkout / "web" / "serve.py").is_file():
        for base in (checkout, checkout.parent):
            if (base / "dataset").is_dir():
                return base / "dataset"
    return default


def worker_env():
    # The worker runs in src/ or site-packages. Resolve the user's directory first.
    return dict(os.environ, PYK_DATASET_DIR=str(dataset_dir()))


def _verified(path, digest):
    try:
        raw = path.read_bytes()
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"缺少数据集文件 {path}。请按 README 下载对应数据集，"
            "并检查 PYK_DATASET_DIR。计算补量无需数据集。"
        ) from exc
    # Some Rodinia files mix CRLF and CRCRLF. Git can also convert line endings.
    canonical = re.sub(rb"\r+\n", b"\n", raw)
    if sha256(canonical).hexdigest() != digest:
        raise ValueError(f"数据集文件校验失败 {path}。请使用 README 指定的版本。")
    return canonical.decode("utf-8", errors="replace")


def extract(case, root=None):
    """Build the selected template in memory. Only catalog paths are accepted."""
    directory = dataset_dir() if root is None else Path(root)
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
