"""Local, single-flight device jobs. Measured times never enter selection."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path
from secrets import token_hex
from statistics import median
import subprocess
import sys
from threading import Lock

from .counters import collect, explain
from .layers import evidence_report, measured_report
from .datasets import worker_env
from .model import prepare, analyze


class BusyError(RuntimeError):
    pass


def run_process(params, pad, index):
    # From a checkout the package root is src/. From an installation it is site-packages.
    options = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
    command = [sys.executable, "-B", "-X", "utf8", "-m", "padding_your_kernel.worker"]
    data = json.dumps(dict(parameters=params, pad=pad, index=index))
    try:
        proc = subprocess.run(command, input=data, cwd=Path(__file__).resolve().parents[1],
                              encoding="utf8", errors="replace", capture_output=True,
                              timeout=180, env=worker_env(), **options)
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"无法启动真机子进程。请检查工作台使用的 Python 路径 {sys.executable}，"
            "关闭旧工作台后，在有效环境中重新启动服务。"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("单个 GPU 进程超过 180 秒，已终止。没有使用不完整的测量。") from exc
    if proc.returncode:
        details = (proc.stderr or proc.stdout or f"进程退出码 {proc.returncode}").strip()
        raise RuntimeError(f"真机实验失败。{details[-850:]}")
    return json.loads(proc.stdout)


def _times(triplet):
    if len(triplet) != 3 or not all(type(t) in (int, float) and isfinite(t) and t > 0 for t in triplet):
        raise ValueError("CUDA event 计时无效。")
    return median(triplet)


def _timing(processes):
    """Compare each process independently before reporting an overall direction."""
    medians, wins, losses, paired = [], [], [], []
    for rounds in processes:
        changes = [a - b for a, b in rounds]
        paired.extend(changes)
        medians.append(median(changes))
        wins.append(sum(d > 0 for d in changes))
        losses.append(sum(d < 0 for d in changes))
    lo, hi = min(paired), max(paired)
    rates = [median(100*((a-b)/a) for a,b in group) for group in processes]
    direction = "faster" if min(rates)>0 else "slower" if max(rates)<0 else "unresolved"
    return dict(direction=direction, process_saved_us=medians, process_saved_pct=rates,
                all_rounds_same_sign=lo>0 or hi<0, wins=wins, losses=losses, paired_range_us=[lo,hi])


def summarize(pad, records):
    if len(records) != (3 if pad else 1):
        raise ValueError("实验进程数量不完整。")
    first = records[0]
    device = first["device"]
    if any(r["device"] != device or r["checks"] < 1 or
           r.get("cubin") != first.get("cubin") for r in records):
        raise ValueError("设备、内核镜像或输出校验不一致，不能比较。")
    info = dict(device=device, checks=sum(r["checks"] for r in records), processes=len(records))
    if not pad:
        why = ("没有独立行距，只验证原布局。" if pad is None else
               "推荐补量为 0，仅校验原布局。")
        return dict(**info, direction=None, verdict=None, explanation=why,
                    rounds=0, baseline_check_us=first["warmup"].get("0"),
                    saved_pct=None, speedup=None, baseline_us=None, candidate_us=None)
    if len({r["seed"] for r in records}) != 3:
        raise ValueError("三个进程必须使用独立输入种子。")
    groups = []
    for r in records:
        events = r["events"]
        if (len(events) != 8 or sum(e["order"] == [0,pad] for e in events) != 4 or
                sum(e["order"] == [pad,0] for e in events) != 4):
            raise ValueError("每个进程需要八轮正逆平衡的配对计时。")
        groups.append([(_times(e["us"]["0"]), _times(e["us"][str(pad)])) for e in events])
    stats = _timing(groups)
    pairs = [pair for group in groups for pair in group]
    direction = stats["direction"]
    return dict(**info, **stats, rounds=len(pairs),
                verdict={"faster":"加速","slower":"减速","unresolved":"未定"}[direction],
                baseline_us=median(a for a,b in pairs), candidate_us=median(b for a,b in pairs),
                saved_us=median(a-b for a,b in pairs), saved_pct=median(100*((a-b)/a) for a,b in pairs),
                speedup=median(a/b for a,b in pairs),
                explanation="三个进程的节时率中位数未严格同号，方向未定。" if direction=="unresolved"
                else "三个进程的节时率中位数严格同号。仅描述本次观测。")


def _selection(case, params):
    report = analyze(params)
    if case["target"] and (type(report["pad"]) is not int or report["access_proof"]["status"] != "proved"):
        raise ValueError("缺少有效的选值证明，未启动真机任务。")
    return report


def measure(values, progress=lambda message: None, runner=run_process, collector=collect):
    case, params = prepare(values, live=True)
    progress("正在按实际启动配置计算 pad…")
    report = _selection(case, params)
    pad = report["pad"]
    count = 3 if pad else 1
    records = []
    for i in range(count):
        progress(f"正在运行真机配对 {i+1} / {count} · pad0 与 pad{pad}" if pad else
                 "正在用原布局执行 kernel 并校验输出…")
        rec = runner(params, pad, i)
        if (rec.get("parameters") != params or rec.get("name") != params["preset"] or rec.get("pad") != pad
                or rec.get("grid") != params["grid"] or rec.get("block") != params["block"]
                or rec.get("seed") != 42001+i or not rec.get("output") or not rec.get("cubin")):
            raise ValueError("真机返回的阶段、参数、启动配置、种子或输出与请求不符。")
        expected_checks = (50 if pad else 1) + int(case["has_reference"])
        if rec.get("checks") != expected_checks or "0" not in rec.get("warmup", {}):
            raise ValueError("实际校验次数或预热记录不完整。")
        if case["target"] and rec.get("bases"):
            start = rec["bases"][case["target"]]
            if (start - params["base"]) % 4096:
                raise ValueError("实测地址与模型基址相位不符。")
        records.append(rec)
    stats = summarize(pad, records)
    if not case["target"]:
        stats["validation"] = "原布局与该阶段的参考输出核对。"
    elif case["has_reference"]:
        stats["validation"] = "与未加行距参数的参考核核对输出，并检查缓冲区边界。"
    else:
        stats["validation"] = "已检查当前核的输出一致性和缓冲区边界。该阶段没有独立参考核。"
    counters = collector(case, params, records[0], progress)
    report = evidence_report(case, report, counters, records)
    layers = explain(report, counters, stats)
    detail = measured_report(case, report, counters, stats, layers)
    return dict(report, measurement=stats, records=records, counters=counters, layers=layers,
                four_layers=detail,
                completed_at=datetime.now(timezone.utc).isoformat())


def profile(values, progress=lambda message: None, collector=collect):
    """Collect counters and validate outputs without running the timing worker."""
    case, params = prepare(values, live=True)
    progress("正在按实际启动配置计算 pad…")
    report = _selection(case, params)
    counters = collector(case, params, None, progress, pad=report["pad"])
    context = dict(device=counters.get("device") or {})
    report = evidence_report(case, report, counters)
    layers = explain(report, counters, context)
    detail = measured_report(case, report, counters, context, layers)
    return dict(report, counters=counters, layers=layers, four_layers=detail,
                completed_at=datetime.now(timezone.utc).isoformat())


class Jobs:
    """Serialize GPU runs, publish progress and retain only the last few receipts."""
    def __init__(self, run=measure, profiler=profile):
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cuda")
        self._run = run
        self._profile = profiler
        self._lock = Lock()
        self._jobs = {}

    def start(self, values, *, profile_only=False):
        case, params = prepare(values, live=True)
        _selection(case, params)
        with self._lock:
            if any(j["status"] == "running" for j in self._jobs.values()):
                raise BusyError("已有真机任务在运行，请等待任务结束。")
            if len(self._jobs) >= 8:
                self._jobs.pop(next(iter(self._jobs)))
            key = token_hex(12)
            job = dict(id=key, status="running", message="准备实验…", parameters=params)
            self._jobs[key] = job
            self._pool.submit(self._execute, key, params, profile_only)
            return dict(job)

    def _execute(self, key, params, profile_only):
        def update(**fields):
            with self._lock:
                self._jobs[key].update(fields)
        try:
            run = self._profile if profile_only else self._run
            report = run(params, lambda msg: update(message=msg))
            message = report["counters"]["message"] if profile_only else "真机实验完成，输出校验通过。"
            update(status="done", result=report, message=message)
        except Exception as exc:
            update(status="error", message=str(exc) or type(exc).__name__)

    def get(self, key):
        with self._lock:
            return dict(self._jobs[key]) if key in self._jobs else None

    def close(self):
        self._pool.shutdown(wait=True)
