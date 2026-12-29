"""Nsight Compute evidence for the whole selected kernel, separate from timing."""
from base64 import urlsafe_b64encode
import csv
from datetime import datetime, timezone
from decimal import Decimal
import json
from math import prod
import os
from pathlib import Path
import re
from secrets import token_hex
import shutil
import subprocess
import sys

from .datasets import worker_env

# (layer, display label, raw name, base unit)
METRICS = {
    "global_read": (1, "全局读 / sector", "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", "sector"),
    "global_write": (1, "全局写 / sector", "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum", "sector"),
    "l1_miss": (2, "L1 全局读缺失 / sector", "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum", "sector"),
    "l2_read": (2, "L2 TEX 读 / sector", "lts__t_sectors_srcunit_tex_op_read.sum", "sector"),
    "l2_miss": (2, "L2 TEX 读缺失 / sector", "lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum", "sector"),
    "active": (3, "调度器活跃周期", "smsp__cycles_active.sum", "cycle"),
    "issue": (3, "调度器发射周期", "smsp__issue_active.sum", "cycle"),
    "warps": (3, "活跃 warp 周期", "smsp__warps_active.sum", "warp"),
    "waiting": (3, "长记分牌等待 / warp 周期", "smsp__warps_issue_stalled_long_scoreboard_pipe_l1tex.sum", "warp"),
    "dram_read": (4, "DRAM 读 / B", "dram__bytes_read.sum", "byte"),
    "dram_write": (4, "DRAM 写 / B", "dram__bytes_write.sum", "byte"),
}
PASSES = "profiler__replayer_passes"
# These rollups belong to the same captures as the displayed totals. Device
# attributes and the other min/max/avg columns come from NCU's raw page.
_CTA = {"first": "sm__ctas_launched", "total": "sm__ctas_launched_total"}
_ATTR = ("device__attribute_multiprocessor_count",
         "device__attribute_num_schedulers_per_multiprocessor",
         "device__attribute_max_warps_per_scheduler")
_NUMBER = r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)"


def _requested():
    # One manifest for the NCU command, the audit, and offline readers.
    fields = {metric: unit for _, _, metric, unit in METRICS.values()}
    for key in ("active", "issue", "warps", "waiting", "l2_read", "l2_miss"):
        _, _, metric, unit = METRICS[key]
        for op in ("min", "max", "avg"):
            fields[metric.removesuffix(".sum")+"."+op] = unit
    for metric in _CTA.values():
        for op in ("sum", "max"):
            fields[metric+"."+op] = "block"
    return fields


REQUESTED = _requested()


def _executable():
    paths = []
    for exe in ("ncu.exe", "ncu.bat"):
        found = shutil.which(exe)
        if found:
            paths.append(Path(found))
    root = Path(os.environ.get("ProgramFiles", "C:/Program Files"))/"NVIDIA Corporation"
    paths.extend(sorted(root.glob("Nsight Compute */ncu.bat"), reverse=True))
    for path in paths:
        if path.suffix.lower() == ".exe":
            return path.resolve()
        for target in sorted(path.parent.glob("target/windows-*/ncu.exe")):
            return target.resolve()
    raise RuntimeError("未找到 Nsight Compute CLI，请安装并将 ncu 加入 PATH。")


def _value(row, units, key, unit):
    raw = row.get(key) or ""
    text = raw.split(" (", 1)[0].strip()
    if units.get(key) not in (unit, unit+"s") or not re.fullmatch(_NUMBER+r"(?:\.0+)?", text):
        return None
    return int(text.split(".")[0].replace(",", ""))


def _mean(row, units, key, unit):
    raw = (row.get(key) or "").strip()
    if units.get(key) in (unit, unit+"s") and re.fullmatch(_NUMBER+r"(?:\.\d+)?", raw):
        return raw.replace(",", "")  # exact printed decimal, including trailing zeros
    return None


def _fields(row, units):
    metrics, missing, invalid = {}, [], []
    for key, unit in REQUESTED.items():
        parse = _mean if key.endswith(".avg") else _value
        value = parse(row, units, key, unit)
        metrics[key] = value
        if value is None:
            absent = (row.get(key) or "").strip().lower() in ("", "n/a", "na", "not available")
            (missing if absent else invalid).append(key)
    return dict(metrics=metrics, missing=missing, invalid=invalid)


def _rollup(row, units, name, unit, count=None):
    """Validate extrema and the rounded mean, inferring only a unique count."""
    total, lo, hi = (_value(row, units, name+"."+k, unit) for k in ("sum", "min", "max"))
    if total is None or hi is None:
        return None
    if count is None and lo is None:
        return None
    key = name+".avg"
    if count is None or key in row:
        raw = _mean(row, units, key, unit)
        if raw is None:
            return None
        mean = Decimal(raw)
        tol = Decimal("0.005")
        if count is None:
            if mean <= tol:
                return None
            lower = max(1, int((total/(mean+tol)).to_integral_value(rounding="ROUND_CEILING")))
            if lower != int(total/(mean-tol)):
                return None
            count = lower
        if abs(mean*count-total) > count*tol:
            return None
    if lo is None:
        if name+".min" in row or not hi <= total <= count*hi:
            return None
    elif not (lo <= hi and hi+(count-1)*lo <= total <= lo+(count-1)*hi):
        return None
    return total, lo, hi, count


def _details(row, units, cell, sm, schedulers, capacity, grid):
    """Extend only this single-pass cell. Missing rollups leave totals intact."""
    def roll(key, count=None):
        _, _, metric, unit = METRICS[key]
        return _rollup(row, units, metric.removesuffix(".sum"), unit, count)

    # Small or zero miss totals may not uniquely identify the instance count.
    # A complete read rollup can establish it for both counters, and vice versa.
    reads, misses = roll("l2_read"), roll("l2_miss")
    if reads or misses:
        count = (reads or misses)[3]
        misses = roll("l2_miss", count)
        reads = roll("l2_read", count)
        if misses and misses[1] is not None:
            _, low, high, _ = misses
            instances = dict(count=count, miss_min=low, miss_max=high)
            if reads and reads[1] is not None:
                instances.update(read_min=reads[1], read_max=reads[2])
            cell["l2_instances"] = instances

    if not sm:
        return
    cell["sm_count"] = sm
    resources = {}
    for key, metric in _CTA.items():
        item = _rollup(row, units, metric, "block", sm)
        if not item or item[0] != grid:
            return
        resources[key], resources[key+"_max"] = item[0], item[2]
    cell["resources"] = resources
    if not schedulers or not capacity:
        return
    n = sm*schedulers
    active, issue = roll("active", n), roll("issue", n)
    if not active or not issue:
        return
    cell["scheduler_peaks"] = dict(active_max=active[2], issue_max=issue[2],
                                   schedulers_per_sm=schedulers, max_warps_per_scheduler=capacity)
    for key in ("warps", "waiting"):
        item = roll(key, n)
        if item:
            cell[key+"_max"] = item[2]


def _launch_shape(shape):
    if not isinstance(shape, (tuple,list)) or not 1 <= len(shape) <= 3 or not all(
        type(x) is int and x >= 1 for x in shape
    ):
        raise ValueError("invalid CUDA launch dimensions")
    return str(tuple(shape) + (1,) * (3 - len(shape)))


def parse_csv(output, case, receipt, order):
    reader = csv.DictReader(line for line in output.splitlines() if line.startswith('"'))
    units = next(reader, {})
    rows = list(reader)
    if len(rows) != len(order) or not rows or len(set(order)) != len(order):
        raise ValueError("NCU 目标核记录数与请求不符。")
    fields = reader.fieldnames or []
    if (len(fields) != len(set(fields)) or None in units or any(None in r for r in rows)
            or any(row.get(k) != rows[0].get(k) for row in rows
                   for k in ("Device","Context","Stream",*_ATTR))):
        raise ValueError("NCU 列名重复、列数不符或同序记录的设备和流不一致。")
    sm, schedulers, capacity = (_value(rows[0], units, key, "") for key in _ATTR)
    expected = receipt["device"].get("multiprocessors")
    if expected and sm is not None and sm != expected:
        raise ValueError("NCU 设备 SM 数与真机记录不一致。")
    values = {}
    for index, (p, row) in enumerate(zip(order, rows)):
        if (row.get("ID") != str(index) or row.get("Kernel Name") != case["kernel"]
                or row.get("Process ID") != str(receipt["pid"])
                or row.get("Grid Size") != _launch_shape(case["grid"])
                or row.get("Block Size") != _launch_shape(case["block"])
                or row.get("CC") != receipt["device"]["compute_capability"]):
            raise ValueError("NCU 记录与进程、核函数、设备或启动不一致。")
        counts = _fields(row, units)
        counts.update({key: counts["metrics"][metric] for key, (_, _, metric, _) in METRICS.items()})
        counts["passes"] = _value(row, units, PASSES, "pass")
        if counts["passes"] == 1:
            first, total = (counts["metrics"].get(k+".sum") for k in _CTA.values())
            if first == prod(case["grid"]) and total is not None and total >= first:
                counts["restores"] = total - first
            _details(row, units, counts, sm or expected, schedulers, capacity, prod(case["grid"]))
        values[str(p)] = counts
    return values


def _order_name(order):
    return "original" if len(order) == 1 else "reverse" if order[0] else "forward"


class _Archive:
    """A fresh directory for each job. A disk error cannot invalidate CUDA timing."""
    def __init__(self, preset):
        self.path = self.error = None
        try:
            root = os.environ.get("PYK_CAPTURE_DIR") or Path.home() / "Padding_your_kernel" / "captures"
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            path = Path(root).resolve() / f"{stamp}-{preset}-{token_hex(5)}"
            path.mkdir(parents=True)
            self.path = path
        except (OSError, RuntimeError, ValueError) as exc:
            self.error = f"无法创建计数目录。{exc}"

    def write(self, filename, data):
        if self.path is None:
            return
        try:
            if not isinstance(data, str):
                data = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
            (self.path/filename).write_text(data, encoding="utf-8", newline="")
        except (OSError, ValueError) as exc:
            self.error = f"未完整保存计数记录。{exc}"

    def raw(self, name, output):
        csv_lines, log = [], []
        for line in output.splitlines():
            (csv_lines if line.startswith('"') else log).append(line)
        self.write(name+".log", "\n".join(log)+"\n")
        if csv_lines:
            self.write(name+".csv", "\n".join(csv_lines)+"\n")


def _capture(program, case, params, prior, order, archive):
    pad = max(order) if case["target"] else None
    name = _order_name(order)
    skip = int(case["has_reference"] or order[0] != 0)
    payload = dict(parameters=params, pad=pad, order=order, index=0)
    data = urlsafe_b64encode(json.dumps(payload).encode()).decode("ascii")
    # launch-skip applies after the exact name filter, excluding the same-name
    # reference kernel. The cache scrubber has a different name.
    command = [str(program), "--config-file", "off", "--csv", "--page", "raw",
               "--print-units", "base", "--replay-mode", "kernel", "--cache-control", "none",
               "--clock-control", "none", "--kernel-name-base", "function",
               "--kernel-name", case["kernel"], "--launch-skip", str(skip),
               "--launch-count", str(len(order)), "--metrics", ",".join(REQUESTED),
               sys.executable, "-B", "-X", "utf8", "-m", "padding_your_kernel.worker",
               "--profile", data]
    archive.write(name+"-command.json", dict(command=command, request=payload))
    try:
        proc = subprocess.run(command, cwd=Path(__file__).resolve().parents[1],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL, timeout=180, env=worker_env(),
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired as exc:
        archive.raw(name, (exc.stdout or b"").decode("utf-8-sig", errors="replace"))
        raise RuntimeError("NCU 单次采集超过 180 秒。") from exc
    output = proc.stdout.decode("utf-8-sig", errors="replace")
    archive.raw(name, output)
    if "ERR_NVGPUCTRPERM" in output:
        raise RuntimeError("当前账户没有 NVIDIA 硬件计数器读取权限（ERR_NVGPUCTRPERM）。")
    payloads = [s.removeprefix("PYK_PROFILE ") for s in output.splitlines() if s.startswith("PYK_PROFILE ")]
    if proc.returncode or "==ERROR==" in output or len(payloads) != 1:
        errors = [s for s in output.splitlines() if "ERROR" in s or "Error:" in s]
        raise RuntimeError("NCU 采集未完成。" + (" ".join(errors)[:265] or "未返回可验证的核函数记录。"))
    receipt = json.loads(payloads[0])
    expected = dict(parameters=params, name=params["preset"], seed=42001, grid=params["grid"],
                    block=params["block"], pad=pad, checks=skip+len(order), events=[])
    if (any(k not in receipt or receipt[k] != v for k, v in expected.items())
            or list(receipt["warmup"]) != list(map(str, order))
            or any(v is not None for v in receipt["warmup"].values())
            or not receipt.get("device") or not receipt.get("output") or not receipt.get("cubin")
            or (case["has_reference"] and not receipt.get("original"))):
        raise ValueError("采集时的算子、输入、启动顺序或输出校验与请求不符。")
    bases = receipt.get("bases") or {}
    if bases and (case["target"] not in bases or any(v <= 0 for v in bases.values())
                  or (bases[case["target"]] - params["base"]) % 4096):
        raise ValueError("采集地址与模型基址相位不一致。")
    if prior is not None:
        keys = ("device", "name", "seed", "grid", "block", "pad", "cubin", "original", "output", "input_sha256")
        if any(receipt.get(k) != prior.get(k) for k in keys):
            raise ValueError("采集时的设备、镜像、输入或输出与基准记录不一致。")
        previous = prior.get("bases") or {}
        if (previous.keys() != bases.keys() or
                any((v - previous[k]) % 4096 for k, v in bases.items())):
            raise ValueError("采集地址与基准记录的地址相位不一致。")
    return dict(receipt, order=order, counts=parse_csv(output, case, receipt, order))


def _quality(sample, grid):
    """Numerical availability and cross-counter assumptions are separate questions."""
    cells = list(sample["counts"].values())
    if not cells:
        return ["本序没有可核验的目标启动。"]
    if any(c["passes"] != 1 for c in cells):
        return ["未确认单趟，无法联合使用计数。"]
    issues = []
    if any("resources" not in c for c in cells):
        for pad, cell in sample["counts"].items():
            if "resources" in cell:
                continue
            first, total = (cell["metrics"].get(k+".sum") for k in _CTA.values())
            if None not in (first, total) and (first != grid or total != grid):
                issues.append(f"pad{pad} 的 CTA 首发数 {first}、累计数 {total} 与预期 {grid} 不一致。")
            else:
                issues.append(f"pad{pad} 的 CTA 统计或 SM 数未通过检查。")
    elif any("scheduler_peaks" not in c or "warps_max" not in c or "waiting_max" not in c for c in cells):
        issues.append("调度器或 warp 峰值未通过检查。")
    if any("read_max" not in c.get("l2_instances", {}) for c in cells):
        issues.append("无法由汇总值核实 L2 实例数和读缺失范围。")
    if len(cells) == 2 and any(c["issue"] is None for c in cells):
        issues.append("发射周期缺失，跳过等待与服务量联合检验。")
    elif len(cells) == 2 and cells[0]["issue"] != cells[1]["issue"]:
        issues.append("两种布局的发射周期不同，保留归一化方向，跳过等发射周期的联合检验。")
    return issues


def collect(case, params, prior, progress, *, pad=None):
    """Use a timing receipt when available, otherwise anchor on the first profile."""
    if prior is not None:
        pad = prior["pad"]
    orders = [[0, pad], [pad, 0]] if pad else [[0]]
    archive = _Archive(params["preset"])
    samples, audit, quality = [], [], []
    program = None
    for i, order in enumerate(orders):
        progress(f"正在采集 Nsight Compute 硬件计数 {i+1} / {len(orders)}…")
        name = _order_name(order)
        try:
            program = program or _executable()
            sample = _capture(program, case, params, prior, order, archive)
            if prior is None:
                prior = sample
        except Exception as exc:
            sample = dict(order=order, counts={}, error=str(exc) or "NCU 采集未完成。")
        samples.append(sample)
        quality.append(dict(order=name, issues=_quality(sample, prod(case["grid"]))))
        for p in order:
            cell = sample["counts"].get(str(p), {})
            metrics = cell.get("metrics", {})
            audit.append(dict(order=name, pad=p, valid=sum(v is not None for v in metrics.values()),
                              required=len(REQUESTED), passes=cell.get("passes"),
                              missing=cell.get("missing", list(REQUESTED)), invalid=cell.get("invalid", []),
                              error=sample.get("error")))

    single = all(a["passes"] == 1 for a in audit)
    complete = all(a["valid"] == a["required"] for a in audit)
    failed = not any(a["valid"] for a in audit)
    rows = []
    for key, (layer, label, metric, unit) in METRICS.items():
        def series(p):
            return [s["counts"].get(str(p), {}).get(key) for s in samples]
        rows.append(dict(key=key, label=label, layer=layer, metric=metric, unit=unit,
                         baseline=series(0), candidate=series(pad) if pad else []))
    note = "正序与逆序各一次" if pad else "原布局一次"
    if not single:
        note += "，未确认全部单趟"
    if not complete:
        note += "，部分计数缺失或无效"
    errors = list(dict.fromkeys(s["error"] for s in samples if "error" in s))
    result = dict(status="unavailable" if failed else "ok" if complete and single else "partial",
                  message="。".join([note, *errors]), rows=rows if not failed else [],
                  samples=samples, single_pass=single, complete=complete, audit=audit, quality=quality,
                  parameters=params, pad=pad, kernel=case["kernel"], device=(prior or {}).get("device"),
                  archive=str(archive.path) if archive.path else None, archive_error=archive.error)
    archive.write("counters.json", result)
    result["archive_error"] = archive.error
    return result


def _trend(baseline, candidate):
    if not candidate or None in baseline + candidate:
        return "未定"
    changes = [b - a for a, b in zip(baseline, candidate, strict=True)]
    if all(x < 0 for x in changes):
        return "均下降"
    if all(x > 0 for x in changes):
        return "均上升"
    if not any(changes):
        return "均持平"
    return "变化不一致"


def explain(report, counters, timing):
    # Keep the static report separate from the measurements of this run.
    layers = list(report["layers"])
    if report.get("note") and report.get("target"):
        layers[0] = report["note"] + "。" + layers[0]
    if counters["status"] == "unavailable":
        layers[0] += "本次无可核验硬件计数，四层仅作静态解释。"
        return layers

    rows = {r["key"]: r for r in counters["rows"]}
    paired = bool(report["pad"])

    def observed(key, label):
        row = rows[key]
        if paired:
            return label + _trend(row["baseline"], row["candidate"])
        number = row["baseline"][0]
        return label + ("未定" if number is None else f" {number:,}")

    def line(*items):
        return ("整核正逆序中，" if paired else "整核实测") + "，".join(
            observed(key, label) for key, label in items) + "。"

    layers[0] += line(("global_read", "全局读 sector 数"), ("global_write", "全局写 sector 数"))
    layers[1] += line(("l1_miss", "L1 全局读缺失 sector 数"), ("l2_read", "L2 TEX 读 sector 数"),
                      ("l2_miss", "L2 TEX 读缺失 sector 数"))
    layers[1] += "整核计数可能包含辅助访存，目标读缺失需要另证读覆盖。"
    layers[2] += line(("waiting", "长记分牌等待 warp 周期"))
    sources_ok = counters["single_pass"] and all(
        "resources" in c for s in counters["samples"] for c in s["counts"].values())
    if paired and sources_ok:
        def empty(side):
            result = []
            values = [rows[k][side] for k in ("active", "issue", "warps", "waiting")]
            for active, issue, warps, wait in zip(*values, strict=True):
                if (None in (active, issue, warps, wait) or not 0 < issue <= active <= warps
                        or warps - wait < issue):
                    return [None, None]
                result.append(active - issue)
            return result
        trend = _trend(empty("baseline"), empty("candidate"))
        layers[2] += f"调度器活跃但未发射的周期数{trend}。"
        if "direction" not in timing:
            layers[2] += "仅采硬件计数，未比较执行时间。"
        if _trend(rows["issue"]["baseline"], rows["issue"]["candidate"]) != "均持平":
            layers[2] += "发射周期数未确认恒定，不能将变化全部归为等待。"
    elif paired:
        layers[2] += "部分启动未通过单趟或 CTA 核验，分序检查可用证据。"
    layers[3] += line(("dram_read", "DRAM 读取字节数"), ("dram_write", "DRAM 写入字节数"))
    layers[3] += "流量不能证明服务延迟或地址翻译开销。"
    return layers
