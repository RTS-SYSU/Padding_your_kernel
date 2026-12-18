"""Nsight Compute evidence for the whole selected kernel, separate from timing."""
from base64 import urlsafe_b64encode
import csv
from decimal import Decimal
import json
from math import prod
import os
from pathlib import Path
import re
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


def _rollup(row, units, name, unit, count=None):
    """Validate extrema and the rounded mean, inferring only a unique count."""
    total, lo, hi = (_value(row, units, name+"."+k, unit) for k in ("sum", "min", "max"))
    if total is None or hi is None:
        return None
    if count is None and lo is None:
        return None
    key = name+".avg"
    if count is None or key in row:
        raw = (row.get(key) or "").strip()
        if units.get(key) not in (unit, unit+"s") or not re.fullmatch(_NUMBER+r"(?:\.\d+)?", raw):
            return None
        mean = Decimal(raw.replace(",", ""))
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
                or row.get("Grid Size") != str((*case["grid"], 1))
                or row.get("Block Size") != str((*case["block"], 1))
                or row.get("CC") != receipt["device"]["compute_capability"]):
            raise ValueError("NCU 记录与进程、核函数、设备或启动不一致。")
        counts = {key: _value(row, units, metric, unit)
                  for key, (_, _, metric, unit) in METRICS.items()}
        counts["passes"] = _value(row, units, PASSES, "pass")
        if counts["passes"] == 1:
            _details(row, units, counts, sm or expected, schedulers, capacity, prod(case["grid"]))
        values[str(p)] = counts
    return values


def _capture(program, case, params, prior, order):
    pad = prior["pad"]
    skip = int(case["has_reference"] or order[0] != 0)
    payload = dict(parameters=params, pad=pad, order=order, index=0)
    data = urlsafe_b64encode(json.dumps(payload).encode()).decode("ascii")
    # launch-skip applies after the exact name filter, excluding the same-name
    # reference kernel. The cache scrubber has a different name.
    # Request the rollups explicitly. Some NCU builds print only the
    # requested aggregates. These are the same counters, from the same pass.
    metrics = [entry[2] for entry in METRICS.values()]
    for key in ("active", "issue", "warps", "waiting", "l2_read", "l2_miss"):
        name = METRICS[key][2].removesuffix(".sum")
        metrics.extend(name+"."+op for op in ("min","max","avg"))
    metrics.extend(f"{name}.{op}" for name in _CTA.values() for op in ("sum","max"))
    command = [str(program), "--config-file", "off", "--csv", "--page", "raw",
               "--print-units", "base", "--replay-mode", "kernel", "--cache-control", "none",
               "--clock-control", "none", "--kernel-name-base", "function",
               "--kernel-name", case["kernel"], "--launch-skip", str(skip),
               "--launch-count", str(len(order)), "--metrics",
               ",".join(metrics),
               sys.executable, "-B", "-X", "utf8", "-m", "padding_your_kernel.worker",
               "--profile", data]
    proc = subprocess.run(command, cwd=Path(__file__).resolve().parents[1],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          stdin=subprocess.DEVNULL, timeout=180, env=worker_env(),
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    output = proc.stdout.decode("utf-8-sig", errors="replace")
    if "ERR_NVGPUCTRPERM" in output:
        raise RuntimeError("当前账户没有 NVIDIA 硬件计数器读取权限（ERR_NVGPUCTRPERM）。")
    payloads = [s.removeprefix("PYK_PROFILE ") for s in output.splitlines() if s.startswith("PYK_PROFILE ")]
    if proc.returncode or "==ERROR==" in output or len(payloads) != 1:
        errors = [s for s in output.splitlines() if "ERROR" in s or "Error:" in s]
        raise RuntimeError("NCU 采集未完成。" + (" ".join(errors)[:265] or "未返回可验证的核函数记录。"))
    receipt = json.loads(payloads[0])
    keys = ("device", "name", "seed", "grid", "block", "pad", "cubin", "original", "output")
    if (any(receipt.get(k) != prior.get(k) for k in keys)
            or list(receipt["warmup"]) != list(map(str, order))
            or receipt["checks"] != skip + len(order) or receipt["events"]):
        raise ValueError("采集时的设备、镜像、输入、顺序或输出与计时不一致。")
    if prior.get("bases"):
        bases = receipt["bases"]
        if (prior["bases"].keys() != bases.keys() or
                any(v <= 0 or (v - prior["bases"][k]) % 4096 for k, v in bases.items())):
            raise ValueError("采集与计时分配的地址相位不一致。")
    return dict(order=order, pid=receipt["pid"], cubin=receipt["cubin"], seed=receipt["seed"],
                output=receipt["output"], bases=receipt.get("bases"), checks=receipt["checks"],
                counts=parse_csv(output, case, receipt, order))


def collect(case, params, prior, progress):
    pad = prior["pad"]
    orders = [[0, pad], [pad, 0]] if pad else [[0]]
    samples = []
    try:
        exe = _executable()
        for i, order in enumerate(orders):
            progress(f"正在采集 Nsight Compute 硬件计数 {i+1} / {len(orders)}…")
            samples.append(_capture(exe, case, params, prior, order))
    except Exception as exc:
        # Keep timing. Never treat incomplete pairs or unavailable metrics as zeros.
        message = ("NCU 单次采集超过 180 秒。" if isinstance(exc, subprocess.TimeoutExpired)
                   else str(exc) or "NCU 采集未完成。")
        return dict(status="unavailable", message=message, rows=[], samples=samples, single_pass=False)
    single = all(c["passes"] == 1 for s in samples for c in s["counts"].values())
    rows = []
    for key, (layer, label, metric, unit) in METRICS.items():
        def series(p):
            return [s["counts"][str(p)][key] for s in samples]
        rows.append(dict(key=key, label=label, layer=layer, metric=metric, unit=unit,
                         baseline=series(0), candidate=series(pad) if pad else []))
    partial = any(None in r["baseline"] + r["candidate"] for r in rows)
    failed = all(v is None for r in rows for v in r["baseline"] + r["candidate"])
    note = "正序与逆序各一次" if pad else "原布局一次"
    if not single:
        note += "，未确认单次采集，避免跨计数联合归因"
    if partial:
        note += "，缺失项未定"
    return dict(status="unavailable" if failed else "partial" if partial or not single else "ok",
                message=note, rows=rows if not failed else [], samples=samples, single_pass=single)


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
    # The static report is cached. Never attach measurements to that object.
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
    layers[1] += "整核计数包含其他访存，无法单独归给目标矩阵。"
    layers[2] += line(("waiting", "长记分牌等待 warp 周期"))
    if paired and counters["single_pass"]:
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
        expected = {"faster": "均下降", "slower": "均上升"}.get(timing["direction"])
        def change(key):
            return _trend(rows[key]["baseline"], rows[key]["candidate"])
        if (expected and change("issue") == "均持平" and
                expected == trend == change("waiting") == change("l1_miss")):
            layers[2] += "整核读缺失、等待和未发射周期与计时方向一致，仅支持相关性。"
        else:
            layers[2] += "缺失、等待、未发射周期和计时未形成一致的方向证据。"
        if change("issue") != "均持平":
            layers[2] += "发射周期数未确认恒定，不能将变化全部归为等待。"
    elif paired:
        layers[2] += "未确认所有计数来自单次采集，保留分项观测。"
    layers[3] += line(("dram_read", "DRAM 读取字节数"), ("dram_write", "DRAM 写入字节数"))
    layers[3] += "流量不能证明服务延迟或地址翻译开销。"
    return layers
