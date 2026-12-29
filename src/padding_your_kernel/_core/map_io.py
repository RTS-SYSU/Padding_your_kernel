"""Public JSON contract and human-readable selection conditions for scalar maps."""

import json
import re
from argparse import ArgumentParser
from pathlib import Path
import sys

from .api import selected_problem, loads
from .decision import describe


def read_config(path):
    if str(path) == "-":
        stdin = getattr(sys.stdin, "buffer", None)
        text = stdin.read().decode("utf-8-sig") if stdin else sys.stdin.read()
    else:
        text = Path(path).read_text(encoding="utf-8-sig")
    return loads(text)


def _description(proof, p, rationale):
    v, q, d = proof["V"], proof["Q"], proof["resource_D"]
    choices = proof["supplement"]
    reason = proof["strict_gain"]
    ref = proof["reference_pad"]
    messages = [f"请求量代表 pad{proof['primary_pad']}，在等价请求中比较读界 Q 与集中度 D，得到 pad{ref}。"]
    if proof["positions"]["changed"]:
        for w in proof["positions"]["strict_witnesses"]:
            messages.append(
                f"H 对 pad{w['against_pad']}，同一坐标有 {w['warps']} 个 warp 副本。"
                f"峰值 {w['peak']} → {w['selected_peak']}。新峰值之和 {w['full_upper']} "
                f"低于对照扣除首次触及后的下界 {w['repeat_lower']}。"
            )
    elif reason == "V":
        messages.append("同一映射内的请求量严格改善，读足迹与放置缺口的最坏值不增。")
    elif reason in ("D", "Q"):
        gain = "、".join(proof["reasons"])
        messages.append(f"请求量等价。Q 与 D 各分量均不增，{gain} 有严格下降。")
        for item in rationale["qualification"].get("Q", [])[:1]:
            if item["field"] == "cardinality":
                count = item["requests"]
                label = "整块最坏读足迹" if count == "full" else f"至多 {count:,} 条请求时的最坏读足迹"
            else:
                model = "取模" if item["field"] == "mod" else "带内置换"
                label = (f"结构 {item['geometry']+1} 的{model}放置，每组 {item['ways']:,} 路、"
                         f"每片 {item['slice_lines']:,} 行时的最坏缺口")
            messages.append(f"{label}从 {item['before']:,} 降至 {item['after']:,} 行。")
    elif reason == "block_footprint":
        messages.append("请求合计相同，按块去重后，读写的扇区与行总数均不增，至少一项严格下降。")
    elif reason == "co_location":
        messages.append("保留块内原有共享坐标的扇区、行关系，且至少有一处新增合并。")
    elif "obstruction" in proof:
        delta = proof["obstruction"]["full"]["minimum_positive_growth"]
        messages.append(f"目标同时读写。所有正补量都使整块最大读足迹至少增加 {delta} 行，超过该情形的零额度。")
    elif not p:
        messages.append("在给定上限和保护条件下未得到非零选择，保留原行距。")
    if reason in ("block_footprint", "co_location"):
        block = rationale["qualification"][reason]
        messages.append(f"块内去重合计按读扇区、写扇区、读行、写行排列，"
                        f"{block['baseline']} → {block['selected']}。")
        if block["merge"]:
            m = block["merge"]
            unit = "缓存行" if m["unit"] == "line" else "扇区"
            messages.append(f"块 {m['block']} 中一对{unit}标签从 {m['before']} 变为 {m['after']}。")
    if choices:
        for kind, w in choices["witnesses"].items():
            if kind == "exclusive_write":
                messages.append("写行由跨块共享变为独占。写请求的扇区、行总量正增量同时最小。")
            elif kind == "position":
                t = w["strict"]
                old, new = t["peaks"]
                messages.append(
                    f"块 {t['block']} 的 warp {t['warp']} 在至多 {t['at']} 条请求下，"
                    f"最忙行内位置的扇区触及上界 {old:,} → {new:,}。"
                )
                if w.get("method") == "joint_minimum":
                    r, b = w["minima"]
                    messages.append(f"逐请求读行正增量合计 {r:,}、块内共同坐标足迹增量上界 {b:,} 行同时最小，重复读行不拆分。")
                elif w.get("separation"):
                    messages.append("逐请求行数相等，每个有效块扣除首次触及后仍有严格改善。")
                else:
                    messages.append("逐请求行数相等，所有比较规模下的位置曲线均不增。")
        if choices["candidates"]:
            messages.append("在通过证明的补量中依次比较读额度、V、(Q,D)，最后取最小整数。")
    if not v["per_request"]:
        qualifier = "同映射内有单调配对。" if v["role_transport"] else "此选择依赖有界代价证明。"
        messages.append(f"扇区数增加的请求 {v['grew_sectors']:,} 条，行数增加的请求 {v['grew_lines']:,} 条。"+qualifier)
    if q["cardinality"]["method"] != "no_reads":
        messages.append(f"读足迹和放置缺口的最坏增量额度为 {q['allowance_lines']:,} 行。")
        if not q["all_common"]:
            lo, hi = q["lower_B"], q["upper_B"]
            messages.append(f"部分相同请求子集读足迹会增长，最大增长在 {lo:,} 至 {hi:,} B 之间。")
    names = ("二进制低位", "组取模", "片取模", "组异或", "片异或")
    fields = ("binary", "group_mod", "slice_mod", "group_xor", "slice_xor")
    def terms(v):
        return [v] if "per_geometry" not in v else v["per_geometry"]
    changes = []
    old, new = d["base"], d["selected"]
    if old["binary"] != new["binary"]:
        changes.append(f"二进制低位 {old['binary']} → {new['binary']}")
    for i, (x, y) in enumerate(zip(terms(old), terms(new), strict=True)):
        prefix = f"几何 {i+1} " if len(terms(old)) > 1 else ""
        changes.extend(f"{prefix}{name} {x[k]} → {y[k]}" for name, k in zip(names[1:], fields[1:])
                       if x[k] != y[k])
    if changes:
        messages.append("相对 pad0 的 D 变化为" + "、".join(changes) + "。")
    if rationale["choice"] == "storage":
        ties = "、".join(str(x) for x in rationale["frontier"][:8])
        if len(rationale["frontier"]) > 8:
            ties += " 等"
        messages.append(f"最后保留 {ties}。按新增存储最小取 pad{p}。")
    if rationale["excluded_by_zero"]:
        messages.append("原布局的重复读位置证明只排除对应的对手。")
    messages.append(f"最终 pad{p}，额外分配 {proof['extra_storage_bytes']:,} B。快慢由配对计时判断。")
    return ("可行补量" if p else "保留原布局"), messages


def normalize_base(config):
    """Normalize decimal or hexadecimal addresses without losing high bits."""
    # The web transport quotes 64-bit values that cannot round-trip through JS numbers.
    matrix = config.get("matrix")
    if isinstance(matrix, dict) and isinstance(matrix.get("base"), str):
        base = matrix["base"]
        if re.fullmatch(r"[0-9]{1,20}|0[xX][0-9a-fA-F]{1,16}", base):
            config = dict(
                config,
                matrix=dict(matrix, base=int(base, 16 if base.lower().startswith("0x") else 10)),
            )
    return config


def calculate(config):
    """Select a layout from a single independent target."""
    return _evaluate(config, None)


def audit(config, pads=()):
    """Explain standard pitch-only controls and optional in-budget comparisons."""
    if not isinstance(pads, (tuple,list)):
        raise ValueError("expected a list of comparison pads")
    return _evaluate(config,pads)


def _evaluate(config, pads):
    """One decision, complete before any optional comparisons."""
    if (
        isinstance(config, dict)
        and {"selection_conditions", "capacity_bytes", "capacity_kib"} & config.keys()
    ):
        raise ValueError("选值不接受手填的重复、读窗口、Q 界或参考容量。请移除这些字段后重算。")
    config = normalize_base(config) if isinstance(config, dict) else config
    result, obj = selected_problem(config)
    proof = result.get("access_proof")
    if proof is None:
        raise ValueError("No independent pitch for this expression.")
    rationale = describe(result)
    result["rationale"] = rationale
    proof["label"], proof["notes"] = _description(proof, result["pad"], rationale)
    if pads is not None:
        from .controls import comparisons
        result["comparisons"] = comparisons(obj, result, config, pads)
    return result


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("config", help="scalar access JSON, or - to read stdin")
    try:
        print(
            json.dumps(
                calculate(read_config(parser.parse_args(argv).config)),
                ensure_ascii=True,
                indent=2,
                allow_nan=False,
            )
        )
    except (OSError, ValueError, RecursionError) as exc:
        parser.error(str(exc))
