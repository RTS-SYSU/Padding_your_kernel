"""Chinese explanations. No stage IDs or timing preferences."""

from collections import Counter


POOLS = {
    "V": "V 代表",
    "R": "同 V 的 Q、D",
    "H": "重复读位置 H",
    "supplement": "位置或写独占 C",
    "block_footprint": "块内去重 F",
    "co_location": "跨请求共置 K",
}
TRADE = {
    "same_VR": "V、Q、D 相同",
    "same_V": "V 相同",
    "V_incomparable": "V 各有优势",
    "QD_incomparable": "Q 与 D 各有优势",
    "R_incomparable": "资源坐标互有优劣",
    "other_resource_witness": "已有单向的资源差异见证",
    "binary_only": "仅二进制保护量有差异",
    "same_growth_and_totals": "增长和合计相同",
    "growth_incomparable": "块内增长各有优势",
    "totals_incomparable": "块内合计各有优势",
}


def _list(pads):
    # Exact compact notation for consecutive or arithmetic subsequences.
    if len(pads) >= 3:
        step = pads[1] - pads[0]
        if all(y - x == step for x, y in zip(pads, pads[1:])):
            return f"{pads[0]} 至 {pads[-1]}，步长 {step}"
    return "、".join(map(str, pads))


def decision(a, field, paired=False):
    if not a["steps"]:
        return
    yield "\n## 为什么取这个整数\n" if paired else "\n### 为什么取这个整数\n"
    yield "| 比较 | 参与数 | 留下的补量 | 取值依据 |"
    yield "|---|---:|---|---|"
    for step in a["steps"]:
        why = "只剩一项" if step["decision"] == "single" else "新增分配最少"
        label = POOLS[step["stage"]]
        yield f"| {label} | {len(step['considered'])} | {_list(step['frontier'])} | {why}，取 {step['chosen']} |"
    yield "\n各行只列该步实际比较的代表。优先级和最终取小是选择约定，前沿大小不能代替可行集大小。"
    for step in a["steps"]:
        same = Counter(tuple(r["relations"]) for r in step["rivals"])
        for tags, n in same.items():
            r = next(r for r in step["rivals"] if tuple(r["relations"]) == tags)
            text = "，".join(TRADE[t] for t in tags)
            sample = f"另有 {n} 项属于这一类。例如 " if n > 1 else ""
            yield f"\n在「{POOLS[step['stage']]}」这一步，{text}。{sample}pad{r['pad']} 比 pad{step['chosen']} 多分配 {r['more_bytes']:,} B。"
            res = r.get("resource", {})
            for key in ("cheaper_for_rival", "dearer_for_rival"):
                if res.get(key):
                    yield (
                        f"从 pad{step['chosen']} 改到 pad{r['pad']}，"
                        + field(res[key][0])
                        + "。"
                    )
            if "V" in r:
                yield "两个方向的请求配对失败见证均已保留。"
            if "totals_delta" in r and any(r["totals_delta"]):
                yield f"对手的分块合计减去所取值为 {r['totals_delta']}，依次为读写扇区、读写行。"
    p = a["pad"]
    relative = a["selected_vs_zero"]
    if p and relative["selected_le_zero_fails"]:
        yield "\n**相对零没有完整的 V 保护。** 采用了有界取舍。"
        for key, label in (("sectors", "扇区"), ("lines", "行")):
            for unit, direction in (("ld", "读"), ("st", "写")):
                diff = relative["six_delta"][f"warp_{key}_{unit}"]
                if diff > 0:
                    yield f"按请求计的{direction}{label}增加 {diff:,}。"
    if p and relative["resource"].get("cardinality_scope") == "endpoints_only":
        yield "\n资源比较已发现变差项，读覆盖曲线仅检查了端点。不能把未列出的坐标当作相等。"
    if paired:
        for k, w in a["qualification"].items():
            if k == "position":
                x, y = w["peaks"]
                yield f"块 {w['block']} 的 warp {w['warp']} 在规模 {w['at']} 的位置峰值从 {x:,} 降到 {y:,}。"
            if k == "H":
                for h in w:
                    yield f"相对 pad{h['against_pad']}，重复读的位置峰值从 {h['peak']} 降到 {h['selected_peak']}，且 {h['full_upper']} < {h['repeat_lower']}。"
            if k == "exclusive_write":
                yield f"写行的最大持有块数从 {w['peak'][0]} 降到 {w['peak'][1]}。"
    for which in ("R", "block"):
        excluded = [x["pad"] for x in a["excluded_by_zero"] if x["scope"] == which]
        if excluded:
            where = "同 V 的资源比较" if which == "R" else "块内比较"
            yield f"在{where}中，零布局对以下补量有逐项位置证明，故将其排除。{_list(excluded)}。"


def level(kind):
    return {
        "declaration_only": "分组仅有外部声明，以下关联以声明真实为前提",
        "totals_only": "只有分源合计通过，不能确认逻辑分组",
        "static_checked": "总量与目标指令静态分组核对通过，依赖所列执行前提",
        "logical_target_mismatch": "分源合计通过，目标触及与逻辑数量不符",
        "binding_rejected": "额外指令证据未通过，停止分组推断",
    }[kind]


def gates(data):
    link, c = data["binding"], data["chain"]
    yield "\n## 证据能支持的范围\n"
    if "excluded" in c:
        yield "没有合格的双序联合对照。以下只保留各自满足条件的观察。"
    elif c["timed_identity"]:
        seeds = data["orders"]["forward"]["matched_timing_seeds"]
        processes = len(data["timing"]["process_fractions"])
        joined = "、".join(map(str, seeds))
        yield (
            f"两序与全部计时进程的二进制和各操作数起址相同。剖析数据摘要匹配 "
            f"{len(seeds)}/{processes} 个计时进程，种子为 {joined}。"
        )
        if len(seeds) < processes:
            yield "等待和缺失的观察只覆盖匹配的数据，时间判向仍使用全部进程。"
    else:
        yield "两序可以核对计数，缺少与独立计时的共同身份。"
    if "excluded" not in c:
        miss = {
            "increase": "两序目标读缺失都增加",
            "decrease": "两序目标读缺失都减少",
            "equal": "两序均可排除目标读缺失次数变化",
            "unresolved": "两序不足以确定目标读缺失方向",
            "no_common_sign": "两序的目标读缺失变化没有共同方向",
            "unavailable": "缺少目标读缺失区间",
        }[c["target_miss_direction"]]
        if all(s["target_misses"] == "no_target_read" for s in c["by_order"].values()):
            miss = "目标没有读，读缺失分源不适用"
        wait = {
            "direction_supported": "两序累计与归一化等待都支持计时方向",
            "no_joint_support": "等待变化未能在两序共同支持计时方向",
            "not_time_linked": "仅能分析等待本身",
            "timing_unresolved": "配对时间方向未定",
            "missing_counts": "等待计数不全",
        }[c["waiting_vs_time"]]
        service = {
            "not_tested": "读服务增长检验前提不齐",
            "supported": "两序读服务需求均增长并与减速同现",
            "tested_not_supported": "已检验，两序未共同支持读服务需求增长",
        }[c["read_service"]]
        yield f"在已给的分源与计数条件下，{miss}。{wait}。{service}。"
    if link["status"] == "static_checked":
        s = link["schedule"]
        yield f"核过 {link['instructions']:,} 条指令的机器字。其中普通全局读写有 {s['global_sites']} 个位置，声明的目标占 {s['target_sites']} 个。目标语句在两种行距下覆盖 {s['roles']} 个逻辑映射。"
        yield "以下前提来自静态解读，未采集逐指令动态轨迹。\n"
        for v in link["premises"].values():
            yield "- " + v
        yield ""
    elif link["status"] == "rejected":
        yield f"补充的指令证明没有通过，原因是 {link['reason']}。独立计数仍按其原始资格列出。"
    else:
        yield "未提供可复查的指令对应文件。分源合计相符也无法单独恢复真实分组。"


def cache(valid):
    rows = [
        (k, v["cache"]["first_touch"])
        for k, v in valid.items()
        if "first_touch" in v["cache"]
    ]
    if not rows:
        return
    yield "\n以下以目标分组和读缺失的计数口径成立为前提。同一扇区可在多个块各有一次首次触及。\n"
    yield "| 顺序 | 补量侧 | 按请求 T | 整核去重 | 逐块去重 | 块内后续 | 首次命中范围 | 后续缺失范围 |"
    yield "|---|---|---:|---:|---:|---:|---|---|"
    for label, info in rows:
        for arm, pt in zip(("零", "候选"), info["layouts"], strict=True):
            yield f"| {label} | {arm} | {pt['T']:,} | {pt['global_distinct']:,} | {pt['block_distinct']:,} | {pt['later']:,} | {pt['first_hits']} | {pt['later_misses']} |"
    yield "\n目标缺失等于逐块去重减首次命中再加后续缺失。表中各区间分别取界，不能自由组合。"
    for label, info in rows:
        yield f"{label}中，后续缺失减首次命中的净变化在 {info['net_delta']}。"


STATUS = {
    "unrestricted": "任意等待均可",
    "constrained_fit": "有约束且相容",
    "pair_rejected": "该序已矛盾",
    "fixed_rejected": "固定布局已矛盾",
    "joint_only_rejected": "合并布局才矛盾",
}


def _table(q, percent, joint):
    costs = "固定 → 合并（额外）" if joint else "两点放宽"
    yield f"| 输入和响应 | 纯单调 | {costs} | 再限制增长 | {costs} |"
    yield "|---|---|---:|---|---:|"
    for name, family in q["models"].items():
        cells = [name]
        for rule in ("monotone", "bounded"):
            item = family[rule]
            test = STATUS[item["discrimination"]["status"]]
            value = percent(item["epsilon"])
            if joint and item["epsilon"][0]:
                row = item["layout"]
                value = (
                    f"{percent(row['separate'])} → {value}（{percent(row['extra'])}）"
                )
            cells.extend((test, value))
        yield "| " + " | ".join(cells) + " |"
    yield ""
    gaps = {}
    for item in q.get("lost_discrimination", []):
        label = "单调" if item["rule"] == "monotone" else "限制增长"
        gaps.setdefault(label, []).append(f"{item['before']} → {item['after']}")
    for label, items in gaps.items():
        yield (
            f"{label}假设下，以下扩展使任意两列等待都能相容，不能据此归因于新增计数。"
            + "、".join(items)
            + "。"
        )
    if not joint:
        return
    labels = ("正序零", "正序补量", "逆序零", "逆序补量")
    examples = {}
    for name, family in q["models"].items():
        for rule, item in family.items():
            if item["discrimination"]["status"] != "joint_only_rejected":
                continue
            ix = item["minimum_contrasts"][0]["points"]
            side = "单调" if rule == "monotone" else "再限增长"
            examples.setdefault((side, tuple(ix)), []).append(name)
    for (side, ix), names in examples.items():
        yield (
            "、".join(names)
            + f"（{side}）最少用 {len(ix)} 个点就出现矛盾，例如"
            + "、".join(labels[i] for i in ix)
            + "。"
        )
    for rule, entry in q.get("label_requirements", {}).items():
        label = "单调" if rule == "monotone" else "增长受限"
        scope = "精确计数" if entry["at_exact_counts"] else "最小放宽"
        floor = max(entry["fixed_zero"]["minimum"], entry["fixed_pad"]["minimum"])
        yield f"对{label}的分源假设，在相同的{scope}条件下，单次观测中未发生缺失的目标扇区数最大值，分开看至少为 {floor}，合并后至少为 {entry['joint']['minimum']}。"


def models(d, percent):
    q = d["joint"].get("quantities", {})
    one = [
        (k, d["orders"].get(key, {}).get("quantities", {}))
        for k, key in (("正序", "forward"), ("逆序", "reverse"))
    ]
    if not q.get("models") and not any(x.get("models") for _, x in one):
        yield "\n缺少发射、读写或等待计数，无法检验数量解释。"
        return
    yield "\n## 数量解释能否被等待观测排除\n"
    yield "精确检验不放宽观测。「任意等待均可」表示两列响应任取非负值都能通过，吻合无法支持机制解释。「有约束且相容」表示模型能排除某些响应，现有观测未被排除。"
    if q.get("models"):
        yield "固定布局分别检验两次零和两次候选，取最低对称放宽的较大值。箭头右侧为四点所需，括号内为增量。单列 0 表示三者均为零。"
        yield ""
        yield from _table(q, percent, True)
    else:
        for k, sub in one:
            if sub.get("models"):
                yield f"\n### 仅{k}两点\n"
                yield from _table(sub, percent, False)
    yield "\n整核 requests 含发射和读写，L1 加读缺失，hits 再加下游查询、缺失与两级命中。split 分开目标与其他读及其缺失，split_L2 加 L2 读计数。traffic 增加 DRAM 读写。响应为未发射和长等待，带 C、P 时还联立相应区间。"


def identities(d):
    yield f"- 选值证明 \x60{d['rationale']['proof_sha256']}\x60"
    for key, label in (("proof_sha256", "指令声明"), ("sass_sha256", "反汇编")):
        if key in d["binding"]:
            yield f"- {label} \x60{d['binding'][key]}\x60"
