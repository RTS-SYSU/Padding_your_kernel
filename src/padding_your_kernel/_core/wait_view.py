"""Concise Chinese descriptions for the existing four layers."""

_WORD = dict(
    decrease="均减", increase="均增", opposite="反号", unresolved="未定", equal="均相等"
)
_LABEL = {"forward": "正序", "reverse": "逆序"}


def _box(ab):
    if ab is None:
        return "—"
    a, b = ab
    return f"{a:+,}" if a == b else f"[{a:+,}, {b:+,}]"


def layout(link):
    if not link:
        return
    yield "\n**目标地址能否只改标签编号并保持每个访问的区间内字节偏移**\n"
    for key in ("sector", "line"):
        q = link["geometry"][key]
        if q["equivalent"]:
            text = "整个矩阵" if q["proof"] == "all_cells" else "全部有效目标坐标"
            yield f"- {q['bytes']} B 可行，覆盖{text}。"
        elif q["proof"] == "offset_changed":
            yield f"- {q['bytes']} B 不可行，坐标 {q['coordinate']} 的偏移从 {q['offsets'][0]} 变为 {q['offsets'][1]}。"
        else:
            yield f"- {q['bytes']} B 不可行，{q['coordinates']} 的共享关系改变。"
    if not link["static_joint"]:
        yield "\n这是表达式本身的结论，当前未建立双序的静态指令对应。"
    else:
        yield "\n移到实发位置依赖前述静态声明。重命名不保护实际组号和服务次序。"


def population(link):
    if not link:
        return
    orders = {k: r for k, r in link["orders"].items() if "fields" in r}
    if not orders:
        yield "\n缺少合格的活动、发射、活跃 warp 或长等待计数，同时等待保留未定。"
        return
    yield "\n**多个 warp 在同一调度器同时受阻的时间是否改变**\n"
    yield "LE 计未发射时的长等待 warp 周期。X 计至少两个 warp 活跃且全员长等待的调度器周期。二者不能相加。"
    if any(a["limit"] == "launch_only" for r in orders.values() for a in r["arms"]):
        yield "设备并发上限缺失时，只用本次启动的逻辑 warp 总数作上限。"
    if any(any(t.startswith("fixed_") for t in r["fields"]) for r in orders.values()):
        yield "固定归属另假定每个 warp 始终属于同一调度器，块在一个 SM 上完成。允许分配不均。以下省去没有收紧差界的重复行。"
    yield (
        "\n| 计数假设与差值 | "
        + " | ".join(_LABEL[k] for k in orders)
        + " | 同序比较 | 跨序任取 |"
    )
    yield "|---|" + "---:|" * len(orders) + "---|---|"
    for field, name in (
        ("LE", "设备及启动 LE"),
        ("fixed_LE", "固定归属 LE"),
        ("X", "设备及启动 X"),
        ("fixed_X", "固定归属及峰值 X"),
    ):
        values = [row["fields"].get(field, {}).get("delta") for row in orders.values()]
        if not any(values):
            continue
        both = link["joint"].get(field, {})
        if (
            field.startswith("fixed_")
            and all(
                v == r["fields"][field[6:]]["delta"]
                for v, r in zip(values, orders.values())
            )
            and both == link["joint"].get(field[6:], {})
        ):
            continue
        yield (
            f"| {name} | "
            + " | ".join(_box(z) for z in values)
            + f" | {_WORD.get(both.get('direction'), '—')} | {_WORD.get(both.get('all_cross_direction'), '—')} |"
        )
    for key, row in orders.items():
        change = row["fields"].get("fixed_X", {})
        part = change.get("participants")
        if part:
            i = part["higher"]
            a, b = link["pads"][i], link["pads"][1 - i]
            if part["min_warps"]:
                yield (
                    f"\n{_LABEL[key]}按固定归属界，pad{a} 仅在 X 中的长等待就比 pad{b} 的全部长等待"
                    f"至少多 {part['warp_cycle_floor']:,} 个 warp 周期。至少 {part['min_warps']}/{link['launch_warps']} "
                    f"个逻辑 warp 各自满足这个严格方向，正逆序涉及的 warp 可以不同。"
                )
            if part["min_schedulers"]:
                yield f"\n{_LABEL[key]}至少 {part['min_schedulers']} 个调度器各自在 pad{a} 的 X 超过 pad{b} 任一调度器的全部活跃周期。"
        if any(
            any(
                v.get(k, "").endswith("_inconsistent")
                for k in ("fixed_stop", "peak_stop")
            )
            for v in row["arms"]
        ):
            yield f"\n{_LABEL[key]}的附加假设与计数不符，相应推断已撤销。"
        elif any("peak_stop" in v for v in row["arms"]):
            yield f"\n{_LABEL[key]}未提供完整的活动峰值，保留基本 X 界。"
    yield "\n跨序任取要求两种采集顺序下的全部区间都分开。周期差只约束这几次观测，无法据此指定等待的数据或换算成节时。"


def quantities(link):
    if not link:
        return
    for k, v in link["orders"].items():
        item = v.get("quantities", {})
        tests = item.get("tests", {})
        if not tests:
            continue
        desc = []
        for t, name in (
            ("read_counts", "发射、请求与两级读计数"),
            ("hits", "再含命中"),
            ("traffic", "再含 DRAM"),
        ):
            if t in tests:
                r = tests[t]
                result = (
                    "排除单调"
                    if r["monotone_rejected"]
                    else "限制增长后排除"
                    if r["bounded_rejected"]
                    else "本界未排除"
                )
                desc.append(f"{name}（{result}）")
        label = "固定归属和峰值" if v["basis"] == "fixed_X" else "设备及启动"
        yield (
            f"\n{_LABEL[k]}按{label}条件检验同时等待 X，"
            + "，".join(desc)
            + "。仅检验整核数量假设。"
        )
        q = v["source"]
        if "admissible_low_m" not in q:
            continue
        p = link["pads"][1 - q["higher"]]
        if "min_first_hits_if_target" in q and q["min_first_hits_if_target"]:
            yield (
                f"\n在分源的单调有界增长假设下，若要由目标读缺失支撑这一差距，"
                f"pad{p} 至少要有 {q['min_first_hits_if_target']:,} 次块内首次读命中。"
            )
            if q["min_never_missed_if_target"]:
                yield (
                    f"其中至少 {q['min_never_missed_if_target']:,} 个不同目标扇区在整次执行中从未发生目标读缺失。"
                    f"若一次目标 L1 读缺失至多对应一次 L2 读缺失，至少还有 {q['min_unpaired_L2_if_target']:,} 次 L2 读缺失不能与目标配对。"
                )
        if q["admissible_low_m"]["target"] is None:
            if q["admissible_low_m"]["other"] is not None:
                yield "\n即使任意分配目标和其他读缺失，分源有界增长假设也只能靠其余读缺失支持该方向。"
            else:
                yield "\n分源有界增长假设的两个来源均不能支持差距。"
            continue
        cold = q.get("if_first_all_miss", {})
        if cold.get("target", True) is None and cold.get("other") is not None:
            yield (
                f"\n若两边块内首次均缺失，分源假设只能靠其余读缺失支持方向，"
                f"pad{p} 的目标后续缺失至少 {cold['min_later_if_other']:,} 次。附加假设未获独立确认。"
            )
        elif cold.get("target", True) is None and cold.get("other") is None:
            yield "\n若两边块内首次均缺失，分源有界增长假设也无法支持这一差距。"
