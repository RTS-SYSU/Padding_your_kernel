"""Short reports from numeric results. No knowledge of particular operators."""

from fractions import Fraction
from .decision import describe as rationale
from . import presentation as view
from .position_zero import describe
from .block_coverage import describe as describe_blocks


DIRECTION = {"faster": "加速", "slower": "减速", "unresolved": "未定"}
ROLE = {
    "V": "请求配对与线程合计",
    "block_footprint": "块内去重足迹",
    "co_location": "跨请求共置",
    "Q": "读覆盖或放置缺口",
    "D": "请求内的资源集中度",
    "position": "行内位置",
    "H": "重复读位置",
    "exclusive_write": "块间写行独占",
}
STATUS = {
    "increase": "两序均增",
    "decrease": "两序均减",
    "equal": "两序均相等",
    "unresolved": "区间未定",
    "no_common_sign": "两序方向不一致",
    "unavailable": "证据不足",
}
STOP = {
    "not_single_pass": "没有单次采集证明",
    "restore_or_unknown": "有块恢复或恢复信息缺失",
    "different_inputs_or_addresses": "两臂基址或数据不同",
    "missing_correctness": "未验证输出",
    "need_two_qualified_orders": "缺少一对合格顺序",
    "orders_have_different_bases_or_inputs": "两序的基址或逻辑数据不同",
    "orders_have_different_device_limits": "两序设备上界不同",
    "inconsistent_device_limits": "两臂的设备上界不一致",
    "no_independent_projection": "无独立分源投影",
    "projection_mismatch": "实发总量与投影不符",
    "unverified_read_split": "缺少读分源证明",
    "no_target_read": "目标无读",
    "missing_cache_counts": "缺少缓存计数",
    "missing_global_counts": "缺少全局计数",
    "missing_service_counts": "缺少下游计数",
    "missing_execution_counts": "缺少等待计数",
}


def percent(pair):
    x = Fraction(*pair)
    return f"{100 * float(x):.6g}%" if x else "0"


def move(v):
    return f"{v[0]:,} → {v[1]:,}"


def field(v):
    if v["axis"] == "D":
        desc = "D " + v["field"]
    elif v["axis"] == "binary":
        desc = "二进制保护"
    elif v["field"] == "cardinality":
        k = v["requests"]
        desc = "Q 整块覆盖" if k == "full" else f"Q 至多 {k} 条读请求的覆盖"
    else:
        model = "取模" if v["field"] == "mod" else "分段置换"
        desc = f"Q {model}缺口，组预算 {v['ways']}、片预算 {v['slice_lines']}"
    if "geometry" in v:
        desc += f"（几何 {v['geometry'] + 1}）"
    return f"{desc}为 {move([v['before'], v['after']])}"


def geometry(d):
    rows = d["geometries"]
    base = "默认参考" if d["geometry_basis"] == "reference" else "输入声明"
    text = "，".join(
        f"{g['groups']} 组 / {g['slices']} 片 / {g['ways']} 路" for g in rows
    )
    if not text:
        text = "不假定物理组、片和路数"
    return (
        f"扇区 {d['sector_bytes']} B，行 {d['line_bytes']} B。{base}采用 {text}。"
        if rows
        else f"扇区 {d['sector_bytes']} B，行 {d['line_bytes']} B。{text}。"
    )


def _reason(reasons):
    return "、".join(ROLE.get(k, k) for k in reasons) or "保留原布局"


def _summary(d):
    a = d["access_proof"]
    yield f"# 行尾选择　pad{d['pad']}"
    yield f"\n行距 **{d['pitch_elements']:,} 个元素**，新增分配 {a['extra_storage_bytes']:,} B。补量上限 {d['max_pad']:,}。"
    yield geometry(dict(d, geometries=a["geometries"]))
    yield "\n## 选择依据\n"
    yield f"V 代表为 {a['primary_pad']}，同类资源决胜后为 {a['reference_pad']}，最终为 {d['pad']}。依据为{_reason(a['reasons'])}。"
    yield from view.decision(d.get("rationale") or rationale(d), field)
    if d["pad"] == 0:
        kind = d["decision"]
        if kind == "only_zero_in_domain":
            yield "允许范围只含零。"
        elif kind == "positive_witnesses_excluded":
            yield "零布局对每个主域正候选均有位置证明，其他分支也没有通过的正补量。"
        elif kind == "positive_read_obstruction":
            delta = a["obstruction"]["full"]["minimum_positive_growth"]
            yield f"读写混合，所有正补量的整块最大读足迹至少增加 {delta} 行。"
        else:
            yield "主域无通过保护的严格请求改善或等价请求下的严格资源改善。有界分支也未选出正值。"
        yield "该结论不排除在其他条件下有用的补量。"
    elif a.get("block_footprint", {}).get("choice"):
        yield "主域和位置、独占证明均未选出正值。在 V 等价且 Q、D 均不增时，依次比较全块足迹的正增量、合计和新增分配。"
    elif a["primary_opportunity"]["exhaustive_negative"]:
        yield "主域筛选后无正值，采用有界分支的证明。"
    if len(d["fixed_geometry"]) > 1:
        x, y = (row["six"] for row in d["fixed_geometry"])
        yield "\n| 目标的逻辑数量 | 读 | 写 |\n|---|---:|---:|"
        for j, k in enumerate(
            ("按 warp 请求计的扇区", "按线程去重的扇区", "按 warp 请求计的行")
        ):
            yield f"| {k} | {move([x[2 * j], y[2 * j]])} | {move([x[2 * j + 1], y[2 * j + 1]])} |"
        yield ""
    v = a["V"]
    if v["per_request"]:
        yield "每条请求的扇区数与行数均未增加，线程去重合计也未增加。"
    elif v["role_transport"]:
        yield f"按映射重配后请求量不增，线程去重合计也未增加。按原实例逐条看，{v['grew_sectors']:,} 条请求增加扇区，{v['grew_lines']:,} 条请求增加行数。"
    else:
        yield "线程去重合计不增。完整的请求配对未成立，需检查有界分支的代价。"
    if a["positions"]["changed"]:
        for h in a["positions"]["strict_witnesses"]:
            yield f"对 pad{h['against_pad']}，{h['warps']} 个重复 warp 的位置峰值为 {h['peak']} → {h['selected_peak']}，严格界为 {h['full_upper']} < {h['repeat_lower']}。"
    sup = a.get("supplement") or {}
    for label, item in sup.get("witnesses", {}).items():
        if label == "position":
            s = item["strict"]
            yield f"块 {s['block']} 的 warp {s['warp']} 在请求规模 {s['at']} 的位置峰值为 {move(s['peaks'])}。"
        elif label == "exclusive_write":
            yield f"写行的最大持有块数为 {move([sup['write_eligibility']['baseline']['lines']['peak'], item['ownership']['lines']['peak']])}。"
    yield from describe(a)
    yield from describe_blocks(a.get("block_footprint"))
    yield from _footprint(a["Q"])
    r = a.get("selected_to_zero", {})
    if r.get("increase") or r.get("decrease"):
        yield "\n### 相对零的资源见证\n"
        for label in ("decrease", "increase"):
            for x in r[label]:
                yield "- " + field(x) + "。"
        if r["cardinality_scope"] == "endpoints_only":
            yield "\n已有变差见证。此处读覆盖曲线只列端点，不能据此接受反向比较。"
    if r.get("strict") and len(a["geometries"]) > 1 and not r["strict_each_geometry"]:
        yield "\n所有声明的资源坐标均不增。严格改善只出现在部分几何中。"
    if "counts" in d.get("audit", {}):
        witness = d["audit"]["block_footprint"]
        if witness["earlier_pad"] and witness["claim"]["choice"] and witness["earlier_pad"]!=witness["claim"]["choice"]:
            yield f"\n若单独比较块内改善，可选 pad{witness['claim']['choice']}。其优先级低于已采用的证明。"
        if witness["applied"]:
            for row in witness["decisions"]:
                if row["reason"] == "growth":
                    yield f"pad{row['pad']} 的足迹正增量为 {row['growth']}，由 pad{row['by']} 的更小代价排除。"
                    break
            for row in witness["decisions"]:
                if row["reason"] == "dominated":
                    yield f"pad{row['pad']} 的合计为 {row['totals']}，被 pad{row['by']} 严格支配。"
                    break
        yield "\n### 主域逐项核对\n"
        stats = d["audit"]["counts"]
        yield "，".join(f"`{label}` 有 {n} 个" for label, n in stats.items()) + "。"
        yield f"主域检查到 pad{a['search_limit']}，另有 {d['audit']['tail_covered_by_period']} 个整数由周期证明覆盖。"
    yield "\n这里比较的是给定条件下的布局量。运行时间和设备实际接线需要独立证据。"
    yield f"\n输入摘要 `{d['input_sha256']}`"


def _footprint(q):
    card = q["cardinality"]
    if card.get("method") == "no_reads":
        yield "目标没有读请求。"
        return
    yield f"按规模和预算分别取最坏值，允许各读界至多增长 {q['allowance_lines']} 行。"
    if "base_lines" in card and "candidate_lines" in card:
        yield f"所有块中最大的整块读覆盖为 {move([card['base_lines'], card['candidate_lines']])} 行。"
    if q["all_common"]:
        yield "更强的逐块、逐相同请求子集足迹保护也成立。"
        return
    lo, hi = q["lower_B"], q["upper_B"]
    extra = f"为 {lo:,} B" if lo == hi else f"位于 [{lo:,}, {hi:,}] B"
    yield f"固定同一个块和同一批请求时，最大足迹增量{extra}。每个布局最坏的请求子集可以不同。"
    sample = q.get("growth_witness") or q.get("witness")
    if sample is not None:
        yield f"例如块 {sample['block']} 的请求掩码 `{sample['mask']}`，读覆盖由 {sample['baseline_lines']:,} 行变为 {sample['candidate_lines']:,} 行。"


def _cell(x):
    if x is None:
        return "无数据"
    if isinstance(x, list):
        if x[0] == x[1]:
            return _cell(x[0])
        return f"[{_cell(x[0])}, {_cell(x[1])}]"
    return f"{x:+,}" if x else "0"


def _diagnostic(d):
    s, t, j = d["structural"], d["timing"], d["joint"]
    yield f"# 四层核对　pad{d['pad']} 相对 pad0"
    elapsed_text = ("配对判向为" + DIRECTION[t["direction"]]) if t.get("rounds") else "本记录不含独立配对时间"
    yield f"\n**{elapsed_text}。** 选值依据为{_reason(s['reasons'])}，新增分配 {s['extra_storage_bytes']:,} B。"
    yield geometry(s)
    yield from describe(s)
    yield from view.decision(d["rationale"], field, paired=True)
    yield from view.gates(d)
    if t.get("rounds"):
        yield (
            f"\n{t['rounds']} 轮节时率中位数 {t['saved_pct']:+.4f}%，倍率中位数 {t['speedup']:.6f}×。三个进程分别为 "
            + "、".join(f"{x:+.4f}%" for x in t["process_saved_pct"])
            + "。"
        )
        z = t["sensitivity"]
        yield f"按先后顺序拆开后判为{DIRECTION[z['split_order_direction']]}。若每组三次事件可任意替换一次，判为{DIRECTION[z['all_replacements_direction']]}。"
        if z["minimum_replacements"] is not None:
            yield f"最少改动 {z['minimum_replacements']} 个事件读数即可打破原判向。这是敏感性检验。"
    else:
        yield "未提供独立配对时间。剖析时长不能替代它。"
    a, b = s["logical_six"]
    yield "\n## 一　全局地址与请求\n"
    yield f"目标读扇区 {move([a[0], b[0]])}，写扇区 {move([a[1], b[1]])}，按请求计的读行 {move([a[4], b[4]])}，写行 {move([a[5], b[5]])}。"
    for x in s["resource_change"]["decrease"]:
        yield field(x) + "。"
    for x in s["resource_change"]["increase"]:
        yield field(x) + "。"
    yield from describe_blocks(s.get("block_footprint"))
    yield from _footprint(s["read_envelope"])
    valid = {}
    for key, label in [("forward", "正序"), ("reverse", "逆序")]:
        row = d["orders"].get(key)
        if row is None:
            yield f"{label}缺记录。"
        elif "excluded" in row:
            yield f"{label}不能使用，{STOP.get(row['excluded'], row['excluded'])}。"
        else:
            valid[label] = row
            test = row["global_requests"]
            if "excluded" in test:
                yield f"{label}的分源推断停止，{STOP[test['excluded']]}。"
                if test["excluded"] == "projection_mismatch":
                    gs, ss = (
                        [p[x] + p[y] for p in test["projections"]]
                        for x, y in (("T", "O"), ("TW", "OW"))
                    )
                    yield f"读投影 {move(gs)}，实测 {move(row['values']['G'])}。写投影 {move(ss)}，实测 {move(row['values']['S'])}。"
            else:
                v = row["values"]
                desc = view.level(test["correspondence"])
                if not test["logical_totals_match"]:
                    yield f"{label}独立投影的目标读为 {move(v['T'])}，目标写为 {move(v['TW'])}。逻辑请求量不能直接移用。"
                yield f"{label}实发全局读 {move(v['G'])}、写 {move(v['S'])}，{desc}。"
            if not row["timed_identity"]:
                yield f"{label}没有满足同址、同数据要求的计时联系。"
    if "excluded" in j:
        yield "\n不能合并两序，" + STOP[j["excluded"]] + "。"

    def table(keys):
        if not valid:
            yield "没有合格计数。"
            return
        yield "下表均为补量侧减零侧。\n"
        yield "| 数量 | " + " | ".join(valid) + " | 跨序方向 |"
        yield "|---|" + "---:|" * len(valid) + "---|"
        boxes = {
            "m": ("cache", "target_delta"),
            "o": ("cache", "other_delta"),
            "C": ("execution", "C_delta"),
            "P": ("execution", "P_delta"),
        }
        for k, desc in keys:
            cells = []
            for row in valid.values():
                if k in boxes:
                    layer, key = boxes[k]
                    x = row[layer].get(key)
                else:
                    x = row["delta"].get(k)
                cells.append(_cell(x))
            status = j.get("directions", {}).get(k, {}).get("status", "unavailable")
            yield f"| {desc} | " + " | ".join(cells) + f" | {STATUS[status]} |"
        yield ""

    from . import wait_view
    yield from wait_view.layout(d.get('wait_link'))
    yield "\n## 二　缓存与来源\n"
    yield from table(
        [
            ("M", "L1 读缺失"),
            ("m", "目标读缺失"),
            ("o", "其他读缺失"),
            ("Q-D", "L2 读命中"),
            ("D", "L2 读缺失"),
            ("Q-M", "L2 查询减 L1 缺失"),
        ]
    )
    for label, row in valid.items():
        info = row["cache"]
        if "excluded" in info:
            yield f"{label}的来源推断停止，{STOP[info['excluded']]}。"
        elif "label_requirements" in info:
            req = info["label_requirements"]
            k = req["necessary_for"]["other_equal"]
            msg = (
                f"若其他缺失不变，必有一侧至少 {k['minimum']} 个目标扇区没有发生读缺失。"
                if k and k["minimum"]
                else "其他缺失不变的假设与计数矛盾。"
                if k is None
                else "计数允许其他缺失不变且所有目标扇区都有缺失。"
            )
            if not any(req["repeats"]) and all(
                low == high == n
                for n, (low, high) in zip(req["distinct"], info["target_misses"])
            ):
                msg = "每个目标扇区恰好触及一次，全部缺失。"
                if req["distinct"][0] == req["distinct"][1]:
                    msg += "可排除目标缺失次数变化。"
                else:
                    msg += f"目标读缺失数与不同扇区数同步变化，均为 {move(req['distinct'])}。"
            yield f"{label}的不同目标读扇区为 {move(req['distinct'])}，重复触及为 {move(req['repeats'])}。{msg}"
    yield from view.cache(valid)
    yield "\n## 三　执行组织与等待\n"
    yield from table(
        [
            ("J", "发射活跃周期"),
            ("E", "活跃未发射周期"),
            ("L", "长记分牌 warp 周期"),
            ("C", "全员长等待周期"),
            ("P", "单调度器未发射峰值"),
            ("profile_ns", "剖析时长 ns"),
        ]
    )
    if "excluded" not in j:
        if t["direction"] == "unresolved":
            yield "配对时间未判向，只能核对等待自身的变化。"
        elif not j["timed_identity"]:
            yield "计时与计数未满足同址和同数据条件，不能联立判断。"
        elif any("excluded" in r["execution"] for r in valid.values()):
            yield "缺少发射、活跃或长等待计数，无法核对两序的等待方向。"
        elif not j["wait_support"]:
            yield "两序无法共同支持等待随配对时间同向变化。"
        elif j["fixed_issue_support"]:
            yield "两序的等待总量和归一化量均支持配对方向，且每序两臂的发射活跃周期相同。"
        else:
            yield "两序的等待总量和归一化量均支持配对方向，发射活跃周期也有变化。"
    yield from wait_view.population(d.get('wait_link'))
    yield "\n## 四　地址翻译与内存服务\n"
    yield from table([("DR", "DRAM 读字节"), ("DW", "DRAM 写字节")])
    if "excluded" not in j:
        if t["direction"] != "slower":
            yield "没有配对减速结论，仅报告流量。"
        elif not j["timed_identity"] or any(
            "excluded" in r["service"] for r in valid.values()
        ):
            yield "同址计时或下游计数证据不全，不能将读服务需求与减速联立。"
        elif d["chain"]["read_service"] == "not_tested":
            yield "至少一个顺序缺少同发射、等待或缓存条件，双序服务增长检验未执行。"
        elif j["higher_service_demand"]:
            yield "在两序均有等待支持的条件下，L2 读缺失与读流量增加，写流量未减。与更高读服务需求相符。"
        else:
            yield "等待和下游流量无法共同支持更高的读服务需求解释此次减速。"
    yield "流量不能单独识别地址翻译、等待时延或带宽瓶颈。"
    yield from wait_view.quantities(d.get('wait_link'))
    yield from view.models(d, percent)
    yield "\n各项为有条件的计数关系。相容无法证明因果，放宽量也不能换算成运行时间贡献。"
    yield "\n## 核对标识\n"
    for name, key in (
        ("输入", "input_sha256"),
        ("二进制", "binary_sha256"),
        ("记录", "record_sha256"),
    ):
        yield f"- {name} `{d[key]}`"
    yield from view.identities(d)
    for key, row in valid.items():
        yield f"- {key}两臂的采集摘要 " + "、".join(
            f"`{a}`" for a in dict.fromkeys(row["capture_sha256"])
        )


def report(action, data):
    if data.get("status") == "not_applicable":
        return "# 无独立行距\n\n该目标不适用。没有产生数值补量。\n"
    return "\n".join(_summary(data) if action == "select" else _diagnostic(data)) + "\n"
