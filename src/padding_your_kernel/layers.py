"""Post-selection projections for the workbench. All counters stay in their capture order."""
from math import prod

from ._core.bounds import _integer, _difference, check
from ._core.cache_bounds import attribution, locations, _supply
from ._core.cache_mapping import CacheMap, RTX4060TI, access_mapping, masked_mapping
from ._core.model import Matrix
from ._core.scheduler import scheduler_report
from ._core.service import distribution, service_report
from ._core.translation import translation_report, masked_translation, _conditions
from .analysis import _blocks, _rectangular, CAPACITY


CALIBRATED_XOR = "l1_xor_256x4_128b"


def _mapping_config(value):
    if value in (CALIBRATED_XOR, "rtx4060ti"):
        return CALIBRATED_XOR
    fields = {"indexing", "groups", "ways", "line_bytes"}
    check(isinstance(value, dict) and value.keys() == fields and value["indexing"] == "modulo",
          "自定义缓存请指定 modulo 取模映射、组数、路数和缓存行大小。")
    check(_integer(value["groups"],1) and _integer(value["ways"],1),
          "缓存组数和路数必须是正整数。")
    check(_integer(value["line_bytes"],32) and value["line_bytes"] % 32 == 0,
          "缓存行大小必须是 32 B 的正整数倍。")
    return dict(value)


def validate_conditions(value):
    """Validate before starting a worker. None of these values enter the selector."""
    allowed = {"mapping", "supply", "translation", "fixed_warp_assignment", "target_read_coverage"}
    check(isinstance(value, dict) and not value.keys()-allowed, "未知四层解释条件。")
    opts = dict(value)
    for key in ("fixed_warp_assignment", "target_read_coverage"):
        check(type(opts.get(key, False)) is bool, key+" 需要布尔值。")
    if "mapping" in opts:
        opts["mapping"] = _mapping_config(opts["mapping"])
    if "translation" in opts:
        opts["translation"] = _conditions(opts["translation"])
    if "supply" in opts:
        check(opts.get("target_read_coverage"), "首次供数条件需要声明目标读覆盖。")
        opts["supply"] = _supply(opts["supply"])
    return opts


def _projection(case, report, base, source, kind):
    """One projection for the actual base. Never use timing bases for profiles."""
    target, pad = case["target"], report["pad"]
    matrix = Matrix(target, *case["shape"], base=base)
    explicit = isinstance(case["ops"], str) and case["ops"] != "rgb"
    if explicit:
        steps = (ops for ops,_ in _blocks(case, matrix, representatives=False))
        args = (matrix, pad, steps)
    else:
        args = (_rectangular(case, matrix), target, pad)
    if kind == "mapping":
        project = masked_mapping if explicit else access_mapping
        cfg = report["four_layers"]["conditions"]["mapping"]
        calibrated = cfg == CALIBRATED_XOR
        mapping = RTX4060TI if calibrated else CacheMap(
            groups=cfg["groups"], ways=cfg["ways"], line_bytes=cfg["line_bytes"])
        data = project(*args, mapping=mapping, base=base)
        data["mapping"]["indexing"] = "relative_xor" if calibrated else "modulo"
        # The frozen selector always uses 128 B. Only compare like-sized windows.
        for i, side in enumerate(("baseline", "candidate")):
            flow = report["geometry"]["flows"]["ld"]["32"][side]
            v = data[side]
            check(v["repeat_positions"] == flow["within_warp"] and
                  v["cta_repeat_positions"] == flow["within_warp"]+flow["across_warps_in_block"] and
                  v["first_positions"]+v["repeat_positions"] == flow["touches"] and
                  (mapping.line_bytes != 128 or v["adjacent"]["peak_bytes"] == report["peak_bytes"][i]),
                  "组映射与读窗口或复用位置不一致。")
    else:
        project = masked_translation if explicit else translation_report
        data = project(*args, conditions=report["four_layers"]["conditions"]["translation"], base=base)
    return dict(data, base_source=source)


def _mapping_text(p):
    e = p["equal_size_changes"]
    n = sum(e.values())
    cfg = p["mapping"]
    mode = "相对异或" if cfg["indexing"] == "relative_xor" else "取模"
    size = cfg["line_bytes"]
    extra = ""
    if size != 128:
        a,b = (p[side]["adjacent"]["peak_bytes"] for side in ("baseline","candidate"))
        extra = f"按 {size} B 行计算的相邻读窗口峰值为 {a:,} → {b:,} B，选值 Q 仍按 128 B 行计算。"
    return (f"按 L1 缓存 {cfg['groups']:,} 组、{cfg['ways']:,} 路组相联、每行 {size:,} B "
            f"的{mode}映射假设，{extra}在 {n:,} 个等足迹步骤中，"
            f"标签容量缺口变小 {e['smaller']:,} 步、变大 {e['larger']:,} 步、"
            f"未定 {e['unresolved']:,} 步。缺口不等于实测缺失。")


def _translation_text(tr):
    a,b = tr["baseline"],tr["candidate"]
    cfg = tr["conditions"]
    text = (f"目标读按 {cfg['window_bytes']:,} B 窗口划分，逐块去重合计 "
            f"{a['P_B']:,} → {b['P_B']:,}，全核去重 {a['P_K']:,} → {b['P_K']:,}。")
    if a["misses"] is not None:
        text += (f"按所给条件，每块独立 {cfg['capacity']} 项全相联 LRU 的翻译缺失界为 "
                 f"{a['misses']} → {b['misses']}。实际 TLB 状态未定。")
    return text


def static_report(case, report, opts):
    """Enrich a freshly computed static result, before it enters the static cache."""
    detail = report["four_layers"] = dict(
        conditions=opts, requests={}, cache=dict(placements=[],orders=[]),
        scheduler=dict(orders=[]), service=dict(translations=[],orders=[]))
    if not report["pad"]:
        detail["reason"] = "same_layout" if report["pad"] == 0 else "no_independent_pitch"
        return
    flows = report["geometry"]["flows"]
    detail["requests"] = {kind:flow["32"]["instructions"] for kind,flow in flows.items()}
    if "ld" not in flows:
        detail["reason"] = "no_target_read"
        return
    reads = flows["ld"]["32"]
    cache = detail["cache"]
    cache["peak_bytes"] = report["peak_bytes"]
    cache["excess_bytes"] = [max(0,n-CAPACITY) for n in report["peak_bytes"]]
    cache["reuse"] = {}
    for side in ("baseline","candidate"):
        r = reads[side]
        cache["reuse"][side] = dict(warp_first=r["touches"]-r["within_warp"],
            warp_repeat=r["within_warp"], cta_first=r["unique"]+r["across_blocks"],
            cta_repeat=r["within_warp"]+r["across_warps_in_block"])
    a,b = (cache["reuse"][k] for k in ("baseline","candidate"))
    report["layers"][1] += (f"块内重复读 {a['cta_repeat']:,} → {b['cta_repeat']:,} 个 sector 请求。"
                            "这些是复用机会。")
    base = case.get("base",0)
    if "mapping" in opts:
        p = _projection(case, report, base, "launch", "mapping")
        cache["placements"].append(p)
        report["layers"][1] += _mapping_text(p)
    if "translation" in opts:
        tr = _projection(case, report, base, "launch", "translation")
        detail["service"]["translations"].append(tr)
        report["layers"][3] += _translation_text(tr)


def pre_run(report):
    """Compare static demand with pad0 under fixed positive unit costs.

    Only called before measurement, with launch projections. Cache tag deficits
    can cast doubt on the trend, but cannot stand in for miss counts.
    """
    if not report["pad"]:
        return None  # No comparison, distinct from an inconclusive comparison.

    deltas = {}

    def result(direction, explanation):
        label = {"faster": "加速", "slower": "减速", "unresolved": "未定"}
        return dict(direction=direction, verdict=label[direction],
                    explanation=explanation, delta=deltas)

    def difference(lo, hi):
        if lo == hi:
            return ("减少" if lo < 0 else "增加") + f" {abs(lo):,} 次"
        return f"变化范围为 [{lo:+,}, {hi:+,}] 次"

    evidence = []
    for kind, flow in report["geometry"]["flows"].items():
        op = "读" if kind == "ld" else "写"
        for size in ("32", "128"):
            change = flow[size]["delta"]["touches"]
            deltas[f"{kind}_{size}"] = [change, change]
            if change:
                evidence.append(f"{size} B {op}触及{difference(change, change)}")

    detail = report["four_layers"]
    for tr in detail["service"]["translations"]:
        if "miss_delta" in tr:
            lo, hi = tr["miss_delta"]
            deltas["translation_misses"] = [lo, hi]
            if lo or hi:
                evidence.append("模型中的翻译缺失" + difference(lo, hi))

    if not evidence:
        v = report["selection"]
        if not v["improved"]:
            return result("unresolved", f"与 pad0 相比，七项访存指标持平，D 从 {report['d0']} 降至 {v['min_excess']}。"
                          "仅凭地址分布变化无法判断快慢。")
        return result("unresolved", "与 pad0 相比，逐指令读写触及次数不变，现有条件不足以判断快慢。")

    summary = "与 pad0 相比，" + "，".join(evidence) + "。"
    lower, upper = zip(*deltas.values())
    if max(upper) <= 0 and min(upper) < 0:
        direction, opposed = "faster", "larger"
    elif min(lower) >= 0 and max(lower) > 0:
        direction, opposed = "slower", "smaller"
    else:
        return result("unresolved", summary + "指标方向冲突或差值区间不足以确定方向。")

    for placement in detail["cache"]["placements"]:
        for key in ("deficit_changes", "adjacent_changes"):
            changes = placement[key]
            if changes[opposed] or changes["unresolved"]:
                return result("unresolved", summary + "缓存组容量缺口可能朝相反方向变化。")

    return result(direction, summary + "假设目标访存主导耗时，各项单位代价为正且不变。")


def _cache_order(name, cells, flows, opts, placement):
    """Total measured load sectors bound non-target sectors only with exact coverage."""
    if "ld" not in flows:
        return dict(order=name, excluded=["no_target_read"])
    if not opts.get("target_read_coverage"):
        return dict(order=name, excluded=["target_read_coverage_unknown"])
    read = flows["ld"]["32"]
    cache = dict(qualified=True)
    for key,side,c in zip(("baseline","compared"),("baseline","candidate"),cells):
        total, miss = c.get("global_read"), c.get("l1_miss")
        n = read[side]["touches"]
        if not (_integer(total) and _integer(miss) and n <= total and miss <= total):
            return dict(order=name, excluded=["incompatible_or_missing_read_counts"])
        cache[key] = dict(l1_miss=miss,target_l1_miss=[max(0,miss-(total-n)),min(n,miss)])
    cache["delta"] = dict(target_l1_miss=_difference(
        cache["baseline"]["target_l1_miss"],cache["compared"]["target_l1_miss"]))
    result = attribution(dict(order=name,cache=cache),flows,supply=opts.get("supply"))
    result["requires_target_read_coverage"] = True
    if placement is not None:
        for key in ("counts","conditional"):
            if key in result and result[key].get("status","ok")=="ok":
                result[key]["locations"] = locations(result[key],placement)
    return result


def _execution(name, cells, grid, warps, fixed):
    x,y = cells
    for cell in cells:
        b,j,a,l = (cell.get(k) for k in ("active","issue","warps","waiting"))
        if not (all(_integer(t) for t in (b,j,a,l)) and 0 < j <= b <= a and a-l >= j):
            return dict(order=name,available=False,reason="invalid_execution_totals")
    if x["issue"] != y["issue"]:
        return dict(order=name,available=False,reason="issue_mismatch")
    try:
        sched = scheduler_report(x,y,grid=grid,warps_per_block=warps,fixed=fixed)
    except ValueError as exc:
        return dict(order=name,available=False,reason="invalid_scheduler_data",error=str(exc))
    sched["order"] = name
    sched["changes"] = dict(empty=y["active"]-x["active"],waiting=y["waiting"]-x["waiting"])
    return sched


def _direct_wait(report, translation):
    """Necessary number of distinct target translations, not a cause label."""
    out = {}
    for scope in ("device","fixed"):
        if scope not in report:
            continue
        pair = out[scope] = {}
        for side,source in (("baseline","baseline"),("candidate","compared")):
            gamma = translation[side]["gamma"]
            if gamma:
                counts = report[scope][source]["long_at_least"]
                pair[side] = [dict(warps=j+1, cycles_min=count,
                                   translations_min=1+j//gamma)
                              for j,count in enumerate(counts) if count]
    return out


def _service(name, cells, sched, cache, direction, tr):
    try:
        if any(not _integer(c.get("l2_miss")) for c in cells):
            return dict(order=name,reason="missing_l2_misses")
        result = dict(order=name,distribution=distribution(*cells))
    except ValueError as exc:
        return dict(order=name,reason="invalid_l2_data",error=str(exc))
    if "changes" not in sched:
        return dict(result,reason="execution_excluded")
    if direction != "slower":
        return dict(result,reason="no_confirmed_slowdown")
    bounds = cache.get("counts",{}).get("target_delta")
    if bounds and bounds[0] > 0 and min(sched["changes"].values()) > 0:
        return dict(result,reason="joint_under_target_coverage")
    translation = None
    if tr is not None and tr["applicable"]:
        if all(c["resources"]["total_max"] == 1 for c in cells):
            result["direct_wait"] = _direct_wait(sched,tr)
        if tr["baseline"]["cta_misses"] is not None:
            translation = {s:tr[s]["cta_misses"] for s in ("baseline","candidate")}
    result.update(service_report(*cells,translation=translation))
    return result


def _source_error(cells, grid):
    for cell in cells:
        if cell.get("passes") != 1:
            return "single_pass_unverified"
        resources = cell.get("resources",{})
        if (any(resources.get(k) != grid for k in ("first","total")) or
            any(not _integer(resources.get(k),1) or resources[k] > grid
                for k in ("first_max","total_max"))):
            return "cta_counts_unverified"
    return None


def measured_report(case, report, counters, timing, layers):
    """Attach independent order evidence without mutating a cached static report."""
    base = report["four_layers"]
    if not report["pad"] or counters["status"] == "unavailable":
        return base
    opts = base["conditions"]
    cache = dict(base["cache"],placements=list(base["cache"]["placements"]),orders=[])
    scheduler = dict(orders=[])
    service = dict(orders=[],translations=list(base["service"]["translations"]))
    detail = dict(base,cache=cache,scheduler=scheduler,service=service)
    grid = prod(case["grid"])
    warps = (prod(case["block"])+31)//32
    pad = report["pad"]
    flows = report["geometry"]["flows"]
    device = timing.get("device",{}).get("device","").removeprefix("NVIDIA ")
    indices = {}
    for expected,sample in zip(([0,pad],[pad,0]),counters["samples"],strict=True):
        check(sample["order"] == expected,"计数顺序与布局不符。")
        name = "forward" if expected[0]==0 else "reverse"
        if sample.get("error"):
            cache["orders"].append(dict(order=name,excluded=["capture_failed"]))
            scheduler["orders"].append(dict(order=name,available=False,reason="capture_failed"))
            service["orders"].append(dict(order=name,reason="capture_failed"))
            layers[2] += " "+_order(name)+"采集失败，未参与联合分析。"
            continue
        cells = [sample["counts"][str(i)] for i in (0,pad)]
        error = _source_error(cells,grid)
        prefix = " "+_order(name)+" "
        if error:
            cache["orders"].append(dict(order=name,excluded=[error]))
            scheduler["orders"].append(dict(order=name,available=False,reason=error))
            service["orders"].append(dict(order=name,reason=error))
            reason = "单趟采集未确认" if error == "single_pass_unverified" else "CTA 计数未通过核验"
            layers[2] += prefix+reason+"，仅保留整核分项观测。"
            continue

        address = (sample.get("bases") or {}).get(case["target"])
        actual = _integer(address,1) and (address-case["base"])%4096 == 0
        projection = tr = None
        tags = {}
        if "ld" in flows:
            for key,items,field,level in (("mapping",cache["placements"],"placement",1),
                                          ("translation",service["translations"],"translation_index",3)):
                if key not in opts:
                    continue
                if not actual:
                    layers[level] += prefix+"缺少相位一致的剖析基址，仅保留静态地址结果。"
                    continue
                if (key=="mapping" and opts[key] == CALIBRATED_XOR and
                        device != "GeForce RTX 4060 Ti"):
                    layers[1] += prefix+"未核实设备与组映射匹配，仅保留静态假设。"
                    continue
                if (key,address) not in indices:
                    data = _projection(case,report,address,"profile",key)
                    indices[key,address] = len(items)
                    items.append(data)
                i = tags[field] = indices[key,address]
                if key == "mapping":
                    projection = items[i]
                    layers[1] += prefix+"剖析基址下，"+_mapping_text(projection)
                else:
                    tr = items[i]
                    layers[3] += prefix+"剖析基址下，"+_translation_text(tr)

        if opts.get("target_read_coverage") and not actual and "ld" in flows:
            row = dict(order=name,excluded=["profile_base_unverified"])
        else:
            row = _cache_order(name,cells,flows,opts,projection)
        if "placement" in tags:
            row["placement"] = tags["placement"]
        if "counts" in row:
            counts = row["counts"]
            layers[1] += (prefix+f"假设目标读覆盖准确，目标缺失差界 {counts['target_delta']}，"
                          f"warp 内首次 {counts['first_delta']}，重复 {counts['repeat_delta']}。")
            if "conditional" in row:
                c = row["conditional"]
                layers[1] += (f"加入初态与供数条件后重复缺失差界 {c['repeat_delta']}。"
                              if c["status"]=="ok" else "供数条件与观测不相容或依据不足。")
        elif opts.get("target_read_coverage") and "ld" in flows:
            layers[1] += prefix+"剖析基址或全局读计数未通过检查，目标缺失未定。"
        cache["orders"].append(row)
        sched = _execution(name,cells,grid,warps,opts.get("fixed_warp_assignment",False))
        scheduler["orders"].append(sched)
        if sched.get("reason") in ("issue_mismatch","invalid_execution_totals","invalid_scheduler_data"):
            layers[2] += prefix+"执行计数未通过同序检查，跳过等待与服务量联合检验。"
        diag = _service(name,cells,sched,row,timing.get("direction"),tr)
        if "translation_index" in tags:
            diag["translation_index"] = tags["translation_index"]
        service["orders"].append(diag)
    layers[2] += "".join(_scheduler_lines(scheduler))
    layers[3] += "".join(_service_lines(service))
    return detail


def _order(k):
    return {"forward":"正序","reverse":"逆序"}[k]


def _scheduler_lines(report):
    for row in report.get("orders",()):
        head = "  "+_order(row["order"])+"  "
        if not row["available"]:
            if row["reason"] == "missing_scheduler_peaks":
                yield head+"缺少调度器峰值，保留整核等待结果。"
            continue
        if row.get("reason") == "missing_warp_peaks":
            yield head+"缺少活跃或长等待 warp 峰值，使用保守上限，不构造同峰值反例。"
        if "subset_limit" in row:
            yield head+"未给设备 SM 数且网格过大，仅核查单个和全体调度器的界。"
        for mode,label in (("device","设备上限"), ("fixed","另假设 warp 固定归属")):
            if mode not in row:
                continue
            data = row[mode]
            k = data["K"]
            changes = []
            for key,meaning in (("E_LE_NE","未发射周期数及其中两类 warp 周期"),
                                ("E_LE","未发射周期数及其中长等待 warp 周期")):
                for direction,text in (("increase","同增"),("decrease","同减")):
                    n = data["joint"][key][direction]
                    if n:
                        changes.append(f"至少 {n}/{k} 对的{meaning}{text}")
            for key,change in (("other_up_long_down","下降，其他状态上升"),
                               ("other_down_long_up","上升，其他状态下降")):
                n = data["composition"][key]["count"]
                if n:
                    changes.append(f"至少 {n}/{k} 对在未发射周期内平均长等待 warp 数{change}")
            if changes:
                yield head+label+"下，任意配对时"+"，".join(changes)+"。"
            undetermined = data["witnesses"].get("opposite_signs",[])
            names = [name for key,name in (("W","全员长等待周期数"),("LE","未发射时长等待总量"))
                     if key in undetermined]
            if names:
                yield head+label+"下，"+"、".join(names)+"的差在计数模型中都可构造出正负两种结果。"
        if "fixed_exclusion" in row:
            yield head+"固定归属条件与计数不相容，仅报告设备上限。"


def _percent(ratio):
    return f"{(ratio[0]/ratio[1]-1)*100:+.2f}%"


def _service_lines(report):
    for row in report.get("orders",()):
        prefix = "  "+_order(row["order"])+"  "
        dist = row.get("distribution",{})
        hits = dist.get("hit_delta_per_instance")
        if hits and (hits[0] > 0 or hits[1] < 0):
            amount = f"增加 {hits[0]:,}" if hits[0]>0 else f"减少 {-hits[1]:,}"
            yield prefix+f"每个 L2 实例的 TEX 读命中至少{amount} 个 sector。"
        for name,label in (("active_max","调度器活动周期峰值"),("empty","未发射周期总量")):
            item = row.get(name,{})
            if "RM" not in item:
                continue
            check = item["RM"]
            if check["excluded"] is None:
                total = item["totals"]["RM"]
                if total["excluded"] is None:
                    yield prefix+label+"缺少同序查询量或有效分母，保留未定。"
                else:
                    result = "排除" if total["excluded"] else "未排除"
                    yield prefix+label+f"仅按全核查询和缺失总数检验时{result}固定代价假设，逐实例未定。"
                continue
            result = "排除" if check["excluded"] else "未排除"
            text = (prefix+label+f"变化 {_percent(item['ratio'])}，按各 L2 实例的读查询与缺失"
                    f"得到增长上限 {_percent(check['growth_cap'])}，{result}固定查找和缺失追加代价假设。")
            if check["excluded"] and item["HM"]["excluded"] is False:
                text += "允许命中和缺失独立计价时未排除。"
            if "translation" in item:
                t = item["translation"]["per_cta"]
                verdict = {True:"排除", False:"未排除", None:"条件不足"}[t["excluded"]]
                text += f"加入各块的条件翻译缺失后，{verdict}。"
            yield text+"不能据此分摊执行时间。"
