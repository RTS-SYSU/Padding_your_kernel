"""Post-selection projections for the workbench. All counters stay in their capture order."""
from math import prod

from ._core.bounds import _integer, _difference, check
from ._core.cache_bounds import attribution, locations, _supply
from ._core.cache_mapping import CacheMap, access_mapping, masked_mapping
from ._core.model import Matrix
from ._core.scheduler import scheduler_report
from ._core.service import distribution, service_report
from ._core.translation import translation_report, masked_translation, _conditions
from .analysis import _blocks, _bound
from .order_consistency import across_orders
from .live_wait import link as link_wait
from .evidence import analyze_order, read_box, order_contrast, order_envelope
from ._core.certify.competition import describe_joint, describe_pressure, outside_pair


def _mapping_config(value):
    fields = {"indexing", "groups", "ways", "line_bytes"}
    check(isinstance(value, dict) and fields <= value.keys() <= fields | {"slices"} and value["indexing"] == "modulo",
          "自定义缓存请指定 modulo 取模映射、组数、路数和缓存行大小。")
    check(_integer(value["groups"],1) and _integer(value["ways"],1),
          "缓存组数和路数必须是正整数。")
    check(_integer(value["line_bytes"],32) and value["line_bytes"] % 32 == 0,
          "缓存行大小必须是 32 B 的正整数倍。")
    n = value.get("slices", 1)
    check(_integer(n,1) and n <= min(2048, value["groups"]) and n & (n-1) == 0 and value["groups"] % n == 0,
          "自定义分片数须为不超过 2048 的 2 的幂且能整除组数。")
    return dict(value)


def validate_conditions(value):
    """Validate before starting a worker. None of these values enter the selector."""
    allowed = {"mapping", "slice_capacity", "eviction_min", "supply", "translation", "fixed_warp_assignment", "target_read_coverage"}
    check(isinstance(value, dict) and not value.keys()-allowed, "未知四层解释条件。")
    opts = dict(value)
    for key in ("fixed_warp_assignment", "target_read_coverage"):
        check(type(opts.get(key, False)) is bool, key+" 需要布尔值。")
    if "mapping" in opts:
        opts["mapping"] = _mapping_config(opts["mapping"])
    if "slice_capacity" in opts:
        check("mapping" in opts and _integer(opts["slice_capacity"],1),
              "每片可用行数须为正整数，并需指定组映射。")
    if "eviction_min" in opts:
        cfg = opts.get("mapping")
        ways = (cfg or {}).get("ways",0)
        check(opts.get("target_read_coverage") and _integer(opts["eviction_min"],1)
              and opts["eviction_min"] <= ways,
              "替换条件需启用组映射与目标读覆盖，最少同组异标签数应在 1 到组路数之间。")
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
    explicit = report["projection"]["masked"]
    if explicit:
        steps = _blocks(case, matrix)
        args = (matrix, pad, steps)
    else:
        launch, _ = _bound(case, matrix)
        args = (launch, target, pad)
    if kind == "mapping":
        project = masked_mapping if explicit else access_mapping
        cfg = report["four_layers"]["conditions"]["mapping"]
        mapping = CacheMap(
            groups=cfg["groups"], ways=cfg["ways"], line_bytes=cfg["line_bytes"],
            slice_masks=tuple(1<<i for i in range(cfg.get("slices",1).bit_length()-1)))
        capacity = report["four_layers"]["conditions"].get("slice_capacity")
        data = project(*args, mapping=mapping, base=base, slice_capacity=capacity, by_request=True)
        if source == "profile" and "eviction_min" in report["four_layers"]["conditions"]:
            hist = data["joint_reuse"]["cta_group_histogram"]
            if hist is not None:
                for name, row in zip(("baseline", "candidate"), hist, strict=True):
                    check(sum(n for _, n in row) == data[name]["cta_repeat_positions"],
                          "同组标签直方图与块内重复位置数不符。")
                data["own_group_histogram"] = hist
        data["mapping"]["slices"] = 1 << len(mapping.slice_masks)
        data["mapping"]["indexing"] = "modulo"
        # Unit occurrences and the order-free repeated support share the same coordinates.
        for i, side in enumerate(("baseline", "candidate")):
            flow = report["geometry"]["flows"]["ld"]["32"][side]
            v = data[side]
            check(v["repeat_positions"] == flow["within_warp"] and
                  v["cta_repeat_positions"] == flow["within_warp"]+flow["across_warps_in_block"] and
                  v["first_positions"]+v["repeat_positions"] == flow["touches"],
                  "组映射与读窗口或复用位置不一致。")
    else:
        project = masked_translation if explicit else translation_report
        data = project(*args, conditions=report["four_layers"]["conditions"]["translation"], base=base)
    return dict(data, base_source=source)


def _mapping_text(p):
    e = p["equal_size_changes"]
    n = sum(e.values())
    cfg = p["mapping"]
    mode = "取模"
    size = cfg["line_bytes"]
    extra = describe_pressure(p.get("instruction_pressure")) + describe_joint(p.get("joint_reuse"))
    return (f"按 L1 缓存 {cfg['groups']:,} 组、{cfg['ways']:,} 路组相联、每行 {size:,} B、{cfg['slices']:,} 个分片"
            f"的{mode}映射假设，{extra}在 {n:,} 个等足迹请求中，"
            f"标签容量缺口变小 {e['smaller']:,} 个、变大 {e['larger']:,} 个、"
            f"未定 {e['unresolved']:,} 个。缺口不等于实测缺失。")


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
    """Enrich a freshly computed result, after selection."""
    detail = report["four_layers"] = dict(
        conditions=opts, requests={}, cache=dict(placements=[],orders=[]),
        scheduler=dict(orders=[]), service=dict(translations=[],orders=[]))
    if report["stability"] is not None:
        detail["cache"]["window_model"] = report.get("window_model", report["stability"]["model"])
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
    cache["peak_bounds_bytes"] = report["peak_bounds_bytes"]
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
        cache["reuse_positions"] = p["joint_reuse"].get("positions")
    if "translation" in opts:
        tr = _projection(case, report, base, "launch", "translation")
        detail["service"]["translations"].append(tr)
        report["layers"][3] += _translation_text(tr)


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
        cache[key] = dict(l1_miss=miss,target_l1_miss=read_box(total, n, miss))
    cache["delta"] = dict(target_l1_miss=_difference(
        cache["baseline"]["target_l1_miss"],cache["compared"]["target_l1_miss"]))
    result = attribution(dict(order=name,cache=cache),flows,supply=opts.get("supply"))
    result["requires_target_read_coverage"] = True
    if placement is not None:
        if "eviction_min" in opts:
            result["outside"] = outside_pair(placement.get("own_group_histogram"), opts["eviction_min"],
                                             cache, flows)
            if result["outside"] is None:
                result["outside_reason"] = "read_only_coverage_required"
        for key in ("counts","conditional"):
            if key in result and result[key].get("status","ok")=="ok":
                result[key]["locations"] = locations(result[key],placement)
    return result


def _execution(name, cells, grid, warps, fixed):
    x,y = cells
    for cell in cells:
        b,j,a,waiting = (cell.get(k) for k in ("active","issue","warps","waiting"))
        if not (all(_integer(t) for t in (b,j,a,waiting)) and 0 < j <= b <= a and a-waiting >= j):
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
    if cache.get("excluded") not in (None, ["no_target_read"]):
        return dict(result, reason="cache_excluded")
    if any(not _integer(c.get("global_read")) or not _integer(c.get("l1_miss"))
           or c["l1_miss"] > c["global_read"] for c in cells):
        return dict(result, reason="cache_excluded")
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
        if not _integer(cell.get("passes")) or cell["passes"] != 1:
            return "single_pass_unverified"
        if "restores" in cell and not _integer(cell["restores"]):
            return "cta_counts_unverified"
        if _integer(cell.get("restores"), 1):
            return "cta_restored"
        resources = cell.get("resources",{})
        if (any(resources.get(k) != grid for k in ("first","total")) or
            any(not _integer(resources.get(k),1) or resources[k] > grid
                for k in ("first_max","total_max"))):
            return "cta_counts_unverified"
    return None


def evidence_report(case, report, counters, records=()):
    """Only use identities in this run. No table of previous binary projections."""
    images = {item.get("cubin") for item in records}
    if records and (len(images) != 1 or not all(images)):
        raise ValueError("本次计时的二进制身份缺失或不一致。")
    info = dict(report, layers=list(report["layers"]), timing_image=next(iter(images), None))
    if report.get("pad") and any("events" in item for item in records):
        from .live import summarize
        from .timing_bounds import sensitivity

        pad = report["pad"]
        direction = summarize(pad, records)["direction"]
        info["timing_sensitivity"] = sensitivity(pad, records, direction)
    return info


def _identity(report, samples):
    expected = report.get("timing_image")
    if not expected:
        return "scalar_maps"
    found = [s.get("cubin") for s in samples if not s.get("error")]
    if any(x and x != expected for x in found):
        return "different"
    return "match" if found and all(found) else "unverified"


def measured_report(case, report, counters, timing, layers):
    """Attach independent order evidence without mutating the static report."""
    base = report["four_layers"]
    if not report["pad"] or counters["status"] == "unavailable":
        return base
    opts = base["conditions"]
    image = _identity(report, counters.get("samples", ()))
    if image in ("different", "unverified"):
        layers[0] += "部分剖析镜像与本次计时镜像不同或未核实，对应顺序只保留整核计数。"
    cache = dict(base["cache"],placements=list(base["cache"]["placements"]),orders=[])
    scheduler = dict(orders=[])
    service = dict(orders=[],translations=list(base["service"]["translations"]))
    detail = dict(base,cache=cache,scheduler=scheduler,service=service, image_check=image)
    grid = prod(case["grid"])
    warps = (prod(case["block"])+31)//32
    pad = report["pad"]
    flows = report["geometry"]["flows"]
    indices = {}
    observations, eligible = [], []
    detail["orders"] = observations
    for expected,sample in zip(([0,pad],[pad,0]),counters["samples"],strict=True):
        check(sample["order"] == expected,"计数顺序与布局不符。")
        name = "forward" if expected[0]==0 else "reverse"
        observation = dict(order=name, bases=sample.get("bases"), cubin=sample.get("cubin"),
                           input_sha256=sample.get("input_sha256"))
        observations.append(observation)
        if sample.get("error"):
            observation.update(excluded="capture_failed")
            cache["orders"].append(dict(order=name,excluded=["capture_failed"]))
            scheduler["orders"].append(dict(order=name,available=False,reason="capture_failed"))
            service["orders"].append(dict(order=name,reason="capture_failed"))
            layers[2] += " "+_order(name)+"采集失败，未参与联合分析。"
            continue
        cells = [sample["counts"][str(i)] for i in (0,pad)]
        error = _source_error(cells,grid)
        prefix = " "+_order(name)+" "
        sample_image = _identity(report, [sample])
        invalid = {"different":"instruction_image_mismatch",
                   "unverified":"instruction_image_unverified"}.get(sample_image)
        exclusion = error or invalid
        if exclusion:
            observation.update(excluded=exclusion)
        else:
            eligible.append((cells, sample))
        observation["restores"] = [c.get("restores", 0 if "resources" in c else None) for c in cells]
        observation["image_check"] = sample_image
        observation["global"] = {k:[c.get(k) for c in cells] for k in ("global_read", "global_write")}
        observation["target_logical"] = {
            k:[f["32"][s]["touches"] for s in ("baseline", "candidate")]
            for k, f in flows.items()
        }
        observation["issued_totals_verified"] = None
        # _source_error already checked first == total == grid for both cells
        # when a legacy record has no explicit restore field.
        checked = [dict(c, restores=c.get("restores",0)) for c in cells] if not error else cells
        test = analyze_order(checked,timing.get("direction"),excluded=exclusion)
        waiting = observation["wait"] = test["wait"]
        observation["count_hypotheses"] = {k:v for k,v in test.items() if k != "wait"}
        if "whole" in test:
            decision = "相容" if test["whole"]["total"]["joint"] else "不相容"
            layers[2] += (prefix+f"两项等待观测与整核读写、发射、L1 读缺失的非负次线性计数模型{decision}。"
                          "缺少独立指令投影，目标来源未定。")
        if error:
            cache["orders"].append(dict(order=name,excluded=[error]))
            scheduler["orders"].append(dict(order=name,available=False,reason=error))
            service["orders"].append(dict(order=name,reason=error))
            reason = {"single_pass_unverified":"单趟采集未确认", "cta_restored":"存在 CTA 恢复"}.get(error, "CTA 计数未通过核验")
            layers[2] += prefix+reason+"，仅保留整核分项观测。"
            continue

        address = (sample.get("bases") or {}).get(case["target"])
        actual = _integer(address,1) and (address-case["base"])%4096 == 0
        projection = tr = None
        tags = {}
        usable = not invalid
        if "ld" in flows and usable:
            for key,items,field,level in (("mapping",cache["placements"],"placement",1),
                                          ("translation",service["translations"],"translation_index",3)):
                if key not in opts:
                    continue
                if not actual:
                    layers[level] += prefix+"缺少相位一致的剖析基址，仅保留静态地址结果。"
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

        if not usable:
            error = "instruction_image_mismatch" if sample_image == "different" else "instruction_image_unverified"
            row = dict(order=name, excluded=[error])
        elif opts.get("target_read_coverage") and not actual and "ld" in flows:
            row = dict(order=name,excluded=["profile_base_unverified"])
        else:
            row = _cache_order(name,cells,flows,opts,projection)
        row["image_check"] = sample_image
        if "placement" in tags:
            row["placement"] = tags["placement"]
        if "counts" in row:
            counts = row["counts"]
            observation["target_delta"] = counts["target_delta"]
            layers[1] += (prefix+f"假设目标读覆盖准确，目标缺失差界 {counts['target_delta']}，"
                          f"warp 内首次 {counts['first_delta']}，重复 {counts['repeat_delta']}。")
            if row.get("outside"):
                old, new = (row["outside"][s]["external_gaps_min"] for s in ("baseline","candidate"))
                layers[1] += (f"假设返回时填充并刷新、仅同组替换可失效，至少 {old:,} → {new:,} 个"
                              "重复间隙需要本块目标标签以外的同组竞争者。")
            if "conditional" in row:
                c = row["conditional"]
                layers[1] += (f"加入初态与供数条件后重复缺失差界 {c['repeat_delta']}。"
                              if c["status"]=="ok" else "供数条件与观测不相容或依据不足。")
        elif not usable:
            layers[1] += prefix+"指令镜像未匹配，保留整核计数，目标缺失未定。"
        elif opts.get("target_read_coverage") and "ld" in flows:
            layers[1] += prefix+"剖析基址或全局读计数未通过检查，目标缺失未定。"
        cache["orders"].append(row)
        sched = (_execution(name,cells,grid,warps,opts.get("fixed_warp_assignment",False))
                 if usable else dict(order=name,available=False,reason=invalid))
        if "sign" in waiting and not exclusion:
            labels = {1:"同增", -1:"同减", 0:"未严格同向"}
            layers[2] += prefix+"未发射周期、长等待及各自按发射周期归一化的变化"+labels[waiting["sign"]]+"。"
        scheduler["orders"].append(sched)
        if sched.get("reason") in ("issue_mismatch","invalid_execution_totals","invalid_scheduler_data"):
            layers[2] += prefix+"未满足等发射周期下的联合检验条件。"
        diag = _service(name,cells,sched,row,timing.get("direction"),tr)
        if "translation_index" in tags:
            diag["translation_index"] = tags["translation_index"]
        service["orders"].append(diag)
    waits = [x["wait"] for x in observations if "wait" in x]
    support = sum(w["support"] for w in waits)
    strict = sum(w["strict_support"] for w in waits)
    directed = timing.get("direction") in ("slower", "faster")
    detail["wait_summary"] = dict(directed=directed, support=support, strict_support=strict,
                                  eligible=sum("excluded" not in w for w in waits))
    if directed:
        layers[2] += f"与耗时方向一致的采集顺序有 {support}/2 个，其中发射周期相等的有 {strict} 个。仅作相关性解释。"
    else:
        layers[2] += "没有明确的计时方向，不能据等待变化判断快慢。"
    if len(eligible) == 2:
        (x, a), (y, b) = eligible
        keys = ("device", "name", "seed", "grid", "block", "pad", "cubin", "input_sha256", "output")
        if all(k in a and a[k] is not None and a[k] == b.get(k) for k in keys) and a["input_sha256"] and a["cubin"]:
            same = a["bases"] == b["bases"] if a.get("bases") and b.get("bases") else None
            if same and (not isinstance(a["input_sha256"],dict)
                    or set(a["bases"])!=set(a["input_sha256"])
                    or any(not _integer(v,1) or v>=2**64 for v in a["bases"].values())):
                same=None
            comparison = order_contrast(x, y)
            envelope = order_envelope(x,y,equal_bases=same)
            detail["order_comparison"] = dict(equal_bases=same, metrics=comparison, envelope=envelope)
            if "M" in envelope["opposite"]:
                layers[1] += " 两序 L1 读缺失变化反号，未得到稳定方向。"
            if any(k in envelope["opposite"] for k in ("E","L","E/J","L/J")):
                layers[2] += " 至少一项等待指标在两序中反号，稳定方向未定。"
            if same is not True:
                layers[3] += "正逆序基址不同或未经核实，采集先后差可能混入地址差异。"
            if "dram_write" in comparison:
                change = comparison["dram_write"]
                later = change["later_minus_first"]
                layers[3] += f"同布局后采减先采的 DRAM 写字节数为 {later}（原布局、候选）。"
                if change["opposite"]:
                    layers[3] += "两序布局差反号，不能据此判定稳定的写流量方向。"
        else:
            detail["order_comparison"] = dict(excluded="run_identity_unverified")
    else:
        detail["order_comparison"] = dict(excluded="two_eligible_orders_required")
    link = detail["wait_link"] = link_wait(report, counters["samples"], detail)
    for k, item in link["orders"].items():
        if "fields" in item:
            lo, hi = item["fields"]["X"]["delta"]
            layers[2] += (f" {_order(k)}至少两个 warp 同时活跃且全部长等待的调度器周期差"
                          f"在 [{lo:,}, {hi:,}] 内。")
    if link["joint"].get("X", {}).get("direction") == "opposite":
        layers[2] += " 两序同时等待的方向相反，不能合并。"
    joined = {r["order"]: r.get("count_hypotheses",{}) for r in observations}
    shared = across_orders(joined, equal_bases=detail["order_comparison"].get("equal_bases"))
    detail["common_response"] = shared
    if "whole" in shared:
        test = shared["whole"]["models"]["total"]
        if not test["equal_input_compatible"]:
            layers[2] += " 同样的发射、整核读写和缺失计数对应不同等待观测。只用这些量无法给出无波动的共同解释。"
        elif not test["compatible"]:
            layers[2] += " 四个观测无法同时满足只用发射、整核读写和缺失计数的共同单调解释。"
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
