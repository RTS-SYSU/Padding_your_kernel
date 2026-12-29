"""One terminal proof from distinct per-block footprints. No timing inputs."""

from collections import Counter
from .grouping import read_classes
from .co_location import compare
from .index_demand import no_worse
from .position_zero import screen
from .window_demand import _compact, _segments

AXES = ("read_sectors", "write_sectors", "read_lines", "write_lines")


def blocks(obj):
    """All nonempty CTAs with weights, including contained and repeated supports."""
    if hasattr(obj, "masked_incidence"):
        for bid, copies, ops in obj.masked_incidence:
            if hasattr(ops, "segments"):  # A compressed run is always a read.
                yield bid, copies, (_compact(ops.segments(), obj.q), ())
                continue
            sides = {"ld": set(), "st": set()}
            for (_, op), _ in ops.items():
                sides[op.kind].update(pt for pt in op.coords if pt is not None)
            yield (
                bid,
                copies,
                tuple(
                    _compact(((r, c, c) for r, c in points), obj.q)
                    for points in sides.values()
                ),
            )
        return
    pairs = [(s.count, op) for s in obj.launch.phases for op in s.ops]
    ops = [op for _, op in pairs]
    sides = [[(n, op) for n, op in pairs if op.kind == k] for k in ("ld", "st")]
    for bid, copies in read_classes(obj.launch, obj.matrix, ops, obj.line):
        yield (
            bid,
            copies,
            tuple(_compact(_segments(obj, group, bid), obj.q) for group in sides),
        )


def _count(rows, base, pitch, unit):
    # After coalescing in logical coordinates, physical addresses are strictly
    # increasing. Only an interval's first label can repeat the preceding last.
    end = None
    result = 0
    for r, first, last in rows:
        start = base + r * pitch
        left, right = (start + first) // unit, (start + last) // unit
        result += right - left + (left != end)
        end = right
    return result


def strict(a, b):
    return a != b and all(x <= y for x, y in zip(a, b, strict=True))


def profiles(obj):
    """One scan of each weighted support, no per-logical-address label tables."""
    n = len(obj.a)
    u = obj.matrix.words_per_unit(obj.units.sector_bytes)
    width = obj.matrix.width
    table = [
        dict(
            demand_class=i,
            totals=[0] * 4,
            smaller_blocks=[0] * 4,
            larger_blocks=[0] * 4,
            witnesses={},
        )
        for i in range(n)
    ]
    active = groups = reads = 0
    for bid, copies, sides in blocks(obj):
        if not any(sides):
            continue
        active += copies
        if sides[0]:
            reads += copies
        groups += 1
        for j, (unit, rows) in enumerate(
            (unit, rows) for unit in (u, obj.q) for rows in sides
        ):
            if not rows:
                continue
            if j >= 2 and u == obj.q:
                continue
            # For i>=unit, no label is shared across rows, and the within-row
            # partitions repeat after one more whole unit of pitch.
            values = [
                _count(rows, obj.base, width + i, unit) for i in range(min(n, 2 * unit))
            ]
            first = values[0]
            for i, entry in enumerate(table):
                value = values[i if i < unit else unit + i % unit]
                entry["totals"][j] += copies * value
                if value == first:
                    continue
                sense = "smaller" if value < first else "larger"
                entry[sense + "_blocks"][j] += copies
                key = AXES[j] + "_" + sense
                if key not in entry["witnesses"]:
                    entry["witnesses"][key] = dict(
                        block=list(bid), before=first, after=value
                    )
    if not active:
        raise ArithmeticError("no represented active block")
    for entry in table:
        if u == obj.q:
            for field in ("totals", "larger_blocks", "smaller_blocks"):
                entry[field][2:] = entry[field][:2]
            for key, value in list(entry["witnesses"].items()):
                entry["witnesses"][key.replace("sectors", "lines")] = value
        entry["strict"] = strict(entry["totals"], table[0]["totals"])
    return table, active, groups, reads


def _reason(obj, p):
    """First failed guard before comparing local gains with zero."""
    i = obj.index(p)
    if not obj.requests.better_or_equal(i, 0):
        return "fails_V"
    base = obj.index_score(0)
    if obj.score(p) > base[0] or not no_worse(obj.index_score(p), base):
        return "fails_D"
    if not obj.before_block:
        # V=0 and d=0. At equal V the R comparison is already available.
        # Any strictly better V passing Q would contradict the first step.
        if (
            not obj.requests.equivalent(i, 0)
            or not obj.reads.comparison(0, p)["nonworse"]
        ):
            return "fails_Q"
    elif not obj.reads.assess(p)[0]:
        return "fails_Q"
    return None


def _front(values, domain):
    # Equal vectors are interchangeable here. Keep every integer in the audit.
    labels = {values[p] for p in domain}
    keep = {a for a in labels if not any(strict(b, a) for b in labels)}
    return [p for p in domain if values[p] in keep]


def _dominators(values, domain, final):
    # A later F comparison cannot increase growth. Every cost class surviving
    # the first front therefore still has a representative on the final front.
    winners = {}
    for p in final:
        winners.setdefault(values[p], p)
    return {
        v: next(p for w, p in winners.items() if strict(w, v))
        for v in {values[p] for p in domain} - winners.keys()
    }


def _screen(obj, table, pads):
    # A change of the sector count in ANY block precludes a bijection.
    watch = [0]
    for p in pads:
        i = obj.index(p)
        item = table[i]
        if (
            not any(item["larger_blocks"][:2])
            and not any(item["smaller_blocks"][:2])
            and obj.requests.equivalent(i, 0)
        ):
            watch.append(p)
    _, zero = screen(obj, 0, sorted(watch))
    return zero


def review(obj):
    """A total decrease always beats a tie and any positive exposure.

    Stop at a first nonempty tier. R can differ across the physical lifts of
    one label equivalence class, so only the local calculation shares indices.
    """
    if hasattr(obj, "_block_review"):
        return obj._block_review
    table, active, groups, reads = profiles(obj)
    origin = table[0]["totals"]
    states, checks, eligible = {}, [], []
    phases = ["block_footprint", "co_location_equal", "co_location_growth"]
    for name in phases:
        raw = []
        for i, entry in enumerate(table):
            if not i:
                continue
            tier = (
                phases[0]
                if entry["strict"]
                else phases[1]
                if entry["totals"] == origin
                else phases[2]
            )
            if tier != name:
                continue
            for p in obj.lifts(i):
                reason = _reason(obj, p)
                if reason:
                    states[p] = reason
                elif name != phases[0] and not i % obj.q:
                    # Whole-line shifts separate rows and cannot make a new equality.
                    states[p] = "no_new_equality"
                elif name != phases[0] and list(obj.a[i][:2]) == entry["totals"][:2]:
                    # Sum over requests = sum over CTAs iff no sector in a CTA
                    # is shared by two requests of the same direction.
                    states[p] = "no_shared_sector"
                else:
                    raw.append(p)
        if name != phases[0]:
            ids = {obj.index(p) for p in raw}
            relations = compare(obj, ids)
            for i, info in relations.items():
                table[i]["co_location"] = info
            for p in raw:
                answer = relations[obj.index(p)]["status"]
                if answer != "strict":
                    states[p] = "co_location_" + answer
            raw = [p for p in raw if p not in states]
        zero = _screen(obj, table, raw)
        excluded = {r["pad"] for r in zero["excluded"]}
        states.update(dict.fromkeys(excluded, "excluded_by_H_zero"))
        eligible = sorted(set(raw) - excluded)
        checks.append(dict(tier=name, before_zero=sorted(raw), zero=zero))
        if eligible:
            break
    vectors = {p: tuple(table[obj.index(p)]["totals"]) for p in eligible}
    costs = {
        p: tuple(max(v - t, 0) for v, t in zip(u, origin, strict=True))
        for p, u in vectors.items()
    }
    minimal_cost = _front(costs, eligible)
    front = _front(vectors, minimal_cost)
    winner = min(front, default=0)
    good, best = set(minimal_cost), set(front)
    lower_cost = _dominators(costs, eligible, front)
    lower_total = _dominators(vectors, minimal_cost, front)
    decisions = []
    for p in eligible:
        by = winner
        if p not in good:
            states[p] = "growth"
            by = lower_cost[costs[p]]
        elif p not in best:
            states[p] = "dominated"
            by = lower_total[vectors[p]]
        else:
            states[p] = "minimum" if p == winner else "storage"
        decisions.append(
            dict(
                pad=p,
                by=by,
                reason=states[p],
                totals=list(vectors[p]),
                growth=list(costs[p]),
            )
        )
    selected = table[obj.index(winner)]
    changed = list(zip(AXES, origin, selected["totals"], strict=True))
    tag = (
        ("block_footprint" if selected["strict"] else "co_location") if winner else None
    )
    if tag == "co_location" and selected["co_location"]["status"] != "strict":
        raise ArithmeticError("no strict block certificate")
    cap = [obj.a[0][j] for j in (0, 1, 4, 5)]
    if reads:
        cap[2] = min(cap[2], reads * obj.reads.full(0))
    if any(v > bound for v, bound in zip(selected["totals"], cap, strict=True)):
        raise ArithmeticError("invalid footprint exposure bound")
    claim = dict(
        scope="sum_over_blocks_separate_directions",
        reason=tag,
        axes=list(AXES),
        active_blocks=active,
        read_blocks=reads,
        support_groups=groups,
        baseline=origin,
        choice=winner,
        selected=selected,
        upper_bound=cap,
        decreases=[key for key, a, b in changed if a > b],
        increases=[key for key, a, b in changed if a < b],
        growth=list(costs.get(winner, (0, 0, 0, 0))),
        counts=dict(Counter(states.values())),
        minimum_growth_frontier=minimal_cost,
        frontier=front,
        zero_comparison=dict(
            excluded=[row for c in checks for row in c["zero"]["excluded"]]
        ),
    )
    if tag == "co_location":
        witness = selected["co_location"]["gain"]
        # The class index only proves equality. Absolute tags are recomputed
        # for the winning physical lift and the indicated original block.
        u = obj.matrix.words_per_unit(obj.units.sector_bytes)
        unit = u if witness["unit"] == "sector" else obj.q
        ends = [witness["pairs"][0][0], witness["pairs"][-1][-1]]

        def labels(p):
            return [
                (obj.base + r * (obj.matrix.width + p) + c) // unit for r, c in ends
            ]

        before, after = labels(0), labels(winner)
        if before[0] == before[1] or after[0] != after[1]:
            raise ArithmeticError("invalid absolute tag witness")
        claim["local_witness"] = dict(witness, before=before, after=after)
    audit = dict(
        claim=claim,
        classes=table,
        decisions=decisions,
        checks=checks,
        checked_lifts=[
            dict(pad=p, demand_class=obj.index(p), status=states[p])
            for p in sorted(states)
        ],
    )
    obj._block_review = audit
    return audit


def decide(obj, earlier):
    """A stronger named reason, H or C has priority over aggregate footprint."""
    obj.before_block = earlier
    if earlier or not obj.max_pad:
        return earlier, None
    audit = review(obj)
    p = audit["claim"]["choice"]
    if p:
        # Under the terminal precondition V and all named coordinates must tie.
        relation = obj.reads.comparison(0, p)
        if (
            not obj.requests.equivalent(obj.index(p), 0)
            or not relation["nonworse"]
            or relation["strict"]
        ):
            raise ArithmeticError("terminal qualification contradicts primary domain")
    return p, audit["claim"]


def diagnosis(obj):
    data = review(obj)
    return dict(
        data,
        applied=not obj.before_block and bool(obj.max_pad),
        earlier_pad=obj.before_block,
    )


def describe(claim):
    if not claim:
        return
    if not claim["choice"]:
        vetoes = claim["zero_comparison"]["excluded"]
        if vetoes:
            yield f"块内改善中有 {len(vetoes)} 个候选被零布局的严格位置证明排除。"
        yield "未找到满足保护的全块合计或跨请求共置改善。"
        return
    data = claim["selected"]
    yield f"\n按 {claim['active_blocks']:,} 个有效块分别去重再求和。一个地址在不同块出现时分别计数。"
    yield "\n| 块内去重合计 | pad0 | 所选布局 | 减少的块 | 增加的块 |\n|---|---:|---:|---:|---:|"
    for j, (key, name) in enumerate(
        zip(claim["axes"], ("读扇区", "写扇区", "读行", "写行"), strict=True)
    ):
        old, new = claim["baseline"][j], data["totals"][j]
        if old or new:
            yield f"| {name} | {old:,} | {new:,} | {data['smaller_blocks'][j]:,} | {data['larger_blocks'][j]:,} |"
    if claim["reason"] == "co_location":
        gain = claim["local_witness"]
        act = "读" if gain["kind"] == "ld" else "写"
        pairs = "、".join(
            f"两条请求均访问 {tuple(x)}"
            if x == y
            else f"两条请求分别访问 {tuple(x)} 与 {tuple(y)}"
            for x, y in gain["pairs"]
        )
        change = "新增同扇区关系" if gain["unit"] == "sector" else "两对由两行合到一行"
        yield f"\n所有块均保留原跨请求共享扇区及其共行关系。以块 {gain['block']} 的{act}请求为例，{pairs}。坐标用逻辑行、列表示。"
        yield f"{change}，对应标签 {gain['before']} → {gain['after']}。"
        if claim["increases"]:
            for j, key in enumerate(claim["axes"]):
                if claim["growth"][j]:
                    label = ("读扇区", "写扇区", "读行", "写行")[j]
                    yield f"{label}合计增加 {claim['growth'][j]:,}。由原请求量和读覆盖推出的合计上界为 {claim['upper_bound'][j]:,}。"
        else:
            yield "四项全块合计均持平。"
    else:
        yield "\n各方向、粒度的合计均不增，至少一个下降。允许块间相抵，原共享对可能改变。"
        for key in claim["decreases"]:
            j = claim["axes"].index(key)
            label = ("读扇区", "写扇区", "读行", "写行")[j]
            examples = []
            for side in ("smaller", "larger"):
                w = data["witnesses"].get(key + "_" + side)
                if w:
                    examples.append(
                        f"块 {w['block']} 从 {w['before']} 变为 {w['after']}"
                    )
            yield f"{label}示例中，" + "，".join(examples) + "。"
    yield "这些地址关系不保证同一映射下能同时放入、实际命中或运行时间改善。"
