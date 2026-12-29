"""Use the same H test for each candidate, before breaking ties by storage."""

from .read_positions import refine


def screen(obj, v, choices):
    """H(x) at zero depends on the demand class of x, not its hardware score."""
    info = dict(before_positive=any(choices), classes=[], excluded=[])
    if v:
        return choices, dict(info, method="strict_V")
    if len(choices) == 1:
        return choices, dict(info, method="no_positive_opportunity")
    if any(op.kind != "ld" for op in obj.warps):
        return choices, dict(info, method="not_pure_read")
    if obj.k == 1 or obj.line == obj.units.sector_bytes:
        return choices, dict(info, method="no_position_choice")

    kept = [0]
    proofs = {}
    for p in choices[1:]:
        i = obj.index(p)
        if i not in proofs:
            proof = None
            if i % obj.q == 0:
                reason = "unchanged_positions"
            elif obj.columns[i] != obj.columns[0]:
                reason = "request_or_thread_count"
            else:
                pad, h = refine(obj, i, zero_only=True)
                reason = h["reason"]
                if h["changed"]:
                    if pad or len(h["strict_witnesses"]) != 1:
                        raise ArithmeticError("invalid zero witness")
                    proof = (h["sector_bijection"], h["strict_witnesses"][0])
            proofs[i] = proof
            info["classes"].append(
                dict(demand_class=i, excluded=proof is not None, reason=reason)
            )
        if proofs[i] is None:
            kept.append(p)
        else:
            equality, strict = proofs[i]
            info["excluded"].append(
                dict(
                    pad=p,
                    demand_class=i,
                    candidate=0,
                    allowance_lines=0,
                    sector_bijection=equality,
                    strict=dict(strict, against_pad=p),
                    resource=obj.reads.comparison(0, p),
                )
            )
    return kept, dict(info, method="zero_only_H")


def describe(proof):
    rows = proof.get("zero_comparison", {}).get("excluded", ())
    if rows:
        row = rows[0]
        w = row["strict"]
        yield "\n### 零布局的位置证明\n"
        yield (
            f"零布局对 {len(rows)} 个候选分别有严格位置证明，其他候选继续比较。"
            f"其中 pad{row['pad']} 与零的逐请求量及块内扇区划分相同。"
            f"改回零时，{w['warps']} 个重复 warp 的位置峰值"
            f"从 {w['peak']} 降到 {w['selected_peak']}，"
            f"满足 {w['full_upper']} < {w['repeat_lower']}。"
        )
