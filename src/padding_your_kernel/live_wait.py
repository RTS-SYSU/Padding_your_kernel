"""Map qualified, current-run NCU totals to the shared waiting analysis.

A live receipt describes one run of both layouts. It does not supply a
binary-to-logical grouping proof. In particular a declared read coverage
alone cannot authorize a source-specific simultaneous-wait conclusion.
"""
from ._core.bounds import _integer
from ._core.evidence import _cache
from ._core.wait_link import attach


_TOTALS = dict(B="active", J="issue", A="warps", L="waiting",
               G="global_read", S="global_write", M="l1_miss",
               Q="l2_read", D="l2_miss", DR="dram_read", DW="dram_write")


def _point(cell, fixed):
    row = {k: cell[field] for k, field in _TOTALS.items() if _integer(cell.get(field))}
    peaks = cell.get("scheduler_peaks", {})
    if _integer(peaks.get("max_warps_per_scheduler"), 1):
        row["U"] = peaks["max_warps_per_scheduler"]
    if fixed:
        if _integer(peaks.get("schedulers_per_sm"), 1):
            row["R"] = peaks["schedulers_per_sm"]
            if _integer(cell.get("sm_count"), 1):
                row["K"] = row["R"] * cell["sm_count"]
        for k, peak in (("a", cell.get("warps_max")), ("b", peaks.get("active_max")),
                        ("j", peaks.get("issue_max"))):
            if _integer(peak):
                row[k] = peak
    return row


def _order(report, sample, observation, fixed):
    if "excluded" in observation:
        return dict(excluded=observation["excluded"])
    bases, hashes = sample.get("bases"), sample.get("input_sha256")
    if (not sample.get("cubin") or not sample.get("output")
            or not isinstance(bases, dict) or not isinstance(hashes, dict)
            or report["target"] not in bases or bases.keys() != hashes.keys()
            or not all(hashes.values())
            or any(not _integer(v, 1) or v >= 2**64 for v in bases.values())
            or (bases[report["target"]] - report["parameters"]["base"]) % 4096):
        return dict(excluded="unverified_input_or_address")
    # Reorder by layout, never by capture order or observed speed.
    a, b = [_point(sample["counts"][str(p)], fixed) for p in (0, report["pad"])]
    if any(a.get(k) != b.get(k) for k in ("U", "K", "R") if k in a and k in b):
        return dict(excluded="inconsistent_device_limits")
    values = {k: [a[k], b[k]] for k in sorted(a.keys() & b.keys())}
    try:
        cache = _cache(values)
    except ValueError:
        # Invalid cache relations cannot participate in the count-only test.
        # Independent cycle totals can still constrain simultaneous waits.
        values = {k: v for k, v in values.items() if k in "BJALUKRabj"}
        cache = dict(excluded="inconsistent_cache_counts")
    return dict(values=values, cache=cache,
                global_requests=dict(excluded="no_independent_projection"))


def link(report, samples, detail):
    fixed = detail["conditions"].get("fixed_warp_assignment", False)
    pairs = {row["order"]: _order(report, sample, row, fixed)
             for sample, row in zip(samples, detail["orders"], strict=True)}
    joint = detail["order_comparison"].get("equal_bases") is True
    # Matching addresses alone are insufficient if the device declarations differ.
    limits = [{k: p.get("values", {}).get(k) for k in ("U", "K", "R")}
              for p in pairs.values()]
    joint = joint and len(limits) == 2 and limits[0] == limits[1]
    result = attach(report["access_input"], [0, report["pad"]], report["sector_bytes"],
                    report["line_bytes"], pairs, joint)
    result.update(scope="whole_kernel", fixed_assignment_requested=fixed)
    return result
