"""Post-selection multiset comparisons. All counts are for one direction."""

from collections import Counter
from itertools import combinations_with_replacement

from ._core.access_input import require
from ._core.parametric import _integer
from ._core.request_order import transport


def validate_transitions(detail, issued):
    """Validate [sectors0,lines0,sectorsP,linesP,count] for 32 and 128 bytes."""
    require(
        isinstance(detail, dict) and detail and detail.keys() <= {"ld", "st"},
        "invalid target directions",
    )
    for kind, entries in detail.items():
        i = 0 if kind == "ld" else 2
        require(isinstance(entries, list) and entries, "missing paired labels")
        seen = set()
        for x in entries:
            require(
                isinstance(x, list) and len(x) == 5 and all(_integer(t, 1) for t in x),
                "invalid paired label or count",
            )
            require(
                all(
                    lines <= sectors <= min(32, 4 * lines)
                    for sectors, lines in (x[:2], x[2:4])
                ),
                "invalid 32-byte sector and 128-byte line counts",
            )
            key = tuple(x[:4])
            require(key not in seen, "duplicate paired label")
            seen.add(key)
        totals = [sum(row[j] * row[4] for row in entries) for j in (0, 2)]
        require(
            totals == [v[i] for v in issued], "transition and target totals disagree"
        )


def sector_pairs(hist):
    counts = Counter()
    for (a, _, b, _), n in hist.items():
        counts[a, b] += n
    return counts


def _coarse(hist):
    """A check after pooling roles. Never substitute this for the original V."""
    a, b = Counter(), Counter()
    for (s0, lines0, sp, lines_p), n in hist.items():
        a[s0, lines0] += n
        b[sp, lines_p] += n
    return transport(a, b)


def _compare(old, new):
    same = sum((old & new).values())
    a, b = sum(old.values()), sum(new.values())
    missing, added = a - same, b - same
    # A matching that retains all min counts and pairs the leftovers
    # arbitrarily attains the lower bound. No warp identities are assumed.
    return dict(
        logical=a,
        issued=b,
        max_unchanged=same,
        min_changed_among_paired=min(missing, added),
        min_edits=max(missing, added),
        deficit=missing,
        surplus=added,
        extra_only_possible=missing == 0,
        resampling_possible=new.keys() <= old.keys(),
    )


def paired_labels(old, entries):
    new = Counter({tuple(r[:4]): r[4] for r in entries})
    return dict(
        columns=["sectors0", "lines0", "sectorsP", "linesP", "copies"],
        logical=[[*k, old[k]] for k in sorted(old)],
        issued=[[*k, new[k]] for k in sorted(new)],
        sectors=_compare(sector_pairs(old), sector_pairs(new)),
        joint=_compare(old, new),
        pooled_transport=[_coarse(old), _coarse(new)],
        lines=[
            [sum(k[j] * n for k, n in c.items()) for j in (1, 3)] for c in (old, new)
        ],
        scope="labels_only_no_identification_of_pc_mask_or_lane",
    )


def extra_lower_bound(points, residual):
    """A necessary number of *whole additional* logical requests.

    Each component bounds the gain from one repetition. When two request
    types attain the bound, give an integer example. No example is not
    an exclusion; the two-type search is only a certificate shortcut.
    """
    assert points and min(residual) >= 0
    k = max((v - 1) // max(p[j] for p in points) + 1 for j, v in enumerate(residual))
    ans = dict(lower=k, attained_by=None)
    if k == 0:
        return dict(ans, attained_by=[])
    for x, y in combinations_with_replacement(sorted(points), 2):
        # n*x + (k-n)*y = residual
        i = 0 if x[0] != y[0] else 1
        n = (residual[i] - k * y[i]) // (x[i] - y[i]) if x != y else k
        if 0 <= n <= k and all(
            n * x[j] + (k - n) * y[j] == v for j, v in enumerate(residual)
        ):
            ans["attained_by"] = [[*p, c] for p, c in ((x, n), (y, k - n)) if c]
            break
    return ans
