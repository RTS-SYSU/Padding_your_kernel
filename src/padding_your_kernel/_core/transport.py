"""Exact V obstruction from the pinned dev3 controls module."""


def upper_deficit(before, after):
    """Sharp shortage by the largest upward-closed demand surplus.

    When the sector coordinate increases, the minimum line coordinate
    included in an upper set can only decrease. A suffix maximum suffices
    for every transition. Histogram mass may exceed machine integers.
    """
    points = sorted(set(before) | set(after))
    if not points or sum(before.values()) != sum(after.values()):
        raise ValueError("expected two nonempty histograms of equal mass")
    rows = sorted({s for s, lines in points})
    heights = sorted({lines for s, lines in points})
    heights.append(heights[-1] + 1)
    index = {v: i for i, v in enumerate(heights)}
    deltas = {s: [0] * len(heights) for s in rows}
    for s, h in points:
        deltas[s][index[h]] = after.get((s, h), 0) - before.get((s, h), 0)
    dp = [0] * len(heights)
    parents = []
    for s in rows:
        current, links = [], []
        suffix = 0
        best = len(heights) - 1
        for j in reversed(range(len(heights))):
            if dp[j] > dp[best]:
                best = j
            suffix += deltas[s][j]
            current.append(suffix + dp[best])
            links.append(best)
        parents.append(links[::-1])
        dp = current[::-1]
    j = max(range(len(heights)), key=lambda k: (dp[k], k))
    worst = dp[j]
    thresholds = {}
    for s, links in zip(reversed(rows), reversed(parents), strict=True):
        thresholds[s] = heights[j]
        j = links[j]
    frontier = []
    prev = heights[-1]
    for s in rows:
        if thresholds[s] < prev:
            frontier.append([s, thresholds[s]])
            prev = thresholds[s]
    cells = [[s, h, before.get((s, h), 0), after.get((s, h), 0)] for s, h in points]
    inside = [c for c in cells if c[1] >= thresholds[c[0]]]
    b, a = (sum(c[j] for c in inside) for j in (2, 3))
    if a - b != worst or worst < 0:
        raise ArithmeticError("invalid transport deficit")
    return dict(
        frontier=frontier,
        baseline=b,
        candidate=a,
        minimum_unmatched=worst,
        columns=["sectors", "lines", "baseline", "candidate"],
        histogram=cells,
    )
