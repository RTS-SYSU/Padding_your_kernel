"""Shared arithmetic for paired counter bounds. Counts and ratios are exact."""
from fractions import Fraction

from .parametric import _integer


def check(ok, why):
    if not ok:
        raise ValueError(why)


def _difference(x, y):
    """Interval for candidate y minus baseline x."""
    return [y[0]-x[1], y[1]-x[0]]


def _pair(value):
    if _integer(value):
        return value, value
    if (isinstance(value,(list,tuple)) and len(value) == 2
            and all(_integer(v) for v in value) and value[0] <= value[1]):
        return tuple(value)
    raise ValueError("expected a nonnegative count or ordered bounds")


def _ratio(f):
    return [f.numerator, f.denominator]


def fixed_prices(inputs, outcome):
    """Reject Y = a + sum(b_i X_i) with common nonnegative a and b_i.

    inputs maps count names to (baseline, candidate) counts or count intervals.
    A strict contradiction must survive the most favorable endpoints. The
    outcome can itself be an interval, e.g. cycles with all active warps waiting.
    """
    y0, y1 = map(_pair, outcome)
    x = {key:tuple(map(_pair,pair)) for key,pair in inputs.items()}
    if any(len(pair) != 2 for pair in x.values()):
        raise ValueError("expected two layouts")
    if y1[0] > y0[1]:
        high, low, h, l = 1, 0, y1[0], y0[1]
    elif y0[0] > y1[1]:
        high, low, h, l = 0, 1, y0[0], y1[1]
    else:
        return dict(excluded=False, reason="outcomes_overlap")
    # With a nonnegative intercept the ratio cannot exceed 1 or the
    # largest input growth factor. A new term with zero baseline is unbounded.
    factor = Fraction(1)
    for pair in x.values():
        a,b = pair[low][0],pair[high][1]
        if not a:
            if b:
                return dict(excluded=False, reason="unbounded_ratio",
                            larger=("baseline","candidate")[high])
        else:
            factor = max(factor, Fraction(b,a))
    gap = h - factor*l
    result = dict(excluded=gap>0, larger=("baseline","candidate")[high],
                  growth_cap=_ratio(factor))
    if gap > 0:
        result["gap"] = _ratio(gap)
        # If every coefficient including the intercept is allowed to grow
        # by at most a common multiple, this multiple is necessary.
        result["coefficient_factor_min"] = _ratio(h/(factor*l)) if l else None
        # With counts fixed, reduce the high outcome and raise the low
        # outcome by a common relative tolerance until the contradiction ends.
        result["relative_tolerance_min"] = _ratio(gap/(h+factor*l))
    return result
