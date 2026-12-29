"""Validate and canonicalize scalar maps. Extent is an index domain only."""

import json
from collections import defaultdict

from .access_input import fields, require
from .parametric import _integer


def grouped(data):
    fields(data, ("matrix", "block", "grid", "accesses"), ("domain",))
    require(
        isinstance(data["accesses"], (tuple, list)) and data["accesses"], "expected access maps"
    )
    maps = defaultdict(dict)
    for item in data["accesses"]:
        fields(item, ("kind", "row", "col"), ("extent", "where", "clip", "dr", "dc"))
        entry = dict(item)
        n = entry.pop("extent", 1)
        require(_integer(n, 1), "extent must be a positive integer")
        # Remove only literally identical maps. Sharing a single address
        # or touching the same lines at one pad never establishes identity.
        key = json.dumps(entry, sort_keys=True, allow_nan=False)
        maps[n][key] = entry
    common = {k: v for k, v in data.items() if k != "accesses"}
    parts = [
        dict(count=n, ops=[entries[k] for k in sorted(entries)])
        for n, entries in sorted(maps.items())
    ]
    return dict(**common, phases=parts)
