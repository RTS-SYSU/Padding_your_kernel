"""Conditional request equivalence for declared scalar SASS sites.

The disassembler, register provenance, branch semantics, absence of replays
and auxiliary projection are trusted premises. Never interpret executable code
or follow paths supplied inside evidence. An omitted or failed proof cannot
upgrade a matching sum to an instruction-level link.
"""

from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from math import gcd
import re
from struct import unpack_from

from .access_input import fields, require, _operation
from .api import digest
from .scalar_maps import grouped


def _nat(n, start=0):
    return type(n) is int and n >= start


def _section(blob, name):
    """Read one named ELF64 little-endian CUDA code section. No execution."""
    require(
        len(blob) >= 64
        and blob[:6] == b"\x7fELF\x02\x01"
        and unpack_from("<H", blob, 18)[0] == 190,
        "expected little-endian ELF64 CUDA image",
    )
    offset = unpack_from("<Q", blob, 40)[0]
    size, n, strings = unpack_from("<3H", blob, 58)
    require(
        size == 64 and strings < n and offset + n * size <= len(blob),
        "invalid image sections",
    )

    def read(index):
        start, length = unpack_from("<2Q", blob, offset + size * index + 24)
        require(start + length <= len(blob), "truncated section")
        return blob[start : start + length]

    table = read(strings)
    hits = []
    for i in range(n):
        pos = unpack_from("<I", blob, offset + size * i)[0]
        end = table.find(b"\0", pos)
        require(end >= pos, "invalid section name")
        if table[pos:end] == (".text." + name).encode("utf8"):
            hits.append(i)
    require(len(hits) == 1, "no unique function in image")
    return read(hits[0])


def instructions(binary, listing, name):
    """All instruction words at all offsets must match the ELF text."""
    text = _section(binary, name)
    pieces = re.split(
        r"(?m)^[ \t]*Function\s*:\s*(\S+)[ \t]*\r?$", listing.decode("utf-8-sig")
    )
    matches = [body for f, body in zip(pieces[1::2], pieces[2::2]) if f == name]
    require(len(matches) == 1, "no unique function in listing")
    word = r"/\*\s*0x([0-9a-fA-F]{16})\s*\*/"
    pattern = r"/\*([0-9a-fA-F]+)\*/\s*([^;\n]+);\s*" + word + r"\s*" + word
    rows = {}
    for off, body, lo, hi in re.findall(pattern, matches[0]):
        pc = int(off, 16)
        require(pc == 16 * len(rows), "missing, repeated or unordered PC")
        require(
            pc + 16 <= len(text)
            and unpack_from("<2Q", text, pc) == (int(lo, 16), int(hi, 16)),
            "instruction bytes differ from image",
        )
        rows[pc] = " ".join(body.split())
    require(rows and 16 * len(rows) == len(text), "incomplete disassembly")
    return rows


def _memory(body):
    x = body.split()
    return x[1] if x[0].startswith("@") and len(x) > 1 else x[0]


def _direction(body, size):
    op = _memory(body).split(".")
    require(op[0] in ("LDG", "STG"), "unsupported memory path")
    # Restrict the proof to scalar forms with known width. Address suffix .64
    # in a bracketed operand is not a data width.
    widths = {"U8": 1, "S8": 1, "U16": 2, "S16": 2, "64": 8}
    parts = [s for s in op[1:] if s not in ("E", "CONSTANT")]
    require(
        not parts or (len(parts) == 1 and parts[0] in widths),
        "unsupported scalar opcode",
    )
    require((widths[parts[0]] if parts else 4) == size, "instruction width mismatch")
    return "ld" if op[0] == "LDG" else "st"


def _sub(tree, first, step, count):
    """Substitute logical t = first + step * visit in the original integer DSL."""
    if not isinstance(tree, tuple):
        return tree
    if tree and tree[0] == "aff":
        *a, t, c = tree[1]
        return "aff", (*a, t * step if count > 1 else 0, c + t * first)
    return tuple(_sub(part, first, step, count) for part in tree)


def _normal(op, first, step, count):
    def term(coord, delta):
        key, *rest = _sub(coord.tree, first, step, count)
        if key == "aff":
            *a, c = rest[0]
            return key, (*a, c + delta)
        return (key, *rest), delta

    return (
        op.kind,
        term(op.row, op.dr),
        term(op.col, op.dc),
        op.clip,
        _sub(op.where.tree, first, step, count) if op.where else None,
    )


def _overlap(x, y):
    """Intersection of two finite progressions, without expanding the extent."""
    a, s, n = x
    b, t, m = y
    g = gcd(s, t)
    if (a - b) % g:
        return False
    # Smallest common value >= a, shifted if b is the larger start.
    first = a + s * (((b - a) // g * pow(s // g, -1, t // g)) % (t // g))
    stride = s * (t // g)
    first += max(0, (b - first + stride - 1) // stride) * stride
    return first <= min(a + (n - 1) * s, b + (m - 1) * t)


def _schedule(selection, proof, code):
    cfg = selection["access_input"]
    nx, ny = cfg["block"]
    gx, gy = cfg["grid"]
    matrix = cfg["matrix"]
    size = matrix.get("element_bytes", 4)
    domain = cfg.get("domain", [0, nx * gx, 0, ny * gy])
    for k, expected in (
        ("block", cfg["block"]),
        ("grid", cfg["grid"]),
        ("domain", domain),
        ("element_bytes", size),
        ("pitches", [matrix["width"], selection["pitch_elements"]]),
    ):
        require(digest(proof[k]) == digest(expected), f"machine {k} mismatch")
    constants = dict(
        W=matrix["width"],
        R=matrix["rows"],
        block_x=nx,
        block_y=ny,
        grid_x=gx,
        grid_y=gy,
    )
    data = {k: cfg[k] for k in ("matrix", "block", "grid", "accesses")}
    roles = [
        (phase["count"], _operation(op, constants))
        for phase in grouped(data)["phases"]
        for op in phase["ops"]
    ]
    ranges = defaultdict(list)
    used = set()
    sites = []
    require(isinstance(proof["sites"], list), "site list required")
    for site in proof["sites"]:
        fields(site, ("role", "pc", "instruction", "first", "step", "count", "address"))
        role, pc = site["role"], site["pc"]
        require(_nat(role) and role < len(roles), "invalid role")
        require(_nat(pc) and pc in code and pc not in used, "invalid or repeated PC")
        require(site["instruction"] == code[pc], "site differs from disassembly")
        used.add(pc)
        extent, logical = roles[role]
        first, step, count = site["first"], site["step"], site["count"]
        require(
            _nat(first)
            and _nat(step, 1)
            and _nat(count, 1)
            and first + (count - 1) * step < extent,
            "site outside iteration domain",
        )
        address = fields(site["address"], ("row", "col"), ("where", "clip", "dr", "dc"))
        emitted = _operation(dict(address, kind=_direction(code[pc], size)), constants)
        require(
            _normal(emitted, 0, 1, count) == _normal(logical, first, step, count),
            "direction, address or mask equality not proved",
        )
        ranges[role].append((first, step, count))
        sites.append([pc, role, first, step, count])
    for i, (extent, _) in enumerate(roles):
        intervals = ranges[i]
        require(sum(n for _, _, n in intervals) == extent, "incomplete multiplicity")
        require(
            all(not _overlap(x, y) for x, y in combinations(intervals, 2)),
            "repeated logical occurrence",
        )
    memory = {
        p for p, txt in code.items() if _memory(txt).split(".")[0] in ("LDG", "STG")
    }
    for key in ("auxiliary", "inactive"):
        pcs = proof[key]
        require(
            isinstance(pcs, list)
            and all(_nat(pc) for pc in pcs)
            and len(set(pcs)) == len(pcs)
            and used.isdisjoint(pcs),
            "PC classification overlaps",
        )
        used.update(pcs)
    require(used == memory, "missing or spurious global PC")
    return dict(
        roles=len(roles),
        global_sites=len(memory),
        target_sites=len(sites),
        pc_role_first_step_count=sites,
        iteration_slots=sum(n for n, _ in roles),
    )


def verify(selection, record, binding):
    """Bind one complete static schedule to both layouts in one observation."""
    require(
        isinstance(binding, (list, tuple)) and len(binding) == 3,
        "expected proof, image, listing",
    )
    proof, image, listing = binding
    require(
        isinstance(image, bytes) and isinstance(listing, bytes),
        "image and listing must be bytes",
    )
    fields(
        proof,
        (
            "format",
            "input_sha256",
            "pad",
            "target",
            "record_sha256",
            "binary_sha256",
            "sass_sha256",
            "function",
            "block",
            "grid",
            "domain",
            "element_bytes",
            "pitches",
            "sites",
            "auxiliary",
            "inactive",
            "premises",
        ),
    )
    require(proof["format"] == "rowpad.scalar.sass.v1", "unknown binding format")
    require(
        proof["input_sha256"] == selection["input_sha256"]
        and _nat(proof["pad"], 1)
        and proof["pad"] == selection["pad"]
        and proof["target"] == record["target"]
        and proof["record_sha256"] == digest(record),
        "layout, target or observation differs from proof",
    )
    require(
        proof["binary_sha256"] == record["binary_sha256"] == sha256(image).hexdigest()
        and proof["sass_sha256"] == sha256(listing).hexdigest(),
        "image or disassembly digest mismatch",
    )
    premises = fields(proof["premises"], ("address", "control", "coverage"))
    require(
        all(isinstance(s, str) and s.strip() for s in premises.values()),
        "empty premise",
    )
    name = proof["function"]
    require(isinstance(name, str) and name, "function name required")
    code = instructions(image, listing, name)
    return dict(
        status="static_checked",
        proof_sha256=digest(proof),
        sass_sha256=proof["sass_sha256"],
        function=name,
        instructions=len(code),
        premises=premises,
        schedule=_schedule(selection, proof, code),
        dynamic_trace=False,
    )
