"""One declared scalar stream, independent of presets and machine evidence.

Simple axes use the existing rectangular solver. Per-access predicates and
integer expressions expand to its explicit WarpOp interface. No source code,
path, expected result, instruction projection or performance datum is an input.
"""

import ast
from dataclasses import dataclass
from operator import add, eq, floordiv, ge, gt, le, lt, mod, mul, ne, not_, sub

from .block_signatures import _local, representatives
from .model import Access, Launch, Matrix, Phase
from .parametric import WarpOp, _integer


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fields(value, required, optional=()):
    require(isinstance(value, dict), "expected a JSON object")
    missing = set(required) - value.keys()
    unknown = value.keys() - set(required) - set(optional)
    require(not missing, f"missing fields {sorted(missing)}")
    require(not unknown, f"unexpected fields {sorted(unknown)}")
    return value


def pair(obj, key):
    v = obj[key]
    require(
        isinstance(v, (tuple, list)) and len(v) == 2 and all(_integer(i, 1) for i in v),
        f"expected positive integer pair for {key}",
    )
    return tuple(v)


def _matrix(data):
    fields(data, ("rows", "width"), ("base", "name", "element_bytes"))
    return Matrix(**{"name": "M", **data})


def _read_launch(data):
    """Read an unprojected standard Launch, including other operands."""
    fields(data, ("block", "grid", "domain", "phases"))
    require(isinstance(data["domain"], (list, tuple)), "expected an active rectangle")
    phases = []
    require(isinstance(data["phases"], (list, tuple)), "expected a list of phases")
    for phase in data["phases"]:
        fields(phase, ("count", "ops"))
        require(isinstance(phase["ops"], (list, tuple)), "expected a list of accesses")
        ops = []
        for item in phase["ops"]:
            fields(item, ("matrix", "kind", "row", "col"), ("dr", "dc"))
            op = dict(item)
            op["matrix"] = _matrix(op["matrix"])
            ops.append(Access(**op))
        phases.append(Phase(phase["count"], tuple(ops)))
    return Launch(
        pair(data, "block"), pair(data, "grid"), tuple(data["domain"]), tuple(phases)
    )


# Fixed order in the tuple supplied to each scalar expression. No Python
# source is executed. Only a small integer grammar is interpreted.
_AXES = ("x", "y", "t", "tx", "ty", "bx", "by", "u")
_BINARY = {
    ast.Add: add,
    ast.Sub: sub,
    ast.Mult: mul,
    ast.FloorDiv: floordiv,
    ast.Mod: mod,
}
_COMPARE = {ast.Lt: lt, ast.LtE: le, ast.Gt: gt, ast.GtE: ge, ast.Eq: eq, ast.NotEq: ne}


@dataclass(frozen=True)
class _Term:
    fn: object
    scalar: int | None = None
    axis: str | None = None
    delta: int = 0
    form: tuple | None = None
    expr: tuple | None = None

    @property
    def tree(self):
        return ("aff", self.form) if self.form is not None else self.expr


@dataclass(frozen=True)
class _Predicate:
    fn: object
    tree: tuple

    def __call__(self, v):
        return self.fn(v)


def _number(n):
    return _Term(lambda _: n, n, form=(0, 0, 0, 0, 0, n))


def _parse(text, constants, *, test=False):
    """Integer affine arithmetic, positive constant // and %, Boolean guards."""
    if type(text) is int and not test:
        return _number(text)
    require(
        isinstance(text, str) and 0 < len(text) <= 512,
        "expected short integer or predicate expression",
    )
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except (SyntaxError, RecursionError, ValueError) as exc:
        raise ValueError("invalid coordinate or predicate") from exc
    require(
        sum(1 for _ in ast.walk(tree)) <= 160, "coordinate or predicate too complex"
    )

    # Normalize affine spellings in the independent coordinates
    # (tx, ty, bx, by, t, constant). This makes tx+bx*block_x and x
    # share both the fast rectangular path and its order certificates.
    nx, ny = constants["block_x"], constants["block_y"]
    axes = {
        "tx": (1, 0, 0, 0, 0),
        "ty": (0, 1, 0, 0, 0),
        "bx": (0, 0, 1, 0, 0),
        "by": (0, 0, 0, 1, 0),
        "t": (0, 0, 0, 0, 1),
        "u": (1, nx, 0, 0, 0),
        "x": (1, 0, nx, 0, 0),
        "y": (0, 1, 0, ny, 0),
    }
    simple = {axes[k]: k for k in ("x", "y", "t")}

    def linear(fn, form):
        if not any(form[:-1]):
            return _number(form[-1])
        return _Term(fn, axis=simple.get(form[:-1]), delta=form[-1], form=form)

    def integer(a):
        if isinstance(a, ast.Constant) and type(a.value) is int:
            return _number(a.value)
        if isinstance(a, ast.Name):
            if a.id in constants:
                return _number(constants[a.id])
            require(a.id in _AXES, f"unknown coordinate {a.id}")
            idx = _AXES.index(a.id)
            return linear(lambda v: v[idx], axes[a.id] + (0,))
        if isinstance(a, ast.UnaryOp) and isinstance(a.op, (ast.UAdd, ast.USub)):
            part = integer(a.operand)
            if isinstance(a.op, ast.UAdd):
                return part
            if part.form is not None:
                return linear(lambda v: -part.fn(v), tuple(-i for i in part.form))
            return _Term(lambda v: -part.fn(v), expr=(mul, _number(-1).tree, part.tree))
        if isinstance(a, ast.BinOp) and type(a.op) in _BINARY:
            lhs, rhs = integer(a.left), integer(a.right)
            f = _BINARY[type(a.op)]
            if f in (floordiv, mod):
                require(
                    rhs.scalar is not None and rhs.scalar > 0,
                    "// and % require a positive constant divisor",
                )
            if f is mul:
                require(
                    lhs.scalar is not None or rhs.scalar is not None,
                    "one factor must be constant",
                )
            if lhs.scalar is not None and rhs.scalar is not None:
                return _number(f(lhs.scalar, rhs.scalar))

            def value(v):
                return f(lhs.fn(v), rhs.fn(v))

            if lhs.form is not None and rhs.form is not None:
                if f in (add, sub):
                    return linear(
                        value, tuple(f(x, y) for x, y in zip(lhs.form, rhs.form))
                    )
                if f is mul:
                    factor, other = (
                        (rhs.scalar, lhs)
                        if rhs.scalar is not None
                        else (lhs.scalar, rhs)
                    )
                    return linear(value, tuple(factor * x for x in other.form))
                if all(x % rhs.scalar == 0 for x in lhs.form[:-1]):
                    if f is mod:
                        return _number(lhs.form[-1] % rhs.scalar)
                    return linear(value, tuple(x // rhs.scalar for x in lhs.form))
            return _Term(value, expr=(f, lhs.tree, rhs.tree))
        raise ValueError("unsupported integer coordinate")

    def boolean(a):
        if isinstance(a, ast.BoolOp) and isinstance(a.op, (ast.And, ast.Or)):
            parts = [boolean(b) for b in a.values]
            fn = all if isinstance(a.op, ast.And) else any
            return _Predicate(
                lambda v: fn(b(v) for b in parts), (fn, tuple(b.tree for b in parts))
            )
        if isinstance(a, ast.UnaryOp) and isinstance(a.op, ast.Not):
            part = boolean(a.operand)
            return _Predicate(lambda v: not part(v), (not_, part.tree))
        if isinstance(a, ast.Compare) and all(type(op) in _COMPARE for op in a.ops):
            parts = [integer(x) for x in (a.left, *a.comparators)]
            cmps = [_COMPARE[type(x)] for x in a.ops]
            tests = list(zip(cmps, parts, parts[1:]))
            key = (all, tuple((cmp, x.tree, y.tree) for cmp, x, y in tests))
            if len(tests) == 1:
                compare, left, right = tests[0]
                return _Predicate(lambda v: compare(left.fn(v), right.fn(v)), key)
            return _Predicate(
                lambda v: all(cmp(x.fn(v), y.fn(v)) for cmp, x, y in tests), key
            )
        raise ValueError("expected a comparison or boolean combination")

    return boolean(tree.body) if test else integer(tree.body)


@dataclass(frozen=True)
class _Operation:
    kind: str
    row: _Term
    col: _Term
    dr: int
    dc: int
    where: object
    clip: bool

    def rect(self, m):
        if self.clip or self.where is not None:
            return None

        def axis(e, k):
            if e.scalar is not None:
                return 0, e.scalar + k
            if e.axis in ("x", "y", "t"):
                return e.axis, e.delta + k
            return None, 0

        r, dr = axis(self.row, self.dr)
        c, dc = axis(self.col, self.dc)
        if r is not None and c is not None:
            return Access(m, self.kind, r, c, dr, dc)
        return None

    def specialize(self, block, spans):
        """Fold only equations proved on this block, retaining inactive slots."""
        where = self.where
        if where is not None:
            guard = _local(where.tree, block, spans)
            if guard is False:
                return None
            if guard is True:
                where = None

        def fold(term):
            key, c, _, _ = _local(term.tree, block, spans)
            if key is None:
                return _number(c)
            if type(key[0]) is int:
                # The normalized affine basis is (tx,ty,t); the original
                # event vector has order (x,y,t,tx,ty,bx,by,u).
                a, b, t = key
                return _Term(lambda v: a * v[3] + b * v[4] + t * v[2] + c)
            return term

        return _Operation(
            self.kind,
            fold(self.row),
            fold(self.col),
            self.dr,
            self.dc,
            where,
            self.clip,
        )

    def point(self, v, m):
        if v is None or (self.where is not None and not self.where(v)):
            return None
        r, c = self.row.fn(v) + self.dr, self.col.fn(v) + self.dc
        if self.clip and not (0 <= r < m.rows and 0 <= c < m.width):
            return None
        # WarpOp validates every active coordinate, without silent clipping.
        return r, c


def _operation(data, constants):
    fields(data, ("kind", "row", "col"), ("dr", "dc", "where", "clip"))
    dr, dc = data.get("dr", 0), data.get("dc", 0)
    require(type(dr) is int and type(dc) is int, "integer offsets required")
    clip = data.get("clip", False)
    require(
        type(clip) is bool and data["kind"] in ("ld", "st"),
        "expected scalar ld/st and boolean clip",
    )
    pred = _parse(data["where"], constants, test=True) if "where" in data else None
    row, col = (_parse(data[k], constants) for k in ("row", "col"))
    return _Operation(data["kind"], row, col, dr, dc, pred, clip)


@dataclass(frozen=True)
class MaskedLaunch:
    matrix: Matrix
    block: tuple
    grid: tuple
    domain: tuple
    phases: tuple

    def steps(self, bx, by, *, with_roles=False):
        """Keep true lane positions and logical separators, even for empty steps."""
        x0, x1, y0, y1 = self.domain
        nx, ny = self.block
        threads = []
        for u in range(nx * ny):
            tx, ty = u % nx, u // nx
            x, y = nx * bx + tx, ny * by + ty
            threads.append(
                (x, y, tx, ty, bx, by, u) if x0 <= x < x1 and y0 <= y < y1 else None
            )
        role = 0
        for count, ops in self.phases:
            spans = nx - 1, ny - 1, count - 1
            specialized = [
                (idx, local)
                for idx, op in enumerate(ops, role)
                if (local := op.specialize((bx, by), spans)) is not None
            ]
            for t in range(count):
                step = []
                for start in range(0, len(threads), 32):
                    lanes = [
                        None if v is None else (v[0], v[1], t, *v[2:])
                        for v in threads[start : start + 32]
                    ]
                    for idx, op in specialized:
                        pts = tuple(op.point(v, self.matrix) for v in lanes)
                        if any(p is not None for p in pts):
                            item = (start // 32, WarpOp(self.matrix, op.kind, pts))
                            step.append((*item, idx) if with_roles else item)
                yield tuple(step)
            role += len(ops)

    def physical(self):
        x0, x1, y0, y1 = self.domain
        nx, ny = self.block
        for j in range(y0 // ny, (y1 - 1) // ny + 1):
            for i in range(x0 // nx, (x1 - 1) // nx + 1):
                yield (i, j), tuple(self.steps(i, j))

    def representatives(self, alignment=256):
        """Compress CTAs only under a common translation by whole intervals."""
        for _, steps, copies in self.representative_blocks(alignment):
            yield steps, copies

    def representative_blocks(self, alignment=256, *, allow_empty=False):
        """Keep the first physical CTA ID for reconstructing a window witness."""
        yield from representatives(
            self, self.matrix.words_per_unit(alignment), allow_empty
        )


def parse_description(data):
    """Return (Launch or MaskedLaunch, target Matrix). No order or keep allowed."""
    require(isinstance(data, dict), "expected a JSON description")
    if "launch" in data or "matrix" not in data:
        if "launch" in data:
            fields(data, ("launch",), ("target",))
            launch = _read_launch(data["launch"])
            target = data.get("target")
        else:
            launch = _read_launch(data)
            target = None
        mats = launch.matrices
        if target is None and len(mats) == 1:
            target = next(iter(mats))
        require(
            isinstance(target, str) and target in mats,
            "supply one existing matrix as the target",
        )
        return launch, mats[target]
    fields(data, ("matrix", "block", "grid", "phases"), ("domain",))
    m = _matrix(data["matrix"])
    block, grid = pair(data, "block"), pair(data, "grid")
    nx, ny = block[0] * grid[0], block[1] * grid[1]
    require(block[0] * block[1] <= 1024, "block exceeds 1024 threads")
    domain = data.get("domain", (0, nx, 0, ny))
    require(
        isinstance(domain, (list, tuple))
        and len(domain) == 4
        and all(_integer(i) for i in domain)
        and domain[0] < domain[1] <= nx
        and domain[2] < domain[3] <= ny,
        "invalid active rectangle",
    )
    constants = dict(
        W=m.width,
        R=m.rows,
        block_x=block[0],
        block_y=block[1],
        grid_x=grid[0],
        grid_y=grid[1],
    )
    phases, rectangular = [], []
    require(
        isinstance(data["phases"], (list, tuple)) and data["phases"], "expected phases"
    )
    for phase in data["phases"]:
        fields(phase, ("count", "ops"))
        require(
            _integer(phase["count"], 1) and isinstance(phase["ops"], (tuple, list)),
            "invalid phase",
        )
        ops = tuple(_operation(k, constants) for k in phase["ops"])
        phases.append((phase["count"], ops))
        rect = tuple(op.rect(m) for op in ops)
        if None not in rect:
            rectangular.append(Phase(phase["count"], rect))
    if len(rectangular) == len(phases):
        return Launch(block, grid, tuple(domain), tuple(rectangular)), m
    return MaskedLaunch(m, block, grid, tuple(domain), tuple(phases)), m
