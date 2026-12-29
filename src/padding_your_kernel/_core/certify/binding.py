"""A read order binds the complete LD projection, independently of logical steps."""
from dataclasses import dataclass, replace
from itertools import chain

from ..model import Phase


def project(phases, keep):
    """Select verified logical occurrences, retaining duplicate addresses.

    A row of keep names positions *within* one original step. The image
    adapter, not this function, is responsible for justifying each omission.
    Ordinals for the read order below refer to this corrected stream.
    """
    if len(phases) != len(keep):
        raise ValueError("one projection per phase required")
    out = []
    for phase, indices in zip(phases, keep):
        if (len(indices) != len(set(indices)) or
                any(type(i) is not int or not 0 <= i < len(phase.ops) for i in indices)):
            raise ValueError("invalid occurrence in projection")
        out.append(Phase(phase.count, tuple(phase.ops[i] for i in indices)))
    return tuple(out)


def reads(launch, matrix):
    """Iterate (op,t) pairs in flattened, target-only logical read order."""
    for phase in launch.phases:
        ops = [op for op in phase.ops if op.matrix == matrix and op.kind == "ld"]
        if ops:
            for t in range(phase.count):
                for op in ops:
                    yield op, t


@dataclass(frozen=True)
class ReadOrder:
    """Dynamic target LD ordinals in issue order and their first mandatory uses.

    Times are ordered *positions*, not cycles. Missing uses are unknown.
    An empty order is valid only for a stream with no target reads.
    """
    ordinal: tuple[int, ...]
    issue: tuple[int, ...]
    need: tuple[int | None, ...]

    def __post_init__(self):
        n = len(self.ordinal)
        if (not all(isinstance(v, tuple) and len(v) == n for v in
                    (self.ordinal, self.issue, self.need))
                or any(type(i) is not int for i in self.ordinal)
                or sorted(self.ordinal) != list(range(n))):
            raise ValueError("all target read occurrences must be bound once")
        if (any(type(i) is not int or i < 0 for i in self.issue)
                or any(a >= b for a, b in zip(self.issue, self.issue[1:]))
                or any(d is not None and (type(d) is not int or d <= s)
                       for s, d in zip(self.issue, self.need))):
            raise ValueError("invalid issue or first-use position")

    @classmethod
    def batches(cls, sizes, repeat=1, ordinal=None):
        """Encode supplied ordered antichains within one warp.

        A synthetic completion slot after each batch expresses precedence
        only. The caller must establish the batch partition independently.
        """
        sizes = tuple(sizes)
        if (type(repeat) is not int or repeat<1
                or any(type(k) is not int or k<1 for k in sizes)):
            raise ValueError("positive integer batch sizes and repetition required")
        issue,need=[],[]
        t=0
        for _ in range(repeat):
            for k in sizes:
                issue.extend(range(t,t+k))
                need.extend([t+k]*k)
                t+=k+1
        if ordinal is None:
            ordinal=range(len(issue))
        return cls(tuple(ordinal),tuple(issue),tuple(need))

    @classmethod
    def from_path(cls, launch, matrix, path):
        """Use a validated existing WarpPath, dropping only non-target slots."""
        bound = path.bind(launch)
        from ..dependency import cuts
        # Validate the full path (including store completion fields).
        for _ in cuts(bound, {m: 0 for m in launch.matrices.values()}):
            pass
        target = [i for i, op in enumerate(chain.from_iterable(launch.steps(path.cta, path.warp)))
                  if op.kind == "ld" and op.matrix == matrix]
        lookup = {original: i for i, original in enumerate(target)}
        slots = [(lookup[k], i, need) for i, (k, need, _) in enumerate(path.slots) if k in lookup]
        return cls(*(tuple(row[j] for row in slots) for j in range(3)))

    def bind(self, launch, matrix):
        """Validate the full binding, return logical reads for lookup by ordinal."""
        if launch.matrices.get(matrix.name) != matrix:
            raise ValueError("target matrix absent from launch")
        ops = tuple(reads(launch, matrix))
        if len(ops) != len(self.ordinal):
            raise ValueError("path does not cover the declared target reads")
        return ops

    def deadlines(self, late=True):
        """Extremal completions under the stated local order."""
        end = self.issue[-1]+1 if self.issue else 0
        return tuple(d if d is not None else (end if late else i+1)
                     for i,d in zip(self.issue, self.need))

def parse_order(spec, count=None):
    """Parse a complete dynamic order, bounding expansion by the projected LD count."""
    if not isinstance(spec, dict):
        raise ValueError("expected a read order object")
    if "batches" in spec:
        if set(spec) - {"batches", "repeat", "ordinal"}:
            raise ValueError("unexpected batch field")
        sizes, repeat = spec["batches"], spec.get("repeat", 1)
        if (not isinstance(sizes, (list, tuple)) or type(repeat) is not int or repeat < 1
                or any(type(k) is not int or k < 1 for k in sizes)
                or (not sizes and repeat != 1)):
            raise ValueError("expected a list of positive batch sizes")
        n = sum(sizes) * repeat
        if count is not None and n != count:
            raise ValueError("batch sizes do not cover the projected reads")
        return ReadOrder.batches(sizes, repeat, spec.get("ordinal"))
    if set(spec) - {"issue", "need", "ordinal"} or not {"issue", "need"} <= spec.keys():
        raise ValueError("expected issue, need and optional ordinal")
    issue = tuple(spec["issue"])
    if count is not None and len(issue) != count:
        raise ValueError("order does not cover the projected reads")
    return ReadOrder(tuple(spec.get("ordinal", range(len(issue)))), issue, tuple(spec["need"]))


def bind_projection(launch, target, *, keep=None, order=None):
    """Correct occurrence multiplicities BEFORE binding logical LD ordinals.

    Projection is explicit. Coincident addresses alone never remove an LD or ST.
    All reported phases (including path indices) refer to the resulting launch.
    """
    if keep is not None:
        launch = replace(launch, phases=project(launch.phases, keep))
    if target not in launch.matrices:
        raise ValueError("target absent from projected launch")
    if order is not None:
        m = launch.matrices[target]
        count = sum(p.count for p in launch.phases for op in p.ops
                    if op.matrix == m and op.kind == "ld")
        if not isinstance(order, ReadOrder):
            order = parse_order(order, count)
        order.bind(launch, m)
    return launch, order
