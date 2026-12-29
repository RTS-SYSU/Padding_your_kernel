"""Binary low-bit discrepancy of virtual cache-line labels. No device index map."""

from functools import lru_cache
from typing import NamedTuple


class Peak(NamedTuple):
    excess: int
    modulus: int
    start: int
    stop: int


def modulus_bound(n):
    """Least binary modulus >= n. At greater depths collisions only split."""
    return 1 << (max(1, n) - 1).bit_length()


def peak(sequence, k):
    """For every nonempty contiguous segment, excess over ceil(count/k).

    If occurrences of one residue have positions i_a in order, only intervals
    i_a..i_b can maximize that residue's excess. The excess on that interval
    is ceil(((k*b-i_b)-(k*a-i_a))/k). One running minimum per residue suffices.
    The input order must be the increasing order of distinct labels, even if
    reduced modulo a common multiple of k before this call.
    """
    if type(k) is not int or k <= 0:
        raise ValueError("a positive modulus is required")
    result = Peak(0, k, 0, int(bool(sequence)))
    by_residue = {}
    for i, v in enumerate(sequence):
        j = v % k
        count, least, pos = by_residue.get(j, (0, -i, i))
        z = k * count - i
        if z < least:
            least, pos = z, i
        extra = (z - least + k - 1) // k
        if extra > result.excess:
            result = Peak(extra, k, pos, i + 1)
        by_residue[j] = count + 1, least, pos
    return result


@lru_cache(maxsize=16384)
def _levels(residues, k):
    return tuple(peak(residues, 1 << h) for h in range(1, k.bit_length()))


def levels(ordered_labels, width=0):
    """Input sorted, unique. Translation by whole lines rotates all residues."""
    if not ordered_labels:
        return ()
    k = modulus_bound(max(width, len(ordered_labels)))
    first = ordered_labels[0]
    return _levels(tuple((v - first) % k for v in ordered_labels), k)


def discrepancy(shapes, origin, pitch, q):
    """Worst excess over all ordered segments and binary low-bit partitions.

    The distinct labels in a request may be translated together. No device
    hash or physical cache set is assumed by this quantity.
    """
    best = 0
    for coords in shapes:
        labels = sorted({(origin + r * pitch + c) // q for r, c in coords})
        if len(labels) <= best + 1:
            continue
        for item in levels(labels):
            best = max(best, item.excess)
    return best
