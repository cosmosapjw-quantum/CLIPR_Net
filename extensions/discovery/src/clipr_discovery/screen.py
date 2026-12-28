"""Exact filtering for a specified tolerance. Inputs contain only released records."""
from dataclasses import dataclass
from math import isqrt
import numpy as np


@dataclass(frozen=True)
class Candidate:
    left: int
    right: int
    sign: int
    errors: int


@dataclass(frozen=True)
class Result:
    candidate: Candidate | None
    verified: int
    fallback_blocks: int
    pairs: int


def _signs(x, ndim):
    a = np.asarray(x)
    if a.ndim != ndim or not a.size or a.dtype.kind not in "if":
        raise ValueError("nonempty signed numeric arrays required")
    if not np.all((a == -1) | (a == 1)):
        raise ValueError("only finite signs -1 and +1 are allowed")
    return a.astype(np.int8, copy=False)


def _words(a):
    # One integer per column. Zero-fill unused bits and fix byte order.
    cols = np.zeros((a.shape[1], 8), dtype=np.uint8)
    b = np.packbits(a.T > 0, axis=1, bitorder="little")
    cols[:, :b.shape[1]] = b
    return cols.view("<u8").ravel()


def _pairs(x, z, d, cap):
    """Union of matches in both orientations, without computing pair products."""
    width = x.shape[1]
    keys = []
    size = 0
    for ix in np.array_split(np.arange(x.shape[0]), d + 1):
        left, right = _words(x[ix]), _words(z[ix])
        order = np.argsort(left)
        sorted_left = left[order]
        both = np.concatenate([right, right ^ np.uint64((1 << len(ix)) - 1)])
        lo = np.searchsorted(sorted_left, both)
        hi = np.searchsorted(sorted_left, both, side="right")
        hits = np.flatnonzero(hi != lo)
        if not hits.size:
            continue
        lengths = hi[hits] - lo[hits]
        total = int(lengths.sum())
        size += total
        if size > cap:
            return None
        pos = np.arange(total) + np.repeat(lo[hits] - (lengths.cumsum()-lengths), lengths)
        keys.append(order[pos] * width + np.repeat(hits % width, lengths))
    if not keys:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.concatenate(keys))


def _dense(x, z):
    import torch
    with torch.no_grad():
        m = torch.from_numpy(x.astype(np.float32)).T @ torch.from_numpy(z.astype(np.float32))
        m = m.flatten()
        high, i = m.max(0)
        low, j = m.min(0)
        if high.item() > -low.item() or (high.item() == -low.item() and i.item() < j.item()):
            return int(i), int(high)
        return int(j), int(low)

def _tiled(x, z, check):
    """Exhaustive float32 products with bounded output workspace and row-major ties."""
    a, b = np.ascontiguousarray(x.T, np.float32), np.ascontiguousarray(z, np.float32)
    h = x.shape[1]
    best = -1
    for start in range(0, h, 128):
        if check is not None:
            check()
        part = a[start:start+128] @ b
        k = int(np.abs(part).argmax())
        score = int(part.flat[k])
        if abs(score) > best:
            best = abs(score)
            record = (start*h+k, score)
    return record


def screen(left, right, labels, *, errors=0, method="bands", max_hits=262144, check=None):
    """Best signed product with <=errors disagreements.

    Inputs are acquired signs [rectangles, rows, width] and reconstructed
    binary outcomes [rectangles, rows]. Rectangles tile the square grid in row
    major group order. Each trial uses a fresh world. Each bank has
    sqrt(rectangles) * width entries. Ties prefer smaller global addresses.
    The tiled fallback uses O(128*width) score memory. The optional check
    callback may raise TimeoutError between rectangles or tiles.
    """
    if type(errors) is not int or type(max_hits) is not int or max_hits < 1:
        raise ValueError("errors and max_hits must be integers, max_hits positive")
    if method not in ("bands", "dense", "tiled"):
        raise ValueError("unknown method")
    a, b, y = _signs(left, 3), _signs(right, 3), _signs(labels, 2)
    blocks, rows, width = a.shape
    groups = isqrt(blocks)
    if a.shape != b.shape or a.shape[:2] != y.shape or groups**2 != blocks:
        raise ValueError("expected a square tiling and conformable arrays")
    if rows > 64 or errors < 0 or errors * 2 >= rows:
        raise ValueError("require 0 <= 2*errors < rows <= 64")
    best = None
    verified = fallback = 0
    for k in range(blocks):
        if check is not None:
            check()
        x, z = a[k], b[k] * y[k, :, None]
        keys = None if method != "bands" else _pairs(x, z, errors, max_hits)
        if keys is None:
            fallback += int(method == "bands")
            verified += width**2
            idx, val = _dense(x, z) if method == "dense" else _tiled(x, z, check)
        elif not keys.size:
            continue
        else:
            verified += int(keys.size)
            i, j = np.divmod(keys, width)
            score = (x[:, i] * z[:, j]).sum(0, dtype=np.int32)
            p = int(np.abs(score).argmax())
            idx, val = int(keys[p]), int(score[p])
        err = (rows - abs(val)) // 2
        if err <= errors:
            l, r = divmod(k, groups)
            item = (err, l*width+idx//width, r*width+idx%width, 1 if val > 0 else -1)
            if best is None or item < best:
                best = item
    obj = None if best is None else Candidate(best[1], best[2], best[3], best[0])
    return Result(obj, verified, fallback, blocks*width*width)
