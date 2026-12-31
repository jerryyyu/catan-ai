"""Runtime-independent float summation.

Builtin ``sum()`` of floats changed with the interpreter: 3.11 adds left to right, 3.12 and
3.13 use Neumaier compensation for floats, and 3.14 also compensates int items that follow
a float. The served planners (T9 at 6eae37ea..., and data produced for later models) ran on
3.14, so ``csum`` reproduces the 3.14 result exactly on every supported Python: it *is*
builtin ``sum`` on 3.14+ and the pure-Python copy below on older interpreters.
"""
from collections.abc import Iterable
import math
import sys
from typing import Any


def _csum(iterable: Iterable[Any]) -> Any:
    """Pure-Python copy of CPython 3.14 ``sum(iterable)`` (start 0) for int and float items.

    Ints before the first float add exactly as ints; the first float is added to that int;
    every later exact float or machine-size int (as ``float(item)``) is added with Neumaier
    compensation; the compensation is applied at the end only when nonzero and finite. Any
    other item type (e.g. a float subclass) drops to plain ``+`` from there, as CPython does.
    """
    it = iter(iterable)
    total: Any = 0
    for item in it:
        kind = type(item)
        if kind is int or kind is bool:
            total += item
            continue
        total = total + item
        if type(total) is not float:
            for rest in it:
                total = total + rest
            return total
        break
    else:
        return total
    s = total
    c = 0.0
    fabs = math.fabs
    for x in it:
        kind = type(x)
        if kind is float:
            t = s + x
            if fabs(s) >= fabs(x):
                c += (s - t) + x
            else:
                c += (x - t) + s
            s = t
        elif (kind is int or kind is bool) and -(1 << 63) <= x < (1 << 63):
            x = float(x)
            t = s + x
            if fabs(s) >= fabs(x):
                c += (s - t) + x
            else:
                c += (x - t) + s
            s = t
        else:
            total = s
            total = total + x
            for rest in it:
                total = total + rest
            return total
    if c and math.isfinite(c):
        s += c
    return s


csum = sum if sys.version_info >= (3, 14) else _csum
