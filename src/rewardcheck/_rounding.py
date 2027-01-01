"""Tell a real mismatch from rounding in recorded float32 or half-precision numbers."""

from __future__ import annotations

import math
from typing import Any, NamedTuple

from ._arrays import _Half
from .gae import ATOL

CAP = 1e-3  # the default tolerance stops growing here, however large the numbers are


class Noise(NamedTuple):
    """Float32 rounding a healthy result may carry, and the most its inputs could explain."""

    likely: float = 0.0
    worst: float = 0.0
    kind: str = ""  # half-precision format among the inputs


def _spacing(kind: str) -> float:
    return {"": 2.0**-23, "bfloat16": 2.0**-7}.get(kind, 2.0**-10)


def recorded(*values: Any) -> str:
    """The coarsest half-precision format among these values, or an empty string."""
    return max({x.dtype for x in values if isinstance(x, _Half)}, key=_spacing, default="")


def rounding(size: float, kind: str = "") -> Noise:
    """Rounding after operations on this total magnitude, repeated once per operation."""
    return Noise(size * _spacing(""), size * _spacing(kind), kind)


def total(*parts: Noise) -> Noise:
    return Noise(
        math.fsum(p.likely for p in parts),
        math.fsum(p.worst for p in parts),
        max((p.kind for p in parts), key=_spacing),
    )


def settle(
    expected: float, observed: float, noise: Noise, atol: float | None, coarse: str = ""
) -> tuple[str, str]:
    """Return a status and a reason for one recorded result.

    Without atol, the tolerance follows float32 rounding from ATOL up to CAP. An explicit
    atol is applied as is. A gap beyond the tolerance fails unless rounding could explain it.
    Coarse names the half-precision format of the result, which cannot show close agreement.
    Half-precision inputs still can, when they reproduce a result recorded in more detail.
    """
    coarse = coarse or recorded(observed)
    worst = noise.worst + (abs(observed) * _spacing(coarse) if coarse else 0.0)
    slack = max(ATOL, noise.likely) if atol is None else atol
    limit = min(slack, CAP) if atol is None else atol
    gap = abs(float(observed) - expected)
    if gap <= limit and not (coarse and worst > limit):
        return "PASS", ""
    half = coarse or noise.kind
    if gap > (max(slack, worst) if half or atol is None else slack):
        return "FAIL", ""
    if coarse:
        return "UNKNOWN", f"{coarse} is too coarse to judge. Copy values before that cast"
    return "UNKNOWN", f"{half or 'float32'} rounding could explain this gap"
