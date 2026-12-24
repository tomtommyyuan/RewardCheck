"""Immutable, framework-free findings with fail-closed pytest semantics."""

import os
from dataclasses import dataclass

_ORDER = ("ERROR", "FAIL", "UNKNOWN", "PASS")
SHOWN = 20  # a broken batch can violate every coordinate, keep the pytest output readable


def debugging() -> bool:
    """Reports never echo private exceptions. Set REWARDCHECK_DEBUG=1 to let them propagate."""
    return os.environ.get("REWARDCHECK_DEBUG", "") not in ("", "0")


@dataclass(frozen=True)
class Finding:
    status: str
    check: str
    position: str = ""
    expected: float | None = None
    observed: float | None = None
    reason: str = ""

    def __str__(self) -> str:
        pairs = (("expected", self.expected), ("observed", self.observed))
        nums = [f"{name}={x:.6g}" for name, x in pairs if x is not None]
        if self.expected is not None and self.observed is not None:
            nums.append(f"delta={self.observed - self.expected:+.6g}")
        parts = (self.status, self.check, self.position, *nums, self.reason)
        return " ".join(p for p in parts if p)


@dataclass(frozen=True)
class Report:
    findings: tuple[Finding, ...]
    boundary: str = "unspecified boundary"
    note: str = ""

    @property
    def status(self) -> str:
        ranks = [_ORDER.index(f.status) if f.status in _ORDER else 0 for f in self.findings]
        return _ORDER[min(ranks)] if ranks else "UNKNOWN"

    @property
    def ok(self) -> bool:
        return self.status == "PASS"

    def __str__(self) -> str:
        shown = [f for f in self.findings if f.status != "PASS"] or list(self.findings)
        lines = [f"{self.status} [{self.boundary}]", *(f"  {f}" for f in shown[:SHOWN])]
        if len(shown) > SHOWN:
            lines.append(f"  ... {len(shown) - SHOWN} more")
        if self.note:
            lines.append(f"  note: {self.note}")
        return "\n".join(lines)
