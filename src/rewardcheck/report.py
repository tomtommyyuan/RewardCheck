"""Immutable, framework-free findings with fail-closed pytest semantics."""

import os
from collections.abc import Collection
from dataclasses import dataclass
from typing import ClassVar

_ORDER = ("ERROR", "FAIL", "UNKNOWN", "PASS")
SHOWN = 20  # a broken batch can violate every coordinate, keep the pytest output readable


def debugging() -> bool:
    """Reports never echo private exceptions. Set REWARDCHECK_DEBUG=1 to let them propagate."""
    return os.environ.get("REWARDCHECK_DEBUG", "") not in ("", "0")


def _requirements(require: Collection[str], available: Collection[str]) -> tuple[str, ...]:
    if isinstance(require, (str, bytes)) or not isinstance(require, Collection):
        raise TypeError("require must be a collection of coverage names, e.g. ('sum',)")
    names = tuple(require)
    for name in names:
        if not isinstance(name, str) or name not in available:
            choices = ", ".join(available) or "none"
            raise ValueError(f"unknown coverage {name!r} (available: {choices})")
    return names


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

    def _check_status(self, *names: str) -> str:
        group = tuple(f for f in self.findings if f.check in names)
        return Report(group).status if group else "NOT_CHECKED"

    @property
    def ok(self) -> bool:
        return self.status == "PASS"

    def assert_ok(self, *, require: Collection[str] = ()) -> None:
        """Require PASS overall and on every named part of this result's coverage.

        An unsupported name is a configuration error. A supported but unmeasured
        check fails the assertion. This also runs under python -O.
        """
        coverage = getattr(self, "coverage", {})
        missing = []
        for name in _requirements(require, coverage):
            if coverage[name] != "PASS":
                missing.append(f"{name}={coverage[name]}")
        if self.ok and not missing:
            return
        message = str(self)
        if missing:
            message = f"Required coverage did not pass ({', '.join(missing)})\n{message}"
        probe = getattr(self, "next_probe", "")
        if probe and probe not in message:
            message += f"\n  next: {probe}"
        raise AssertionError(message)

    def __str__(self) -> str:
        shown = [f for f in self.findings if f.status != "PASS"] or list(self.findings)
        status = self.status
        if len(shown) > SHOWN:
            # Keep the decisive error visible even after thousands of missing labels.
            shown.sort(key=lambda f: f.status != status)
        lines = [f"{status} [{self.boundary}]", *(f"  {f}" for f in shown[:SHOWN])]
        if len(shown) > SHOWN:
            lines.append(f"  ... {len(shown) - SHOWN} more")
        if self.note:
            lines.append(f"  note: {self.note}")
        return "\n".join(lines)


@dataclass(frozen=True)
class _CoverageReport(Report):
    probes: ClassVar[dict[str, str]]

    @property
    def coverage(self) -> dict[str, str]:
        return {name: self._check_status(name) for name in self.probes}

    @property
    def next_probe(self) -> str:
        status = self.status
        if status == "PASS":
            return ""
        return next((self.probes[f.check] for f in self.findings if f.status == status), "")

    def __str__(self) -> str:
        details = " ".join(f"{name}={status}" for name, status in self.coverage.items())
        text = f"{super().__str__()}\n  coverage: {details}"
        return f"{text}\n  next: {self.next_probe}" if self.next_probe else text
