"""Check optimizer registration by parameter object identity on a single process."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from math import prod
from typing import Any, ClassVar

from ._arrays import _cell_problem, _cells, _plain, _shape, _shared
from .report import Finding, _CoverageReport, debugging

_OWNERSHIP = "ownership"
_DUPLICATE = "duplicate_registration"
_MISSING = "missing_registration"
_FROZEN = "frozen_registration"
_STEPS = "update_counts"
_VALUES = "frozen_values"
_STATIC = (_OWNERSHIP, _DUPLICATE, _MISSING, _FROZEN)
_Step = tuple[str, str]


class Result(_CoverageReport):
    probes: ClassVar[dict[str, str]] = {
        _OWNERSHIP: "Compare model aliases and actual parameter groups with the declared owners.",
        _DUPLICATE: "Register each parameter identity once per optimizer.",
        _MISSING: "Account for each trainable identity and capture its declared optimizer group.",
        _FROZEN: "Keep frozen parameters out of optimizer parameter groups.",
        _STEPS: "Record parameter-level step deltas and compare with the independent update schedule.",
        _VALUES: "Copy frozen values before and after the update on an isolated model.",
    }


def check_parameters(
    *,
    model: Any,
    optimizers: Mapping[str, Any],
    expected_groups: Mapping[str, Sequence[Collection[str]]],
    frozen: Collection[str] = (),
    expected_steps: Mapping[_Step, int] | None = None,
    observed_steps: Mapping[_Step, int] | None = None,
    before: Mapping[str, Any] | None = None,
    after: Mapping[str, Any] | None = None,
) -> Result:
    """Compare PyTorch-style named parameters and optimizer param_groups without stepping.

    `expected_groups[optimizer][group_index]` lists model parameter names. Any alias
    identifies the same object. Declare a parameter in each optimizer that may own it,
    including for alternating updates. Give each optimizer object one name and
    register a parameter at most once in that optimizer.
    `frozen` names supplement parameters with requires_grad=False.

    For update_counts, independently record planned and observed step deltas for
    every (optimizer, parameter) pair, including zeros for skips and grad=None.
    Clone frozen parameters before updating to check them against the final values.
    """
    boundary = "optimizer parameter registration"
    checks = list(_STATIC)
    if expected_steps is not None or observed_steps is not None:
        checks.append(_STEPS)
    if before is not None or after is not None:
        checks.append(_VALUES)
    try:
        registry = _Registry(model, frozen)
        findings = list(registry.registrations(optimizers))
    except Exception:
        if debugging():
            raise
        reason = "could not read model parameters or optimizer groups"
        return Result(tuple(Finding("ERROR", c, reason=reason) for c in checks), boundary)

    for name in frozen:
        if name not in registry.named:
            findings.append(Finding("UNKNOWN", _FROZEN, name, reason="frozen name is absent"))
    findings.extend(registry.declarations(expected_groups))
    reported = {f.check for f in findings}
    for check in _STATIC:
        if check not in reported:
            if registry.parameters or registry.has_slots:
                findings.append(Finding("PASS", check))
            else:
                findings.append(Finding("UNKNOWN", check, reason="no parameters to check"))
    if _STEPS in checks:
        findings.extend(registry.steps(expected_steps, observed_steps, optimizers))
    if _VALUES in checks:
        findings.extend(registry.values(before or {}, after or {}))
    return Result(tuple(findings), boundary)


_Slot = tuple[str, int, int]
_Owner = tuple[str, int]


def _opaque(param: Any) -> bool:
    return (
        getattr(param, "_is_flat_param", False) is True
        or (hasattr(param, "placements") and hasattr(param, "device_mesh"))
        or hasattr(param, "ds_id")
        or callable(getattr(param, "local_shards", None))
    )


class _Registry:
    """Canonical model identities and the optimizer slots captured for this call."""

    def __init__(self, model: Any, frozen: Collection[str]):
        self.named: dict[str, Any] = dict(model.named_parameters(remove_duplicate=False))
        self.parameters = {id(p): p for p in self.named.values()}
        self.aliases: dict[int, list[str]] = defaultdict(list)
        for name, param in self.named.items():
            self.aliases[id(param)].append(name)
        self.frozen = {k for k, p in self.parameters.items() if p.requires_grad is False}
        self.frozen.update(id(self.named[n]) for n in frozen if n in self.named)
        self.opaque = {k for k, p in self.parameters.items() if _opaque(p)}
        self.opaque_groups: set[tuple[str, int]] = set()
        self.actual: set[_Slot] = set()
        self.declared: set[_Slot] = set()
        self.ambiguous: set[str] = set()
        self.has_slots = False

    def label(self, key: int) -> str:
        return "parameter=" + "/".join(self.aliases[key])

    def registrations(self, optimizers: Mapping[str, Any]) -> Iterator[Finding]:
        if self.opaque:
            for check in _STATIC:
                yield Finding("UNKNOWN", check, reason="need original model parameter identities")
        owners: dict[int, str] = {}
        for name, opt in optimizers.items():
            owner = owners.setdefault(id(opt), name)
            if owner != name:
                self.ambiguous.update((owner, name))
                reason = f"same optimizer object as optimizer={owner}"
                yield Finding("FAIL", _OWNERSHIP, f"optimizer={name}", reason=reason)
            first: dict[int, str] = {}
            for i, group in enumerate(opt.param_groups):
                for j, param in enumerate(group["params"]):
                    self.has_slots = True
                    where = f"optimizer={name} group={i} slot={j}"
                    key = id(param)
                    if key in first:
                        reason = f"same object first appears at {first[key]}"
                        yield Finding("FAIL", _DUPLICATE, where, reason=reason)
                    else:
                        first[key] = where
                    if _opaque(param):
                        self.opaque_groups.add((name, i))
                        for check in (_OWNERSHIP, _MISSING, _FROZEN):
                            yield Finding(
                                "UNKNOWN", check, where, reason="original mapping unavailable"
                            )
                    elif key not in self.parameters:
                        status = "UNKNOWN" if self.opaque else "FAIL"
                        reason = (
                            "unmapped identity" if self.opaque else "parameter absent from model"
                        )
                        yield Finding(status, _OWNERSHIP, where, reason=reason)
                    else:
                        self.actual.add((name, i, key))
                        if key in self.frozen:
                            where += f" {self.label(key)}"
                            yield Finding(
                                "FAIL", _FROZEN, where, reason="frozen parameter is registered"
                            )

    def declarations(self, expected: Mapping[str, Sequence[Collection[str]]]) -> Iterator[Finding]:
        for opt, groups in expected.items():
            for i, names in enumerate(groups):
                if isinstance(names, (str, bytes)):
                    raise TypeError(
                        "each expected group must contain a collection of parameter names"
                    )
                for name in names:
                    where = f"optimizer={opt} group={i} parameter={name}"
                    if name not in self.named:
                        status = "UNKNOWN" if self.opaque else "FAIL"
                        yield Finding(status, _OWNERSHIP, where, reason="declared name is absent")
                        continue
                    key = id(self.named[name])
                    slot = opt, i, key
                    self.declared.add(slot)
                    opaque = (opt, i) in self.opaque_groups or key in self.opaque
                    if slot not in self.actual and not opaque:
                        yield Finding("FAIL", _MISSING, where, reason="missing from declared group")
        extra = self.actual - self.declared
        for opt, i, key in sorted(extra, key=lambda s: (*s[:2], self.aliases[s[2]][0])):
            where = f"optimizer={opt} group={i} {self.label(key)}"
            yield Finding("FAIL", _OWNERSHIP, where, reason="registered outside declared groups")

        declared = {k for _, _, k in self.declared}
        actual = {k for _, _, k in self.actual}
        for key in self.parameters:
            if key in self.frozen or key in declared or key in self.opaque:
                continue
            reason = "trainable parameter has no declared optimizer group"
            if key not in actual and not self.opaque_groups:
                reason += " and is absent from all optimizers"
            yield Finding("FAIL", _MISSING, self.label(key), reason=reason)

    def steps(
        self,
        expected: Mapping[_Step, int] | None,
        observed: Mapping[_Step, int] | None,
        optimizers: Mapping[str, Any],
    ) -> list[Finding]:
        findings: list[Finding] = []

        def unknown(reason: str, where: str = "") -> None:
            findings.append(Finding("UNKNOWN", _STEPS, where, reason=reason))

        owners = {(opt, k) for opt, _, k in self.actual}
        unresolved = {opt for opt, _ in self.opaque_groups}
        if self.opaque or unresolved:
            unknown("need original parameter identities")
        if expected is observed:
            unknown("record counts independently")

        def index(counts: Mapping[_Step, int]) -> dict[_Owner, int]:
            output: dict[_Owner, int] = {}
            for identity, count in counts.items():
                if not isinstance(identity, tuple) or len(identity) != 2:
                    unknown("invalid step key")
                    continue
                opt, name = identity
                where = f"optimizer={opt} parameter={name}"
                valid_count = type(count) is int and count >= 0
                if opt not in optimizers or name not in self.named or not valid_count:
                    unknown("invalid count or identity", where)
                    continue
                key = id(self.named[name])
                pair = opt, key
                if pair in output and output[pair] != count:
                    unknown("conflicting alias counts", where)
                    output[pair] = -1
                else:
                    output[pair] = count
            return output

        wanted, seen = index(expected or {}), index(observed or {})
        required = owners | {(opt, k) for opt, _, k in self.declared}
        pairs = required | wanted.keys() | seen.keys()
        for pair in sorted(pairs, key=lambda p: (p[0], self.aliases[p[1]][0])):
            where = f"optimizer={pair[0]} {self.label(pair[1])}"
            a, b = wanted.get(pair, -1), seen.get(pair, -1)
            frozen = pair[1] in self.frozen
            nonowner = pair not in owners and pair[0] not in unresolved
            if max(a, b) > 0 and pair[1] not in self.opaque and (frozen or nonowner):
                reason = "frozen parameter" if frozen else "optimizer does not own parameter"
                if b > 0:
                    findings.append(Finding("FAIL", _STEPS, where, 0, b, reason))
                else:
                    findings.append(
                        Finding("FAIL", _STEPS, where, reason=f"invalid schedule: {reason}")
                    )
            elif pair[0] in self.ambiguous:
                unknown("multiple names share this optimizer's step counter", where)
            elif a < 0 or b < 0:
                unknown("need expected and actual counts", where)
            else:
                findings.append(Finding("PASS" if a == b else "FAIL", _STEPS, where, a, b))
        return findings or [Finding("UNKNOWN", _STEPS, reason="no parameter-level step counts")]

    def values(self, before: Mapping[str, Any], after: Mapping[str, Any]) -> Iterator[Finding]:
        for name in dict.fromkeys((*before, *after)):
            if name not in self.named:
                yield Finding("UNKNOWN", _VALUES, name, reason="snapshot name is absent")
        if not self.frozen:
            yield Finding("UNKNOWN", _VALUES, reason="no frozen parameters to check")
        for key in sorted(self.frozen, key=lambda k: self.aliases[k][0]):
            where = self.label(key)
            try:
                names = self.aliases[key]
                old = [before[n] for n in names if n in before]
                new = [after[n] for n in names if n in after]
                if key in self.opaque or not old or not new:
                    yield Finding("UNKNOWN", _VALUES, where, reason="need both original snapshots")
                else:
                    yield _snapshots(self.parameters[key], old, new, where)
            except Exception:
                if debugging():
                    raise
                yield Finding("ERROR", _VALUES, where, reason="could not read frozen snapshots")


def _snapshots(param: Any, old: list[Any], new: list[Any], where: str) -> Finding:
    for x in (param, *old, *new):
        layout = str(getattr(x, "layout", "torch.strided"))
        if layout != "torch.strided" or getattr(x, "is_meta", False):
            return Finding("UNKNOWN", _VALUES, where, reason="need dense materialized snapshots")
    # A shallow state_dict() can follow in-place updates even if the final copy is independent.
    if _shared(old, param) or _shared(old, new):
        return Finding("UNKNOWN", _VALUES, where, reason="clone frozen values before updating")
    for copies in (old, new):
        for other in copies[1:]:
            if _compare(copies[0], other, param, where).status != "PASS":
                return Finding("UNKNOWN", _VALUES, where, reason="conflicting alias snapshots")
    return _compare(old[0], new[0], param, where)


def _blocks(x: Any, y: Any, shape: tuple[int, ...]) -> Iterator[tuple[Any, Any]]:
    """Slice along leading axes so even a strided view needs at most one small copy."""
    limit = 65536
    if prod(shape) <= limit:
        yield x, y
        return
    rows = limit // prod(shape[1:])
    if rows:
        for i in range(0, shape[0], rows):
            yield x[i : i + rows], y[i : i + rows]
    else:
        for i in range(shape[0]):
            yield from _blocks(x[i], y[i], shape[1:])


def _compare(a: Any, b: Any, param: Any, where: str) -> Finding:
    def values(x: Any) -> Any:
        # Object arrays may contain vectors that are absent from the outer shape.
        dtype = getattr(x, "dtype", None)
        if getattr(dtype, "hasobject", False) or getattr(dtype, "names", None):
            return _plain(x)
        return x if hasattr(x, "shape") else _plain(x)

    x, y = values(a), values(b)
    shape = tuple(x.shape) if hasattr(x, "shape") else _shape(x)
    other = tuple(y.shape) if hasattr(y, "shape") else _shape(y)
    if shape is None or 0 in shape or shape != other or shape != getattr(param, "shape", shape):
        return Finding("UNKNOWN", _VALUES, where, reason="snapshots must match parameter shape")
    index = 0
    invalid = False
    for left, right in _blocks(x, y, shape):
        # Reduce matching floating-point tensor blocks on their device. Read mismatches
        # in row-major order to report an exact index, including across block boundaries.
        if (
            hasattr(left, "is_floating_point")
            and left.is_floating_point()
            and left.dtype == getattr(right, "dtype", None)
            and left.device == right.device
            and left.equal(right)
            and left.isfinite().all()
        ):
            index += left.numel()
            continue
        xs, ys = _cells(_plain(left)), _cells(_plain(right))
        if len(xs) != len(ys):
            return Finding("UNKNOWN", _VALUES, where, reason="incomplete snapshot")
        for expected, observed in zip(xs, ys, strict=True):
            if _cell_problem(expected, False)[0] or _cell_problem(observed, False)[0]:
                invalid = True
            elif expected != observed:
                position = f"{where} flat_index={index}"
                return Finding(
                    "FAIL", _VALUES, position, expected, observed, "frozen value changed"
                )
            index += 1
    if invalid or index != prod(shape):
        return Finding("UNKNOWN", _VALUES, where, reason="need complete finite snapshots")
    return Finding("PASS", _VALUES, where)
