"""Check optimizer registration by parameter object identity on a single process."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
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
    including for alternating updates. A single optimizer may register it only once.
    `frozen` names supplement parameters with requires_grad=False.

    Optional step counts use (optimizer name, model parameter name) keys. Record actual
    parameter-level increments across one update, including zeros when a step is skipped
    or grad=None. Use independent before/after snapshots to verify frozen values.
    """
    boundary = "optimizer parameter registration"
    checks = list(_STATIC)
    if expected_steps is not None or observed_steps is not None:
        checks.append(_STEPS)
    if before is not None or after is not None:
        checks.append(_VALUES)
    findings: list[Finding] = []

    try:
        named = dict(model.named_parameters(remove_duplicate=False))
        groups = {
            name: [tuple(group["params"]) for group in opt.param_groups]
            for name, opt in optimizers.items()
        }
        parameters = {id(param): param for param in named.values()}
        aliases: dict[int, list[str]] = defaultdict(list)
        for name, param in named.items():
            aliases[id(param)].append(name)
        frozen_ids = {key for key, param in parameters.items() if param.requires_grad is False}
        frozen_ids.update(id(named[name]) for name in frozen if name in named)

        captures = _registrations(groups, parameters, aliases, frozen_ids, findings)
    except Exception:
        if debugging():
            raise
        return Result(
            tuple(
                Finding(
                    "ERROR", check, reason="could not read model parameters or optimizer groups"
                )
                for check in checks
            ),
            boundary,
        )

    for name in frozen:
        if name not in named:
            findings.append(
                Finding("UNKNOWN", _FROZEN, name, reason="frozen name is absent from model")
            )

    declared = _declarations(expected_groups, named, aliases, captures, findings)
    actual, opaque_groups, opaque_model = captures
    declared_ids = {key for _, _, key in declared}
    actual_ids = {key for _, _, key in actual}
    for key in parameters:
        if key in frozen_ids or key in declared_ids or key in opaque_model:
            continue
        findings.append(
            Finding(
                "FAIL",
                _MISSING,
                _label(aliases, key),
                reason="trainable parameter has no declared optimizer group",
            )
        )
        if key not in actual_ids and not opaque_groups:
            findings.append(
                Finding(
                    "FAIL",
                    _MISSING,
                    _label(aliases, key),
                    reason="trainable parameter is absent from all optimizers",
                )
            )

    if parameters or groups or expected_groups:
        reported = {finding.check for finding in findings}
        findings.extend(Finding("PASS", check) for check in _STATIC if check not in reported)
    else:
        findings.extend(
            Finding("UNKNOWN", check, reason="no parameters or groups to check")
            for check in _STATIC
        )
    if _STEPS in checks:
        findings.extend(
            _step_findings(expected_steps, observed_steps, named, frozen_ids, optimizers)
        )
    if _VALUES in checks:
        findings.extend(_value_findings(before, after, aliases, named, frozen_ids, opaque_model))
    return Result(tuple(findings), boundary)


_Slot = tuple[str, int, int]
_Captures = tuple[set[_Slot], set[tuple[str, int]], set[int]]


def _opaque(param: Any) -> bool:
    return (
        getattr(param, "_is_flat_param", False) is True
        or (hasattr(param, "placements") and hasattr(param, "device_mesh"))
        or hasattr(param, "ds_id")
        or callable(getattr(param, "local_shards", None))
    )


def _label(aliases: Mapping[int, Sequence[str]], key: int) -> str:
    return "parameter=" + "/".join(aliases[key])


def _registrations(
    groups: Mapping[str, Sequence[Sequence[Any]]],
    parameters: Mapping[int, Any],
    aliases: Mapping[int, Sequence[str]],
    frozen: set[int],
    findings: list[Finding],
) -> _Captures:
    actual: set[_Slot] = set()
    opaque_groups: set[tuple[str, int]] = set()
    opaque_model = {key for key, param in parameters.items() if _opaque(param)}
    if opaque_model:
        findings.extend(
            Finding(
                "UNKNOWN",
                check,
                reason="supply original parameter identities for flat or sharded tensors",
            )
            for check in _STATIC
        )

    for name, param_groups in groups.items():
        first: dict[int, str] = {}
        for i, params in enumerate(param_groups):
            for j, param in enumerate(params):
                where = f"optimizer={name} group={i} slot={j}"
                key = id(param)
                if key in first:
                    findings.append(
                        Finding(
                            "FAIL",
                            _DUPLICATE,
                            where,
                            reason=f"same object first appears at {first[key]}",
                        )
                    )
                else:
                    first[key] = where
                if _opaque(param):
                    opaque_groups.add((name, i))
                    findings.extend(
                        Finding("UNKNOWN", check, where, reason="original mapping unavailable")
                        for check in (_OWNERSHIP, _MISSING, _FROZEN)
                    )
                    continue
                if key not in parameters:
                    findings.append(
                        Finding(
                            "FAIL",
                            _OWNERSHIP,
                            where,
                            reason="parameter object is absent from the model",
                        )
                    )
                    continue
                where += f" {_label(aliases, key)}"
                actual.add((name, i, key))
                if key in frozen:
                    findings.append(
                        Finding("FAIL", _FROZEN, where, reason="frozen parameter is registered")
                    )
    return actual, opaque_groups, opaque_model


def _declarations(
    expected: Mapping[str, Sequence[Collection[str]]],
    named: Mapping[str, Any],
    aliases: Mapping[int, Sequence[str]],
    captures: _Captures,
    findings: list[Finding],
) -> set[_Slot]:
    actual, opaque_groups, opaque_model = captures
    declared: set[_Slot] = set()
    for opt, groups in expected.items():
        for i, names in enumerate(groups):
            if isinstance(names, (str, bytes)):
                raise TypeError("each expected group must contain a collection of parameter names")
            for name in names:
                where = f"optimizer={opt} group={i} parameter={name}"
                if name not in named:
                    status = "UNKNOWN" if opaque_model else "FAIL"
                    findings.append(
                        Finding(status, _OWNERSHIP, where, reason="declared name is absent")
                    )
                    continue
                key = id(named[name])
                declared.add((opt, i, key))
                if (
                    (opt, i, key) not in actual
                    and (opt, i) not in opaque_groups
                    and key not in opaque_model
                ):
                    findings.append(
                        Finding("FAIL", _MISSING, where, reason="missing from declared group")
                    )
    for opt, i, key in sorted(actual - declared, key=lambda slot: (*slot[:2], aliases[slot[2]][0])):
        findings.append(
            Finding(
                "FAIL",
                _OWNERSHIP,
                f"optimizer={opt} group={i} {_label(aliases, key)}",
                reason="parameter is registered outside its declared groups",
            )
        )
    return declared


def _step_findings(
    expected: Mapping[_Step, int] | None,
    observed: Mapping[_Step, int] | None,
    named: Mapping[str, Any],
    frozen: set[int],
    optimizers: Mapping[str, Any],
) -> list[Finding]:
    def index(counts: Mapping[_Step, int]) -> dict[tuple[str, int], int]:
        output: dict[tuple[str, int], int] = {}
        for (opt, name), count in counts.items():
            where = f"optimizer={opt} parameter={name}"
            if (
                opt not in optimizers
                or name not in named
                or _opaque(named[name])
                or type(count) is not int
                or count < 0
            ):
                findings.append(
                    Finding("UNKNOWN", _STEPS, where, reason="invalid step count or identity")
                )
                continue
            key = (opt, id(named[name]))
            if key in output and output[key] != count:
                findings.append(
                    Finding("UNKNOWN", _STEPS, where, reason="conflicting counts for aliases")
                )
                output[key] = -1
            else:
                output[key] = count
        return output

    findings: list[Finding] = []
    wanted, seen = index(expected or {}), index(observed or {})
    aliases = {id(param): name for name, param in named.items()}
    for opt, key in sorted(
        wanted.keys() | seen.keys(), key=lambda pair: (pair[0], aliases[pair[1]])
    ):
        where = f"optimizer={opt} parameter={aliases[key]}"
        a, b = wanted.get((opt, key), -1), seen.get((opt, key), -1)
        if b > 0 and key in frozen:
            findings.append(Finding("FAIL", _STEPS, where, 0, b, "frozen parameter stepped"))
        elif a < 0 or b < 0:
            findings.append(
                Finding("UNKNOWN", _STEPS, where, reason="need expected and actual counts")
            )
        else:
            findings.append(Finding("PASS" if a == b else "FAIL", _STEPS, where, a, b))
    return findings or [Finding("UNKNOWN", _STEPS, reason="no parameter-level step counts")]


def _value_findings(
    before: Mapping[str, Any] | None,
    after: Mapping[str, Any] | None,
    aliases: Mapping[int, Sequence[str]],
    named: Mapping[str, Any],
    frozen: set[int],
    opaque: set[int],
) -> list[Finding]:
    def index(values: Mapping[str, Any]) -> dict[int, Any]:
        output: dict[int, Any] = {}
        for name, value in values.items():
            if name not in named:
                findings.append(Finding("UNKNOWN", _VALUES, name, reason="snapshot name is absent"))
            elif (key := id(named[name])) in frozen:
                if key in output and _plain(output[key]) != _plain(value):
                    findings.append(
                        Finding("UNKNOWN", _VALUES, name, reason="conflicting alias snapshots")
                    )
                    output[key] = None
                else:
                    output[key] = value
        return output

    findings: list[Finding] = []
    old, new = index(before or {}), index(after or {})
    for key in sorted(frozen, key=lambda key: aliases[key][0]):
        where = _label(aliases, key)
        a, b = old.get(key), new.get(key)
        if key in opaque or a is None or b is None or _shared(a, b):
            findings.append(
                Finding("UNKNOWN", _VALUES, where, reason="need independent frozen snapshots")
            )
            continue
        x, y = _plain(a), _plain(b)
        shape = _shape(x)
        parameter_shape = getattr(named[aliases[key][0]], "shape", shape)
        if shape is None or shape != _shape(y) or shape != parameter_shape:
            findings.append(
                Finding("UNKNOWN", _VALUES, where, reason="snapshots must match parameter shape")
            )
            continue
        xs, ys = _cells(x), _cells(y)
        if not xs or any(_cell_problem(v, flag=False)[0] for v in (*xs, *ys)):
            findings.append(
                Finding("UNKNOWN", _VALUES, where, reason="snapshots must contain finite numbers")
            )
            continue
        for i, (expected, observed) in enumerate(zip(xs, ys, strict=True)):
            if expected != observed:
                findings.append(
                    Finding(
                        "FAIL",
                        _VALUES,
                        f"{where} flat_index={i}",
                        expected,
                        observed,
                        "frozen value changed",
                    )
                )
                break
        else:
            findings.append(Finding("PASS", _VALUES, where))
    return findings or [Finding("UNKNOWN", _VALUES, reason="no frozen parameters to check")]
