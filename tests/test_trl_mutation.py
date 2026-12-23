"""Upstream mutations of the real TRL batch must be localized by check_grpo."""

from collections.abc import Callable
from typing import Any

import pytest

pytestmark = pytest.mark.trl

GROUPS = {"Quartz riddle:": ["amber owl", "brisk fox"], "Velvet riddle:": ["calm yak", "dusty elk"]}
RAW = {(p, c): float(i) for i, (p, c) in enumerate((p, c) for p, cs in GROUPS.items() for c in cs)}
KEYS = list(RAW)  # a, b, c, d in original mapping order
B, C = "group=0 answer=1", "group=1 answer=0"
Mutate = Callable[[dict[str, Any], list[int]], dict[str, Any]]


def _texts(tok: Any, ids: Any, mask: Any) -> list[str]:
    return [
        tok.decode(row[m.bool()], skip_special_tokens=True)
        for row, m in zip(ids, mask, strict=True)
    ]


def _grader(calls: list[dict[tuple[str, str], float]]) -> Callable[..., list[float]]:
    def grader(prompts: list[str], completions: list[str], **_: Any) -> list[float]:
        scores = [RAW[key] for key in zip(prompts, completions, strict=True)]
        calls.append(dict(zip(zip(prompts, completions, strict=True), scores, strict=True)))
        return scores

    return grader


def _inject(monkeypatch: pytest.MonkeyPatch, mutate: Mutate) -> list[list[float]]:
    """Wrap the real GRPOTrainer._prepare_inputs return; rows are located by decoded content."""
    import trl

    original = trl.GRPOTrainer._prepare_inputs
    seen: list[list[float]] = []

    def wrapped(self: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        out = dict(original(self, *args, **kwargs))
        tok = self.processing_class
        prompts = _texts(tok, out["prompt_ids"], out["prompt_mask"])
        completions = _texts(tok, out["completion_ids"], out["completion_mask"])
        decoded = list(zip(prompts, completions, strict=True))
        assert sorted(decoded) == sorted(KEYS)
        out = mutate(out, [decoded.index(key) for key in KEYS])
        seen.append(sorted(out["advantages"].tolist()))
        return out

    monkeypatch.setattr(trl.GRPOTrainer, "_prepare_inputs", wrapped)
    return seen


def _swap(first: int, second: int) -> Mutate:
    def mutate(out: dict[str, Any], rows: list[int]) -> dict[str, Any]:
        i, j = rows[first], rows[second]
        advantages = out["advantages"].clone()
        advantages[[i, j]] = advantages[[j, i]]
        return {**out, "advantages": advantages}

    return mutate


def _reverse_rows(out: dict[str, Any], rows: list[int]) -> dict[str, Any]:
    import torch

    n = len(rows)
    perm = torch.arange(n).flip(0)
    whole = {
        k: isinstance(v, torch.Tensor) and v.ndim > 0 and v.shape[0] == n for k, v in out.items()
    }
    return {k: v[perm.to(v.device)] if whole[k] else v for k, v in out.items()}


def _run(calls: list[dict[tuple[str, str], float]]) -> Any:
    from rewardcheck.trl import check_grpo

    return check_grpo(GROUPS, reward=_grader(calls), scale_rewards="none")


def _problems(report: Any) -> set[tuple[str, str, str]]:
    return {(f.status, f.check, f.position) for f in report.findings if f.status != "PASS"}


def test_cross_group_swap_flags_only_b_and_c(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[tuple[str, str], float]] = []
    seen = _inject(monkeypatch, _swap(1, 2))
    report = _run(calls)
    assert seen == [[-0.5, -0.5, 0.5, 0.5]]  # same multiset reached the loss entrance
    assert calls and all(call == RAW for call in calls)  # raw callback scores untouched
    assert not report.ok
    assert _problems(report) == {("FAIL", "advantage", B), ("FAIL", "advantage", C)}
    by_position = {f.position: f for f in report.findings if f.status == "FAIL"}
    assert (by_position[B].expected, by_position[B].observed) == (0.5, -0.5)
    assert (by_position[C].expected, by_position[C].observed) == (-0.5, 0.5)
    assert not any(text in str(report) for key in KEYS for text in key)

    monkeypatch.undo()  # repair: the same inputs are clean again
    repaired = _run(calls)
    assert repaired.ok, repaired
    assert not _problems(repaired)
    assert all(call == RAW for call in calls)


def test_whole_row_reorder_keeps_identity_and_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[tuple[str, str], float]] = []
    seen = _inject(monkeypatch, _reverse_rows)
    report = _run(calls)
    assert seen == [[-0.5, -0.5, 0.5, 0.5]]
    assert report.ok, report
    assert not _problems(report)


def test_swap_of_equal_advantages_is_not_flagged(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[tuple[str, str], float]] = []
    seen = _inject(monkeypatch, _swap(1, 3))  # b and d both expect +0.5: no observable change
    report = _run(calls)
    assert seen == [[-0.5, -0.5, 0.5, 0.5]]
    assert report.ok, report
    assert not _problems(report)
