"""Replay fixed text through TRL. Capture scores and loss inputs independently."""

import inspect
import math
import warnings
from collections.abc import Callable, Iterable, Mapping
from collections.abc import Set as AbstractSet
from copy import deepcopy
from importlib.metadata import PackageNotFoundError
from numbers import Real
from typing import Any

from ._runner import Unsupported, run
from ._text import decode_batch
from .grpo import Capture, Groups, Key, Rows, assess
from .report import Finding, Report

Reward = Callable[..., Iterable[float | None]]


def _record(fn: Reward, rows: Rows, expected: set[Key], name: str) -> Reward:
    def score(prompts: list[str], completions: list[str], **kwargs: Any) -> list[float | None]:
        if rows:
            raise RuntimeError("repeated score call")
        keys = list(zip(prompts, completions, strict=True))
        if len(keys) != len(expected) or set(keys) != expected:
            raise Unsupported
        prompts, completions = list(prompts), list(completions)
        ids = deepcopy(kwargs.get("completion_ids"))
        values = fn(prompts=prompts, completions=completions, **kwargs)
        if inspect.iscoroutine(values):
            values.close()
            raise TypeError
        if isinstance(values, (Mapping, AbstractSet, str, bytes)):
            raise TypeError
        for key, x in zip(keys, values, strict=True):
            if x is not None and (
                isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x)
            ):
                raise ValueError("expected finite scores or None")
            rows.append((key, None if x is None else float(x)))
        if keys != list(zip(prompts, completions, strict=True)) or ids != kwargs.get(
            "completion_ids"
        ):
            raise Unsupported
        return [x for _, x in rows]

    score.__name__ = name
    return score


def _capture(groups: Groups, reward: Reward, scale: str, monitor: Reward | None = None) -> Capture:
    expected = {(p, a) for p, answers in groups.items() for a in answers}
    primary: Rows = []
    metric: Rows | None = None
    graders = [_record(reward, primary, expected, "primary")]
    if monitor is not None:
        metric = []
        graders.append(_record(monitor, metric, expected, "monitor"))
    observed: list[tuple[Key, float]] = []

    def receive(tok: Any, inputs: dict[str, Any]) -> None:
        if observed:
            raise RuntimeError("repeated loss entry")
        keys = decode_batch(tok, inputs)
        values = inputs["advantages"].detach().cpu().tolist()
        observed.extend(zip(keys, values, strict=True))

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r"You are using .rollout_func.*", category=UserWarning
        )
        initial = run(groups, graders, scale, receive)
    if not observed or not primary or metric == []:
        raise RuntimeError("incomplete capture")
    return Capture(primary, metric, observed, initial)


def _validate(groups: Groups, scale: str) -> str:
    if scale not in ("none", "group"):
        return "unsupported scaling, choose none or group"
    if not groups or not all(isinstance(rows, list) for rows in groups.values()):
        raise ValueError
    size = len(next(iter(groups.values())))
    if size < 2 or any(len(rows) != size for rows in groups.values()):
        raise ValueError
    for prompt, rows in groups.items():
        if not all(isinstance(t, str) for t in (prompt, *rows)):
            raise ValueError
        if not prompt:
            return "empty prompt"
        if len(set(rows)) != size:
            return "duplicate answer within one group, identity ambiguous"
        if any("<pad>" in t or "<eos>" in t or len(t.encode()) > 512 for t in (prompt, *rows)):
            return "text contains a reserved token or exceeds 512 UTF-8 bytes"
    return ""


def check_grpo(
    examples: Groups,
    *,
    reward: Reward,
    scale_rewards: str,
    monitor_only: Reward | None = None,
    prefer: tuple[str, int, int] | None = None,
) -> Report:
    """Check fixed prompt/answer groups against the first real TRL loss inputs."""
    try:
        problem = _validate(examples, scale_rewards)
        if problem:
            return Report((Finding("UNKNOWN", "setup", reason=problem),), "TRL preflight")
        groups = {p: list(answers) for p, answers in examples.items()}
        baseline = _capture(groups, reward, scale_rewards)
        monitored = None
        if monitor_only is not None:
            monitored = _capture(groups, reward, scale_rewards, monitor_only)
        return assess(
            groups, baseline, scale_rewards=scale_rewards, monitored=monitored, prefer=prefer
        )
    except Unsupported:
        item = Finding(
            "UNKNOWN",
            "setup",
            reason="verify unmodified text, pinned versions and single-process CPU",
        )
    except (ImportError, PackageNotFoundError):
        item = Finding("ERROR", "setup", reason="check the optional TRL dependencies")
    except Exception:  # noqa: BLE001 - never echo private trainer or callback errors
        item = Finding(
            "ERROR", "capture", reason="check groups, synchronous scores and trainer execution"
        )
    return Report((item,), "TRL preflight")
