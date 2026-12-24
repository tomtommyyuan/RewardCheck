"""Replay fixed text through TRL. Capture scores and loss inputs independently."""

import inspect
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from copy import deepcopy
from functools import partial
from importlib.metadata import PackageNotFoundError
from numbers import Real
from typing import Any

from ._runner import Unsupported, release, run
from ._text import LIMIT, canon, decode_batch
from .grpo import Capture, Groups, Key, Rows, assess
from .report import Finding, Report, debugging

Reward = Callable[..., Any]
# Names the trainer itself hands to reward functions. A dataset column cannot reuse them.
RESERVED = ("prompt", "completion", "completion_ids", "trainer_state", "log_extra", "log_metric")
_DEBUG = "set REWARDCHECK_DEBUG=1 to see it"


class Refused(ValueError):
    """A problem with the supplied rewards whose description is safe to print."""


def _answer(completion: Any) -> str:
    """The generated text: a string, or the one assistant message of a chat completion."""
    if isinstance(completion, str):
        return completion
    if len(completion) != 1 or completion[0].get("role") != "assistant":
        raise Unsupported
    return str(completion[0]["content"])


def _keys(prompts: Any, completions: Any) -> list[Key]:
    return [(canon(p), _answer(c)) for p, c in zip(prompts, completions, strict=True)]


def _is_async(fn: Any) -> bool:
    while isinstance(fn, partial):
        fn = fn.func
    return inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(fn.__call__)


def _record(fn: Reward, rows: Rows, expected: set[Key], name: str) -> Reward:
    def begin(prompts: Any, completions: Any, kwargs: dict[str, Any]) -> tuple[list[Key], Any]:
        if rows:
            raise RuntimeError("repeated score call")
        keys = _keys(prompts, completions)
        if len(keys) != len(expected) or set(keys) != expected:
            raise Unsupported
        return keys, deepcopy(kwargs.get("completion_ids"))

    def finish(values: Any, keys: list[Key], ids: Any, now: list[Key], after: Any) -> list[Any]:
        if inspect.isawaitable(values):
            if inspect.iscoroutine(values):
                values.close()
            raise Refused(f"{name} returned an awaitable, declare the function with async def")
        if isinstance(values, (Mapping, AbstractSet, str, bytes)):
            raise Refused(f"{name} must return one score per completion, in order")
        # Arrays, tensors and their scalars count like the plain numbers the trainer makes of them.
        values = values.tolist() if hasattr(values, "tolist") else list(values)
        if not isinstance(values, list):
            raise Refused(f"{name} must return one score per completion, in order")
        if len(values) != len(keys):
            raise Refused(f"{name} returned {len(values)} scores for {len(keys)} completions")
        for key, x in zip(keys, values, strict=True):
            x = x.tolist() if hasattr(x, "tolist") else x
            if x is not None and (
                isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x)
            ):
                kind = type(x).__name__ if not isinstance(x, Real) or isinstance(x, bool) else x
                raise Refused(f"{name} must return finite numbers or None, got {kind}")
            rows.append((key, None if x is None else float(x)))
        if keys != now or ids != after:
            raise Unsupported
        return [x for _, x in rows]

    def score(prompts: Any, completions: Any, **kwargs: Any) -> list[Any]:
        keys, ids = begin(prompts, completions, kwargs)
        prompts, completions = list(prompts), list(completions)
        values = fn(prompts=prompts, completions=completions, **kwargs)
        return finish(values, keys, ids, _keys(prompts, completions), kwargs.get("completion_ids"))

    async def score_async(prompts: Any, completions: Any, **kwargs: Any) -> list[Any]:
        keys, ids = begin(prompts, completions, kwargs)
        prompts, completions = list(prompts), list(completions)
        values = await fn(prompts=prompts, completions=completions, **kwargs)
        return finish(values, keys, ids, _keys(prompts, completions), kwargs.get("completion_ids"))

    chosen: Reward = score_async if _is_async(fn) else score
    chosen.__name__ = name
    return chosen


def _listed(reward: Any) -> list[Reward]:
    return list(reward) if isinstance(reward, (list, tuple)) else [reward]


def _combine(parts: list[Rows], weights: list[float]) -> tuple[Rows, float]:
    """The weighted sum the trainer forms per row. A row no function scored stays None."""
    if len(parts) == 1 and weights == [1.0]:
        return parts[0], 0.0
    combined: Rows = []
    magnitude = 0.0
    for scored in zip(*parts, strict=True):
        key = scored[0][0]
        if any(other != key for other, _ in scored):
            raise RuntimeError("score columns disagree on row order")
        terms = [w * x for w, (_, x) in zip(weights, scored, strict=True) if x is not None]
        magnitude = max([magnitude, *map(abs, terms)])
        combined.append((key, math.fsum(terms) if terms else None))
    return combined, magnitude


def _capture(
    groups: Groups,
    reward: Reward | Sequence[Reward],
    scale: str,
    monitor: Reward | None = None,
    *,
    weights: Sequence[float] | None = None,
    prompts: dict[str, Any] | None = None,
    columns: dict[str, list[Any]] | None = None,
) -> Capture:
    expected = {(p, a) for p, answers in groups.items() for a in answers}
    rewards = _listed(reward)
    share = [1.0] * len(rewards) if weights is None else [float(w) for w in weights]
    parts: list[Rows] = [[] for _ in rewards]
    names = ["primary"] if len(rewards) == 1 else [f"primary_{i}" for i in range(len(rewards))]
    graders = [
        _record(fn, rows, expected, name)
        for fn, rows, name in zip(rewards, parts, names, strict=True)
    ]
    metric: Rows | None = None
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
        every = [*share, *([0.0] if monitor is not None else [])]
        initial = run(
            groups, graders, scale, receive, prompts=prompts, columns=columns, weights=every
        )
    if not observed or not all(parts) or metric == []:
        raise RuntimeError("incomplete capture")
    primary, magnitude = _combine(parts, share)
    return Capture(primary, metric, observed, initial, magnitude, len(parts))


def _validate(groups: Groups, scale: str) -> str:
    if scale not in ("none", "group", "batch"):
        return "unsupported scaling, choose none, group or batch"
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
        if any("<pad>" in t or "<eos>" in t or len(t.encode()) > LIMIT for t in (prompt, *rows)):
            return f"text contains a reserved token or exceeds {LIMIT} UTF-8 bytes"
    return ""


def _options(
    pairs: list[tuple[Any, Any]],
    groups: Groups,
    reward: Any,
    weights: Sequence[float] | None,
    columns: Mapping[str, Sequence[Any]] | None,
) -> str:
    """Problems with the inputs added after the first release, or an empty string."""
    chat = [not isinstance(prompt, str) for prompt, _ in pairs]
    if len(groups) != len(pairs) or (any(chat) and not all(chat)):
        return "prompts must be distinct and either all text or all chat messages"
    count = len(_listed(reward))
    usable = weights is None or (
        len(weights) == count
        and all(
            isinstance(w, Real) and not isinstance(w, bool) and math.isfinite(w) for w in weights
        )
    )
    if count < 1 or not usable:
        return "reward_weights needs one finite number per reward function"
    for name, values in (columns or {}).items():
        if name in RESERVED or not isinstance(values, (list, tuple)) or len(values) != len(pairs):
            return "columns need an unreserved name and one value per prompt"
    return ""


def check_grpo(
    examples: Any,
    *,
    reward: Reward | Sequence[Reward],
    scale_rewards: str,
    monitor_only: Reward | None = None,
    prefer: tuple[Any, int, int] | None = None,
    reward_weights: Sequence[float] | None = None,
    columns: Mapping[str, Sequence[Any]] | None = None,
) -> Report:
    """Check fixed prompt/answer groups against the first real TRL loss inputs.

    examples maps each prompt to its answers. Chat prompts are passed as (messages, answers)
    pairs and reach the reward functions the way the trainer delivers them. reward is one
    reward function or a list with reward_weights, sync or async. columns holds extra dataset
    columns, one value per prompt in order, for reward functions that read them.
    """
    try:
        named = isinstance(examples, Mapping)
        pairs = list(examples.items()) if named else [(p, a) for p, a in examples]
        groups = {canon(prompt): answers for prompt, answers in pairs}
        problem = _validate(groups, scale_rewards)
        problem = problem or _options(pairs, groups, reward, reward_weights, columns)
        if problem:
            return Report((Finding("UNKNOWN", "setup", reason=problem),), "TRL preflight")
        groups = {p: list(answers) for p, answers in groups.items()}
        label, tested = release()
        extra: dict[str, Any] = {
            "weights": reward_weights,
            "prompts": {canon(prompt): prompt for prompt, _ in pairs},
            "columns": {name: list(values) for name, values in (columns or {}).items()},
        }
        baseline = _capture(groups, reward, scale_rewards, **extra)
        monitored = None
        if monitor_only is not None:
            monitored = _capture(groups, reward, scale_rewards, monitor_only, **extra)
        count = len(_listed(reward))
        shares = "primary weight 1"
        if count > 1 or reward_weights is not None:
            listed = [1.0] * count if reward_weights is None else [float(w) for w in reward_weights]
            shares = f"{count} reward functions weighted {listed}"
        report = assess(
            groups,
            baseline,
            scale_rewards=scale_rewards,
            monitored=monitored,
            prefer=None if prefer is None else (canon(prefer[0]), *prefer[1:]),
            source=label if tested else f"{label} (release outside the tested set)",
            weights=shares,
        )
        if tested or report.status != "FAIL":
            return report
        note = "this trainer release is outside the tested set, its advantage formula may differ"
        return Report(report.findings, report.boundary, report.note or note)
    except Unsupported:
        item = Finding(
            "UNKNOWN", "setup", reason="verify unmodified text and a single-process CPU trainer"
        )
    except (ImportError, PackageNotFoundError):
        if debugging():
            raise
        item = Finding("ERROR", "setup", reason="check the optional TRL dependencies")
    except Refused as error:
        item = Finding("ERROR", "capture", reason=str(error))
    except Exception as error:
        if debugging():
            raise
        reason = f"{type(error).__name__} in the groups, a reward function or the trainer, {_DEBUG}"
        item = Finding("ERROR", "capture", reason=reason)
    return Report((item,), "TRL preflight")
