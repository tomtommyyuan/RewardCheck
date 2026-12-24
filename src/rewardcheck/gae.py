"""Local GAE consistency check on a numeric rollout snapshot. Pure stdlib, no labels, no model.

Each coordinate is checked on its own against the stored neighbours:
    A[t] = r[t] + gamma * boot[t] * Vnext[t] - V[t] + gamma * lambda * carry[t] * A[t+1]
boot and carry are 0 where step t ends an episode. Vnext[t] is V[t+1] unless the caller stores
the value of the true next observation. After the final step Vnext is last_values and A is 0.
Use a float32 precision budget for large values and decline unsafe magnitudes.
"""

from __future__ import annotations

import math
from typing import Any

from .report import Finding, Report

ATOL = 1e-5
ROUNDOFF = 4 * 2.0**-23  # a few float32 ulps per unit of magnitude
_FLAGS = ("episode_starts", "last_dones", "dones", "terminated", "truncated", "mask")
_ENDINGS = "say how episodes end with exactly one of dones, terminated or episode_starts"
Grid = list[list[Any]]


def _unknown(reason: str) -> Report:
    return Report((Finding("UNKNOWN", "gae_input", reason=reason),), "GAE snapshot")


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _finite(x: Any) -> bool:
    try:
        return math.isfinite(x)
    except OverflowError:
        return False


def _cell_problem(x: Any, flag: bool) -> tuple[str, str]:
    """Return (status, reason) for an invalid cell, or ("", "") when it is usable."""
    if flag and isinstance(x, bool):
        return "", ""
    if not _is_num(x):
        return "UNKNOWN", "is not a number"
    if not _finite(x):
        return "FAIL", "is not finite"
    if flag and x not in (0, 1):
        return "UNKNOWN", "is not a bool or exact 0/1"
    return "", ""


def _rates(gamma: Any, gae_lambda: Any) -> Report | None:
    for name, x in (("gamma", gamma), ("gae_lambda", gae_lambda)):
        if not _is_num(x):
            return _unknown(f"{name} is missing or not a number")
        if not _finite(x):
            return Report(
                (Finding("FAIL", "finite", reason=f"{name} is not finite"),), "GAE snapshot"
            )
        if not 0.0 <= x <= 1.0:
            return _unknown(f"{name} is outside [0, 1]")
    return None


def _judge(
    steps: int,
    envs: int,
    rewards: Grid,
    values: Grid,
    advantages: Grid,
    nextv: Grid,
    boot: Grid,
    carry: Grid,
    gamma: float,
    lam: float,
    masked: Grid | None = None,
    cap: float = 1e-3,
    nexta: Grid | None = None,
    skip: Grid | None = None,
) -> list[Finding]:
    """Compare every stored advantage with the value implied by its stored neighbours."""
    findings: list[Finding] = []
    for env in range(envs):
        for t in range(steps):
            if skip is not None and skip[t][env]:
                continue
            position = f"env={env} t={t}"
            if masked is not None and masked[t][env]:
                # This target is defined to be zero, independent of reward and bootstrap.
                observed = float(advantages[t][env])
                if abs(observed) > ATOL:
                    reason = "truncation=zero requires zero advantage at the time limit"
                    findings.append(Finding("FAIL", "gae_local", position, 0.0, observed, reason))
                continue
            raw = nextv[t][env]
            if raw is None and boot[t][env] and gamma:
                reason = "value of the next observation is missing, pass next_values or last_values"
                findings.append(Finding("UNKNOWN", "gae_local", position, reason=reason))
                continue
            next_value = boot[t][env] * (0.0 if raw is None else float(raw))
            if nexta is not None:
                following = float(nexta[t][env])
            else:
                following = 0.0 if t == steps - 1 else float(advantages[t + 1][env])
            next_adv = carry[t][env] * following
            reward, value = float(rewards[t][env]), float(values[t][env])
            observed = float(advantages[t][env])
            terms = [1.0, reward, value, gamma * next_value, gamma * lam * next_adv, observed]
            tolerance = max(ATOL, ROUNDOFF * max(abs(x) for x in terms))
            if tolerance > cap:
                reason = "magnitude too large to judge at the absolute tolerance"
                findings.append(Finding("UNKNOWN", "gae_local", position, reason=reason))
                continue
            expected = reward + gamma * next_value - value + gamma * lam * next_adv
            if abs(observed - expected) > tolerance:
                reason = "check reward timing and episode boundaries"
                findings.append(Finding("FAIL", "gae_local", position, expected, observed, reason))
    return findings


def check_batch(
    *,
    rewards: Any,
    values: Any,
    advantages: Any,
    episode_starts: Any,
    last_dones: Any,
    last_values: Any,
    gamma: Any,
    gae_lambda: Any,
    n_steps: Any,
    n_envs: Any,
) -> Report:
    for name, n in (("n_steps", n_steps), ("n_envs", n_envs)):
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            return _unknown(f"{name} must be a positive integer")
    problem = _rates(gamma, gae_lambda)
    if problem is not None:
        return problem
    fields = {
        "rewards": rewards,
        "values": values,
        "advantages": advantages,
        "episode_starts": episode_starts,
        "last_dones": None if last_dones is None else [last_dones],
        "last_values": None if last_values is None else [last_values],
    }
    bad: list[Finding] = []
    for name, rows in fields.items():
        first, count = (n_steps, 1) if name.startswith("last_") else (0, n_steps)
        if rows is None:
            return _unknown(f"{name} is missing")
        shaped = isinstance(rows, (list, tuple)) and len(rows) == count
        if not shaped or any(not isinstance(r, (list, tuple)) or len(r) != n_envs for r in rows):
            return _unknown(f"{name} does not match n_steps={n_steps} n_envs={n_envs}")
        for t, row in enumerate(rows, first):
            for env, x in enumerate(row):
                status, why = _cell_problem(x, flag=name in _FLAGS)
                if status:
                    check = "finite" if status == "FAIL" else "gae_input"
                    bad.append(Finding(status, check, f"env={env} t={t}", reason=f"{name} {why}"))
    if bad:
        return Report(tuple(bad), "GAE snapshot")

    keep = [[1.0 - float(x) for x in row] for row in (*episode_starts[1:], last_dones)]
    nextv = [*values[1:], last_values]
    findings = _judge(
        n_steps, n_envs, rewards, values, advantages, nextv, keep, keep, gamma, gae_lambda
    )
    if not findings:
        reason = f"{n_steps * n_envs} coordinates match"
        findings.append(Finding("PASS", "gae_local", reason=reason))
    return Report(
        tuple(findings),
        f"SB3 rollout end, raw GAE, steps={n_steps}, envs={n_envs}, gamma={gamma:g}, lambda={gae_lambda:g}, float32 tol {ATOL:g} to 0.001",
    )


def _plain(x: Any) -> Any:
    """Tensors, arrays and their scalars become plain nested lists and numbers."""
    if hasattr(x, "tolist"):
        return x.tolist()
    return [_plain(item) for item in x] if isinstance(x, (list, tuple)) else x


def _coarse(name: str, x: Any) -> str:
    """A list of tensor scalars still carries the storage precision of its elements."""
    if isinstance(x, (list, tuple)):
        for item in x:
            if problem := _coarse(name, item):
                return problem
    elif hasattr(x, "dtype"):
        kind = str(x.dtype).rsplit(".", 1)[-1]
        if "float16" in kind:
            return f"{name} are {kind}, too coarse to judge: copy them before the cast to half precision"
    return ""


def _shape(x: Any) -> tuple[int, ...] | None:
    """Shape of a rectangular nested sequence. None when it is ragged."""
    if not isinstance(x, (list, tuple)):
        return ()
    shapes = {_shape(item) for item in x}
    if None in shapes or len(shapes) > 1:
        return None
    inner = shapes.pop() if shapes else ()
    assert inner is not None
    return (len(x), *inner)


def _cells(x: Any) -> list[Any]:
    if not isinstance(x, (list, tuple)):
        return [x]
    return [cell for item in x for cell in _cells(item)]


def _trim(shape: tuple[int, ...]) -> tuple[int, ...]:
    while len(shape) > 2 and shape[-1] == 1:
        shape = shape[:-1]
    return shape


def _grid(x: Any, steps: int, envs: int, time_major: bool) -> Grid | None:
    """[time][env] view of (T, N), (T, N, 1) or, for a single environment, (T,)."""
    shape = _shape(x)
    if shape is None:
        return None
    shape, flat = _trim(shape), _cells(x)
    if shape == (steps,) and envs == 1:
        return [[cell] for cell in flat]
    if shape != ((steps, envs) if time_major else (envs, steps)):
        return None
    if time_major:
        return [flat[t * envs : (t + 1) * envs] for t in range(steps)]
    return [[flat[env * steps + t] for env in range(envs)] for t in range(steps)]


def _standardized(flat: list[float]) -> bool:
    mean = math.fsum(flat) / len(flat)
    spread = math.sqrt(math.fsum((x - mean) ** 2 for x in flat) / max(len(flat) - 1, 1))
    return abs(mean) < 1e-3 and abs(spread - 1.0) < 1e-2


def check_arrays(
    *,
    rewards: Any,
    values: Any,
    gamma: Any,
    gae_lambda: Any,
    advantages: Any = None,
    returns: Any = None,
    dones: Any = None,
    terminated: Any = None,
    truncated: Any = None,
    episode_starts: Any = None,
    last_dones: Any = None,
    last_values: Any = None,
    next_values: Any = None,
    mask: Any = None,
    truncation: str = "cut",
    time_major: bool = True,
    source: str = "arrays",
) -> Report:
    """Check advantages or returns stored by any training loop against the GAE relation.

    Grids are [time][env] lists, arrays or tensors ([env][time] with time_major=False). A
    trailing axis of size 1 is ignored. Pass raw advantages, or returns when the stored
    advantages are already standardized. Say how episodes end with exactly one of dones (step
    t ended an episode), terminated with optional truncated, or episode_starts with last_dones
    (step t began an episode, the SB3 and CleanRL layout).

    truncation: "cut" treats a time limit like a terminal step (no bootstrap, or one already
    folded into the reward), "bootstrap" adds gamma * next_values there, "zero" expects a
    zero advantage on truncated steps (Brax).

    mask marks the steps that count, for token-level GAE that skips padding and observation
    tokens: a masked step is not checked and the next step is the next unmasked one.
    """
    gamma, gae_lambda = _plain(gamma), _plain(gae_lambda)
    problem = _rates(gamma, gae_lambda)
    if problem is not None:
        return problem
    given = {
        "rewards": rewards,
        "values": values,
        "advantages": advantages,
        "returns": returns,
        "dones": dones,
        "terminated": terminated,
        "truncated": truncated,
        "episode_starts": episode_starts,
        "next_values": next_values,
        "mask": mask,
    }
    coarse = _coarse("advantages", advantages) or _coarse("returns", returns)
    if coarse:
        return _unknown(coarse)
    raw = {name: _plain(value) for name, value in given.items() if value is not None}
    for name in ("rewards", "values"):
        if name not in raw:
            return _unknown(f"{name} is missing")
    if ("advantages" in raw) == ("returns" in raw):
        return _unknown("pass exactly one of advantages or returns")
    families = ("dones" in raw, "terminated" in raw, "episode_starts" in raw)
    if sum(families) != 1 or ("truncated" in raw and "terminated" not in raw):
        return _unknown(_ENDINGS)
    if "mask" in raw and "episode_starts" in raw:
        return _unknown("a mask needs dones or terminated, not episode_starts")
    if not isinstance(truncation, str) or truncation not in ("cut", "bootstrap", "zero"):
        return _unknown("truncation must be cut, bootstrap or zero")
    if not isinstance(time_major, bool):
        return _unknown("time_major must be True or False")
    if truncation != "cut" and "truncated" not in raw:
        return _unknown(f"truncation={truncation} needs terminated and truncated")
    shape = _shape(raw["rewards"])
    dims = _trim(shape) if shape is not None else ()
    if len(dims) == 1:
        dims = (dims[0], 1)
    elif not time_major:
        dims = dims[::-1]
    if len(dims) != 2 or 0 in dims:
        return _unknown("rewards must be a [time][env] grid")
    steps, envs = dims

    grids: dict[str, Grid] = {}
    for name, value in raw.items():
        grid = _grid(value, steps, envs, time_major)
        if grid is None:
            return _unknown(f"{name} does not match steps={steps} envs={envs}")
        grids[name] = grid
    for name, vector in (("last_values", last_values), ("last_dones", last_dones)):
        if vector is None:
            continue
        flat = _cells(_plain(vector))
        if len(flat) != envs:
            return _unknown(f"{name} does not match envs={envs}")
        grids[name] = [flat]
    if ("episode_starts" in grids) != ("last_dones" in grids):
        return _unknown("episode_starts and last_dones go together")
    keep = grids.get("mask")
    bad: list[Finding] = []
    for name, grid in grids.items():
        for t, row in enumerate(grid, steps if name.startswith("last_") else 0):
            for env, x in enumerate(row):
                if keep is not None and name != "mask" and t < steps and not keep[t][env]:
                    row[env] = 0.0  # discard padding in the local copy before arithmetic
                    continue
                status, why = _cell_problem(x, flag=name in _FLAGS)
                if status:
                    check = "finite" if status == "FAIL" else "gae_input"
                    bad.append(Finding(status, check, f"env={env} t={t}", reason=f"{name} {why}"))
    if bad:
        return Report(tuple(bad), "GAE snapshot")

    # ended[t]: step t closed an episode for good. cut[t]: it only hit a time limit.
    zeros = [[0.0] * envs for _ in range(steps)]
    cut = grids.get("truncated", zeros)
    if "episode_starts" in grids:
        ended = [*grids["episode_starts"][1:], grids["last_dones"][0]]
    else:
        ended = grids["dones"] if "dones" in grids else grids["terminated"]
    stop = [
        [float(bool(a) or bool(b)) for a, b in zip(x, y, strict=True)]
        for x, y in zip(ended, cut, strict=True)
    ]
    carry = [[1.0 - s for s in row] for row in stop]
    boot = carry if truncation == "cut" else [[1.0 - float(x) for x in row] for row in ended]
    vals = grids["values"]
    final = grids["last_values"][0] if "last_values" in grids else [None] * envs
    adv = grids.get("advantages") or [
        [float(g) - float(v) for g, v in zip(x, y, strict=True)]
        for x, y in zip(grids["returns"], vals, strict=True)
    ]
    nextv: Grid = grids.get("next_values") or [*vals[1:], final]
    nexta: Grid | None = None
    if keep is not None:
        # The step after t is the next step that counts, not the next column.
        nexta = [[0.0] * envs for _ in range(steps)]
        nextv = [list(row) for row in nextv]
        for env in range(envs):
            later = None
            for t in reversed(range(steps)):
                if not keep[t][env]:
                    continue
                if "next_values" not in grids:
                    nextv[t][env] = final[env] if later is None else vals[later][env]
                nexta[t][env] = 0.0 if later is None else float(adv[later][env])
                later = t
    if truncation == "bootstrap" and "next_values" not in grids:
        # The stored neighbour of a truncated step already belongs to the next episode.
        nextv = [
            [None if c else v for v, c in zip(x, y, strict=True)]
            for x, y in zip(nextv, cut, strict=True)
        ]
    skip = None if keep is None else [[not m for m in row] for row in keep]
    masked = cut if truncation == "zero" else None
    counted = [
        0.0 if masked is not None and masked[t][env] else abs(float(x))
        for t, row in enumerate(grids["rewards"])
        for env, x in enumerate(row)
        if keep is None or keep[t][env]
    ]
    if not counted:
        return _unknown("the mask leaves no step to check")
    # Decline where float32 cannot resolve 0.1% of the largest reward in the batch.
    cap = 1e-3 * max([1.0, *counted])
    args = (steps, envs, grids["rewards"], vals, adv)
    findings = _judge(*args, nextv, boot, carry, gamma, gae_lambda, masked, cap, nexta, skip)

    note = ""
    fails = sum(f.status == "FAIL" for f in findings)
    flat = [
        float(x)
        for t, row in enumerate(adv)
        for env, x in enumerate(row)
        if keep is None or keep[t][env]
    ]
    if fails and "advantages" in grids and _standardized(flat):
        note = "advantages look standardized (mean 0, std 1): pass the raw advantages or returns"
    elif fails and truncation == "cut" and "terminated" not in grids and keep is None:
        # Would the same numbers be consistent under the other done layout?
        if "dones" in grids:
            other = [*grids["dones"][1:], [0.0] * envs]
            there: Grid = [*vals[1:], [None] * envs]
            hint = "dones are read as episode starts: pass episode_starts and last_dones"
        else:
            other, there = grids["episode_starts"], nextv
            hint = "episode_starts are read as dones: pass dones"
        keep = [[1.0 - float(x) for x in row] for row in other]
        if any(1.0 in row for row in stop) and not any(
            f.status == "FAIL"
            for f in _judge(*args, there, keep, keep, gamma, gae_lambda, None, cap)
        ):
            note = f"consistent when {hint}, otherwise the done mask is off by one step"
    if not findings:
        reason = f"{len(counted)} coordinates match"
        findings.append(Finding("PASS", "gae_local", reason=reason))
    kind = "raw GAE from returns - values" if "returns" in grids else "raw GAE"
    boundary = (
        f"{source}, {kind}, steps={steps}, envs={envs}, gamma={gamma:g}, lambda={gae_lambda:g}"
        f", truncation={truncation}, float32 tol {ATOL:g} to {cap:g}"
    )
    return Report(tuple(findings), boundary, note)
