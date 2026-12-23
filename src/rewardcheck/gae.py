"""Local GAE consistency check on a numeric rollout snapshot. Pure stdlib, no labels, no model.

Each coordinate is checked on its own against the stored neighbours:
    A[t] = r[t] + gamma * keep * V[t+1] - V[t] + gamma * lambda * keep * A[t+1]
where keep = 1 - episode_starts[t+1]; at the last step keep = 1 - last_dones, V[t+1] is
last_values and A[t+1] is 0. Use a float32 precision budget for large values and decline unsafe magnitudes.
"""

from __future__ import annotations

import math
from typing import Any

from .report import Finding, Report

ATOL = 1e-5
ROUNDOFF = 4 * 2.0**-23  # a few float32 ulps per unit of magnitude
_FLAGS = ("episode_starts", "last_dones")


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
    for name, x in (("gamma", gamma), ("gae_lambda", gae_lambda)):
        if not _is_num(x):
            return _unknown(f"{name} is missing or not a number")
        if not _finite(x):
            return Report(
                (Finding("FAIL", "finite", reason=f"{name} is not finite"),), "GAE snapshot"
            )
        if not 0.0 <= x <= 1.0:
            return _unknown(f"{name} is outside [0, 1]")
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

    findings: list[Finding] = []
    for env in range(n_envs):
        for t in range(n_steps):
            last = t == n_steps - 1
            keep = 1.0 - float(last_dones[env] if last else episode_starts[t + 1][env])
            next_value = keep * float(last_values[env] if last else values[t + 1][env])
            next_adv = 0.0 if last else keep * float(advantages[t + 1][env])
            reward, value = float(rewards[t][env]), float(values[t][env])
            observed = float(advantages[t][env])
            position = f"env={env} t={t}"
            scale = max(
                abs(x)
                for x in (
                    1.0,
                    reward,
                    value,
                    gamma * next_value,
                    gamma * gae_lambda * next_adv,
                    observed,
                )
            )
            tolerance = max(ATOL, ROUNDOFF * scale)
            if tolerance > 1e-3:
                reason = "magnitude too large to judge at the absolute tolerance"
                findings.append(Finding("UNKNOWN", "gae_local", position, reason=reason))
                continue
            expected = reward + gamma * next_value - value + gamma * gae_lambda * next_adv
            if abs(observed - expected) > tolerance:
                reason = "check reward timing and episode boundaries"
                findings.append(Finding("FAIL", "gae_local", position, expected, observed, reason))
    if not findings:
        reason = f"{n_steps * n_envs} coordinates match"
        findings.append(Finding("PASS", "gae_local", reason=reason))
    return Report(
        tuple(findings),
        f"SB3 rollout end, raw GAE, steps={n_steps}, envs={n_envs}, gamma={gamma:g}, lambda={gae_lambda:g}, float32 tol {ATOL:g} to 0.001",
    )
