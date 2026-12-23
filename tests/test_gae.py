from __future__ import annotations

import math
from typing import Any

import pytest

from rewardcheck import Finding, Report
from rewardcheck.gae import check_batch

N_STEPS, N_ENVS, GAMMA, LAM = 8, 2, 0.99, 0.95


def make_batch(
    done_at: tuple[tuple[int, int], ...] = (), last_done: bool = False
) -> dict[str, Any]:
    """Reference rollout whose advantages come from the usual backward GAE sweep."""
    rewards = [[0.1 * (t + 1) + 0.3 * env for env in range(N_ENVS)] for t in range(N_STEPS)]
    values = [[0.5 - 0.05 * t + 0.2 * env for env in range(N_ENVS)] for t in range(N_STEPS)]
    starts = [[(t, env) in done_at for env in range(N_ENVS)] for t in range(N_STEPS)]
    last_dones, last_values = [last_done] * N_ENVS, [0.7, -0.4]
    advantages = [[0.0] * N_ENVS for _ in range(N_STEPS)]
    for env in range(N_ENVS):
        gae = 0.0
        for t in reversed(range(N_STEPS)):
            if t == N_STEPS - 1:
                keep, next_value = 1.0 - last_dones[env], last_values[env]
            else:
                keep, next_value = 1.0 - starts[t + 1][env], values[t + 1][env]
            delta = rewards[t][env] + GAMMA * next_value * keep - values[t][env]
            gae = delta + GAMMA * LAM * keep * gae
            advantages[t][env] = gae
    return {
        "rewards": rewards,
        "values": values,
        "advantages": advantages,
        "episode_starts": starts,
        "last_dones": last_dones,
        "last_values": last_values,
        "gamma": GAMMA,
        "gae_lambda": LAM,
        "n_steps": N_STEPS,
        "n_envs": N_ENVS,
    }


def positions(report: Report, status: str) -> list[str]:
    return [f.position for f in report.findings if f.status == status]


def test_clean_batch_passes_with_a_pass_finding() -> None:
    report = check_batch(**make_batch())
    assert report.ok, report
    assert [f.status for f in report.findings] == ["PASS"]


def test_numeric_zero_one_flags_are_accepted() -> None:
    batch = make_batch(done_at=((4, 0),))
    batch["episode_starts"] = [[float(x) for x in row] for row in batch["episode_starts"]]
    batch["last_dones"] = [0, 0]
    assert check_batch(**batch).ok


def test_episode_start_truncates_history() -> None:
    batch = make_batch(done_at=((4, 0),))
    assert check_batch(**batch).ok
    batch["episode_starts"][4][0] = False
    assert positions(check_batch(**batch), "FAIL") == ["env=0 t=3"]


def test_final_done_has_no_bootstrap() -> None:
    batch = make_batch(last_done=True)
    batch["last_values"] = [15.0, -15.0]
    assert check_batch(**batch).ok
    bootstrapped = make_batch()
    bootstrapped["last_dones"] = [1, 1]
    assert positions(check_batch(**bootstrapped), "FAIL") == ["env=0 t=7", "env=1 t=7"]


def test_reward_changed_after_gae_is_one_violation() -> None:
    batch = make_batch()
    batch["rewards"][6][0] += 1.0
    report = check_batch(**batch)
    assert report.status == "FAIL" and not report.ok
    (finding,) = report.findings
    assert finding.position == "env=0 t=6"
    assert finding.expected - finding.observed == pytest.approx(1.0)
    assert "env=0 t=6" in str(report) and "SB3 rollout end" in str(report)


def test_each_violated_coordinate_is_reported_separately() -> None:
    batch = make_batch()
    batch["advantages"][6][0] += 0.5
    assert positions(check_batch(**batch), "FAIL") == ["env=0 t=5", "env=0 t=6"]


def test_difference_below_atol_passes() -> None:
    batch = make_batch()
    batch["advantages"][7][1] += 5e-6
    assert check_batch(**batch).ok


@pytest.mark.parametrize("name", ["rewards", "values", "advantages", "episode_starts"])
def test_missing_grid_is_unknown(name: str) -> None:
    report = check_batch(**{**make_batch(), name: None})
    assert report.status == "UNKNOWN" and not report.ok


@pytest.mark.parametrize("name", ["last_dones", "last_values", "gamma", "gae_lambda", "n_steps"])
def test_missing_flat_field_or_scalar_is_unknown(name: str) -> None:
    assert check_batch(**{**make_batch(), name: None}).status == "UNKNOWN"


def test_wrong_shape_is_unknown() -> None:
    short = make_batch()
    short["rewards"] = short["rewards"][:-1]
    assert check_batch(**short).status == "UNKNOWN"
    ragged = make_batch()
    ragged["values"][3] = [0.0]
    assert check_batch(**ragged).status == "UNKNOWN"
    flat = make_batch()
    flat["last_values"] = [0.7]
    assert check_batch(**flat).status == "UNKNOWN"


def test_invalid_flag_or_cell_type_is_unknown() -> None:
    half = make_batch()
    half["episode_starts"][2][1] = 0.5
    assert positions(check_batch(**half), "UNKNOWN") == ["env=1 t=2"]
    text = make_batch()
    text["rewards"][0][0] = "1.0"
    assert check_batch(**text).status == "UNKNOWN"


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_nonfinite_values_fail(bad: float) -> None:
    batch = make_batch()
    batch["values"][2][1] = bad
    batch["last_values"][0] = bad
    report = check_batch(**batch)
    assert report.status == "FAIL"
    assert positions(report, "FAIL") == ["env=1 t=2", "env=0 t=8"]


def test_nonfinite_scalar_fails_and_out_of_range_is_unknown() -> None:
    assert check_batch(**{**make_batch(), "gamma": math.nan}).status == "FAIL"
    assert check_batch(**{**make_batch(), "gae_lambda": math.inf}).status == "FAIL"
    assert check_batch(**{**make_batch(), "gamma": 1.5}).status == "UNKNOWN"


def test_unsafe_scale_is_declined_not_judged() -> None:
    batch = make_batch()
    batch["values"][3][1] = 1e6
    report = check_batch(**batch)
    assert report.status == "UNKNOWN"
    assert positions(report, "UNKNOWN") == ["env=1 t=2", "env=1 t=3"]
    assert positions(report, "FAIL") == []


def test_report_status_precedence_and_empty_report() -> None:
    assert Report(()).status == "UNKNOWN" and not Report(()).ok
    mixed = Report((Finding("PASS", "a"), Finding("UNKNOWN", "b"), Finding("FAIL", "c")))
    assert mixed.status == "FAIL"
    assert Report((Finding("PASS", "a"), Finding("ERROR", "b"))).status == "ERROR"
    assert str(Finding("FAIL", "gae_local", "env=0 t=6", 1.0, 2.0, "why")) == (
        "FAIL gae_local env=0 t=6 expected=1 observed=2 delta=+1 why"
    )


@pytest.mark.parametrize("lam", [0, 1e-5])
def test_future_reward_does_not_hide_a_small_local_error(lam):
    report = check_batch(
        rewards=[[1.0005], [2000.0]],
        values=[[0.0], [0.0]],
        advantages=[[1.0 + lam * 2000], [2000.0]],
        episode_starts=[[1], [0]],
        last_dones=[1],
        last_values=[0.0],
        gamma=1.0,
        gae_lambda=lam,
        n_steps=2,
        n_envs=1,
    )
    assert positions(report, "FAIL") == ["env=0 t=0"]
