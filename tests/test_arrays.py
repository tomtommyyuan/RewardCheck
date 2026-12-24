"""check_arrays: one GAE relation, several ways of storing a rollout. Pure Python."""

from __future__ import annotations

import random
from typing import Any

import pytest

from rewardcheck import Report
from rewardcheck.gae import check_arrays, check_batch

T, N, GAMMA, LAM = 12, 3, 0.97, 0.9
Grid = list[list[float]]


def rollout(seed: int, mode: str = "cut") -> dict[str, Any]:
    """Independent backward sweep. mode says what the trainer does at a time limit."""
    rng = random.Random(seed)
    grid = lambda p=None: [
        [float(rng.random() < p) if p else rng.uniform(-1, 1) for _ in range(N)] for _ in range(T)
    ]
    rewards, values, next_values = grid(), grid(), grid()
    terminated = grid(0.15)
    truncated = [[float(rng.random() < 0.15 and not x) for x in row] for row in terminated]
    done = [
        [float(a or b) for a, b in zip(x, y, strict=True)]
        for x, y in zip(terminated, truncated, strict=True)
    ]
    last_values = [rng.uniform(-1, 1) for _ in range(N)]
    for t in range(T):  # the next observation is the stored neighbour unless the episode ended
        for env in range(N):
            if not done[t][env]:
                next_values[t][env] = values[t + 1][env] if t + 1 < T else last_values[env]
    adv = [[0.0] * N for _ in range(T)]
    for env in range(N):
        acc = 0.0
        for t in reversed(range(T)):
            boot = 1.0 - (terminated[t][env] if mode != "cut" else done[t][env])
            delta = rewards[t][env] + GAMMA * boot * next_values[t][env] - values[t][env]
            acc = delta + GAMMA * LAM * (1.0 - done[t][env]) * acc
            if mode == "zero" and truncated[t][env]:
                acc = 0.0
            adv[t][env] = acc
    return {
        "rewards": rewards,
        "values": values,
        "advantages": adv,
        "terminated": terminated,
        "truncated": truncated,
        "next_values": next_values,
        "last_values": last_values,
        "done": done,
    }


def common(d: dict[str, Any], *names: str) -> dict[str, Any]:
    return {"gamma": GAMMA, "gae_lambda": LAM, **{k: d[k] for k in ("rewards", "values", *names)}}


def fails(report: Report) -> list[str]:
    return [f.position for f in report.findings if f.status == "FAIL"]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_done_and_episode_start_layouts_agree_with_check_batch(seed: int) -> None:
    d = rollout(seed)
    starts = [[0.0] * N, *d["done"][:-1]]
    by_dones = check_arrays(**common(d, "advantages", "last_values"), dones=d["done"])
    by_starts = check_arrays(
        **common(d, "advantages", "last_values"), episode_starts=starts, last_dones=d["done"][-1]
    )
    legacy = check_batch(
        **common(d, "advantages", "last_values"),
        episode_starts=starts,
        last_dones=d["done"][-1],
        n_steps=T,
        n_envs=N,
    )
    assert by_dones.ok and by_starts.ok and legacy.ok, by_dones
    d["rewards"][5][1] += 0.25  # edited after the advantages were computed
    edited = check_arrays(**common(d, "advantages", "last_values"), dones=d["done"])
    assert fails(edited) == ["env=1 t=5"] and not edited.note


@pytest.mark.parametrize("mode", ["cut", "bootstrap", "zero"])
def test_each_truncation_rule_passes_only_under_its_own_name(mode: str) -> None:
    d = rollout(7, mode)
    kwargs = common(d, "advantages", "terminated", "truncated", "last_values")
    if mode == "bootstrap":
        kwargs["next_values"] = d["next_values"]
    assert check_arrays(**kwargs, truncation=mode).ok
    hit = {f"env={e} t={t}" for t in range(T) for e in range(N) if d["truncated"][t][e]}
    assert hit
    for other in {"cut", "bootstrap", "zero"} - {mode}:
        kwargs["next_values"] = d["next_values"]
        wrong = check_arrays(**kwargs, truncation=other)
        assert wrong.status == "FAIL" and set(fails(wrong)) <= hit, (mode, other)


def test_bootstrap_without_next_values_is_unknown_only_at_time_limits() -> None:
    d = rollout(7, "bootstrap")
    report = check_arrays(
        **common(d, "advantages", "terminated", "truncated", "last_values"), truncation="bootstrap"
    )
    unknown = {f.position for f in report.findings if f.status == "UNKNOWN"}
    assert report.status == "UNKNOWN" and not fails(report)
    assert unknown == {f"env={e} t={t}" for t in range(T) for e in range(N) if d["truncated"][t][e]}


@pytest.mark.parametrize("reward", [1.0, 1e9])
@pytest.mark.parametrize("last", [None, [0.0]])
def test_zero_target_is_independent_of_reward_and_bootstrap(reward, last):
    data = {
        "rewards": [reward],
        "values": [0],
        "terminated": [False],
        "truncated": [True],
        "last_values": last,
        "truncation": "zero",
        "gamma": GAMMA,
        "gae_lambda": LAM,
    }
    assert check_arrays(**data, advantages=[0]).ok
    for signal in ({"advantages": [10]}, {"returns": [10]}):
        report = check_arrays(**data, **signal)
        assert fails(report) == ["env=0 t=0"] and report.findings[0].expected == 0


def test_ignored_time_limit_reward_cannot_raise_another_steps_precision_budget():
    for reward in (0, 1e9):
        report = check_arrays(
            rewards=[1, reward],
            values=[1e9, 1e9],
            advantages=[100, 0],
            terminated=[0, 0],
            truncated=[0, 1],
            truncation="zero",
            gamma=1,
            gae_lambda=1,
        )
        assert report.status == "UNKNOWN" and report.findings[0].position == "env=0 t=0"


def test_zero_discount_needs_no_bootstrap():
    data = {"rewards": [1], "values": [0], "dones": [False], "gamma": 0, "gae_lambda": LAM}
    assert check_arrays(**data, advantages=[1]).ok
    assert fails(check_arrays(**data, advantages=[99])) == ["env=0 t=0"]


def test_returns_replace_standardized_advantages() -> None:
    d = rollout(4)
    d["returns"] = [
        [a + v for a, v in zip(x, y, strict=True)]
        for x, y in zip(d["advantages"], d["values"], strict=True)
    ]
    report = check_arrays(**common(d, "returns", "last_values"), dones=d["done"])
    assert report.ok and "returns - values" in report.boundary
    flat = [a for row in d["advantages"] for a in row]
    mean = sum(flat) / len(flat)
    std = (sum((a - mean) ** 2 for a in flat) / (len(flat) - 1)) ** 0.5
    d["advantages"] = [[(a - mean) / std for a in row] for row in d["advantages"]]
    normalized = check_arrays(**common(d, "advantages", "last_values"), dones=d["done"])
    assert normalized.status == "FAIL" and "standardized" in normalized.note
    assert "standardized" in str(normalized) and "more" in str(normalized)


def test_the_other_done_layout_is_named_but_still_fails() -> None:
    d = rollout(5)
    starts = [[0.0] * N, *d["done"][:-1]]
    as_dones = check_arrays(**common(d, "advantages", "last_values"), dones=starts)
    assert as_dones.status == "FAIL" and "pass episode_starts" in as_dones.note
    as_starts = check_arrays(
        **common(d, "advantages", "last_values"), episode_starts=d["done"], last_dones=[0.0] * N
    )
    assert as_starts.status == "FAIL" and "pass dones" in as_starts.note


class Tensor:
    """Stands in for numpy, torch and jax: anything exposing tolist()."""

    def __init__(self, data: Any) -> None:
        self.data = data

    def tolist(self) -> Any:
        return self.data


def test_axis_order_trailing_axis_and_array_objects() -> None:
    d = rollout(6)
    swap = lambda g: [list(col) for col in zip(*g, strict=True)]
    wide = lambda g: Tensor([[[x] for x in row] for row in g])
    env_major = check_arrays(
        gamma=GAMMA,
        gae_lambda=LAM,
        rewards=Tensor(swap(d["rewards"])),
        values=tuple(map(tuple, swap(d["values"]))),
        advantages=swap(d["advantages"]),
        dones=swap(d["done"]),
        last_values=Tensor([d["last_values"]]),
        time_major=False,
    )
    assert env_major.ok, env_major
    trailing = check_arrays(
        gamma=GAMMA,
        gae_lambda=LAM,
        rewards=wide(d["rewards"]),
        values=wide(d["values"]),
        advantages=wide(d["advantages"]),
        dones=[[Tensor(x) for x in row] for row in d["done"]],
        last_values=[[x] for x in d["last_values"]],
        source="my loop",
    )
    assert trailing.ok and trailing.boundary.startswith("my loop, raw GAE")
    one = {k: [row[0] for row in d[k]] for k in ("rewards", "values", "advantages", "done")}
    single = check_arrays(
        gamma=GAMMA,
        gae_lambda=LAM,
        rewards=one["rewards"],
        values=one["values"],
        advantages=one["advantages"],
        dones=one["done"],
        last_values=d["last_values"][0],
    )
    assert single.ok and "envs=1" in single.boundary


def test_missing_final_value_is_unknown_unless_the_episode_ended() -> None:
    d = rollout(8)
    report = check_arrays(**common(d, "advantages"), dones=d["done"])
    open_ends = {f"env={e} t={T - 1}" for e in range(N) if not d["done"][-1][e]}
    assert {f.position for f in report.findings if f.status == "UNKNOWN"} == open_ends
    assert report.status == ("UNKNOWN" if open_ends else "PASS")
    closed = rollout(8)
    closed["done"][-1] = [1.0] * N
    for env in range(N):  # recompute the last column as terminal
        closed["advantages"][-1][env] = closed["rewards"][-1][env] - closed["values"][-1][env]
    tail = check_arrays(**common(closed, "advantages"), dones=closed["done"])
    assert not any(f.position.endswith(f"t={T - 1}") for f in tail.findings)


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"returns": [[0.0] * N] * T}, "exactly one of advantages or returns"),
        ({"advantages": None}, "exactly one of advantages or returns"),
        ({"dones": None}, "exactly one of dones"),
        ({"episode_starts": [[0.0] * N] * T}, "exactly one of dones"),
        ({"truncated": [[0.0] * N] * T}, "exactly one of dones"),
        ({"truncation": "bootstrap"}, "needs terminated and truncated"),
        ({"truncation": "later"}, "must be cut, bootstrap or zero"),
        ({"truncation": ["cut"]}, "must be cut, bootstrap or zero"),
        ({"time_major": 1}, "time_major must be True or False"),
        ({"last_dones": [0.0] * N}, "episode_starts and last_dones go together"),
        ({"values": [[0.0] * N] * (T - 1)}, "values does not match"),
        ({"rewards": [[0.0] * N, [0.0]]}, "rewards must be a [time][env] grid"),
        ({"last_values": [0.0]}, "last_values does not match"),
        ({"rewards": None}, "rewards is missing"),
        ({"gamma": 1.5}, "gamma is outside"),
    ],
)
def test_unusable_input_is_unknown_with_a_reason(change: dict[str, Any], reason: str) -> None:
    d = rollout(9)
    kwargs = {**common(d, "advantages", "last_values"), "dones": d["done"], **change}
    report = check_arrays(**kwargs)
    assert report.status == "UNKNOWN" and reason in report.findings[0].reason, report


def test_bad_cells_are_located() -> None:
    d = rollout(9)
    d["rewards"][2][1] = float("nan")
    d["done"][3][0] = 0.5
    report = check_arrays(**common(d, "advantages", "last_values"), dones=d["done"])
    assert [(f.status, f.position) for f in report.findings] == [
        ("FAIL", "env=1 t=2"),
        ("UNKNOWN", "env=0 t=3"),
    ]


def token_batch(seed: int) -> dict[str, Any]:
    """[sequence][token] GAE that skips masked tokens, the way LLM trainers store it."""
    rng = random.Random(seed)
    rows, width = 4, 9
    mask = [[float(t < 3 + 2 * i and (t + i) % 4 != 2) for t in range(width)] for i in range(rows)]
    rewards = [[rng.uniform(-1, 1) for _ in range(width)] for _ in range(rows)]
    values = [[rng.uniform(-1, 1) for _ in range(width)] for _ in range(rows)]
    advantages = [[0.0] * width for _ in range(rows)]
    ends = [[0.0] * width for _ in range(rows)]
    for i in range(rows):
        valid = [t for t in range(width) if mask[i][t]]
        ends[i][valid[-1]] = 1.0
        acc = following = 0.0
        for t in reversed(valid):
            acc = rewards[i][t] + GAMMA * following - values[i][t] + GAMMA * LAM * acc
            advantages[i][t], following = acc, values[i][t]
    kwargs = {"rewards": rewards, "values": values, "dones": ends, "mask": mask}
    return {**kwargs, "advantages": advantages, "gamma": GAMMA, "gae_lambda": LAM}


def test_masked_tokens_are_skipped_not_judged() -> None:
    d = token_batch(21)
    report = check_arrays(**d, time_major=False)
    counted = int(sum(map(sum, d["mask"])))
    assert report.ok and f"{counted} coordinates match" in str(report), report
    for i, row in enumerate(d["mask"]):  # whatever sits under the mask is ignored
        for t, m in enumerate(row):
            if not m:
                d["values"][i][t] = d["rewards"][i][t] = d["advantages"][i][t] = 99.0
    assert check_arrays(**d, time_major=False).ok
    plain = {k: v for k, v in d.items() if k != "mask"}
    assert check_arrays(**plain, time_major=False).status == "FAIL"
    d["rewards"][2][3] += 0.5
    assert d["mask"][2][3] and fails(check_arrays(**d, time_major=False)) == ["env=2 t=3"]


def test_nonfinite_padding_is_ignored_only_where_the_mask_is_zero():
    d = token_batch(21)
    for name in ("values", "rewards", "advantages"):
        d[name][0][-1] = float("nan")
    assert check_arrays(**d, time_major=False).ok
    d["mask"][0][-1] = 1
    assert check_arrays(**d, time_major=False).status == "FAIL"


def test_mask_needs_a_done_layout() -> None:
    d = token_batch(22)
    starts = {k: v for k, v in d.items() if k != "dones"}
    report = check_arrays(**starts, episode_starts=d["dones"], last_dones=[1.0] * 9)
    assert report.status == "UNKNOWN" and "a mask needs dones or terminated" in str(report)


def test_a_mask_that_hides_everything_is_unknown() -> None:
    d = token_batch(23)
    d["mask"] = [[0] * len(row) for row in d["mask"]]
    report = check_arrays(**d, time_major=False)
    assert report.status == "UNKNOWN" and "the mask leaves no step to check" in str(report)


def test_half_precision_results_are_declined_and_half_precision_inputs_are_fine() -> None:
    d = rollout(12)

    class Half(Tensor):
        dtype = "torch.bfloat16"

    said = {**common(d, "last_values"), "dones": d["done"]}
    returns = [
        [a + v for a, v in zip(x, y, strict=True)]
        for x, y in zip(d["advantages"], d["values"], strict=True)
    ]
    for name, grid in (("advantages", d["advantages"]), ("returns", returns)):
        report = check_arrays(**said, **{name: Half(grid)})
        assert report.status == "UNKNOWN", report
        assert f"{name} are bfloat16, too coarse to judge" in str(report)
        scalars = [[Half(x) for x in row] for row in grid]
        assert check_arrays(**said, **{name: scalars}).status == "UNKNOWN"
    # A critic under autocast returns half precision. The estimate computed from it is wider.
    wider = {**said, "values": Half(d["values"]), "advantages": d["advantages"]}
    assert check_arrays(**wider).ok


def test_numpy_like_scalars_for_gamma() -> None:
    d = rollout(10)

    class Scalar:
        def __init__(self, x: float) -> None:
            self.x = x

        def tolist(self) -> float:
            return self.x

    kwargs = {**common(d, "advantages", "last_values"), "gamma": Scalar(GAMMA)}
    assert check_arrays(**kwargs, dones=d["done"]).ok
