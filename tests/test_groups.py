"""Group-baseline advantages from plain arrays: every convention, each fault and float32 rounding."""

import random
import statistics
import struct
from typing import Any

import pytest

from rewardcheck.grpo import check_arrays

G, K = 6, 4  # groups and samples per group
# name: (scale, eps, baseline, ddof)
CONVENTIONS = {
    "TRL": ("group", 1e-4, "mean", 1),
    "verl": ("group", 1e-6, "mean", 1),
    "Dr.GRPO": ("none", 0.0, "mean", 1),
    "batch scale": ("batch", 1e-4, "mean", 1),
    "leave one out": ("none", 0.0, "leave_one_out", 1),
    "NeMo RL": ("leave_one_out", 1e-6, "leave_one_out", 1),
    "population std": ("group", 1e-4, "mean", 0),
    "pooled std": ("pooled", 1e-5, "mean", 1),
    "ART": ("group", 0.0, "mean", 0),
}


def spread(values: list[float], ddof: int) -> float:
    return statistics.stdev(values) if ddof else statistics.pstdev(values)


def reference(
    rewards: list[float], ids: list[Any], rule: tuple[str, float, str, int]
) -> list[float]:
    """Advantages by the textbook definition, written without looking at the package."""
    scale, eps, baseline, ddof = rule
    members = {g: [x for x, other in zip(rewards, ids, strict=True) if other == g] for g in ids}
    inner = [x - statistics.fmean(members[g]) for x, g in zip(rewards, ids, strict=True)]
    out = []
    for i, r in enumerate(rewards):
        group = members[ids[i]]
        base = statistics.fmean(group)
        if baseline == "leave_one_out":
            base = (sum(group) - r) / (len(group) - 1)
        if max(group) == min(group):
            out.append(0.0)  # every trainer that divides by a spread special-cases this
            continue
        peers = [x for j, x in enumerate(rewards) if j != i and ids[j] == ids[i]]
        divisor = {
            "none": 1.0,
            "leave_one_out": spread(peers, ddof) + eps if min(peers) != max(peers) else 1.0,
            "group": spread(group, ddof) + eps,
            "batch": spread(rewards, ddof) + eps,
            "pooled": (sum(x * x for x in inner) / (len(inner) - ddof)) ** 0.5 + eps,
        }
        out.append((r - base) / divisor[scale])
    return out


def batch(seed: int) -> tuple[list[float], list[str]]:
    rng = random.Random(seed)
    rewards = [round(rng.uniform(-2, 3), 3) for _ in range(G * K)]
    return rewards, [f"prompt-{i // K}" for i in range(G * K)]


def run(rewards: Any, advantages: Any, ids: Any, rule: tuple[str, float, str, int], **more: Any):
    scale, eps, baseline, ddof = rule
    return check_arrays(
        rewards=rewards, advantages=advantages, groups=ids, scale=scale, eps=eps, baseline=baseline,
        ddof=ddof, **more,
    )  # fmt: skip


def fails(report: Any) -> list[str]:
    return [f.position for f in report.findings if f.status == "FAIL"]


@pytest.mark.parametrize("name", CONVENTIONS)
def test_each_convention_passes_only_under_its_own_name(name: str) -> None:
    rewards, ids = batch(3)
    advantages = reference(rewards, ids, CONVENTIONS[name])
    assert run(rewards, advantages, ids, CONVENTIONS[name]).ok
    for other, rule in CONVENTIONS.items():
        if other == name:
            continue
        report = run(rewards, advantages, ids, rule)
        assert report.status == "FAIL", (name, other)
        scale, _, baseline, ddof = CONVENTIONS[name]
        assert f"scale={scale}" in report.note and f"baseline={baseline}" in report.note
        assert f"ddof={ddof}" in report.note or scale == "none"


def test_wrong_eps_is_named() -> None:
    rewards, ids = batch(5)
    verl = reference(rewards, ids, CONVENTIONS["verl"])
    report = run(rewards, verl, ids, CONVENTIONS["TRL"])
    assert report.status == "FAIL"
    # rewards this far apart cannot tell 1e-6 from the smaller constants, the hint says so
    assert report.note == "consistent with scale=group, eps=0 to 1e-06, baseline=mean, ddof=1"
    assert "eps=0.0001" in report.boundary and "samples=24, groups=6" in report.boundary


@pytest.mark.parametrize("ddof", [0, 1])
def test_leave_one_out_excludes_the_current_sample_from_the_spread(ddof):
    scores = [1, 8, 5, 2, 2, 2]
    ids = [9, 11, 9, 11, 11, 11]
    rule = ("leave_one_out", 1e-6, "leave_one_out", ddof)
    # One peer or all peers tied leaves the raw difference unchanged.
    rest = -2 / (spread([8, 2, 2], ddof) + 1e-6)
    signal = [-4, 6, 4, rest, rest, rest]
    assert run(scores, signal, ids, rule).ok
    signal[3] = 0
    assert fails(run(scores, signal, ids, rule)) == ["group=11 sample=3"]


def test_a_sample_filed_under_another_group_is_located() -> None:
    rewards, ids = batch(7)
    mixed = list(ids)
    mixed[5] = "prompt-4"  # the trainer grouped sample 5 with the wrong prompt
    advantages = reference(rewards, mixed, CONVENTIONS["TRL"])
    report = run(rewards, advantages, ids, CONVENTIONS["TRL"])
    assert {p.split()[0] for p in fails(report)} == {"group=prompt-1", "group=prompt-4"}
    assert not report.note


def test_swapped_advantages_are_located() -> None:
    rewards, ids = batch(9)
    advantages = reference(rewards, ids, CONVENTIONS["verl"])
    advantages[2], advantages[13] = advantages[13], advantages[2]
    report = run(rewards, advantages, ids, CONVENTIONS["verl"])
    assert fails(report) == ["group=prompt-0 sample=2", "group=prompt-3 sample=13"]
    assert "sample=2 expected=" in str(report)


def test_token_advantages_follow_the_mask() -> None:
    rewards, ids = batch(11)
    per_sample = reference(rewards, ids, CONVENTIONS["verl"])
    lengths = [1 + i % 5 for i in range(G * K)]
    mask = [[int(t < n) for t in range(5)] for n in lengths]
    tokens = [[a * m for m in row] for a, row in zip(per_sample, mask, strict=True)]
    assert run(rewards, tokens, ids, CONVENTIONS["verl"], mask=mask).ok
    assert run(rewards, tokens, ids, CONVENTIONS["verl"]).status == "UNKNOWN"
    uneven = [list(row) for row in tokens]
    uneven[4][2] += 0.5  # sample 4 has five response tokens
    assert fails(run(rewards, uneven, ids, CONVENTIONS["verl"], mask=mask)) == [
        "group=prompt-1 sample=4"
    ]
    everywhere = [[a] * 5 for a in per_sample]  # OpenRLHF leaves masking to the loss
    assert run(rewards, everywhere, ids, CONVENTIONS["verl"], mask=mask).ok
    silent = [[0] * 5, *mask[1:]]  # a sample without response tokens cannot be judged
    report = run(rewards, tokens, ids, CONVENTIONS["verl"], mask=silent)
    assert report.ok and "23 advantages match" in str(report)


def test_identical_rewards_must_not_become_signal() -> None:
    rewards, ids = batch(13)
    rewards[4:8] = [0.3] * K
    advantages = reference(rewards, ids, CONVENTIONS["verl"])
    assert advantages[4:8] == [0.0] * K
    healthy = run(rewards, advantages, ids, CONVENTIONS["verl"])
    assert healthy.ok and "5 groups tell samples apart" in str(healthy)
    advantages[4:8] = [0.007, -0.007, 0.0, 0.0]  # float32 residue divided by a small eps
    assert run(rewards, advantages, ids, CONVENTIONS["verl"]).ok
    advantages[4:8] = [0.9, -0.9, 0.4, -0.4]  # the same residue divided by 1e-9
    report = run(rewards, advantages, ids, CONVENTIONS["verl"])
    assert fails(report) == [f"group=prompt-1 sample={i}" for i in range(4, 8)]
    assert "identical rewards" in str(report)
    flat = [1.0] * (G * K)
    assert run(flat, [0.0] * (G * K), ids, CONVENTIONS["verl"]).status == "UNKNOWN"


def test_zero_rewards_cannot_acquire_advantage_through_rounding():
    a = 1 / (2**0.5 + 1e-4)
    report = run([0, 2, 0, 0], [-a, a, 0.049, -0.049], 2, CONVENTIONS["TRL"])
    assert fails(report) == ["group=1 sample=2", "group=1 sample=3"]


@pytest.mark.parametrize("flag", [-1, 0.2, float("nan"), "1"])
def test_response_mask_is_binary(flag):
    report = run([0, 2], [[-1, 0], [1, 0]], 2, CONVENTIONS["Dr.GRPO"], mask=[[flag, 0], [1, 0]])
    assert report.status == "UNKNOWN" and "mask" in str(report)


def test_only_visible_samples_can_establish_a_group_contrast():
    scores = [0, 2, 1, 1]
    signal = [[-1], [1], [0], [0]]

    def check(flags):
        return run(scores, signal, 2, CONVENTIONS["Dr.GRPO"], mask=[[x] for x in flags])

    assert check([1, 1, 0, 0]).ok
    for flags in ([0, 0, 0, 0], [0, 0, 1, 1], [1, 0, 1, 1]):
        assert check(flags).status == "UNKNOWN"
    signal[0] = [1]
    assert fails(check([1, 0, 0, 0])) == ["group=0 sample=0"]


def test_invisible_outlier_cannot_hide_ambiguous_ordering():
    scores = [1.0, 1.000005, 20.0]
    mean = statistics.fmean(scores)
    reversed_pair = [[scores[1] - mean, 0], [scores[0] - mean, 0], [0, 0]]
    report = run(scores, reversed_pair, 3, CONVENTIONS["Dr.GRPO"], mask=[[1, 0], [1, 0], [0, 0]])
    assert report.status == "UNKNOWN"
    tiny = run([0, 1e-6], [5e-7, -5e-7], 2, CONVENTIONS["Dr.GRPO"])
    assert tiny.status == "UNKNOWN"


def test_padding_is_ignored_but_visible_nonfinite_tokens_fail():
    tokens = [[-1, float("nan")], [1, float("nan")]]
    args = ([0, 2], tokens, 2, CONVENTIONS["Dr.GRPO"])
    assert run(*args, mask=[[1, 0], [1, 0]]).ok
    assert run(*args, mask=[[1, 1], [1, 0]]).status == "FAIL"


@pytest.mark.parametrize("name", CONVENTIONS)
def test_identical_rewards_expect_zero_under_every_convention(name: str) -> None:
    rewards, ids = batch(15)
    rewards[8:12] = [0.4] * K  # four times 0.4 does not sum to a multiple of 0.4 in binary
    advantages = reference(rewards, ids, CONVENTIONS[name])
    assert advantages[8:12] == [0.0] * K
    assert run(rewards, advantages, ids, CONVENTIONS[name]).ok
    advantages[9] = 0.5
    assert fails(run(rewards, advantages, ids, CONVENTIONS[name])) == ["group=prompt-2 sample=9"]


def test_single_and_unscored_samples() -> None:
    rule = CONVENTIONS["verl"]
    rewards, ids = [0.5, 1.5, 2.0], ["a", "a", "b"]
    pair = reference(rewards[:2], ids[:2], rule)
    assert run(rewards, [*pair, 0.0], ids, rule).ok
    assert run(rewards, [*pair, 2.0 / (1 + 1e-6)], ids, rule, singleton="raw").ok
    assert fails(run(rewards, [*pair, 2.0], ids, rule)) == ["group=b sample=2"]
    skipped: list[float | None] = [0.5, 1.5, None, 3.0]
    quad = ["a", "a", "a", "a"]
    three = reference([0.5, 1.5, 3.0], ["a"] * 3, rule)
    assert run(skipped, [three[0], three[1], 0.0, three[2]], quad, rule).ok
    report = run(skipped, [three[0], three[1], 0.4, three[2]], quad, rule)
    assert fails(report) == ["group=a sample=2"] and "without a score" in str(report)


class Tensor:
    def __init__(self, data: Any) -> None:
        self.data = data

    def tolist(self) -> Any:
        return self.data


def test_group_size_and_array_objects() -> None:
    rewards, ids = batch(15)
    advantages = reference(rewards, ids, CONVENTIONS["TRL"])
    column = Tensor([[a] for a in advantages])
    report = run(Tensor(rewards), column, K, CONVENTIONS["TRL"], source="my trainer")
    assert report.ok and report.boundary.startswith("my trainer, group baseline")
    assert run(rewards, advantages, Tensor(ids), CONVENTIONS["TRL"]).ok
    assert run(rewards, advantages, Tensor(K), CONVENTIONS["TRL"]).ok


def test_half_precision_advantages_are_declined() -> None:
    rewards, ids = batch(16)
    advantages = reference(rewards, ids, CONVENTIONS["TRL"])

    class Half(Tensor):
        dtype = "float16"

    report = run(rewards, Half(advantages), ids, CONVENTIONS["TRL"])
    assert report.status == "UNKNOWN" and "advantages are float16, too coarse" in str(report)
    assert run(rewards, [Half(a) for a in advantages], ids, CONVENTIONS["TRL"]).status == "UNKNOWN"
    assert run(Half(rewards), advantages, ids, CONVENTIONS["TRL"]).ok


def f32(x: float) -> float:
    return float(struct.unpack("f", struct.pack("f", x))[0])


def single_precision(rewards: list[float], eps: float, scaled: bool) -> list[float]:
    """One group computed the way a float32 tensor library does, rounding after every step."""
    values = [f32(r) for r in rewards]
    total = 0.0
    for v in values:
        total = f32(total + v)
    mean = f32(total / len(values))
    squares = 0.0
    for v in values:
        squares = f32(squares + f32(f32(v - mean) ** 2))
    deviation = f32(f32(squares / (len(values) - 1)) ** 0.5)
    divisor = f32(deviation + f32(eps)) if scaled else 1.0
    return [f32(f32(v - mean) / divisor) for v in values]


@pytest.mark.parametrize("magnitude", [1.0, 30.0, 3000.0])
@pytest.mark.parametrize("scaled", [True, False])
def test_float32_rounding_never_reads_as_a_fault(magnitude: float, scaled: bool) -> None:
    rng = random.Random(int(magnitude) + scaled)
    statuses = set()
    for _ in range(60):
        rewards = [rng.uniform(-magnitude, magnitude) for _ in range(G * K)]
        advantages = []
        for g in range(G):
            advantages += single_precision(rewards[g * K : (g + 1) * K], 1e-6, scaled)
        report = check_arrays(
            rewards=[f32(r) for r in rewards], advantages=advantages, groups=K, eps=1e-6,
            scale="group" if scaled else "none",
        )  # fmt: skip
        statuses.add(report.status)
    assert statuses == {"PASS"}


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"scale": "std"}, "scale is none, group, batch, pooled or leave_one_out"),
        ({"baseline": "median"}, "baseline mean or leave_one_out"),
        ({"scale": "leave_one_out"}, "needs baseline=leave_one_out"),
        ({"ddof": 2}, "ddof must be 0 or 1"),
        ({"ddof": True}, "ddof must be 0 or 1"),
        ({"scale": ["group"]}, "scale is none, group, batch, pooled or leave_one_out"),
        ({"mask": [[1], [1], [1], [1]]}, "a mask needs [sample][token] advantages"),
        ({"rewards": [None] * 4, "advantages": [0.0] * 4}, "no sample has a score"),
        ({"eps": None}, "eps must be a finite number"),
        ({"eps": -1.0}, "eps must be a finite number"),
        ({"rewards": [[1.0, 2.0], [3.0, 4.0]]}, "one score per sample"),
        ({"rewards": []}, "one score per sample"),
        ({"groups": 5}, "group size does not divide"),
        ({"groups": ["a"]}, "must match the 4 samples"),
        ({"groups": [{}, {}, 1, 1]}, "hashable"),
        ({"groups": [None, None, 1, 1]}, "group ID"),
        ({"groups": [float("nan"), 0, 1, 1]}, "group ID"),
        ({"advantages": [0.0, 0.0]}, "must match the 4 samples"),
        ({"advantages": [["x"], [0.0], [0.0], [0.0]]}, "advantages must hold finite numbers"),
    ],
)
def test_unusable_inputs_are_unknown(change: dict[str, Any], reason: str) -> None:
    base: dict[str, Any] = {
        "rewards": [0.0, 1.0, 1.0, 0.0],
        "advantages": [-0.5, 0.5, 0.5, -0.5],
        "groups": 2,
        "scale": "none",
        "eps": 0.0,
    }
    report = check_arrays(**{**base, **change})
    assert report.status == "UNKNOWN" and reason in str(report), report


def test_nonfinite_numbers_fail() -> None:
    report = check_arrays(
        rewards=[0.0, float("inf")], advantages=[0.0, 0.0], groups=2, scale="none", eps=0.0
    )
    assert report.status == "FAIL" and "rewards must hold finite numbers" in str(report)
