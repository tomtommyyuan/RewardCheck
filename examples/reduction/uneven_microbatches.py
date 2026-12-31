"""Run with Python 3.10+ and RewardCheck. No training framework or GPU required."""

import math

from rewardcheck import grpo, reduction, rollout

# Two prompts with two and six one-token answers. The policy has one logit and picks
# action 1 with probability sigmoid(theta). These actions were sampled at theta = 0.
REWARDS = [8.0, 0.0, 4.0, 4.0, 4.0, 0.0, 0.0, 0.0]
GROUPS = [0, 0, 1, 1, 1, 1, 1, 1]
ACTIONS = [0, 1, 1, 1, 1, 0, 0, 0]
ADVANTAGES = [4.0, -4.0, 2.0, 2.0, 2.0, -2.0, -2.0, -2.0]


def token_loss(i, theta):
    """Minus the advantage times the probability ratio against the sampling policy."""
    p = 1 / (1 + math.exp(-theta))
    return -ADVANTAGES[i] * (p if ACTIONS[i] else 1 - p) / 0.5


def accumulate(plan):
    """The scalar whose gradient reaches the optimizer. Each prompt is one microbatch."""

    def total(theta):
        value = start = 0
        for count, scale in plan:
            local = sum(token_loss(i, theta) for i in range(start, start + count)) / count
            value, start = value + scale * local, start + count
        return value

    return total


def slope(total, step=1e-6):
    return (total(step) - total(-step)) / (2 * step)


def audit(plan):
    """Record what each backward call divided and multiplied by, then check the shares."""
    parts, start = [], 0
    for count, scale in plan:
        tokens = range(start, start + count)
        parts.append(reduction.Part(ids=tokens, divisor=count, backward_scale=scale))
        start += count
    return reduction.check_update(
        expected_ids=range(len(REWARDS)), reduction="token_mean", parts=parts, name="policy"
    )


def main():
    baseline = grpo.check_arrays(
        rewards=REWARDS, advantages=ADVANTAGES, groups=GROUPS, scale="none", eps=0
    )
    # Seen alone, each microbatch uses the right tokens and divides by its own count.
    alone = [
        rollout.check_loss(
            "policy",
            expected_ids=tokens,
            consumed_ids=list(tokens),
            expected_denominator=len(tokens),
            denominator=len(tokens),
        )
        for tokens in (range(2), range(2, 8))
    ]
    assert baseline.ok and all(report.ok for report in alone)
    print(f"Group baseline {baseline.status}, each microbatch alone {alone[0].status}")
    whole = slope(accumulate([(8, 1.0)]))
    for label, plan in (
        ("Equal split", [(2, 1 / 2), (6, 1 / 2)]),
        ("Token share", [(2, 2 / 8), (6, 6 / 8)]),
    ):
        total, report = accumulate(plan), audit(plan)
        print(
            f"{label:<14} loss {total(0.0):+.6f}   d loss / d theta {slope(total):+.6f}"
            f"   {report.status}"
        )
        faults = [f for f in report.findings if f.status == "FAIL"]
        if label == "Equal split":
            assert [f.position for f in faults] == [
                f"rank=0 part={i >= 2:d} id={i}" for i in range(8)
            ]
            print(f"{len(faults)} of 8 tokens carry a different weight. First one follows.")
            print(faults[0])
        else:
            report.assert_ok(require=("membership", "effective_weights"))
            assert math.isclose(slope(total), whole, abs_tol=1e-9)
    print(f"One batch of eight tokens gives d loss / d theta {whole:+.6f}.")


if __name__ == "__main__":
    main()
