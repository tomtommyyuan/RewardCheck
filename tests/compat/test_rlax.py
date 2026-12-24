"""rlax, the estimators behind DeepMind's JAX agents.

rlax takes one trajectory, a discount per step that is zero where the episode ended, and one
more value than rewards.
"""

import pytest

pytestmark = pytest.mark.compat
T, N, GAMMA, LAM = 30, 3, 0.99, 0.9


def trajectory():
    import numpy as np

    rng = np.random.default_rng(1)
    rewards = rng.normal(size=(T, N)).astype(np.float32)
    values = rng.normal(size=(T + 1, N)).astype(np.float32)
    discounts = (GAMMA * (rng.random((T, N)) >= 0.1)).astype(np.float32)
    return rewards, values, discounts


def check(rewards, values, discounts, **stored):
    from rewardcheck.gae import check_arrays

    return check_arrays(
        rewards=rewards,
        values=values[:-1],
        last_values=values[-1],
        dones=discounts == 0,
        gamma=GAMMA,
        gae_lambda=LAM,
        source="rlax",
        **stored,
    )


def test_truncated_gae_passes_and_a_late_reward_is_located():
    import jax
    import numpy as np
    import rlax

    rewards, values, discounts = trajectory()
    estimate = rlax.truncated_generalized_advantage_estimation
    batched = jax.vmap(estimate, in_axes=(1, 1, None, 1), out_axes=1)
    stored = np.asarray(batched(rewards, discounts, LAM, values))
    report = check(rewards, values, discounts, advantages=stored)
    assert report.ok and f"{T * N} coordinates match" in str(report), report
    late = rewards.copy()
    late[11, 1] += 0.5
    edited = check(late, values, discounts, advantages=stored)
    assert [f.position for f in edited.findings if f.status == "FAIL"] == ["env=1 t=11"]


def test_lambda_returns_are_the_matching_value_targets():
    import jax
    import numpy as np
    import rlax

    rewards, values, discounts = trajectory()
    batched = jax.vmap(rlax.lambda_returns, in_axes=(1, 1, 1, None), out_axes=1)
    targets = np.asarray(batched(rewards, discounts, values[1:], LAM))
    assert check(rewards, values, discounts, returns=targets).ok
    other = jax.vmap(rlax.lambda_returns, in_axes=(1, 1, 1, None), out_axes=1)
    shifted = np.asarray(other(rewards, discounts, values[1:], 0.5))
    assert check(rewards, values, discounts, returns=shifted).status == "FAIL"
