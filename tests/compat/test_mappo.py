"""MAPPO's shared GAE buffer. One column per (rollout thread, agent).

The team's episode boundary lives in masks[t+1]. An individual death changes active_masks
for the loss, but the agent's GAE still includes later team rewards until the episode ends.
"""

import os

import pytest

from rewardcheck.gae import check_arrays

pytestmark = pytest.mark.compat
T, THREADS, AGENTS = 12, 2, 3


def grid(array):
    return array.reshape(T, THREADS * AGENTS)


@pytest.mark.parametrize("proper_limits", [False, True])
@pytest.mark.parametrize("normalize", [False, True])
def test_shared_returns_and_late_reward_after_agent_death(monkeypatch, proper_limits, normalize):
    import numpy as np
    from gymnasium.spaces import Box, Discrete

    monkeypatch.syspath_prepend(os.environ["MAPPO_DIR"])
    from onpolicy.config import get_config
    from onpolicy.utils.shared_buffer import SharedReplayBuffer
    from onpolicy.utils.valuenorm import ValueNorm

    args = get_config().parse_args([])
    args.episode_length, args.n_rollout_threads = T, THREADS
    args.use_proper_time_limits, args.use_valuenorm = proper_limits, normalize
    obs = Box(-1, 1, (4,))
    buf = SharedReplayBuffer(args, AGENTS, obs, obs, Discrete(2))
    rng = np.random.default_rng(42)
    buf.rewards[:] = rng.normal(size=buf.rewards.shape)
    buf.value_preds[:-1] = rng.normal(size=buf.value_preds[:-1].shape)
    buf.active_masks[2:6, 1, 2] = 0  # agent 2 dies before its team
    buf.masks[6, 1] = 0  # team 1 terminates at t=5
    buf.masks[8, 0] = buf.bad_masks[8, 0] = 0  # team 0 times out at t=7
    norm = ValueNorm(1) if normalize else None
    if norm is not None:
        norm.update(rng.normal(3, 2, size=(64, 1)))
    buf.compute_returns(rng.normal(size=buf.value_preds[-1].shape), norm)
    values = norm.denormalize(buf.value_preds) if normalize else buf.value_preds
    timeout = grid(buf.bad_masks[1:]) == 0
    inputs = {
        "rewards": grid(buf.rewards),
        "values": grid(values[:-1]),
        "returns": grid(buf.returns[:-1]),
        "last_values": values[-1].ravel(),
        "terminated": (grid(buf.masks[1:]) == 0) & ~timeout,
        "truncated": timeout,
        "gamma": buf.gamma,
        "gae_lambda": buf.gae_lambda,
        "source": "MAPPO SharedReplayBuffer",
    }
    rule, wrong = ("zero", "cut") if proper_limits else ("cut", "zero")
    report = check_arrays(**inputs, truncation=rule)
    assert report.ok and f"{T * THREADS * AGENTS} coordinates match" in str(report), report
    other = check_arrays(**inputs, truncation=wrong)
    assert [f.position for f in other.findings if f.status == "FAIL"] == [
        f"env={agent} t=7" for agent in range(AGENTS)
    ]
    buf.rewards[4, 1, 2] += 1.0
    late = check_arrays(**inputs, truncation=rule)
    assert [f.position for f in late.findings if f.status == "FAIL"] == ["env=5 t=4"]
