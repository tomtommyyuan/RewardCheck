"""Tianshou's own collector and PPO preprocessing on CPU.

Tianshou flattens the vector buffer into one line of transitions, one environment after the
other. It bootstraps every unfinished or truncated step with the value of the true next
observation, so the caller marks the last stored step of each environment as a stop.
"""

import pytest

pytestmark = pytest.mark.compat
ENVS, STEPS = 4, 60


def rollout(limit):
    import gymnasium as gym
    import numpy as np
    import torch
    from tianshou.algorithm import PPO
    from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
    from tianshou.algorithm.optim import AdamOptimizerFactory
    from tianshou.data import Collector, VectorReplayBuffer
    from tianshou.env import DummyVectorEnv
    from tianshou.utils.net.common import Net
    from tianshou.utils.net.discrete import DiscreteActor, DiscreteCritic

    torch.manual_seed(3)
    np.random.seed(3)

    def make():
        return gym.make("CartPole-v1", max_episode_steps=limit)

    space = make()
    shape, actions = space.observation_space.shape, space.action_space.n
    net = {"state_shape": shape, "hidden_sizes": [32]}
    critic = DiscreteCritic(preprocess_net=Net(**net))
    policy = ProbabilisticActorPolicy(
        actor=DiscreteActor(preprocess_net=Net(**net), action_shape=actions),
        dist_fn=torch.distributions.Categorical,
        action_space=space.action_space,
        action_scaling=False,
    )
    algorithm = PPO(
        policy=policy, critic=critic, optim=AdamOptimizerFactory(), gamma=0.98, gae_lambda=0.9
    )
    buffer = VectorReplayBuffer(ENVS * STEPS, ENVS)
    collector = Collector(algorithm, DummyVectorEnv([make] * ENVS), buffer)
    collector.reset(gym_reset_kwargs={"seed": 5})
    collector.collect(n_step=ENVS * STEPS)
    batch, indices = buffer.sample(0)  # everything, in buffer order
    batch = algorithm._preprocess_batch(batch, buffer, indices)  # what update() does first
    with torch.no_grad():
        following = critic(batch.obs_next).flatten()
    unfinished = np.isin(indices, buffer.unfinished_index())
    return {
        "rewards": batch.rew,
        "values": batch.v_s,
        "next_values": following,
        "terminated": batch.terminated,
        "truncated": np.logical_or(batch.truncated, unfinished),
        "truncation": "bootstrap",
        "gamma": algorithm.gamma,
        "gae_lambda": algorithm.gae_lambda,
        "source": "Tianshou PPO",
    }, batch


def fails(report):
    return [f.position for f in report.findings if f.status == "FAIL"]


@pytest.mark.parametrize("limit", [500, 12])
def test_advantages_and_returns_pass_and_a_late_reward_is_located(limit):
    import numpy as np

    from rewardcheck.gae import check_arrays

    said, batch = rollout(limit)
    assert batch.terminated.sum() >= 2 and (batch.truncated.sum() > 10) == (limit == 12)
    report = check_arrays(advantages=batch.adv, **said)
    assert report.ok and f"{ENVS * STEPS} coordinates match" in str(report), report
    assert check_arrays(returns=batch.returns, **said).ok
    late = np.array(batch.rew, dtype=np.float64)
    late[17] += 1.0
    assert fails(check_arrays(advantages=batch.adv, **{**said, "rewards": late})) == ["env=0 t=17"]


def test_an_unmarked_end_of_an_environment_is_located():
    from rewardcheck.gae import check_arrays

    said, batch = rollout(500)
    report = check_arrays(advantages=batch.adv, **{**said, "truncated": batch.truncated})
    # the last environment ends the line, nothing follows it that could be carried over
    assert fails(report) == [f"env=0 t={STEPS * (env + 1) - 1}" for env in range(ENVS - 1)]
