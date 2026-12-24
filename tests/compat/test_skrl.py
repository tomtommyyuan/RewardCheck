"""skrl's own PPO agent and trainer for one rollout on CPU.

skrl keeps terminated and truncated apart. By default its GAE runs straight through a time
limit, with time_limit_bootstrap it folds the bootstrap into the reward and cuts there. It
stores standardized advantages, so the raw signal is returns - values.
"""

import pytest

pytestmark = pytest.mark.compat
ROLLOUT, ENVS = 48, 4


def models(env, discrete):
    import torch
    from skrl.models.torch import CategoricalMixin, DeterministicMixin, GaussianMixin, Model
    from torch import nn

    spaces = {"observation_space": env.observation_space, "action_space": env.action_space}
    mixin = CategoricalMixin if discrete else GaussianMixin

    class Policy(mixin, Model):  # type: ignore[misc, valid-type]
        def __init__(self):
            Model.__init__(self, **spaces, device=env.device)
            mixin.__init__(self)
            sizes = self.num_observations, self.num_actions
            self.net = nn.Sequential(nn.Linear(sizes[0], 32), nn.Tanh(), nn.Linear(32, sizes[1]))
            self.log_std = nn.Parameter(torch.zeros(self.num_actions))

        def compute(self, inputs, role=""):
            extra = {} if discrete else {"log_std": self.log_std}
            return self.net(inputs["observations"]), extra

    class Value(DeterministicMixin, Model):
        def __init__(self):
            Model.__init__(self, **spaces, device=env.device)
            DeterministicMixin.__init__(self)
            self.net = nn.Sequential(nn.Linear(self.num_observations, 32), nn.Tanh())
            self.head = nn.Linear(32, 1)

        def compute(self, inputs, role=""):
            return self.head(self.net(inputs["observations"])), {}

    return {"policy": Policy(), "value": Value()}


def rollout(env_id, bootstrap, limit, late=None):
    """What skrl handed to its GAE for the first rollout, and the returns it got back."""
    import gymnasium as gym
    import skrl.agents.torch.ppo.ppo as module
    import torch
    from skrl.agents.torch.ppo import PPO, PPO_CFG
    from skrl.envs.wrappers.torch import wrap_env
    from skrl.memories.torch import RandomMemory
    from skrl.trainers.torch import SequentialTrainer

    torch.manual_seed(7)
    vector = gym.make_vec(env_id, num_envs=ENVS, vectorization_mode="sync", max_episode_steps=limit)
    env = wrap_env(vector, verbose=False)
    cfg = PPO_CFG(rollouts=ROLLOUT, learning_epochs=1, time_limit_bootstrap=bootstrap)
    agent = PPO(
        models=models(env, isinstance(env.action_space, gym.spaces.Discrete)),
        memory=RandomMemory(memory_size=ROLLOUT, num_envs=ENVS, device=env.device),
        observation_space=env.observation_space,
        action_space=env.action_space,
        device=env.device,
        cfg=cfg,
    )
    seen, real = [], module.compute_gae

    def record(**kwargs):
        returns, advantages = real(**kwargs)
        kept = {name: x.clone() if torch.is_tensor(x) else x for name, x in kwargs.items()}
        if late is not None:  # a reward that changes after the estimate was made
            kept["rewards"][late] += 1.0
        seen.append({**kept, "returns": returns.clone()})
        return returns, advantages

    module.compute_gae = record
    try:
        quiet = {"timesteps": ROLLOUT, "headless": True, "disable_progressbar": True}
        quiet["close_environment_at_exit"] = False  # closed below, while logging still works
        SequentialTrainer(env=env, agents=agent, cfg=quiet).train()
    finally:
        module.compute_gae = real
        env.close()
    (call,) = seen
    return call


def check(call, **endings):
    from rewardcheck.gae import check_arrays

    return check_arrays(
        rewards=call["rewards"],
        values=call["values"],
        returns=call["returns"],
        last_values=call["last_values"],
        gamma=call["discount_factor"],
        gae_lambda=call["lambda_coefficient"],
        source="skrl PPO",
        **endings,
    )


def fails(report):
    return [f.position for f in report.findings if f.status == "FAIL"]


def test_terminations_pass_and_a_late_reward_is_located():
    call = rollout("CartPole-v1", False, 500)
    assert call["terminated"].sum() > 3 and not call["truncated"].any()
    report = check(call, terminated=call["terminated"], truncated=call["truncated"])
    assert report.ok and f"{ROLLOUT * ENVS} coordinates match" in str(report), report
    edited = rollout("CartPole-v1", False, 500, late=(9, 2, 0))
    assert fails(check(edited, dones=edited["terminated"])) == ["env=2 t=9"]


def test_the_default_runs_through_time_limits_and_that_is_visible():
    call = rollout("Pendulum-v1", False, 20)
    limits = call["truncated"][:, :, 0]
    assert limits.sum() == 2 * ENVS and not call["terminated"].any()
    assert check(call, dones=call["terminated"]).ok  # consistent with ignoring the limits
    cut = check(call, terminated=call["terminated"], truncated=call["truncated"])
    assert cut.status == "FAIL"  # the user who expects a cut at each limit is told where
    assert fails(cut) == [f"env={env} t={t}" for env in range(ENVS) for t in (19, 40)]


def test_time_limit_bootstrap_cuts_and_folds_the_value_into_the_reward():
    call = rollout("Pendulum-v1", True, 20)
    assert check(call, terminated=call["terminated"], truncated=call["truncated"]).ok
    assert check(call, dones=call["terminated"]).status == "FAIL"
    edited = rollout("Pendulum-v1", True, 20, late=(30, 1, 0))
    report = check(edited, terminated=edited["terminated"], truncated=edited["truncated"])
    assert fails(report) == ["env=1 t=30"]
