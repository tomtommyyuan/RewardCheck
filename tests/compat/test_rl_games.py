"""rl_games' own A2C agent on a tensor vector environment, registered the way Isaac tasks are.

rl_games stores the done flag seen before each step (the SB3 layout) and, with
value_bootstrap, folds the time-limit bootstrap into the reward.
"""

import pytest

pytestmark = pytest.mark.compat
ENVS, HORIZON, LIMIT = 6, 40, 11


def register():
    import gymnasium as gym
    import numpy as np
    import torch
    from rl_games.common import env_configurations, vecenv

    class Walk(vecenv.IVecEnv):
        """A noisy walk on a line. It ends beyond the walls and times out after LIMIT steps."""

        def __init__(self, config_name, num_actors, **kwargs):
            self.count = num_actors
            self.generator = torch.Generator().manual_seed(11)
            self.reset()

        def reset(self):
            self.position, self.age = torch.zeros(self.count), torch.zeros(self.count)
            return self.position[:, None].clone()

        def step(self, actions):
            noise = 0.3 * torch.randn(self.count, generator=self.generator)
            self.position = self.position + 0.4 * (actions.reshape(self.count) * 2 - 1) + noise
            self.age += 1
            fell = self.position.abs() > 1.5
            timed = (self.age >= LIMIT) & ~fell
            rewards, dones = 3.0 - self.position.abs(), fell | timed
            self.position[dones], self.age[dones] = 0.0, 0.0
            return self.position[:, None].clone(), rewards, dones, {"time_outs": timed}

        def get_env_info(self):
            return {
                "observation_space": gym.spaces.Box(-np.inf, np.inf, (1,), np.float32),
                "action_space": gym.spaces.Discrete(2),
                "agents": 1,
                "value_size": 1,
            }

    vecenv.register("WALK", lambda name, num_actors, **kwargs: Walk(name, num_actors, **kwargs))
    env_configurations.register("walk", {"vecenv_type": "WALK", "env_creator": lambda **kw: None})


def params(bootstrap):
    mlp = {"units": [32, 32], "activation": "relu", "initializer": {"name": "default"}}
    network = {"name": "actor_critic", "separate": True, "space": {"discrete": {}}, "mlp": mlp}
    config = {
        "name": "walk", "env_name": "walk", "device": "cpu", "ppo": True, "max_epochs": 1,
        "reward_shaper": {"scale_value": 0.5}, "normalize_advantage": True, "gamma": 0.97,
        "tau": 0.9, "learning_rate": 3e-4, "score_to_win": 1e9, "grad_norm": 1.0,
        "entropy_coef": 0.01, "truncate_grads": True, "e_clip": 0.2, "clip_value": True,
        "num_actors": ENVS, "horizon_length": HORIZON, "minibatch_size": ENVS * HORIZON // 2,
        "mini_epochs": 1, "critic_coef": 1.0, "lr_schedule": None, "kl_threshold": 0.008,
        "normalize_input": False, "normalize_value": False, "value_bootstrap": bootstrap,
        "seq_length": 4,
    }  # fmt: skip
    algo, model = {"name": "a2c_discrete"}, {"name": "discrete_a2c"}
    return {"seed": 5, "algo": algo, "model": model, "network": network, "config": config}


def rollout(bootstrap, monkeypatch):
    """The arguments and the result of the one GAE call of a real training epoch."""
    from rl_games.common import a2c_common
    from rl_games.torch_runner import Runner

    register()
    seen, real = [], a2c_common.A2CBase.discount_values
    names = ("last_dones", "last_values", "episode_starts", "values", "rewards")

    def record(self, *tensors):
        advantages = real(self, *tensors)
        call = {name: x.clone() for name, x in zip(names, tensors, strict=True)}
        seen.append({**call, "advantages": advantages, "gamma": self.gamma, "gae_lambda": self.tau})
        return advantages

    monkeypatch.setattr(a2c_common.A2CBase, "discount_values", record)
    runner = Runner()
    runner.load({"params": params(bootstrap)})
    runner.run({"train": True, "play": False})
    (call,) = seen
    return call


@pytest.mark.parametrize("bootstrap", [True, False])
def test_a_real_epoch_passes_and_a_late_reward_is_located(bootstrap, monkeypatch):
    from rewardcheck.gae import check_arrays

    call = rollout(bootstrap, monkeypatch)
    assert call["episode_starts"].sum() > 20
    report = check_arrays(**call, source="rl_games a2c_discrete")
    assert report.ok and f"{ENVS * HORIZON} coordinates match" in str(report), report
    late = call["rewards"].clone()
    late[13, 4] += 0.5
    edited = check_arrays(**{**call, "rewards": late})
    assert [f.position for f in edited.findings if f.status == "FAIL"] == ["env=4 t=13"]


def test_reading_the_flags_as_dones_fails_with_the_layout_hint(monkeypatch):
    from rewardcheck.gae import check_arrays

    call = rollout(True, monkeypatch)
    starts = call.pop("episode_starts")
    del call["last_dones"]
    report = check_arrays(**call, dones=starts)
    assert report.status == "FAIL" and "pass episode_starts and last_dones" in report.note
