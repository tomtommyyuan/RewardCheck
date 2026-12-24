"""The SB3 path beyond one release and the default PPO and A2C setups. Runs on every release."""

from importlib.metadata import version

import pytest

pytestmark = pytest.mark.sb3


def late(t, env=0, bonus=1.0):
    """A callback that adds a reward after SB3 has already computed GAE."""
    from stable_baselines3.common.callbacks import BaseCallback

    class Late(BaseCallback):
        def _on_step(self):
            return True

        def _on_rollout_end(self):
            self.model.rollout_buffer.rewards[t, env] += bonus

    return Late()


def fails(report):
    return [f.position for f in report.findings if f.status == "FAIL"]


def big_reward_env():
    import gymnasium as gym
    import numpy as np

    class Big(gym.Env):
        """Rewards in the thousands, terminations and time limits at different steps."""

        observation_space = gym.spaces.Box(-1, 1, (2,), np.float32)
        action_space = gym.spaces.Discrete(2)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.t = 0
            return np.zeros(2, np.float32), {}

        def step(self, action):
            self.t += 1
            obs = np.full(2, self.t % 3 - 1, np.float32)
            return obs, 5000.0 + 1000.0 * int(action), self.t % 7 == 0, self.t % 5 == 0, {}

    return Big()


def build(name):
    """Model factories for setups the first release of this check refused."""
    from stable_baselines3 import A2C, PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.envs import FakeImageEnv, SimpleMultiObsEnv
    from stable_baselines3.common.policies import ActorCriticPolicy
    from stable_baselines3.common.vec_env import (
        DummyVecEnv,
        SubprocVecEnv,
        VecFrameStack,
        VecNormalize,
    )

    short = {"env_kwargs": {"max_episode_steps": 5}}
    if name == "dict observations":
        env = DummyVecEnv([lambda: SimpleMultiObsEnv(random_start=False)] * 2)
        return PPO("MultiInputPolicy", env, n_steps=8, batch_size=8, seed=1, device="cpu")
    if name == "image CNN":
        env = DummyVecEnv([FakeImageEnv, FakeImageEnv])
        return A2C("CnnPolicy", env, n_steps=8, seed=1, device="cpu")
    if name == "normalized, stacked, gSDE":
        env = VecNormalize(make_vec_env("Pendulum-v1", n_envs=3, seed=1, **short), gamma=0.9)
        env = VecFrameStack(env, n_stack=2)
        return PPO("MlpPolicy", env, n_steps=8, batch_size=8, use_sde=True, gamma=0.9, seed=1)
    if name == "subprocess workers":
        env = make_vec_env("CartPole-v1", n_envs=2, seed=1, vec_env_cls=SubprocVecEnv)
        return A2C("MlpPolicy", env, n_steps=8, seed=1, device="cpu")
    if name == "custom policy class":

        class Wide(ActorCriticPolicy):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **{**kwargs, "net_arch": {"pi": [8], "vf": [24, 24]}})

        env = make_vec_env("Pendulum-v1", n_envs=2, seed=1, **short)
        return PPO(Wide, env, n_steps=8, batch_size=8, seed=1, device="cpu")
    if name == "one step rollouts":
        return A2C("MlpPolicy", make_vec_env("CartPole-v1", n_envs=4, seed=1), n_steps=1, seed=1)
    if name == "rewards in the thousands":
        env = DummyVecEnv([big_reward_env, big_reward_env])
        return PPO("MlpPolicy", env, n_steps=16, batch_size=16, seed=1, device="cpu")
    raise AssertionError(name)


SETUPS = (
    "dict observations",
    "image CNN",
    "normalized, stacked, gSDE",
    "subprocess workers",
    "custom policy class",
    "one step rollouts",
    "rewards in the thousands",
)


@pytest.mark.parametrize("name", SETUPS)
def test_wider_setups_pass_and_locate_a_late_reward(name):
    from rewardcheck.sb3 import check_gae

    healthy = check_gae(lambda: build(name))
    assert healthy.ok, healthy
    assert f"SB3 {version('stable-baselines3')}" in healthy.boundary
    assert "outside the tested set" not in healthy.boundary
    t = 0 if name == "one step rollouts" else 3
    broken = check_gae(lambda: build(name), callbacks=[late(t, env=1)])
    assert broken.status == "FAIL" and fails(broken) == [f"env=1 t={t}"], broken


def test_trained_and_reloaded_models_are_checked(tmp_path):
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env

    from rewardcheck.sb3 import check_gae

    def trained():
        model = PPO("MlpPolicy", "CartPole-v1", n_steps=16, batch_size=16, seed=3, device="cpu")
        return model.learn(32)

    report = check_gae(trained)
    assert report.ok, report
    trained().save(tmp_path / "model")

    def reloaded():
        return PPO.load(tmp_path / "model", env=make_vec_env("CartPole-v1"), device="cpu")

    assert check_gae(reloaded).ok
    assert fails(check_gae(reloaded, callbacks=[late(5)])) == ["env=0 t=5"]


def recompute(shift):
    """Edit a reward, then redo GAE the way reward-shaping callbacks do."""
    import torch
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.utils import obs_as_tensor

    class Recompute(BaseCallback):
        def _on_step(self):
            return True

        def _on_rollout_end(self):
            model = self.model
            model.rollout_buffer.rewards[2, 0] += 1.0
            with torch.no_grad():
                final = model.policy.predict_values(obs_as_tensor(model._last_obs, model.device))
            model.rollout_buffer.compute_returns_and_advantage(
                last_values=final + shift, dones=model._last_episode_starts
            )

    return Recompute()


def test_recomputed_gae_is_held_to_the_bootstrap_sb3_used():
    from stable_baselines3 import A2C
    from stable_baselines3.common.env_util import make_vec_env

    from rewardcheck.sb3 import check_gae

    def make_model():
        return A2C("MlpPolicy", make_vec_env("Pendulum-v1", n_envs=2, seed=5), n_steps=8, seed=5)

    assert check_gae(make_model, callbacks=[recompute(0.0)]).ok
    stale = check_gae(make_model, callbacks=[recompute(0.25)])
    assert fails(stale) == ["env=0 t=7", "env=1 t=7"], stale


def test_off_policy_and_custom_advantages_are_unknown():
    from stable_baselines3 import DQN, PPO
    from stable_baselines3.common.buffers import RolloutBuffer

    from rewardcheck.sb3 import check_gae

    class Doubled(RolloutBuffer):
        def compute_returns_and_advantage(self, last_values, dones):
            super().compute_returns_and_advantage(last_values, dones)
            self.advantages *= 2

    def custom():
        model = PPO("MlpPolicy", "CartPole-v1", n_steps=8, batch_size=8, device="cpu")
        model.rollout_buffer.__class__ = Doubled
        return model

    for make_model, word in (
        (custom, "custom advantage"),
        (lambda: DQN("MlpPolicy", "CartPole-v1"), "on-policy"),
    ):
        report = check_gae(make_model)
        assert report.status == "UNKNOWN" and word in str(report), report


def test_untested_release_is_labelled_not_refused(monkeypatch):
    from stable_baselines3 import A2C

    import rewardcheck.sb3 as adapter

    monkeypatch.setattr(adapter, "TESTED", ())
    report = adapter.check_gae(lambda: A2C("MlpPolicy", "CartPole-v1", n_steps=4, device="cpu"))
    assert report.ok and "A2C CPU, release outside the tested set" in report.boundary, report


def test_debug_switch_shows_the_hidden_exception(monkeypatch):
    from stable_baselines3 import A2C
    from stable_baselines3.common.callbacks import BaseCallback

    from rewardcheck.sb3 import check_gae

    class Broken(BaseCallback):
        def _on_step(self):
            raise ValueError("private-sentinel")

    def make_model():
        return A2C("MlpPolicy", "CartPole-v1", n_steps=4, device="cpu")

    quiet = str(check_gae(make_model, callbacks=[Broken()]))
    assert "ERROR" in quiet and "ValueError" in quiet and "REWARDCHECK_DEBUG=1" in quiet
    assert "private-sentinel" not in quiet
    monkeypatch.setenv("REWARDCHECK_DEBUG", "1")
    with pytest.raises(ValueError, match="private-sentinel"):
        check_gae(make_model, callbacks=[Broken()])
