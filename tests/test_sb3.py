"""Check SB3 with actual CPU rollouts, in its own optional environment."""

import sys
from importlib.metadata import version

import pytest

pytestmark = pytest.mark.sb3


@pytest.mark.pinned
def test_vectorized_cpu_stack():
    from stable_baselines3.common.env_util import make_vec_env

    assert version("stable-baselines3") == "2.7.0"
    assert "trl" not in sys.modules
    env = make_vec_env("CartPole-v1", n_envs=2, seed=23)
    try:
        assert env.reset().shape == (2, 4)
        _, rewards, _, _ = env.step([0, 1])
        assert rewards.tolist() == [1.0, 1.0]
    finally:
        env.close()


@pytest.mark.parametrize("algo,env_name", [("PPO", "Pendulum-v1"), ("A2C", "CartPole-v1")])
@pytest.mark.parametrize("seed", [23, 41, 97])
def test_parallel_rollouts(algo, env_name, seed):
    import gymnasium as gym
    from stable_baselines3 import A2C, PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv

    from rewardcheck.sb3 import check_gae

    ends = set()

    class Adjustment(BaseCallback):
        def _on_step(self):
            for done, info in zip(self.locals["dones"], self.locals["infos"], strict=True):
                if done:
                    ends.add(info["TimeLimit.truncated"])
            return True

        def _on_rollout_end(self):
            self.model.rollout_buffer.rewards[3, 1] -= 0.5

    def make_model():
        env = DummyVecEnv(
            [
                lambda: gym.make(env_name, max_episode_steps=4),
                lambda: gym.make(env_name, max_episode_steps=100),
            ]
        )
        kwargs = {"device": "cpu", "gamma": 0.95, "gae_lambda": 0.81, "n_steps": 64, "seed": seed}
        if algo == "PPO":
            return PPO("MlpPolicy", env, batch_size=32, **kwargs)
        return A2C("MlpPolicy", env, **kwargs)

    report = check_gae(make_model, callbacks=[Adjustment()])
    assert report.status == "FAIL", report
    assert [f.position for f in report.findings if f.status == "FAIL"] == ["env=1 t=3"]
    assert True in ends
    if algo == "A2C":
        assert False in ends
    repaired = check_gae(make_model)
    assert repaired.ok, repaired


@pytest.mark.pinned
def test_pinned_sources():
    import hashlib
    from pathlib import Path

    import stable_baselines3 as sb3

    common = Path(sb3.__file__).parent / "common"
    for module, sha in {
        "on_policy_algorithm.py": "2c3dd8d54fa8f9965fd2637377e346216d386053bce1fd68a613707efe5d1ae6",
        "buffers.py": "344d56bbf6f68786b621c59357c5e143ea62bdd2c5de97dcfb15acd229d90477",
    }.items():
        assert hashlib.sha256((common / module).read_bytes()).hexdigest() == sha
