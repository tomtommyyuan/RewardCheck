"""Models that RL Baselines3 Zoo builds from its published hyperparameters, checked unmodified.

Needs rl_zoo3 and sb3-contrib with the Box2D, MuJoCo, Atari, PyBullet and MiniGrid environments.
"""

import argparse
import contextlib
import io
from pathlib import Path

import pytest

pytestmark = pytest.mark.compat
# How many configs this lane must find per algorithm. A missing environment package shrinks
# the sweep silently, this count makes that visible.
ALGOS = {"ppo": 38, "a2c": 22, "ppo_lstm": 24, "trpo": 23}
ATARI = ("PongNoFrameskip-v4", "BreakoutNoFrameskip-v4")  # stand in for the shared atari entry
# Gymnasium 1.x registers these mujoco-py tasks but can no longer build them.
MOVED = ("HumanoidStandup-v2", "InvertedDoublePendulum-v2", "InvertedPendulum-v2", "Reacher-v2")


def configs():
    try:
        import gymnasium as gym
        import rl_zoo3
        import rl_zoo3.import_envs
        import yaml
    except ImportError:  # another lane is only collecting this file
        return [("ppo", "CartPole-v1")]
    found = []
    for algo in ALGOS:
        path = Path(rl_zoo3.__file__).parent / "hyperparams" / f"{algo}.yml"
        table = yaml.safe_load(path.read_text())
        names = [name for name in table if name in gym.registry and name not in MOVED]
        names += [name for name in ATARI if "atari" in table and name in gym.registry]
        found += [(algo, name) for name in names]
    return found


@pytest.fixture(autouse=True)
def plain_lstm_kernels():
    """torch 2.16.0 on macOS arm64 cannot build some oneDNN LSTM kernels, in plain SB3 too."""
    import torch

    with torch.backends.mkldnn.flags(enabled=False):
        yield


def late():
    """Add a reward after SB3 has computed GAE and remember where."""
    from stable_baselines3.common.callbacks import BaseCallback

    class Late(BaseCallback):
        position = ""

        def _on_step(self):
            return True

        def _on_rollout_end(self):
            buffer = self.model.rollout_buffer
            t = min(6, buffer.buffer_size - 1)
            buffer.rewards[t, 0] += 1.0
            self.position = f"env=0 t={t}"

    return Late()


def located(make_model):
    from rewardcheck.sb3 import check_gae

    healthy = check_gae(make_model)
    assert healthy.ok, healthy
    callback = late()
    broken = check_gae(make_model, callbacks=[callback])
    assert [f.position for f in broken.findings if f.status == "FAIL"] == [callback.position]
    return healthy


def test_the_lane_finds_every_runnable_config():
    found = configs()
    assert {algo: sum(a == algo for a, _ in found) for algo in ALGOS} == ALGOS


@pytest.mark.parametrize("algo,env_id", configs())
def test_zoo_config_passes_and_locates_a_late_reward(algo, env_id, tmp_path):
    from rl_zoo3.exp_manager import ExperimentManager

    def make_model():
        manager = ExperimentManager(
            argparse.Namespace(),
            algo,
            env_id,
            str(tmp_path),
            eval_freq=-1,
            save_freq=-1,
            seed=7,
            verbose=0,
            device="cpu",
            vec_env_type="dummy",
            show_progress=False,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            model, _ = manager.setup_experiment()
        return model

    located(make_model)


def test_invalid_action_masking():
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.envs import InvalidActionEnvDiscrete

    def make_model():
        env = InvalidActionEnvDiscrete(dim=20, n_invalid_actions=5)
        return MaskablePPO("MlpPolicy", env, n_steps=16, batch_size=16, seed=1, device="cpu")

    assert "MaskablePPO" in located(make_model).boundary
