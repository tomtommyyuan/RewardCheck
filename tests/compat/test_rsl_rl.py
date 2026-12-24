"""rsl_rl's own OnPolicyRunner and PPO on CPU, stopped before the first update.

rsl_rl marks the step that ended an episode, folds the time-limit bootstrap into the reward
and keeps only standardized advantages, so the raw signal is returns - values.
"""

from hashlib import sha256
from importlib.metadata import version

import pytest

pytestmark = pytest.mark.compat


class Stop(Exception):
    pass


def make_runner(num_envs, steps, seed):
    import torch
    from rsl_rl.env import VecEnv
    from rsl_rl.runners import OnPolicyRunner
    from tensordict import TensorDict

    class Env(VecEnv):
        """Random observations and rewards. Odd environments time out, even ones terminate."""

        def __init__(self):
            self.num_envs, self.num_actions, self.max_episode_length = num_envs, 2, 7
            self.episode_length_buf = torch.arange(num_envs) % 7  # staggered endings
            self.device, self.cfg = "cpu", {}

        def get_observations(self):
            return TensorDict({"policy": torch.randn(num_envs, 5)}, batch_size=[num_envs])

        def step(self, actions):
            self.episode_length_buf += 1
            dones = self.episode_length_buf >= self.max_episode_length
            self.episode_length_buf[dones] = 0
            time_outs = dones & (torch.arange(num_envs) % 2 == 1)
            extras = {"time_outs": time_outs.float()}
            return self.get_observations(), torch.randn(num_envs), dones.float(), extras

    model = {"class_name": "MLPModel", "hidden_dims": [32, 32], "activation": "elu"}
    cfg = {
        "num_steps_per_env": steps,
        "save_interval": 100,
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
        "algorithm": {"class_name": "PPO", "num_learning_epochs": 2, "num_mini_batches": 2},
        "actor": {**model, "distribution_cfg": {"class_name": "GaussianDistribution"}},
        "critic": model,
    }
    torch.manual_seed(seed)
    return OnPolicyRunner(Env(), cfg, log_dir=None, device="cpu")


def first_rollout(runner, edit=None):
    """The whole integration: wrap compute_returns, read the storage, stop before update()."""
    seen = {}
    original = runner.alg.compute_returns

    def compute_returns(obs):
        original(obs)
        st = runner.alg.storage
        if edit:
            st.rewards[edit] += 1.0  # a bonus applied after the returns were computed
        seen.update(rewards=st.rewards, values=st.values, returns=st.returns, dones=st.dones)
        seen.update(last_values=runner.alg.critic(obs), stored=st.advantages)
        raise Stop

    runner.alg.compute_returns = compute_returns
    with pytest.raises(Stop):
        runner.learn(1)
    return seen


def digest(runner):
    h = sha256()
    for module in (runner.alg.actor, runner.alg.critic):
        for p in module.parameters():
            h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


def check(runner, seen, **swap):
    from rewardcheck.gae import check_arrays

    kwargs = {k: v for k, v in seen.items() if k != "stored"} | swap
    return check_arrays(
        **kwargs,
        gamma=runner.alg.gamma,
        gae_lambda=runner.alg.lam,
        source=f"rsl_rl {version('rsl-rl-lib')} PPO before update",
    )


@pytest.mark.parametrize("num_envs,steps", [(4, 24), (512, 24)])
def test_first_rollout_is_consistent_and_a_late_bonus_is_located(num_envs, steps):
    runner = make_runner(num_envs, steps, seed=1)
    before = digest(runner)
    seen = first_rollout(runner)
    report = check(runner, seen)
    assert report.ok, report
    assert f"steps={steps}, envs={num_envs}" in report.boundary
    assert seen["dones"].sum() > 0 and before == digest(runner)

    t, env = steps // 2, num_envs // 3
    late = check(runner, first_rollout(make_runner(num_envs, steps, seed=1), edit=(t, env)))
    assert [f.position for f in late.findings if f.status == "FAIL"] == [f"env={env} t={t}"]


def test_stored_advantages_are_standardized_and_the_report_says_so():
    runner = make_runner(8, 24, seed=2)
    seen = first_rollout(runner)
    swapped = {"returns": None, "advantages": seen["stored"]}
    report = check(runner, seen, **swapped)
    assert report.status == "FAIL" and "standardized" in report.note


def test_reading_dones_as_episode_starts_is_caught_and_explained():
    runner = make_runner(8, 24, seed=3)
    seen = first_rollout(runner)
    zeros = [0.0] * 8
    report = check(runner, seen, dones=None, episode_starts=seen["dones"], last_dones=zeros)
    assert report.status == "FAIL" and "pass dones" in report.note
