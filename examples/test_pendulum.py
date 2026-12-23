"""Run with python -m pytest -q -s examples/test_pendulum.py."""

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from rewardcheck.sb3 import check_gae


def make_model(seed=23):
    return PPO(
        "MlpPolicy",
        "Pendulum-v1",
        seed=seed,
        n_steps=8,
        batch_size=8,
        gamma=0.9,
        gae_lambda=0.8,
        device="cpu",
    )


class Bonus(BaseCallback):
    def __init__(self, *, late=False):
        super().__init__()
        self.late = late

    def _on_step(self):
        if not self.late and self.n_calls == 7:
            self.locals["rewards"][0] += 1
        return True

    def _on_rollout_end(self):
        if self.late:  # GAE was already computed.
            self.model.rollout_buffer.rewards[6, 0] += 1


def test_reward_order():
    late = check_gae(make_model, callbacks=[Bonus(late=True)])
    print(late)
    assert late.status == "FAIL"
    assert [f.position for f in late.findings if f.status == "FAIL"] == ["env=0 t=6"]

    for seed in (23, 41):
        fixed = check_gae(lambda seed=seed: make_model(seed), callbacks=[Bonus()])
        print(fixed)
        assert fixed.ok, fixed
