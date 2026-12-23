"""Adversarial tests of the public, owned-model boundary."""

import random

import pytest

pytestmark = pytest.mark.sb3


def test_observer_missed_rollout_protected(monkeypatch):
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CallbackList

    from rewardcheck.sb3 import check_gae

    model = PPO("MlpPolicy", "CartPole-v1", device="cpu", n_steps=4, batch_size=4, seed=4)
    snapshot = {k: v.clone() for k, v in model.policy.state_dict().items()}
    monkeypatch.setattr(CallbackList, "on_rollout_end", lambda self: None)
    report = check_gae(lambda: model)
    assert report.status == "ERROR", report
    assert not model.policy.optimizer.state
    assert all(v.equal(snapshot[k]) for k, v in model.policy.state_dict().items())


def test_rng_isolation():
    import numpy as np
    import torch
    from stable_baselines3 import A2C

    from rewardcheck.sb3 import check_gae

    if torch.backends.mps.is_available():
        mps = torch.mps.get_rng_state()
    state = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
    report = check_gae(lambda: A2C("MlpPolicy", "CartPole-v1", seed=100, device="cpu", n_steps=7))
    assert report.ok
    assert state[0] == random.getstate()
    np.testing.assert_array_equal(state[1][1], np.random.get_state()[1])
    assert torch.equal(state[2], torch.random.get_rng_state())
    if torch.backends.mps.is_available():
        assert torch.equal(mps, torch.mps.get_rng_state())


@pytest.mark.parametrize("raise_error", [True, False])
def test_callback_exit_cannot_pass_or_leak(raise_error, monkeypatch):
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    from rewardcheck.sb3 import check_gae

    model = PPO("MlpPolicy", "CartPole-v1", seed=41, device="cpu", n_steps=4, batch_size=4)
    closed = []
    close = model.env.close
    monkeypatch.setattr(model.env, "close", lambda: (closed.append(True), close()))

    class Early(BaseCallback):
        def _on_step(self):
            if raise_error:
                raise RuntimeError("private-sentinel")
            return False

    report = check_gae(lambda: model, callbacks=[Early()])
    assert report.status == "ERROR"
    assert "private-sentinel" not in repr(report)
    assert closed == [True] and not model.policy.optimizer.state


def test_secondary_optimizer_is_blocked():
    import torch
    from stable_baselines3 import A2C
    from stable_baselines3.common.callbacks import BaseCallback

    from rewardcheck.sb3 import check_gae

    class Update(BaseCallback):
        def _on_step(self):
            param.grad = torch.ones_like(param)
            torch.optim.SGD([param], lr=0.01).step()
            return True

    model = A2C("MlpPolicy", "CartPole-v1", device="cpu")
    param = next(model.policy.parameters())
    before = param.detach().clone()
    assert check_gae(lambda: model, callbacks=[Update()]).status == "ERROR"
    assert torch.equal(before, param)


def test_changed_environment_does_not_pass(monkeypatch):
    from stable_baselines3 import A2C
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env

    from rewardcheck.sb3 import check_gae

    fresh = make_vec_env("CartPole-v1")
    closed = []
    close = fresh.close
    monkeypatch.setattr(fresh, "close", lambda: (closed.append(True), close()))

    class Change(BaseCallback):
        def _on_step(self):
            return True

        def _on_rollout_end(self):
            self.model.set_env(fresh)

    report = check_gae(lambda: A2C("MlpPolicy", "CartPole-v1", device="cpu"), callbacks=[Change()])
    assert report.status == "UNKNOWN"
    assert closed == [True]


def test_reused_callback_and_wrapped_cleanup(monkeypatch):
    from stable_baselines3 import A2C
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import VecNormalize

    from rewardcheck.sb3 import check_gae

    class Wrap(BaseCallback):
        def _on_step(self):
            return True

        def _on_rollout_end(self):
            self.model.set_env(VecNormalize(self.model.get_env()))

    model = A2C("MlpPolicy", "CartPole-v1", device="cpu")
    closed = []
    close = model.env.close
    monkeypatch.setattr(model.env, "close", lambda: (closed.append(True), close()))
    callback = Wrap()
    assert check_gae(lambda: model, callbacks=[callback]).status == "UNKNOWN"
    assert closed == [True]
    assert "fresh callbacks" in str(check_gae(lambda: model, callbacks=[callback]))


def test_cleanup_is_inside_guard(monkeypatch):
    import torch
    from stable_baselines3 import A2C

    from rewardcheck.sb3 import check_gae

    model = A2C("MlpPolicy", "CartPole-v1", device="cpu")
    param = next(model.policy.parameters())
    before = param.detach().clone()
    close = model.env.close

    def update():
        close()
        param.grad = torch.ones_like(param)
        model.policy.optimizer.step()

    monkeypatch.setattr(model.env, "close", update)
    assert check_gae(lambda: model).status == "ERROR"
    assert torch.equal(before, param)


@pytest.mark.parametrize("stale", [True, False])
def test_cleanup_cannot_create_or_erase_a_real_violation(monkeypatch, stale):
    from stable_baselines3 import A2C
    from stable_baselines3.common.callbacks import BaseCallback

    from rewardcheck.sb3 import check_gae

    model = A2C("MlpPolicy", "CartPole-v1", seed=23, n_steps=8, device="cpu")
    close = model.env.close

    class Bonus(BaseCallback):
        def _on_step(self):
            return True

        def _on_rollout_end(self):
            if stale:
                self.model.rollout_buffer.rewards[1, 0] += 10

    def change_after_capture():
        close()
        model.rollout_buffer.rewards[1, 0] += -10 if stale else 10

    monkeypatch.setattr(model.env, "close", change_after_capture)
    result = check_gae(lambda: model, callbacks=[Bonus()])
    assert result.status == ("FAIL" if stale else "PASS"), result
