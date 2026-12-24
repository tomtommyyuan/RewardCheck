"""Boundary checks on the native TRL path."""

import pytest

from rewardcheck._runner import Unsupported, run
from rewardcheck._text import LIMIT, decode_batch

pytestmark = pytest.mark.trl
GROUPS = {"标题\n": [" 你好", "hi  "], "P": [" 你好", "003\n"]}


def score(completions, **kwargs):
    return [float(a == " 你好") for a in completions]


@pytest.mark.parametrize("seed", [23, 41, 97])
def test_real_cpu_loss_inputs(seed):
    import torch

    state = torch.random.get_rng_state()
    threads = torch.get_num_threads()
    seen = []
    run(GROUPS, [score], "none", lambda tok, b: seen.append(decode_batch(tok, b)), seed=seed)
    assert len(seen) == 1
    assert sorted(seen[0]) == sorted((p, a) for p, rows in GROUPS.items() for a in rows)
    assert torch.equal(state, torch.random.get_rng_state())
    assert torch.get_num_threads() == threads


def test_overlong_or_unsupported():
    for groups, scale in [({"p": ["x" * (LIMIT + 1), "a"]}, "group"), (GROUPS, "median")]:
        with pytest.raises(Unsupported):
            run(groups, [score], scale, lambda *_: None)


def test_parameter_change_is_detected(monkeypatch):
    import torch
    import trl

    original = trl.GRPOTrainer._prepare_inputs

    def changed(self, *args, **kwargs):
        data = original(self, *args, **kwargs)
        with torch.no_grad():
            next(self.model.parameters()).add_(1)
        return data

    monkeypatch.setattr(trl.GRPOTrainer, "_prepare_inputs", changed)
    with pytest.raises(RuntimeError, match="unchanged parameters"):
        run(GROUPS, [score], "none", lambda *_: None)


def test_missing_observer_stops_before_update(monkeypatch):
    import trl

    def bypass(self, *args, **kwargs):
        return next(self.model.parameters()).sum()

    # A missing native boundary still cannot step.
    def miss(self):
        loss = bypass(self)
        loss.backward()
        self.optimizer.step()

    monkeypatch.setattr(trl.GRPOTrainer, "train", miss)
    with pytest.raises(RuntimeError, match="optimizer blocked"):
        run(GROUPS, [score], "none", lambda *_: None)
