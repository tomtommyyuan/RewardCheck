"""OpenRLHF's experience maker, loaded from a source checkout without ray or deepspeed.

OPENRLHF_DIR is a checkout that contains the uniform-group fix (OpenRLHF #1383) and
OPENRLHF_OLD_DIR the commit just before it, where identical rewards became advantages near 1.
"""

import ast
import importlib.util
import logging
import os
import sys
import types
import typing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from rewardcheck import gae, grpo

pytestmark = pytest.mark.compat
SIZE, GROUPS, WIDTH = 6, 5, 4
PACKAGE = "openrlhf.trainer.ppo_utils"
# estimator: what it claims to compute, in the words of grpo.check_arrays
RULES = {
    "group_norm": {"scale": "group", "eps": 1e-9},
    "dr_grpo": {"scale": "none", "eps": 0.0},
    "rloo": {"scale": "none", "eps": 0.0, "baseline": "leave_one_out"},
}


def load(tree):
    """The real experience maker of one checkout. The cluster side it never calls is stubbed."""
    import torch
    import torch.nn.functional as F

    root = Path(tree) / "openrlhf"
    helpers = types.ModuleType("openrlhf.models.utils")
    scope = {"torch": torch, "F": F, **vars(typing)}
    wanted = ("compute_reward", "masked_mean", "compute_approx_kl")
    for node in ast.parse((root / "models" / "utils.py").read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:  # the module needs deepspeed
            code = compile(ast.Module([node], []), "openrlhf/models/utils.py", "exec")
            exec(code, scope)  # noqa: S102 - three pure functions from the pinned checkout
            setattr(helpers, node.name, scope[node.name])
    names = ("openrlhf", "openrlhf.models", "openrlhf.trainer", PACKAGE, "openrlhf.trainer.ray")
    names += ("openrlhf.trainer.ray.launcher", "openrlhf.utils", "openrlhf.utils.utils")
    names += ("openrlhf.utils.logging_utils", "openrlhf.utils.seqlen_balancing")
    stubs = {name: MagicMock() for name in names}
    stubs["openrlhf.utils.logging_utils"].init_logger = logging.getLogger
    stubs.update({"ray": types.ModuleType("ray"), "openrlhf.models.utils": helpers})
    with patch.dict(sys.modules, stubs):
        for name in ("experience", "length_penalty", "experience_maker"):
            path = root / "trainer" / "ppo_utils" / f"{name}.py"
            spec = importlib.util.spec_from_file_location(f"{PACKAGE}.{name}", path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
        return module, sys.modules[f"{PACKAGE}.experience"].Experience


def batch(seed, uniform=None):
    """Shuffled samples, groups are blocks of SIZE in the original prompt order."""
    import torch

    gen = torch.Generator().manual_seed(seed)
    count = SIZE * GROUPS
    rewards = torch.rand(count, generator=gen) * 2 - 0.5
    if uniform is not None:
        rewards[:SIZE] = uniform
    index = torch.randperm(count, generator=gen).tolist()
    lengths = torch.randint(1, WIDTH + 1, (count,), generator=gen)
    mask = torch.arange(WIDTH)[None, :] >= (WIDTH - lengths)[:, None]  # responses end the row
    return rewards[index], index, mask


def advantages(tree, estimator, rewards, index, mask):
    import torch

    module, experience_class = load(tree)
    count, width = mask.shape
    experience = experience_class(
        sequences=torch.zeros((count, width + 1), dtype=torch.long),
        attention_mask=torch.ones((count, width + 1), dtype=torch.long),
        action_mask=mask,
        kl=torch.zeros((count, width)),
        rewards=rewards.clone(),
        index=index,
    )
    maker = object.__new__(module.RemoteExperienceMaker)
    shaping = SimpleNamespace(
        overlong_buffer_len=None, stop_properly_penalty_coef=None, clip_range=None
    )
    maker.strategy = SimpleNamespace(
        args=SimpleNamespace(
            rollout=SimpleNamespace(n_samples_per_prompt=SIZE),
            algo=SimpleNamespace(advantage=SimpleNamespace(estimator=estimator, gamma=1.0)),
            reward=shaping,
        )
    )
    maker.kl_ctl = SimpleNamespace(value=0.0)
    maker.advantage_estimator = estimator
    (result,) = maker.compute_advantages_and_returns([experience])
    return result.advantages


@pytest.mark.parametrize("estimator", RULES)
def test_group_estimators(estimator):
    rewards, index, mask = batch(1)
    stored = advantages(os.environ["OPENRLHF_DIR"], estimator, rewards, index, mask)
    groups = [i // SIZE for i in index]
    common = {"rewards": rewards, "mask": mask, "groups": groups, "source": f"OpenRLHF {estimator}"}
    report = grpo.check_arrays(advantages=stored, **common, **RULES[estimator])
    assert report.ok and "30 advantages match" in str(report), report
    consecutive = grpo.check_arrays(
        advantages=stored, **{**common, "groups": SIZE}, **RULES[estimator]
    )
    assert consecutive.status == "FAIL"  # the batch is shuffled, blocks of six are not the groups
    for other, rule in RULES.items():
        if other != estimator:
            assert grpo.check_arrays(advantages=stored, **common, **rule).status == "FAIL"


def test_batch_mean_baseline():
    rewards, index, mask = batch(2)
    stored = advantages(os.environ["OPENRLHF_DIR"], "flash_reinforce", rewards, index, mask)
    common = {"rewards": rewards, "advantages": stored, "mask": mask, "scale": "none", "eps": 0.0}
    assert grpo.check_arrays(**common, groups=len(index)).ok
    assert grpo.check_arrays(**common, groups=[i // SIZE for i in index]).status == "FAIL"


def test_the_uniform_group_defect_is_caught_before_its_fix():
    rewards, index, mask = batch(3, uniform=0.3)
    groups = [i // SIZE for i in index]
    flat = [row for row, group in enumerate(groups) if group == 0]
    said = {"rewards": rewards, "mask": mask, "groups": groups, **RULES["group_norm"]}

    stored = advantages(os.environ["OPENRLHF_OLD_DIR"], "group_norm", rewards, index, mask)
    assert stored[flat].abs().max() > 0.1  # six identical rewards turned into a training signal
    report = grpo.check_arrays(advantages=stored, **said)
    assert report.status == "FAIL" and "identical rewards" in str(report), report
    assert {f.position for f in report.findings} <= {f"group=0 sample={row}" for row in flat}

    fixed = advantages(os.environ["OPENRLHF_DIR"], "group_norm", rewards, index, mask)
    assert not fixed[flat].any()
    assert grpo.check_arrays(advantages=fixed, **said).ok


def test_token_level_gae():
    import torch

    module, _ = load(os.environ["OPENRLHF_DIR"])
    gen = torch.Generator().manual_seed(4)
    rows, width, gamma, lam = 8, 9, 0.99, 0.95
    rewards = torch.rand(rows, width, generator=gen) - 0.5
    values = torch.rand(rows, width, generator=gen) - 0.5
    mask = torch.rand(rows, width, generator=gen) > 0.3  # observation tokens are scattered
    mask[:, 0] = True
    last = torch.tensor([int(row.nonzero()[-1]) for row in mask])
    ends = torch.zeros(rows, width)
    ends[torch.arange(rows), last] = 1.0
    maker = object.__new__(module.RemoteExperienceMaker)
    stored, returns = maker.get_advantages_and_returns(values, rewards, mask, gamma, lam)
    said = {"gamma": gamma, "gae_lambda": lam, "dones": ends, "mask": mask, "time_major": False}
    common = {"rewards": rewards, "values": values, **said, "source": "OpenRLHF gae"}
    assert gae.check_arrays(advantages=stored, **common).ok
    assert gae.check_arrays(returns=returns, **common).ok
    late = rewards.clone()
    row, token = 3, int(mask[3].nonzero()[1])
    late[row, token] += 0.25
    edited = gae.check_arrays(advantages=stored, **{**common, "rewards": late})
    assert [f.position for f in edited.findings if f.status == "FAIL"] == [f"env={row} t={token}"]
