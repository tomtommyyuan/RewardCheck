"""Check privacy and library state in both a cold process and an existing one."""

import random
import subprocess
import sys

import pytest

from rewardcheck.trl import check_grpo

pytestmark = pytest.mark.trl
SECRET = "PRIVATE-EXAMPLE-7913"
BATCH = {SECRET: ["a", "b"]}


@pytest.mark.parametrize("out", [[0, 1], [None, None], "error", {0: 1, 1: 0}, {0, 1}, "mutate"])
def test_no_echo_and_no_silent_reordering(out, tmp_path, monkeypatch, capfd, caplog):
    monkeypatch.chdir(tmp_path)

    def reward(completions, **kwargs):
        if out == "error":
            raise RuntimeError(SECRET)
        if out == "mutate":
            completions.reverse()
            return [0, 1]
        return out

    before = random.getstate()
    report = check_grpo(BATCH, reward=reward, scale_rewards="group")
    assert random.getstate() == before
    assert report.ok == (out == [0, 1]), report
    assert SECRET not in (str(report) + repr(report) + caplog.text + "".join(capfd.readouterr()))
    assert not list(tmp_path.iterdir())


def test_cold_import_and_prior_accelerator(tmp_path):
    program = """
import os, random
from rewardcheck.trl import check_grpo

def check(reward):
    random.seed(42)
    before = random.getstate()
    cache = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    result = check_grpo({"p":["a","b"]},reward=reward,scale_rewards="none")
    assert random.getstate() == before
    assert os.environ.get("TORCHINDUCTOR_CACHE_DIR") == cache
    return result

score = lambda **k:[0,1]
first = check(score)
assert first.ok, first
from accelerate import Accelerator
a = Accelerator(cpu=True,mixed_precision='bf16',gradient_accumulation_steps=7)
for fn in (score, lambda **k:1/0, score):
    result = check(fn)
    assert (result == first if fn is score else result.status == "ERROR")
    assert (a.mixed_precision,a.gradient_accumulation_steps) == ("bf16",7)
"""
    subprocess.run([sys.executable, "-I", "-c", program], check=True, cwd=tmp_path)


def test_near_tie_after_float32_rounding():
    report = check_grpo(
        {"q": ["x", "y", "z"]},
        reward=lambda **k: [100.000003, 100.0, 0.0],
        scale_rewards="group",
        prefer=("q", 0, 1),
    )
    assert report.status == "UNKNOWN"
