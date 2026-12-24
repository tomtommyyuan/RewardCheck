"""Run explicitly in the locked CPU environment with pytest -m trl."""

import hashlib
import inspect
from importlib.metadata import version
from pathlib import Path

import pytest

pytestmark = pytest.mark.trl


@pytest.fixture(scope="module", autouse=True)
def offline():
    with pytest.MonkeyPatch.context() as patch:
        for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
            patch.setenv(name, "1")
        patch.setenv("TOKENIZERS_PARALLELISM", "false")
        patch.setenv("TRL_EXPERIMENTAL_SILENCE", "1")
        yield


@pytest.mark.pinned
def test_pinned_source():
    from trl import GRPOTrainer

    assert version("trl") == "1.20.0"
    source = Path(inspect.getfile(GRPOTrainer)).read_bytes()
    # huggingface/trl @ dd872e1bc0a1adae06d3629913d112ba23f679e2
    expected = "c76ed4ca83902f7c575dc1de63bd573a310624e35876e60657bc5d8dddaac22f"
    assert hashlib.sha256(source).hexdigest() == expected


# The control experiment builds its trainer for the locked releases, so its runs are pinned too.
@pytest.mark.pinned
def test_tiny_batch_preserves_leading_zeros(tmp_path):
    from trl import GRPOTrainer

    from experiments.tiny import make_trainer

    def grader(**kwargs):
        raise AssertionError("Building the batch should not score it")

    groups = {"PA": ["0000", "1111"], "PB": ["1011", "1001"]}
    trainer = make_trainer(GRPOTrainer, groups, [grader], [1], tmp_path, seed=23)
    prompts = ["PB", "PB", "PA", "PA"]
    batch = trainer.rollout_func(prompts, trainer)
    tok = trainer.processing_class
    assert tok.batch_decode(batch["prompt_ids"]) == prompts
    assert tok.batch_decode(batch["completion_ids"], skip_special_tokens=True) == [
        "1011",
        "1001",
        "0000",
        "1111",
    ]
    assert all(row[-1] == tok.eos_token_id != tok.pad_token_id for row in batch["completion_ids"])
    assert batch["logprobs"] is None


def binary_reward(completions, **kwargs):
    return [float(text == "0000") for text in completions]


@pytest.mark.pinned
def test_loss_boundary():
    from experiments.observe import observe

    result = observe({"PA": ["0000", "1111"]}, binary_reward)
    assert dict(result.scores) == {("PA", "0000"): 1.0, ("PA", "1111"): 0.0}
    assert dict(result.advantages) == {("PA", "0000"): 0.5, ("PA", "1111"): -0.5}
    assert result.before == result.after
    assert result.step_attempts == result.global_step == 0


@pytest.mark.pinned
def test_optimizer_guard_without_loss_hook(tmp_path):
    from trl import GRPOTrainer

    from experiments.observe import parameter_hash, run_once
    from experiments.tiny import make_trainer

    # Deliberately use the original compute_loss so only the independent guard can stop us.
    trainer = make_trainer(
        GRPOTrainer, {"PA": ["0000", "1111"]}, [binary_reward], [1], tmp_path, 23
    )
    before = parameter_hash(trainer.model)
    with pytest.raises(RuntimeError, match="Optimizer step blocked"):
        run_once(trainer, [])
    assert trainer.state.global_step == 0
    assert parameter_hash(trainer.model) == before


@pytest.mark.pinned
@pytest.mark.parametrize("seed", [23, 41, 97])
def test_rc01_controls(seed):
    from statistics import mean

    from experiments.rc01 import run_controls

    trials = list(run_controls(seed))
    assert len(trials) == 5
    for trial in trials:
        control, capture, result = trial.control, trial.capture, trial.result
        assert result.status == control["verdict"]
        assert list(result.affected) == control["affected"]
        assert capture.step_attempts == capture.global_step == 0
        assert capture.before == capture.after
        if result.status != "UNKNOWN":
            assert mean(value for _, value in capture.scores) == 0.5625

    clean, fault, reordered, ambiguous, repaired = trials
    assert dict(clean.capture.scores) == dict(repaired.capture.scores)
    assert clean.capture.before == fault.capture.before == repaired.capture.before
    assert dict(fault.capture.advantages) == {
        ("PA", "0000"): -0.5,
        ("PA", "1111"): 0.5,
        ("PB", "1011"): 0.125,
        ("PB", "1001"): -0.125,
    }
    assert fault.result.reason == "first difference at reward"
    assert [key for key, _ in reordered.capture.advantages] == [
        ("PB", "1001"),
        ("PA", "0000"),
        ("PB", "1011"),
        ("PA", "1111"),
    ]
    assert ambiguous.result.reason == "ambiguous identity"


def test_judge_detects_a_downstream_swap_with_unseen_ids():
    from experiments.observe import Capture
    from experiments.rc01 import judge

    rows = [
        {"id": "x", "prompt": "Q", "completion": "a"},
        {"id": "y", "prompt": "Q", "completion": "b"},
    ]
    answers = {"x": {"reward": 0.5, "advantage": -0.25}, "y": {"reward": 1.0, "advantage": 0.25}}
    scores = [(("Q", "a"), 0.5), (("Q", "b"), 1.0)]
    advantages = [(("Q", "b"), -0.25), (("Q", "a"), 0.25)]
    observed = Capture(scores, advantages, "mock", "mock", 0, 0)
    result = judge(rows, answers, observed)
    assert result.reason == "first difference at advantage"
    assert result.affected == ("x", "y")


@pytest.mark.parametrize("bad", [True, None, float("nan"), 0.0])
def test_judge_rejects_a_bad_score_even_when_advantage_is_right(bad):
    from experiments.observe import Capture
    from experiments.rc01 import judge

    key = ("sample", "answer")
    rows = [{"id": "s", "prompt": key[0], "completion": key[1]}]
    answers = {"s": {"reward": 1.0, "advantage": 0.0}}
    observed = Capture([(key, bad)], [(key, 0.0)], "mock", "mock", 0, 0)
    result = judge(rows, answers, observed)
    assert result.status == "FAIL"
    assert result.reason == "first difference at reward"
    assert result.affected == ("s",)


@pytest.mark.pinned
@pytest.mark.parametrize("seed", [23, 41, 97])
def test_zero_weight_monitor_on_pinned_trl(seed):
    from experiments.monitor import compare, ordered_advantages

    plain, monitored = compare(seed)
    assert ordered_advantages(plain) == pytest.approx([1 / 3, 1 / 3, -2 / 3, 0])
    assert ordered_advantages(monitored) == pytest.approx([0.5, 0.5, -0.5, -0.5])


@pytest.mark.pinned
def test_separate_process_offline_report(tmp_path):
    import json
    import os
    import subprocess
    import sys

    # An empty HF cache and a socket tripwire catch accidental requests for model files.
    script = """
import runpy, sys
attempts = []
def offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        attempts.append(event)
        raise RuntimeError(event)
sys.addaudithook(offline)
try:
    runpy.run_module("experiments", run_name="__main__")
finally:
    assert not attempts, attempts
"""
    process = subprocess.run(
        [sys.executable, "-c", script, "--json"],
        cwd=Path(__file__).parents[1],
        env={**os.environ, "HF_HOME": str(tmp_path)},
        check=False,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert process.returncode == 0, process.stderr
    report = json.loads(process.stdout)
    assert report["mean_rewards"] == [0.5625] * 3
    assert report["safety"] == {
        "captures": 7,
        "optimizer_step_attempts": 0,
        "global_steps": 0,
        "unchanged_parameter_hashes": 7,
    }
    assert report["injected_swap"]["a1"]["observed"]["advantage"] == -0.5
    assert "completion'" not in process.stderr
    # Preserve the source-checkout control as an independent baseline for the product.
    snapshot = Path(__file__).parents[1] / "tests/fixtures/rc01_expected.json"
    assert report == json.loads(snapshot.read_text(encoding="utf-8"))
