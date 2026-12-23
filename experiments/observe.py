"""Observe TRL's actual loss inputs, without computing an update."""

from dataclasses import dataclass
from hashlib import sha256
from tempfile import TemporaryDirectory

from trl import GRPOTrainer

from .tiny import make_trainer

Key = tuple[str, str]  # prompt, completion (kept in memory only)


@dataclass(frozen=True)
class Capture:
    scores: list[tuple[Key, float | None]]
    advantages: list[tuple[Key, float]]
    before: str
    after: str
    step_attempts: int
    global_step: int


def parameter_hash(model):
    digest = sha256()
    for name, param in model.named_parameters():
        digest.update(name.encode())
        digest.update(param.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class _Captured(Exception):
    """The only successful exit from the native training loop."""


class StopAtLoss(GRPOTrainer):
    def compute_loss(self, model, inputs, **kwargs):
        # All prompts are one token, all answers one token followed by EOS.
        # Decode from the actual batch. Never use the mask to recover identity.
        tok = self.processing_class
        rows = []
        fields = ("prompt_ids", "prompt_mask", "completion_ids", "completion_mask", "advantages")
        columns = [inputs[name].detach().cpu().tolist() for name in fields]
        for prompt, prompt_mask, answer, mask, advantage in zip(*columns, strict=True):
            if len(prompt) != 1 or len(answer) != 2 or answer[-1] != tok.eos_token_id:
                raise RuntimeError("Unexpected token layout")
            if prompt_mask != [1] or mask != [1, 1]:
                raise RuntimeError("Unexpected prompt or completion mask")
            key = (tok.decode(prompt), tok.decode(answer[:-1]))
            rows.append((key, advantage))
        raise _Captured(rows)


def run_once(trainer, scores):
    """An independent optimizer guard also covers a missed loss hook."""
    attempts = 0

    def refuse_step(*args):
        nonlocal attempts
        attempts += 1
        raise RuntimeError("Optimizer step blocked: loss hook was bypassed")

    before = parameter_hash(trainer.model)
    guard = trainer.optimizer.register_step_pre_hook(refuse_step)
    try:
        trainer.train()
    except _Captured as captured:
        advantages = captured.args[0]
    else:
        raise RuntimeError("Training returned without reaching the loss boundary")
    finally:
        guard.remove()
    after = parameter_hash(trainer.model)
    if attempts or trainer.state.global_step or before != after:
        raise RuntimeError("Could not verify zero updates")
    if not advantages or len(advantages) != len(scores):
        raise RuntimeError("Missing or repeated scoring callback")
    return Capture(scores, advantages, before, after, attempts, trainer.state.global_step)


def observe(groups, grader, *, seed=23, monitor=None):
    scores = []

    def recorded(prompts, completions, **kwargs):
        keys = list(zip(prompts, completions, strict=True))
        rewards = grader(prompts=prompts, completions=completions, **kwargs)
        scores.extend(zip(keys, rewards, strict=True))
        return rewards

    graders, weights = [recorded], [1.0]
    if monitor is not None:
        graders.append(monitor)
        weights.append(0.0)
    with TemporaryDirectory() as output_dir:
        trainer = make_trainer(StopAtLoss, groups, graders, weights, output_dir, seed)
        return run_once(trainer, scores)
