"""One disposable CPU trainer. Keep torch/TRL off the base import path."""

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
from tempfile import TemporaryDirectory
from typing import Any

from ._state import preserve_state
from ._text import rollout, tokenizer


class Unsupported(Exception):
    """No evidence for this configuration."""


@contextmanager
def _isolate(seed: int) -> Iterator[None]:
    import torch
    from accelerate.state import AcceleratorState, GradientState, PartialState

    # Accelerate shares these dictionaries across every instance in the process.
    classes = (AcceleratorState, PartialState, GradientState)
    previous = [(cls._shared_state, dict(cls._shared_state)) for cls in classes]
    threads = torch.get_num_threads()
    log = logging.getLogger("trl.trainer.grpo_trainer")
    old_level = log.level
    try:
        for shared, _ in previous:
            shared.clear()
        log.setLevel(logging.ERROR)  # all-None warning can include an entire completion
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        yield
    finally:
        for shared, saved in previous:
            shared.clear()
            shared.update(saved)
        log.setLevel(old_level)
        torch.set_num_threads(threads)


def _digest(model: Any) -> str:
    h = sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@preserve_state()
def run(
    groups: dict[str, list[str]],
    graders: list[Callable[..., Any]],
    scale: str,
    receive: Callable[[Any, dict[str, Any]], None],
    seed: int = 23,
) -> str:
    """Deliver actual inputs to receive exactly once, returning initial-parameter digest."""
    if (
        scale not in ("none", "group")
        or version("trl") != "1.20.0"
        or version("transformers") != "5.27.1"
    ):
        raise Unsupported
    if any(len(t.encode()) > 512 for p, answers in groups.items() for t in (p, *answers)):
        raise Unsupported

    import torch
    from datasets import Dataset
    from transformers import GPT2Config, GPT2LMHeadModel
    from trl import GRPOConfig, GRPOTrainer

    class AtLoss(Exception):
        pass

    class Inspect(GRPOTrainer):  # type: ignore[misc]
        def compute_loss(self, model: Any, inputs: dict[str, Any], **kwargs: Any) -> None:
            receive(self.processing_class, inputs)
            raise AtLoss

    attempts = 0

    def block(*args: Any) -> None:
        nonlocal attempts
        attempts += 1
        raise RuntimeError("optimizer blocked")

    with _isolate(seed), TemporaryDirectory() as directory:
        tok = tokenizer()
        model = GPT2LMHeadModel(
            GPT2Config(
                vocab_size=len(tok),
                n_layer=1,
                n_head=1,
                n_embd=16,
                n_positions=1025,
                bos_token_id=tok.eos_token_id,
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id,
            )
        )
        size = len(next(iter(groups.values())))
        weights = [1.0] + [0.0] * (len(graders) - 1)
        config = GRPOConfig(
            output_dir=directory,
            seed=seed,
            use_cpu=True,
            bf16=False,
            fp16=False,
            activation_checkpointing=False,
            dataloader_pin_memory=False,
            pad_to_multiple_of=None,
            per_device_train_batch_size=size * len(groups),
            num_generations=size,
            max_completion_length=513,
            steps_per_generation=1,
            gradient_accumulation_steps=1,
            num_iterations=1,
            max_steps=1,
            beta=0.0,
            loss_type="grpo",
            scale_rewards=scale,
            multi_objective_aggregation="sum_then_normalize",
            reward_weights=weights,
            report_to="none",
            save_strategy="no",
            disable_tqdm=True,
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        trainer = Inspect(
            model=model,
            args=config,
            train_dataset=Dataset.from_dict({"prompt": list(groups)}),
            processing_class=tok,
            rollout_func=rollout(groups, tok),
            reward_funcs=graders,
            optimizers=(optimizer, None),
        )
        if not (
            trainer.accelerator.device.type == "cpu"
            and trainer.accelerator.num_processes == 1
            and trainer.scale_rewards == scale
            and trainer.num_generations == size
            and trainer.reward_weights.tolist() == weights
            and trainer.beta == 0
            and trainer.loss_type == "grpo"
            and trainer.multi_objective_aggregation == "sum_then_normalize"
        ):
            raise Unsupported
        before = _digest(model)
        guard = optimizer.register_step_pre_hook(block)
        try:
            trainer.train()
        except AtLoss:
            pass
        else:
            raise RuntimeError("missing loss boundary")
        finally:
            guard.remove()
        if attempts or trainer.state.global_step or before != _digest(model):
            raise RuntimeError("unable to verify unchanged parameters")
        return before
