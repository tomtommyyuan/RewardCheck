"""One fixed batch of text completions through a fresh CPU GRPOTrainer."""

import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
from trl import GRPOConfig


def make_tokenizer(groups):
    words = ["<pad>", "<eos>", "<unk>", *groups]
    words.extend(answer for answers in groups.values() for answer in answers)
    vocab = {word: i for i, word in enumerate(dict.fromkeys(words))}
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
    )


def fixed_rollout(groups, tokenizer):
    """TRL repeats each prompt. Follow the sampler's order, not file order."""

    def rollout(prompts, trainer):
        remaining = {p: iter(answers) for p, answers in groups.items()}
        answers = [next(remaining[p]) for p in prompts]
        encode = tokenizer.convert_tokens_to_ids
        return {
            "prompt_ids": [[encode(p)] for p in prompts],
            "completion_ids": [[encode(a), tokenizer.eos_token_id] for a in answers],
            "logprobs": None,
        }

    return rollout


def make_trainer(trainer_cls, groups, graders, weights, output_dir, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    tokenizer = make_tokenizer(groups)
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(tokenizer),
            n_layer=1,
            n_head=1,
            n_embd=16,
            n_positions=32,
            bos_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    )
    size = len(next(iter(groups.values())))
    if size < 2 or any(len(group) != size for group in groups.values()):
        raise ValueError("Expected complete groups of the same size")
    config = GRPOConfig(
        output_dir=str(output_dir),
        seed=seed,
        use_cpu=True,
        bf16=False,
        fp16=False,
        activation_checkpointing=False,
        dataloader_pin_memory=False,
        pad_to_multiple_of=None,
        per_device_train_batch_size=len(groups) * size,
        num_generations=size,
        max_completion_length=4,
        steps_per_generation=1,
        gradient_accumulation_steps=1,
        num_iterations=1,
        max_steps=1,
        beta=0.0,
        loss_type="grpo",
        scale_rewards="none",
        multi_objective_aggregation="sum_then_normalize",
        reward_weights=weights,
        report_to="none",
        save_strategy="no",
        disable_tqdm=True,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    trainer = trainer_cls(
        model=model,
        args=config,
        train_dataset=Dataset.from_dict({"prompt": list(groups)}),
        processing_class=tokenizer,
        rollout_func=fixed_rollout(groups, tokenizer),
        reward_funcs=graders,
        optimizers=(optimizer, None),
    )
    if trainer.accelerator.device.type != "cpu" or trainer.accelerator.num_processes != 1:
        raise RuntimeError("This experiment requires one CPU process")
    return trainer
