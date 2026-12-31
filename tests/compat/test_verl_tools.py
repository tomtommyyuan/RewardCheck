"""verl's tool agent loop and the policy loss of its Megatron actor, around verl #2543.

VERL_TOOLS_DIR is a checkout with the fix and VERL_TOOLS_OLD_DIR its parent. The parent masks
the policy loss with the attention mask, which also covers the tool results the model read.
The agent loop, its padding and the slices of the loss run as upstream wrote them. A scripted
model and tool emit token IDs that never repeat, so an ID names the message it came from.
"""

import ast
import asyncio
import contextlib
import itertools
import os
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from rewardcheck.supervision import Span, check_tokens

pytestmark = pytest.mark.compat
LOOP = "verl/experimental/agent_loop"
ACTOR = "verl/workers/actor/megatron_actor.py"
REQUIRED = ("membership", "label_alignment")
PROMPT, RESPONSE = 8, 40  # prompt_length and response_length of the rollout config
PREFIX = 3  # tokens of the empty system prompt, which the loop cuts off every tool message
TOOL, DIRECT = (5, [4, 6, 5]), (3, [6])  # prompt tokens, then generated, tool, generated, ...


def definition(path, name):
    tree = ast.parse(Path(path).read_text())
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef)
    (node,) = [n for n in ast.walk(tree) if isinstance(n, kinds) and n.name == name]
    return node


def function(path, name, **scope):
    """One function of a pinned checkout, without its module, its decorators and its hints."""
    node = definition(path, name)
    node.decorator_list, node.returns = [], None
    for argument in node.args.args:
        argument.annotation = None
    code = compile(ast.Module([node], []), str(path), "exec")
    exec(code, scope)  # noqa: S102 - one function from the pinned checkout
    return scope[name]


def assignments(path, name, wanted):
    """The top-level assignments to some variables of one upstream function, as source lines."""
    lines = []
    for statement in definition(path, name).body:
        target = statement.targets[0] if isinstance(statement, ast.Assign) else None
        while isinstance(target, ast.Subscript):
            target = target.value
        if getattr(target, "id", None) in wanted:
            lines.append(ast.unparse(statement))
    return lines


@cache
def upstream(tree):
    """The loop, its padding, the keys an update keeps and the slices of the loss."""
    import numpy as np
    import torch
    from tensordict import TensorDict

    def output(**fields):  # AgentLoopOutput without pydantic, only its metrics need a method
        return SimpleNamespace(**{**fields, "metrics": SimpleNamespace(model_dump=dict)})

    quiet = {"simple_timer": lambda *args: contextlib.nullcontext(), "AgentLoopOutput": output}
    loop = Path(tree) / LOOP
    run = function(loop / "tool_agent_loop.py", "run", asyncio=asyncio, uuid4=uuid4, **quiet)
    scope = {"torch": torch, "np": np, "TensorDict": TensorDict, "DataProto": SimpleNamespace}
    postprocess = function(loop / "agent_loop.py", "_postprocess", **scope)

    actor = Path(tree) / ACTOR
    keys = [
        ast.literal_eval(n.value)
        for n in ast.walk(definition(actor, "make_minibatch_iterator"))
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "select_keys"
    ]
    names = {"input_ids", "attention_mask", "position_ids", "responses", "response_length"}
    forward = assignments(actor, "forward_step", names | {"label", "label_mask"})
    loss = assignments(actor, "loss_func", names | {"response_mask", "log_prob"})
    body = [*forward, "data = batch", *loss, "return label, label_mask, response_mask, log_prob"]
    slices = {}
    source = "def at_loss(batch, output):\n" + "\n".join(f"    {line}" for line in body)
    exec(source, slices)  # noqa: S102 - assignments from the pinned checkout
    return run, postprocess, keys[0], slices["at_loss"], loss


class Script:
    """A model, a tool and a chat template that emit fresh token IDs and note where each is from."""

    def __init__(self, sample, start, limit, prompt, turns):
        self.sample, self.next, self.limit = sample, start, limit
        self.prompt, self.turns = prompt, list(turns)
        self.spans, self.used = [], 0

    def fresh(self, count):
        self.next += count
        return list(range(self.next - count, self.next))

    def emit(self, source, count, response=True):
        ids = self.fresh(count)
        # A declared response length removes the tokens after it. Leave them out of the record.
        kept = ids[: max(0, self.limit - self.used)] if response and self.limit else ids
        if kept:
            self.spans.append(Span(self.sample, len(self.spans), source, kept))
        self.used += count if response else 0
        return list(ids)

    async def play(self, run, response_length):
        async def generate(request_id, prompt_ids, sampling_params):
            return self.emit("generated", self.turns.pop(0))

        async def extract_tool_calls(response_ids):
            return None, ["call"] if self.turns else []

        async def call_tool(tool_call):
            return {"role": "tool", "content": "result"}

        def template(messages, **options):
            if "tools" in options:
                return self.emit("prompt", self.prompt, response=False)
            return self.fresh(PREFIX) + self.emit("tool", self.turns.pop(0))

        agent = SimpleNamespace(
            loop=asyncio.get_running_loop(),
            tokenizer=SimpleNamespace(apply_chat_template=template),
            server_manager=SimpleNamespace(generate=generate),
            tool_parser=SimpleNamespace(extract_tool_calls=extract_tool_calls),
            _call_tool=call_tool,
            system_prompt=[0] * PREFIX,
            tool_schemas=[],
            response_length=response_length,
            max_assistant_turns=None,
            max_user_turns=None,
            max_parallel_calls=1,
        )
        return await run(agent, [{"role": "user", "content": "question"}], {})


def audit(tree, scripts, response_length=RESPONSE, declared=True):
    """Roll the scripts out, pad them into a batch and read the IDs where the loss slices."""
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    run, postprocess, keys, at_loss, _ = upstream(tree)
    spans, outputs, start = [], [], 1000  # above every position ID a label could be left as
    for sample, (prompt, turns) in enumerate(scripts):
        script = Script(sample, start, response_length if declared else 0, prompt, turns)
        outputs.append(asyncio.run(script.play(run, response_length)))
        spans += script.spans
        start = script.next
    words = Tokenizer(WordLevel({"<pad>": 0}, unk_token="<pad>"))
    sizes = SimpleNamespace(prompt_length=PROMPT, response_length=response_length)
    worker = SimpleNamespace(
        tokenizer=PreTrainedTokenizerFast(tokenizer_object=words, pad_token="<pad>"),
        config=SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=sizes)),
    )
    batch = postprocess(worker, outputs).batch
    for name in ("old_log_probs", "advantages"):  # the trainer adds them before an update
        batch[name] = torch.zeros(batch["responses"].shape)
    data = batch.select(*keys)
    # The loss slices per-position log-probabilities. Give it the IDs of the inputs, of the
    # labels and the mask of the positions that have a log-probability.
    label, label_mask, mask, inputs = at_loss(data, {"log_probs": data["input_ids"]})
    labels = at_loss(data, {"log_probs": label})[3]
    scored = at_loss(data, {"log_probs": label_mask})[3]
    assert not (mask & ~scored).any()
    return check_tokens(
        source_spans=spans,
        train_on="generated",
        source_ids=labels,
        predicted_from=inputs,
        loss_mask=mask,
        allowed_ids=batch["responses"][batch["response_mask"].bool()],
        visible_ids=batch["input_ids"][batch["attention_mask"].bool()],
        name="megatron policy",
    )


def failures(report):
    return [
        (f.check, f.position, f.expected, f.observed, f.reason)
        for f in report.findings
        if f.status == "FAIL"
    ]


def test_tool_results_are_labels_before_the_fix_and_only_context_after():
    old, new = os.environ["VERL_TOOLS_OLD_DIR"], os.environ["VERL_TOOLS_DIR"]
    assert "response_mask = attention_mask[:, -response_length:]" in upstream(old)[4]
    assert "response_mask = data['response_mask'].to(bool)" in upstream(new)[4]
    before = audit(old, [TOOL, DIRECT])
    where = "sample=0 turn=2 offset=0..5"
    assert failures(before) == [("membership", where, 0, 6, "extra uses, source=tool")]
    assert before.coverage == {
        "membership": "FAIL",
        "label_alignment": "PASS",
        "allowed": "PASS",  # the agent loop marked the right tokens
        "visible": "PASS",
    }
    assert before.note == (
        "6 extra and 0 missing labels. Extra by source: tool 6."
        " The upstream mask matches the declaration, so the difference arises after it."
    )
    after = audit(new, [TOOL, DIRECT])
    after.assert_ok(require=(*REQUIRED, "allowed", "visible"))
    assert "15 labels match" in str(after) and "29 input tokens match" in str(after)


def layouts():
    """144 batches with a tool call, then 48 without one."""
    grid = itertools.product((3, 7), (1, 4), (1, 5, 9), (1, 6), (1, 2), ("tool", "direct", None))
    for prompt, first, tool, second, rounds, neighbour in grid:
        chat = (prompt, [first, *[tool, second] * rounds])
        yield True, [chat, *([TOOL] if neighbour == "tool" else [DIRECT] if neighbour else [])]
    for prompt, first, other, flipped in itertools.product(
        (3, 7), (1, 4, 9, 14), (1, 6, 11), (0, 1)
    ):
        chats = [(prompt, [first]), (5, [other])]
        yield False, chats[::-1] if flipped else chats


def test_every_tool_layout_fails_before_the_fix_and_every_layout_passes_after():
    old, new = os.environ["VERL_TOOLS_OLD_DIR"], os.environ["VERL_TOOLS_DIR"]
    counted = {True: 0, False: 0}
    for tools, chats in layouts():
        counted[tools] += 1
        audit(new, chats).assert_ok(require=(*REQUIRED, "allowed", "visible"))
        before = audit(old, chats)
        if not tools:
            before.assert_ok(require=REQUIRED)
            continue
        read = sum(sum(turns[1::2]) for _, turns in chats)
        found = failures(before)
        assert found and all(f[0] == "membership" and f[4].endswith("source=tool") for f in found)
        assert sum(f[3] for f in found) == read and before.coverage["allowed"] == "PASS"
    assert counted == {True: 144, False: 48}


def test_a_response_cut_at_the_length_limit_is_reported_until_the_record_declares_it():
    new = os.environ["VERL_TOOLS_DIR"]
    cut = audit(new, [TOOL, DIRECT], response_length=12, declared=False)
    where = ("sample=0 turn=3 offset=2..4", 3, 0)
    assert failures(cut) == [
        ("membership", *where, "missing uses, never reached the loss"),
        ("allowed", *where, "missing uses, not under the upstream mask"),
        ("visible", *where, "missing uses, not in the model input"),
    ]
    assert cut.coverage["label_alignment"] == "PASS"
    declared = audit(new, [TOOL, DIRECT], response_length=12)
    declared.assert_ok(require=(*REQUIRED, "allowed", "visible"))
