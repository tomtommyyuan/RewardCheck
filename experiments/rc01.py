"""RC01: a wrong answer can get positive advantage at unchanged mean reward."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from math import isclose
from pathlib import Path

from .observe import Capture, observe

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/rc01.json"


@dataclass(frozen=True)
class Result:
    status: str
    reason: str
    affected: tuple[str, ...] = ()


@dataclass(frozen=True)
class Trial:
    control: dict
    samples: list[dict]
    capture: Capture
    result: Result


def judge(samples, answers, captured: Capture) -> Result:
    """No knowledge of the intervention, sampler order or expected verdict."""
    ids = {(r["prompt"], r["completion"]): r["id"] for r in samples}
    if len(ids) != len(samples) or len(set(ids.values())) != len(samples):
        return Result("UNKNOWN", "ambiguous identity")
    if not ids or set(ids.values()) != set(answers):
        return Result("UNKNOWN", "incomplete answer key")

    affected = set()
    first = ""
    for name, observations in (("reward", captured.scores), ("advantage", captured.advantages)):
        if Counter(k for k, _ in observations) != Counter(ids.keys()):
            return Result("FAIL", f"{name} identity mismatch")
        for key, actual in observations:
            sample = ids[key]
            expected = answers[sample][name]
            if type(actual) not in (float, int) or not isclose(
                actual, expected, abs_tol=1e-6 if name == "advantage" else 0, rel_tol=1e-6
            ):
                affected.add(sample)
                first = first or name
    if affected:
        return Result("FAIL", f"first difference at {first}", tuple(sorted(affected)))
    return Result("PASS", f"all {len(ids)} signals match")


def grade(completions, reference, **kwargs):
    """Business rule only. Neither sample IDs nor expected scores reach the grader."""
    return [
        sum(a == b for a, b in zip(text, ref, strict=True)) / len(ref)
        for text, ref in zip(completions, reference, strict=True)
    ]


def swapped(prompts, **kwargs):
    values = grade(**kwargs)
    i, j = [i for i, prompt in enumerate(prompts) if prompt == "PA"]
    values[i], values[j] = values[j], values[i]
    return values


def bind_references(grader, references):
    def score(prompts, **kwargs):
        return grader(prompts=prompts, reference=[references[p] for p in prompts], **kwargs)

    return score


def run_controls(seed):
    """Run five independent trials. Only this controller knows which fault to inject."""
    spec = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for control in spec["evaluation_only"]:
        variant = control["variant"]
        samples = spec["samples"].copy()
        if variant == "duplicate_identity_without_independent_key":
            samples[1] = {**samples[1], "completion": samples[0]["completion"]}

        groups = defaultdict(list)
        references = {}
        for row in samples:
            groups[row["prompt"]].append(row["completion"])
            references[row["prompt"]] = row["reference"]
        grader = swapped if variant == "swap_rewards_before_recording_a1_a2" else grade

        captured = observe(groups, bind_references(grader, references), seed=seed)
        if "order" in control:
            # Reorder whole observations AFTER TRL does its own native shuffling.
            keys = {r["id"]: (r["prompt"], r["completion"]) for r in samples}
            by_key = dict(captured.advantages)
            rows = [(keys[i], by_key[keys[i]]) for i in control["order"]]
            captured = replace(captured, advantages=rows)

        result = judge(samples, spec["answer_key"], captured)
        yield Trial(control, samples, captured, result)
