"""Reproduce the controlled TRL CPU baseline from a source checkout."""

import argparse
import hashlib
import json
import logging
import os
from dataclasses import asdict
from importlib.metadata import version
from statistics import mean


def run(seed):
    from .monitor import compare, ordered_advantages
    from .rc01 import FIXTURE, run_controls

    # TRL's expected all-None warning echoes the example prompt and completion.
    logging.getLogger("trl.trainer.grpo_trainer").setLevel(logging.ERROR)
    if version("trl") != "1.20.0":
        raise RuntimeError("Use the pinned TRL 1.20.0 environment for this baseline")
    trials = list(run_controls(seed))
    controls = {}
    for trial in trials:
        label, result = trial.control, trial.result
        if (result.status, list(result.affected)) != (label["verdict"], label["affected"]):
            raise RuntimeError(f"Unexpected control result: {label['variant']}")
        controls[label["variant"]] = asdict(result)

    clean, fault, _, _, repaired = trials
    answers = json.loads(FIXTURE.read_text())["answer_key"]
    rewards, advantages = dict(fault.capture.scores), dict(fault.capture.advantages)
    rows = {}
    for sample in fault.samples:
        key = (sample["prompt"], sample["completion"])
        identity = sample["id"]
        rows[identity] = {
            "expected": answers[identity],
            "observed": {"reward": rewards[key], "advantage": advantages[key]},
        }
    plain, monitored = compare(seed)
    captures = [t.capture for t in trials] + [plain, monitored]
    return {
        "experiment": "fixed rollout / CPU / compute_loss input",
        "trl": version("trl"),
        "seed": seed,
        "fixture_sha256": hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
        "controls": controls,
        "injected_swap": rows,
        "mean_rewards": [mean(v for _, v in t.capture.scores) for t in (clean, fault, repaired)],
        "zero_weight_monitor": {
            "baseline": ordered_advantages(plain),
            "with_monitor": ordered_advantages(monitored),
        },
        "safety": {
            "captures": len(captures),
            "optimizer_step_attempts": sum(c.step_attempts for c in captures),
            "global_steps": sum(c.global_step for c in captures),
            "unchanged_parameter_hashes": sum(c.before == c.after for c in captures),
        },
    }


def render(data):
    print(f"RewardCheck   TRL {data['trl']}   seed {data['seed']}   {data['experiment']}")
    print("\nRC01   Controlled reward swap")
    print("Means (clean / swapped / restored)   " + " / ".join(map(str, data["mean_rewards"])))
    print("\nID      Reward           Advantage        Expected → observed")
    for name, row in data["injected_swap"].items():
        a, b = row["expected"], row["observed"]
        print(
            f"{name}      {a['reward']:.2f} → {b['reward']:.2f}      "
            f"{a['advantage']:+.3f} → {b['advantage']:+.3f}"
        )
    print()
    for name, control in data["controls"].items():
        affected = ", ".join(control["affected"])
        detail = f" ({affected})" if affected else ""
        print(f"{control['status']:<8} {name}{detail}")
    print("\nZero-weight monitor   Primary rewards [1, 1, 0, None]")
    for name, values in data["zero_weight_monitor"].items():
        print(f"{name:<16}" + " ".join(f"{v:+.3f}" for v in values))
    safety = data["safety"]
    print(
        f"\n{safety['captures']} captures · {safety['optimizer_step_attempts']} step attempts"
        f" · {safety['unchanged_parameter_hashes']} unchanged parameter hashes"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        TRL_EXPERIMENTAL_SILENCE="1",
        OMP_NUM_THREADS="1",
    )
    data = run(args.seed)
    if args.json:
        print(json.dumps(data, allow_nan=False, indent=2))
    else:
        render(data)


if __name__ == "__main__":
    main()
