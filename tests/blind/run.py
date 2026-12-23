"""Collect observations in a new directory. Keep truth data out of this process.

.venv/bin/python tests/blind/run.py gae "$out"
.venv-trl/bin/python tests/blind/run.py grpo "$out"
.venv/bin/python tests/blind/score.py "$out" .venv-trl/bin/python
"""

import argparse
import json
import platform
import re
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def read_sealed(directory, name):
    expected = {
        n: digest
        for digest, n in map(str.split, (directory / "SHA256SUMS").read_text().splitlines())
    }
    raw = (directory / name).read_bytes()
    if sha256(raw).hexdigest() != expected[name]:
        raise ValueError(f"Checksum mismatch for {name}")
    return json.loads(raw), expected[name]


def freeze(path, obj):
    raw = (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
    path.chmod(0o444)
    return sha256(raw).hexdigest()


def gae(x, audit):
    from rewardcheck.gae import check_batch

    return check_batch(
        rewards=x["reward"],
        values=x["value"],
        advantages=x["advantage"],
        episode_starts=x["episode_start"],
        last_dones=x["last_done"],
        last_values=x["last_value"],
        gamma=x["gamma"],
        gae_lambda=x["lam"],
        n_steps=x["T"],
        n_envs=x["E"],
    )


def decode(tok, batch, field):
    rows = zip(batch[field + "_ids"], batch[field + "_mask"], strict=True)
    for ids, mask in rows:
        tokens = ids[mask.bool()].tolist()
        if field == "completion" and tokens.pop() != tok.eos_token_id:
            raise ValueError("Missing terminal token")
        yield tok.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def grpo(x, audit):
    from trl import GRPOTrainer

    from rewardcheck.trl import check_grpo

    examples = x["examples"]
    keys = {
        (g, i): (p, c)
        for g, (p, answers) in enumerate(examples.items())
        for i, c in enumerate(answers)
    }
    index = {key: pos for pos, key in keys.items()}
    primary, metric, batches = [], [], []
    audit.update(primary=primary, metric=metric, batches=batches)

    def grade(table, receipts, prompts, completions):
        pairs = [index[k] for k in zip(prompts, completions, strict=True)]
        values = [table[g][a] for g, a in pairs]
        receipts.append(
            sorted([g, a, v is not None] for (g, a), v in zip(pairs, values, strict=True))
        )
        return values

    def reward(prompts, completions, **kwargs):
        table = x["paired_reward"] if primary and x["paired_reward"] is not None else x["reward"]
        return grade(table, primary, prompts, completions)

    def monitor(prompts, completions, **kwargs):
        return grade(x["monitor_only"], metric, prompts, completions)

    original = GRPOTrainer._prepare_inputs

    def prepare(self, *args, **kwargs):
        batch = original(self, *args, **kwargs)
        tok = self.processing_class
        texts = list(
            zip(decode(tok, batch, "prompt"), decode(tok, batch, "completion"), strict=True)
        )
        if len(index) != len(keys):
            return batch  # Never assign anonymous coordinates to ambiguous texts.
        positions = [index[k] for k in texts]
        values = batch["advantages"]
        if len(positions) != len(index) or set(positions) != set(index.values()):
            raise ValueError("Incomplete tensor identities")
        if x["swap"] is not None:
            i, j = [positions.index(tuple(pos)) for pos in x["swap"]]
            # Real trainer tensors, after its own permutation and before compute_loss.
            audit["before"] = values[[i, j]].tolist()
            values[[i, j]] = values[[j, i]]
            audit["after"] = values[[i, j]].tolist()
        batches.append(
            sorted([g, a, v] for (g, a), v in zip(positions, values.tolist(), strict=True))
        )
        return batch

    with patch.object(GRPOTrainer, "_prepare_inputs", prepare):
        return check_grpo(
            examples,
            reward=reward,
            scale_rewards=x["scale_rewards"],
            monitor_only=monitor if x["monitor_only"] is not None else None,
        )


def observe(x):
    audit = {}
    try:
        report = {"gae": gae, "grpo": grpo}[x["kind"]](x, audit)
        findings = []
        for f in report.findings:
            coords = dict(re.findall(r"(t|env|group|answer)=(\d+)", f.position))
            axes = ("t", "env") if x["kind"] == "gae" else ("group", "answer")
            at = [int(coords[a]) for a in axes] if coords.keys() >= set(axes) else None
            findings.append(
                {
                    "status": f.status,
                    "check": f.check,
                    "at": at,
                    "reason": f.reason,
                    "observed": f.observed,
                    "expected": f.expected,
                }
            )
        return {
            "id": x["id"],
            "status": report.status,
            "ok": report.ok,
            "findings": findings,
            "audit": audit,
        }
    except Exception as exc:  # noqa: BLE001 - count failed runs without exposing the text
        return {
            "id": x["id"],
            "status": "ERROR",
            "ok": False,
            "findings": [],
            "audit": audit,
            "exception": type(exc).__name__,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["gae", "grpo"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=HERE)
    args = parser.parse_args()
    items, digest = read_sealed(args.data, "inputs.json")
    rows = [x for x in items if x["kind"] == args.kind]
    if not rows:
        raise ValueError("Empty partition")
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / f"{args.kind}.json"
    if target.exists():
        raise FileExistsError("Use a fresh output directory")
    packages = ("trl", "transformers", "torch") if args.kind == "grpo" else ()
    results = {
        "inputs_sha256": digest,
        "runner": sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "versions": {p: version(p) for p in packages},
        "observations": [observe(x) for x in rows],
    }
    print(target.name, freeze(target, results))


if __name__ == "__main__":
    main()
