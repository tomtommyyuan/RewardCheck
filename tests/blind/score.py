"""Freeze both partitions, unseal, run repairs in fresh processes, and score once."""

import argparse
import json
import re
import subprocess
import sys
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from run import HERE, freeze, read_sealed


def collect(directory, inputs, digest):
    records, hashes = {}, {}
    for kind in ("gae", "grpo"):
        path = directory / f"{kind}.json"
        raw = path.read_bytes()
        hashes[path.name] = sha256(raw).hexdigest()
        data = json.loads(raw)
        rows = data["observations"]
        if (
            data["inputs_sha256"] != digest
            or data["runner"] != sha256((HERE / "run.py").read_bytes()).hexdigest()
            or [row["id"] for row in rows] != [x["id"] for x in inputs if x["kind"] == kind]
        ):
            raise ValueError("Wrong inputs, changed runner or incomplete observations")
        records.update({row["id"]: row for row in rows})
    if len(records) != len(inputs):
        raise ValueError("ID collision")
    freeze(directory / "observations.sha256.json", hashes)
    return records


def repair(x, fix):
    y = deepcopy(x)
    y.update(fix.get("set_fields", {}))
    for patch in fix.get("replace_advantage", []):
        t, e = patch["at"]
        y["advantage"][t][e] = patch["value"]
    return y


def changes(x, y, before, after):
    if x["kind"] == "gae":
        return [
            [t, e]
            for t, row in enumerate(x["advantage"])
            for e, v in enumerate(row)
            if v != y["advantage"][t][e]
        ], []
    left = before["audit"]
    right = after["audit"]
    if not left.get("batches") or not right.get("batches"):
        return None, None
    moved = [
        [g, i]
        for (g, i, a), (h, j, b) in zip(left["batches"][-1], right["batches"][0], strict=True)
        if (g, i) != (h, j) or abs(a - b) > 2e-6
    ]
    if x["monitor_only"] is None:
        return moved, []
    if not left["metric"] or not left["primary"] or not right["primary"]:
        return None, moved
    eligible = [
        [g, i]
        for (g, i, a), (_, _, m), (_, _, b) in zip(
            left["primary"][-1], left["metric"][-1], right["primary"][0], strict=True
        )
        if (a or m) != b
    ]
    return eligible, moved


def score(x, key, actual):
    status = key["status"]
    findings = actual["findings"]
    failed = [f for f in findings if f["status"] == "FAIL"]
    layer = {"gae": "gae_local", "binding": "advantage", "eligibility": "monitor.eligibility"}
    want = {(layer[key["layer"]], tuple(pos)) for pos in key["positions"]}
    got = {(f["check"], tuple(f["at"] or ())) for f in failed}
    correct = actual["status"] == status and actual["ok"] == (status == "PASS") and bool(findings)
    if status == "UNKNOWN":
        reasons = " ".join(f["reason"] for f in findings if f["status"] == "UNKNOWN")
        patterns = {
            "gae": r"last[_ ]?values?|bootstrap",
            "identity": r"repeated|duplicate|ambiguous",
            "comparability": r"primary.*(?:differ|drift|chang|match)",
        }
        correct &= bool(re.search(patterns[key["layer"]], reasons, re.IGNORECASE))
    else:
        checks = {f["check"] for f in findings}
        correct &= all(f["status"] in ("PASS", "FAIL") for f in findings)
        correct &= ("gae_local" if x["kind"] == "gae" else "advantage") in checks
        if x.get("monitor_only") is not None:
            correct &= {"monitor.eligibility", "monitor.advantage"} <= checks
    if x["kind"] == "grpo" and key["layer"] != "identity":
        arms = 1 + int(x["monitor_only"] is not None)
        for field, count in (("batches", arms), ("primary", arms), ("metric", arms - 1)):
            correct &= len(actual["audit"].get(field, [])) == count
    if x.get("swap"):
        audit = actual["audit"]
        correct &= (
            bool(audit.get("before"))
            and audit["before"] == audit.get("after", [])[::-1]
            and audit["before"] != audit["after"]
        )
    return {
        "id": x["id"],
        "family": key["family"],
        "expected": status,
        "status": actual["status"],
        "violations": sorted(got),
        "missed": sorted(want - got),
        "false_alarms": sorted(got - want),
        "correct": correct and got == want,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("trl_python", type=Path)
    parser.add_argument("--data", type=Path, default=HERE)
    args = parser.parse_args()
    inputs, digest = read_sealed(args.data, "inputs.json")
    seen = collect(args.out, inputs, digest)
    truth, truth_digest = read_sealed(args.data, "truth.json")
    keys = {item["id"]: item for item in truth["cases"]}
    if digest != truth["inputs_sha256"] or keys.keys() != seen.keys() or len(seen) != 12:
        raise ValueError("Wrong cohort")
    rows = [score(x, keys[x["id"]], seen[x["id"]]) for x in inputs]
    fixes = {uid: key["repair"] for uid, key in keys.items() if key["repair"]}
    fresh = [repair(x, fixes[x["id"]]) for x in inputs if x["id"] in fixes]
    directory = args.out / "repairs"
    directory.mkdir()
    updated = freeze(directory / "inputs.json", fresh)
    (directory / "SHA256SUMS").write_text(f"{updated}  inputs.json\n")
    for kind, python in (("gae", sys.executable), ("grpo", args.trl_python)):
        subprocess.run([python, HERE / "run.py", kind, directory, "--data", directory], check=True)
    rerun = collect(directory, fresh, updated)
    patched = {y["id"]: y for y in fresh}
    for x, row in zip(inputs, rows, strict=True):
        uid = x["id"]
        if uid not in fixes:
            continue
        fix = fixes[uid]
        result = rerun[uid]
        changed, moved = changes(x, patched[uid], seen[uid], result)
        fixed = (
            result["ok"]
            and result["status"] == fix["expected_status"]
            and changed == sorted(fix["changed_positions"])
            and moved == fix.get("advantage_changes", [])
        )
        row.update(repair_status=result["status"], changed_positions=changed, repair_correct=fixed)
        if "advantage_changes" in fix:
            row["advantage_changes"] = moved
        row["correct"] &= fixed
    count = sum(row["correct"] for row in rows)
    freeze(
        args.out / "score.json",
        {
            "inputs_sha256": digest,
            "truth_sha256": truth_digest,
            "correct": count,
            "total": len(rows),
            "cases": rows,
        },
    )
    print(f"{count}/{len(rows)} exact, including repairs")
    if count != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
