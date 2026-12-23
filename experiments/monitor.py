"""Second experiment: can a zero-weight monitor affect unscored completions?"""

from .observe import observe


def compare(seed):
    scores = {"one": 1.0, "two": 1.0, "three": 0.0, "four": None}
    groups = {"P": list(scores)}

    def grader(completions, **kwargs):
        return [scores[text] for text in completions]

    def monitor(completions, **kwargs):
        return [1.0] * len(completions)

    baseline = observe(groups, grader, seed=seed)
    monitored = observe(groups, grader, seed=seed, monitor=monitor)
    if baseline.scores != monitored.scores or baseline.before != monitored.before:
        raise RuntimeError("The two arms have different inputs or model weights")

    return baseline, monitored


def ordered_advantages(capture):
    # Output in original grader order even after Trainer shuffles rows.
    values = dict(capture.advantages)
    return [values[key] for key, _ in capture.scores]
