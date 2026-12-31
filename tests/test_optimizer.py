from types import SimpleNamespace

import pytest

from rewardcheck import optimizer


class Model:
    def __init__(self):
        self.encoder = SimpleNamespace(requires_grad=True)
        self.lora = SimpleNamespace(requires_grad=True)
        self.base = SimpleNamespace(requires_grad=False)

    def named_parameters(self, *, remove_duplicate):
        assert not remove_duplicate
        return {
            "actor.encoder": self.encoder,
            "critic.encoder": self.encoder,
            "lora": self.lora,
            "base": self.base,
        }.items()


def groups(*rows):
    return SimpleNamespace(param_groups=[{"params": row} for row in rows])


def test_parameter_aliases_and_explicit_cross_optimizer_ownership():
    model = Model()
    report = optimizer.check_parameters(
        model=model,
        optimizers={
            "actor": groups([model.encoder, model.lora]),
            "critic": groups([model.encoder]),
        },
        expected_groups={"actor": [("lora", "critic.encoder")], "critic": [("actor.encoder",)]},
    )
    report.assert_ok(require=("ownership", "duplicate_registration", "missing_registration"))
    with pytest.raises(AssertionError, match="update_counts=NOT_CHECKED"):
        report.assert_ok(require=("update_counts",))


def test_duplicate_missing_and_frozen_slots_are_reported_together():
    model = Model()
    report = optimizer.check_parameters(
        model=model,
        optimizers={"adam": groups([model.encoder, model.base], [model.encoder])},
        expected_groups={"adam": [("actor.encoder", "lora"), ()]},
    )
    assert report.status == "FAIL"
    failures = {f.check: f for f in report.findings if f.status == "FAIL"}
    assert failures["duplicate_registration"].position == "optimizer=adam group=1 slot=0"
    assert "group=0 slot=0" in failures["duplicate_registration"].reason
    assert failures["missing_registration"].position == "optimizer=adam group=0 parameter=lora"
    assert (
        failures["frozen_registration"].position == "optimizer=adam group=0 slot=1 parameter=base"
    )
    assert "actor.encoder/critic.encoder" in failures["ownership"].position


def test_flat_parameter_without_mapping_is_unknown():
    model = Model()
    flat = SimpleNamespace(requires_grad=True, _is_flat_param=True)
    report = optimizer.check_parameters(
        model=model,
        optimizers={"adam": groups([flat])},
        expected_groups={"adam": [("actor.encoder", "lora")]},
    )
    assert report.coverage["ownership"] == report.coverage["missing_registration"] == "UNKNOWN"
    with pytest.raises(AssertionError, match="ownership=UNKNOWN"):
        report.assert_ok(require=("ownership",))


def test_step_evidence_and_frozen_values_are_independent():
    model = Model()
    args = {
        "model": model,
        "optimizers": {"adam": groups([model.encoder, model.lora])},
        "expected_groups": {"adam": [("actor.encoder", "lora")]},
        "expected_steps": {("adam", "actor.encoder"): 0, ("adam", "lora"): 0},
        "before": {"base": [0.5]},
    }
    report = optimizer.check_parameters(
        **args,
        observed_steps={("adam", "critic.encoder"): 0, ("adam", "lora"): 0},
        after={"base": [0.5]},
    )
    report.assert_ok(require=("update_counts", "frozen_values"))
    report = optimizer.check_parameters(
        **args, observed_steps={("adam", "critic.encoder"): 1}, after={"base": [0.7]}
    )
    assert report.coverage["ownership"] == "PASS"
    assert report.coverage["update_counts"] == report.coverage["frozen_values"] == "FAIL"
    assert any(f.status == "UNKNOWN" and "lora" in f.position for f in report.findings)
    report = optimizer.check_parameters(**args, after=args["before"])
    assert report.coverage["update_counts"] == report.coverage["frozen_values"] == "UNKNOWN"
