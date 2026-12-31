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


@pytest.fixture
def shared_encoder():
    model = Model()
    return {
        "model": model,
        "optimizers": {
            "actor": groups([model.encoder, model.lora]),
            "critic": groups([model.encoder]),
        },
        "expected_groups": {"actor": [("actor.encoder", "lora")], "critic": [("critic.encoder",)]},
    }


def test_update_counts_follow_owners_even_when_schedule_and_capture_agree(shared_encoder):
    counts = {
        ("actor", "critic.encoder"): 1,
        ("critic", "actor.encoder"): 1,
        ("actor", "lora"): 1,
        ("critic", "lora"): 0,
    }
    report = optimizer.check_parameters(
        **shared_encoder, expected_steps=counts, observed_steps=counts.copy()
    )
    report.assert_ok(require=("ownership", "update_counts"))

    counts["critic", "lora"] = 1
    report = optimizer.check_parameters(
        **shared_encoder, expected_steps=counts, observed_steps=counts.copy()
    )
    assert report.coverage["ownership"] == "PASS"
    assert report.coverage["update_counts"] == "FAIL"
    assert [f.position for f in report.findings if f.status == "FAIL"] == [
        "optimizer=critic parameter=lora"
    ]


def test_missing_from_both_count_maps_is_unknown_even_for_a_shared_parameter(shared_encoder):
    counts = {("actor", "actor.encoder"): 1, ("actor", "lora"): 0}
    report = optimizer.check_parameters(
        **shared_encoder, expected_steps=counts, observed_steps=counts.copy()
    )
    assert report.coverage["update_counts"] == "UNKNOWN"
    assert any(f.status == "UNKNOWN" and "optimizer=critic" in f.position for f in report.findings)
    counts["critic", "critic.encoder"] = 0
    report = optimizer.check_parameters(
        **shared_encoder, expected_steps=counts, observed_steps=counts.copy()
    )
    report.assert_ok(require=("update_counts",))


def test_step_schedule_and_capture_cannot_share_a_mutable_mapping():
    model = Model()
    args = {
        "model": model,
        "optimizers": {"adam": groups([model.encoder, model.lora])},
        "expected_groups": {"adam": [("actor.encoder", "lora")]},
    }
    counts = {("adam", "actor.encoder"): 1, ("adam", "lora"): 0}
    report = optimizer.check_parameters(**args, expected_steps=counts, observed_steps=counts)
    with pytest.raises(AssertionError, match="update_counts=UNKNOWN"):
        report.assert_ok(require=("update_counts",))
    report = optimizer.check_parameters(**args, expected_steps=counts, observed_steps=counts.copy())
    report.assert_ok(require=("update_counts",))


def test_empty_optimizer_group_supplies_no_registration_evidence():
    report = optimizer.check_parameters(
        model=SimpleNamespace(named_parameters=lambda *, remove_duplicate: ()),
        optimizers={"adam": groups([])},
        expected_groups={"adam": [()]},
    )
    assert report.status == "UNKNOWN"
    assert report.coverage["ownership"] == report.coverage["missing_registration"] == "UNKNOWN"


@pytest.mark.sb3
def test_adam_counts_zero_gradient_but_skips_none():
    import torch

    model = torch.nn.Linear(2, 1)
    adam = torch.optim.Adam(model.parameters())
    model.weight.grad = torch.zeros_like(model.weight)
    model.bias.grad = None
    adam.step()
    observed = {
        ("adam", name): int(adam.state.get(param, {}).get("step", 0))
        for name, param in model.named_parameters()
    }
    args = {
        "model": model,
        "optimizers": {"adam": adam},
        "expected_groups": {"adam": [("weight", "bias")]},
        "observed_steps": observed,
    }
    schedule = {("adam", "weight"): 1, ("adam", "bias"): 0}
    report = optimizer.check_parameters(**args, expected_steps=schedule)
    report.assert_ok(require=("update_counts",))
    schedule["adam", "bias"] = 1
    report = optimizer.check_parameters(**args, expected_steps=schedule)
    assert report.coverage["update_counts"] == "FAIL"
    assert [f.position for f in report.findings if f.status == "FAIL"] == [
        "optimizer=adam parameter=bias"
    ]


def test_unknown_flat_owner_cannot_certify_steps_or_prove_a_nonowner():
    model = Model()
    flat = SimpleNamespace(_is_flat_param=True)
    counts = {("adam", "actor.encoder"): 1, ("adam", "lora"): 1}
    report = optimizer.check_parameters(
        model=model,
        optimizers={"adam": groups([flat])},
        expected_groups={"adam": [("actor.encoder", "lora")]},
        expected_steps=counts,
        observed_steps=counts.copy(),
    )
    assert report.coverage["update_counts"] == report.status == "UNKNOWN"


@pytest.mark.sb3
def test_frozen_state_dict_still_tracks_the_live_parameter():
    import torch

    model = torch.nn.Linear(2, 1, bias=False).requires_grad_(False)
    live = model.state_dict()
    before = {"weight": live["weight"].clone()}
    model.weight.add_(1)
    after = {"weight": model.weight.clone()}
    args = {"model": model, "optimizers": {}, "expected_groups": {}, "after": after}
    report = optimizer.check_parameters(**args, before=live)
    assert report.coverage["frozen_values"] == "UNKNOWN"
    report = optimizer.check_parameters(**args, before=before)
    assert report.coverage["frozen_values"] == "FAIL"
    assert any(f.position == "parameter=weight flat_index=0" for f in report.findings)


@pytest.mark.sb3
def test_sparse_frozen_snapshots_are_unknown():
    import torch

    model = torch.nn.Module()
    model.base = torch.nn.Parameter(torch.eye(4).to_sparse(), requires_grad=False)
    report = optimizer.check_parameters(
        model=model,
        optimizers={},
        expected_groups={},
        before={"base": model.base.clone()},
        after={"base": model.base.clone()},
    )
    assert report.coverage["frozen_values"] == "UNKNOWN"


@pytest.mark.sb3
def test_large_frozen_snapshot_reports_absolute_flat_index_of_late_drift():
    import torch

    model = torch.nn.Module()
    model.base = torch.nn.Parameter(torch.zeros(131_075), requires_grad=False)
    args = {
        "model": model,
        "optimizers": {},
        "expected_groups": {},
        "before": {"base": model.base.clone()},
    }
    report = optimizer.check_parameters(**args, after={"base": model.base.clone()})
    report.assert_ok(require=("frozen_values",))
    model.base[-1] = 1
    report = optimizer.check_parameters(**args, after={"base": model.base.clone()})
    assert report.coverage["frozen_values"] == "FAIL"
    assert [f.position for f in report.findings if f.status == "FAIL"] == [
        "parameter=base flat_index=131074"
    ]


def test_frozen_snapshot_read_failure_is_local_and_redacted(monkeypatch):
    class Unreadable:
        def tolist(self):
            raise RuntimeError("sensitive details")

    model = Model()
    args = {
        "model": model,
        "optimizers": {"adam": groups([model.encoder, model.lora])},
        "expected_groups": {"adam": [("actor.encoder", "lora")]},
        "before": {"base": Unreadable()},
        "after": {"base": [1.0]},
    }
    monkeypatch.delenv("REWARDCHECK_DEBUG", raising=False)
    report = optimizer.check_parameters(**args)
    assert report.coverage["ownership"] == "PASS"
    assert report.coverage["frozen_values"] == "ERROR"
    assert "sensitive details" not in str(report)
    monkeypatch.setenv("REWARDCHECK_DEBUG", "1")
    with pytest.raises(RuntimeError, match="sensitive details"):
        optimizer.check_parameters(**args)


@pytest.mark.sb3
def test_strided_frozen_aliases_require_consistent_independent_snapshots():
    import torch

    model = torch.nn.Module()
    model.actor = model.critic = torch.nn.Parameter(torch.zeros(65537, 2).T, requires_grad=False)
    x = model.actor.clone()
    y = x.clone()
    args = {"model": model, "optimizers": {}, "expected_groups": {}, "after": {"critic": y}}
    before = {"actor": x, "critic": x.clone()}
    optimizer.check_parameters(**args, before=before).assert_ok(require=("frozen_values",))
    y[1, 3] = 1
    report = optimizer.check_parameters(**args, before=before)
    assert [f.position for f in report.findings if f.status == "FAIL"] == [
        "parameter=actor/critic flat_index=65540"
    ]
    before["critic"][0, 0] = 1
    assert optimizer.check_parameters(**args, before=before).coverage["frozen_values"] == "UNKNOWN"
    before["critic"] = model.critic.detach()
    assert optimizer.check_parameters(**args, before=before).coverage["frozen_values"] == "UNKNOWN"


@pytest.mark.sb3
def test_object_array_shape_does_not_hide_ragged_or_empty_snapshots():
    import numpy as np
    import torch

    model = torch.nn.Linear(2, 1).requires_grad_(False)
    x = np.empty((1, 2), dtype=object)
    y = np.empty_like(x)
    x[0, 0], x[0, 1] = [1, 2], []
    y[0, 0], y[0, 1] = [], [1, 2]
    args = {
        "model": model,
        "optimizers": {},
        "expected_groups": {},
        "before": {"weight": x, "bias": [0.0]},
        "after": {"weight": y, "bias": [0.0]},
    }
    assert optimizer.check_parameters(**args).coverage["frozen_values"] == "UNKNOWN"
    x[0, 0], x[0, 1] = 1, 2
    y[0, 0], y[0, 1] = 1, 2
    optimizer.check_parameters(**args).assert_ok(require=("frozen_values",))
