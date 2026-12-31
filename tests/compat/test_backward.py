"""Real backward calls on CPU: accumulated microbatches and two Gloo ranks that average gradients.

Every per-token loss gets a zero probe added to it. After backward, the gradient of a probe
is the weight its token carried in the update, whatever the code divided or multiplied by.
"""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta

import pytest

from rewardcheck import reduction
from rewardcheck.reduction import Part

pytestmark = pytest.mark.compat

SHARDS = [1, 0], [2, 3, 4, 5, 6, 7]


def make_model():
    import torch

    class Tokens(torch.nn.Module):
        """Squared error of a linear score for each token, plus that token's probe."""

        def __init__(self):
            super().__init__()
            noise = torch.Generator().manual_seed(7)
            self.register_buffer("features", torch.randn(8, 3, generator=noise))
            self.register_buffer("targets", torch.randn(8, generator=noise))
            self.weight = torch.nn.Parameter(torch.randn(3, generator=noise))
            self.probe = torch.nn.Parameter(torch.zeros(8))

        def forward(self, ids):
            error = self.features[ids] @ self.weight - self.targets[ids]
            return error**2 + self.probe[ids]

    return Tokens()


def accumulate(plan):
    """One update from several backward calls. Returns the records, the probes and the gradient."""
    import torch

    model = make_model()
    recorded, measured = [], []
    for ids, scale in plan:
        losses = model(torch.tensor(ids))
        before = torch.zeros(8) if model.probe.grad is None else model.probe.grad.clone()
        (scale * losses.mean()).backward()
        recorded.append(Part(ids=ids, divisor=losses.numel(), backward_scale=scale))
        measured.append(Part(ids=ids, divisor=1, weights=(model.probe.grad - before)[ids]))
    return recorded, measured, model.weight.grad


def rank_update(rank, store, scaled, wrapped):
    """One rank of a two-process update. DistributedDataParallel averages the gradients."""
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    patience = timedelta(seconds=120)
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=2, timeout=patience
    )
    try:
        model = make_model()
        # The wrapper must stay alive until backward. Its hooks do the averaging.
        replica = DistributedDataParallel(model) if wrapped else model
        ids = SHARDS[rank]
        losses = replica(torch.tensor(ids))
        scale = 1.0
        if scaled:
            active = torch.tensor(float(len(ids)))
            dist.all_reduce(active)  # the tokens of both ranks
            scale = 2 * len(ids) / active.item()
        (scale * losses.mean()).backward()
        return losses.numel(), scale, model.probe.grad.tolist(), model.weight.grad.tolist()
    finally:
        dist.destroy_process_group()


def audit(parts, ids=range(8), **options):
    return reduction.check_update(expected_ids=ids, reduction="token_mean", parts=parts, **options)


def faults(report):
    return {f.position: f.observed for f in report.findings if f.status == "FAIL"}


@pytest.mark.parametrize("scales,healthy", [((2 / 8, 6 / 8), True), ((1 / 2, 1 / 2), False)])
def test_accumulated_backward_calls_carry_the_weights_their_records_predict(scales, healthy):
    import torch

    recorded, measured, gradient = accumulate(list(zip(SHARDS, scales, strict=True)))
    by_record, by_probe = audit(recorded), audit(measured, rtol=1e-6)
    assert by_record.ok is healthy and by_probe.ok is healthy
    assert len(faults(by_record)) == (0 if healthy else 8)
    assert faults(by_probe) == pytest.approx(faults(by_record), rel=1e-6)
    *_, whole = accumulate([(list(range(8)), 1.0)])
    assert torch.allclose(gradient, whole) is healthy


def test_a_weight_read_from_a_float32_gradient_needs_a_float32_tolerance():
    recorded, measured, _ = accumulate([([0, 1, 2], 1.0)])
    assert audit(recorded, ids=range(3)).ok and audit(measured, ids=range(3), rtol=1e-6).ok
    tight = audit(measured, ids=range(3))
    assert tight.status == "FAIL" and "3 heavier and 0 lighter" in tight.note
    assert list(faults(tight).values()) == pytest.approx([1 / 3] * 3, rel=1e-7)


@pytest.mark.parametrize("scaled,wrapped", [(True, True), (False, True), (True, False)])
def test_two_gloo_ranks_carry_the_recorded_weights_only_if_they_average(scaled, wrapped, tmp_path):
    import torch

    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(2, mp_context=spawn) as pool:
        store = str(tmp_path / "store")
        ranks = [pool.submit(rank_update, rank, store, scaled, wrapped) for rank in (0, 1)]
        first, second = (rank.result(timeout=300) for rank in ranks)
    recorded = [
        Part(ids=ids, divisor=count, backward_scale=scale, rank=rank)
        for rank, (ids, (count, scale, *_)) in enumerate(zip(SHARDS, (first, second), strict=True))
    ]
    by_record = audit(recorded, dp_size=2, dp_reduce="mean")
    by_probe = [
        audit([Part(ids=range(8), divisor=1, weights=probes)], rtol=1e-6)
        for _, _, probes, _ in (first, second)
    ]
    # The records hold what each rank did to its loss. Only the probes see the averaging.
    assert by_record.ok is scaled
    assert [report.ok for report in by_probe] == [scaled and wrapped] * 2
    *_, whole = accumulate([(list(range(8)), 1.0)])
    assert torch.allclose(torch.tensor(first[3]), whole) is (scaled and wrapped)
    if not wrapped:
        # Each rank stepped on its own tokens alone, at twice their declared weight.
        own = [list(faults(report).values()) for report in by_probe]
        assert own == [[0.25] * 2 + [0.0] * 6, [0.0] * 2 + [0.25] * 6]
        return
    assert first[2:] == second[2:]  # both ranks hold the same averaged gradients
    local = {
        f"rank={rank} part={rank} id={i}": 1 / (2 * len(SHARDS[rank]))
        for rank in (0, 1)
        for i in SHARDS[rank]
    }
    assert faults(by_record) == ({} if scaled else local)
    by_id = {position.split()[-1]: weight for position, weight in faults(by_record).items()}
    probes = {position.split()[-1]: weight for position, weight in faults(by_probe[0]).items()}
    assert probes == pytest.approx(by_id, rel=1e-6)
