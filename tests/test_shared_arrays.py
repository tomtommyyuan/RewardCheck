"""Independent captures must not silently share an in-place simulator's writes."""

import pytest

from rewardcheck import rollout, sensitivity, terms
from rewardcheck._arrays import _shared


def test_shallow_copies_and_independent_lists():
    actor = [[0.0, 1.0], [1.0, 2.0]]
    ids = [11, 12]
    assert (
        rollout.check_observations(actor, actor.copy(), actor_ids=ids, stored_ids=ids).status
        == "UNKNOWN"
    )
    assert not _shared(actor, [r.copy() for r in actor])
    assert not _shared([1, 2, 3], [1, 2, 3])
    assert not _shared([(0, 1)], [(0, 1)])
    # A contradictory pairing is still visible.
    wrong = rollout.check_observations(actor, actor.copy(), actor_ids=ids, stored_ids=ids[::-1])
    assert wrong.status == "FAIL"


@pytest.mark.sb3
@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_overlapping_replay_windows_and_disjoint_columns(backend):
    import numpy as np
    import torch

    buf = np.zeros((25, 4, 6), dtype=np.float32)
    if backend == "torch":
        buf = torch.from_numpy(buf)
    copy = buf.copy() if backend == "numpy" else buf.clone()
    assert not _shared(buf, copy)
    assert not _shared(buf[1:7], buf[7:13])
    assert not _shared(buf[..., 0], buf[..., 1])
    assert not _shared(buf[::2], buf[1::2])
    assert _shared(buf[:-1, 0, 0], buf[1:, 0, 0])
    assert _shared(buf[1:], buf[:-1])
    assert _shared(buf[::3, :, 1:4], buf[1::2, :, 3:5])
    keys = range(24)
    paired = rollout.check_observations(buf[:-1], buf[1:], actor_ids=keys, stored_ids=keys)
    assert paired.status == "UNKNOWN"
    assert rollout.check_observations(buf[:-1], copy[1:], actor_ids=keys, stored_ids=keys).ok
    assert terms.check_arrays(terms={"move": buf[..., 0]}, rewards=buf[..., 1]).ok
    assert (
        terms.check_arrays(terms={"move": buf[:-1, :, 0]}, rewards=buf[1:, :, 0]).status
        == "UNKNOWN"
    )
    assert not sensitivity.check_arrays(
        terms={"term": buf[:-1, :, 0]},
        rewards=buf[1:, :, 0],
        values=copy[:-1, :, 0],
        advantages=copy[:-1, :, 0],
        dones=copy[:-1, :, 0],
        last_values=[0] * 4,
        gamma=0.99,
        gae_lambda=0.95,
    ).metrics


@pytest.mark.sb3
def test_numpy_strides_match_independent_reference():
    from itertools import product

    import numpy as np
    import torch

    base = np.arange(2000, dtype=np.int32).reshape(40, 5, 10)
    views = [
        base,
        base[:, 0, 0],
        base[2:18],
        base[18:21],
        base[::3],
        base[5::3],
        base[1:22:2],
        base[::-1],
        base[::-2, :, ::3],
        base[2:5, :, :2],
        base[:, 0, :],
        base[:, 1, :],
        base[..., 3:6],
        base[..., 6:8],
        base[:, 1, 1:7].T,
        base[:0],
        base.view(np.int16)[::5, 0, 1::2],
    ]
    for x, y in product(views, repeat=2):
        assert _shared(x, y) == np.shares_memory(x, y), (x.shape, y.shape)
        assert _shared(x.data, y) == np.shares_memory(x, y)
        assert _shared(x.data.toreadonly(), y.data) == np.shares_memory(x, y)
    assert _shared(torch.from_numpy(base[1:]), base[:-1])


def test_memoryviews_follow_the_exporter_through_slices():
    data = bytearray([1, 0, 1, 0])
    row = memoryview(data)
    assert _shared([row[1:]], [memoryview(data)[:-1].toreadonly()])
    assert not _shared(row, memoryview(data.copy()))
    assert not _shared(row, row[:0])


def test_mps_buffer_handles_can_be_closer_than_the_size_of_a_tensor():
    from types import SimpleNamespace

    def tensor(handle, offset=0, length=1024):
        return SimpleNamespace(
            device="mps:0",
            shape=(length,),
            stride=lambda: (1,),
            element_size=lambda: 4,
            data_ptr=lambda: handle + 4 * offset,
            untyped_storage=lambda: SimpleNamespace(data_ptr=lambda: handle),
            tolist=lambda: pytest.fail("storage checks should only read metadata"),
        )

    # The first buffer's view and the second buffer have identical data_ptr values.
    assert not _shared(tensor(1024, 256), tensor(2048))
    assert _shared(tensor(1024), tensor(1024, 256))
    assert not _shared(tensor(1024, length=256), tensor(1024, 256))


@pytest.mark.sb3
def test_buffer_without_address_cannot_establish_independence_from_cpu_arrays():
    import numpy as np
    import torch

    data = bytearray([1, 0, 1, 0])
    row = memoryview(data).toreadonly()
    for array in (np.frombuffer(data, dtype=np.uint8), torch.frombuffer(data, dtype=torch.uint8)):
        assert _shared(array, row)
        assert _shared([row], array)


@pytest.mark.sb3
def test_sequences_of_tensor_views_even_across_frameworks():
    import numpy as np
    import torch

    x = np.eye(3, dtype=np.float32)
    t = torch.from_numpy(x)
    assert _shared([t[0, 0]], [t[0, 0]])
    assert _shared([x[1]], [t[1:]])
    assert not _shared(list(t), list(x.copy()))
    assert not _shared(list(x[:, 0]), list(x[:, 0]))  # NumPy scalars are values
    assert not _shared(list(t[:, 0]), tuple(t[:, 1]))
    assert _shared(list(t[:, 0]), tuple(t[:, 0]))
    assert _shared(list(t[:, 0]), t[:, 0])
    assert _shared([[[t[1:]]]], [[x[2]]])
    r = terms.check_arrays(
        terms={"goal": list(t)}, rewards=x, payments={"goal": terms.Payment(tuple(x))}
    )
    assert r.coverage == {"sum": "UNKNOWN", "payments": "UNKNOWN"}
    keys = range(len(x))
    assert (
        rollout.check_observations(list(t), list(x), actor_ids=keys, stored_ids=keys).status
        == "UNKNOWN"
    )


@pytest.mark.sb3
def test_nested_tensor_storage():
    import torch

    rows = [torch.ones(2), torch.zeros(2)]
    nested = torch.nested.nested_tensor(rows)
    assert _shared(nested, nested)
    assert _shared(nested, nested.unbind())
    assert terms.check_arrays(terms={"x": nested}, rewards=torch.stack(rows)).ok
    assert rollout.check_observations(
        nested, nested.clone(), actor_ids=[1, 2], stored_ids=[1, 2]
    ).ok


@pytest.mark.sb3
def test_shared_storage_prevents_a_pass_but_does_not_hide_a_conflict():
    import numpy as np

    buf = np.array([1.0, 0.0, 1.0])
    report = terms.check_arrays(
        terms={"goal": buf[1:]},
        rewards=buf[:-1],
        mask=[1, 0],
        payments={"goal": terms.Payment(buf[:-1])},
    )
    assert report.coverage == {"sum": "FAIL", "payments": "FAIL"}
    assert {f.position for f in report.findings if f.status == "FAIL"} == {"env=0 t=0"}
    invalid = terms.Payment([1, 1], np.array(["positive", "negative"]))
    assert (
        terms.check_arrays(terms={"x": [1, 1]}, rewards=[1, 1], payments={"x": invalid}).status
        == "UNKNOWN"
    )


@pytest.mark.sb3
def test_object_array_shallow_copy_is_not_an_independent_snapshot():
    from copy import deepcopy

    import numpy as np

    a = np.empty(2, dtype=object)
    a[:] = [[1.0, 2.0], [3.0, 4.0]]
    b = a.copy()
    a[0][0] = 6.0
    assert b[0][0] == 6.0
    keys = {"actor_ids": [1, 2], "stored_ids": [1, 2]}
    assert rollout.check_observations(a, b, **keys).status == "UNKNOWN"
    assert terms.check_arrays(terms={"x": a}, rewards=b).status == "UNKNOWN"
    assert terms.check_arrays(terms={"x": a}, rewards=deepcopy(b)).ok
    assert rollout.check_observations(a, deepcopy(b), **keys).ok
    b[1] = [4.0, 4.0]
    assert rollout.check_observations(a, b, **keys).status == "FAIL"
    assert terms.check_arrays(terms={"x": a}, rewards=b).status == "FAIL"


@pytest.mark.sb3
@pytest.mark.parametrize("as_array", [False, True])
def test_structured_object_fields_retain_their_storage_and_precision(as_array):
    from copy import deepcopy

    import numpy as np

    a = np.empty(2, dtype=[("sensor", [("row", object)])])
    rows = a["sensor"]["row"]
    for i in range(2):
        rows[i] = np.array([float(i)]) if as_array else [float(i)]
    b = a.copy()
    rows[0][0] = 2
    assert b["sensor"]["row"][0][0] == 2
    keys = {"actor_ids": [1, 2], "stored_ids": [1, 2]}
    assert _shared(a, b) and _shared(a[0], b[0])
    assert rollout.check_observations(a, b, **keys).status == "UNKNOWN"
    assert terms.check_arrays(terms={"x": a}, rewards=b).status == "UNKNOWN"
    independent = deepcopy(a)
    assert rollout.check_observations(a, independent, **keys).ok
    assert terms.check_arrays(terms={"x": a}, rewards=independent).ok
    rows[0] = np.array([2], dtype=np.float16)
    assert terms.check_arrays(terms={"x": a}, rewards=independent).status == "UNKNOWN"


@pytest.mark.sb3
def test_nested_object_columns_preserve_storage_and_precision():
    import numpy as np

    a = np.empty(2, dtype=object)
    backing = np.eye(2)
    a[:] = list(backing)
    assert _shared(a, backing)
    assert terms.check_arrays(terms={"x": a}, rewards=backing).status == "UNKNOWN"
    a[0] = backing[0].astype(">f2")
    assert terms.check_arrays(terms={"x": a}, rewards=backing.copy()).status == "UNKNOWN"


@pytest.mark.sb3
def test_event_column_must_be_independent_of_the_total_even_for_a_view():
    import numpy as np

    rewards = np.array([1.0, 0.0])
    result = terms.check_arrays(
        terms={"x": rewards.copy()}, rewards=rewards, payments={"x": terms.Payment(rewards.view())}
    )
    assert result.coverage == {"sum": "PASS", "payments": "UNKNOWN"}


@pytest.mark.sb3
def test_object_arrays_preserve_tuple_ids_when_materializing_vectors():
    import numpy as np

    ids = np.empty(2, dtype=object)
    ids[:] = [(0, 0, 0, t) for t in (11, 12)]
    assert rollout.check_loss("actor", expected_ids=ids, consumed_ids=ids[::-1]).ok
