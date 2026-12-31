# Action support and optimizer registration

## Check the mask used to sample an action

Record each accepted action with its environment step or request and token position.
Derive the legal mask independently from the state before the action or the accepted
prefix before the token. Bring all columns into the same ID order. Each row shares a
zero-based action axis, with `True` or `1` marking a legal action.

```python
import random

from rewardcheck import support

# Two requests in different states. Each state independently permits one action.
ids = [("request-a", 0), ("request-b", 0)]
state = [0, 1]
allowed = [[action == state[i] for action in range(2)] for i in range(2)]
applied_mask = [[1, 0], [0, 1]]  # Capture this from the sampler.
probabilities = [[float(flag) / sum(row) for flag in row] for row in applied_mask]
sampler = random.Random(0)
chosen = [sampler.choices(range(2), weights=row)[0] for row in probabilities]

report = support.check_arrays(
    ids=ids, chosen=chosen, allowed=allowed,
    applied_mask=applied_mask, probabilities=probabilities,
)
report.assert_ok(require=("chosen_legal", "mask_match", "forbidden_mass"))
```

Capture the effective mask used by the constraint stage and the distribution after
all sampler transforms. When every action is disabled, declare an allowed fallback
with `fallback={row_id: action_index}` and capture the mask and distribution after
the fallback is applied. The index can be a Python integer or a NumPy integer
such as the result of `np.argmax`. Keep rejected speculative drafts out of the accepted rows.

Use `forbidden_mass` if the sampler can sum probability over the independently
forbidden actions during capture. Use `atol` to set the allowed forbidden mass and
`sum_atol` for full-distribution normalization. When the sampler provides only the
chosen action, require `chosen_legal` to verify legality. Requiring either of the other
checks also makes its evidence mandatory.

Keep the rule storage separate from the chosen actions, effective masks and
probability evidence. Overlapping views leave the affected check `UNKNOWN`.
For example, `rules.data` is a view of the NumPy rules array, even if made
read-only. A `memoryview` is checked against its exporting array, so slicing
after export can give a conservative `UNKNOWN`. The same applies when a raw
buffer cannot be located relative to a CPU array.
A missing value cannot hide a known forbidden action or a conflicting mask bit.
A pass covers legality and forbidden mass for the supplied row order. Swapping
distributions between rows with identical legal sets can go undetected. Retain
request IDs and token positions at capture time to check the join independently.

### Probability precision

By default the allowed forbidden mass is zero and the probability sum may differ
from one by up to `1e-6`. The report lists both problems if both limits are exceeded.
For FP16 or BF16 probabilities, a normalization gap explainable by rounding
each recorded value by half a unit in its last place gives `UNKNOWN`. The assertion
still blocks. Only values with a recorded half-precision dtype contribute to the
rounding allowance. For a NumPy row, `list(row)` retains scalar dtypes while
`row.tolist()` converts the values to Python numbers.

Prefer capturing the distribution before rounding or accumulating forbidden
mass in high precision at the sampler. Calibrate `sum_atol` on clean distributions
from the same device, vocabulary size and dtype. For example, three equally
likely choices rounded to BF16 sum to 1.001953125. Setting `sum_atol=0.002`
covers this example and leaves the forbidden mass limit at zero.

## Check which optimizer owns each parameter

Declare each optimizer's groups in index order using names from the model. Any alias
covers the same parameter object. Declare intentional sharing in each optimizer that
owns the parameter. Within one optimizer, register the parameter exactly once.
Give each optimizer object a single name. Listing one Adam instance as both
`actor` and `critic` fails `ownership` and leaves its `update_counts` at `UNKNOWN`
because both names read the same counter.

```python
import torch
from torch import nn

from rewardcheck import optimizer

model = nn.Module()
encoder = nn.Linear(2, 2, bias=False)
model.actor = encoder
model.critic = encoder
model.head = nn.Linear(2, 1, bias=False)
adam = torch.optim.Adam([encoder.weight, model.head.weight])

report = optimizer.check_parameters(
    model=model,
    optimizers={"adam": adam},
    expected_groups={"adam": [("actor.weight", "head.weight")]},
)
report.assert_ok(require=("ownership", "duplicate_registration", "missing_registration",
                          "frozen_registration"))
```

Parameters with `requires_grad=False` are frozen. Pass additional aliases in `frozen`
if the training configuration freezes them separately. When the model or optimizer
uses flattened or sharded parameters, capture the original parameter identities.
Ownership that depends on a missing mapping remains `UNKNOWN`.

For optional dynamic coverage, run an update on an isolated copy. Capture actual
parameter-level step deltas and supply them as `observed_steps` keyed by
`(optimizer_name, parameter_name)`. Supply the independent schedule in
`expected_steps`. Use separate dictionaries. Include every registered or declared
optimizer and parameter pair in both, with explicit zeros for planned skips.
A pair omitted from both maps leaves `update_counts` at `UNKNOWN`. A positive count
for a known non-owner or frozen parameter fails. An AMP overflow skip,
a step with `grad=None`, and a step with a zero gradient can produce different step
counts. Read the relevant optimizer's counters or instrument parameter-level
updates to distinguish them. To verify frozen values, pass independent copies in
`before` and `after` keyed by parameter name, then require `frozen_values`.

A plain `model.state_dict()` or a view such as `weight.detach().numpy().data`
on CPU can change in place during training. Take detached clones before the
update and again afterward. The following example runs one
Adam step on a disposable model and reads the parameter's own counter.

```python
import torch
from rewardcheck import optimizer

model = torch.nn.Linear(2, 1)
model.bias.requires_grad_(False)
adam = torch.optim.Adam([model.weight])
schedule = {("adam", "weight"): 1}
before = {"bias": model.bias.detach().clone()}
initial = int(adam.state.get(model.weight, {}).get("step", 0))

model(torch.ones(1, 2)).sum().backward()
adam.step()
delta = int(adam.state[model.weight]["step"]) - initial

report = optimizer.check_parameters(
    model=model,
    optimizers={"adam": adam},
    expected_groups={"adam": [("weight",)]},
    expected_steps=schedule,
    observed_steps={("adam", "weight"): delta},
    before=before,
    after={"bias": model.bias.detach().clone()},
)
report.assert_ok(require=("ownership", "update_counts", "frozen_values"))
```

Dense snapshots must match the original parameter shape. The checker compares
large dense tensors in blocks and reports the first changed element in row-major
order. A definite change fails even if an earlier cell contains NaN. If no
change can be shown, missing or nonfinite values leave `frozen_values` at
`UNKNOWN`. Sparse or unmaterialized snapshots also give `UNKNOWN`.
A model with no parameters and an optimizer with only empty slots cannot
establish registration coverage.
