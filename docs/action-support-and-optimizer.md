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
the fallback is applied. Keep rejected speculative drafts out of the accepted rows.

Use `forbidden_mass` if the sampler can sum probability over the independently
forbidden actions during capture. Use `atol` to set the allowed forbidden mass and
`sum_atol` for full-distribution normalization. When the sampler provides only the
chosen action, require `chosen_legal` to verify legality. Requiring either of the other
checks also makes its evidence mandatory.

## Check which optimizer owns each parameter

Declare each optimizer's groups in index order using names from the model. Any alias
covers the same parameter object. Declare intentional sharing in each optimizer that
owns the parameter. Within one optimizer, register the parameter exactly once.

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
if the training configuration freezes them separately. With a flattened or sharded
optimizer, provide a capture with original parameter identities to verify ownership.

For optional dynamic coverage, run an update on an isolated copy. Capture actual
parameter-level step deltas and supply them as `observed_steps` keyed by
`(optimizer_name, parameter_name)`. Supply the independent schedule in
`expected_steps`, including explicit zeros for planned skips. An AMP overflow skip,
a step with `grad=None`, and a step with a zero gradient can produce different step
counts. Read the relevant optimizer's counters or instrument parameter-level
updates to distinguish them. To verify frozen values, pass independent copies in
`before` and `after` keyed by parameter name, then require `frozen_values`.
