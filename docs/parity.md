# Compare the engine's log probabilities with the trainer's

[Quickstart](../README.md#quickstart) · [Find your trainer](frameworks.md) · [How it works](how-it-works.md#log-probability-parity) · [Real bugs and results](validation/parity.md) · [Sample cases](../examples/parity)

An LLM trainer assumes that its tokens were sampled from the policy it is about to update. The inference engine and the trainer compute that policy with different code. If the two disagree, importance ratios are wrong and no error is raised.

`rewardcheck.parity` compares the two scores of every sampled token. It names the first token out of limits in each response, the side to look at and **the next measurement to take**.

| Score | Taken from | What it answers |
|---|---|---|
| **A** | The engine, while it sampled | Which probability was recorded? |
| **B** | The same engine, scoring the finished response in one prefill | Does the engine agree with itself? |
| **C** | The trainer, same tokens, same frozen weights | Does the trainer agree with the engine? |

Start with A and C. The report asks for B when it would help.

- [Check one batch](#check-one-batch)
- [Record what the comparison needs](#record-what-the-comparison-needs)
- [Set the limits](#set-the-limits)
- [Capture a batch](#capture-a-batch) from verl, slime or another trainer
- [Follow the next step](#follow-the-next-step)
- [Test a fix before you adopt it](#test-a-fix-before-you-adopt-it)
- [Not covered](#not-covered)

## Check one batch

```python
from rewardcheck import parity

case = parity.from_arrays(
    rollout=[[-0.11, -0.69, -0.02, -1.20]],  # A, one row per response
    actor=[[-0.11, -0.70, -1.52, -1.21]],  # C, the same tokens
    evidence=parity.Evidence(
        rollout_revision="step17",
        actor_revision="step17",
        source="frozen_recompute",
        inputs_matched=True,
        raw_t1_unfiltered=True,
    ),
)
report = parity.check(case, gate=parity.Gate(max_p99=0.15, max_tail_rate=0.05, min_tokens=4))
print(report)
```

```text
FAIL [arrays, A engine vs C trainer, responses=1, tokens=4, weights=step17, limits p99 0.15 and 5.00% beyond x2 (engineering limits)]
  FAIL parity_p99 expected=0.15 observed=1.5 delta=+1.35 99% of the tokens should stay within this gap
  FAIL parity_tail expected=0.05 observed=0.25 delta=+0.2 share of tokens whose probability changed by more than x2
  FAIL parity_token sample=0 response_token=2 expected=-0.02 observed=-1.52 delta=-1.5 the only token off by more than 0.693
  coverage: scores=FAIL sampling=UNKNOWN correction=NOT_CHECKED
  next: collect_prefill_B_and_repeats
```

Read `report.coverage` in Python or `coverage` in the JSON report.

| Field | What it tells you |
|---|---|
| `scores` | The verdict on the recorded scores and evidence, including any prefill and repeat checks, with the sampling comparison excluded. |
| `sampling` | Whether A agrees with `processed` on the active sampled tokens, allowing for rounding. A declaration alone leaves this UNKNOWN. Agreement cannot verify the rest of the distribution. |
| `correction` | Always NOT_CHECKED here. Call [`check_correction`](#check-the-correction-that-reaches-the-loss) on the weights and mask read by the loss. |

A score-only check can pass without a sampling record. If your job requires both, check `report.ok and report.coverage["sampling"] == "PASS"`. A disagreement fails the overall check. Providing processed scores on only some active rows leaves an otherwise passing check UNKNOWN. A processed row with the wrong number of tokens fails the sampling check. Both cases retain all valid engine and trainer scores for the separate score verdict.

Set `source="bypass_copy"` and the same numbers give **UNKNOWN**. There the trainer reuses the engine's scores, so even a difference of zero proves nothing.

From a shell, check a saved case. This [sample](../examples/parity) comes from a small model whose engine started four responses from prompt states cached before the last weight update.

```bash
rewardcheck parity check examples/parity/stale-prefix-cache --baseline examples/parity/limits.json
```

```text
FAIL [arrays, A engine vs C trainer, responses=8, tokens=768, weights=7, limits p99 0.161164 and 0.26% beyond x2 (4 healthy runs, 9216 tokens)]
  FAIL parity_p99 expected=0.161164 observed=0.436607 delta=+0.275443 99% of the tokens should stay within this gap
  FAIL parity_tail expected=0.00260643 observed=0.00390625 delta=+0.00129982 share of tokens whose probability changed by more than x2
  FAIL parity_token sample=s7 response_token=11 expected=-0.689271 observed=-1.75032 delta=-1.06105 the only token off by more than 0.693
  FAIL parity_token sample=s4 response_token=0 expected=-0.869394 observed=-1.85453 delta=-0.985132 the only token off by more than 0.693
  FAIL parity_token sample=s5 response_token=2 expected=-3.58612 observed=-4.28139 delta=-0.69527 the only token off by more than 0.693
  UNKNOWN parity_prefill A/B exceeds the limits on repeat scores, parity_p99 at all tokens: 99% of the tokens should stay within this gap
  note: prefill agrees with the trainer at 27 of 27 tokens beyond the limit, so look at the generation path, its cache and what it records as the score
  coverage: scores=FAIL sampling=UNKNOWN correction=NOT_CHECKED
  next: compare_score_definition_first_token_and_cache
```

The command also writes `report.json` next to the case. It holds every measurement, the evidence and what was left open. For each response it names the first token beyond the ratio and the one with the largest gap. Exit codes suit a CI job.

| Code | Status | Meaning |
|---:|---|---|
| 0 | PASS | The scores stay within the limits on this batch |
| 1 | FAIL | The report names a contradiction |
| 2 | UNKNOWN | Evidence is missing, nothing was decided |
| 3 | ERROR | The command could not run |

## Record what the comparison needs

Different weights, other input tokens or another definition of the score all look like a defect. RewardCheck asks for this evidence before it judges a number. **What you leave out never turns into a pass.**

| `Evidence` | What to record |
|---|---|
| `rollout_revision`, `actor_revision` | The weights each side scored with. If the job does not number them, give both the same name only when you know they were equal. |
| `source` | `"frozen_recompute"` for a separate pass with the old weights, `"pre_update_forward"` for a training forward before the first optimizer step. `"bypass_copy"` and `"live_forward"` cannot stand in for C, and neither can the `ref_log_probs` of a reference model. |
| `inputs_matched` | `True` once the token IDs of prompt and response were compared. Pass `engine_ids` to have RewardCheck compare them. |
| `raw_t1_unfiltered` | `True` for temperature 1 without top-p, top-k, penalties or dropout. |
| `selected` | Set `True` for responses retained by reward, rejection or another outcome filter. This skips the mean-ratio diagnostic. Score limits and direct contradictions still apply to the retained tokens. |
| `transform` | Instead of raw scores, what both sides applied, such as `"temperature=0.8"`. |
| `environment` | Devices, precision, commits and parallel layout. Limits only apply where they were measured. |
| `synchronous` | `True` if the job promises equal weights. Different revisions are then a FAIL instead of UNKNOWN. |
| `bitwise` | `True` if the stack promises bit-identical scores. Otherwise identical scores are treated as a copy, also when one side was rounded to half precision or to a few decimals. |
| `run_id` | A name for this run alone. Limits never judge a run they were taken from. |

Fillers such as `None`, `"unknown"` or SGLang's `"default"` count as not recorded. A copy that was altered at more than a few tokens cannot be recognized, so state `source` as it is.

A diagnostic run often leaves out what the job does, such as top-p. Save its options as `options` and those of the job as `job_options`. The report then lists what differs and says that nothing in it speaks for the options of the job.

```python
run = ["rollout.top_p=1.0", "rollout.n=1"]  # and the rest
job = ["rollout.top_p=0.95", "rollout.n=1"]  # listed the same way, overrides or all settings
parity.save(case, "runs/probe1", framework="verl", options=run, job_options=job)
```

Two findings can point to a problem even without weight revisions.

- The two sides hold different tokens, lengths or masks.
- The trainer's scores fit the neighboring token or another response far better than chance allows. The report names the response.

The empirical mean of `exp(C - A)` is a diagnostic. Even for an independent trainer, its conditional expectation equals the trainer’s probability mass on the sampling support only if A represents the actual sampling distribution. Rare outcomes, rounding, filtering and outcome selection can move the sample mean. Ratios are capped at `exp(20)` for this diagnostic. A mean shift alone gives **UNKNOWN** and a suggested follow-up. It cannot identify an exact excluded mass or override missing evidence.

## Set the limits

Rounding differs between devices, engines and precisions. Take limits from runs you trust and fix them before you look for a fault.

```bash
rewardcheck parity baseline runs/healthy1 runs/healthy2 runs/healthy3 --holdout runs/fresh --output healthy.json
rewardcheck parity check runs/step17 --baseline healthy.json
```

Use `--holdout` once per independent healthy case you want to test before saving. These cases and their repeat scores must pass with the fitted limits. They never widen the limits. An unsuccessful check leaves any existing baseline file untouched. The option is useful for catching a noisy environment before enabling a CI check.

Use three or more healthy runs with different prompts, each about as large as the batches you will check. Record a distinct `run_id` for every baseline run and every held-out check, plus the same `environment` for all of them. Include device, dtype, model, engine version, parallelism and score mode. The baseline rejects repeated IDs and identical sets of active A/C score rows, even if renamed or reordered. These checks cannot prove independence. Hold out fresh jobs and measure alarm rates by prompt group and length, especially when errors cluster within responses. Rebuild old limits to enable duplicate detection. Without a history, set limits by hand with `parity.Gate` or `--max-p99` and `--max-tail-rate`, and `--min-prompts` for a batch with fewer than eight prompts. The report then calls them engineering limits. Without any limits you get the measurements and **UNKNOWN**.

| Limit | What it bounds | `baseline` sets it to |
|---|---|---|
| `max_p99` | The gap <code>&#124;C - A&#124;</code> that 99% of the tokens stay within | 1.5 times the worst run |
| `max_tail_rate` | The share of tokens whose probability changes by more than `ratio`, 2 by default | 1.5 times the worst run, plus three tokens of the smallest run |
| `max_gap` | The gap of any single token | 3 times the largest, at least a factor of `ratio` squared |
| `min_tokens` | The least tokens for a verdict, also for each of your `buckets` | 256 |
| `min_prompts` | The different prompts a pass needs, since the tokens of one response are not independent samples. The turns of one conversation count as one. A single prompt is enough to show a fault. | 8 |

The file also names the runs, the environment and the longest sequence behind the limits. They never judge those runs or another environment, and the report says so when a case is more than twice as long.

Averages hide small defects. The check also looks at first and last tokens, short and long prefixes, your own `buckets` and the densest stretch inside each response. It compares each with the rest of the batch and allows for the number of places it looked at.

**Set a per-token limit for rare faults.** One token with a threefold change can pass both the p99 and tail-rate checks, even after calibration. If such a change is unacceptable, set a bound in nats before testing. For example, `--max-p99 0.15 --max-tail-rate 0.05 --max-gap 1.0` fails any gap above 1 nat (a factor of about 2.72). The CLI requires a finite `--max-gap` of at least ln 2 with manual limits. A baseline supplies its own limit. Check the false alarm rate on fresh runs in your environment.

## Capture a batch

Copy the scores after the trainer has scored the old policy and **before** rollout correction, which overwrites the mask. If it already ran, pass the earlier mask. The report counts tokens that the engine scored and the mask hides. A batch that would fail with them does not pass.

A few complete responses now and then are enough, a job need not store every step.

### verl

Set `actor_rollout_ref.rollout.calculate_log_probs=True`. In [`_compute_old_log_prob`](https://github.com/verl-project/verl/blob/8cbf2fe24c5eaf359170a88ca4c6ef715411b9d3/verl/trainer/ppo/v1/trainer_base.py#L1905), right after `metrics.update(calculate_debug_metrics(data))`, call `save_case(self, batch, tq)` every 50 steps or so. It stores about 64 responses.

```python
import uuid

from omegaconf import OmegaConf

from rewardcheck import parity


def save_case(trainer, batch, tq):
    names = ["input_ids", "prompts", "responses", "response_mask", "rollout_log_probs", "old_log_probs"]
    keys = batch.keys[:: max(1, len(batch.keys) // 64)]  # spread over the whole batch
    data = tq.kv_batch_get(keys=keys, partition_id=batch.partition_id, select_fields=names)
    steps = {tag[name] for tag in batch.tags for name in ("min_global_steps", "max_global_steps")}
    config, rollout = trainer.config, trainer.config.actor_rollout_ref.rollout
    unfiltered = rollout.top_p == rollout.get("repetition_penalty", 1) == 1
    unfiltered = unfiltered and rollout.top_k in (-1, 0)
    copied = (config.algorithm.get("rollout_correction") or {}).get("bypass_mode")
    evidence = parity.Evidence(
        rollout_revision=str(steps.pop()) if len(steps) == 1 else None,
        actor_revision=str(trainer.global_steps - 1),
        source="bypass_copy" if copied else "frozen_recompute",
        inputs_matched=True,  # verl keeps one copy of the token IDs, both sides read it
        raw_t1_unfiltered=unfiltered and rollout.temperature == 1,
        environment="8x H100, bf16, model revision m1, verl 8cbf2fe2, SGLang tp=2, Megatron tp=4",
        run_id=uuid.uuid4().hex,
    )
    case = parity.from_verl(data, keys=keys, evidence=evidence)
    options = OmegaConf.to_container(config, resolve=True)
    parity.save(case, f"runs/step{trainer.global_steps}", framework="verl", options=options)
```

- In bypass mode the function returns early, with the engine's scores in place of the trainer's. Such a batch proves nothing. Call `save_case` before that `return` too, and the report says so.
- `inputs_matched=True` is your statement. If your agent loop keeps the prompt and response IDs the engine reported, pass them as `engine_ids` to have them compared.
- If the engine records the experts of a mixture-of-experts model, add `"routed_experts"` to `names`.

Check the engine’s actual `logprobs_mode`. Declare `transform="temperature=0.8"` only if the stored scores and the trainer both applied exactly that temperature. Raw vLLM scores precede sampling transformations. Processed scores include them and are normalized again after top-p or top-k, while the trainer's are not. The two then differ by definition.

If you already applied rejection sampling, set `after_correction=True` and pass the original response mask as `mask=`. Rejection alone can leave no weights or other marker. A repeated score can be a rejected token shared by multiple completions. Never rely on the padding heuristic to reconstruct a lost mask.

`from_verl` cross-checks the trainer's `input_ids` against the split fields, including attended tool outputs. An active row missing response IDs cannot establish a batch-wide match. Errors on other rows remain visible. An unpadded `input_ids` row can supply the prompt when the split prompt is missing. When you provide `engine_ids`, the full forward must match. A missing trainer prompt fails even if the responses match and you set `inputs_matched=True`. Pass `attention_mask` on padded batches to distinguish tool output from padding. An ambiguous boundary leaves the comparison UNKNOWN.

Record both weight bounds per generated answer. In slime, record a version for every generation segment. Partial records cannot establish a common revision.

`from_verl` also reads a padded `DataProto`, a `TensorDict` or a plain dictionary with the same names. To test engine and trainer without training, [this patch](../patches/verl-capture.patch) adds an optional `--capture-dir` to verl's own `scripts/rollout_logprob_diff.py`. It also numbers the script's weight updates, so that a capture can name them.

The patch is tested against verl [8cbf2fe](https://github.com/verl-project/verl/commit/8cbf2fe24c5eaf359170a88ca4c6ef715411b9d3) and [5b33761](https://github.com/verl-project/verl/commit/5b337616684d54adbecea4186599725c6c9ce13b). Refit rounds in one job share a run ID. Both the patch and the adapter accept empty dictionaries or `None` in verl’s `multi_modal_inputs` for text-only rows. If any row includes media, matching token IDs alone leave input equality UNKNOWN. An explicit token mismatch still fails. Check worker versions yourself. The fingerprint reflects the driver’s view of the model, dtype, library versions, layout and scoring configuration. For SGLang, `SGLANG_RETURN_ORIGINAL_LOGPROB` can select raw scores.

### slime

Start the job with `--dump-details runs/dump --get-mismatch-metrics`. The second option makes slime score the old policy in a pass of its own.

```python
import torch

from rewardcheck import parity

kinds = ("rollout_data", "train_data")
rollout, train = (torch.load(f"runs/dump/{kind}/0.pt", weights_only=True) for kind in kinds)
evidence = parity.Evidence(
    actor_revision="1",
    source="frozen_recompute",
    raw_t1_unfiltered=True,
    environment="8x H100, slime 7acc8813, SGLang tp=2, Megatron tp=4",
)
case = parity.from_slime(rollout, train, evidence=evidence)
parity.save(case, "runs/rollout0", framework="slime")
```

Samples are matched by their rollout position, never by the order in which ranks were gathered. Tokens, lengths and masks of both dumps are compared on the way. slime stores the engine's weight version on every sample but not the trainer's. In a synchronous run from step zero that sends weights after each rollout, rollout `N` trains on version `N + 1`.

Without `--get-mismatch-metrics` the dump holds the scores of the training forward. They count as C only when each rollout takes one optimizer step, which RewardCheck reads from the dump.

To try an option of the trainer on the same responses, add `--load-debug-rollout-data 'runs/dump/rollout_data/{rollout_id}.pt'` and a new `--dump-details` directory. slime then trains on the stored responses and starts no engine, so A stays as it was. The optimizer still runs. Use an isolated copy of the job and read rollout 0 only. An option of the engine needs a run with the engine.

### Another trainer

Pass rows of any length to `from_arrays`. It reads lists, NumPy and JAX arrays, and Torch tensors, nested ones included.

- `mask` leaves out padding and tool output. Without one, rows that end in equal scores or in zeros on both sides look padded, and the result is **UNKNOWN**.
- `responses`, `prompts` and `engine_ids` have the token IDs compared. Only all three together prove `inputs_matched`. Without `prompts` a difference in the response is still found.
- `keys` names the responses and `buckets` groups them, for example by length or task.
- `processed` takes the scores after temperature and filters, next to the raw ones in `rollout`. If they differ, the tokens were drawn with other odds than the record says, and the report fails.

vLLM reports one kind of score per engine. To get both, start one engine with `logprobs_mode="raw_logprobs"` and one with `logprobs_mode="processed_logprobs"`, sample with the same seeds and keep the responses whose tokens are equal. Raw scores alone [hide a temperature or a filter](validation/parity.md#a-live-engine).

### Score B

`sglang_requests` builds one `/generate` payload per response. Send them to a replica that holds the same weights and serves no job, so that you can also clear its cache or change how it batches. Then hand the replies to `read_sglang`. It warns when they name no weight version.

```python
payloads = parity.sglang_requests(case)
outputs = {
    key: requests.post(f"{url}/generate", json=payload).json() for key, payload in payloads.items()
}
report = parity.check(case, gate=gate, prefill=parity.read_sglang(case, outputs))
```

For another engine, pass `prefill={key: [(score, token_id), ...]}` with one pair per response token. Engines score a prompt without the sampling transform, so B needs raw scores. Pass a second prefill as `prefill_again` and a second trainer pass as `actor_again`. If one side does not repeat its own numbers, the report asks you to stabilize it first.

B is optional, but it is never ignored. Where A and C agree, B has to agree too, otherwise the report fails on `parity_prefill`. The batch itself is consistent then. The engine's prefill returned scores of other tokens or of another request, and nothing should be built on them. You may leave responses out. Incomplete scores, other token IDs or one value for every token make the report **UNKNOWN**.

The command line reads the same data from `prefill.json`, `prefill_again.json` and `actor_again.json` next to the case.

## Follow the next step

| `next_probe` | What to do |
|---|---|
| `compare_input_ids`, `fix_first_input_divergence` | Compare the token IDs both sides read. The report names the first one that differs. |
| `collect_frozen_recompute` | Score the tokens again with the old weights, without a copy and before an update. |
| `record_weight_revisions`, `resync_same_revision_and_rescore` | Stamp both sides with a weight version. If they differ, send the weights again and repeat. For a job that agreed before its first update, pass that capture with `--before runs/step0`. |
| `recapture_raw_scores_at_temperature_1` | Check for a temperature, a filter, a penalty or selection after sampling. Record raw scores at temperature 1 or declare the shared transform. |
| `calibrate_on_healthy_runs`, `collect_more_responses` | The limits do not cover this case yet, or it holds too few tokens or prompts. |
| `complete_the_capture`, `fix_invalid_scores` | Scores are missing, not finite or placeholders, or the mask hides tokens that would fail. |
| `fix_token_or_row_alignment` | Scores belong to a neighboring token or another response. Look at offsets and the order of gathered rows. |
| `fix_response_mask` | The mask stops one token before the engine did, so the token that ends a response is not trained. |
| `collect_prefill_B_and_repeats` | Get B for the failing responses, twice. A few complete responses are enough. |
| `fix_prefill_scoring` | B is incomplete, or it contradicts A and C while they agree. Check that the prefill scored these tokens with the same weights, then the engine's prompt scoring. |
| `stabilize_engine_then_repeat`, `stabilize_trainer_then_repeat` | This side moves between two passes. Pin the worker, batch and layout. If that is not enough, use deterministic kernels. |
| `compare_score_definition_first_token_and_cache` | B agrees with the trainer. Look at the generation path: prefix cache, first token, recorded value. Compare a cold cache with a warm one, and one request with many at once. |
| `check_weights_then_compare_layers_and_routing` | B agrees with A. A clear temperature fit takes priority. Otherwise check the weights on both sides first. An engine that never received an update agrees with itself too. Then compare layers. |
| `shrink_to_one_sample_and_recapture` | Both gaps are large. Reduce the case to one response. |

### Compare layers

Dump a few layers of one failing response on both sides for [SGLang's comparator](https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/debug_utils/comparator), then read its report.

```python
print(parity.read_layers("runs/probe/layers.jsonl", names=["mlp_output"], layers=range(4)))
```

It names the first comparison that failed its tolerance. It reports discrete expert ID changes separately, even when the comparator accepts them. Tensors that were skipped or missing are listed, because the real start may be among them. A report that was cut short is **UNKNOWN**. An error can shrink in later layers, so a match further down proves nothing about earlier ones.

- The tensor at input position `p` scores the token at `p + 1`. Line both dumps up by input position.
- Compare one side with a second pass of itself first. That shows how large a difference means nothing.
- If dumping needs CUDA graphs switched off, check that the fault is still there without them.

## Test a fix before you adopt it

**Experimental.** Mixture-of-experts models can route a token to different experts on each side. Routing replay (R3) lets the trainer reuse the engine's choice. RewardCheck certifies that option only when all of this holds.

1. The same responses fail without replay, pass with it and **fail again** once it is off, by more than the runs differ among themselves.
2. New short and long prompts at the production batch size stay within the limits, and their gaps are no wider than without replay. When only a few responses are wider, the verdict stays **UNKNOWN** until you test new prompts.
3. Scores still agree after a real update and weight transfer.
4. Throughput keeps at least 95% and memory stays under the limit you gave.

### Plan the runs

Save the failing case with **every option the job was started with**, as Hydra overrides, as command line flags or as the whole config. Without them nobody can tell whether replay is on already. An option that names another file counts as such a gap.

```python
options = ["model_engine=megatron", "actor_rollout_ref.rollout.temperature=1.0"]  # and the rest
parity.save(case, "runs/step17", framework="verl", options=options)
```

```bash
rewardcheck parity check runs/step17 --baseline healthy.json
rewardcheck parity plan runs/step17 --allow prefill,layer_diff,r3 --max-peak-gib 75
```

`plan` proposes replay only when the case holds a complete record of the experts, the option is off and nothing simpler is left to fix. The case also needs its prompts, as many as a pass asks for, and the `environment`, because no trial could be judged without them. Otherwise `plan` says what is missing. The adapters read the experts where the batch holds them, `routed_experts` in verl and `rollout_routed_experts` in slime. For another trainer, name them with `parity.route_id` and pass the result as `Evidence.routes`.

A layer without any recorded expert could be a dense one or a gap in the record. If the model has dense layers, save the case with their number, for example `dense_layers=3`.

slime records the experts only while replay is on. Run it once with `--use-rollout-routing-replay --debug-rollout-only` to store them, then [train on that dump](#slime) without the option. That second run is the case to save, and `r3_control` repeats it.

A plan inherits the pre-update case from `check --before`. You can also specify `plan --before runs/start`. With the Python API, pass the earlier capture to `check(before=...)` and its saved path to `Plan.save(path, case, before="runs/start")`. The current case, the earlier case and all repeat measurements must match what `check` actually compared, even when a substitution would lead to identical steps.

Version 2 records paths relative to the plan and checks the manifest, token files, repeat scores, earlier case and limits for changes. After adding a measurement, or when migrating an old report or plan, rerun `check` and `plan`. Move the entire experiment together to preserve relative paths.

`plan.json` is a list for people to read. It names the samples and the options of each step and holds no commands. The limits in it are fixed before the first run. If the case or the file changes, `verify` refuses it, so plan again. **RewardCheck starts no process and the default budget is zero.**

### Store the runs

Run the steps with your own launcher. Each one gets a directory `runs/step17/trials/<step>/` with a `receipt.json` that states its `gpu_minutes`.

| Step | Store next to the receipt | Also in the receipt |
|---|---|---|
| `prefill` | `prefill.json`, `prefill_again.json`, `actor_again.json` | |
| `layer_diff` | `layers.jsonl` from the comparator | `expected` with the `names` and `layers` it should hold |
| `r3_control`, `r3_replay`, `r3_rollback` | A capture of the same responses, tokens, buckets and engine scores | |
| `holdout_short_original`, `holdout_short_recipe`, the same for `long` | A capture of new prompts, the same ones for both | `production_batch` |
| `after_update` | A capture after one optimizer step and weight transfer | `update_finite`, `weights_changed`, `loss_inputs` |
| `performance` | | `tokens_per_s` with `original` and `recipe`, `equal_work`, `peak_gib`, `options`, `environment` |

Write captures with `parity.save`, including the original prompt and response IDs. Public copies cannot certify a replay. Original controls may exceed numerical limits, but missing inputs, invalid scores, unexplained masks and other measurement errors block certification. The verifier checks each supplied prefill and repeat before accepting a control, a rollback or a holdout.

Repeat checks cover all shared positions, including those where A and C agreed. The same limits apply to the batch, declared buckets, slices such as first tokens and stretches within a response. For example, four first tokens can disagree enough to block certification even if the overall p99 is small. Each prefill must agree with A, including where both prefills scored the same tokens. The verifier records the findings in `trials.jsonl` and uses them for certification even if `next_probe` stays the same.

A run counts only if all of this holds.

- It lists the options it ran with, and they equal those in `plan.json`. The name of a run, its records, its evaluation, its data files, seeds and length and the checkpoint it starts from may differ.
- It has a `run_id` of its own, and the `environment` and the weight revision of the case. All runs start from one checkpoint.
- `r3_control` fails again at most of the tokens that failed in the case. Otherwise recording the experts changes the failure, or it comes and goes.
- It makes the same statements about its scores as the case: `raw_t1_unfiltered`, `transform`, `selected` and `bitwise`.
- The `r3` steps may replay stored responses. From then on the engine answers the prompts itself, with another seed if it is deterministic. Answers taken from an earlier run are recognized by their scores. Both configurations get the same prompts equally often, and none of the case.
- Runs with the recipe hold a complete record of their own experts.
- Speed was measured at equal work, concurrency and warm-up, which `equal_work` states.

`loss_inputs` is the report of [`grpo.check_arrays`](frameworks.md#advantages-from-a-group-baseline) or [`check_correction`](#check-the-correction-that-reaches-the-loss) on the step after the update.

```python
from dataclasses import asdict

receipt = {
    "gpu_minutes": 12.5,
    "update_finite": True,  # no NaN in the loss, the gradients and the new weights
    "weights_changed": True,  # the engine's weights differ from before
    "loss_inputs": {"findings": [asdict(finding) for finding in report.findings]},
}
```

### Get the decision

```bash
rewardcheck parity verify plan.json --runner local --gpu-minutes 60
```

| `artifacts/` | Written | Holds |
|---|---|---|
| `report.json` | Always | The label, what was found or is missing, and the report on the case |
| `trials.jsonl` | Always | One line per step: options before and after, samples, measurements, evidence, receipt, what stays open and the next step, or why it did not run |
| `recipe.patch` | After a pass | The options that change, against the list you saved |
| `replay.json` | After a pass | Every option that can change a score, the pinned versions, the limits and the command that checks a new run by them |

After a pass the label reads `COMPATIBLE_ON_PROBES`, for these versions, devices and inputs. In every other case it is `KEEP_ORIGINAL`. If replay did remove the failure of the case and something else is missing, the report names it as a **candidate**.

**If replay does not help**, return to the next step of the report and change one thing at a time. Where A and B differ, turn off the reuse of cached prefixes. Where B does not repeat, try deterministic inference. Where B and C differ only since the weights were quantized, compare with a BF16 run.

To drive your own cluster, implement the two methods of [`parity.Runner`](../src/rewardcheck/parity/recipe.py) and call `parity.verify` from Python. A temperature change, another checkpoint, wider limits, skipped samples or copied scores are never proposed.

## Check the correction that reaches the loss

Use `precision="float32"` or `"float64"` for the arithmetic that produced the correction. If omitted, the whole batch must admit a single precision for the mask and weights. If only one of the two precisions fits, the result is UNKNOWN. If neither fits, it is FAIL. Masks must be binary, weights finite and nonnegative, and bounds finite, positive and ordered. Both endpoints are included. Nonzero weights must match within a relative error of 0.0001. Zero must match exactly.

Truncated importance weights soften a mismatch. `check_correction` recomputes token-level weights and rejection from A and C, and compares them with what the loss received.

```python
report = parity.check_correction(case, weights=weights, cap=2.0, mask=mask, keep=(0.5, 2.0))
```

`cap` truncates `exp(C - A)`. `keep` compares the rounded ratio directly with its inclusive bounds, and `mask` is the response mask after that. For a job that only rejects tokens, leave out `weights` and `cap`. Copy the weights before they are cast to half precision. If the loss reads the responses in another order, pass `weights` and `mask` as `{sample: row}` with the sample IDs of the case.

A pass means the rule was applied as declared. The two sides still disagree. The report names the responses that were reweighted or dropped and counts the tokens that reach the loss.

- verl's `rollout_is_threshold` maps to `cap`. Its `token_k1` rejection compares the log of the inverse ratio. Pass the original `inverse_keep=(lower, upper)` bounds to avoid rounding a reciprocal at the boundary. Use either `keep` or `inverse_keep`.
- slime's REINFORCE loss compares A with the policy it is training, not with the old one. Its weights do not follow from C, and the report says so when they fail.

## Share a case

Token IDs spell the text of your job. `save` keeps them apart in `tokens.json`, and `prefill.json` holds them again. **Keep the directory of a run private** and share a copy.

```bash
rewardcheck parity share runs/step17 --output shared/step17
```

The copy holds scores, masks, positions and evidence. Samples, prompts and buckets get names such as `s0`, `p0` and `b0`. At each response position, `token_groups` labels equal tokens across rows for the swap check. Labels start over at each position. This exposes equality at a position, so inspect the copy before sending it. Problem text is replaced by a generic message and anonymous positions. It leaves out every token ID, every field that is not listed here and the options, which can contain keys and paths. Of the options it only says how many differ from those of the job. It gives the same verdict and the same next step. A score that is a whole number above zero may be a token ID in the wrong place, and `share` refuses it. Where nothing was sampled, such a value is padding and is dropped.

These fields are copied as you wrote them, so read them first: `origin`, `environment`, `run_id` and the other names in `evidence`, and `framework`, `framework_commit`, `engine`, `engine_commit`, `device`, `precision`, `parallel`, `moe`, `dense_layers`, `weight_receipt`, `split` and `baseline` if you passed them to `save`.

### The file format

A trainer can write a case without RewardCheck, as the [verl patch](../patches/verl-capture.patch) does. This `manifest.json` is complete. `evidence` takes the names of the [table above](#record-what-the-comparison-needs).

```json
{
  "format": "rewardcheck.parity/1",
  "origin": "my trainer",
  "evidence": {"rollout_revision": "17", "actor_revision": "17", "source": "frozen_recompute", "inputs_matched": true, "raw_t1_unfiltered": true},
  "context": {"framework": "my trainer", "options": ["lr=1e-6"]},
  "problems": [],
  "samples": [
    {"key": "s0", "prefix": "p0", "prompt": 12, "bucket": "", "mask": [1, 1], "rollout": [-0.11, -0.69], "actor": [-0.11, -0.7]}
  ]
}
```

`prompt` counts the prompt tokens. `prefix` names the prompt, so responses to the same prompt share it, and so do the turns of one conversation. RewardCheck names the prompts itself where `tokens.json` is present. Write a score that is not finite as `"nan"` or `"-inf"`. Every sample must include separate `rollout` and `actor` arrays. A sample can also hold the [`processed`](#another-trainer) scores. `corrected_mask`, `weights` and `advantages` are kept for readers and not judged, `save` takes them as `per_token={"weights": weights}`. Each has one number per response token. `tokens.json` lists `key`, `context` with the prompt's token IDs and `tokens` with those of the response, one entry per sample in the same order.

`prefill.json` holds one `[score, token ID]` pair per response token under the name of each sample. In a shared copy the ID is `null` for the token that was sampled and `-1` for any other.

## Not covered

- Faults smaller than the limits. They pass when they hit few tokens without a pattern, or when every gap stays within the noise of healthy runs.
- Tokens drawn at one temperature while the engine records raw scores at temperature 1. Both columns agree, and only [`processed`](#another-trainer) scores show how the tokens were drawn. `from_verl` and `from_slime` read one kind, since these trainers keep one.
- The full vocabulary. Only sampled tokens are compared, so no exact divergence is computed.
- A verdict on which side is right. B equal to A and different from C is also what stale weights in the engine look like.
- Whether a run really took place. A rollback that repeats the control to the last digit is accepted, since a deterministic trainer does the same.
- Asynchronous jobs whose responses span several weight versions. They give **UNKNOWN**. [Check the version spans and their age](async-rollout.md) separately.
- Speculative decoding with a draft model, which was not tested. N-gram speculation passed on [a live engine](validation/parity.md#a-live-engine).
- Multimodal inputs. Responses with several generated turns are compared once tool output is masked, but no live multi-turn job was tested.
- Sequence-level or batch-normalized importance weights.
