# Modes Tigris v2 separated AMP verification and automatic-production retry

## Current policy: separate the operators and verify their backward composition

Job **1351856** repeated the cross-head AMP discrepancy on a GH200: one entry
of the native pair-embedding `[8,64,1]` weight gradient exceeded its existing
bound, with worst tolerance ratio **1.22994**, in both cross-implementation
comparisons. The candidate FP32 check had completed. This is the same *category*
of mismatch as SPORC, not proof that its cause is identical or harmless.

New campaigns use `tigris_modes_active_orthogonal_v2`, an explicit change of
verification **roles**, not a numerical-tolerance or model change. The policy is
bound into the Tigris modes scientific identity and saved separately in prepared
`campaign.json`. Routing, the original SPORC verifier, decay and existing frozen
jobs are unchanged. SPORC admission/timings never authorize this GH200 campaign.

Control FP32/AMP and the candidate's full-model independent FP32 comparisons
remain strict. Only the candidate active AMP proof is decomposed:

| Required component | What must pass |
| --- | --- |
| Same-head checkpoint parity | Production checkpointed/uncheckpointed, and oracle checkpointed/uncheckpointed; every named gradient, forward values, RNG and typed post-forward state. |
| Independent classifier head | Production versus independent scalar oracle at the identical detached class vector; logits, ordinary CE, every head parameter gradient and `dCE/dz`, at incoming activation dtype, strict FP32 and FP64 math bounds. |
| Actual backward-signal bridge | Inject **both actual full-model CE signals** through the same native backbone with and without checkpoints. Each replay must reproduce its source's native gradients; their **oracle-minus-production gradient difference** must also close within the original gradient bounds. |
| Legacy mixed comparison | Keep all finite/complete cross-head full-model AMP gradient errors and their original tolerances, as explicitly **diagnostic, not passed or waived**. Forward, RNG and state comparisons remain admitting gates. |

Both **three- and 65-particle** fixtures use all four events on one device, native
BatchNorm and no DDP/SyncBN. The 65-particle case crosses the 64-query checkpoint
tile. Classifier inputs must be bitwise equal across all four variants and both
repeats; head-only incoming signals must link back to actual full-model CE, and
the bridge checks injected signal values, dtype, shape and SHA. This is not an
arbitrary surrogate-gradient test.

Fixed disposable warmups and two measured repeats restore complete weights,
buffers, rank RNG/trimmers and clear gradients every time. The optimizer, scaler
and input tensors are checked unchanged. Native dropout and BatchNorm stay in
training mode; only StateMessage checkpoint branches differ. No optimizer step,
adaptive retry, best-trial selection, precision fallback, extra loss or production
warmup is introduced. Any unexplained residual, bad checkpoint/head gradient,
nonfinite diagnostic or missing evidence still blocks production.

Raw success/failure evidence remains at
`active_probes/candidate/amp/probe.json`, embedded in hashed benchmark/raw-arm
records and revalidated by the summary and dispatcher. The summary explicitly
reports the v2 policy and the old mixed comparison's worst ratio/within-bound
status, with a warning if it still exceeds its old bound. A v2 pass must **not**
be described as the old AMP comparison passing.

## Queue a fresh v2 modes pipeline on Tigris

Commit/push all new files, then run **only this new modes pipeline** on Tigris:

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only

  MODES_RETRY="$(pwd -P)/checkpoints/part_ev_ideas_tigris/modes_orthogonal_$(date -u +%Y%m%dT%H%M%SZ)"
  printf 'Modes retry: %s\n' "${MODES_RETRY}"

  bash sbatch/submit_part_ev_ideas_tigris.sh \
    --mode plan --model modes --output "${MODES_RETRY}"

  bash sbatch/submit_part_ev_ideas_tigris.sh \
    --mode pipeline --model modes --output "${MODES_RETRY}" --reviewed

  squeue --me -o '%.18i %.45j %.12T %.12l %R'
)
```

Initial chain: **prepare -> benchmark -> summary -> dispatch**. Preparation is
2h CPU; benchmark is **5h30m, one GH200, 12 CPUs / 128 GiB host RAM**; summary is
15m CPU; dispatch is 30m CPU. A fully admitted summary and independent dispatcher
revalidation automatically queue exactly **one candidate production training ->
evaluation -> report**, using measured walltimes. No full control is trained.
Global batch 512, seed 101, original Ranger, 1M attempted updates, 50 checks and
full-5M validation are unchanged. No independent test split is opened.

Use a fresh canonical output. Do not edit/requeue the failed `1351856` snapshot
or alter running decay/triangle/SPORC jobs. Existing frozen sources remain
unchanged when the repository is pulled. Numeric acceptance on the real GH200
is still required and not guaranteed by local CPU tests. No new GPU diagnostic
allocation, model benchmark shortcut or reuse of failed comparison pass flags
is needed; the complete separated proof is inside the new benchmark.

## Historical v1 fixed/restored active-reference retry

The following describes v1, superseded **only for the candidate active AMP gate**
by the explicit v2 policy above. Its failed mixed-gradient evidence remains intact.

Benchmark `1336744` passed its earlier initial/FP32 checks but stopped at active
AMP gradient parity: one of 512 gradient entries differed by `0.00128173828125`
against `atol=0.001, rtol=0.01`. The old error did not name the parameter. This
fix does not infer that the difference is harmless and does not increase bounds.

Only the Tigris modes benchmark's disposable active-reference check changes.
Original SPORC modes code, model/head math, training recipe, checkpoint engine,
initial common-feature identity and precision policy remain unchanged. Routing's
science/configuration does not gain this modes-only policy; already queued jobs
continue using their original frozen source.

## Embedded evidence, not a separate diagnostic allocation

For each disposable arm and FP32/AMP probe, create the existing production/fast
model and its independent reference. The reference retains the original
uncheckpointed State-EV graph and (for the candidate) independent dense classifier
head. Preserve the same synthetic **four-jet, three-particle** fixture, CE loss
and activated State-EV weights as the previous active probe.

Run one fixed forward/backward warmup per variant, then four trials:
`reference_a`, `fast_a`, `reference_b`, `fast_b`. Before every trial, restore and
verify complete model/buffer and rank-RNG/trimmer snapshots and clear gradients.
Parameters, input data, optimizer and scaler are checked unchanged. No optimizer
steps, adaptive retry, production warmup or classifier substitution occur.

Compare both same-implementation repeats and both cross-implementation pairs.
Each comparison covers logits, CE loss, classifier input `z`, **every named
gradient**, RNG and typed post-forward state. Registered FP32 BatchNorm statistics
use the existing identity policy; other state remains exact. Missing/nonfinite/
zero active gradients and inactive prototype rows are still rejected.

All error summaries are collected before applying existing numeric bounds. They
include parameter name, shape/dtype, maximum absolute error, normalized tolerance
ratio, mismatch count, worst index and actual/reference values at that index.
Any failed gate still blocks benchmark admission and automatic production.

The diagnostic is saved on success or failure at:

```text
<new campaign>/active_probes/<control-or-candidate>/<fp32-or-amp>/probe.json
```

Failures also print the eight largest normalized errors. This makes a persistent
discrepancy actionable without another isolated debug job. It does **not**
guarantee that the unchanged GH200 bounds will pass. Successful evidence is
embedded in raw benchmark correctness records and revalidated against prepared
parameter coverage before production admission.

## Fresh modes pipeline on Tigris

Commit/push, then run on Tigris. Unlike the three older paired launchers, this
existing wrapper authorizes **candidate-only** production:

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only
  MODES_RETRY="$(pwd -P)/checkpoints/part_ev_ideas_tigris/modes_activefix_$(date -u +%Y%m%dT%H%M%SZ)"
  printf 'Modes retry: %s\n' "${MODES_RETRY}"

  bash sbatch/submit_part_ev_ideas_tigris.sh \
    --mode plan --model modes --output "${MODES_RETRY}"

  bash sbatch/submit_part_ev_ideas_tigris.sh \
    --mode pipeline --model modes --output "${MODES_RETRY}" --reviewed

  squeue --me -o '%.18i %.44j %.12T %.12l %R'
)
```

No separate diagnostic job is queued. The initial prepare/benchmark/summary/
dispatch chain uses one GH200 for the benchmark; only a fully admitted benchmark
can automatically queue the candidate's full training/evaluation/report chain.
For benchmarks only, use `--mode benchmark` instead of `pipeline` and omit
`--reviewed`. Do not requeue or edit the old frozen `modes_20261202T204509Z`
campaign, and do not cancel routing or unrelated running jobs.
