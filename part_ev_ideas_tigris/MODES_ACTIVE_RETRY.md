# Modes AMP active-reference retry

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
