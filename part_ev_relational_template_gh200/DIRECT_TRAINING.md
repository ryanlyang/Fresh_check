# Explicit unbenchmarked two-GH200 launch

The user authorized this separate route on 2026-12-17 to avoid waiting for a
benchmark queue window. It also explicitly permits an existing benchmark
pipeline to launch another production run. Existing campaigns, jobs and frozen
workers are not changed or cancelled. Each output owns one independent chain.

```text
prepare -> initially queued dispatch -> production train
        -> full-completion audit -> evaluation -> reporting
```

This is an exception to the locked benchmark-admission and measured-feasibility
requirements. It is never described as passing those requirements. The default
pipeline still needs its complete benchmark and authenticated admission; missing
or failed benchmark evidence cannot activate this route.

## Queue a fresh output

Commit/push/pull the relevant source first. In the Tigris shell:

```bash
cd /home/ryreu/atlas/Fresh_check
REL_PY=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python
REL_OUT=checkpoints/part_ev_relational_template_gh200/compiled_2gh200_s101_direct20d_v1

"$REL_PY" -B scripts/submit_part_ev_relational_template_gh200.py \
  --mode plan --output "$REL_OUT" --skip-benchmark

"$REL_PY" -B scripts/submit_part_ev_relational_template_gh200.py \
  --mode pipeline --output "$REL_OUT" --skip-benchmark --reviewed
```

The initial submission queues preparation and its dependent CPU dispatcher.
The dispatcher submits production after preparation succeeds, without a second
manual command. The GPU job enters Slurm at that point; this does not reserve
a GPU or guarantee a start window. Direct job names end in `_direct`.

Training requests exactly **28,800 minutes / 20 days**, on **two distinct nodes,
one GH200 each**, local batch 256 and global batch 512. Live interpreter/compiler,
source, storage, partition/account and Slurm request preflight remain required,
including a test-only full 20-day request before initial submission. A shorter
live limit rejects the request. The separate evaluation request is 24 hours,
using the existing evaluation ceiling without pretending it is measured runtime.

The unchanged training worker retains its normal disposable startup compiler
qualifications. No benchmark job, full benchmark, measured-runtime summary or
benchmark restart-admission proof is required by the direct route. Actual
training numerical-health checks, 1M attempted updates, all 50 validations,
native Ranger/LR/scaler, selection and checkpoint/recovery behavior remain.

## Provenance and recovery

The explicit `direct_training` policy is frozen in launch/preparation authority.
The dispatcher authenticates the completed preparation, its queued identity,
source and actual Slurm requests, then saves `direct_request.json`. The first
owned two-rank training allocation records observed hardware/runtime into the
immutable production checkpoint authority before training. It does not create
benchmark evidence. Review continues to report `passed: false`,
`benchmark_admitted: false`, and separately `preparation_verified: true`.

Reports retain the direct-launch exception. Separate outputs keep separate
checkpoints, exposure, accounting and results. The existing benchmark pipeline
can submit its own run independently; no cross-output deduplication is imposed.
Within one output, durable submission intents still prevent accidental duplicate
roots and blind retries after ambiguous Slurm acknowledgements.

Full model/buffers, Ranger and scaler state, both rank RNG/loader/trimmer states,
attempted clocks and validation transactions remain checkpointed. Existing
reviewed resume uses the same output, runtime and authenticated checkpoint;
it does not reset the scientific budget. No extra allocation is automatic.
There is no measured validation/replay estimate for this route: normal per-batch
deadline and validation rollback checks apply, with the existing 15-minute
shutdown reserve. An incomplete run still cannot unlock final evaluation.

Use the ordinary status/review/resume commands for the frozen output, without
repeating `--skip-benchmark`; that switch is accepted only for a new plan/pipeline.
No independent test population or additional supervision is accessed.

## Local verification

The combined direct-route, ordinary runtime/controller, admission and source
suite passed **70 tests** in 166.62 seconds. After the direct review exit-status
correction and final source-bundle addition, all **20 direct/source tests** passed
in 13.11 seconds. These are local software/CPU checks, not actual Slurm/CUDA
qualification or a replacement benchmark.

Coverage includes the public CLI and its test-only 20-day preflight, prepare-only
dependency, automatic dispatch, exact two-node resources, frozen exception and
runtime authority, two independent production outputs, missing completion,
reviewed checkpoint-origin verification, unknown submission rejection, failed
preparation/ownership/resource/command rejection, unchanged ordinary benchmark
admission and a frozen bundle that imports without the live checkout. No jobs,
existing campaigns or installed environments were modified by this work.
