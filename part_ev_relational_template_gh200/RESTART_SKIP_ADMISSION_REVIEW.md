# Relational two-GH200 restart-skip review

Status: the user explicitly approved implementing and testing this revision on
2026-12-17. Fresh schema-v2 campaigns use `relational_gh200_native_skip_restart_v1`.
The implementation replaces the zero-skip diagnostic requirement; all other
admission and scientific requirements remain. No remote work, job or environment
change has been performed by this implementation.

## Recorded failure

The user supplied logs for benchmark **1433730** and summary **1433731** from
`compiled_2gh200_s101_20d_150m_v1`. Both workers raised
`ValueError: Settled DDP restart skipped`; summary rejected the incomplete
benchmark. This was not a walltime expiry or an admitted production run.

The supplied learning records show exactly 16 attempts and 16 successful
updates on both ranks, scale 65,536 throughout, and finite final gradient norms.
The JSON contains independent, compiler, compiled-profile, normalization,
gradient, coordinated-failure and learning records. This shows where execution
reached; the supplied extracts are not independent reconstruction of complete
production admission.

The original continuation test switches from the learnable 20-jet fixture to
10-jet fixtures with lengths cycling through 7, 8 and 9. Sixteen successes on
the first population do not establish a settled scaler for the second. The
exception does not retain the failed trial, offset or scaler transition.
Batch-dependent scaled-gradient overflow is a supported explanation, not a
verified identification of the exact failed remote position or tensor.

## Approved replacement requirement

The earlier scalar/vector native-skip probe supplied prior engineering evidence.
The user's separate approval now authorizes this different, versioned relational
admission policy; it does not retroactively pass the original failed campaign.

- Start every trial from the same complete post-learning state, preserving
  native scaler initialization and backoff. Require 12 successful updates in at
  most 64 attempts for each of the uninterrupted, repeat, disk and split-resumed
  trials. Retain every attempt, including failed prefixes; no favorable trial
  or shorter sequence may be selected.
- The uninterrupted trial defines the full attempted sequence. All other
  trials must match its length, inputs, coordinated skip decisions, counters,
  LR positions, scaler/growth state, Lookahead progression and private RNG.
- Save the split after three successful updates and validate after four.
  Preserve successful Lookahead positions 18 and 24 on opposite sides of the
  split. Immediate restoration stays exact; all existing later state, CE and
  health comparison bounds remain unchanged.
- On a native skip, require exact preservation of trainable parameters and
  complete Ranger state, plus native scaler backoff and growth reset. Unlike
  the scalar/vector replacement backbone, this model retains BatchNorm:
  running statistics and counters can change during the forward even when the
  optimizer step is skipped. Verify these buffers against the uninterrupted
  trajectory rather than freezing or rewinding them. RNG and other native
  forward side effects must also continue and match.
- Persist full comparison evidence and failure positions, including trial,
  attempted offset, scales and relevant gradient health. Summary and initially
  queued dispatch must independently reconstruct the versioned proof. Missing
  evidence, different skip histories, changed optimizer/parameters on a skip,
  invalid buffers/health, inadequate success coverage or exhaustion fails.
  Health collection must cover every attempt without switching ordinary
  compiled solver calls to the precision-audited eager route; retain and verify
  each attempt's actual execution route separately.

This changes disposable restart verification only. It does not change model
equations, inputs, optimizer/LR, production precision/scaler defaults, clipping,
1M attempted updates, 50 validation checks, real-data skip-fraction bounds,
selection/evaluation, 150-minute benchmark request, 20-day production request or
storage ceilings. Additional disposable attempts must fit the existing time and
storage bounds. The old failed campaign stays failed and unchanged.

## Local diagnostic

A disposable one-process CPU FP16/AOT emulation completed the original
16-success learning probe and its fresh repeat, then all four original
12-update restart trials. Every observed attempt succeeded at scale 65,536;
the existing immediate-restore and continuation comparisons completed. It did
**not** reproduce the remote skip. Full CPU batches, local normalization/dropout
and Torch 2.10 CPU/AOT execution differ from two GH200 ranks with CUDA/NCCL.
Its record is `.tmp/rel_restart_transition_cpu_20261217_v2/report.json`.

A separate explicitly injected CPU overflow at the restored post-learning
boundary verified exact parameter and complete Ranger preservation, scale
65,536 -> 32,768, growth reset and an unchanged Lookahead counter. Native
BatchNorm running statistics and batch counters changed during the forward.
The following update succeeded at the backed-off scale and advanced Lookahead
once. This verifies native skip semantics for the proposal; it is **not** a
reproduction or exoneration of the actual GH200 overflow. Its record is
`.tmp/rel_restart_skip_buffers_cpu_20261217_v1/report.json`.

The initial CPU emulation setup (`rel_restart_transition_cpu_20261217_v1`)
stopped before its first update because it had not enabled the model's native
AMP flag. The corrected v2 scopes both autocast controls, matching the intended
emulated precision. The setup failure is retained separately and is not
classification or admission evidence.

These pre-implementation scripts and reports remain disposable local artifacts.
The approved implementation changes fresh restart verification and its independent
reader, not model/training arithmetic or existing frozen campaigns. Fresh actual
two-node evidence remains required before any production admission.

## Implementation

The probe retains every attempt, its actual solver route, all-rank typed health
and raw threshold values. Content-addressed, pickle-free NPZ banks retain complete
parameters and Ranger state. Mutable forward buffers stay in each full-state
point, so a skip can reuse an exact parameter bank without hiding buffer changes.
The bounded typed codec is adapted from the existing scalar/vector restart
packet implementation; this variant owns its bindings, buffer separation and
relational-health reconstruction and does not modify that implementation.
Each trial has an independently compared immediate restore; the split is saved
after three successes, and FP32 validation occurs after four successes.

Summary and dispatch reopen bounded raw transcripts and numerical banks, validate
their source/science/job/GPU binding and reconstruct native scaler transitions,
parameters/Ranger preservation, BatchNorm forward counters, complete buffer/RNG
continuation, health, actual execution routes and original numerical bounds.
Failure transcripts retain trial/attempt/scale context without waiting for a
failed peer. The 64-attempt ceiling, checkpoint/numerical/transcript bounds and
the existing aggregate 4-GiB disposable limit remain blocking.

## Implementation verification

The affected restart, runtime/controller, admission and source-closure suite
passed **89 tests** in 678.99 seconds. Subsequent focused checks passed three
tests in 149.90 seconds for the complete independent reader, missing private
generators and frozen BatchNorm buffers. A further unit check verifies stable
health-witness ordering across process hash seeds without dropping any value or
changing a comparison bound.

Both CPU FP32 and CPU FP16 cases used actual native GradScaler overflow
injection after the three-success disk boundary. Every trial completed 13
attempts with 12 successes and one skip; summary and dispatch-style independent
reads reconstructed the complete proof. The numerical banks reused the same
parameters/Ranger packet on a skip while retaining updated native forward
buffers. The all-skips case rejected after exactly 64 attempts and kept its
failure context; a stopped case rejected before any attempted update.

Adversarial cases include resealed changes to parameters/moments on a skip,
buffer values/counters, private RNG/loaders, scaler/growth, LR/input/counters,
split/validation positions, health/raw predicates, actual solver route, source
and profile identity, missing/corrupt raw states/checkpoints and green summaries.
The constructor/recipe/resource checks retain the architecture, initialization,
optimizer/LR, production schedule and allocation policy. Warnings are existing
Torch/Weaver deprecations. Actual two-node GH200 restart/health, memory/storage
and full-schedule timing admission remain pending; no jobs were submitted.
