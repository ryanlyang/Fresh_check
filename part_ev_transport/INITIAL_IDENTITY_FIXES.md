# Fresh Tigris benchmark retry: initial-identity checks

Applies to the class-hypothesis, coordinated-attention (transport), and decay
hypothesis campaigns. It corrects benchmark admission only. Models, parameter
counts, forward/backward implementations, training/restart arithmetic, data,
precision policy, numeric tolerance values, resources and production schedules
are unchanged. No jobs are submitted, cancelled or changed by applying this code.

## What failed

- Hypothesis benchmark `1312345` and decay benchmark `1312647` demanded bitwise
  equality of BatchNorm running means **after** GPU forward/backward execution.
  The logs identified a buffer mismatch, not its magnitude.
- Transport benchmark `1312927` stopped at a particle-block identity comparison:
  one of 9,216 entries differed by `1.0728836059570312e-6` against the existing
  FP32 bound. A small difference does not by itself establish correctness.
- The hypothesis/decay summaries exited with `SIGUSR1`. Current launchers already
  restrict checkpoint-warning signals to GPU compute jobs; new frozen requests
  retain that fix. Transport's summary correctly refused a missing benchmark.

## Narrow BatchNorm policy

Preparation records the real shared state registration: parameter/buffer names,
shapes and dtypes, plus the owners of registered BatchNorm running means and
variances. Candidate registration must match the native model on shared keys.
The policy and inventory are bound to campaign admission; raw correctness
records are rechecked against the prepared inventory.

Initialization and state copies remain exact, including BatchNorm statistics.
Only **post-forward registered FP32 BatchNorm running means/variances** use the
existing FP32 forward bounds, including in the AMP identity check. Parameters,
other buffers, integer counters and RNG/trimmer state remain exact. This does
not grant a suffix-based exception to arbitrary tensors called `running_mean`.
Per-buffer absolute errors and tolerance ratios are saved in raw evidence.

Checkpoint serialization/restoration and restart-trajectory gates are not relaxed.

## Embedded transport repeatability probe

There is no separate diagnostic job. Each initial FP32/AMP check uses one fixed
synthetic batch of eight jets with nine particles:

1. Prove exact shared initialization and copy the same activated native State-EV
   weights into the candidate.
2. Save complete model/buffer and rank RNG/trimmer snapshots; clear gradients.
3. Perform exactly one disposable warmup per model, with no optimizer step.
4. Run `native_a`, `candidate_a`, `native_b`, `candidate_b`. Restore and verify
   the full snapshot and clear gradients **before every trial**; warmup BatchNorm
   updates, RNG consumption and gradients cannot leak into measurement.
5. Compare native repeats, candidate repeats and both cross-model pairs using
   the unchanged bounds. Cover logits, loss, every particle-block output, every
   original parameter gradient, RNG and typed post-forward state. Record all
   feature/gradient error summaries before numerical admission.

The candidate uses its existing scoped forced-native attention context for this
identity proof; the real transport model is not claimed to equal the control.
Unforced active transport, dense references, independent math, precision,
learning, restart and measured-workload gates still follow unchanged. There is
no production warmup, retry-until-pass loop, adaptive tolerance, or optimizer
update in this probe. Models, gradients, contexts and probe hooks are cleaned up
on success and failure; permanent native hooks remain intact.

The standalone diagnostic artifact is:

```text
<new campaign>/identity_probes/<control-or-transport>/<fp32-or-amp>/probe.json
```

It is written on success or failure. Failed numerical checks preserve the
comparison records, error stage and eight largest tolerance ratios, and exit
nonzero. Raw benchmark correctness records embed the successful evidence; the
separate diagnostic JSON is not an alternative production authorization.

## Queue a fresh snapshot, not an in-place retry

Commit/push the changes, pull on Tigris, and use the existing launchers with new
timestamped output directories. See each campaign README for commands. The
original failed campaigns, their frozen source and their probe files stay
unchanged. Their identity checks cannot acquire this fix merely by pulling the
live repository, and their metadata must not be edited to manufacture a pass.

Use `--mode benchmark` for benchmark-only submissions, or the existing reviewed
`--mode pipeline --reviewed` for benchmark-gated automatic production. The latter
still requires every numerical, restart, memory and resource gate to pass.
These launchers retain their explicit **fresh/reuse control policy**; this change
does not turn them into candidate-only production or authorize extra controls.

Queued SPORC/Tigris jobs continue using their own existing frozen snapshots.
The separate routing-only production adapter and its passed benchmark are not
modified. No environment installation or dataset cleanup is required.

## Local verification

`tests/test_tigris_initial_identity_fixes.py` exercises exact initialization,
small versus excessive BatchNorm drift, parameter/counter protection, real-model
prepared registration, fixed restored trials, failure artifacts, hook/context
cleanup, raw-evidence tampering, and GPU-only warning signals. Existing model,
math, protocol, launcher and wrapper regression suites are also run. CPU tests
do not establish GH200 admission: the freshly queued benchmark must still pass.
