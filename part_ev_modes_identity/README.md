# Multiple-modes native-feature identity diagnostic

One isolated **SPORC debug job: two same-node A100s, 8 CPUs, 128 GiB host RAM,
one-hour walltime**. Investigates benchmark `22193966`, which failed the FP32
H8 native-feature comparison by approximately 2.5–3.1e-6. It does not modify or
admit the failed benchmark, change tolerances, or submit production.

## What it measures

Authenticate the failed prepared campaign and its entire frozen source inventory.
Use **that donor's** original model, classifier, initialization, runtime and
precision code, not the corrected live checkout. Freeze this diagnostic's own
source separately; its reused hashing/comparison helpers are frozen too.

For FP32 and AMP, first with low instrumentation and then stage/BatchNorm tracing:

1. Build native and modes in the failed probe's original order. Require exact
   shared non-classifier initialization and native RNG. Seed 190, activate the
   native State-EV outputs and copy the shared state exactly.
2. Use the original synthetic global batch of 8 events, 11 particles, split
   across both ranks, with the original trimmer counter and per-rank RNG.
3. Restore exact complete weights/buffers and RNG for native A, modes A, native B
   and modes B. Only afterward construct a fresh native twin and repeat it twice,
   avoiding extra construction before the original-order pair.
4. Execute both classifiers but compute the **same scalar loss on native z**.
   Compare H8, both class-block outputs, z and every shared body gradient. Do
   **not** demand parity of the different classifier logits or CE gradients.
   No optimizer/scaler updates occur.
5. Traced phases additionally capture embedding, pair bias, each H1–H8 output
   and each BatchNorm's inputs/outputs and pre/post statistics. Record feature
   shapes/strides/dtypes and the earliest exact/out-of-bound difference.
6. Record maximum absolute errors, elementwise tolerance ratios and failing
   element counts. Use unchanged donor precision-specific feature/gradient bounds
   descriptively; BN running statistics keep the FP32 bounds even in AMP.
   Restoration, parameters, RNG and integer counters remain exact requirements
   or explicitly reported exact comparisons, never floating approximations.

Both ranks report six contrasts: native repeat, modes repeat, native/modes A and
B, native/fresh-native, fresh-native repeat. Inputs, all parameters and optimizer
state must remain unchanged. Report replica BN buffers and missing body gradients.
Numerical mismatches are collected instead of aborting the first comparison.
Malformed setup, failed exact restoration, source/environment changes and
deadlines still fail the diagnostic.

Completion means **evidence collected**, not parity approved. Tracing adds clones
and can affect scheduling; start with low-instrumentation evidence. This job
cannot reconstruct the old process's allocator/kernel/ROOT warm-up history. It
reads no ROOT payloads, training checkpoints or predictions. It saves bounded
JSON summaries, not tensor/model dumps; the launcher requires 512 MiB free for
its fixed-size output and safety budget. Nothing is deleted.

## Queue on sporcsubmit

Commit/push all changes and pull them on SPORC, then:

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only

  MODES_DONOR="${PWD}/checkpoints/part_ev_modes/modes_bnfix_20261201T203656Z"
  MODES_DIAG="${PWD}/checkpoints/part_ev_modes_identity/identity_$(date -u +%Y%m%dT%H%M%SZ)"
  printf 'Diagnostic: %s\n' "${MODES_DIAG}"

  bash sbatch/submit_part_ev_modes_identity.sh \
    --mode plan --campaign "${MODES_DONOR}" --output "${MODES_DIAG}"

  bash sbatch/submit_part_ev_modes_identity.sh \
    --mode submit --campaign "${MODES_DONOR}" --output "${MODES_DIAG}" --reviewed

  squeue --me -o '%.18i %.36j %.12T %.12l %R'
)
```

Job name: `evmm_identity`. No dependencies, retries, arrays, benchmark reruns,
automatic production or cancellations. Checks live debug limits and Slurm
`--test-only` before submitting, journals the intent and refuses ambiguous or
duplicate submissions. Plans and reviews are read-only.

Review later with the printed absolute diagnostic path:

```bash
bash sbatch/submit_part_ev_modes_identity.sh \
  --mode review --output "${MODES_DIAG}"
```

`report.json` is the concise two-rank view. `rank_0.json`, `rank_1.json` and
`phase_*_rank_*.json` retain full bounded evidence. Review reauthenticates both
snapshots. Interrupted runs expose `error_rank_*.json`; no report means no
completed diagnostic. No report ever substitutes for full benchmark admission.

## Separate mask and CPU-summary fixes

Both routing and modes runtimes now accept Boolean or finite numeric 0/1 masks,
matching Weaver's float32 mask and native SequenceTrimmer's bool conversion.
Shapes, at least one valid particle/event, binary values and finite features,
vectors and padding remain enforced. Inputs are not rewritten, events are not
dropped and preprocessing/model arithmetic is unchanged. Bool-only synthetic
fixtures had missed this integration bug.

Routing requests checkpoint-warning signals only for GPU phases, following the
existing modes launcher. CPU prepare/summary/dispatch/report have no warning
signal; the GPU checkpoint safety margin is unchanged.

Old snapshots are immutable. Routing may rerun its full benchmark with a new
campaign after the fixes are committed/pulled. Modes should await the diagnostic
before a justified follow-up and full benchmark. Numerical constants are unchanged.
Runtime-source hashes change, so old control compatibility is not silently
grandfathered. Neither fix constitutes production admission.
