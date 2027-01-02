# Explicit review of the post-checkpoint failure in job 22267877

The supplied report for diagnostic **22281855** shows two clean cycles on both
A100 ranks. All training and validation workers exited zero, pin-memory threads
stopped, bounded prefetch retirement completed, and private generators, logical
cursors and parent Torch RNG stayed exact. Training-worker shutdown took about
0.79–1.57 seconds in these fresh cycles. This did **not** reproduce the original
long-lived-worker failure and does not identify its low-level cause.

The checkpoint/source audit supplied earlier passed at **300,000 attempted
updates and 15 committed checks**. The original stderr shows both ranks saving
at the declared boundary and raising `SystemExit: 75` before cleanup rejected
the worker exits. The original stdout records validation check 15 committed at
that boundary. The missing old stop receipt is a consequence of the cleanup
exception replacing the planned exit; it must not be fabricated.

## Operational exception, not a loader fix

The frozen controller intentionally blocks ordinary recovery while the active
`loader_failure.json` exists. A passing short diagnostic alone cannot clear it.
The new helper offers an **explicitly approved, one-time operational review**
of this specific post-checkpoint failure. Approval accepts the risk that the
unresolved cleanup failure can recur. It does not declare the old run's
shutdown successful or claim the loader bug is fixed.

The default mode only previews the substantive review and submits nothing.
Applying it requires **both** `--reviewed` and
`--accept-unresolved-shutdown`. No production or failure-marker transition has
been performed by implementing or locally testing this helper.

## Required evidence before any active-marker transition

`scripts/review_part_ev_relational_loader_failure.py` performs these checks:

- Authenticate the original frozen source, prepared and production identities,
  latest/previous checkpoint hashes, selected weights, validation references,
  active failure marker and original job journals. Reject changed state or an
  existing recovery/review rather than acknowledge another interruption.
- Reconstruct the diagnostic's frozen request and helper closure, hashed report
  and rank files. Require both ranks and both cycles, actual admitted GPU
  identity, zero updates, exact cleanup records, zero worker exits, stopped pin
  threads, prefetch bounds, cursor/generator/RNG checks and matching fresh-cycle
  input fingerprints. A green header cannot override failed raw records.
- Check actual diagnostic allocation owner/account, same-node two-A100/eight-CPU/
  128-GiB resources, 45-minute request, command and log paths, and COMPLETED/0:0
  scheduler evidence. Require all old campaign jobs terminal and authenticate
  their owned elapsed training cost using the frozen controller.
- Read the original error/output logs. Require both ranks' first exception to
  be the saved-boundary `SystemExit: 75`, followed by the loader-cleanup failure;
  require check 15 committed at 300,000 with matching recorded accuracy and no
  later logged training attempt. Bind the logs' byte hashes into the review.
- Reconstruct original benchmark/production admission through the **unchanged
  frozen protocol**. Re-audit the real latest payload/history, then restore and
  exactly compare model, Ranger and scaler state for each rank on CPU. Serialized
  private state is validated for both ranks; CUDA/private RNG is not applied on
  the CPU submit host. Actual GPU restoration and raw cursor replay remain the
  original worker's responsibility before further optimization.
- Calculate the live 12-hour-before-maintenance duration cap, verify the measured
  minimum restore/replay/validation allowance, original segment requests,
  account/partition feasibility and elapsed-plus-reserved 40-day cost bound.
  Reauthenticate saved artifacts and the diagnostic immediately before approval
  can be applied.

No optimizer step is performed by these CPU checks. No independent test data is
opened. Read-only preview does not create review/lock files or submit jobs.

## Approved transition and ordinary continuation

Only in approved resume mode, under the existing dispatch/training locks, the
helper commits a hashed `review.json` containing the evidence, source identities,
operator acceptance, unresolved-cause statement, checkpoint audit, maintenance
window, cost/request preview and helper-code hashes. It then **moves the exact
original active marker, byte for byte**, to:

```text
production/runs/RELATIONAL_GRAPH_TEMPLATE_COMPILED_2A100_RANGER/seed_101/
  reviewed_loader_failures/22267877/loader_failure.json
```

The committed review precedes that transition. It fsyncs and verifies the
preserved marker and records `resolution.json`; it never discards the failure
or edits its contents. Partial review failures retain their evidence and are
not blindly retried. The historical marker is no longer the active blocker
only **after** the substantive review and explicit operator acceptance.

The helper releases its locks, refreshes (and can only shorten) the maintenance
cap, records the handoff, and calls the **existing frozen `resume` function**.
That controller independently repeats its original admission, checkpoint,
terminal-job, budget, storage, measured minimum-runtime, preflight and durable
submission checks. It queues its existing continuation/completion/evaluation
chain, not a fresh seed or another full training. Original source, launch,
production metadata, checkpoints, selection/history and attempt boundaries are
unchanged. No old stop receipt is invented. A short authenticated no-op for the
already completed first segment may precede the unfinished segment, preserving
the original schedule and bookkeeping.

A future cleanup failure writes a **new active** `loader_failure.json` and blocks
recovery again. This helper cannot reuse the old approval to acknowledge it.
Health failures, changed checkpoint evidence, incomplete training and incomplete
evaluation still block their original actions. Remaining work is exactly
700,000 attempts and 35 checks, with no compensation for the 132 saved AMP
skips. Ranger/LR, all RNG/loader/trimmer state, batch 512, CE-only training and
the first-maximum checkpoint rule remain unchanged.

## Commands on sporcsubmit

The entry point first authenticates the frozen campaign and relaunches itself
once with its recorded interpreter and the **frozen controller's existing
`submission.environment`**. The CPU child has user-site imports disabled before
Python startup, the frozen source on `PYTHONPATH`, and the original compiler,
library and thread settings. The child performs the entire review and unchanged
environment/admission checks; it does not accept a mismatch or fall back to the
shell environment. Child failure is propagated without retrying submission.
Caller-relative campaign and diagnostic paths are resolved before changing
the child's working directory to the frozen source.

This corrects the first helper's direct-shell invocation. The supplied comparison
showed only `packages.awkward`: the shell resolved 2.9.0 instead of the saved
2.13.0, whereas the existing controlled environment had **no differences** from
the saved preparation. The rejected invocation stopped before review archival
or submission. No installed package, frozen source or saved evidence needs to
change to correct this launch context.

Read-only full review and live walltime preview:

```bash
cd /home/ryreu/atlas/Fresh_check &&
git pull --ff-only &&
/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B \
  scripts/review_part_ev_relational_loader_failure.py \
  --mode plan --maintenance-buffer-hours 12 \
  --campaign checkpoints/part_ev_relational_compiled_sporc/cooperative_2a100_s101_first180h_40d_v1 \
  --diagnostic diagnostics/relational_loader_exit_22267877_v1
```

To **explicitly accept the unresolved shutdown risk**, commit the review/archive
transition and request ordinary continuation:

```bash
/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B \
  scripts/review_part_ev_relational_loader_failure.py \
  --mode resume --reviewed --accept-unresolved-shutdown \
  --maintenance-buffer-hours 12 \
  --campaign checkpoints/part_ev_relational_compiled_sporc/cooperative_2a100_s101_first180h_40d_v1 \
  --diagnostic diagnostics/relational_loader_exit_22267877_v1
```

The walltime cap is a submission-time duration, rounded down for the frozen
API. Queue delay and preceding stages can reduce the twelve-hour buffer; see
[maintenance-window behavior](MAINTENANCE_WINDOW.md). A shorter allocation may
save partial progress and stop before the full scientific budget. The unchanged
completion gate still requires all million attempts and 50 checks before final
evaluation. No scheduler placement or final accuracy improvement is promised.

If review commits but submission later fails, inspect the printed review path
and original submission journals. Do not rerun acknowledgement or overwrite
history. The existing controller's reconciliation/repair/reviewed-resume paths
govern recovery from an ambiguous or partial submission.

## Local verification and remaining remote checks

The 69 focused review-helper tests pass, including rejection of inconsistent
raw diagnostic records, changed saved artifacts and original exception traces,
missing operator acceptance, and failed preflight checks. They also cover
interrupted review writes, byte-exact marker preservation, read-only preview,
future-failure blocking and handoff with a refreshed, shorter maintenance cap.
The launch regressions verify the frozen environment is used in a fresh recorded
interpreter, no bootstrap recursion or retry occurs, failures propagate, and
relative input paths stay exact. Missing acceptance or changed checkpoint
evidence cannot launch review. A real
local subprocess checks the argument/worker handoff using a stdlib-only fixture.
The supporting diagnostic, maintenance-window and recovery regression suites
also passed. These use synthetic metadata and fake scheduler/controller
responses; they do not establish actual recovery admission or submit jobs.
The helper must reconstruct the real archived evidence and pass the original
controller's live checks on sporcsubmit before production can resume.
