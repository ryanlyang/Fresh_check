# Sparse: 11.5-day first allocation and reviewed manual continuation

Approved on 2026-12-23, only for the already admitted sparse two-A100 experiment.
The first production request is **16,560 minutes (`11-12:00:00`)**. The supplied
benchmark's full-run recommendation remains 25,635 minutes (17 days, 19 hours,
15 minutes); the shorter allocation does not reduce that estimate or the work.
Fresh seed 101, global batch 512, CE/Ranger/LR, 1M attempted updates and all 50
committed validation checks remain fixed. No additional control training is added.

The user supplied successful admission for benchmark **22252931**, preparation
22252930 and summary 22252932 in `sparse_s101_geometry_mass_v1`. That evidence
establishes the original candidate's admission, not the operation of this new
launcher. The controller reconstructs admission again before submitting work.

This separately frozen operational controller reuses the original admitted
candidate, source, preparation, raw benchmark, launch and complete production
plan. It does not overwrite those records or transplant benchmark weights.
Every production/recovery submission independently rechecks the original raw
admission. Each queued worker invokes the original full raw review before its
engine runs. An additional immutable authority binds that plan to this controller
and the user-approved allocation policy. Initial and resume request durations
are separately recorded; historical jobs are authenticated under their own
request, never under the latest resume duration. Original Slurm owner/account/
resources/SubmitLine/dependency/log and live preflight checks remain required.

The unchanged engine checkpoints every 1,000 attempts, around validation and on
its deadline/stop signal. It stops with the existing checkpoint reserve before
the allocation limit. State includes complete shared Ranger/RAdam/Lookahead,
both rank scalers/RNG/private generators/modes, canonical train/validation stream
cursors and transactional validation/selection. Replay has no forward/optimizer
steps and restores RNG afterward. Two retained generations and existing storage
budgets remain. Exact immediate restoration and bounded later numerical
trajectories retain the original policies.

A checkpointed incomplete stop uses exit 75: Slurm may display `FAILED` with that
exit even though progress is saved. The new launcher authenticates the current
job's full saved payload before recognizing 75. The old launcher's referenced
`authenticate_stop` helper was absent; the original frozen file is not patched.
Unexpected hard kills may lose the uncommitted tail, which is reported through
the existing lower-bound continuation ledger. No claim of exact lost-tail
exposure or uninterrupted bitwise trajectory is introduced.

Each submitted chain is train -> full-completion check -> evaluate -> report.
The completion check runs after any training exit. An incomplete stop makes that
check fail, blocks evaluation/reporting and queues **no further training**.
After maintenance, manually request resume once all old chain jobs are terminal.
The original complete-state/history audit runs before submission. The new job
requests measured remaining updates/checks, replay, startup, checkpoint I/O and
the original 1.30 margin and shutdown reserve. It has no arbitrary 11.5-day recovery cap. Live
limits may reject it; there is no silent clamping, changed schedule or automatic
split. At most the original eight reviewed recovery submissions are allowed.

Unknown acknowledgements and partial chains retain durable intents and refuse
blind retries. Explicit reconcile and missing-tail repair preserve one original
training root. All science and evaluation gates remain in the original source;
the controller changes only allocation request/delivery and adds authentication.
Other setups, existing unrelated campaigns and RC environments are unchanged.

## Commands on sporcsubmit

Commit/push/pull reviewed controller files first. Do not edit the admitted source
or its launch. Run this new wrapper for this production/continuation policy:

```bash
cd /home/ryreu/atlas/Fresh_check
SPARSE_RUN="$PWD/checkpoints/part_ev_sparse_code_sporc/sparse_s101_geometry_mass_v1"

# Read-only preview; does not freeze or submit.
bash sbatch/submit_part_ev_sparse_code_sporc_allocation.sh --mode plan --output "$SPARSE_RUN"

# First production chain: 11.5-day train request. No automatic second train.
bash sbatch/submit_part_ev_sparse_code_sporc_allocation.sh --mode start --reviewed --output "$SPARSE_RUN"

# Read-only metadata status and full independent admission/request review.
bash sbatch/submit_part_ev_sparse_code_sporc_allocation.sh --mode status --output "$SPARSE_RUN"
bash sbatch/submit_part_ev_sparse_code_sporc_allocation.sh --mode review --output "$SPARSE_RUN"

# After maintenance and terminal old jobs: continue the SAME experiment.
bash sbatch/submit_part_ev_sparse_code_sporc_allocation.sh --mode resume --reviewed --output "$SPARSE_RUN"
```

For January 5 at 08:00 maintenance, a fixed 11.5-day request must start by
December 24 at 20:00 in the cluster's displayed time. Slurm may otherwise hold it
until after maintenance. This controller does not silently shrink that request.
Independent test data remains sealed. No job was submitted during implementation.

## Partial or unknown submissions

An ambiguous acknowledgement blocks further submissions until a specific owned
Slurm job is reconciled. A known partial chain can have only its missing tail
repaired. Inspect status and scheduler records first; do not use a fresh output
to recover existing training. Examples, with the actual journal and job ID:

```bash
# Adopt the specified acknowledged-by-Slurm job after ownership/request review.
bash sbatch/submit_part_ev_sparse_code_sporc_allocation.sh --mode reconcile --reviewed \
  --output "$SPARSE_RUN" --journal production --phase train --job ACTUAL_JOB_ID

# Submit only missing dependent stages; never another training root.
bash sbatch/submit_part_ev_sparse_code_sporc_allocation.sh --mode repair --reviewed \
  --output "$SPARSE_RUN" --journal production
```

Later journals are named `resume_001`, etc. If the latest payload is unusable,
the original explicit `--use-previous` option on `--mode resume` audits the older
generation before publishing its pointer. That rollback is recorded and never
chosen automatically. Unknown intents and failed partial chains must be resolved
before recovery; live limits and complete payload audits can still reject it.

The original full report remains unchanged. A separate
`manual_allocation/report.json` binds its hash, the original recommendation,
continuation ledger and actual allocation request durations to this policy.

## Verification and limits

The controller tests use a synthetic scheduler and no RC access. They check
the exact 16,560-minute request, original production-plan preservation,
idempotent submission, unknown acknowledgements, missing-tail repair, measured
resume requests, explicit previous-generation binding, per-job historical
durations, actual original Slurm identity validation, health failures and the
original incomplete-training completion gate. Frozen-source tests exercise real
Git archives, corruption/missing/dirty dependency rejection, a cold process with
both source snapshots, read-only planning and both Bash wrappers' syntax.

After correction, these **19 tests passed** under Python 3.14/Torch 2.12 CPU
(31.11 seconds), and the same 19 passed under Python 3.10/Torch 2.10 CPU
(32.86 seconds).
An initial Windows path assertion was corrected to normalize separators. A later
test-double leak exposed that hook cleanup restored constructor references rather
than the functions present on context entry; cleanup now restores the latter,
including on nested contexts and failures. The original Slurm identity check
correctly rejects altered commands and GPU allocations. Neither issue called
for a scientific change or a relaxed gate.

A final check passed all three frozen-source/wrapper tests again and three
existing sparse regressions for operational transactions, missing admission
and independent dispatch reconstruction (six tests, 28.82 seconds). Python
3.10 syntax checks and `git diff --check` passed. Torch JIT deprecation warnings
were observed; no admission tolerance or runtime setting was changed for them.

The real two-process Gloo test also passed (91.75 seconds): the native sparse
engine stopped on a deadline after five attempts, saved complete state, resumed
and matched an uninterrupted 14-attempt run. One coordinated AMP overflow gave
13 successful updates and one skipped attempt across Lookahead boundaries.
Model/optimizer trajectories satisfied the existing bounded comparison; both
ranks' serialized RNG, modes, scalers, private loader generators and stream
witnesses matched exactly. The saved state passed the original resume audit,
and no training-complete marker or evaluation eligibility was created. This
uses synthetic loaders and CPU execution, not actual ROOT loading or CUDA.

Remaining remote checks are current storage/account/QoS/Slurm feasibility, real
two-A100 launcher execution, TERM handling, checkpoint timing, complete native
loader replay after a long run and the eventual full completion/evaluation
gates. The original benchmark admission does not measure this new launcher or
establish classification improvement. The secondary Python 3.10 CPU environment
cannot initialize its Gloo hostname transport; no environment was modified and
that backend limitation was not treated as a passing distributed test.
