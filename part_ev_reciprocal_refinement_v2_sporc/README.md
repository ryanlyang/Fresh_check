# Reciprocal refinement v2 on two SPORC A100s

**2026-12-22 correction:** benchmark22245099 failed the legacy coordinate-based
geometry comparison. Fresh v2 proofs now explicitly use the already qualified
coordinate rule, with mandatory raw witnesses and the27-case bank on both ranks.
The user subsequently approved the separately investigated
[finite-program mass rule](../part_ev_native_mass/README.md), replacing only the
structural direct CPU-mass comparison while retaining its extra envelope and all
other gates. Use the new output below; old failed runs remain failed and actual
A100 admission is pending.

This is an independent candidate port. V1, its frozen diagnostics and all existing
campaigns stay unchanged. The candidate is the approved eta=.0625 initializer,
two early full State-EV blocks, three independent twice-applied width-128
reciprocal macroblocks and both native class-attention blocks: 1,238,324
parameters, 147 parameter tensors and ten native padded BatchNorm populations.

The [original plan](../part_ev_state_compare/RECIPROCAL_ENERGY_REFINEMENT_PLAN.md),
[locked comparison contract](../part_ev_state_compare/LOCKED_JETCLASS_COMPARISON_CONTRACT.md)
and [adopted v2 qualification policy](../part_ev_reciprocal_refinement_v2/CORE_QUALIFICATION_POLICY.md)
govern this setup, with the already approved two-A100 execution specialization.
Fresh seed101, global batch512=256 per rank, CE-only Ranger/RAdam/Lookahead/native
GradScaler and LR, 1,000,000 attempted updates and 50 committed validation checks
remain fixed. Production never inherits benchmark weights or optimizer exposure.
Final routine evaluation is the complete 5M validation population. Independent
20M test data remains sealed.

## Execution, proofs and costs

Request one tier3 node, two A100s, eight CPUs and 128GiB host memory in the existing
`/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python` environment. No
environment installation or migration is performed. Retain the original
135-minute (2h15m) reciprocal benchmark request and 900-second shutdown reserve;
its internal work budget is 7,200 seconds. An incomplete benchmark fails admission.
Actual full capacity or runtime is not inferred from the earlier one-A100 diagnostic.

Native CUDA SyncBatchNorm preserves each declared padded population and parameter
object/order; rank-local native trimming and disjoint continuous file shards are
retained. Each rank has one persistent native loader worker. Rank0 owns continuous
batch512 validation with two workers. Model-process RNG starts at101+rank after
loader construction. CPU equation emulation is explicitly a test adapter.
Checkpoints and score selection are never transferred across platforms or v1/v2.

The numerical proof adapter retains all original mathematics, geometry, force,
gradient, active-unit and forward cases. Its three full-model gradient cases use
fixed256, requiring exact finite unscaling of parameter and input gradients.
Its 80-case core uses fixed2^-20 and corrected scalar-backward scope, with every
original-unit bound unchanged. Source, prepared, benchmark and production
identities bind these policies. Both summary and dispatch reconstruct every raw
case and its independent scalar reference; a green summary cannot authorize
training. Old prospective packets and v1 initialization cannot satisfy v2.

The benchmark measures both independent 4,200-attempt timing arms, true global
512x128 capacity, forward/backward/recomputation, remaining State-EV/refinement
work, real loading/validation, checkpoint and selected-weight I/O, cold entry,
growing stream replay, finite-file predictions and isolated global metrics.
All measured GPU allocated/reserved and transient host peaks remain mandatory.
The full-LW control is disposable timing evidence, never an additional full training.

Two v2 integration corrections strengthen real-loader restart coverage: each
phase must achieve three successful updates within64 attempts, and the populated
pending-validation save is restored independently twice. Both tails must match
the uninterrupted complete state, discrete/scaler/input histories, next train
batch, validation batch and private generators. The benchmark retains four full
ROOT endpoint states and bounded transcripts within the existing16GiB proof
budget. The existing two-GiB serial-proof ceiling, per-packet limits, source
reservation, two committed restart generations and four-GiB free reserve remain.

Production requests the **entire measured runtime**, including the existing1.30
safety margin and measured shutdown reserve, without a five-day or other arbitrary
cap. Live account/partition/QoS limits and scheduler test-only checks may reject
that request. No silent clamping, shorter schedule or automatic allocation split
is allowed. Interrupted training retains full Ranger/RAdam caches/Lookahead,
scaler, model/BN/trimmer modes, all RNG, private loader generators and continuous
stream cursors. Reviewed recovery replays raw batches without optimization and
budgets remaining work plus replay. It never resets LR or the attempt clock.

## Gates and automatic flow

| Stage | Check and blocked action |
| --- | --- |
| Software queue readiness | Local math/gradient/restart/transaction/source/submission checks; remote-only gates remain pending. |
| Initial remote preflight | Actual existing environment, committed source, storage, account/partition/QoS and initial request feasibility; failure blocks submission. |
| Production admission | Actual preparation and two-A100 benchmark, raw numerical/health/restart/memory/runtime evidence and owned allocation accounting; failure blocks automatic production. |
| Full training completion | Authenticate1M attempts,50 committed checks,125k validation batches, continuation ledger and selected checkpoint; failure blocks evaluation. |
| Evaluation completion | Authenticate all50 official validation files,5M balanced events, matching source/checkpoint/prediction chunks and global metrics; failure blocks completed reporting. |

The initial pipeline queues **prepare -> benchmark -> summary/admission ->
dependent dispatch**. Dispatch is queued at the outset. After independently
passing every admission gate it automatically submits exactly one candidate
**train -> full-completion gate -> evaluate -> report** chain. No second manual
dispatch command is required. Failed preparation/benchmark, unknown or partial
submission, foreign ownership and changed evidence block this path. Durable
submission intents, locks and reviewed reconciliation prevent duplicate roots.

Benchmark22245099 encountered the legacy N128/seed4291 geometry mismatch,
ratio2.0083754820863184, before either timing arm. Fresh v2 snapshots explicitly
opt into the [qualified coordinate rule](../part_ev_native_geometry/README.md).
The policy hash and numerical allowances are unchanged; v2 input fixtures are
bit-identical to the previously qualified dense sparse/mixed fixtures. Gradient,
forward and structural witnesses bind source/job/rank/purpose, and both ranks
must independently pass the complete27-case geometry bank. Original v1 and
default source-proof APIs retain their legacy policy. No old failed packet gains
admission. The approved mass rule is separately versioned into fresh v2
authority and source/rank-bound structural witnesses. Original v1/default source
calls retain the direct mass comparison. No classification result is inferred.

## Commands on sporcsubmit

Commit, push and pull the relevant reviewed changes first. The freezer rejects
dirty/uncommitted dependencies and creates a complete independent source archive.
Use a fresh output. All of these commands preserve existing campaigns:

```bash
cd /home/ryreu/atlas/Fresh_check
V2_RUN="$PWD/checkpoints/part_ev_reciprocal_refinement_v2_sporc/reciprocal_v2_s101_geometry_mass_v1"

# Read-only preview. No submission.
bash sbatch/submit_part_ev_reciprocal_refinement_v2_sporc.sh --mode plan --output "$V2_RUN"

# Queue preparation, two-A100 benchmark, summary and automatic dependent dispatch.
bash sbatch/submit_part_ev_reciprocal_refinement_v2_sporc.sh --mode pipeline --reviewed --output "$V2_RUN"

# Independent raw-evidence review and read-only recorded status.
bash sbatch/submit_part_ev_reciprocal_refinement_v2_sporc.sh --mode review --output "$V2_RUN"
bash sbatch/submit_part_ev_reciprocal_refinement_v2_sporc.sh --mode status --output "$V2_RUN"
```

For benchmark-only work, use this **instead of** the pipeline command on a fresh
output; it queues prepare/benchmark/summary and no dispatch or production:

```bash
bash sbatch/submit_part_ev_reciprocal_refinement_v2_sporc.sh --mode benchmark --reviewed --output "$V2_RUN"
```

Supply `--qos NAME` on the initial command only if the authenticated live default
is ambiguous. After an interruption, all old owned jobs must be terminal before
reviewed recovery. Recovery independently rechecks admission and complete state:

```bash
bash sbatch/submit_part_ev_reciprocal_refinement_v2_sporc.sh --mode resume --reviewed --output "$V2_RUN"
```

Unknown acknowledgements or partial chains require the frozen reconciliation/
repair route after inspecting ownership and exact submission intents. They must
not be retried blindly. Relevant commands and authority checks are inherited from
the [shared SPORC controller](../part_ev_transformer_sporc/README.md).

## Verification and remaining admission

Nineteen distinct new integration tests passed in the primary local environment,
including real two-process Gloo execution. The final focused source check also
covers deployment metadata: it binds the immutable qualification-policy identity,
without a misleading static diagnostic-readiness flag.

```text
# Python 3.14 / PyTorch 2.12.1 CPU:
pytest -q tests/test_part_ev_reciprocal_v2_sporc.py
17 passed (289.19 s)

# Subsequently added production-engine/ROOT-boundary integration check:
pytest -q tests/test_part_ev_reciprocal_v2_sporc.py -k actual_two_rank_production_engine
1 passed, 17 deselected (38.83 s)

# Final metadata, source-isolation and omitted-dependency freezer checks:
pytest -q tests/test_part_ev_reciprocal_v2_sporc.py -k 'freezer_rejects or policy_hash or complete_frozen or independent_identity'
4 passed, 15 deselected (24.36 s)

# Existing Python 3.10 / PyTorch 2.10 CPU compatibility environment:
pytest -q tests/test_part_ev_reciprocal_v2_sporc.py -k 'not real_three_role and not native_math and not complete_frozen and not actual_two_rank'
13 passed, 4 deselected (90.85 s)
pytest -q tests/test_part_ev_reciprocal_v2_sporc.py -k 'native_math or real_three_role'
2 passed, 16 deselected (66.28 s)
```

Coverage includes independent FP64 finite programs and all parameter/input
derivatives; the actual three-role pool, all16 forward fixtures, all80 corrected
core cases and CPU scalar reconstruction; exact fixed256 parameter/input proofs;
native checkpoint/RNG/BN comparisons; tampered evidence rejection; and full
native geometry bounds. The serial pool remained below oneGiB per rank, inside
the unchanged two-GiB combined serial-proof reservation.

Real Gloo tests cover unequal-population normalization, serial-versus-DDP
parameter gradients, sixteen-success fresh CE/Ranger learning/repeatability,
seven twelve-success continuation families including real scaler overflow, and
raw state reconstruction. A separate genuine two-process production-engine test
stops at two attempts, resumes to four, compares against uninterrupted execution,
verifies exact private RNG/generator/stream cursors and refuses training
completion/evaluation eligibility. It also exercises both restorations of the
new ROOT-boundary control flow with explicitly synthetic loaders. Serial tests
add a skipped prefix attempt, exact immediate restoration and repeated
twelve-success tails crossing Lookahead boundaries. These synthetic checks do
not claim real ROOT or CUDA execution.

Fault/transaction tests exercise initial queued dispatch, independent admission
rechecks, idempotence, acknowledged train followed by unknown tail submission,
refusal of duplicate roots, incomplete/forged completion, changed checkpoint/
prediction chunks, atomic validation/selection and bounded retention. Actual
one/two-worker local retirement, isolated frozen-source execution with no live
checkout imports, read-only plan and Bash syntax passed. The declared closure
originally contained280 source files, about2MB of working-tree bytes. Fresh
corrections add the qualified-coordinate and mass dependencies; the actual archive is
authenticated at submission. Dropping a required new dynamic dependency from
the proposed Git tree is rejected before an output or archive is created.

One initial proof test failed solely because its expected error regex did not
match `Scaled input-gradient mismatch`; the correct rejection was already
occurring. The test wording was corrected and the complete proof/consumer test
passed. No numerical bound changed. During review the new ROOT transcript was
made to retain the gradient-norm field required by the native history validator;
logical reconstruction now checks it with the original health trajectory bound.

The secondary Python3.10 two-process invocation **failed both tests** in10.60s
at `dist.init_process_group`, before constructing a model:
`makeDeviceForHostname(): unsupported gloo device`. Its availability flag is
true, but that local Windows transport cannot initialize. This is retained as
a compatibility-test failure, not converted into a pass or silently skipped.
No environment was modified to bypass it. Both genuine two-process tests passed
in the primary environment;15 applicable serial/numerical tests passed in3.10.
This limitation does not certify SPORC's separate Linux CUDA/NCCL backend.

The user queued the original v2 pipeline; preparation22245098 passed and
benchmark22245099/summary22245100 failed. It has not been admitted on two A100s.
The fresh correction has not been queued. Real NCCL/SyncBN behavior, AMP
trajectories, full-capacity peak memory, real ROOT replay/teardown and complete
measured runtime/storage require the actual queued benchmark. Classification
improvement remains unproved. Preparation/account/QoS/source/storage preflight
still has to pass on SPORC. No jobs were submitted/cancelled, RC environments or
existing campaigns modified, or independent test data opened.
