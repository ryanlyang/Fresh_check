# Particle–field neural operator replacement

**GH200 numerical follow-up (2026-12-15, job 1425642):** the AMP-gradient
packet's n=3 forward comparison fails the existing per-jet v3 limit (ratio
1.33037), despite passing FP32/FP64 and CE comparisons. The gate stays blocking.
A detached, frozen-source one-GH200 forward diagnostic is available; it performs
zero optimizer updates/backward/ROOT reads and retains native FP16 reduction
settings. Its rounded-linear experiments are diagnostic counterfactuals, not a
production precision change. See commands and interpretation in the
[Tigris follow-up](../part_ev_state_compare/TIGRIS_ADMISSION_FAILURES_20261215.md).

**Full training walltime:** new Tigris pipelines require the complete measured
training recommendation in one allocation, with the unchanged margin. Infeasible
requests block admission. See [policy and guarded pending-pipeline replacement](../part_ev_state_compare/TIGRIS_FULL_WALLTIME_REQUEUE.md).

Implements the primary design in
[`PARTICLE_FIELD_NEURAL_OPERATOR_PLAN.md`](../part_ev_state_compare/PARTICLE_FIELD_NEURAL_OPERATOR_PLAN.md)
under the locked JetClass comparison contract. This is an independent package
and output namespace. Existing models, environments and campaigns are unchanged.

**S1 benchmark queue-ready software is complete.** Final local verification:
**191 passed / 1 GH200-only skip**; shared regressions: **90 passed / 5 CUDA-only
skips**. Actual commands, intermediate failures and numerical limitations are in
[implementation decisions](IMPLEMENTATION_DECISIONS.md). Commit/push/pull the
source before submission; actual remote admission is a separate milestone.
No actual Tigris checks, submissions, full control trainings or independent-test
access are performed by this implementation task. S2/S3 remain pending.

The counts above describe the original S1 verification. The current approved
[forward v3 revision](AMP_FORWARD_POLICY_REVIEW.md) adds prospective numerical
qualification and records its own local regression results. It requires a
fresh output directory and preparation; do not reuse a failed v1/v2 campaign.

The separately requested [two-A100 SPORC port](../part_ev_particle_field_sporc/README.md)
has its own launcher, source/checkpoint authority and admission. Its queues and
checkpoints are independent of the Tigris workflow below.

The full candidate has exactly **2,458,763 parameters / 227 tensors**. Its twelve
width-128 particle blocks repeatedly rebuild two empirical fields from changing
particle states. The 264 real Chebyshev/Fourier functions, two normalized
measures with uniform support floor, density channel, rank-8 eta-mixing signed
filters, compact local contrast, GLU-384 updates and constituent readout follow
the plan. The complete State-EV backbone is used only as the unchanged disposable
reference timing arm; it is absent from the candidate.

Every constituent keeps its own feature stream. Both provided angles and all
17 processed features enter the embedding, together with signed `asinh` of the
four supplied momentum components. No bins, extra tokens, merged particles,
new observables, learned frequencies, inverse Gram fit or complex-half FFT is
introduced. One linear exchange equals its spatial kernel; refreshed nonlinear
exchange through depth is the hypothesis, without a new-reasoning guarantee.

The recipe remains CE-only, fresh seed 101, global/local batch 512 on one GH200,
the original Ranger/RAdam/Lookahead arithmetic and attempted-index LR schedule,
1,000,000 attempts and fifty checks every 20,000 attempts of the separate
continuous 1.28M-event validation stream. Exact ties keep the first maximum
accuracy checkpoint. Final routine evaluation is the balanced complete **5M
validation** population; independent test data remain sealed.

## Mathematical and execution evidence

The independent oracle imports no production basis/filter/measure/block helper.
It uses polynomial Chebyshev expressions, explicit particle sums, dense channel
matrices and a separate dense spatial kernel. The imaginary sine sign and full
eta mixing are compared directly, including zero frequency. Small diagnostic
models never authenticate the deployed topology. Full-model FP32/AMP cases
compare all 227 parameter gradients against the independent full-depth program,
for both a fixed well-scaled cotangent and the actual mean CE objective. AMP
also requires paired actual FP32 execution. The approved v3 per-jet AMP logit
norm and v2 per-parameter AMP gradient norm are described below; strict
FP32/reference elementwise checks and CE-loss bounds remain unchanged.

The frozen case policy covers lengths 1, 2, 17, 65, 97 and 128, zero/concentrated/
extreme energies, periodic seams, eta tails, cancellation, duplicates and the
local support boundary. Further checks cover masking and zero padded gradients,
permutation/equivariance, normalized measures and amplitudes, finite differences,
phase-sensitive returns and early-field influence on later coefficients.

Sensitive field contractions, RMS, weights, products and residuals execute in
explicit FP32 regions; small input geometry and amplitude reductions use FP64.
Eligible learned maps and exact GELUs use native FP16 autocast during training.
Observed forward/backward/recomputation dtypes, GEMMs and critical shapes are
audited. The production implementation avoids particle-mode-channel broadcasts
and pair-feature difference tensors. Geometry is forward-local and explicitly
passed to pure non-reentrant checkpoints. Diagnostics run detached only on
original forwards. Eager/checkpointed gradients, two live graphs, exact RNG,
native trimmer behavior and exception cleanup are checked.

The actual disposable Ranger probe requires 16 successful updates within 64
attempts, decreasing CE and changes in every intended tensor family. A separate
fresh-from-seed repeat is assessed independently of restored continuation.
Populated twelve-update trials test exact loading separately from bounded later
trajectories across Lookahead boundaries. The versioned health policy retains
exact input/population/computation inventories, independently validates floating
observations, and records bounded raw FP32 predicate crossings when diagnostic
threshold counts differ. Such observations cannot excuse a tensor/RNG/cursor
failure. Paired raw diagnostic scratch is bounded to closed probes and is not
serialized into production checkpoints or persisted dataset-wide.

See [implementation decisions](IMPLEMENTATION_DECISIONS.md) for engineering
corrections, actual verification results and their limits. Local CPU evidence
does not establish GH200 precision, memory, speed or classification gains.

## Stage boundaries and pipeline

| Stage | Requirement | Blocks |
| --- | --- | --- |
| S1 | Implemented model/pipeline and applicable local math, gradient, learning, restart, transaction, source-closure and submission tests | Claiming benchmark queue-ready software |
| S2 | Actual Tigris environment/source/storage/account/partition/QoS and initial-request preflight | Initial submission |
| S3 | Actual preparation and GH200 correctness, precision, capacity, restart and measured full-cost evidence, independently reauthenticated by summary/dispatch | Production submission |
| S4 | Full million attempts, fifty committed checks, complete continuation and selected-checkpoint authority | Final evaluation |
| S5 | Complete balanced population, matching prediction chunks/checkpoint and global metric reduction | Completed reporting |

Software tests that reject forged or incomplete S4/S5 fixtures belong to S1/S3.
Actual full training and actual complete evaluation occur at S4/S5 respectively.
The initial submission includes **prepare -> benchmark -> summary -> dispatch**.
After admission, the already-queued dispatcher independently reconstructs raw
proof and owned completed Slurm allocations, then submits exactly one fresh
candidate trajectory: **train (or explicitly selected bounded continuations) -> complete ->
evaluate -> report**. There is no second manual dispatch command in that workflow.
Missing/failed raw proof or accounting blocks production even with a green saved
summary or Slurm `COMPLETED` label.

Benchmarks use disposable fresh candidate/reference states and include 20+4,200
real batch-512 attempts, full-length backward/recompute stress, streaming and
finite-file validation, inference, transient allocated/reserved/host peaks,
three populated I/O trials, cold startup, both-stream replay and isolated full-5M
CPU metrics. Complete measured projections include validation, checkpointing,
increasing replay and a 30% margin. No bound is met by truncating the mechanism,
exposure, sequence, gradient or batch. No extra full controls are queued.

## Commands for later authorized Tigris execution

First commit/push the new package, its scripts/wrappers/tests and required
documents; pull that commit into `/home/ryreu/atlas/Fresh_check`. Relevant dirty
or missing source is rejected. Workers use a dependency-complete immutable
source archive, never the live checkout. Do not copy changes into old campaigns.

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
evpf_python=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python
evpf_output=checkpoints/part_ev_particle_field/particle_field_s101_v1

"$evpf_python" scripts/submit_part_ev_particle_field.py \
  --mode plan --platform tigris --output "$evpf_output"
"$evpf_python" scripts/submit_part_ev_particle_field.py \
  --mode pipeline --platform tigris --reviewed \
  --output "$evpf_output"
"$evpf_python" scripts/submit_part_ev_particle_field.py \
  --mode review --output "$evpf_output"
"$evpf_python" scripts/submit_part_ev_particle_field.py \
  --mode status --output "$evpf_output"
```

Defaults use account `reu-aisocial`, partition `tigris`, one GH200, 12 CPUs,
128 GiB host memory, two workers and four compute threads for GPU phases. S2
verifies actual limits and existing environment compatibility; no installation
or environment modification is performed. New pipelines require the full measured
training request in one allocation, including the unchanged margin; the live and
reviewed ceilings must both fit. The 480/24-hour training/evaluation ceilings
are limits, not runtime predictions or established site limits. There is no
shortened or segmented fallback. The existing finite chain requires an explicit
initial `--allow-bounded-continuation` choice. Existing frozen policies and
complete-state recovery remain unchanged. Infeasibility fails admission.

## Recovery, identity and storage

Every 1,000 attempts, before/after validation and at safe stops, publish a complete
restart atomically, keeping two committed generations plus the write temporary.
It includes model/buffers/modes/trimmer, complete Ranger moments/cache/slow weights,
scaler, all global/private RNG, exact file/stream cursors, attempts/successes/skips,
LR position and validation/selection state. Replay reconstructs both streams with
no model or optimizer updates before restoring model RNG. Selected inference
weights are never a restart. Interrupted validation retries from its committed
cursor; an exact million-attempt completion can finalize without replaying data.

Planned checkpointed exits continue through the admitted serial chain. After an
unexpected interruption, wait for all old chain jobs to be terminal, then review
and use:

```bash
"$evpf_python" scripts/submit_part_ev_particle_field.py \
  --mode resume --reviewed --output "$evpf_output"
# Only if explicitly choosing the authenticated previous generation:
"$evpf_python" scripts/submit_part_ev_particle_field.py \
  --mode resume --reviewed --use-previous --output "$evpf_output"
```

Unknown acknowledgements are durable intents. Inspect scheduler command/user/
path/dependency identity and reconcile the actual ID before any missing-tail
repair; never blindly resubmit:

```bash
"$evpf_python" scripts/submit_part_ev_particle_field.py \
  --mode reconcile --reviewed --output "$evpf_output" \
  --journal pipeline --phase benchmark --job ACTUAL_OWNED_JOB_ID
# Reviewed partial initial pipeline repair, after reconciliation:
"$evpf_python" scripts/submit_part_ev_particle_field.py \
  --mode repair --reviewed --output "$evpf_output"
```

Concurrent/duplicate chains are locked and rejected or returned idempotently.
Only verified missing tails can be repaired. Unplanned recovery can lose the
uncommitted tail; replay/lost-work observations are reported separately from
the canonical attempted budget. Owned storage budgets include selections,
restart generations/temporaries, 50 prediction chunks, logs/reports, proofs,
source and 4 GiB free reserve. Only authenticated owned namespaces are reclaimed.
No JetClass copy, dataset-wide fields/activations or foreign campaign cleanup
is used. Reports under `production/reports/particle_field_report.*` retain full
validation curves, selected identity, declared rejection vector and uncertainty;
no matched-control or independent-test gain is inferred without its evidence.

Fresh **v3** campaigns use the approved [per-jet AMP forward policy](AMP_FORWARD_POLICY_REVIEW.md)
and retain the [per-tensor gradient v2 policy](AMP_GRADIENT_ADMISSION_REVIEW.md).
Each jet's complete ten raw logits must satisfy
`L2(AMP-reference) <= 0.002 + 0.002 * L2(reference)`, separately against actual
FP32 and the independent FP64 oracle where required. Original elementwise AMP
logit witnesses remain visible as nonblocking diagnostics. CE-loss and strict
FP32/FP64 value/gradient comparisons retain their original elementwise bounds.
This is a disclosed numerical-verification change following diagnostic findings;
model arithmetic, training precision and the matched scientific recipe are unchanged.

The benchmark must also pass the frozen fresh forward population: input seeds
2409/4291, lengths 1,2,3,7,17,65,97,128, two jets per case, seed-101 initialization.
All cases require actual native AMP/FP32 evidence; lengths 1,2,3,7 additionally
require independent FP64 forward evidence. Raw inputs/logits/losses and actual
precision/backend observations are bound to preparation and independently
reopened by summary and the initially queued dispatcher. Missing, failed or
forged fresh evidence blocks automatic production. No backend setting is selected:
the original FP16 reduced-precision reduction setting must remain True.

Existing v1/v2 campaigns retain their authenticated frozen workers and rules;
failed historical benchmarks do not become passing results. This local software
revision does not establish actual A100/GH200 admission. The initial pipeline
still submits exactly one candidate production chain only after preparation,
benchmark and independent summary/dispatch admission pass; full completion gates
evaluation, and complete evaluation gates reporting. No jobs were submitted here.
