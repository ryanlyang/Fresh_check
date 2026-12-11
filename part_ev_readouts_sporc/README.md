# Origin, radiation and covariance — independent SPORC pipelines

These are three **new SPORC executions** of the unchanged full, noncompact,
all-eight LW State-EV candidates. They neither cancel nor alter their Tigris
counterparts, older SPORC pipelines, environments, datasets or checkpoints.
There is no automatic cross-cluster cancellation or checkpoint transfer.

| Model selector | Original implementation | Parameters |
| --- | --- | ---: |
| `origin` | `part_ev_origin_tracking` / `tracking` | 2,365,872 |
| `radiation` | `part_ev_radiation` / `radiation` | 2,420,976 |
| `covariance` | `part_ev_covariance` / `covariance` | 2,450,769 |

All production starts fresh at seed 101: global batch 512, local batch 256,
1,000,000 **attempted** Ranger updates, 50 continuous 1.28M-event validation
checks, unchanged LR/dropout/augmentation and classification selection rules.
Two same-node A100s use SyncBatchNorm, one loader worker and two CPU threads
per rank; training/benchmark allocations request eight CPUs and 128 GiB RAM.
Final 5M **validation**, not independent-test, evaluation uses one A100.
Changing single-GPU native BatchNorm to synchronized two-GPU execution is an
explicit platform adaptation, not an architecture-isolated comparison.

## Queue all three on SPORC

For the 2026-12-08 radiation arithmetic correction, use the **single-model fresh
retry** in [radiation proxy recovery](RADIATION_PROXY_RECOVERY.md). The readouts
phase-memory port requires new raw traces; it does not retroactively admit old
benchmarks or fix covariance's separate continuation-counter discrepancy.

For the reviewed 2026-12-10 covariance continuation-policy clarification, use
the **single-model fresh pipeline** in
[covariance continuation policy](COVARIANCE_CONTINUATION_POLICY.md). It preserves
exact restoration and model/optimizer bounds, independently validates and
records recomputed health statistics, and does not reclassify old diagnostics.
No additional standalone diagnostic or rerun of origin/radiation is needed for
that correction. A fresh full benchmark must still pass before production.

First commit/push these changes locally, then pull them on `sporcsubmit`.
The freezer intentionally rejects uncommitted relevant source. Do not create
or update the existing RC Python environments.

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only

EVREADOUTS_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
for model in origin radiation covariance; do
  bash sbatch/submit_part_ev_readouts_sporc.sh \
    --mode plan --model "${model}" \
    --output "${PWD}/checkpoints/part_ev_readouts_sporc/${model}_${EVREADOUTS_STAMP}"
done
```

`plan` is read-only. Check the interpreter, account, free-space estimate and
resources. It can also run locally without claiming remote environment checks.
The account defaults to `reu-aisocial`; override `--account` if necessary.

In the same shell, queue the reviewed pipelines:

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  : "${EVREADOUTS_STAMP:?Run the preview block first}"
  for model in origin radiation covariance; do
    bash sbatch/submit_part_ev_readouts_sporc.sh \
      --mode pipeline --model "${model}" \
      --output "${PWD}/checkpoints/part_ev_readouts_sporc/${model}_${EVREADOUTS_STAMP}" \
      --reviewed
  done
  squeue --me -o '%.18i %.44j %.12T %.12l %R'
)
```

Each invocation initially submits **four jobs**, with no cross-model dependency:

1. CPU preparation: 2h; native input-quality audit, source/data hashes and CPU oracles.
2. Two-A100 benchmark: 5h30m, internal five-hour evidence deadline.
3. CPU summary/admission: 15m, runs after any benchmark result and fails closed.
4. CPU dispatch: 30m, depends on passing summary, independently reconstructs
   admission from raw evidence and authenticates completed prepare/benchmark
   allocations against the durable journal and Slurm owner/account/resources.

On admission, dispatch automatically submits exactly **one candidate** chain:
train → evaluate → CPU report. There are no full control trainings. The native
control is disposable benchmark evidence only. Dispatch does not trust a saved
green summary or Slurm completion alone. Unknown acknowledgements and partial
chains require explicit reconciliation; it never blindly resubmits a training.

Use `--mode benchmark` instead of `pipeline` only if automatic production is
not wanted. That queues three jobs and requires a later reviewed dispatch.

## Allocation limits and continuation

New radiation pipelines request **156 hours (6 days 12 hours)** for initial and
reviewed resumed training. Origin/covariance retain **192 hours (8 days)**.
All request two A100s. These method-specific limits are frozen in launch,
prepared science, admission recommendations and production authority; a saved
recommendation cannot silently replace the allocation. Existing frozen jobs and
campaigns retain their original policy, and control/review/resume commands
authenticate and delegate to their own frozen worker rather than reinterpreting
them under the live allocation defaults.
It plans a coordinated stop one hour early (also observes the batch TERM
warning). The benchmark still reports the honest measured **total** runtime,
including a 30% margin: the requested walltime is an allocation cap, not a claim training finishes
within it. Runtime projections exclude queueing, future replay and unpredictable
stalls. Evaluation walltime comes from measurements, within a reviewed ceiling
(default 24h), and live partition limits are checked before submission.

At a planned stop, the worker saves full shared model/buffers/RAdam moments/
Lookahead slow weights and clocks, plus each rank's scaler, Python/NumPy/Torch/
both-visible-CUDA RNG, native trimmer/mode state and private loader generators.
It exits **75**, so `afterok` evaluation cannot run early. Unexpected hard timeout
can lose work since the last committed checkpoint (normally 1,000 attempts),
but never turns the selected inference weights into a resumable checkpoint.

After all previous chain jobs are terminal, explicitly continue the **same
output**, rather than starting another pipeline:

```bash
SPORC_RUN="/home/ryreu/atlas/Fresh_check/checkpoints/part_ev_readouts_sporc/origin_YOUR_TIMESTAMP"
bash sbatch/submit_part_ev_readouts_sporc.sh \
  --mode resume --output "${SPORC_RUN}" --reviewed
```

This audits the complete latest state and queues another train at that campaign's
frozen limit (156h for new radiation, otherwise its original policy), with new
completion-dependent evaluation/report jobs. Maximum eight reviewed resumptions;
no automatic segmented training or automatic retries. Corrupt latest state
requires separate inspection and explicit `--use-previous`, never silent fallback.
If training is already complete, resume audits it and queues only evaluation/
report. A completed report is idempotent. A partial or unknown submission must
be reconciled before continuation; do not remove journals to bypass the guard.

Raw replay restores the consumed rank-sharded ROOT streams and private generators
before restoring saved model RNG/modes. Long replay is itself safely interruptible.
Validation is transactional: interruption retains the pre-validation cursor;
selected weights, metric references and complete-state pointer commit together.
Evaluation requires all 1M attempts and 50 committed checks, reopens authenticated
selected weights and writes restartable, hash-bound finite-file prediction chunks.

## Review and status

```bash
bash sbatch/submit_part_ev_readouts_sporc.sh --mode review --output "${SPORC_RUN}"
bash sbatch/submit_part_ev_readouts_sporc.sh --mode status --output "${SPORC_RUN}"
squeue --me -o '%.18i %.44j %.12T %.12l %R'
```

Status reads metadata/logs, not datasets or checkpoint tensors. It reports
committed accuracies and last logged percentage toward the next 20k boundary;
validation itself has no live percentage. Review checks immutable source,
environment, data manifest, prepared scientific evidence and raw benchmark
records again. It does not submit jobs. A benchmark-only run can subsequently
use `--mode dispatch --output "${SPORC_RUN}" --reviewed`.

## Admission, storage and scientific boundaries

Fresh A100 evidence is mandatory; no GH200 performance/restart evidence is
substituted. The benchmark includes original independent math/value/gradient
oracles, active new/native gradients, fixed-restored FP32/AMP identity,
singletons/unequal-rank graphs, real DDP/manual-gradient agreement, coordinated
rank-local input/head/I/O failures and overflows, populated Ranger continuation,
disk restore, synthetic validation transactions, actual ROOT next-batch replay
and model continuation, mechanism and DDP backward profiles, long timing windows,
local256/N128 backward stress, root512 FP32 inference, full finite-file evaluation,
worst-of-three checkpoint I/O, and actual GPU/process-tree/cgroup memory.
Exact serialization/restoration is separate from bounded floating trajectories.
For radiation/covariance, additional pathological native backward probes run at
**256 per A100**, not a relabeled single-A100 batch512. Full real training and
ordinary full-capacity stress run actual two-rank SyncBN/DDP at global512.

Radiation physical counters and covariance support/matrix bounds are recorded
for every forward, aggregated separately for training and validation. Covariance
extrema use min/max, never summation. Origin retains its source-backed declared
geometry contract, public source artifacts, processed-input audit and finite-fit/
deleted-tangent oracles. Historical Delphes producer geometry remains **unknown**;
this is a geometric inductive bias, not certified precision vertex reconstruction.
The nested original audit retains its original GH200-pending wording as source
provenance; **this controller's admission requires fresh two-A100 evidence**, not
a claim that a GH200 execution occurred. No new measurements/truth inputs.

Outputs, manifests, stop markers, submission journals, source snapshots and
production artifacts are owned by this new package. Two complete restart
generations, at most two referenced selections plus the final selected copy,
50 bounded float32/int64 prediction chunks and bounded logs/probes replace
unbounded checkpoint accumulation. Required remaining space uses only this
campaign's actual owned credit plus reserve; foreign reservations are advisory.
Parallel campaigns can still consume space: monitor shared free space. Nothing
outside this campaign is deleted. Independent test data remains sealed.

Local CPU/controller tests are not A100 evidence. GPU numerics, SyncBN/NCCL,
memory, loader throughput, complete live Slurm dispatch and actual training
duration remain remote benchmark/production checks. Implementation and admission
do not establish a classification or background-rejection improvement.

## Local verification (2026-12-07)

- New pipeline suite: **163 passed, 1 skipped**. Includes actual CPU full-model
  backward/identity, singleton graphs, populated Ranger disk continuation,
  shortened validation transactions, recreated-stream model continuation,
  isolated frozen-source imports/backward, native quality/audit validation,
  synthetic raw admission and scheduler/fault-injection tests.
- The skipped real two-process Gloo test is explicit: this Windows CPU wheel
  advertises Gloo but has no usable transport device. It is not counted as a
  successful distributed/SyncBN/CUDA execution. The mandatory benchmark performs
  those real two-rank tests remotely before production can be admitted.
- Adjacent existing launchers and native geometry/fit/radiation/covariance
  mathematical tests: **288 passed**. Bash syntax and Python compilation passed.
- Test-fixture issues found during development (wrong fixture field, I/O timing
  fixture mismatch, and cache-dependent mock recursion) were corrected and the
  full new suite rerun cleanly. No unresolved local test failures.
- Existing tracked source is unchanged. No jobs submitted/cancelled, RC
  environments changed or independent test data opened.
