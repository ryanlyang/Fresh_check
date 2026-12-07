# Attach decay-only production to the already queued Tigris benchmark

This additive controller keeps the original preparation, benchmark, summary,
source snapshot and queue positions unchanged. It attaches **one CPU dispatcher**
with `afterok:<existing-summary-job>`. It never queues a new benchmark or a full
native-control training. SPORC and all other Tigris jobs are untouched.

The dispatcher revalidates the prepared contract and the **original frozen raw
benchmark admission**, including its restart and I/O artifacts. Slurm completion
or a cached `passed` flag alone is insufficient. Failed/incomplete verification,
changed source/environment/data identity, an invalid recommendation or conflicting
production ownership blocks production. New production uses the admitted frozen
decay model/runtime/optimizer/engine code, not whatever a later checkout contains.
Only artifact locations/admission dependencies are injected into a private engine
namespace; no original scientific module globals or tensor operations are changed.

The existing benchmark measures both arms as disposable probes. The follow-up
authorizes only the unchanged **2,788,358-parameter decay candidate**, seed 101,
one GH200/native BatchNorm, batch 512, 1M attempted updates and 50 validations.
It submits train -> full-5M-validation evaluation -> candidate-only report, with
walltimes from the admitted benchmark and normal complete-state checkpoints.
There is no new paired-control claim and the independent test split stays closed.

## Queue the follow-up

Commit and push the new controller files first. On **Tigris**, not SPORC:

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only

  DECAY_BENCH="$(pwd -P)/checkpoints/part_ev_decay_hypotheses/decay_hypotheses_identityfix_20261204T025230Z"
  DECAY_FOLLOWUP="$(pwd -P)/checkpoints/part_ev_decay_candidate/decay_followup_$(date -u +%Y%m%dT%H%M%SZ)"
  printf 'Follow-up: %s\n' "${DECAY_FOLLOWUP}"

  bash sbatch/submit_part_ev_decay_candidate.sh \
    --mode plan --benchmark "${DECAY_BENCH}" --summary-job 1351044 \
    --output "${DECAY_FOLLOWUP}"

  bash sbatch/submit_part_ev_decay_candidate.sh \
    --mode attach --benchmark "${DECAY_BENCH}" --summary-job 1351044 \
    --output "${DECAY_FOLLOWUP}" --reviewed

  squeue --me -o '%.18i %.45j %.12T %.12l %R'
)
```

The public controller verifies that `1351044` is the recorded summary for this
specific prepared campaign and checks its live Slurm name, command and log path.
If that job is no longer available or failed, stop and inspect the result rather
than substituting another job ID. Neither command cancels or requeues the benchmark.

The added `evdhc_dispatch` job requests **30 minutes, 2 CPUs, 4 GiB RAM, no GPU**.
Training/evaluation each request **one GH200, 12 CPUs and 128 GiB RAM**. The report
requests 1 hour, 2 CPUs and 8 GiB RAM. Recommendations must fit the original
reviewed ceilings and live partition limits; the controller never clamps them.
The CPU dispatcher has no early checkpoint-warning signal.

`--reviewed` explicitly authorizes the later candidate-only production chain.
No GPU allocation is submitted until complete raw evidence passes. The original
paired decay dispatcher is interlocked by its existing production-owner registry
so it cannot subsequently launch an accidental extra control/comparison.

Partial or ambiguous submission responses are durably journaled and rejected on
blind retry. Keep the printed follow-up path. If attachment errors, inspect that
output/journal before making another timestamped output. Source/data/environment
guards remain enabled. Frozen donor files are read-only; owner markers are written
in the cooperating registries, outside the donor campaign itself.

The live job parser recognizes Slurm's compound field names such as
`AllocNode:Sid`, `CPUs/Task` and `ReqB:S:C:T`, while retaining paths with spaces.
An earlier controller failed by reading `AllocNode:Sid` as part of `Partition`.
After pulling this parser correction, use a **new follow-up output**, keeping the
same existing benchmark and summary job. Do not edit the failed frozen snapshot
or cancel/requeue the benchmark. Real identity/state disagreements still fail,
with the expected and observed fields now included in the error message.

## Review/status and deliberate recovery

Set `DECAY_FOLLOWUP` to the actual printed path before using these commands:

```bash
bash sbatch/submit_part_ev_decay_candidate.sh --mode status --output "${DECAY_FOLLOWUP}"
bash sbatch/submit_part_ev_decay_candidate.sh --mode review --output "${DECAY_FOLLOWUP}"
```

`review` needs the benchmark to have completed and rechecks raw evidence; `status`
only reads sidecars/logs. A later explicitly reviewed `--mode resume` requires all
prior production/report jobs to be terminal and authenticates the latest complete
training state, not the selected best weights. No automatic restart extension or
cross-cluster transfer is introduced. Replay consumes allocation time.

Developer tests cover prepared-but-incomplete admission, exact summary binding,
afterok dependencies, candidate-only authority, live limits, original-owner
interlocks, source freezing, private engine binding, Ranger checkpoint/restart,
and read-only status/reporting. Local CPU/fake-Slurm checks do not replace the
mandatory original GH200 benchmark. No tests submit real jobs.
