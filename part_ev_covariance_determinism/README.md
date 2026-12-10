# Covariance determinism A/B diagnostic — SPORC only, evidence only

This follows diagnostic **22220045** for the immutable donor
`part_ev_readouts_sporc/covariance_20261208T041126Z`. It does not alter the
covariance mechanism, original comparison bounds, old diagnostic, saved
campaigns, environments or production queue. There is **no dispatch**.

## What the evidence establishes, and what it does not

Two fresh low-instrumentation trajectories had already diverged by attempted
update 3, before restoration. By update 6, four RAdam `exp_avg` tensors exceeded
the original bounds: the three pair-embedding convolution weights and block 0's
EV edge projection (eight elements per rank). Model/buffer errors and loss
comparisons stayed inside their existing bounds. Immediate restoration was
exact. This is not exclusively a checkpoint-restoration problem.

The recorded runtime had both cuDNN determinism and general deterministic
algorithms disabled. Three affected convolution tensors make deterministic
convolution a useful hypothesis to test, **not an identified root cause**.
The heavily traced mode's agreement does not exonerate production execution:
its synchronous copies changed execution history. Health floats and integer
saturation counters still fail exact scalar comparisons when unequal; this
diagnostic does not waive them or change their thresholds.

## One allocation, separately initialized worker processes

Request: **tier3, two same-node A100s, 8 CPUs, 128 GiB host RAM, four-hour cap**,
with a five-minute shutdown margin. Four hours is a conservative allocation
budget for repeated initialization and real ROOT replay, not a measured runtime
promise or a production throughput estimate. There is no debug fallback.

The mandatory order is **A0 → B0 → B1 → A1**:

| Mode | cuDNN deterministic | General deterministic algorithms | cuBLAS workspace |
|---|---|---|---|
| A: `baseline` | false | false | unset |
| B: `cudnn` | true | false | unset |
| Conditional `strict` | true | true, errors enabled | `:4096:8` |

Every entry starts an independent `torchrun` process group; neither CUDA context,
cuDNN cache nor allocator state carries between settings/repeats. The controller
uses only the standard library and never imports PyTorch. All modes use
`PYTHONHASHSEED=101`, the same prescribed thread counts, benchmark=false and
TF32=false. Hash seeding is a common diagnostic control, not a claim to recreate
the old process's hash layout. Only the cuDNN determinism flag changes between
A and B. Effective flags, cuBLAS configuration, CUDA/PyTorch/cuDNN/driver/GPU
identity and NCCL environment are recorded and checked. The strict arm is a
bundle of broader reproducibility controls, not isolation of one kernel.

For each entry, the unchanged frozen scientific code supplies the full all-eight
noncompact candidate, SyncBatchNorm, FP16 AMP, complete Ranger/Lookahead/RAdam,
native trimmer and real train-only ROOT loader. Global batch is 512, local 256,
one loader worker, two CPU threads per rank, seed 101. Prefix: 3 attempted
updates; continuation: 3 more, crossing Lookahead's six-successful-update
boundary when updates succeed.

The original continuation engine is reused for all five trials:

1. Uninterrupted reference, including exact disk serialization roundtrip.
2. Same model, restored in-memory anchor.
3. Rebuilt model, restored in-memory anchor.
4. Rebuilt model, restored disk anchor.
5. Second fresh uninterrupted prefix and continuation.

Each entry uses **21 attempted updates per rank**, not 21 full training steps
per trial. Mandatory total is 84; conditional strict repeats add 42, for a hard
job maximum of **126 per rank**. There are no retained-old-probe repeat trials
and no additional full control trainings. Donor probe bytes are authenticated
read-only but never modified or used as a substitute for lost trajectories.

No projection hooks, additional forwards, per-update state snapshots, gradient
copies, profiler traces or CUDA launch blocking are added. Original production
health collection, loss/input hashes, collective coordination and final CPU
snapshots remain: “non-traced” does not mean synchronization-free. Additional
fingerprints hash only the already-created final CPU snapshots, not GPU data.
Already-computed input hashes for all 21 attempts, including both prefixes,
must match rank-for-rank across modes and process repeats. Different data or
installed GPU/runtime identities cannot be interpreted as a determinism effect.

Both `cudnn` repeats must pass original full-state, update/input and fresh-prefix
comparisons. Exact final model/optimizer/scaler/health fingerprints are also
compared **within** that mode across independent processes. Hash inequality is
descriptive, not a newly invented numerical tolerance. Any original-rule failure
or unequal repeat fingerprints triggers two new strict processes automatically.
Identical arithmetic across *different* settings is not required or claimed.

Strict determinism errors are retained with rank, effective settings and full
traceback. A recognized unsupported-operation error is an investigation result,
**not** a passing comparison. Missing peer errors/unfinished comparisons are
explicit. OOM, malformed input, corrupt restoration, generic worker failures,
unknown errors and deadlines fail the diagnostic instead of masquerading as
unsupported determinism. No warn-only mode or silent kernel/model substitution
is allowed. Even strict mode does not establish universal CUDA/NCCL reproducibility.

## Authentication, retention and reading the result

Independent committed observer source is frozen under the new output; scientific
dependencies come from the donor's verified frozen source, not the live checkout.
The original bounds and exact restoration comparator are unchanged. Donor,
source, trial and rank JSON hashes are rechecked. All changed state leaves are
retained in the five per-rank trial JSONs, including optimizer differences that
would follow an earlier scalar failure. Trial output is not silently truncated.

At most six owned 128-MiB-capped anchors can exist, one per worker process.
JSONs are capped at 32 MiB each; the aggregate output budget is **1 GiB** with a
160-file cap. Submission requires **2 GiB free**, including safety. Ordinary
trial files are much smaller than these ceilings; no ROOT batches, validation
predictions or tensor histories are saved. If limits are reached, collection
stops explicitly. No old files/checkpoints are deleted. Submission is exclusive,
journaled and never automatically retried after ambiguous/partial acceptance.

Every completed worker is durable before the next starts. `core_report.json`
records authenticated mandatory A/B evidence before optional strict work and
declares `complete=false`. `report.json` means the planned evidence collection
finished, not that numerical comparisons passed or every strict comparison was
executable. `--mode review` recomputes summaries from authenticated trial records.
If optional work fails, review still authenticates the mandatory core. All
reports declare **no training authority, no benchmark-retry authority, no
tolerance changes and no comparison-rule changes**.

A promising setting would need a separately reviewed runtime correction and a
fresh full benchmark measuring memory/end-to-end cost under that same setting.
This short diagnostic does not admit production or demonstrate classification
gains. A clean baseline may mean the old failure did not reproduce, not that
cuDNN was exonerated. Agreement in this small study is not a long-run proof.

## Queue / review

Commit and push the new files locally first, then on **sporcsubmit**:

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only

  COV_DONOR="${PWD}/checkpoints/part_ev_readouts_sporc/covariance_20261208T041126Z"
  COV_AB="${PWD}/checkpoints/part_ev_covariance_determinism/ab_$(date -u +%Y%m%dT%H%M%SZ)"

  bash sbatch/submit_part_ev_covariance_determinism.sh \
    --mode plan --campaign "${COV_DONOR}" --output "${COV_AB}"

  bash sbatch/submit_part_ev_covariance_determinism.sh \
    --mode submit --campaign "${COV_DONOR}" --output "${COV_AB}" --reviewed

  printf 'Review: bash sbatch/submit_part_ev_covariance_determinism.sh --mode review --output %q\n' "${COV_AB}"
  squeue --me -o '%.18i %.44j %.12T %.12l %R'
)
```

`plan` and `review` are read-only. Only `submit --reviewed` submits one diagnostic
job. Existing SPORC/Tigris training, benchmark and evaluation jobs stay untouched.

## Primary guidance and verification boundary

PyTorch 2.5.1 explains that benchmark=false alone does not ensure deterministic
convolution; deterministic algorithms may be slower and can reject unsupported
operations. [Version-matched reproducibility guidance](https://github.com/pytorch/pytorch/blob/v2.5.1/docs/source/notes/randomness.rst).
The conditional strict workspace is selected before CUDA initialization, following
[CUDA 11.8 cuBLAS reproducibility guidance](https://docs.nvidia.com/cuda/archive/11.8.0/cublas/index.html#results-reproducibility).

Local CPU tests exercise the actual candidate and complete Ranger continuation,
exact-restore corruption rejection, non-traced enforcement, effective settings,
conditional controller paths, provenance, fake Slurm and submission safeguards.
They cannot establish A100/cuDNN/NCCL determinism, installed CUDA 11.8 strict-op
support, real ROOT replay, remote memory peaks or runtime. Those remain the
explicit purpose of the diagnostic, not passed checks inferred from local CPU.
