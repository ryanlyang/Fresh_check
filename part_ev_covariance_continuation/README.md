# Covariance continuation diagnostic — SPORC, evidence only

This is the next investigation for covariance benchmark **22218902**, whose
failure reported `state.state.physical_train.health.projection_saturated`.
It does not change any scientific model, restart comparator, tolerance,
admission rule, old campaign, environment or production queue.

## Why a diagnostic first

The old recursive comparison stops at its first mismatch, before its later
per-update input-hash/loss checks. That error therefore does **not** establish
that the counter was the only difference, that all replayed inputs matched,
or that the floating trajectory was healthy. Exact serialized restoration and
numerical agreement **after subsequent updates** are separate questions.

The counter counts `abs(moment['x']) > 0.99`, with `moment['x']` in **FP64**.
The stored projection is FP32. In particular, FP32's representation of 0.99
becomes greater than the FP64 threshold when promoted: counting in FP32 can
incorrectly disagree even without a projection change. This observer follows
the actual FP64 comparison, not an approximate FP32 stand-in.

## What runs

One **tier3** allocation, **two same-node A100s**, 8 CPUs, 128 GiB host RAM,
**two-hour walltime** with a five-minute stop margin. `--partition debug` is an
explicit optional alternative; there is no automatic partition fallback.
The benchmark's exact frozen SPORC source and recorded interpreter supply the
full all-eight noncompact candidate, SyncBatchNorm, Ranger/Lookahead/RAdam,
native AMP, trimming and real train ROOT loader. Global batch is 512, local
batch 256, with one loader worker and two CPU threads per rank. No data inputs
or labels are changed; validation/test payloads are not opened.
The entire job has a hard maximum of **54 optimizer attempts per rank**, including
the optional retained follow-up. These are disposable probe updates, not a new
full training or control run. Two hours is an allocation cap, not a measured runtime promise. Slow ROOT I/O or
a deadline can leave partial trial reports; no phase is silently dropped to
claim completion.

Each observation mode uses three prefix attempts and three continuation
attempts (the latter are attempted updates 4–6). Trials are:

1. `uninterrupted`: fresh initialization, prefix, exact disk roundtrip, then
   continuation without restoring the model.
2. `same_model_memory`: restore the anchor into the same model/optimizer;
   recreate/replay the loader, restore RNG/modes, verify the entire restored
   checkpoint **exactly**, then continue.
3. `rebuilt_memory`: rebuild the model and optimizer, restore the in-memory
   anchor, recreate/replay the loader and perform the same exact checks.
4. `rebuilt_disk`: rebuild again and restore from the authenticated diagnostic
   disk anchor, with the same exact checks.
5. `fresh_uninterrupted`: start again from seed 101 and compare a second fresh
   prefix/continuation against the first. This exposes differences that already
   occur without resuming. The two prefix states are also compared explicitly.

There are two separate modes:

- `low`: no projection hooks, gradient copies or per-attempt full snapshots;
  compare every input hash, loss, schedule and health record, then the full final
  rank-local model/optimizer/scaler/RNG/modes/private-loader state.
- `traced`: observe the existing projection, native logits, residual and final
  logits without another forward; copy detached gradients and complete local
  state after each continuation attempt. Report threshold crossings, exact
  counts, values/distances and bounded crossing examples.

Every changed state leaf is reported, even after an earlier scalar mismatch.
Tensor reports include changed/out-of-bound element counts, maximum absolute
error and error relative to the original frozen restart bounds. Scalar and
integer differences remain failures under the existing comparator; they are
not waived. Gradient/projection trajectory bounds are **descriptive**, not new
admission criteria. The original comparator is also run unchanged and its first
error is retained alongside the complete inspection.

The exact model, buffers, populated Ranger moments/slow weights/cache, scaler,
per-rank RNG/trimmer/modes, cursors and private-loader restoration checks remain
hard stops. A tiny injected weight corruption must fail **before** any resumed
optimizer work. Cross-rank operations/errors are coordinated using the donor's
existing runtime; numerical mismatch collection itself does not abort inspection.

If `probes/actual_root_resume.pt` survives in the failed donor, its bytes are
hashed at submission and rechecked before reading. Two supplemental restored
continuations inspect it **read-only**. They are not called the original
uninterrupted trajectory: that reference was only in the failed process's RAM
and cannot be recovered from the saved anchor alone.
If either rank's retained repeat fails the original continuation rules, the
same job makes one bounded pair of **traced** retained-anchor continuations to
collect the projection/gradient details too. This conditional follow-up and its
execution status are recorded explicitly; it is not an adaptive tolerance or
an unbounded retry loop.

## Evidence, limits and interpretation

The diagnostic has its own commit-frozen source and output registry. The donor's
manifest, launch, campaign, optional failed benchmark and retained probe are
authenticated before and after execution. Model/data/installed-environment
checks come from the donor's frozen loader, not the current checkout. Actual GPU
name/memory/driver are recorded and compared with the failed benchmark; any
difference is explicit, not silently treated as the same environment.

One owned diagnostic anchor is reused between modes, capped at 128 MiB. Reports
contain statistics/hashes and up to 32 crossing examples, not ROOT batches,
prediction dumps or full tensor histories. All differing tensor/field summaries
are retained; oversized reports fail explicitly rather than silently truncating
the mismatch inventory. Each JSON is capped at 32 MiB, total diagnostic output
at 512 MiB with bounded file count; submission requires 1 GiB free. Full per-step
reference tensors live only in bounded host memory. The retained donor probe is
never overwritten or deleted. Submission acknowledgments are journaled; an
ambiguous/partial submission is never blindly retried into the same output.

Per-rank/per-trial JSON is published as each trial completes. `report.json`
means evidence collection finished, **not** that comparisons passed. Its review
authenticates referenced files. Inspect input equality, exact restore results,
all changed categories, first differences and threshold details before deciding
whether the issue is an engineering bug, ordinary CUDA variability, or both.

### Deadline retry and durable mandatory evidence (2026-12-09)

Diagnostic **22219241** hit its safe deadline during the optional retained donor
anchor trials, after completing the low and traced phases. This is a diagnostic
time-budget failure, not a demonstrated new model or restoration failure.
Its existing trial JSONs remain untouched and potentially useful; its error
records still correctly say incomplete/no admission.

New diagnostic snapshots request **02:00:00** and publish authenticated
`core_rank_0.json`, `core_rank_1.json` and `core_report.json` immediately after
the mandatory low/traced phases, before optional old-anchor work. Review checks
both rank files and every referenced trial hash/identity. A core report explicitly
declares `core_complete=true`, **`complete=false`**, and all four authority/change
flags false. If optional work later fails, review displays the durable core plus
the error; it does not manufacture an overall completed or passing diagnostic.
The final report still requires the original complete trial inventory, including
any required retained traced follow-up. No numerical comparison, saturation
counter, exact restore check, attempt/storage cap or tolerance is weakened.

Use a fresh output such as `continuation_deadlinefix_<UTC>` with the same frozen
donor, not a new covariance benchmark/production run. The command below discovers
that donor from benchmark 22218902. The requested partition must permit the full
two-hour diagnostic; no shorter debug request or automatic fallback is hidden.

Instrumentation adds synchronization and CPU copies. Neither mode recreates
the original allocator/kernel/prefetch history. A clean small diagnostic cannot
exonerate the failed benchmark or establish full-run behavior. A future narrow
correction, if justified by these results, needs its own review/tests and a fresh
benchmark. No scalar counter is ignored here, and no numerical bounds change.

Every report declares `authorizes_training=false`,
`authorizes_benchmark_retry=false`, `changes_tolerances=false` and
`changes_comparison_rules=false`. There is **no dispatch or production mode**.

## Queue on sporcsubmit

Commit/push the new diagnostic files locally first. Then run this block once:

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only

  covariance_log="$(find checkpoints/part_ev_readouts_sporc \
    -maxdepth 3 -type f \
    -name 'evreadouts_covariance_benchmark_22218902.out' -print -quit)"
  [[ -n "${covariance_log}" ]] || {
    echo 'Covariance benchmark log 22218902 not found; check the donor campaign path.'
    exit 1
  }

  covariance_donor="$(realpath "$(dirname "$(dirname "${covariance_log}")")")"
  covariance_diag="$(pwd -P)/checkpoints/part_ev_covariance_continuation/continuation_$(date -u +%Y%m%dT%H%M%SZ)"
  printf 'Donor: %s\nDiagnostic: %s\n' "${covariance_donor}" "${covariance_diag}"

  bash sbatch/submit_part_ev_covariance_continuation.sh \
    --mode plan --campaign "${covariance_donor}" --output "${covariance_diag}"

  bash sbatch/submit_part_ev_covariance_continuation.sh \
    --mode submit --campaign "${covariance_donor}" --output "${covariance_diag}" \
    --reviewed

  printf 'Review later: bash sbatch/submit_part_ev_covariance_continuation.sh --mode review --output %q\n' "${covariance_diag}"
  squeue --me -o '%.18i %.44j %.12T %.12l %R'
)
```

The launcher supports read-only `--mode plan` and `--mode review`. It does not
submit anything unless `--mode submit --reviewed` is given. Existing source
snapshots, gate decisions, jobs and environments stay untouched.

## Local versus remote verification

Local tests execute full-candidate CPU/Ranger fixture continuations, exact
restore rejection, non-short-circuit differences, FP64 threshold boundary cases,
hook cleanup, storage/provenance and fake-scheduler submission. They do **not**
establish real two-A100/SyncBatchNorm/NCCL/AMP or ROOT replay behavior. Those are
the purpose of the queued diagnostic, not facts inferred from CPU fixtures.
