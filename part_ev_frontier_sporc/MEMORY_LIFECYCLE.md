# SPORC phase-boundary allocator correction

## Evidence and scope

The original template benchmark `22218671` completed, but its summary rejected
GPU memory headroom and dependent dispatch `22218673` was cancelled. The reported
rank-0 whole-arm reservation peaks were 35.697 GiB for the candidate and 35.688 GiB
for the native control, above a 35.565-GiB ceiling on a 39.516-GiB A100. Both arms
reported roughly 17.925-GiB live allocation peaks. Sampled post-step training and
stress reservations were about 20.1 GiB, and verification reserved about 20.66 GiB.

That pattern is consistent with allocator-cache pressure during rank-0-only
work, not evidence that class-template matching itself exceeds live memory.
The old pooled peaks do NOT identify the exact offending phase, prove allocator
fragmentation, or prove that cleanup will fix it. No OOM is inferred from a
reserved-memory rejection. Fresh GPU measurements remain mandatory.

This change is confined to newly frozen **SPORC frontier** campaigns (grammar,
template, manybody and frames). Tigris, the separate readouts SPORC package,
currently queued frozen jobs, existing outputs and RC environments are untouched.
It changes execution-memory lifecycle, not architecture, inputs, batch sizes,
precision, seeds, Ranger/scaler rules, schedule or admission tolerances.

## What changes

- Boundary cleanup clears only completed gradients, collects unreachable Python
  objects, synchronizes and releases unused allocator cache. It does not free
  live tensors by fiat or reset weights, optimizer/scaler clocks, modes, RNG,
  private generators, trimmer state or stream cursors.
- No cache flush is added to an ordinary training update or validation batch.
  Training, checkpoint I/O, validation, full-capacity stress, pathological probes,
  inference and finite-file evaluation have explicit phase boundaries.
- Inference retains all native fixtures and original cases: N=128, batches
  256/1/512, warmups 10/10/1 and measured steps 20/100/3. Cache is released between
  these distinct cases; no inference case is removed or reduced.
- Benchmark and production streaming validation call the **same** boundary
  implementation. Its measured walltime includes entry/exit cleanup and rank
  coordination. Production also releases unneeded prior training inputs before
  validation; finite-file evaluation cleans at file boundaries.
- Existing two-rank complete-state/repeat/disk/resume probes now exercise the
  same boundary helper at their isolated validation transaction. Exact restored
  serialization remains distinct from tolerance-bounded floating trajectories.

`memory_lifecycle.py` records coherent allocator-stat snapshots before/after
cleanup and at phase completion: current/live allocated and reserved bytes,
**cumulative** allocated/reserved peaks, inactive split bytes, allocation retries
and OOM counters. Snapshots are cumulative high-water observations, not a claim
of separately reset per-phase maxima. The first interval whose peak grows can
locate the growth without concealing an earlier violation.

There is still only the original reset at the beginning of each timed arm.
There are **no mid-arm/phase peak resets**. Separate verification peaks remain
recorded before those arms. Later cleanup cannot retroactively erase a high
water. Admission checks all phase snapshots, monotonic peak/counter ordering,
complete phase/rank coverage, nested validation/inference records and agreement
between final trace high waters and the original whole-arm peak records.

The 90% per-GPU ceiling, live-allocation ordering, reserved headroom, actual
global512/local256 DDP workload, root512 FP32 validation, restart, correctness,
host-memory and runtime gates remain. Raw runtime policy and restart proofs bind
the new lifecycle; a policy string without executed phase records is insufficient.
File-boundary overhead is conservatively included in evaluation projections.
Eight-day production allocations and full-schedule completion gates are unchanged.

## Fresh, independent recovery path

This is deliberately a **fresh full pipeline**, not a CPU rescoring of the old
benchmark or an unverified short-probe promotion. Existing numerical/timing
evidence is preserved, but not relabeled as evidence for altered execution.
No automatic fallback, ceiling increase or manual green summary is accepted.

Commit/push the correction locally first. Then on **sporcsubmit**, preview:

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
TEMPLATE_CACHEFIX="${PWD}/checkpoints/part_ev_frontier_sporc/template_cachefix_$(date -u +%Y%m%dT%H%M%SZ)"
bash sbatch/submit_part_ev_frontier_sporc.sh \
  --mode plan --model template --output "${TEMPLATE_CACHEFIX}"
```

If the preview is correct, in the same terminal:

```bash
bash sbatch/submit_part_ev_frontier_sporc.sh \
  --mode pipeline --model template --output "${TEMPLATE_CACHEFIX}" --reviewed
squeue --me -o '%.18i %.44j %.12T %.12l %R'
```

The new chain submits prepare -> benchmark -> summary -> dependent dispatch.
Only fresh, admitted evidence may trigger one candidate train/evaluate/report
chain. No additional full control training is added. The old template dispatch
is cancelled already; nothing here cancels other jobs. Pulling changes does
**not** patch any queued source snapshot. Other frontier methods can use the same
new pipeline if separately selected for a fresh retry; their current results
remain unknown until measured.

Review/status use the new output:

```bash
bash sbatch/submit_part_ev_frontier_sporc.sh --mode review --output "${TEMPLATE_CACHEFIX}"
bash sbatch/submit_part_ev_frontier_sporc.sh --mode status --output "${TEMPLATE_CACHEFIX}"
```

Do not edit `template_20261207T205623Z`, its source/summary/raw evidence, or reset
its peaks. No local test establishes that a future A100 benchmark passes.

## Local verification (2026-12-08)

- Full frontier suite: **221 passed, 2 skipped**. The skips are the real CUDA
  allocator test (no local CUDA GPU) and the real two-process Gloo test (this
  Windows CPU build has no usable Gloo transport). Neither is claimed passed.
- Adjacent class-template Tigris and separate SPORC readouts launcher/evidence/
  continuation regressions: **85 passed**. Those implementations were not edited.
- Bash syntax, Python execution/imports, read-only template preview and diff
  whitespace checks passed.
- CPU/fake-allocator tests verify unchanged model/buffer/optimizer/RNG/mode/clock
  state, boundary-only cleanup, preserved high waters, rejection of the observed
  35.697-GiB-style overshoot after a later cleanup, duration accounting, complete
  phase/rank coverage, old/missing evidence rejection and restarted transactions.
  A long-runtime synthetic fixture was updated to carry consistent phase timing
  after the new timing-consistency gate was added; the full suite passed afterward.
- Remaining remote checks: actual A100 reservations/live memory, CUDA/NCCL/
  SyncBatchNorm trajectories, allocator behavior during root heartbeats, measured
  transition costs and actual Slurm admission/dispatch. The old failure cannot be
  declared fixed on hardware until the fresh benchmark supplies that evidence.
- No jobs were submitted/cancelled, environments modified or old campaign
  artifacts changed. No independent test data was opened.
