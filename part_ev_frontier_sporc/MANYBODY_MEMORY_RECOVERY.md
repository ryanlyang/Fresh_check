# Manybody/factorized-interaction SPORC memory recovery

The old campaign is
`checkpoints/part_ev_frontier_sporc/manybody_20261207T205623Z`.
Benchmark **22218679** completed; summary **22218680** rejected
`Actual allocated/reserved GPU headroom`. That log establishes a headroom
rejection, **not** an OOM, allocator fragmentation, or the offending phase.
The old manybody allocated/reserved numbers have not been supplied locally.

## Correction already implemented

New manybody snapshots already use the shared
[phase-boundary allocator correction](MEMORY_LIFECYCLE.md): discard completed
gradients, collect unreachable objects and release unused cache between major
phases, including benchmark/production validation and distinct full-capacity
inference cases. The ordinary training/validation inner loops do not flush the
allocator. Both-rank phase records preserve cumulative high waters, retries/OOM
counters and elapsed costs. Later cleanup cannot erase an earlier violation.

This is an execution-memory correction, not a change to the distinct-sender
factorization, body orders, receiver exclusion, all-eight noncompact LW State-EV
backbone, precision, inputs, batch sizes, Ranger state, seed or schedule. The
**90% allocated/reserved ceiling remains unchanged**. No extra full control
training is added. No model-specific simplification is justified by the current
log, so none is introduced.

## Inspect the actual old memory records first

The live launcher now provides a **read-only manybody `--mode memory`**. It
authenticates the launch/campaign/raw benchmark links and source snapshot, then
prints both arms' and ranks' whole-arm peaks, separate verification peaks and
sampled training/stress windows. It reads no checkpoints or dataset payloads,
does not invoke the old interpreter, and writes no files or Slurm state. It can
inspect legacy records without pretending they contain modern phase traces.

After committing/pushing these files locally, on `sporcsubmit`:

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only

  bash sbatch/submit_part_ev_frontier_sporc.sh \
    --mode memory --model manybody \
    --output /home/ryreu/atlas/Fresh_check/checkpoints/part_ev_frontier_sporc/manybody_20261207T205623Z
)
```

Interpret the result before submitting another job:

- `reserved_peak_only_headroom_violation` plus
  `fresh_boundary_retry_has_plausible_rationale: true` means the old whole-arm
  reservation breached the ceiling while recorded live peaks, separate
  verification peaks and sampled training/stress values stayed within it. A
  fresh boundary-corrected benchmark is a defensible next test, not a guaranteed
  fix or production admission.
- A live-allocation violation, excessive verification memory, or high sampled
  training/stress reservations needs further inspection. Boundary cleanup must
  not be assumed sufficient for sustained pressure inside a phase.
- Missing/inconsistent records, an incomplete benchmark or a failed modern
  phase trace are reported explicitly. A previously recorded memory correction
  is not blindly proposed again. Numbers within the memory ceiling alone do
  not establish that all other admission gates pass.

Allocated and reserved **high-water values may occur at different times**.
Their difference is not measured idle-cache size. Post-step samples can miss
transients. The report does not prove fragmentation, infer zero OOMs from absent
old counters, or retroactively re-score/promote the historical benchmark.

## Fresh retry after reviewing that evidence

If the inspection supports trying the existing correction, run a **new full
pipeline**. Do not rerun only the old summary or dispatch from old evidence.

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check

  manybody_retry="$(pwd -P)/checkpoints/part_ev_frontier_sporc/manybody_cachefix_$(date -u +%Y%m%dT%H%M%SZ)"
  printf 'Fresh manybody campaign: %s\n' "${manybody_retry}"

  bash sbatch/submit_part_ev_frontier_sporc.sh \
    --mode plan --model manybody --output "${manybody_retry}"

  bash sbatch/submit_part_ev_frontier_sporc.sh \
    --mode pipeline --model manybody --output "${manybody_retry}" \
    --reviewed

  printf 'Review later: bash sbatch/submit_part_ev_frontier_sporc.sh --mode review --output %q\n' "${manybody_retry}"
  printf 'Status later: bash sbatch/submit_part_ev_frontier_sporc.sh --mode status --output %q\n' "${manybody_retry}"
  squeue --me -o '%.18i %.44j %.12T %.12l %R'
)
```

This submits prepare → benchmark → summary → dependent dispatch. Dispatch still
authenticates/rechecks all fresh correctness, numerical health, memory, complete
restart and measured runtime evidence. Successful Slurm completion or a saved
green summary alone is insufficient. Exactly one candidate production chain
is submitted only after admission passes.

Production remains two same-node A100s with SyncBatchNorm, fresh seed 101,
global batch 512/local 256, full Ranger and **1,000,000 attempted updates / 50
validation checks**. The training request is an **eight-day allocation**, not a
claim the whole schedule fits in it. Measured total runtime remains honest;
an incomplete exit 75 requires reviewed complete-state continuation.

Old outputs and source snapshots, existing queues, Tigris functionality and RC
environments remain untouched. CPU/synthetic tests do not establish A100 memory,
real ROOT throughput or production admission. Those remain remote-only checks.

## Local verification

The frontier/manybody regression suite passed **392 tests, with 3 skips**. The
skips require a real CUDA allocator, usable two-process Gloo transport, or CUDA
FP16; none is reported as passing GPU evidence. Manybody-specific checks execute
the full 2,449,014-parameter model with populated Ranger state, prove exact
serialized-state/RNG/cursor preservation across cleanup, exercise a 512-jet CPU
validation batch, retain all original fixed-128 inference cases, and reject
missing/hidden phase-memory violations in either arm. Synthetic old-peak fixtures
are explicitly not measurements from the failed manybody campaign. A subprocess
test rejects any Torch/NumPy/ROOT import in read-only memory inspection. Pipeline
dispatch, frozen-source closure, adjacent math/gradient/restart tests and diff
checks also passed. No RC jobs were submitted or environments modified.
