# Radiation proxy arithmetic and SPORC phase-memory retry

This is a fresh benchmark/pipeline retry, not a re-summary of the failed run.
Do not edit or reuse `radiation_20261208T041126Z` or its frozen source. Its
benchmark 22218894 failed during actual-model ROOT continuation with
`Negative proxy mass square`; it did not establish production admission.

## Narrow arithmetic correction

The original implementation computed a spatial norm, used it to lift a
tolerance-admissible four-vector's energy, then recomputed the spatial norm on
the repacked proxy. Near a lightlike boundary, different reduction layouts can
round differently. A higher second norm can produce a negative computed mass
even though the lifted energy equals the first norm.

`part_ev_radiation.geometry.coordinates` now uses the **same FP64 norm** for
causality checking, energy lifting and the factored mass square. Unusable rows
use consistent dummy energy/norm values. Gradients remain attached through the
original norm and maximum. There is no blanket negative-mass clamp, detached
solve, relaxed causality tolerance or change to native inputs. Materially
spacelike, negative-energy and nonfinite valid inputs still fail.

This corrects a concrete arithmetic inconsistency. The offending ROOT sample
and CUDA reduction were not captured; the original failure has not been
reproduced on CPU. The one-ULP test is explicitly fault-injected, not remote
evidence. A fresh successful real-stream continuation is still required.

Prepared mathematical evidence and both ranks' early CUDA preflight now require
96 proxy cases: contiguous/channel-major/strided layouts; singleton, 17- and
128-particle inputs and a full local 256-by-128 batch; lightlike, tolerated
lifting, timelike and masked/zero-pT cases; input and composite policies. The
probe checks finite derivatives, nonnegative mass, independent componentwise
mass arithmetic, smooth scalar-oracle values/gradients and genuine-invalid-input
rejection. It does not consume RNG or read test data. High-scale mass checks use
an explicit 64-FP64-epsilon times `max(1, energy^2)` roundoff bound; the original
full mechanism's value/gradient admission tolerances are unchanged.

## Phase-memory port

Fresh readouts campaigns reuse the tested frontier memory lifecycle helpers,
included in their dependency-complete snapshots. Completed gradients and unused
allocator cache are released at phase boundaries, including before/after the
same root-only FP32 validation used in production, between distinct inference
batch cases, and at finite evaluation-file boundaries. Ordinary training steps
do not flush the allocator. Full-capacity batches, stress, native inputs and
warmup/measurement counts are unchanged.

Both ranks report ordered phase traces, cumulative allocator peaks, retry/OOM
counters, executed cleanup and elapsed time. The original 90% allocated/reserved
ceiling remains enforced, with no peak resets inside an arm. A later cleanup
cannot erase an earlier excessive reservation. Admission authenticates the new
runtime policy, restart probe, phase records and measured costs; old records
cannot be retroactively reclassified as passing. Validation and finite-file
boundary overhead is included in runtime projections.

The shared port also applies to fresh **origin** and **covariance** campaigns.
It does not fix, suppress or relax covariance's separate continuation-counter
comparison failure. That issue still needs its own investigation. No existing
origin/covariance outputs or jobs are changed by this correction.

## Queue a fresh radiation pipeline on SPORC

After committing/pushing the corrected source locally, run on `sporcsubmit`:

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only

  radiation_retry="${PWD}/checkpoints/part_ev_readouts_sporc/radiation_proxyfix_$(date -u +%Y%m%dT%H%M%SZ)"
  printf 'Fresh radiation campaign: %s\n' "${radiation_retry}"

  bash sbatch/submit_part_ev_readouts_sporc.sh \
    --mode plan --model radiation --output "${radiation_retry}"

  bash sbatch/submit_part_ev_readouts_sporc.sh \
    --mode pipeline --model radiation --output "${radiation_retry}" \
    --reviewed

  squeue --me -o '%.18i %.44j %.12T %.12l %R'
)
```

This queues prepare → benchmark → summary → dependent dispatch. Dispatch must
independently authenticate/recheck all raw evidence and Slurm provenance before
submitting exactly one candidate train/evaluate/report chain. Benchmark Slurm
completion or a saved green summary alone is insufficient. The disposable
native control is benchmark-only, not an extra full training.

Production requests two same-node A100s for an **8-day allocation**, not a claim
that the full run fits in eight days. The full seed-101/batch-512/Ranger
1,000,000-attempt/50-check schedule is unchanged. A planned stop exits 75 with a
complete restart; use the existing reviewed full-state resume procedure. No
automatic shortened training, evaluation of incomplete training, or weights-only
continuation is introduced.

For inspection, set `radiation_retry` to the printed exact path and run:

```bash
bash sbatch/submit_part_ev_readouts_sporc.sh --mode review --output "${radiation_retry}"
bash sbatch/submit_part_ev_readouts_sporc.sh --mode status --output "${radiation_retry}"
```

CPU tests do not establish A100/GH200 memory, CUDA layout behavior, real ROOT
trajectory agreement, end-to-end runtime, production admission or classification
gains. Those remain remote benchmark responsibilities. No jobs were submitted
and no RC environments or existing campaigns were modified during development.
