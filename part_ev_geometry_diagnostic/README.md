# Standalone sparse/mixed A100 geometry diagnostic

This investigates the shared N=128/seed4291 physical-geometry mismatch. The saved
rank0 A100-versus-CPU `log_kt` comparison failed at ratio2.008375482 of the
unchanged bound. It neither changes that gate nor qualifies either classifier.
No model or optimizer is constructed, no updates occur, and no JetClass ROOT
data is opened. All inputs are the original public synthetic fixtures or
explicit numerical controls. The native feature algorithm, floors, four-vector
order, precision and original source files are not edited.

The preparer authenticates both original failed campaigns, copies their complete
source snapshots into **separate namespaces/directories**, and retains all three
gradient geometry packets plus the shared forward/execution packet from each
original rank. No common source file is silently selected from one campaign over
the other. The diagnostic's own complete source is frozen separately. Both
campaigns must use the same existing interpreter/environment; Conda executable
aliases may resolve to the same binary, while artifact symlinks remain forbidden.
Preparation and execution never modify the original campaigns or submit jobs.

One allocation runs the two source-specific workers sequentially in separate
processes on one visible A100. Each worker enforces Linux x86_64, A100 capability
8.0, an actual tier3 allocation, the original interpreter and installed runtime
environment. Its project imports must stay inside its selected frozen snapshot
or the new diagnostic source. CPU-only reduction authenticates raw readbacks and
regenerates the inputs from each copied source. A local CPU mode is explicitly
labelled and cannot certify CUDA.

## Measurements

Each method runs all three original gradient fixtures and all sixteen forward
fixtures. Eight additional controls cover hand-computable values, wrapped angles
near +/-pi, signed-zero endpoints, duplicate constituents, near-collinear
vectors, native clipping floors, wrapped padding and its particle permutation.
The entire padded pair population is retained. Valid/wrapped/diagonal subsets
are reported separately; the mask does not change native geometry computation.

For every case:

- Retain twenty successive **unmodified native whole-function calls**, beginning
  before intermediate capture, on CPU FP32/FP64 and CUDA FP32/FP64. The FP32 call
  uses the original source's `verification.geometry`; native FP64 is a separate
  diagnostic execution, not replacement production preprocessing.
  These calls sample diagnostic warm-up behavior; they are not optimizer attempts
  or a claim to reproduce the original benchmark's exact prior call history.
- Record native helper coordinates and scripted delta-R-squared, separately
  expanded arithmetic, transverse momentum, rapidity intermediates, atan2,
  wrapped-angle intermediates, angular distance, kt/z, mass cancellation,
  clipping and all four logged features. Retain scripted code/graphs and a native
  whole-function call after tracing, including its equality to the prior call.
- Compute an independent scalar Python-math FP64 witness from the exact FP32
  four-vectors using hypot/log1p/fsum. This represents stable real equations; it
  is not an emulator of native FP32 or the literal native FP64 operation order.
- Swap CPU/GPU helper coordinates in separately materialized replays and retain
  both outputs. These probes help distinguish incoming-coordinate differences
  from subsequent arithmetic, but do not identify unique causal percentages.
- Compare the original saved geometry from **both ranks**, regenerate case/input
  identities, and reconstruct the original componentwise and mass-envelope
  checks. Original failures remain failures; no tolerance is increased.

Intermediate materialization can change fusion or execution. Accordingly the
report never pretends that separately expanded operations are the exact internal
instruction trace of an unmodified fused native call. Its first differing stage
is an observational ordering, not proof of a unique faulty kernel. Native call
stability and post-trace differences are data, not silently ignored discrepancies.
No JIT/fuser override or replacement native implementation is installed.
Within `native_helpers`, pt/rapidity/phi, `used_r2` and `mass2` come from direct
native helper calls, preserving the native scripted helper's [B,1,pairs]
argument rank. The other intermediate fields are separately expanded equations;
they are not intercepted values from inside the native coordinate kernels.

`results/report.json` separates collection completion, observed original-gate
failures and unresolved arithmetic attribution. It always has
`scope.authorizes_training=false`, no admission-policy revision and
`arithmetic_cause_established=false`. A successful Slurm exit means complete
collection, not that the old bound passed or that a new roundoff policy is valid.
An exception retains a stage-labelled error and exits nonzero. Partial outputs
cannot be retried in place. A future numerical-policy proposal requires separate
derivation, corruption tests and review before either benchmark is requeued.

Bounded allowances are 2GiB new results, 128MiB per packet, 1GiB copied original
proofs, 512MiB combined source and 1GiB free reserve. Preparation checks the full
allowance plus the actual copied metadata bytes before creating an output.
Both original ranks' retained gradient/shared packets are required; a missing
packet fails preparation rather than being regenerated as purported old evidence.
Nothing is deleted to manufacture space.

## Prepare and queue one diagnostic

Commit/synchronize the new diagnostic files first. On `sporcsubmit`, use the
existing interpreter and a fresh directory. Preparation is CPU-only and does not
read the ROOT paths named in the old metadata. The requested allocation is one
A100, four CPUs, 16GiB and 45 minutes, subject to actual live scheduler limits.
This command submits exactly one diagnostic and no production/benchmark chain:

```bash
(
set -eu
cd /home/ryreu/atlas/Fresh_check
PY=/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python
D="$PWD/diagnostics/shared_geometry_a100_20261221_v1"

"$PY" -B scripts/prepare_part_ev_geometry_diagnostic.py \
  --sparse-campaign "$PWD/checkpoints/part_ev_sparse_code_sporc/sparse_s101_v2" \
  --mixed-campaign "$PWD/checkpoints/part_ev_mixed_orthogonal_sporc/mixed_s101_v2" \
  --output "$D"

sbatch --parsable --job-name=shared_geometry_diagnostic \
  --partition=tier3 --account=reu-aisocial --nodes=1 --ntasks=1 \
  --cpus-per-task=4 --mem=16G --gres=gpu:a100:1 --time=00:45:00 \
  --no-requeue --output="$D/%x_%j.out" --error="$D/%x_%j.err" \
  --wrap="PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 '$PY' -B '$D/source/scripts/run_part_ev_geometry_diagnostic.py' --output '$D'"
)
```

Read `results/report.json`, the two method reports, and any method/root
`error.json`. Raw references include SHA256 and byte length. CPU emulation for
software verification uses the same frozen worker with `--device cpu`; its
report explicitly lacks CUDA roles/substitutions and actual A100 authority.

No jobs have been submitted during development. Actual CUDA behavior and the
cause of the observed rounding discrepancy remain unmeasured by this new setup.

## Local verification, 2026-12-21

```text
pytest -q tests/test_part_ev_geometry_diagnostic.py
21 passed (265.90 s)

Existing Python3.10 / PyTorch2.10 CPU environment, focused math/alias checks:
6 passed, 15 deselected (8.67 s)

Preparation checks repeated after accounting for copied metadata headroom:
2 passed, 19 deselected (48.78 s)
```

The complete frozen CPU test uses actual copied repository sources and synthetic
archival proof packets containing the reported failing value. Both original
locations are renamed unavailable before execution. Frozen model-builder traps
verify that neither classifier is instantiated. The two method workers and CPU
reducer finish without the checkout or original directories, retain the known
failed gate, and keep all training-authority flags false. These are software
fixtures, not newly measured A100 results or an audit of remotely retained bytes.

All 54 resulting raw packets were separately reauthenticated and replayed. The
largest CPU packet was 32.70MiB and total CPU results 314.55MiB, within the fixed
allowances. These are serialized CPU measurements, not A100 memory/runtime
claims. Tests reject missing source dependencies even after resealing hashes,
changed evidence, wrong interpreter, insufficient headroom before output creation,
missing roles/stages/calls, wrong pair order, altered scalar/CPU computations,
live-checkout reduction and a forged CPU report claiming A100 authority. The
unavailable-GPU preflight writes an error and cannot publish a completed report.
An OS-alias simulation covers the Conda interpreter rule while preserving the
artifact no-symlink rule; actual POSIX/CUDA execution remains remote-only.

Changed Python syntax, the documented queue command's Bash syntax and source
whitespace checks passed. No existing candidate, gate, environment or campaign
was edited. The next step is the single actual A100 collection above; only then
can its raw measurements support a separately reviewed numerical-policy proposal.
