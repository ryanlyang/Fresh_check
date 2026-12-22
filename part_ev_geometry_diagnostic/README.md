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

No jobs were submitted during development. The user subsequently ran A100 job
22244687; its supplied findings are recorded below. Arithmetic attribution and
any future verification-policy correction remain unresolved.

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
was edited. The subsequent actual A100 collection below now supplies remote
measurements; further analysis can read its existing raw packets without another
GPU job. Any numerical-policy proposal still needs derivation and explicit review.

## Actual A100 collection: job 22244687

On 2026-12-22 the user supplied the completed report summary for
`shared_geometry_a100_20261221_v1`. Slurm records completion at
2026-12-21T23:13:29 after1m43s. The report says `complete=true`, `device=cuda`,
`method_inputs_identical=true`, and `admission_policy_revision=null`.
These are user-supplied remote summaries; raw remote packets have not been
retrieved and independently authenticated in this checkout.

Both source-specific collections reproduced failed original geometry checks for
the same seven fixture entries. Each failed for saved rank0, saved rank1 and the
fresh CUDA call:

- `forward_n65_s2409`, `forward_n65_s4291`;
- `forward_n97_s2409`, `forward_n97_s4291`;
- `forward_n128_s2409`, `forward_n128_s4291`;
- `gradient_n128_s4291`.

The gradient entry repeats the forward N128/seed4291 input under another proof
purpose. These are seven fixture entries, not seven independent input samples
or statistical performance trials. The two methods also share identical inputs
and native geometry; their agreement is evidence about the shared computation,
not two independent demonstrations of classifier failure.

For `gradient_n128_s4291`, all six reported source/rank/new-CUDA combinations
give the same maximum ratios of absolute error to the original componentwise
allowance:

| Feature | Maximum reported ratio | Original component check |
| --- | ---: | --- |
| log kt | 2.0083754820863184 | Fail |
| log z | 0.011228015041288479 | Pass |
| log angular distance | 0.837245804842926 | Pass |

In that fixture, each method reports zero successive-call changes across its
twenty CPU-FP32 calls and zero across its twenty CUDA-FP32 calls. The whole
native call after tracing is bitwise equal to the preceding call on each backend.
This supports reproducibility under the tested call history; it is not a proof
about every possible optimizer/fuser history or all other fixtures. Matching
ratios alone do not prove bitwise equality of the entire old and new arrays.

The first differing separately materialized native-helper field is
`coordinates_i.pt`. This is observational ordering. It does not identify the
cause of the failing log-kt pair, exclude rapidity/phi differences, or show that
transverse-momentum error dominates the subsequent angular/log arithmetic.
The subsequent read-only extracts below supply the per-pair breakdown and
coordinate-substitution evidence. They identify a different mechanism at the
failing pair than the first differing helper field might suggest.

### Per-pair arithmetic and complete saved-case replay

The later user-supplied sparse-source extraction reports that all seven failed entries pass
the existing mass envelope and log-z comparison. All seven fail log kt; two also
fail log angular distance (N65/2409 at ratio1.109394870 and N128/2409 at
ratio1.054372348). The largest reported log-kt ratio is2.521061089 at N97/4291.
Consequently neither a log-kt-only exception nor an arbitrary2x multiplier
would address the full observed failure set.

At the worst log-kt pair within gradient N128/4291 (jet1, particles87/49),
the serialized CPU and CUDA helper pt and rapidity are identical. Each phi
differs by one FP32 ULP, in opposite directions (absolute difference2^-27).
The unwrapped phi differences differ by2^-26; after native
`(phi_i - phi_j + pi) % (2*pi) - pi`, the wrapped differences differ by2^-22:

| Quantity at this pair | CPU FP32 | CUDA FP32 |
| --- | ---: | ---: |
| Wrapped phi difference | 0.03410792350769043 | 0.03410768508911133 |
| Angular distance | 0.04456833750009537 | 0.04456815496087074 |
| log kt | -0.002661667764186859 | -0.002665791427716613 |

Both native FP64 backends and the independent scalar FP64 witness give
log kt=-0.0026640947541440954 at this pair. CPU FP32 differs from that witness
by+2.426989957e-6; CUDA FP32 differs by-1.696673573e-6. Their mutual difference
4.123663530e-6 exceeds the original2.053233355e-6 allowance near log kt=0.
CPU FP32 therefore cannot be treated as the exact real-equation value.
Explicit scalar FP32 rounding of the supplied phi values locally reproduces
both reported wrapped differences and the original2.008375482 ratio; this
check executes no CUDA code.

Swapping the CPU/CUDA helper coordinates transfers the critical pair's feature
result between backends. For that complete fixture, each substitution's first
three features meet the original tolerance (worst ratio below0.057). The
extraction also reports **bitwise equality of the complete old rank0 and rank1
geometry arrays to the new native CUDA array for this fixture**. This strengthens
the earlier ratio-only evidence for this fixture, without extending the claim
to every old/new call or identifying a unique faulty CUDA instruction.

A further read-only CPU replay then covered all27 saved cases per method,
including all eight numerical controls, both archived ranks where present and
the new unmodified whole CUDA outputs. It independently evaluates the literal
feature equations from the saved native CUDA-helper coordinates, rather than
comparing two separately rounded coordinate populations:

| Method | Cases | Geometry-array comparisons | Worst first-three-feature ratio | Feature failures | Mass failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sparse code | 27 | 65 | 0.056534882147770436 | 0 | 0 |
| Mixed orthogonal | 27 | 65 | 0.056534882147770436 | 0 | 0 |

The worst occurs at forward N128/4291, new whole CUDA output, log kt. These are
130 array comparisons across54 case entries; they are correlated observations,
not independent statistical trials. The replay retains the original
`atol=2e-6, rtol=2e-5` first-three-feature comparison and separately reconstructs
the existing mass envelope. It authenticates stored packet hashes and the frozen
request/source through the diagnostic reader; the printed extraction is still
user-supplied evidence, not a local reauthentication of remote bytes.

### Candidate verifier correction: not adopted

This supports investigating a staged verifier: independently qualify the native
rounded pt/rapidity/phi against the exact serialized four-vectors, then replay
the feature equations from those qualified coordinates under the original
feature tolerances. The existing mass envelope and model/gradient checks would
remain separate. Coordinate witnesses must not be accepted merely because they
make the features agree: their domains, branch/signed-zero behavior, constituent
identity, duplicated pair occurrences, precision and arithmetic error must be
independently checked. All valid, wrapped and diagonal pairs must remain covered.
Summary and dispatch would each need to reconstruct both stages from complete,
source/job-bound raw evidence and reject missing or corrupted witnesses.

The same-coordinate replay qualifies only the downstream feature arithmetic;
it does **not** yet qualify the coordinates themselves. An explicit primitive
arithmetic/conditioning policy, corruption/rejection tests and complete raw
reconstruction remain necessary before a revised gate can be proposed for
adoption. Rapidity near zero, floors, duplicates, angular endpoints, underflow
and fusion require deliberate treatment; a blanket coordinate-relative tolerance
or a tolerance fitted to the observed maximum would be insufficient.

NVIDIA's [CUDA standard-function accuracy discussion](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#standard-functions)
lists, for example,3ULP for `atan2f` and1ULP for `logf` relative to correctly
rounded results, but explicitly says its extensively tested bounds are **not
guaranteed bounds**. Those figures are useful prior qualification information,
not proof of the actual PyTorch kernel's instruction sequence or universal
certificates. Any proposed policy must bind the applicable runtime/operations
and disclose that limitation rather than silently assuming a library guarantee.

No additional GPU collection was needed for this analysis. Production geometry,
floors, precision, input information and all existing acceptance rules remain
unchanged; the original mass envelope grants no angular exception.

Sparse and mixed remain blocked by their existing geometry gate. Reciprocal v2
uses the same native geometry and retains this strict comparison, so its queued
benchmark may encounter the same blocker. No queued job, frozen snapshot,
admission requirement or training authority was changed by recording this result.

### Subsequently authorized implementation

The user authorized implementing/testing the scoped correction after the above
analysis. [Version1 implementation and verification evidence](../part_ev_native_geometry/README.md)
now provide independent input-derived coordinate enclosures, original-tolerance
feature replay, complete source/job/rank witnesses and rejection coverage.
Fresh sparse/mixed SPORC sources require a model-free27-case geometry bank on
each actual rank; summary and dispatch independently reconstruct it. All other
admission checks remain, including the existing mass envelope and the stricter
original direct mass check in structural proofs. Native/Tigris defaults, axial,
reciprocal and all frozen campaigns retain their prior policies.

The actual retained A100 packets have not yet been evaluated under Stage A in
this checkout. The new CPU-only reader can do that without a GPU allocation or
changing an original report. Its result is advisory and cannot replace a fresh
benchmark's bank, memory, restart and measured-runtime admission.
