# Proposed correction to native geometry verification

Recorded 2026-12-22. **Saved-A100 qualification passed; fresh benchmark admission pending.**
The [diagnostic findings](README.md#per-pair-arithmetic-and-complete-saved-case-replay)
contain the observed evidence. This document defines the next work and the
conditions for the correction. The user subsequently authorized implementation
and testing; the [implemented versioned rule and verification record](../part_ev_native_geometry/README.md)
now supersede the unresolved engineering details below. The user subsequently
reported complete saved-A100 coordinate qualification for both methods under
the matching current policy hash, with no failures and no training authority.
No queue change or modification of a frozen campaign is authorized by this
document.

The independent coordinate checker, rejection tests and fresh-source integration
are implemented. CPU analysis of the retained A100 packets has now passed on
SPORC, without another GPU allocation. Fresh benchmarks still require
their own mandatory27-case geometry bank on both ranks. The historical analysis
is advisory and cannot authorize production or replace those fresh gates.

## What the evidence supports

Both sparse and mixed have 27 saved diagnostic cases. Literal CPU feature replay
from the saved native CUDA-rounded coordinates passes all 65 geometry arrays per
method, including both archived ranks where present. The maximum ratio to the
original first-three-feature tolerance is 0.056534882147770436, with zero feature
or mass-envelope failures. These 130 correlated comparisons support the replay
stage; they do not establish the accuracy of the supplied coordinates.

At the identified N128/4291 pair, one-ULP differences in the individual azimuths
cross a rounding boundary in the native shifted/remainder wrap calculation.
Native CPU and CUDA FP64 agree with the scalar witness there. Treating CPU FP32
coordinates as exact truth introduces a downstream comparison failure despite
reproducible native CUDA results. Neither that observation nor the successful
replay proves the classification architectures are effective.

## Proposed computation and its boundaries

Preserve the actual native whole-function features consumed by the classifier.
Collect coordinate witnesses separately through the native helper, using the
declared original pair ordering, dtype and argument shapes. Do not replace the
whole function with an instrumented implementation or feed replayed features to
production. Separately materialized witnesses are not an internal instruction
trace; agreement with the untouched whole output must itself be checked.

**Stage A: independently qualify every rounded coordinate.** Start from the exact
serialized FP32 four-vectors, without using saved coordinate values to construct
their own acceptance allowance:

| Coordinate | Independent qualification to develop |
| --- | --- |
| Transverse momentum | Propagate rounding through the two squares, their reduction and square root. Account for the applicable operation order/fusion; check nonnegativity and exact-zero cases. |
| Rapidity | Propagate rounding through subtraction, the native denominator clamp, division, addition, logarithm and half scaling. Use an input-conditioned arithmetic enclosure, since a fixed relative tolerance on rapidity fails near zero. Preserve the actual rounded clamp constant and singular/domain behavior. |
| Azimuth | Compare with an independent scalar angle reference using an explicitly justified primitive error policy. Check quadrants, the signed-zero/origin conventions and both pi endpoints; circular distance alone cannot authenticate the correct branch. |

Use outward rounding for arithmetic enclosures and independently check their
implementation against scalar, hand-computable and boundary references. Specify
underflow, overflow, subnormal and nonfinite handling explicitly; unsupported
arithmetic domains fail qualification rather than receiving an unlimited
allowance. Preserve dependencies needed to avoid vacuous enclosures around
floors and repeated inputs. Do not infer acceptable bounds from the observed
maximum, select only passing fixtures, or assert a formal guarantee from
empirical library-accuracy tables.

The applicable native source, PyTorch/CUDA versions, precision, helper shapes and
relevant compiler/fuser behavior must be identified before freezing the primitive
policy. NVIDIA's [standard-function accuracy discussion](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#standard-functions)
provides useful qualification information but explicitly says its tested bounds
are not guaranteed. If the actual operations cannot be qualified under a precise
declared policy, admission remains blocked. The primitive allowances were
unresolved at proposal time; the implementation record now specifies the fixed
operational policy and its independently derived arithmetic enclosures. Its
empirical-library limitations remain explicit.

**Stage B: independently replay the feature equations.** Only after Stage A
passes, reconstruct the first three features on CPU from those qualified rounded
coordinates. Retain `atol=2e-6, rtol=2e-5` against the untouched whole native
output. Keep the existing mass cancellation envelope separately against the
original four-vectors. Retain every valid, wrapped and diagonal pair, all floors,
and the full prescribed fixture population. Model/value/gradient oracles continue
to use identical actual native geometry operands; their bounds do not change.

## Required rejection coverage and adoption evidence

The checker must reject missing coordinates, wrong shape/dtype, changed vectors,
incorrect pair/constituent identity, occurrences swapped between different
inputs, nonfinite values and
invalid branches. Every repeated occurrence must be checked against its own
declared input. Include coordinated corruptions that alter both a coordinate and
its downstream features so Stage B still agrees: Stage A must reject values
outside its independently derived allowance. Independently corrupt each logged
feature and mass feature to verify that the downstream checks remain effective.
No finite tolerance can reject every arbitrarily small perturbation; rejection
claims must name the permitted envelope and the tested corruption magnitude.

Retain duplicates, singletons, useful soft values, wrapped padding/permutations,
pi/signed-zero endpoints, near-collinear pairs, clipping neighborhoods and
rapidity near zero. Add analytic boundary fixtures to test the new arithmetic
checker, without removing or changing any original admission fixture. A proposed
conditioning limit that excludes an original fixture blocks adoption under this
correction; it must be flagged as a separate material departure.

The completed candidate policy must be evaluated against all 54 existing raw
case packets, not only the critical pair, with authenticated input/source and
packet identities. Report Stage A and Stage B separately, including failures
and maximum allowance usage. The existing replay results cannot be relabelled
as already passing Stage A or as production admission.

## Implemented gates and remaining queue order

1. The complete operational policy and independent/rejection tests are now
   implemented under the user's authorization. A changed reference construction
   is a numerical-policy revision even though final feature tolerances remain
   unchanged. The archived-A100 advisory qualification has subsequently passed;
   fresh distributed benchmark admission is still required.
2. Fresh sparse/mixed SPORC collectors/consumers opt in explicitly. Both summary
   and the initially queued dispatcher independently authenticate and reconstruct
   both stages, including a mandatory27-case geometry bank per actual A100 rank,
   with source/job/rank/hardware/case identity. Missing witnesses or controls block
   admission. Resealed-but-substantively-corrupted evidence is covered alongside
   checksum failures; the advisory archived review cannot authorize production.
3. Preserve original failed reports and immutable snapshots. Fresh benchmarks
   collect their own witnesses and pass all correctness, gradient, health,
   memory, restart and measured-runtime requirements. Do not manufacture
   retrospective production admission from the standalone diagnostic.
4. Use the previously authorized SPORC benchmark requests when fresh runs are
   ready: sparse three hours and mixed four hours. Select benchmark-only versus
   automatic-production pipeline mode explicitly; never silently upgrade an
   existing benchmark-only request. Actual live preflight and admission remain
   necessary before any production chain can be submitted.

Axial's separately queued benchmark is unaffected. Reciprocal v2 shares the
native geometry issue, so audit whether the correction applies to its proof
consumer as well; any adopted change belongs in a fresh versioned snapshot,
not its already queued source. The latest reciprocal benchmark outcome is
unknown here. No existing job is cancelled, patched or assumed admitted.

The classifier designs, native preprocessing/geometry, FP16 training and FP32
evaluation policy, Ranger/LR, batch 512, seed 101, one-million-attempt schedule,
50 validation checks, continuation and evaluation-completion rules remain
unchanged. No extra training or test-data access is part of this correction.
