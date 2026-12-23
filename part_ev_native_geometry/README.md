# Scoped native FP32 geometry qualification, version 1

This corrects the sparse/mixed and fresh reciprocal-v2 **SPORC numerical verifier**, with separately
authenticated coordinate witnesses. It changes no classifier, production
geometry, floor, training precision, optimizer, learning rate, input, exposure,
resource request or continuation policy. Native/Tigris proof defaults and the
axial and original reciprocal-v1 ports retain their prior policies. Existing snapshots and
failed reports remain immutable.

**2026-12-22 subsequent correction:** the retries exposed a separate direct
structural mass comparison failure in all four setups. After the
[read-only investigation](STRUCTURAL_MASS_REVIEW_20261222.md) matched every saved
pair, the user approved the [separate mass policy](../part_ev_native_mass/README.md)
for fresh SPORC structural proofs. This coordinate policy/hash is unchanged.
The old direct mass reference remains the default unless explicitly opted into
the new policy; the broader mass envelope remains an additional requirement.

## Qualification rule

Stage A derives a coordinate enclosure solely from the exact serialized FP32
four-vectors. Every padded pair occurrence is checked, including diagonals and
duplicates; there is no valid-only exception. Native signed-zero/axis angle
conventions are exact. Wrong quadrants, negative pt, changed pair identities,
missing witnesses and nonfinite values fail.

`scalar.py` rounds rational numbers to binary32 with exact rational neighbor/tie
comparisons. It does not rely on double rounding. Transverse momentum covers
the separately rounded squares/addition and either square-add FMA order, then
one representable step around the correctly rounded square root. Rapidity uses
the rounded native denominator/clamp, rounded numerator, a two-step division
allowance, rounded addition, a one-step logarithm allowance and rounded half
scaling. The division/log allowances propagate through the actual input's
conditioning; a relative tolerance on rapidity near zero is not used.

Square-root/log reference enclosures use Decimal90 directed input division and
adjacent bounds around its correctly rounded transcendental functions, following
the [Python Decimal specification](https://docs.python.org/3.10/library/decimal.html).
Azimuth
uses independent exact rational alternating-series bounds with remainder at
most `abs(argument)*2^-180`, rational argument reduction and Machin's pi identity.
The non-axis native angle allowance is three representable FP32 steps around
the correctly rounded reference enclosure. Binary32 sign-bit cache keys keep
negative zero distinct. Overflow, nonfinite arithmetic and a nonpositive
rapidity log-argument enclosure fail qualification; no original fixture is
removed. Gradual subnormal rounding is specified; FTZ gets no blanket exception.

The primitive allowances are fixed from the applicable CUDA accuracy discussion,
not fitted to the observed geometry failures: sqrt1/division2/log1/atan2 3.
They are measured in neighboring representable values, which can be stricter
than an absolute ULP allowance at a binade boundary. NVIDIA's
[standard-function table](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#standard-functions)
expressly calls its extensively tested accuracy bounds **not guaranteed**.
This is a versioned operational qualification policy, not a universal theorem
about CUDA libraries or proof of an unobserved instruction sequence. Enclosure
of permitted arithmetic is also not a proof that every enclosed result can
occur. Unsupported behavior fails rather than enlarging the policy.

Stage B independently replays the feature equations from the qualified rounded
coordinates and compares the untouched whole native features with the original
`atol=2e-6, rtol=2e-5`. The original eight-epsilon mass cancellation envelope and
its2e-6 log endpoint allowance remain separate. A self-consistent pair of forged
coordinates/features must still pass Stage A, so downstream agreement alone is
insufficient. Finite allowances do not reject arbitrarily small perturbations;
rejection tests explicitly use values outside the admitted envelope.

## Capture and admission

Native helper readbacks are collected separately with original `[B,4,pairs]`
arguments, without replacing/instrumenting the whole native function. They are
not claimed to be its instruction trace. The verifier authenticates the whole
output and input identities and requires agreement with their qualified replay.
Only the exact declared Weaver0.4.17 coordinate/pair helper sources are accepted.
The policy record includes those source fingerprints, the primitive allowances
and reference method, and is hashed into fresh sparse/mixed and reciprocal-v2 SPORC authority.

Fresh proofs bind witnesses to source/science hashes, job, rank, GPU, source
package, purpose, constituent inputs and pair order. Runtime versions are checked
against the independently running reader; outer campaign/scheduler checks still
establish the actual runtime/allocation. Coordinate metadata alone cannot prove
GPU execution. Missing witnesses in an old proof cannot use a legacy fallback.
Summary and the initially queued dispatcher each reconstruct the source proofs,
including both stages, before exactly-one-chain production dispatch. All other
admission, full-training-completion and evaluation-completion checks remain.

Each fresh benchmark also collects a **mandatory model-free geometry bank on
both actual A100 ranks**: all three gradient fixtures, sixteen forward fixtures
and eight controls from the standalone investigation. It retains native whole
features, rounded coordinates, exact vectors/masks and per-case identities in
one packet bounded at8MiB per rank, inside the unchanged existing proof/storage
allowances. Summary and dispatch require all27 cases, regenerate every input and
mask, and reconstruct both stages. Missing/reordered cases and resealed corrupt
packets block production. This adds no model, optimizer update or real-data
exposure. The advisory historical review below cannot substitute for this fresh
gate or independently authorize production.

The source/native proof APIs opt in explicitly; their default retains the old
CPU-reference comparison. Fresh sparse/mixed and reciprocal-v2 SPORC configurations opt in.
The proposal's numerical allowances are now implemented for testing under the
user's authorization. Qualification of the retained A100 coordinates remains
unmeasured locally; do not turn historical failed reports into green admission.

## Read the existing A100 diagnostic, without a new GPU job

After syncing the new sources, use the same existing SPORC interpreter:

```bash
cd /home/ryreu/atlas/Fresh_check
CUDA_VISIBLE_DEVICES="" /home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B \
  scripts/review_part_ev_native_geometry.py \
  --diagnostic "$PWD/diagnostics/shared_geometry_a100_20261221_v1" \
  --report "$PWD/diagnostics/shared_geometry_coordinate_review_20261222_v1.json"
```

The optional report must be fresh and outside the archived diagnostic. The
command authenticates the frozen original reader, source, hardware/job identity,
all54 case packets and both archived-rank inputs, and checks all retained native
FP32 warm-up/post-trace calls as well. It runs on CPU, builds no classifier,
opens no ROOT files, changes no original artifact and submits nothing. Its
`qualification_passed` and `authorizes_training=false` are distinct: even a
successful historical review is not a new benchmark or production admission.

## Actual local verification, 2026-12-22

| Check | Result | Seconds |
| --- | ---: | ---: |
| Broad primary CPU regression, including real two-rank Gloo and original diagnostic | 137 passed | 1134.35 |
| Source-evidence and geometry follow-up after legacy-route/integrity guards | 83 passed | 112.09 |
| Fresh mandatory-bank/controller follow-up, excluding already passed unchanged distributed bodies/full mathematics | 99 passed, 7 deselected | 187.40 |
| Final Python3.10/PyTorch2.10 CPU geometry, bank and legacy-route compatibility | 45 passed | 65.07 |
| Final primary source-gradient/structural, bank/RNG/order, dependency and legacy-route checks | 11 passed, 34 deselected | 42.76 |
| Additional strict structural-mass rejection regressions | 2 passed | 6.08 |
| Python3.10 final bank/RNG/order and strict structural-mass checks | 4 passed, 40 deselected | 11.51 |

Counts overlap. Across the listed invocations,184 distinct primary test cases
and47 distinct compatibility cases passed; these are not independent scientific
repetitions or GPU measurements. The primary environment is Python3.14/PyTorch2.12.1 CPU. Earlier
Python3.10 runs also passed40 checks in55.07s and the three new route/integrity
checks in4.44s before the final45-check compatibility run. Both environments
use Weaver0.4.17; no environment was changed.

The final scoped test entry points are:

```powershell
.venv/Scripts/python.exe -B -m pytest -q tests/test_part_ev_native_geometry.py tests/test_part_ev_native_geometry_routes.py tests/test_part_ev_native_geometry_mass.py
.tmp/regression-py310/Scripts/python.exe -B -m pytest -q tests/test_part_ev_native_geometry.py tests/test_part_ev_native_geometry_routes.py tests/test_part_ev_native_geometry_mass.py
```

Coverage includes all27 fixed cases for both sources; exact binary32 ties,
subnormals and signed-zero cache keys; independent rational angle/Decimal
references; the constructed reproduction of the supplied critical A100 pair;
coordinated coordinate/feature corruption, missing/changed witnesses, masks,
case order and resealed raw packets; all three full active-gradient fixtures per
candidate; all sixteen independent forward/classification references; and
structural proofs. Original native/Tigris defaults still reject the known
constructed counterexample under the old comparison. Model state, optimizer,
preprocessing and resource policies remain unchanged.

Structural mass regressions deliberately choose a perturbation that passes the
general cancellation envelope but fails the original direct structural mass
tolerance. The stricter check is still executed and rejects the resealed packet;
it was not replaced by the envelope during the coordinate correction.

Source isolation tests run reconstruction without checkout imports and reject
missing required new dependencies even with resealed manifests. Fake-controller
tests show summary/dispatch reconstruct independently of green summaries and do
not submit after a numerical failure. Legacy status routes to its old frozen
worker, while current admission requires the complete new source. Runtime
mutation of a primitive allowance cannot retain the declared policy hash.

The broad run additionally exercised genuine two-process normalization,
gradients, learning, seven ordinary/overflow restoration families per port,
production-engine/stream recovery and real private-worker retirement. The
read-only reader was tested on all54 authentic **CPU software-fixture** packets:
it retained deliberately injected archival failures, changed no archived byte,
and could not mislabel that collection as A100 qualification. This is not a
substitute for reading the user's actual A100 packets.

Two initial failures were corrected: a test asserted the wrong containment
direction for the finite rational pi enclosure; an existing request test still
expected mixed150minutes despite the previously approved240-minute policy.
Neither correction widened numerical allowances or changed a job request.
Python3.10 syntax and repository-normalized whitespace checks passed. An
overridden `core.autocrlf=false` whitespace invocation produced spurious reports
for existing CRLF files; normal repository and explicit new-file checks passed
without rewriting those unrelated lines.

The subsequent saved-A100 qualification is recorded below. **Pending:** a fresh
two-A100 benchmark's complete correctness/AMP, memory, restart,
loading/validation/I/O and measured-runtime admission. Local bank tests alone
do not prove CUDA primitive behavior. No historical failed benchmark has been
admitted; no job was submitted/cancelled, no RC environment/campaign was modified
and no independent test payload was opened.

## Actual saved-A100 qualification reported 2026-12-22

The user ran the CPU reader against the unchanged job22244687 diagnostic and
supplied its completed result: `qualification_passed=true`,
`authorizes_training=false`, `changes_existing_admission=false`, with identical
method inputs. The policy SHA256
`d57e1a3919a545f3ddc23c9fdd20a331ebbc9a0ebf30bddabe3894d2eb08e33d`
was independently checked against the current local policy and matches.

| Source method | Cases | Primary array comparisons | Native-history comparisons | Failures | Maximum feature tolerance ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sparse code | 27 | 65 | 567 | 0 | 0.056534882147770436 |
| Mixed orthogonal | 27 | 65 | 567 | 0 | 0.056534882147770436 |

These are54 correlated case entries,130 primary comparisons and1134 history
comparisons, not independent classification trials. A pass requires coordinate
qualification, original-tolerance feature replay and the mass envelope for every
array; the printed maximum is the feature ratio, not a coordinate-error maximum.
The retained hardware identity is NVIDIA A100-PCIE-40GB, capability8.0,
driver610.43.02, total memory42430300160bytes, environment verified.

Reported diagnostic source SHA256:
`8c170c7e1661d2c3c15b2bef1f7a9de56dd44aec288e1f93cd1aad521e6bf0d9`.
Reported reader source SHA256 at that run:
`58b9d6fb58950dd3dd2fac0048a494f07b4dd286ea3685d7587e7919246cc112`.
The latter also covers the README, so recording this result changes the current
reader source inventory while leaving its numerical policy and implementation
unchanged. Raw remote packets have not been copied into or reexecuted in this
checkout; this is the user's actual authenticated-reader result, with a locally
verified policy identity.

At that stage, the evidence supported moving to **fresh** sparse/mixed two-A100 benchmarks with
the corrected verifier and their mandatory bank on both ranks. It does not
retroactively admit the failed campaigns, establish full distributed production
feasibility or demonstrate classification gains. The previously authorized
benchmark requests remain sparse180minutes and mixed240minutes. Benchmark-only
mode and initially queued automatic-production dispatch remain explicit separate
submission choices; this diagnostic review submits neither.

The later observer/structural failures required the additional corrections.
The coordinate rule itself remains unchanged. Reciprocal-v2 now opts into the
same rule, without inheriting v1 diagnostics or changing eta, force/core proof
scales, training, resources or continuation. The separately approved finite-program
mass policy replaces only the structural direct CPU-mass reference for fresh
SPORC proofs; old/default proofs retain the original comparison.
