# SPORC benchmark retries: observed failures and scoped corrections

Evidence is the user-supplied accounting, benchmark logs and read-only frozen
CPU replays. No live scheduler access, job submission, environment change or
independent test access occurred during this investigation. Old snapshots stay
immutable and their failed admission status is preserved.

| Retry | Observed stopping point | Status |
| --- | --- | --- |
| Sparse 22239878, `sparse_s101_v2`, 2:11:55 / 3h request | Both timing arms completed; final CPU reconstruction rejected physical geometry at N=128/seed4291 | Numerical admission remains blocked; no coding-module change is justified |
| Mixed 22239902, `mixed_s101_v2`, 2:14:37 / 2.5h request | Internal deadline/stop during control timing after its 3,000-attempt window; saved-packet replay also confirms the same N=128 geometry rejection as sparse | User-approved 4h budget implemented for fresh SPORC requests; geometry admission still blocked |
| Axial 22239869, `axial_s101_v2`, 3:24:30 / 6h request | Both timing arms completed; final independent precision-pool reconstruction compares a live OrderedDict against a serialized plain dict | Mapping-boundary correction implemented; actual fresh A100 admission remains pending |

All three summaries correctly refused admission. Completed producer stages and
timing windows do not establish that independent reconstruction passed. None is
a classification result or a completed production training.

## Implemented correction: axial mapping boundary

`part_ev_measurement_axial/evidence.py::validate_active` compared
`float_model.state_dict()` directly with `shared['state']`. The former is an
OrderedDict; the existing numerical `weights()` serializer emits a plain dict.
The native comparator intentionally rejects different types before traversing
keys, explaining the root-level `State type changed: state` failure.

Canonicalize only the live model-state mapping with `dict(...)` at that boundary.
All state keys, tensor shapes, dtypes and bytes remain exact. The comparator's
general type checks, all floating-point tolerances, source/model initialization
and serialized witnesses are unchanged. Full three-role reconstruction tests
cover all three gradient fixtures, parameter and input derivatives, active
units and all sixteen real CPU-half forward cases. Resealed wrong/missing
weights must still reject. This does not rewrite the failed campaign.

## Implemented correction: reconstruct independent proofs before long timing

The shared controller now exposes the existing independent-proof loop as
`validate_independent`. The queued benchmark invokes that same CPU reconstruction
immediately after collecting the independent rank proofs, before the expensive
distributed continuation and timing work. Final benchmark admission invokes it
again through `validate_checks`; summary and dispatch still reconstruct the
complete evidence independently. No CHECKS entry or requirement was removed.

Errors retain method/rank/math/precision-pool/execution/failure breadcrumbs and
their original traceback causes. Sparse physical-geometry errors also name the
N/seed, physical feature, jet/pair indices, actual/reference values and original
tolerance ratio. The exact original geometry comparison and mass envelope remain
required. An early pass never authorizes production. An early rejection publishes
incomplete benchmark/progress evidence without running the timing arms.

## Sparse: established arithmetic discrepancy, unresolved verification policy

The read-only replay reaches native `validate_geometry` during independent
precision reconstruction. At N=128/seed4291, jet1, constituent pair (87,49):

| Feature | Saved A100 FP32 | CPU native/independent FP32 |
| --- | ---: | ---: |
| log kt | -0.002665791427716613 | -0.002661667764186859 |

The difference is approximately 4.12366e-6; the unchanged bound
`2e-6 + 2e-5*abs(reference)` is approximately 2.05323e-6, giving ratio
2.0083754820863184. The largest absolute discrepancy across the first three
features is 1.05143e-4 at another element. N=3/618 and N=7/1770 satisfy the
existing CPU-FP32 comparison. CPU native and independent FP32 results agree.

Replacing the reference by native CPU FP64 would not resolve qualification:
at N=128 the maximum log-kt and log-delta ratios are 2.616358 and 1.620789.
The logarithmic/angular features can amplify coordinate-rounding differences,
but these summaries do not identify a particular CUDA instruction or prove
every discrepancy acceptable. A model, epsilon, feature, precision or generic
tolerance change is not warranted by this evidence.

The current gate is retained and a regression test reproduces the reported
failed log-kt element from the exact public synthetic fixture. A possible
next investigation is a separately reviewed, component-wise FP32 arithmetic
roundoff model, with independent coordinate/intermediate witnesses and corrupt
feature rejection. This is **not implemented or adopted as admission policy**.
Its derivation, bounds and source/hardware binding need concrete review before
replacing any existing comparison. The existing mass cancellation envelope
does not automatically authorize a new angular-feature exception.

Mixed uses bit-identical synthetic four-vectors, native CPU geometry and
independent CPU geometry in these three gradient fixtures. The subsequent
user-supplied read-only replay of its saved rank0 A100 packets confirms:

| Mixed fixture | Largest first-three-feature ratio | Existing comparison |
| --- | ---: | --- |
| N=3, seed618 | 0.004663124768487513 | Pass |
| N=7, seed1770 | 0.007373861472101777 | Pass |
| N=128, seed4291 | 2.0083754820863184 | **Fail** |

Thus mixed has an additional numerical blocker beyond its observed deadline.
The four-hour correction is necessary for its fixed work budget, but is not
permission to requeue a benchmark with a known failing geometry comparison.
No full sparse or mixed retry is recommended until the scoped geometry
verification question is resolved. Their old failed evidence cannot authorize
production, even if the runtime request would now fit.

## Mixed: explicitly approved benchmark-budget correction

The user explicitly approved only this SPORC mixed benchmark request change on
2026-12-21, after reviewing the concrete proposal:

| Setting | Previous | Approved fresh request |
| --- | ---: | ---: |
| Benchmark walltime | 150 min (2.5h) | 240 min (4h) |
| Internal work deadline | 8,100 s | 13,500 s |
| Shutdown reserve | 900 s | 900 s |

The applied edit is the mixed entry in
`part_ev_transformer_sporc/configuration.py`'s benchmark-minute table.
The worker deadline is already derived from that entry and the same reserve.
Both 4,200-attempt timing arms, all correctness/restart/capacity/audit checks,
two A100s, CPU/host requests, scientific schedule and production-walltime
projection stay unchanged. Native/Tigris timing defaults stay unchanged.
No old launch/policy/source is patched, and live scheduler feasibility remains
mandatory for any fresh request.

The candidate arm finished at 5,670s. Three control windows took 526.08,
682.55 and 526.69s; control still needed 1,200 attempts plus stress, validation,
I/O, metrics and final reconstruction when the internal budget expired.
Four hours allows headroom for that measured remaining work, new early
reconstruction and filesystem/runtime variation; it is not a measured guarantee.

The locked contract explicitly says
"Additional control trainings, migrations and queue changes need their own
authorization." The user's reply was "Approve 4 hours for the next mixed SPORC
benchmark." This authorizes the future resource setting, not job submission,
extra training or a sparse geometry-gate change. No job was submitted and no
existing launch or campaign changed.

## Actual local verification and remaining limits

Across the final invocations, **27 distinct local checks passed**. The real
axial three-role controller reconstructed all three gradient cases, independent
parameter/input derivatives and all sixteen forward cases. Two additional
resealed-packet cases still rejected changed and missing fresh weights.

| Invocation | Result |
| --- | --- |
| Initial five audit regressions, including the complete axial pool and corrupted-state cases | 5 passed, 503.20s |
| Final focused audit/geometry/resource, frozen-closure, dispatcher and missing-admission checks | 24 passed, 48 deselected, 46.81s |
| Earlier focused/closure run before approved budget change | 18 passed, 38 deselected, 89.50s |
| Closure repeated after adding this frozen report | 4 passed, 43 deselected, 57.62s |
| Six focused checks in the existing Python3.10/PyTorch2.10 CPU environment | 6 passed, 3 deselected, 10.48s |

The rows overlap; they are not 57 distinct tests. The complete CPU three-role
pool is explicitly an emulation, not actual A100 admission. The old reported
sparse geometry failure remains a failed regression under the original bound;
CPU-native geometry and the original mass cancellation envelope still pass,
and deliberately corrupted mass rejects. Early independent-audit failure is
tested to publish incomplete evidence before any timing arm.

Read-only local plans returned benchmark requests axial360, sparse180,
mixed240, reciprocal135 minutes, with no automatic production or output
creation. All retained the same batch512/1M attempts/50-check recipe. Changed
Python syntax and whitespace checks passed. No model, optimizer, stream,
transaction or production engine changed, so the historical long seven-tail
continuation test was not repeated for these observer/audit corrections.

Actual fresh A100 correctness, full-capacity memory, complete restart,
end-to-end runtime and live resource feasibility remain admission requirements.
No completed independent audit or classification gain is claimed from the
supplied timing windows. No jobs were submitted/cancelled, environments changed,
existing campaigns edited or independent test data opened.

## Four subsequent retries: evidence supplied2026-12-22

| Setup / benchmark | Actual stopping point | Scoped correction |
| --- | --- | --- |
| Axial22244525 / `axial_s101_v3` | Early independent structural audit; direct log-mass comparison ratio2.0532660854469245 | Separately approved finite-program mass reference for exact packed pairs |
| Reciprocal-v2 22245099 / `reciprocal_v2_s101_v1` | Early precision-pool geometry audit, legacy angular-feature ratio2.0083754820863184 | Fresh-v2 explicit opt-in to the already qualified coordinate policy; retain all force/core policies |
| Sparse22245605 / `sparse_s101_geometry_v1` | Early source execution audit: backward/recompute precision unobserved | Actual-autograd-node phase attribution in its source observer; unchanged required observations |
| Mixed22245614 / `mixed_s101_geometry_v1` | Same source execution audit error | Same observer correction, including required Cayley recomputation scope |

None reached a timing arm. All four summaries correctly remained incomplete and
unauthorized. `finished_checks=[independent]` means proof collection, not a passed
independent audit. Repeated rank0 error strings came from both validators reading
rank0; the later saved-proof replay, rather than that repetition, establishes the
per-rank observations below. Old snapshots and reports remain failed and immutable.

### Backward precision observer

The saved sparse proofs show1598 functional forward observations, zero backward
observations and51 module observations on **each rank**; mixed shows1782/0/63.
CUDA autograd workers can start with a fresh Python context. The source observer
used only a ContextVar, unlike the already corrected shared and axial observers.
It now uses the active autograd node to identify real backward/recomputation
work, retaining the context fallback. It does not relabel all forward work or
remove the backward gate. Deleting backward records or the actual candidate
recomputation scope still rejects. Independent dispatcher probes verify genuine
autograd nodes with a default-forward ContextVar. Logits, every293 parameter
gradient, buffers and RNG compare bit-exactly with ordinary-context execution
for native and active nonzero clones, in both local Python environments.

### Coordinate reference and reciprocal-v2

Fresh reciprocal-v2 now uses the existing coordinate policy, same numerical
allowances/hash and mandatory27-case geometry bank on both ranks. Its fixture
vectors/masks are bit-identical to the previously qualified dense sources.
Gradient/forward/structural witnesses and independent consumers are mandatory;
source APIs still default to the old comparison. Original v1, eta=.0625, all80
adopted core cases, fixed proof scales, native model and training are unchanged.
Missing/corrupt witnesses, unqualified coordinates and source/job/rank changes
still reject. Old v2 evidence cannot acquire the new authority retroactively.

### Separately reviewed mass arithmetic

The subsequent saved replay found the singleton direct CPU-mass failure in both
ranks of **all four** setups; axial also fails wrapped/permuted/poisoned/extreme
cases. Every existing mass cancellation envelope passes. A wider generic
tolerance was not granted. The standalone exact-FP32 reader then matched all
77,074 pair occurrences across50 case entries, with486 failures of the old direct
CPU reference and zero unmatched finite-program outputs. These are correlated
numerical observations, not independent scientific trials. Native `to_m2` and
`pairwise_lv_fts` fingerprints and all four archived manifest identities are in
the [full record](../part_ev_native_geometry/STRUCTURAL_MASS_REVIEW_20261222.md).

After reviewing that concrete rule, the user explicitly approved its adoption.
The [separate immutable mass policy](../part_ev_native_mass/README.md) enumerates
correctly rounded materialized squares and all six three-term sum orders,
retains the fixed one-step log enclosure, and requires the original eight-epsilon
envelope as an additional check. Acceptance is a union of discrete enclosures,
not a continuous min/max interval. Only the misleading structural direct
CPU-mass comparison changes in fresh SPORC snapshots. All first-three-feature,
coordinate, classifier/gradient, mask, health, memory, restart and runtime gates
remain. Dense populations retain padding/diagonals; axial retains exact native
valid-only packing. Poisoned invalid padding never becomes a constituent.

Fresh structural witnesses bind the immutable policy, both native functions,
runtime/execution, source/job/rank/purpose, full input/mask, untouched geometry
and exact pair order. Both independent rank proofs must pass. Summary and the
initially queued dispatcher each reconstruct them before any production. Missing
policy/dependencies, resealed wrong mass or pair data, unsupported arithmetic,
unknown submissions and incomplete benchmarks still block. Old status routes
to its own frozen source; fresh admission requires the complete new closure.

### Verification before mass adoption and final limits

The completed pre-adoption runs passed75 primary proof/geometry/route/v2 tests
in573.63s (including genuine two-process CPU gradients, repeated restart tails
and production-engine recovery) and68 source-evidence/closure/failure tests
in301.36s. New phase/mass-reader tests passed13 in28.99s. Existing Python3.10/
PyTorch2.10 compatibility runs passed13 in47.25s and16 in19.01s. These invocation
counts have different scopes; they are not A100 qualification of the new code.
The earlier local Python3.10 Gloo transport limitation is unchanged and was not
waived or retested as a pass. Real two-process checks passed in the primary env.

The first new mass test run had26 passes and three assertion failures: missing
shared binding was already correctly rejected by the earlier coordinate gate,
but the test expected the later mass-gate wording. The assertion was corrected
to accept either precise rejection; no production rule or numerical bound was
changed to resolve it. Final post-adoption results are recorded below when complete.

Benchmark requests stay axial360, sparse180, mixed240 and reciprocal-v2 135minutes.
Production still requests the complete benchmark-derived runtime,1.30 margin
and shutdown reserve, checked against live limits. There is no new allocation
cap, automatic splitting, changed recipe or extra control training. Actual fresh
two-A100 numerical/AMP, capacity memory, full restart, loader/validation/I/O and
measured-runtime admission remain pending. No remote job or environment was
changed, no existing campaign was edited and no independent test data was opened.

### Completed post-adoption verification

| Actual invocation | Result |
| --- | --- |
| Primary mass/observer/reader/geometry/route/v2 regression suite, excluding the three already passed long continuation cases | 120 passed,3 deselected;686.17s |
| Existing Python3.10/PyTorch2.10 CPU environment: full new mass suite, source observers, read-only reader and legacy-mass preservation | 51 passed;168.57s |

There are35 new mass tests within those overlapping runs. All four complete
native structural collectors/consumers pass. Their classifier outputs and caller
RNG compare exactly with the old collection before policy application. Numerical
qualification retains the extra envelope; interpolated/incorrect mass, missing
or altered metadata, changed input/mask/pair identity and unsupported arithmetic
reject. Frozen imports stay inside the snapshot. Both rank consumers receive the
new policy; summary and dispatch independently reject raw mass failures despite
a saved green summary, and no submission is attempted. Legacy default and original
reciprocal-v1 behavior stay intact.

The approved policy SHA256 is
`fcac96d0c8b01505a54d9088e68a415c533cb38f7f6e3e932d11649a82daf18b`.
Four read-only plan previews confirm unchanged benchmark requests and zero
automatic production/trainings/output creation. Python3.10 syntax and normalized
whitespace checks pass. Fresh command examples use independent `mass_v1` outputs
in each setup README. Benchmark-only mode still queues no production; explicitly
chosen pipeline mode still queues dispatch initially and authenticates every
required gate before automatically submitting exactly one candidate chain.

The3 deselections avoid repeating earlier genuine two-process gradient/restart,
production-engine and twelve-success serial-tail checks after a postprocessing-only
policy change. Their prior75-test run passed. This does not waive actual fresh
two-A100 restart/health/runtime requirements. The complete architecture, training
recipe, optimizer/schedule, exposure, resources, retention/continuation and final
evaluation rules remain unchanged. No jobs were submitted or environments changed.
