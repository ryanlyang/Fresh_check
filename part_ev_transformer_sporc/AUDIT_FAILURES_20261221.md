# Three SPORC benchmark retries: observed failures and scoped corrections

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
