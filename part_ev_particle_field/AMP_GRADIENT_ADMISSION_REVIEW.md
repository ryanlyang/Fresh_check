# Particle–field AMP gradient admission v2

> Historical v2 record. The subsequent user-approved
> [forward v3 revision](AMP_FORWARD_POLICY_REVIEW.md) supersedes this document's
> unchanged-forward/current-blocker statements **only for fresh v3 authorities**.
> Its per-tensor gradient criterion is retained unchanged; v3 gradient packets
> use a new raw schema to bind the forward policy as well. Existing v1/v2 rules
> and failed benchmark results are not migrated. Verification results below
> describe the original v2 work.

The user approved implementing/testing the recommended **gradient-only** revision
after the A100 diagnostic 22225591. This policy changes cross-precision numerical
verification; it does not change the architecture, model arithmetic, initial
parameter bytes, training/inference precision, optimizer, schedule, exposure,
continuation, selection or evaluation. Existing campaigns keep their own frozen
v1 code and rules. Fresh Tigris and SPORC preparation/benchmark authorities use
`part_ev_particle_field_v2` and `part_ev_particle_field_sporc_v2` respectively.

**The forward discrepancy remains blocking. Do not requeue a production pipeline
as though this revision resolved it.** No hardware qualification of v2 has been
performed here, and diagnostic completion does not authorize training.

## Evidence and precise scope

The original FP32 execution agreed with the independent FP64 oracle on both
existing fixtures under the stricter original FP32 bounds. Current AMP failed
65 cotangent and 15 CE gradient tensors at n=3, and 25/4 at n=7 under elementwise
comparison. All 227 tensors, both objectives and both references were present.
The largest descriptive normwise ratio was **0.6822191** for current AMP and
**0.5526859** for the temporary FP32-FFN intervention. This supports testing the
chosen normwise policy on these fixtures; it does not prove cancellation is the
sole error source or establish behavior on the training distribution.

For **each named parameter tensor separately**, for each fixture and objective,
require `L2(g_AMP - g_reference) <= 0.001 + 0.01 * L2(g_reference)`. References are
both actual production FP32 execution and the independent explicit FP64 oracle.
Objectives are the unchanged fixed logit cotangent and actual unweighted CE with
the existing synthetic targets `[0,9]`, at backward loss scale one. No global
gradient norm can hide a failing tensor; the absolute floor applies once per
tensor, not per coordinate. CPU FP64 subtraction and `math.fsum` of squared
elements reconstruct the norms. Nonfinite, missing or incorrectly shaped/dtyped
derivatives fail. Each objective's active-gradient union must cover all 227
parameters across the two fixed cases `(3,618)` and `(7,1770)`.

Original elementwise witnesses, failing element counts/indices and failing tensor
lists remain recorded as nonblocking diagnostics **only for these AMP gradient
comparisons**. All whole-model logit and CE-loss bounds remain unchanged.
Actual FP32-versus-independent-FP64 values/gradients retain their stricter
elementwise bounds, also reconstructed from raw arrays for both objectives.
Checkpoint/eager, input-gradient, DDP/serial, restart, CE-trajectory, health,
overflow, memory and timing checks retain their original policies. This is not a
generic replacement for the repository's numerical comparator.

## Raw evidence and controller timing

Preparation freezes the versioned profile and exact synthetic input hashes in the
campaign and scientific identity. Actual allocated GPU probes emit uncompressed
NPZ packets containing inputs, all three complete logit arrays, all three CE
losses, targets, and complete AMP/FP32/FP64 gradient banks for **both objectives**.
Bindings include campaign, source, scientific/environment identity, initial
parameter hash, observed GPU metadata, platform/rank/world and benchmark job ID.
No benchmark learned weights enter production.

Each case is capped at 128 MiB and each rank at 256 MiB. Actual full packets are
about 75 MiB per case. These fit **inside** the unchanged 2 GiB Tigris / 4 GiB
SPORC disposable-proof ceilings; no source, production or reserve allowance is
increased. Packets are exclusively and atomically published, hashed, bounded and
read without pickle. Missing/extra/duplicate/compressed members, malformed
arrays, changed inputs/targets/profile/reference identity and resealed summary
disagreements fail reconstruction.

The benchmark writes both cases and a diagnostic summary even when the unchanged
forward gate fails, then fails before learning/timing admission. CPU emulation
requires an explicit label and never represents allocated GPU evidence.
Summary and the already-queued dispatcher independently reopen the bound raw
arrays, recompute every required comparison and reject a forged green summary or
missing packet. Production loading rederives the same authority. Required source
closure includes the policy, collector, frozen-version router and this review.

Milestones remain: local queue-ready software; remote submission preflight;
actual benchmark plus independent summary/dispatch production admission; full
training completion before evaluation; complete evaluation before reporting.
The initial pipeline still includes dispatch and can submit exactly one candidate
production chain **only after every applicable admission requirement passes**.
The present forward failure prevents that admission.

## Forward investigation, with training precision unchanged

The A100's n=3 logit error is `0.0040503740` against `0.0032604539` allowed, ratio
**1.2422730**. For the affected synthetic jet, the mean logit offset is only
`-0.0001149274`, accounting for about **0.38%** of squared logit error. Removing
that common offset would leave a maximum error of `0.0041653015`; this is not
explained by a harmless common softmax shift. The maximum pairwise logit-gap
error is `0.0070471764`, and maximum probability difference is `0.0007591916`.
Argmax labels happened to agree on the four synthetic jets. Neither that fact nor
passing CE-loss comparison excuses the original forward failure.

The recorded internal ratios grow through the normalized residual blocks. The
first n=3 internal observation above the report's logit-scale heuristic is
`blocks.1.norm1`; block-output ratios grow from 0.1701 to 1.0108, and final
normalization is 2.2889. The n=7 block-output ratios grow from 0.1732 to 1.3810
and final normalization reaches 3.3682, yet its final logits pass at 0.4122.
These observations support distributed rounding/conditioning as a hypothesis;
they do not isolate a wrong operator or establish a unique causal source.
Internal ratios are localization heuristics, **not extra layer admission gates**.

Only the user's pasted A100 arrays/witnesses were available locally; original
report/source hashes were reported, not independently authenticated on SPORC in
this work. The new read-only analyzer can reproduce the decomposition from the
complete existing report without a GPU, modifying files or submitting jobs:

```bash
python3 scripts/analyze_part_ev_particle_field_forward.py \
  --report diagnostics/particle_field_precision_22224707_v1/report.json
```

No FP32-FFN or embedding scope is adopted. A same-math repair needs evidence of a
specific defect; changing a substantial training-precision scope requires an
explicitly reviewed contract exception. Changing/centering forward comparisons
to pass this observation is not authorized. Further forward resolution remains
open; this work implements the approved gradient revision and documents the
remaining blocker rather than declaring benchmark readiness.

## Verification

Local tests exercise actual full-model packet generation and CPU FP16 emulation,
raw reconstruction for both objectives/references, stricter reference/forward
rejections, malformed/resealed evidence, source closure, v1/v2 frozen routing and
read-only forward analysis. CPU fixtures and fake scheduler/source records are
not hardware qualification. No remote checks/jobs, environment changes,
campaign migrations or independent-test payload access are performed.

Local verification results in the existing Python 3.10 / Torch 2.10 CPU / Weaver
0.4.17 environment:

- Full particle-field regression: **325 passed, 2 skipped**, 562.52 seconds.
  Skips are actual allocated-GH200 evidence and unavailable local Gloo transport.
  Six upstream TorchScript / CPU pin-memory warnings were reported.
- Follow-up policy/analyzer coverage, including resealed green summaries,
  controller raw-root propagation and scientific identity binding: **38 passed**,
  43.87 seconds, two upstream warnings. This overlaps the full regression and
  includes four added cases; these counts are not additive.
- Updated precision-diagnostic labels and fresh-process frozen-source regression:
  **23 passed**, 25.94 seconds, two upstream warnings.

```powershell
$pfRegressionTests = rg --files tests -g 'test_part_ev_particle_field*.py'
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q $pfRegressionTests --basetemp=.tmp/pf-v2-full-regression
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q tests/test_part_ev_particle_field_amp_policy.py tests/test_part_ev_particle_field_forward_analysis.py --basetemp=.tmp/pf-v2-added-guards
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q tests/test_part_ev_particle_field_precision_diagnostic.py --basetemp=.tmp/pf-v2-diagnostic-label-regression
```

The protected model/field/normalization/geometry/precision/fixture implementations,
Ranger/recipe source and production runtime/engine/restart/continuation files have
no changes relative to the starting checkout. Unrelated relational-template work
was preserved. No commit/push or remote qualification was performed.
