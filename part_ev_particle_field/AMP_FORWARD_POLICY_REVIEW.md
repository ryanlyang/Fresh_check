# Particle-field AMP forward admission v3

**Status: user approved implementation/testing on 2026-12-13; implemented locally,
actual A100/GH200 qualification pending.** Fresh authorities use
`part_ev_particle_field_v3` / `part_ev_particle_field_sporc_v3`. This is an explicit
numerical-verification revision following diagnostic findings, not evidence that
the original elementwise gate passed. Existing v1/v2 campaigns retain their rules
and failed results. Architecture, training arithmetic and the matched scientific
comparison recipe remain unchanged. No job or production admission is authorized
by this document or the local tests.

## Evidence and limits

User-supplied A100 diagnostics show strict FP32 agreement with the independent
FP64 oracle on the original tiny cases. All 227 parameter gradients for both
objectives/references satisfy the separately approved normwise gradient policy
on those cases. This has not qualified full training, restart or production cost.

The expanded native AMP forward diagnostic exceeds the original elementwise
logit bound in **5/16** fixed synthetic cases. The rounded-operand, FP64-linear-
accumulation replay exceeds it in **6/16**. Its n=3/input-seed-618 case also exceeds
the candidate per-jet norm criterion below, at **1.3450522**. Thus the proposed
criterion is not a universal guarantee for all FP16 execution variants, and more
accurate local accumulation does not necessarily reduce end-to-end error against
unrounded FP32 execution. These observations do not establish an isolated defect
or prove all backend differences benign.

Paired job **22226702** then compared the FP16 reduced-precision reduction switch
on/off in one A100 allocation. All reported numerical summaries match across the
two settings, with 5/16 elementwise failures in both arms. There is no demonstrated
benefit from changing the switch on these cases. Keep the original setting.

For the actual native execution, the candidate norm measure is below one on all
32 synthetic jets, with maximum **0.8343895**; it is also below one against the
independent FP64 outputs available for the two original cases. These are
**development observations used during policy design**, not prospective validation
of this proposal. None of these results measures classification accuracy or QCD
rejection, and no independent-test data was used.

## Precisely approved change

For each jet's complete ten-class raw logit vector separately, require:

`L2(logits_AMP - logits_reference) <= 0.002 + 0.002 * L2(logits_reference)`

Apply it to native AMP versus actual FP32 execution and, on the existing required
tiny oracle cases, native AMP versus the independent FP64 model. No centering,
rescaling, class dropping, softmax substitution, averaging over jets or selection
among backend settings is allowed. The absolute floor applies once per jet's
ten-vector. Every jet must pass. The constants are the existing 0.002/0.002;
their reuse alone does not make the two acceptance measures equivalent.

An output-vector norm measures the aggregate perturbation and bounds each
coordinate and pairwise logit-gap perturbation. It does not guarantee unchanged
rankings, decisions or final performance. Unlike an elementwise measure, it
cannot grant a separate absolute-error allowance to every coordinate. It also
does not make all old failures acceptable:

- Reference zero, ten errors of 0.001: original elementwise test passes, proposed
  vector test fails (`sqrt(10)*0.001 > 0.002`).
- Reference ten ones, one error of 0.005: original test fails (limit 0.004), vector
  test passes (limit approximately 0.008325).
- A bad jet cannot be hidden by another jet with a very large reference norm,
  because the criterion is computed and enforced per jet.

This is a different acceptance measure, not a claim that the old gate passed or
that verification is unchanged. Original elementwise witnesses and failures must
remain visible. The rounded-linear replay is a diagnostic counterfactual and is
not silently substituted for the actual execution/reference or declared admitted.

## Checks that retain their existing meaning

Keep the stricter FP32-versus-independent-FP64 **elementwise** value/gradient
bounds; existing CE-loss comparisons; approved per-parameter AMP gradient v2;
checkpoint/eager and input-gradient checks; DDP/serial parity; learning, scaler,
health and overflow checks; exact restoration and bounded continuation; memory,
runtime, storage and source closure; completion and evaluation gates.

Keep native FP16 autocast and the original backend switch, FP32 master parameters,
declared sensitive reductions and FP32 evaluation. Preserve seed 101, Ranger/LR,
global batch 512, 1,000,000 attempted updates, 50 committed validation checks,
CE-only training and selected-checkpoint rules. No new optimization exposure,
control training, environment change or test-based selection is proposed.

## Prospective qualification required before admission

The definition, constants and fresh synthetic-input seeds **2409 and 4291**
were frozen before obtaining their outputs.
Retain the eight predeclared lengths 1,2,3,7,17,65,97,128 with two jets per case;
the **model initialization remains 101**. These seeds extend the numerical
fixture population, not the training-seed budget. They were not evaluated during
policy design. They are numerical fixtures, not an independent JetClass test
population.

Require the approved native-AMP criterion on every fresh jet. Use actual FP32
references for all lengths and the existing independent FP64 forward oracle for
the fresh small lengths 1,2,3,7; preserve its stricter FP32 checks. No extra
derivative banks or training objectives are required for these forward fixtures.
If this frozen qualification fails, retain the failure and keep production
blocked; do not raise constants or choose another metric/backend to make it pass.

Store complete bound raw outputs/inputs and reconstruct norms independently in
summary and dispatch, with the new policy/version/source identity authenticated.
Fresh-fixture qualification must be a substantive benchmark admission gate, not
a manually accepted green diagnostic. This preserves the initial queued dispatch
and automatic submission of exactly one production chain **only after all
applicable gates pass**. Existing campaign versions retain their original rules
and failed results. A100 evidence cannot waive actual GH200 qualification.

Approval to implement/test does not itself authorize a job or declare production
readiness. Adoption must disclose that the numerical verification policy was
revised after diagnostic findings, while the matched training/data/evaluation
recipe stayed fixed.

## Implemented evidence and local verification

`forward_policy.py` reconstructs each jet's complete norm from raw arrays using
CPU FP64 subtraction and `math.fsum`; no stored ratio or green flag is authority.
`forward_verification.py` executes all sixteen forward-only cases without an
optimizer/backward pass, records native precision and unchanged backend setting,
and retains all packets plus the summary even on a numerical failure. Small
cases also store independent FP64 logits/CE losses. Inputs, roles, dtypes, targets,
case population, source/environment/GPU/job and seed-101 parameter identity are
bound and authenticated. Each packet is capped at 128 KiB, each rank at 4 MiB,
inside the unchanged benchmark storage ceiling. Full gradient packets keep v2
norm mathematics but use raw schema v3 to bind the forward policy. Original AMP
logit elementwise failures remain visible in both proof families.

Preparation, benchmark collectors, summary and dispatch require the fresh proof
on Tigris and on each SPORC rank. Dispatch remains initially queued and submits
exactly one candidate production chain only after all applicable admission gates
pass. Remote preflight, full training completion before evaluation and complete
evaluation before completed reporting remain required.

The first frozen fresh CPU emulation passed all 16 cases (32 jets, 16 with
independent FP64 oracle outputs), with maximum forward tolerance ratio **0.9144384** and three
cases retaining legacy elementwise failures. Its raw packets totalled 274,566
bytes. This is local numerical/software evidence under Torch 2.10 CPU, not
qualification of the unchanged SPORC Torch 2.5.1+cu118 environment or GH200, and
not classification evidence. Fresh GPU failure must remain blocking without
retuning. No existing campaign, environment, job or independent-test data was
changed/accessed.

Focused regression: **61 passed**. It covers different old/new norm acceptance,
per-jet isolation, complete actual fresh CPU forwards and raw reconstruction,
unchanged CE/strict-reference failures, malformed/resealed proofs, missing/forged
gates, both pipeline validators, source closure, full gradient banks and frozen
v1/v2/v3 recovery routing. A separately added failure-retention test also passed:
it deliberately corrupts one complete raw native output, keeps CE internally
consistent, retains all sixteen packets and the failed summary, and confirms
independent reconstruction blocks production.

Complete particle-field regression: **396 passed, 2 skipped**, six upstream
warnings, in 651.17 seconds. The skips retain the actual GH200 and unavailable
local Gloo transport boundaries. This covers the Tigris/SPORC model/math,
gradients/precision, checkpoint/transaction/continuation, scheduler/source closure,
completion/evaluation gating and diagnostic regressions. The subsequently added
failure-retention test passed separately (**1 passed**, 12.68 seconds). No check
apart from the explicitly approved AMP-logit acceptance measure was changed
or weakened to obtain these results.

Commands used with the existing local CPU environment (no environment changes):

```powershell
$pfForwardV3Tests = @(rg --files tests -g 'test_part_ev_particle_field*.py')
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q @pfForwardV3Tests --basetemp=.tmp/pf-forward-v3-full
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q tests/test_part_ev_particle_field_forward_policy.py::test_numerical_failure_retains_complete_raw_population_and_blocks_admission --basetemp=.tmp/pf-forward-v3-failure-retention
```

**Remaining admission:** actual remote submission preflight, fresh preparation
and the allocated A100/GH200 benchmark, including the prospective forward gate
and every existing correctness/health/memory/restart/runtime requirement. These
remain pending and block automatic production until authenticated independently
by summary and dispatch. This local work submitted/cancelled no jobs.


