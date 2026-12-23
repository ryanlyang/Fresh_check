# A100 qualification findings and next steps

Evidence: user-supplied summaries from completed `mixed_amp_diagnostic` and
`reciprocal_amp_diagnostic` jobs on 2026-12-21, using
`diagnostics/transformer_sporc_precision_20261220_v1`. Both reports identified
`actual_rank_local_A100`. These were synthetic diagnostics on one GPU, not full
two-GPU benchmark admissions, production trainings or classification results.
The later force-decomposition result below is from user-supplied output of
completed A100 job 22239905, `reciprocal_force_diagnostic`.

## What the supplied results establish

| Observation | Mixed | Reciprocal |
| --- | --- | --- |
| Candidate FP32 versus FP64 gradients, all three fixed cases | All pass | All pass |
| Candidate unscaled FP16 versus both references | N=128/seed4291:17 failed units, worst ratio4.770675 of allowed error; N=3/7 pass | All pass |
| Candidate fixed scale256, unscaled gradients | All pass | All pass |
| Native control, unscaled FP16 | N=128:14 failed units; N=3/7 pass | N=128:21 failed units; N=3/7 pass |
| Native control, fixed scale256 | All pass | All pass |
| Logits in the printed gradient fixtures | All pass | All pass |
| Original candidate forward bank | Zero failed comparisons | Follow-up confirms 28 failed force comparisons, zero failed logits/CE; worst force ratio 1.846361 |

The two controls use their respective source-defined nonzero State diagnostic
clones, with different private initialization procedures. Their failure counts
are not a comparison of architectural stability. These probes do not use trained
checkpoints and say nothing about classification gains or a failed scientific idea.

Mixed's failure is sensitive to backward scaling and occurs in the native control
too. That supports correcting the qualification probe's dynamic range rather
than changing the Cayley heads or widening numerical tolerances. It does not
prove a unique low-level cause from the summaries alone. Reciprocal's gradient
comparisons already pass; backward scaling cannot fix its forward-force errors.
The printed gradient-fixture logits alone did not establish the separate forward
bank's status. The completed force-decomposition diagnostic now confirms that
its failures are confined to force comparisons; all original logits/CE checks pass.

## Implemented mixed qualification correction

Only mixed's **SPORC** `AMP_GRADIENT_POLICY` changes prospectively to
`mixed_cayley_A100_scaled_probe_v2`, with fixed `fp16_probe_loss_scale=256`.
The same objective, inputs, cases, nonzero clones, FP32/FP64 references, named/head/
QKV/scalar units and limits remain. Multiply the disposable scalar objective
before backward and divide every FP32 master gradient by256 afterward. There is
no adaptive probe scaler, optimizer, retry or candidate selection among scales.
Every scaled gradient and the exact integer scale are retained in the original
48-MiB packet slot. Admission demands complete finite FP32 inventories, the
configured scale and exact equality of saved unscaled gradients to scaled/256;
it then independently reconstructs all original mathematical/numerical checks.

This is an explicit **qualification-policy correction**, not a claim the original
unscaled case passed. The port's science hash, prepared fixture policy and frozen
source bind the revised policy. Old campaigns stay immutable and failed. Native
verification/evidence accept an explicit scale argument, defaulting to1; original
Tigris policy/configuration and its behavior remain. Neither mixed's production
forward precision nor training GradScaler, Ranger/LR, initialization, architecture,
batch512, 1M attempts, 50 checks, evaluation or storage bounds change. Only a fresh
complete two-A100 benchmark can authorize production.

After committing/synchronizing the reviewed files, rebenchmark mixed with:

```bash
cd /home/ryreu/atlas/Fresh_check
bash sbatch/submit_part_ev_mixed_orthogonal_sporc.sh \
  --mode benchmark --reviewed \
  --output "$PWD/checkpoints/part_ev_mixed_orthogonal_sporc/mixed_s101_v2"
```

This requests the unchanged 150-minute benchmark and queues prepare/benchmark/
summary only. It does not dispatch production. Select a new output if this name
has already been used. Do not patch the old v1 snapshot or adopt its partial proofs.

## Shared evidence-pool binding correction

The independent verifier already computed FP32, FP64 and FP16 in one immutable
pool. Its `active_fp32` metadata was a copy of `active_amp` with `amp=false`.
Sending that copy to the native two-role validator was inconsistent: the raw
operator samples still contain three roles, so their strict inventory check
would reject the otherwise complete pool. The first failed benchmarks never
reached this admission path.

The controller now requires `active_amp.amp is True` and exact equality of the
FP32 metadata to that specific AMP pool with only `amp` changed. It then runs
the full native three-role validator once. That validator independently rebuilds
the scalar/finite-program FP64 gradients, compares FP32 against FP64, compares
FP16 against both, checks every active unit and raw operator sample, reconstructs
reported errors and validates the complete FP32/FP64/FP16 forward bank. No
comparison or gate is removed; an invalid duplicate invocation is replaced by
exact pool binding. Summary and dispatch each still perform their own complete
audit. Mutated cases/forward refs/units/flags in either projection reject admission.

## Reciprocal remains blocked

The worst supplied errors occur at N=3, in later macroblocks and steps. CPU half
emulation of the same source reproduces the phenomenon: for seed2409 the worst
force ratio was1.815200; for seed4291 it was1.483757. These CPU numbers are not
A100 qualification results. No architecture, scalar, normalization epsilon,
precision, tolerance or schedule was changed in production.

Local investigation split the observed force error exactly:

```text
AMP force - full-trajectory FP64 force
  = (AMP force - FP64 force at the AMP operands)
  + (FP64 force at the AMP operands - full-trajectory FP64 force).
```

The first term measures local arithmetic disagreement at the same operands;
the second includes state/anchor/bias differences already entering that step.
They can cancel; their norms are not independent causal percentages. In the
local N=3 examples, the second term dominated later-step errors. Disposable CPU
counterfactuals promoting only the four new learned contractions to FP32 still
failed the original full-trajectory gate. None of those counterfactuals were
installed as model code or promoted to a candidate policy.

The [force decomposition diagnostic](../scripts/diagnose_part_ev_reciprocal_force_precision.py)
authenticates the original reciprocal campaign and installed environment, imports
its unchanged frozen model, and records all sixteen original forward fixtures.
It retains original force/logit/CE comparisons, complete macro operands/parameters,
same-input FP32/FP64 force oracles, native AMP/FP64 replays, raw force components,
RMS minima and additive residual/inner products. Output is separate and bounded
at2GiB. It performs no optimizer steps, data loading, pipeline dispatch or gate
override. Same-input accuracy cannot substitute for the failed full-trajectory gate.

The completed diagnostic used the following command. To reproduce it, synchronize
the scripts and use a fresh directory. The helper is copied too,
so execution does not depend on a subsequently edited checkout. Use a fresh
directory; originals and the earlier diagnostic are preserved.

```bash
cd /home/ryreu/atlas/Fresh_check
D="$PWD/diagnostics/reciprocal_force_precision_20261221_v1"
if mkdir "$D"; then
  cp scripts/diagnose_part_ev_reciprocal_force_precision.py "$D/diagnose.py"
  cp scripts/diagnose_part_ev_transformer_sporc_precision.py "$D/diagnose_part_ev_transformer_sporc_precision.py"
  PY=/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python
  sbatch --parsable --job-name=reciprocal_force_diagnostic \
    --partition=tier3 --account=reu-aisocial --nodes=1 --ntasks=1 \
    --cpus-per-task=4 --mem=16G --gres=gpu:a100:1 --time=00:45:00 \
    --no-requeue --output="$D/%x_%j.out" --error="$D/%x_%j.err" \
    --wrap="PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 '$PY' -B '$D/diagnose.py' --campaign '$PWD/checkpoints/part_ev_reciprocal_refinement_sporc/reciprocal_s101_v1' --output '$D/result'"
fi
```

The resulting `report.json` and stdout show total/local/propagated errors and
original failures by kind. Collection completion never authorizes training.
If the unchanged numerical contract ultimately requires a different precision
scope, force schedule or normalization, that is a material departure to flag
and review explicitly before implementation. The scientific design is not
silently altered to turn this gate green.

## Completed A100 force decomposition

Job 22239905 completed in 38 seconds. All 16 fixtures were collected and the
reported original failures were:

| Fixture | Failed AMP-versus-FP64 jet/step force checks | Failed original force comparisons | Worst full-path error / allowed error |
| --- | ---: | ---: | ---: |
| N=2, seed2409 | 2 | 4 | 1.235879 |
| N=3, seed2409 | 5 | 10 | 1.846361 |
| N=2, seed4291 | 2 | 4 | 1.259130 |
| N=3, seed4291 | 4 | 8 | 1.507746 |
| N=7, seed4291 | 1 | 2 | 1.015578 |
| All other 11 fixtures | 0 | 0 | Below 1 |

Across the complete bank: 14 failed AMP-versus-FP64 jet/step comparisons and 28
failed original force comparisons, **zero failed logits or CE**, zero same-input
local force failures, zero same-input FP32/FP64 failures, zero replay failures,
and zero reported additive identity residual. The largest local component divided
by the original full-reference allowance was 0.344479. At the worst full-path case,
the total ratio was 1.846361 and the propagated component's maximum ratio 1.784629.
These component maxima are not additive causal percentages.

The tested analytic force is accurate at the same supplied operands; the dominant
discrepancy is already present in the operands entering later refinement steps.
That includes inherited prefix rounding and earlier refinement errors, propagated
through the nonlinear update. This does not identify one prefix layer as the sole
cause, establish a global instability theorem, or demonstrate a classification
loss. It also does **not** satisfy the required full-trajectory force gate. The
original candidate remains blocked; no threshold, fixture or requirement is waived.

## Approved stability revision: v2 diagnostic preparation

The scientific plan explicitly says
`Initialize eta=.25 (t=0) and kappa=.25 (q=log(4/15))`
in [section 4](../part_ev_state_compare/RECIPROCAL_ENERGY_REFINEMENT_PLAN.md).
A different initialization is therefore a declared scientific design revision,
not an implementation correction to install silently.

To make that decision concrete, a disposable CPU study evaluated the original
16 forward fixtures at five predeclared dyadic initial steps, changing only the
three temporary `t_raw` values. Production source/configuration, original frozen
runs, Ranger/LR, precision, kappa, RMS epsilon and all numerical limits stayed
unchanged. Results were:

| Initial internal eta | Failed original force comparisons | Worst AMP force ratio |
| ---: | ---: | ---: |
| .25 | 26 | 1.815230 |
| .125 | 2 | 1.007090 |
| .0625 | 0 | .788289 |
| .03125 | 0 | .761830 |
| .015625 | 0 | .730558 |

All logits and CE checks passed. These are CPU half-emulation results, not A100
admission; the CPU baseline's 26 failures differ from the A100's 28. No parameters
were trained in this screening and no JetClass data or classification metrics
were consulted.

The proposed next variant starts all three learned internal steps at .0625
(`t_raw=log(1/7)`), retaining `.5*sigmoid(t)`, its range, all three independent
macros and both updates per macro. It is the largest screened step with clear
CPU numerical headroom, rather than the smallest step approaching an inactive
mechanism. **The Ranger learning rate is not this internal forward step and is
unchanged.** A smaller initial step weakens every initial update, including its
anchor contribution; it is not a convergence guarantee. Later CE training can
increase it, and classification performance could improve or worsen.

Additional disposable checks of the .0625 proposal found:

- Independent full-program FP64 values and outer gradients passed, with all 147
  parameter tensors active; the original force/derivative core checks also passed.
- FP32/FP64 gradient checks and input gradients passed all three original cases.
- Unscaled CPU FP16 gradients still failed 3 units at N=128; this result is retained,
  not called a pass. Fixed scale 256, exactly unscaled afterward, passed all named
  gradient comparisons against both references and all input-gradient checks.
- The original 16-success synthetic FP32 CE/Ranger learning check passed with all 147
  tensors active (same-final-BN CE 2.3460083 to 1.5477960). Lookahead/optimizer state
  was rebuilt after the temporary initialization override. This is a tiny synthetic
  learnability check, not JetClass accuracy or a completed control training.

The user explicitly approved preparing a **separately versioned** reciprocal v2
and its A100 diagnostic on2026-12-21:
one model change, initial eta=.0625; plus the already motivated fixed scale256
gradient-qualification policy, including exact parameter **and input-gradient**
unscaling evidence. Every original full-path force/logit/CE bound remains required.
No original v1 gate is reclassified. The approved model and frozen diagnostic are
now in [the independent v2 package](../part_ev_reciprocal_refinement_v2/README.md).
Original v1 defaults and campaigns remain intact; v2 has no production launcher
at this stage. GPU qualification, complete restart and measured full-run
feasibility remain unknown. No candidate or production source was changed during
the preceding disposable study; the v2 model was implemented only after approval.

## Actual verification and limits

**80 distinct local checks passed** across the final invocations: 46 existing
SPORC regression checks, 14 failure/diagnostic checks, 15 scaled-probe/pool checks
and 5 force-decomposition checks. The full real three-role mixed controller test
constructs FP16/FP32/FP64 gradient packets, all sixteen forward fixtures and exact
scale256 proof data on CPU half emulation, then runs the actual native mathematical
reconstruction through the shared-pool controller. This is stronger than a mocked
green summary; it still is not actual CUDA admission.

```text
pytest -q tests/test_part_ev_transformer_sporc.py -k 'not learning_and_rolling'
46 passed, 1 deselected (222.26 s)

pytest -q tests/test_part_ev_mixed_sporc_probe_scale.py tests/test_part_ev_reciprocal_force_precision.py
20 passed (42.77 s)

Four frozen-dependency closure tests repeated after the source manifest update:
4 passed (30.01 s)
```

The 14 prior failure checks also passed in the combined 28-check invocation
(70.91 s), before the additional full three-role controller test was added.
The long seven-trajectory continuation test was not rerun; no engine, optimizer,
streaming, checkpoint or continuation behavior changed. All four read-only plan
commands ran and retained 360/180/150/135-minute benchmark requests. Changed Python
parsed, the documented Bash blocks passed syntax checks, and `git diff --check`
passed.

No job was submitted/cancelled, no RC environment changed, and no independent test
data opened. The supplied original-v1 A100 decomposition is documented above;
at that stage v2 had not run on A100; subsequent results are recorded below.
Full two-A100 admission, runtime/memory
qualification and classification improvement remain unproved.
Existing campaigns and unrelated cleanup work were preserved.

## Subsequent reciprocal v2 A100 result: job 22239929

The first v2 diagnostic, job 22239924, failed before model execution because an
artifact no-symlink rule was incorrectly applied to the authorized Conda Python
alias. The v2-only correction strictly resolves both executable names to the
same existing file, retaining all artifact protections. Retry job 22239929 then
passed preflight and reached the numerical tests on A100.

Its exact initialization, independent mathematics, three full-model gradient
fixtures, all sixteen full-trajectory forward fixtures and structural checks
passed. No forward force/logit/CE comparison failed; the largest printed force
ratio was 0.814262. This establishes useful local numerical headroom for the
approved initializer, not classification improvement or complete admission.

The original 80-case Gaussian core bank still failed 30 cases: 28 nonfinite
cases at scales zero/.001 for N>1, and two finite-bound failures at N=3/.01.
Checkpoint/recompute collection then raised because the precision audit did
not count exactly six forward direction-analysis contractions. No raw audit
row was saved by that old worker; its exact A100 count discrepancy is unknown.
Short learning was not reached and the run is incomplete, not admitted.

In local CPU emulation, the zero-state failure includes FP16 backward overflow
with finite FP32 state derivatives near 3.81e8. Separately, the scalar oracle
performs its internal differentiation with outer autocast still enabled.
A disposable scope correction eliminated the two finite mismatches, leaving
28 nonfinite cases. Correcting the scope and applying fixed outer-objective
scale `2^-20`, then exactly unscaling all seven FP32 leaf gradients, passed
80/80 CPU cases against the unchanged original force/outer-gradient bounds.
At that stage this was a prospective CPU verification result, not an installed
admission override or an A100 result. It changes no model potential,
initialization, normalization, learned contraction precision, production scaler
or training recipe.

The independent v2 diagnostic now retains this investigation alongside the
unchanged original failed core gate. The v2-only precision observer uses a
shared logit-gradient boundary for phase labels across autograd threads, keeps
all original six-call/module/precision checks, explicitly validates recomputed
dtypes, and saves a raw audit witness on failure. CPU tests exercise an actual
separate backward thread and exact seven-step CE/Ranger equivalence across a
Lookahead update. This addresses a known fragility of thread-local labelling;
the exact cause of the old job's count discrepancy remains unresolved. The later
A100 follow-up below passed the corrected audit without relaxing its requirements.

The subsequent diagnostic directory is
`diagnostics/reciprocal_v2_eta00625_20261221_v3`; the recorded command and the scope
of the prospective policy are in [the v2 README](../part_ev_reciprocal_refinement_v2/README.md).
It queues one disposable A100 diagnostic only when the user runs that command.
Neither old snapshot is changed; no production launcher is added and no failed
gate is waived. Even an all-pass prospective investigation cannot make that
frozen `_v3` report's `diagnostic_passed` true while its original core gate remains failed.

Local verification for this correction: the combined v2 suite passed 27 tests
with one Windows real-symlink privilege skip (190.13s). The nine focused tests
also passed in the existing Python3.10/PyTorch2.10 CPU environment (18.35s), and
passed again after final finite/shape-evidence hardening (12.23s). The final
checker reauthenticated all 80 frozen prospective packets and reapplied the
unchanged original comparisons successfully. The full CPU worker retained
811.19MiB, completed all original stages and still reported the original 30 core
failures with `diagnostic_passed=false`. None of these CPU checks is actual
A100 admission. No job was submitted, environment modified or test data opened.

## Completed reciprocal v2 A100 follow-up: job 22243459

The user supplied the `_v3` report summaries on 2026-12-21. Reported execution
was actual rank-local A100, with 86.66556519997539 seconds of diagnostic work;
Slurm completed in 2 minutes 9 seconds. Collection completed, including the
corrected checkpoint/recomputation audit and short learning. Initialization,
independent mathematics, structural checks, all three full-model gradient cases
and all sixteen full-trajectory forward cases passed.

The prospective core investigation passed **80/80** cases at fixed scale
`2^-20`, with no failed cases. It still reports `replaces_original_gate=false`.
The retained original core bank failed **30/80**, so the overall result remains
`complete=true`, `diagnostic_passed=false`, `authorizes_training=false`.
This is a completed diagnostic with a retained numerical failure, not a worker
crash. The matching failure count alone does not prove identical per-case causes
to job 22239929.

Short synthetic CE/Ranger learning completed 16 attempts and 16 successful
updates, with 147 active parameter tensors and same-final-BN loss decreasing
from 2.3460254669189453 to 1.545638084411621. This supports trainability on that
fixture; it establishes neither JetClass gains nor long-run numerical health.
These observations come from the user's remote summaries. Raw remote packets
have not been retrieved and independently reauthenticated in this checkout.

The [v2 README](../part_ev_reciprocal_refinement_v2/README.md) specifies the
concrete qualification correction: same original core cases and
error bounds, oracle internal differentiation outside autocast, fixed downscaling
of the disposable outer objective, and exact finite gradient unscaling. The
actual A100 result supported reviewing this correction. At the time of that
report it was an investigation, not an adopted replacement gate. No model,
tolerance, training recipe, original snapshot or substantive production
requirement is changed by recording it. The subsequent adoption is recorded
below. At that stage an independent v2 two-A100 benchmark/port remained to be built and qualified;
memory, distributed restart and measured full-run feasibility
are unproved. No production launcher or job submission is added here.

## User-adopted reciprocal v2 qualification policy

After reviewing job 22243459, the user explicitly approved adopting the corrected
probe on 2026-12-21. The [adopted policy](../part_ev_reciprocal_refinement_v2/CORE_QUALIFICATION_POLICY.md)
is versioned as `reciprocal_v2_core_autocast_scope_and_fixed_downscale_v1`.
It retains all 80 cases, original stress operands/time scalars, learned forward
precision and error bounds. Only the declared probe execution scope and fixed
outer-objective scaling change; exact finite unscaling remains required.

New v2 request/report schemas end in `_v2` and bind the full policy. Their required
core bank uses the corrected computation plus authenticated independent scalar
reconstruction of every raw case. The unscaled bank's actual failures continue
to be collected under a historical investigation. No old failed report is
changed or accepted as newly collected adopted-policy evidence. Every other
required diagnostic and production admission check is retained.

The original v1 ports and frozen campaigns remain unchanged. The adoption stage
added no production port or job submission; a new v2 two-A100 benchmark must still
establish full-capacity memory, distributed continuation and measured runtime,
with summary and dispatch independently reconstructing all admission evidence.

Adoption verification passed 32 distinct local tests across the combined suite
and targeted rerun, with one Windows real-symlink privilege skip. The full frozen
CPU worker passed all required sections and independently reconstructed every
corrected case, retaining the unscaled failures separately. The initial combined
invocation reported 30 passed/1 failed/1 skipped in 251.05s: a documentation edit
during snapshot copy correctly triggered the source-change rejection. All affected
snapshot checks then passed with source fixed (7 passed in 71.09s), including
the newly added missing-policy-document case. The 12 focused checks also passed
in Python3.10/PyTorch2.10 CPU (31.37s). No gate was relaxed to resolve the copy
race. New adopted-policy metadata and raw reconstruction remain untested in a
fresh A100 allocation; the earlier prospective A100 result is preserved as such.

## Independent reciprocal v2 SPORC pipeline implementation

The user subsequently authorized the full benchmark and production setup.
The [independent v2 port](../part_ev_reciprocal_refinement_v2_sporc/README.md)
now binds the approved initializer and both adopted probe policies to separate
source, task, output, submission and restart identities. Existing v1 ports,
shared execution defaults and frozen campaigns are unchanged. Its initial
prepare/benchmark/summary/dispatch chain automatically submits one candidate
train/completion/evaluation/report chain only after independent raw admission.
The benchmark request remains135minutes; production requests complete measured
runtime with1.30margin and shutdown reserve, without arbitrary cap or splitting.

The v2 real-loader probe requires three successful updates per phase and two
separate complete restorations, with raw endpoints/transcripts and independent
reconstruction. This corrects inherited one-restore/three-attempt coverage without
changing model, recipe, precision, tolerances or storage ceilings. The full
one-million-attempt/50-check completion and complete5M evaluation gates remain.

Nineteen distinct primary-environment tests passed:17 in289.19s and the additional
genuine two-process production-engine recovery/ROOT-boundary test in38.83s.
The final four metadata/closure/freezer checks passed in24.36s, including one
new omitted-dynamic-dependency rejection before output creation.
These include actual Gloo gradients/normalization, CE/Ranger learning, repeated
complete-state tails, genuine overflow, transactional and fake-scheduler cases,
all numerical proof consumers, real worker retirement and source isolation.
The Python3.10/PyTorch2.10 compatibility environment passed15 serial/numerical
tests across two invocations. Its two distributed tests failed at Gloo device
initialization before model work (`unsupported gloo device`); that limitation
is recorded, without changing environments or relaxing checks. An initial
error-message regex mismatch in a rejection test was corrected; no numerical
limit changed. Full details and commands are in the new port README.

Actual SPORC CUDA/NCCL, SyncBN, AMP, full-capacity memory, real loaders and full
runtime remain pending. The unchanged physical-geometry gate may reproduce the
shared sparse/mixed mismatch; the pending standalone investigation still matters.
No job was submitted and no failed historical report was relabelled as admitted.

## Later sparse, mixed and axial retries

Jobs 22239878, 22239902 and 22239869 reached substantially later stages than
their original failures. The [three-retry audit report](AUDIT_FAILURES_20261221.md)
records sparse's physical-geometry reconstruction mismatch, mixed's control-arm
deadline and axial's OrderedDict/plain-dict comparison. Axial's mapping boundary
is corrected without changing tensor equality; independent proofs now reconstruct
before long timing and again at final admission. The user explicitly approved
four hours for a fresh mixed SPORC benchmark, with the original shutdown reserve
and fixed work. A later read-only replay of mixed's saved packets confirmed
the same geometry failure at N=128/seed4291 and ratio2.008375482; the new time
budget alone cannot clear it. Sparse and mixed geometry gates remain failed,
unchanged and unwaived.
These outcomes supersede earlier pending-status descriptions only where actual
new evidence exists; they do not establish classification gains or full admission.

## Shared geometry diagnostic: actual A100 result supplied 2026-12-22

Job22244687 completed its collection. The user-supplied report says CUDA,
complete collection, identical method inputs and no admission-policy revision.
Both sparse and mixed retain failed original checks for six forward entries
(N65/97/128 at seeds2409/4291) and the gradient N128/4291 entry, for both saved
ranks and new CUDA calls. That gradient entry duplicates one forward input;
these are not independent classification trials.

At gradient N128/4291 the reported log-kt/log-z/log-distance maximum tolerance
ratios are2.0083754820863184/.011228015041288479/.837245804842926 in every
reported rank/source/new-CUDA combination. Twenty successive CPU-FP32 calls and
twenty CUDA-FP32 calls had zero changes for this fixture; post-trace native calls
also matched. Matching summary ratios do not establish bitwise identity of all
old/new arrays. `coordinates_i.pt` is the first materialized helper difference,
not a demonstrated causal explanation of the failing log-kt pair.

The [diagnostic findings](../part_ev_geometry_diagnostic/README.md) preserve this
evidence and its limits. Further read-only extraction can use already retained
coordinates, angular stages, FP64/scalar witnesses and substitutions, without
another GPU allocation. No native feature computation, error bound or admission
policy has changed. Sparse/mixed remain blocked; reciprocal v2 may reproduce
this additional gate failure. Actual raw packets have not been independently
retrieved in this checkout. Existing jobs and frozen campaigns are untouched.

### Later coordinate extraction and complete saved-case replay

Subsequent user-supplied read-only extracts narrow the shared discrepancy. At
gradient N128/4291, jet1, particles87/49, native CPU/CUDA FP32 pt and rapidity
match exactly; the two azimuths each differ by one FP32 ULP in opposite
directions. The native shifted/remainder angle calculation amplifies that into
a2^-22 wrapped-angle difference. The resulting log-kt discrepancy is
4.123663530e-6 against the original2.053233355e-6 allowance. Native CPU/CUDA
FP64 and the independent scalar FP64 witness agree at this pair; neither FP32
backend is exact. An independent local scalar FP32-rounding calculation
reproduced the supplied wrapped differences and2.008375482 tolerance ratio.

Coordinate swaps transfer the pair result. The supplied extraction also reports
the critical fixture's complete archived rank0/rank1 arrays bitwise equal to
the new native CUDA array, strengthening the earlier ratio-only evidence for
this fixture. Across the seven failed entries in the sparse-source extraction,
all original mass and log-z checks pass; two log-distance checks also fail. The largest log-kt ratio is
2.521061089 at forward N97/4291. A global2x or log-kt-only exception is not a
justified correction.

The subsequent complete CPU replay covers27 saved cases per method,65 geometry
arrays per method (new whole CUDA plus both archived ranks where present).
Replaying literal feature equations from the saved CUDA-helper coordinates
passes every first-three-feature comparison at the **original** tolerances:
worst ratio0.056534882147770436, zero feature failures, zero mass-envelope
failures, identically for sparse and mixed. This is130 array comparisons across
54 correlated case entries, not54 independent performance trials. No classifier,
optimizer, JetClass payload or new GPU allocation is involved.

The [expanded diagnostic findings](../part_ev_geometry_diagnostic/README.md#per-pair-arithmetic-and-complete-saved-case-replay)
record the exact observations and remaining qualification boundary. A staged
verifier could independently validate rounded coordinates against the input
four-vectors, then retain the existing feature tolerances for their replay.
The replay alone does not validate those coordinates. An explicit arithmetic
policy, corruption/rejection coverage, complete authenticated coordinate
witnesses and independent summary/dispatch reconstruction would be needed before
adoption. No such policy has been implemented or adopted; current gates,
queued jobs, frozen campaigns and scientific recipes remain unchanged.

### Scoped verifier implementation authorized 2026-12-22

The user subsequently authorized implementation/testing. The new
[versioned numerical rule](../part_ev_native_geometry/README.md) derives rounded
pt/rapidity/phi allowances independently from serialized four-vectors, then
replays the pair features at the existing tolerances. It captures and checks
source/runtime/job/rank/purpose/input/pair identity, preserves the existing mass
envelope and also retains the structural proof's original stricter direct mass
comparison. No native geometry, classifier, gradient tolerance or training
recipe changes. Only fresh sparse/mixed SPORC authorities opt in; legacy routes
continue through their original frozen worker. Missing dependencies cannot be
used for new admission.

Each fresh benchmark must collect the complete27-case model-free bank on both
A100 ranks. Summary and dispatch each reconstruct all raw cases, beyond the
original model/gradient proofs. Missing/reordered controls or resealed corrupt
witnesses block admission. This is encoded in the required proof inventory;
an advisory green historical review cannot authorize production. There are no
extra optimizer updates, real-data exposures, control trainings, budget changes
or new job submissions.

The local record includes137 broad passing tests,83 source-evidence/guard
follow-ups and99 fresh-bank/controller follow-ups (counts overlap), plus45
Python3.10/PyTorch2.10 CPU compatibility checks. Final source/closure checks
passed11 tests; strict structural-mass regressions passed2; the final
compatibility bank/mass subset passed4. Across runs,184 distinct primary and47
distinct compatibility cases passed. The broad run exercised genuine
two-rank Gloo gradient/normalization, seven continuation families per port and
engine/stream/worker recovery. The numerical tests include independent full
candidate gradients and all sixteen forward references. Actual saved-A100
coordinate qualification and fresh CUDA/NCCL/AMP/memory/restart/runtime admission
remain pending. The README records the exact commands, earlier resolved test
failures and limitations; no published result or CPU test establishes a score win.

### Actual saved-A100 verifier qualification subsequently passed

The user ran the new CPU reader on job22244687's unchanged retained A100
diagnostic. It reports `complete=true`, `qualification_passed=true`, zero
failures for both methods, and `authorizes_training=false`. Each method covers
27 cases,65 primary comparisons and567 native warm-up/post-trace comparisons;
the maximum feature tolerance ratio is0.056534882147770436 in both. A pass
includes the independently qualified rounded coordinates, not just replay from
unqualified witnesses. The printed ratio describes features; coordinate maxima
were not supplied in this summary. These are correlated numerical observations,
not classification performance trials.

The supplied policy SHA256
`d57e1a3919a545f3ddc23c9fdd20a331ebbc9a0ebf30bddabe3894d2eb08e33d`
matches the current local policy. The original source/job/hardware identity is
retained: actual A100-PCIE-40GB, capability8.0, driver610.43.02. Full reported
source identities and limitations are in the
[qualification record](../part_ev_native_geometry/README.md#actual-saved-a100-qualification-reported-2026-12-22).
The raw packets remain remote; the supplied summary is not a local rerun.

Fresh sparse/mixed two-A100 benchmarks are now the appropriate next step, keeping
their existing three-/four-hour requests, every substantive admission check and
independent outputs. Their mandatory bank must still pass on both ranks, along
with AMP, full-capacity memory, complete restart and measured runtime. The
historical failed benchmarks remain failed; this review changes no campaign or
queue and cannot submit production.

## Subsequent retries and approved mass rule,2026-12-22

The later attempts22244525/22245099/22245605/22245614 all failed early independent
reconstruction, before timing. The previous recommendation was superseded by
those findings. Sparse/mixed lacked any backward phase labels on both saved
ranks despite many functional observations; their source observers now identify
actual autograd-node execution without weakening recomputation/dtype checks.
Fresh reciprocal-v2 now explicitly uses the already qualified coordinate rule,
with its full mandatory per-rank bank and unchanged force/core policies.

All four also had a direct CPU structural mass-reference failure. The separate
saved-A100 review matched every one of77,074 pair occurrences to an exact rounded
materialized-square/reduction outcome, across50 correlated case entries and both
ranks. The user then explicitly approved the
[finite-program mass rule](../part_ev_native_mass/README.md), retaining the fixed
log enclosure and the additional original cancellation envelope. Only that
structural mass reference changes for fresh SPORC proofs; exact dense/packed
populations, all other gates, designs, recipe, requests and continuation remain.
The [full audit](AUDIT_FAILURES_20261221.md#four-subsequent-retries-evidence-supplied2026-12-22)
records failures, corrections, actual test evidence and remote-only limits.
Old failures stay failed; no job is submitted and no classification gain claimed.
