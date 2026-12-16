# Tigris stem-FP32 implementation record

User approval covers only the exact stem precision exception. Independent
source/output authority preserves original Tigris/SPORC behavior. Mathematical
components are explicit shared imports. The model factory reuses the original
private initializer and original parameter/buffer objects; persistent classes
scope the two stem linears without additional initialization/RNG draws. FP32
and FP64 evaluation mathematics is unchanged. Other 75 scalar maps remain AMP.

Pipeline modules derive from the existing particle-field implementation, with
independent namespace/schema/task/job/stop identities. All original substantive
gates and cost policies remain. Additional bindings encode the precision
manifest, fresh numerical seeds and named actual GEMM evidence. Runtime/engine,
completion/evaluation and full-walltime controls are preserved. No existing
campaign/source snapshot or environment is edited.

## Verification and limits

The existing Python 3.10.22 / PyTorch 2.10.0+cpu / Weaver-core 0.4.17 environment
was reused. No environment was installed or modified.

The combined independent-family and original/SPORC regression passed **283
tests, with two actual-GH200 tests skipped**, in 390.56 seconds. Five upstream
TorchScript/CPU-pinned-memory warnings were reported. The final profile and
template-guard pass passed **27 tests** in 7.62 seconds (two upstream warnings).
Those counts overlap and are not added. The final pass covers the additional
launch-manifest rejection case and corrected identity normalization in the
template comparison; no production implementation changed after the main run.

```powershell
$stemTests = @(rg --files tests -g 'test_part_ev_particle_field_stem*.py')
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q $stemTests `
  tests/test_part_ev_particle_field_model.py `
  tests/test_part_ev_particle_field_forward_policy.py `
  tests/test_part_ev_particle_field_sporc_runtime.py `
  tests/test_part_ev_particle_field_sporc_precision.py -ra

& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q `
  tests/test_part_ev_particle_field_stem_template_guards.py `
  tests/test_part_ev_particle_field_stem_profile.py -ra
```

Coverage includes initial tensor-byte/inventory identity, exact FP32 and FP64
values/all parameter/input gradients/RNG against the original, actual CPU AMP
scope observation, all 77 named scalar GEMMs and 72 checkpointed recomputation
GEMMs, exact GELUs, wrong/extra/missing precision evidence, original-model and
SPORC-profile rejection, full raw forward/CE/gradient-bank reconstruction,
forged/resealed proofs, native Ranger learning/overflow, exact serialization and
twelve-update continuation, generated toy ROOT/private-loader continuation,
validation/selection/prediction transactions, completion/evaluation rejection,
full measured single-allocation planning, fake-Slurm duplicate/unknown handling,
real local Bash wrappers and a fully frozen source-only subprocess that imports
every required module and builds the model without the live checkout. Toy and
synthetic controller records do not constitute JetClass or hardware evidence.

Template guards compare inherited runtime, benchmark, verification, evidence,
continuation, retention, metric and selected training/submission functions with
the original AST after normalizing only namespace/job/stop and checkpoint-profile
identities. Shared mathematical code is imported directly. This supplements,
rather than replaces, executed numerical/transaction tests. All previously
tracked source files, including original Tigris and SPORC code, remain unchanged.

An initial inherited frozen-launch fixture omitted the newly mandatory training
precision manifest. That labelled fixture was corrected; the actual load gate
was kept strict. The template test initially needed to include retention's class
definition and normalize the intentionally changed checkpoint precision identity;
these testing-harness corrections did not change candidate behavior or bounds.

## Numerical finding retained

The frozen prospective CPU-emulation population contains **one failing jet**:
n=3, input seed 8713, first jet, input SHA256
`ca26155d8c6b8bf7da23c752d057850641741cc6e34466ff67003b1949d44658`.
Its maximum AMP/FP32 per-jet ratio is **1.029228927814448**, also failing against
independent FP64. All sixteen cases/32 jets were collected and all required
small-case strict FP32/FP64 checks passed. Both original cotangent and CE
derivative cases have complete passing AMP/FP32/FP64 banks for all 227 parameters.
The failure remains in raw packets/summary; independent reconstruction rejects
production. Software tests deliberately accept collection of a numerical failure
while proving it cannot admit training. No scope, fixture seed, tolerance,
backend or optimizer was retuned after obtaining these outputs.

CPU FP16 emulation does not establish the GH200 outcome. The earlier GH200
four-way development diagnostic supports the proposed scope on its existing
fixtures; it is not prospective qualification on these new seeds and cannot
waive this failure or any other gate. The actual GH200 benchmark must qualify
all new fixtures, gradients, full-shape/restart/stream/health and measured cost.
Any actual failure blocks summary/automatic production.

At implementation handoff, S1 software was locally verified with the CPU
numerical limit explicitly retained; S2/S3 were pending. S4/S5 rejection
software was verified. That local implementation performed no remote checks,
job submission/cancellation, campaign mutation or independent-test access.
No additional full control training was authorized.

## Reported GH200 qualification: 2026-12-15

The user subsequently supplied these Slurm/benchmark/summary metadata:

- Preparation **1431070** completed successfully in 17:48.
- Benchmark **1431071** failed in 4:04. Its error reports prospective fixture
  **n=3, seed 8713**, with `forward.amp_to_fp32` and `forward.amp_to_fp64`
  failures. The saved proof is
  `checkpoints/part_ev_particle_field_stem/stem_fp32_s101_v1/probes/forward_qualification/tigris_rank_0/summary.json`.
- Benchmark `complete=false`; committed checks contain only `math`; no timing
  models were recorded.
- Summary **1431072** failed with `authorizes_training=false`, `passed=false`
  and no recommendation. Production admission was not obtained.

The collector writes the full fixed-population forward summary before raising
this numerical exception. Its order places full-model FP32/AMP active-gradient,
learning, overflow/restart, ROOT continuation, full-shape and runtime gates
after qualification; this attempt did not establish those later GPU results.
Previous passing CPU gradient banks remain CPU evidence only.

The subsequently pasted GH200 per-jet record gives AMP/FP32 error L2
**0.007742900787670489**, reference L2 **2.8229008100327055**, limit
**0.007645801620065411**, ratio **1.0126996713268435**. Against independent
FP64, the ratio is **1.0128164409898368**. All three CE comparison ratios pass
(AMP/FP32 0.14101436, AMP/FP64 0.14099340, FP32/FP64 0.00263467). A small
forward excess still fails the frozen rule; passing CE does not override it.

The failing seed/length match CPU emulation, but the recorded GH200 input hash
is `147d05b57b64b0f889d65b82980e846cf62faa2a847f257a8895361a90cc5fb5`,
different from the CPU hash above. This is not an identical-input cross-platform
comparison; the reason for the hash difference has not been established.
Provenance here is the user's pasted metadata. Original remote packets and the
full remote source/environment were not independently reopened in this update.

The approved stem-only intervention was sufficient on the original development
population but did not pass this prospective population. The current frozen
variant remains unadmitted. No scope, bounds, seeds or backend settings were
changed in response; no rerun or other job was submitted. Any further variant
needs a principled mechanism and separate review/qualification. These findings
provide no JetClass accuracy or class-wise rejection result.

## Saved-input causal replay

The [standalone replay](GH200_SAVED_INPUT_REPLAY.md) now reuses the four-way
precision diagnostic on all sixteen exact saved qualification inputs. Its
optional saved-input interface leaves the original diagnostic's default seeds,
profiles and computation intact. The replay independently observes the persistent
approved stem factory and requires bitwise equivalence with the temporary stem
scope. Actual GH200 must also reproduce the archived stem logits; disagreement
blocks diagnostic completion. It authenticates raw packets and the full original
source before/after collection, with the combined digest frozen at submission.

This adds diagnostic scripts, tests and documentation only. Production model,
precision manifest, mathematical gates, tolerances, recipe, resource caps and
full-walltime/recovery policy remain unchanged. There is no automatic profile
selection or production submission. The failed population is development
evidence; any further precision exception requires separate approval and new
untouched prospective qualification, followed by all production admission gates.

The final focused suite passed **58 tests** in **118.44 seconds**, with two
upstream TorchScript deprecation warnings. It exercises complete raw CPU packet
reconstruction, all four counterfactuals, the persistent stem equivalence,
retention of the known numerical failure, exclusive case/report publication,
changed-source/packet/metadata rejection, read-only preview, preflight failure,
one-submission/unknown-acknowledgement behavior, real Bash syntax and a full
source-only subprocess with the live checkout absent. Original four-way
diagnostic regressions also pass. Metadata/fake-scheduler fixtures and CPU
emulation do not establish actual GH200 reproduction or a passing counterfactual.

```powershell
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q `
  tests/test_part_ev_particle_field_stem_replay.py `
  tests/test_part_ev_particle_field_tigris_stem_replay.py `
  tests/test_part_ev_particle_field_precision_isolation.py `
  tests/test_part_ev_particle_field_tigris_precision_isolation.py --tb=short
```

The existing environment was reused. This local work submitted/cancelled no
jobs, edited no existing campaign or source snapshot, and opened no independent
test payloads. The actual saved-input GH200 result was pending at that handoff.

The user subsequently supplied diagnostic **1431329**'s complete actual-GH200
summary. Every archived stem output was reproduced exactly and all persistent
stem equivalence checks passed. The combined stem/classifier FP32 counterfactual
has zero recorded forward failures on 32 jets against FP32 and 16 against the
independent FP64 oracle, with worst FP32 ratio **0.877495446161302**. Stem-only
retains one failure (ratio **1.0126996713268435**); classifier-only retains two.
All CE comparisons pass. Full provenance and interpretation are recorded in the
[diagnostic note](GH200_SAVED_INPUT_REPLAY.md). The raw remote report was not
independently reopened here. This update records evidence and an unapproved
combined-profile proposal only; no production code, precision manifest or gate
was changed, and no job was submitted or cancelled.
