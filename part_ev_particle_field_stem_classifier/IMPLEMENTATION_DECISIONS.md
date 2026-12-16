# Stem-and-classifier FP32 implementation record

User approval on 2026-12-15 covers the exact [versioned profile](PRECISION_EXCEPTION.md).
The new family preserves original mathematics, seed-101 parameter/buffer bytes,
training recipe, source/job-bound admission, full-walltime default and recovery.
Prospective numerical seeds 12409/19081 were [declared](PROSPECTIVE_NUMERICAL_POPULATION.md)
before computing their new-profile outputs. Existing development populations
remain regressions rather than admission substitutes.

## Implementation and controls

The factory reuses the original private initializer and parameter/buffer objects.
It installs persistent autocast-disabled linear classes on exactly the four
approved maps. No new initialization draws or detached paths are introduced.
FP32/FP64 values, all 227 parameter gradients, input gradients and RNG agree
exactly with the original outside AMP. Under CPU FP16 emulation, values and
parameter/input derivatives agree exactly with the pre-existing four-map
diagnostic on development fixtures. Actual named GEMM/GELU observations enforce
the four FP32 maps and 73 FP16 maps, including all 72 checkpointed scalar-map
recomputations and mixed backward kernels. Raw FP32 logits cannot be rounded to
FP16 to qualify.

The original field, geometry, basis, normalization, observations and oracle
mathematics are explicit shared imports. Inherited runtime/training, numerical
bounds, continuation, transaction, completion, metrics and substantive admission
functions are checked against the original AST after normalizing only namespace,
job/stop identifiers and checkpoint precision identity. Actual executed tests
supplement these guards. Parameter counts, Ranger/LR, data streams, storage and
resource policies remain unchanged; full measured single-allocation planning
and complete-state recovery remain in place.

Two established software corrections are ported into this new family only:
Slurm log authentication accepts the exact submitted `%x_%j` patterns or their
exact owned expansions; it retains all command/dependency/owner/resource/exit
checks and rejects aliases/wildcards/ambiguous fields. The host sampler tolerates
ESRCH only for a disappearing child, retaining completed HWM reads and cgroup
peaks; owner/cgroup/I/O/OOM failures remain fatal. Both ports have executed
rejection/race tests. Original and stem-only code/campaigns are not edited.

Packet/deployment schemas, source/task/output identities, precision manifests
and checkpoint-mode identities distinguish this profile from original and
stem-only proofs. The final review corrected inherited packet/deployment names
before handoff and reran the affected proof/profile/launcher/source checks.
No mathematical computation, tolerance or fixture seed changed in that cleanup.

## Local numerical finding

The fresh declared population **passes in CPU FP16 emulation**: 16 cases / 32
jets, all required small-length independent-FP64 comparisons (16 jets), CE and
strict FP32/FP64 checks. Maximum ratios are **0.6739365823144562** for AMP/FP32,
**0.6739538129701017** for AMP/FP64, and **0.5311032322185175** for strict
FP32/FP64. Both original cotangent/CE derivative cases have complete passing
AMP/FP32/independent-FP64 banks for every one of the 227 parameters. Raw proof
is reconstructed independently; forged green summaries cannot admit training.

The pre-output declaration's local byte SHA256 is
`79f751eec531be0bc3118ef4481d6ff152c7a91caaf8ff120b5419c5c9ab3dd7`.
No seed, precision scope, tolerance or backend setting was retuned after these
outputs. The CPU initial state SHA256 is
`cb7546614fee3ebe91ffeb08803f2d390ca4b753012421166ea7cf49bed5281c`;
identity with the original is verified locally, without asserting cross-platform
initialization identity. Raw local packet/summary fixtures live under
`.tmp/stem_classifier_final_v1`; their synthetic metadata bindings are not
actual GPU, environment, Slurm or production evidence.

## Executed verification

The existing Python 3.10.22 / Torch 2.10.0+cpu / Weaver-core 0.4.17 environment
was reused, without installation or modification.

- Main new-family suite: **275 passed, one GH200-only skipped**, 521.04 seconds.
  Five upstream TorchScript/pinned-memory warnings. It covers mathematical
  reference/gradchecks, full active routes, native Ranger/scaler learning,
  populated restart/continuation, generated toy ROOT/two-worker stream replay,
  validation/selection crash transactions, incomplete/forged completion and
  evaluation rejection, synthetic full-population metrics, source closure,
  full-walltime planning, exact/failing Slurm fixtures and real Bash wrappers.
- Final packet/deployment-identity/profile pass: **77 passed**, 47.05 seconds,
  two upstream TorchScript warnings. It reruns raw forward/gradient proof,
  classifier-cast and old-schema rejection, persistent precision/derivatives,
  actual CPU AMP/checkpoint observation, recipe/template controls, launcher
  rejection and complete frozen-source-only imports/model construction.
- Original/stem/SPORC regression: **94 passed, one GH200-only skipped**,
  132.46 seconds, two upstream warnings.

Counts overlap and are not added. An earlier local guard run correctly detected
the intentional child-ESRCH implementation difference; the guard now compares
that single function to the already-reviewed relational implementation while
requiring all other selected functions unchanged. No check was removed.

```powershell
$checks = @(rg --files tests -g 'test_part_ev_particle_field_stem_classifier*.py')
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q $checks --tb=short
```

## Readiness and pending stages

| Milestone | Current evidence | Action it blocks |
| --- | --- | --- |
| Benchmark queue-ready software | Implemented; applicable local checks pass; substantive remote-only gates encoded and pending. | Software defects/rejection tests block declaring queue-readiness. |
| Remote submission preflight | Pending actual Tigris source/environment/storage/account/partition/QoS/request checks. | Blocks initial real submission. |
| Production admission | Reported benchmark 1431347 and summary 1431348 failed; the corrected fresh benchmark and independent summary/dispatcher reconstruction remain pending. | Missing/failed correctness, health, capacity/restart or measured cost blocks automatic production. |
| Training completion/evaluation eligibility | Actual 1M attempts, all 50 committed checks, continuation bookkeeping and selected checkpoint remain future requirements; rejection software passes. | Blocks evaluation after production until authenticated completion. |
| Evaluation completion/reporting | Actual complete population, prediction chunks and matching checkpoint remain future requirements; rejection software passes. | Blocks publishing completed final results. |

The initially queued dispatcher must submit exactly one candidate chain after
admission without another manual command. Default production requests full
measured walltime in one allocation, within existing limits. No remote check,
job submission/cancellation, existing campaign/source-snapshot modification or
independent-test access was performed here. Actual GH200 results and performance
improvement remain unknown. Implementation/testing approval is not admission.

## Inference audit correction: 2026-12-16

The [correction record](INFERENCE_AUDIT_CORRECTION.md) preserves the user-pasted
failure and local reproduction. The collector incorrectly accumulated multiple
inference forwards in a record whose validator requires one GEMM per map. The
validator and all its functions remain unchanged; inference now audits every
measured forward separately and independent admission requires all 20/100/3
records under a versioned observer schema. The old representative record is
retained and must equal the first trial; no missing/bad later trial can be hidden
by a green first record. Both candidate and control are treated identically.

All original inference requests, warmup/repetition counts, finite checks and
timing/synchronization remain. Each audit's setup/teardown is measured. The
template guard normalizes only this exact collector/evidence-call correction;
all other selected inherited function bodies still require equality. This does
not change the scientific precision profile, numerical thresholds, seed
population, architecture, training recipe, storage/cost limits or recovery.
The correction note is included in the new frozen-source inventory. A fresh
benchmark is necessary; no failed snapshot is modified or retroactively admitted.

The focused reproduction/collector/guard suite passed **44 tests** in **54.91
seconds**. The related regression suite passed **144 tests** in **242.93
seconds**, with six upstream Torch/Weaver warnings. Both full candidate and full
control computations execute on explicitly reduced CPU synthetic inputs; all
144 warmup/measured forward calls per arm are retained. Tests verify no parameter,
buffer or RNG change, no parameter gradients, strict per-forward map evidence,
and rejection of absent/extra/reordered/forged trial collections and a corrupt
later record despite a green first one. This does not claim full-shape GPU timing.

The regression also covers raw forward/CE/227-parameter gradient packets,
persistent AMP/checkpoint scopes, recipe/model identity, complete Ranger restart,
completion/validation engine behavior, fake-scheduler gates and frozen-source
launching. The source-inventory/frozen-only tests were repeated after adding the
correction note to mandatory source closure. Test counts overlap and are not
added. No model, recipe, tolerance or resource-policy change was needed.

```powershell
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q `
  tests/test_part_ev_particle_field_stem_classifier_inference_audit.py `
  tests/test_part_ev_particle_field_stem_classifier_template_guards.py `
  tests/test_part_ev_particle_field_stem_classifier_launcher.py `
  tests/test_part_ev_particle_field_stem_classifier_engine.py `
  tests/test_part_ev_particle_field_stem_classifier_restart.py `
  tests/test_part_ev_particle_field_stem_classifier_amp_execution.py `
  tests/test_part_ev_particle_field_stem_classifier_packets.py `
  tests/test_part_ev_particle_field_stem_classifier_profile.py --tb=short
```

The corrected software is ready for a fresh benchmark submission after commit/
push/pull. Actual corrected GH200 collection, complete admission and production
runtime feasibility remain pending. This work performed no remote check or job,
environment, existing-campaign or independent-test modification/access.
