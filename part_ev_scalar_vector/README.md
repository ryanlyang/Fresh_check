# Coupled scalar/four-vector replacement

**GH200 restart follow-up (2026-12-15, job 1425634):** the old no-skip synthetic
restart requirement is superseded for fresh benchmarks by the versioned bounded
native-skip proof already approved for SPORC, now independently implemented for
one GH200. It requires twelve successes within 64 attempts in all four trials,
retains exact model/Ranger state on skips and native scaler progression, and
independently reopens complete raw states at summary/dispatch. Production AMP
and all original numerical/state bounds are unchanged. Missing or forged proof
still blocks training. This changes admission authority, so prepare a fresh
output; old frozen results cannot be relabelled. See the
[Tigris follow-up](../part_ev_state_compare/TIGRIS_ADMISSION_FAILURES_20261215.md).

**Populated overflow follow-up (2026-12-15, job 1430905):** the saved recheck
found that the first ordinary overflow-probe attempt had skipped, leaving
Lookahead at zero and Ranger unpopulated. Fresh benchmarks retain up to 64
native settling attempts until exactly one succeeds, then inject overflow.
The source/job-bound `scalar_vector_tigris_populated_overflow_v1` proof reopens
full raw model/Ranger banks and scaler/counter history, requiring exact state
preservation on every skip. Reconstruction runs immediately, then again during
admission. The old unpopulated record remains rejected. Native scaler defaults,
production execution and numerical limits are unchanged. The narrow child-ESRCH
sampler fix established for forest is also applied here. See
[implementation details and fresh retry](IMPLEMENTATION_DECISIONS.md#populated-overflow-proof-follow-up-2026-12-15).

**Native log-path correction:** relational job 1430922 confirmed that Tigris
accounting retains exact submitted `%x_%j` paths. This controller had the same
expanded-only check. It now authenticates the exact submitted patterns or their
exact owned expansions, with unique flags and every other allocation check
retained. Existing frozen snapshots keep their old verifier. The user-reported
`scalar_vector_s101_overflowproof1` snapshot lacked this fix; its pending tail
requires a fresh snapshot before it can use the correction. See the
[shared Tigris follow-up](../part_ev_state_compare/TIGRIS_ADMISSION_FAILURES_20261215.md#native-relational-and-scalarvector-log-path-follow-up).

**Full training walltime:** new Tigris pipelines require the complete measured
training recommendation in one allocation, with the unchanged margin. Infeasible
requests block admission. See [policy and guarded pending-pipeline replacement](../part_ev_state_compare/TIGRIS_FULL_WALLTIME_REQUEUE.md).

This is the independent implementation of [the frozen design](../part_ev_state_compare/COUPLED_SCALAR_VECTOR_BACKBONE_PLAN.md). The candidate replaces State-EV ParT: twelve coupled blocks, scalar width 128, vector width 32, eight shared attention heads and a vector-consuming readout. Its inventory is **2,472,074 parameters in 277 tensors**. The unchanged all-eight layerwise State-EV reference appears only in disposable benchmark timing. No full control training is authorized.

The locked recipe remains seed 101, the native official training pool and four input arrays/YAML, global batch 512, 1,000,000 attempted updates, 50 continuous 1.28M-event validation checks, native Ranger and LR schedule, CE only, native AMP skips and first-maximum accuracy selection. Full-5M evaluation is validation, with the same selected checkpoint for all metrics. Independent test data remain sealed.

Fresh version-2 campaigns use the user-approved
[AMP-gradient admission revision](../part_ev_scalar_vector_sporc/AMP_GRADIENT_ADMISSION_REVIEW.md).
Only cross-precision parameter-gradient acceptance changes to separate tensor
and packed Q/K/V L2 bounds against actual FP32 and independent FP64, with all
original coordinate failures retained. Summary and dispatch independently
reconstruct bound raw arrays. Architecture, initialization, executed precision,
recipe, forward bounds, same-precision comparisons and every other gate stay
unchanged. Old campaigns retain their own frozen rules; no remote admission
has passed merely because this software is implemented locally.

## Milestones

| Stage | Required evidence | Blocks |
| --- | --- | --- |
| S1, software | Applicable independent CPU math/gradient, learning, precision, populated restart, crash, source-closure and controller tests | Declaring benchmark queue-ready software |
| S2, remote preflight | Actual existing aarch64 environment/source, storage, account/partition/default QoS and scheduler test-only requests | Initial submission |
| S3, admission | Actual preparation and GH200 correctness, AMP/recompute, numerical health, ROOT continuation, full-shape capacity, transient memory, I/O and measured full-cost evidence; owned Slurm allocations authenticated independently | Automatic production submission |
| S4, full completion | Authoritative full Ranger/RNG/loader state, exactly 1M attempts and 50 committed checks, selected checkpoint and provenance | Evaluation |
| S5, complete population | All fifty authenticated chunks, balanced 5M population, one checkpoint and recomputed global metrics | Completed reporting |

Local verification is S1 evidence only. S2/S3 have not been executed. Queue readiness is neither production admission nor evidence of better classification.

## Software verification

Use the existing local environment, without installations:

```powershell
$scalarVectorTests = @(rg --files tests -g 'test_part_ev_scalar_vector_*.py')
& .tmp/regression-py310/Scripts/python.exe -B -m pytest @scalarVectorTests -q -ra
```

The tests execute independent explicit FP64 references, parameter and core-input derivatives, intermediate banks, formal joint transformations, cancellation/masks/permutations/duplicates, full 277-tensor active routes, sixteen actual Ranger learning updates, real CPU GradScaler overflow, observed forward/backward/recompute operations, native trimming/RNG, twelve-update populated restart, transaction/failure gates, fake Slurm and an isolated frozen-source import/build. Temporary generated ROOT files exercise actual native preprocessing and two-worker private stream replay. A reduced CPU model exercises the real ROOT train/validation continuation boundary; the S3 probe uses the full candidate. Controller fixtures and generated ROOT data are labelled software fixtures and never stand in for GH200 or official-dataset proof.

The CUDA test is intentionally skipped without an allocated GH200. Actual CUDA dtypes, full batch-512/128-particle backward capacity, GPU/host peaks, scheduler feasibility, official-file continuation and walltime remain mandatory remote checks. Local synthetic metric stress establishes reducer behavior only; Linux process/cgroup memory evidence is still required remotely. See [engineering decisions](IMPLEMENTATION_DECISIONS.md) for numerical and execution adaptations.

Verification recorded on December 11, 2026, using Python 3.10.22, Torch 2.10.0+cpu, Weaver 0.4.17 and NumPy 1.26.4:

- Final complete new suite: **161 passed, 1 skipped**, 305.20 seconds, using the full-suite command above. It includes the complete 5M synthetic CPU reducer stress, actual recomputation-exception recovery, fresh-initialization transactions, retained restart health and a real CPU scaler-overflow history continued from 17 attempted / 16 successful updates. The five warnings were two pinned dependency JIT deprecations and three native CPU pin-memory notices. The skipped test requires an actual allocated GH200.
- Full restart trials retain and compare actual health. The S3 ROOT probe requires independently validated actual/reference health; its reduced CPU fixture explicitly omits that full-model health claim. The final full suite followed the targeted execution/source (22 passed), health/restart/admission (52 passed), generated-ROOT continuation (53 passed) and skipped-learning-attempt restart checks (49 passed).
- Existing reference/shared-infrastructure regressions: **61 passed, 1 skipped**. Command: `.tmp/regression-py310/Scripts/python.exe -B -m pytest tests/test_part_fullscale_training.py tests/test_part_ev_state_compare_model.py tests/test_part_ev_class_template_engine.py tests/test_part_ev_class_template_launcher.py -q --disable-warnings`.
- Subsequent five-day allocation-default change: **49 launcher/continuation/engine tests passed**, 53.90 seconds, with two pinned dependency JIT warnings. Command: `.tmp/regression-py310/Scripts/python.exe -B -m pytest tests/test_part_ev_scalar_vector_launcher.py tests/test_part_ev_scalar_vector_continuation.py tests/test_part_ev_scalar_vector_engine.py -q -ra`. Cases cover independent 120-hour/aggregate ceilings, rejected over-limit requests, the full million-update/50-check segmented budget and complete restart behavior. This follow-up does not establish live Tigris acceptance or a maintenance schedule.
- Both new wrappers use Unix LF line endings and passed Git Bash `bash -n`; the worker's no-argument guard exited 2 without actions. All 38 new Python/test/script files passed AST parsing. The local pinned Weaver/native-attention source guard passed. Candidate/reference counts were respectively 2,472,074/2,327,462. The read-only CLI plan succeeded and created no output directory. No existing tracked source changed.

Early development failures were software adaptation issues: stale native-template CLI/source-fixture assumptions and a trimmer equivalence probe that initially seeded Torch but omitted Python's quantile RNG. These were corrected; neither model equations nor numerical tolerances were relaxed. The final audit added retained health to populated trajectories and preserved actual attempted/skipped learning history when starting those probes. A diagnostic tensor-to-scalar conversion was made explicit with `detach()`. No failed local check remains. The official ROOT/GH200 benchmark and live scheduler/environment feasibility are uncollected coverage, not passed checks or scientific performance results.

## Later Tigris commands — not executed during implementation

First commit the new package, scripts/wrappers, tests and the required research documents; push and pull the same revision into `/home/ryreu/atlas/Fresh_check`. Do not overwrite existing campaigns. Freezing rejects relevant dirty/untracked source, missing dependencies and a reused output. Commit/push/pull are prerequisites, not actions taken by this implementation task.

```bash
cd /home/ryreu/atlas/Fresh_check
EVSV_PY=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python
EVSV_OUT=/home/ryreu/atlas/Fresh_check/checkpoints/part_ev_scalar_vector/sv12_seed101_ampv2_20261212

"$EVSV_PY" -B scripts/submit_part_ev_scalar_vector.py --mode plan \
  --platform tigris --python "$EVSV_PY" --output "$EVSV_OUT"

"$EVSV_PY" -B scripts/submit_part_ev_scalar_vector.py --mode pipeline --reviewed \
  --platform tigris --python "$EVSV_PY" --output "$EVSV_OUT" \
  --data /home/ryreu/atlas/datasets/JetClass --account reu-aisocial \
  --max-train-hours 480 --max-evaluate-hours 24

"$EVSV_PY" -B scripts/submit_part_ev_scalar_vector.py --mode review --output "$EVSV_OUT"
"$EVSV_PY" -B scripts/submit_part_ev_scalar_vector.py --mode status --output "$EVSV_OUT"
```

The reviewed pipeline queues `prepare -> benchmark -> summary -> dispatch` in that invocation. Summary uses `afterany` so failed benchmarks receive a failure report; dispatch depends on successful summary. Dispatch independently reauthenticates raw proof, source/data/environment and actual owned prepare/benchmark allocations, and verifies its own recorded running CPU allocation. A saved green summary or Slurm COMPLETED alone cannot admit production.

After passing S3, dispatch automatically queues exactly one fresh candidate trajectory: `train -> complete -> evaluate -> report` (or an explicitly selected bounded chain). No second manual command is needed. The explicitly selected finite continuation chain has at most eight planned continuations. Its increasing train/validation replay, cold starts, repeated authority audits, all scheduled validations, I/O, interrupted-check allowance and 30% margin enter measured cost. Every real request gets current scheduler test-only validation. The ceilings above are reviewed cost limits, not estimates or clamps. Use larger explicit ceilings before freezing only under appropriate later authorization if needed; infeasible measured work blocks admission.

New launches require **one allocation for the entire measured training run**, with 30% margin and shutdown allowance. The default per-job ceiling is the smaller live partition limit and reviewed aggregate training ceiling. An explicit `--allocation-hours` remains a ceiling, not a shortened request. Over-limit full work fails admission rather than splitting or truncating. Only an explicit initial `--allow-bounded-continuation` choice enables the existing finite chain. Existing frozen launches retain their recorded policies. Live account/QoS/resource feasibility and every benchmark gate remain mandatory.

Checkpoints contain model/buffers/modes/trimmer, full RAdam cache/moments and Lookahead state, scaler, all global/private RNG and continuous stream cursors. Complete state is saved every 1,000 attempted updates, at validation transaction boundaries and on controlled stops. The worker reserves at least 15 minutes before its walltime deadline for a safe commit. Validation selection commits with the restart pointer. Retention preserves two restart generations, their referenced selections and bounded temporary writes. Controlled successors require an authenticated exit-75 commit and continue automatically; unexpected failures or maintenance kills require reviewed recovery from the last committed checkpoint. An abrupt kill can lose uncommitted work. An already committed earlier segment does not replay loaders. Replay and observed lost-tail lower bounds are recorded separately; the exact unlogged hard-kill tail is explicitly unknown. Recovery restores the original optimizer/LR/attempt trajectory and uses input-only loader replay, which can add startup time.

## Recovery commands — require later reviewed execution

```bash
# Resume the same complete state after every old allocation is terminal:
"$EVSV_PY" -B scripts/submit_part_ev_scalar_vector.py --mode resume --reviewed --output "$EVSV_OUT"

# Explicitly adopt an unknown acknowledgement only after inspecting the actual job:
"$EVSV_PY" -B scripts/submit_part_ev_scalar_vector.py --mode reconcile --reviewed \
  --output "$EVSV_OUT" --journal pipeline --phase benchmark --job ACTUAL_JOB_ID

# Finish only missing initial jobs after reconciliation and accounting review:
"$EVSV_PY" -B scripts/submit_part_ev_scalar_vector.py --mode repair --reviewed --output "$EVSV_OUT"

# Finish a known partial production tail; never submit another train root:
"$EVSV_PY" -B scripts/submit_part_ev_scalar_vector.py --mode dispatch --reviewed --output "$EVSV_OUT"
```

For production/resume intents, select the exact `--journal production` or `resume_NNN` and phase. Reconciliation verifies owner, command, output paths and durable intent; it submits nothing. Unknown intents are never blindly retried or assumed absent. Complete chains are idempotent. A corrupt latest restart requires an audited `resume --use-previous --reviewed`; fallback is never automatic and never uses inference-only weights. Reviewed recovery is bounded separately and every GPU allocation appears in reporting cost. Completed training proceeds through the full-completion gate again; complete prediction chunks can be reused only with their original hashes/checkpoint identity.

No remote checks, jobs, environment changes or independent-test reads were performed during implementation. Existing packages, launchers, campaigns and research designs are unchanged.
