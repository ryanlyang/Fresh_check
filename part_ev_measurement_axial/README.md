# Particle/measurement axial transformer

**Optional direct training.** See the [20-day Tigris commands and caveats](../part_ev_tigris_direct/README.md) for the explicit `--skip-benchmark` exception on a fresh output. The benchmark requirements and measured scheduling below describe the default route. Existing dispatchers remain independent and may also launch training.

Independent implementation of [the scientific plan](../part_ev_state_compare/PARTICLE_MEASUREMENT_AXIAL_TRANSFORMER_PLAN.md). One seed-101 candidate with no additional full control training. The fourth benchmark completed candidate timing and failed during the disposable reference model's precision audit. The [corrected tracing](IMPLEMENTATION_DECISIONS.md#precision-audit-after-benchmark-1433711) requires a fresh GH200 benchmark for admission.

The model has eight stages of four persistent width-64 measurement banks. Every stage performs family attention, same-family particle attention with shared physical bias/EV/contextual State-EV, then four FFNs. Valid-only native pair BatchNorm runs once per forward. Families fuse only at the final boundary; both native class blocks remain. Construction verifies 2,539,618 parameters, 595 tensors and 12 BN modules. Native inputs, CE/Ranger/LR, batch 512, 1M attempted updates and 50 validation checks remain locked.

Implementation decisions and corrections are in [IMPLEMENTATION_DECISIONS.md](IMPLEMENTATION_DECISIONS.md). Engineering feasibility and classification gains on GH200 remain unproven. CPU evidence is not CUDA admission.

## Readiness and workflow

The implementation has passed the local model, independent mathematics, learning, restart, transaction, submission and frozen-source checks described below. The final regression receipt records the completed suite. This is **S1 benchmark queue-ready software**, conditional on committing/synchronizing its relevant source before using the frozen controller. Remote-only environment/account/QoS/storage, actual ROOT/two-worker replay, native CUDA overflow/AMP,512×128 memory and measured end-to-end feasibility remain substantive pending S2/S3 gates.

The initial pipeline is `prepare -> benchmark -> summary -> dispatch`, with dispatch **queued initially**. Summary and dispatcher independently reconstruct raw numerical/state evidence and owned accounting. Only then does dispatch submit exactly one fresh candidate training or a finite serial continuation chain, followed by full-completion gate, full5M validation evaluation and reporting. Failed/missing admission cannot start production. Neither a short completed allocation nor an incomplete validation population authorizes completed results.

Periodic full checkpoints are written every1000 attempts, before/after validation and at controlled stops. Recovery preserves complete Ranger/RAdam/cache/Lookahead/scaler, BN, RNG, trimmer, private generators and consumed/next stream fingerprints. No optimizer/LR/budget reset. Unexpected failures halt the automatic continuation chain for reviewed recovery; no blind duplicate submission or cancellation occurs.

## Tigris commands

The axial benchmark requests **3 hours** on one GH200. The worker stops at the earlier of 9,900 seconds of benchmark work or 15 minutes before the Slurm end time. Startup and verification can reduce usable time. An incomplete benchmark blocks production. The three-hour limit applies only to the benchmark. Existing submissions retain their frozen source and separately scheduled walltime.

First commit and synchronize the new package, its two scripts/two wrappers and the axial plan into the Tigris checkout. The controller refuses dirty or uncommitted relevant executable source. Preserve unrelated edits. Use the specified existing environment; this setup performs no installation.

```bash
cd /home/ryreu/atlas/Fresh_check
AXIAL_PY=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python
AXIAL_RUN=$PWD/checkpoints/part_ev_measurement_axial/axial_s101_v5
```

Production walltime comes from the benchmark's measured full-training projection, including the declared safety margin and shutdown allowance. The commands below impose **no optional per-job walltime cap**: omit `--allocation-hours`. If the measured full run fits one permitted allocation, dispatch requests that duration even when it exceeds five or ten days. Actual account/partition/QoS limits still apply. If those require segmentation, admission selects the smallest feasible continuation chain, at most nine allocations, preserving one complete training trajectory.

An explicit reviewed aggregate training resource ceiling is still required. The example below permits up to **960 total requested training GPU-hours**, including reviewed recovery requests; benchmark/evaluation have separate budgets. This is a total resource ceiling, not a per-job walltime or runtime prediction. Choose a different reviewed aggregate ceiling before initial submission if needed. A projection beyond that ceiling fails admission rather than shortening training or silently increasing the authorized resources.

Read-only plan (on Tigris, also inspects the existing interpreter and current account/QoS):

```bash
"$AXIAL_PY" -B scripts/submit_part_ev_measurement_axial.py --mode plan \
  --platform tigris --output "$AXIAL_RUN" --max-train-hours 960
```

Queue the whole initial pipeline **once**, when authorized:

```bash
"$AXIAL_PY" -B scripts/submit_part_ev_measurement_axial.py --mode pipeline \
  --platform tigris --output "$AXIAL_RUN" --max-train-hours 960 --reviewed
```

`pipeline` additionally verifies storage, live allocation limits, submitted-job headroom and scheduler `--test-only` feasibility for the initial requests before freezing source or submitting jobs. These S2 checks cannot establish the benchmark-derived production feasibility required at S3.

The default account is `reu-aisocial`; the current account/partition default QoS is resolved and authenticated. If it is ambiguous, provide the actual `--qos NAME` during initial plan/pipeline; no QoS name is guessed. Native official data defaults to `/home/ryreu/atlas/datasets/JetClass`. Allocation boundaries never shorten the 1M-attempt trajectory. An explicit `--allocation-hours HOURS` remains available only when a deliberately shorter per-job ceiling is wanted.

Review and status use the frozen source automatically:

```bash
"$AXIAL_PY" -B scripts/submit_part_ev_measurement_axial.py --mode review --output "$AXIAL_RUN"
"$AXIAL_PY" -B scripts/submit_part_ev_measurement_axial.py --mode status --output "$AXIAL_RUN"
```

`review` performs substantive CPU reconstruction and can take time; before a complete benchmark it returns a non-admitted result. `status` reads metadata/logs and does not pretend to reauthenticate admission. No second dispatch command is needed after a passing initial pipeline.

Reviewed recovery, only after existing jobs are terminal and state has been inspected:

```bash
"$AXIAL_PY" -B scripts/submit_part_ev_measurement_axial.py --mode resume --output "$AXIAL_RUN" --reviewed
```

An unknown submission acknowledgement is retained as unknown and requires exact owned-job reconciliation; do not launch the pipeline again with another output to bypass it. `--mode repair` handles a reviewed missing initial tail; `--mode reconcile --journal PREFIX --phase PHASE --job JOBID --reviewed` authenticates a specific unknown intent without submitting anything. A reviewed `--use-previous` rollback is explicit and records the lost tail.

## Local verification

Run only the independent setup's tests:

```powershell
$AxialTests = Get-ChildItem tests/test_part_ev_measurement_axial_*.py | ForEach-Object FullName
& .tmp/regression-py310/Scripts/python.exe -m pytest @AxialTests -q
```

The local environment is Python 3.10, PyTorch 2.10.0+cpu and Weaver 0.4.17; no CUDA device is available. Verification includes:

Final regression on 2026-12-17: **64 passed, 2 warnings, no failures or skips**, in304.72 seconds. The local JUnit receipt is `.tmp/measurement_axial_final.xml`; it is a local verification record, never an S3 admission marker. The frozen-closure check also executes candidate and untouched-reference forward/backward paths with the live checkout absent.

Walltime follow-up: **18 scheduler/source tests passed** in17.74 seconds (`.tmp/measurement_axial_walltime.xml`). They cover the uncapped CLI default and hypothetical single-allocation benchmark recommendations longer than ten days, alongside the retained live-limit, submission and frozen-source checks. These mocked scheduler limits are not claims about current Tigris policy; no remote checks or jobs were run.

- All eight stages and final readout against independent explicit FP64 equations, including all595 parameter derivatives; a65-particle proof crosses query32 boundaries. Separate primitive gradchecks/finite differences cover both axes. The FP32/FP64 gradient bank includes lengths3,7,128, all849 named tensor/QKV-weight-slice/EV-State-head units and supplied input gradients.
- Exact native parameter retention, final-only family fusion, cross-family influence, controls, valid-pair BN equations, masks/holes/wrapped padding, permutations, duplicates, singleton/small jets, input extremes and actual stochastic nested-checkpoint parity. The queued benchmark also retains/reconstructs raw structural witnesses.
- Fixed CE/Ranger learning:16 successful updates lowered the diagnostic loss from2.2598703 to1.8059069, comparing both weight states with identical final BN buffers. This is a synthetic trainability check, not a classification result. Four populated12-success trajectories cover uninterrupted/repeat/disk/split restoration and Lookahead synchronization. A full candidate production-loop fixture executes batch512 updates, stops, reloads disk state and continues.
- Transaction crash injection, incomplete/forged completion and evaluation rejection, first-tie selection, two-generation retention, bounded canonical I/O proofs, continuation ledgers and resource ceilings. Fake scheduler tests cover prequeued dispatch, one production root, unknown acknowledgements, partial submissions, locking and actual-allocation identity checks. No real scheduler command is run by those fixtures.
- A real isolated temporary Git snapshot imports the entire transitive runtime/controller closure with the live checkout absent; modified frozen source and dirty relevant source are rejected. Both Bash wrappers pass syntax checking; Python modules/scripts compile.

Initial local failures exposed malformed NumPy RNG exception handling and an unclear missing-completion error; both were corrected. One test incorrectly queried LR outside the1M-attempt budget; it now checks rejection. Numerical fixture comparisons were corrected to reuse identical native FP32 geometry across roles, and input-gradient fixtures now create independent leaf tensors. No scientific tolerance or training rule was relaxed.

Tigris preparation job1433635 failed before data inspection because the initial pin used the Windows CRLF YAML hash while the frozen Git archive contains LF. This was reproduced locally at the same preparation guard. The corrected validator accepts only the two exact, verified line-ending forms of the unchanged native YAML and records the actual frozen-byte identity. Both the live CLI preflight and Git-archive freeze now validate it. The earlier source-closure test had not exercised this guard; regression coverage now includes both Git line-ending modes, preparation's actual guard, content-change rejection and exact post-preparation byte binding.

YAML-fix verification: **22 scheduler/source tests passed** in26.12 seconds (`.tmp/measurement_axial_yaml_fix.xml`); the final **7 source tests passed** in19.31 seconds (`.tmp/measurement_axial_yaml_source_final.xml`), including rejection of a changed committed YAML before creating an output. Python compilation passed. No remote checks, jobs, environment changes or test-data reads were performed during this fix.

### Retry after CPU preparation exhausted host memory

Slurm reported `OUT_OF_MEMORY` after 20 minutes 35 seconds. The old input audit could load two million padded training events for a 4,096-jet check. The new audit uses the first official file per class in each split and still checks 4,096 training and 4,096 validation jets. Preparation still verifies the headers and hashes of all 1,050 files. Linux preparation logs include each phase and the process peak resident memory in `peak_rss_kib`. The CPU request remains 16 GiB. The benchmark and production retain the complete native streams.

The subsequent `axial_s101_v3` run reached the benchmark. Preserve the failed runs and their frozen source. No training checkpoint exists to resume after a preparation failure.

**42 targeted local tests passed.** Five preparation tests covered native Weaver reads, full preparation and reload on a synthetic hard-linked 1,050-file inventory, a separate dense 128-particle fixture and failure handling. The Windows pytest process peaked at 981.2 MiB. The synthetic files used three constituents per event. Remote launcher, runtime identity and storage checks were substituted for that test. The other 37 tests covered numerical evidence, checkpoint I/O, source freezing and submission, including rejection of incorrect benchmark checkpoint positions. Local receipts are `.tmp/measurement_axial_prepare_memory.xml` and `.tmp/measurement_axial_retry_gates.xml`. Actual Tigris preparation memory still requires measurement.

### Retry after the AMP gradient failure

Job 1433676 failed the scale-one gradient comparison at 2.110 times its limit. The [diagnosis and revised execution](IMPLEMENTATION_DECISIONS.md#edge-projection-after-benchmark-1433676) document the CPU reproduction and fixed bias-free edge factorization. A parameter-gradient failure now identifies the fixture, tensor or slice, precision comparison and numerical discrepancy. The original AMP v1 fixtures and thresholds still apply.

**82 local tests passed** across the three runs recorded in `.tmp/measurement_axial_v4_{cpu,edge,pipeline}.xml`. The four new CPU autocast tests cover all 16 forward fixtures, three gradient fixtures with 849 units each against FP32 and FP64, input gradients, an injected failing tensor and the CPU admission guard. The largest parameter-unit ratio was 0.37101 or less. A separate synthetic CPU FP16 diagnostic matched checkpointed and eager gradients, RNG and BN handling, then completed 16 successful Ranger updates in 16 attempts at scale 65,536 with all 595 parameter tensors active. These checks cannot certify CUDA execution or the three-hour runtime.

### Retry after the control precision audit failure

The `axial_s101_v4` benchmark (1433711) recorded the candidate arm, then failed on the first audited control update. The audit now observes native attention output projections through their parent modules and detects autograd work in a fresh Python context. An early check of backward and checkpoint traces runs before the long timing windows. Admission still reconstructs the complete evidence.

Preserve v4 and its failed record. A benchmark retry needs a new committed snapshot and unused output, such as `axial_s101_v5` above. The standard pipeline can launch a separate full training after admission. Check for a direct campaign before using it. An existing direct candidate run does not execute the disposable control or the benchmark trace checks.
