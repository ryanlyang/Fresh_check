# Relational graph-template pathway

**GH200 runtime feasibility (reported 2026-12-16):** benchmark **1431309**
completed, but summary **1431310** rejected a projected **745.67-hour** full
allocation against both frozen **480-hour** limits. Production remains blocked.
This is computational infeasibility for the current execution under the declared
budget, not a classification-performance verdict. The original bound needs
roughly **36.6% reduction** with other costs fixed. A subsequent supplied
compiled-solver diagnostic (job **1433621**) passed qualification and reported
**1.165--1.294x** synthetic compute throughput; it does not replace the failed
full-schedule admission. The subsequent supplied
[paired compiled one-/two-GH200 diagnostic](GH200_COMPILED_SCALING_DIAGNOSTIC.md)
(jobs **1433664/1433665**) completed and reports **1.341--1.440x** scaling,
with a worst two-node time of **1.1643 seconds/attempt**. Reusing the original
other costs and margin gives a conditional **18.47-day** allocation calculation;
actual distributed end-to-end feasibility and production admission remain pending.
The [cost record and profiling limits](TIGRIS_RUNTIME_FEASIBILITY_1431309.md)
preserve the supplied evidence. Do not rerun unchanged work or bypass the gate.

**Approved implementation follow-up (2026-12-17):** the isolated
[compiled two-node GH200 pipeline](../part_ev_relational_template_gh200/README.md)
now provides a fresh full benchmark and authenticated automatic dispatch with an
exact 20-day production request. Its actual remote admission remains pending;
the original rejected campaign and the diagnostic evidence remain unchanged.

**Conditional two-GH200 diagnostic (2026-12-16):** the supplied inventory shows
one GH200 per node, so two GPUs require two nodes. The new
[fixed-workload scaling diagnostic](GH200_SCALING_DIAGNOSTIC.md) prepares a
one-node baseline followed by a two-node NCCL/SyncBN probe at global batch 512,
with full-size timing and profiling. It submits diagnostics only and cannot
admit production or estimate a complete training allocation. The original cost
rejection, scientific model and all production gates remain unchanged.

**GH200 allocation-audit follow-up (2026-12-15, job 1425650):** Tigris now uses
the native module/autograd provenance already established on SPORC. It separates
the retained native pair stem and its backward ancestors from the unchanged
strict relational-head bound; whole-model maxima remain reconstructed. Actual
autograd-node observation also preserves backward phases across thread hops.
No DDP-storage exemption is introduced for the single GPU, and no model, dtype,
gradient or tolerance change is made. Fresh source/output and actual GH200
admission are still required. See the
[Tigris follow-up](../part_ev_state_compare/TIGRIS_ADMISSION_FAILURES_20261215.md).

**GH200 log-path follow-up (2026-12-15, job 1430922):** the user supplied
accounting for prepare 1430921 and benchmark 1430922 showing Slurm's exact
submitted `logs/%x_%j.out` / `.err` patterns. The old controller required expanded
names and rejected the preparation allocation during the final audit. Both timing
arms and all 15 correctness families had been recorded; admission remained
incomplete. Allocation authentication and unknown-intent reconciliation now accept
only the exact canonical submitted patterns or their exact job-name/job-ID
expansions. Unique flags and all other ownership, command, dependency, exit and
resource checks remain mandatory. No wildcard matching or path normalization is
used. The known child-ESRCH sampler correction is also applied. Use a fresh
source/output; see the [verification record](IMPLEMENTATION_DECISIONS.md#log-path-follow-up-2026-12-15).

**Full training walltime:** new Tigris pipelines require the complete measured
training recommendation in one allocation, with the unchanged margin. Infeasible
requests block admission. See [policy and guarded pending-pipeline replacement](../part_ev_state_compare/TIGRIS_FULL_WALLTIME_REQUEUE.md).

Independent implementation of [the frozen plan](../part_ev_state_compare/RELATIONAL_GRAPH_TEMPLATE_MATCHING_PLAN.md) and [comparison contract](../part_ev_state_compare/LOCKED_JETCLASS_COMPARISON_CONTRACT.md). This is a late addition to the full all-eight layerwise State-EV reference. No existing campaign is imported as admission evidence.

The native model executes once. Aligned post-trim features and contextual states supply four observed relations. Each of ten class hypotheses uses eight foreground atoms and bounded background, with one coupling paying both node and relation costs. The finite computation is eight proximal updates of 32 attached log sweeps. Complete background moments, distinct-source pairs, within-atom dispersion, finite mass terms, conditional summaries and independent-retrieval contrast are retained. Added parameters: **30,771 / 24 tensors**; total: **2,358,233 / 309 tensors**.

Native/neural AMP remains FP16 with FP32 masters and the unchanged scaler. Directions, budgets, node costs and log solver use FP32; relation contractions and summary reductions use explicitly scoped FP64. The output projection is FP32. Eight pure outer checkpoints and a separate readout checkpoint retain finite-program gradients. There are no stored event couplings or alternate inference paths.

Milestones are separate: S1 local queue-ready software; S2 actual remote preflight; S3 measured preparation/GH200 admission; S4 full training before evaluation; S5 complete matching predictions before reporting. Local tests cannot pass S2/S3. No GH200 execution, remote checks, environment modifications or submissions are part of this implementation task.

**Local S1 verification: 212 passed, one GH200-only skip.** Existing native/identity/unary regressions: 80 passed, two CUDA-only skips. Actual S2/S3 remains pending. Full commands, coverage, corrected interim failures and limitations are in the [verification record](IMPLEMENTATION_DECISIONS.md).

The locked production recipe is seed 101, original train/validation information and streams, CE only, Ranger and its attempted-index LR, batch 512, 1,000,000 attempted updates and 50 checks of 1.28M events. Final evaluation uses the accuracy-selected checkpoint on all 5M validation events. Independent test data stays sealed. Extra full control trainings are absent.

## Later Tigris use

The disposable `seam_tails` fixture is shared with SPORC. Following benchmark
22227314, its zero-energy inputs now zero the entire four-vector, and energy
tails rescale complete timelike vectors over `1e-12` to `1e6`. The former
energy-only edits produced invalid native rapidities and FP32 pair-mass
overflow at `1e30`; they remain negative rejection tests. This is a declared
positive-fixture domain correction, not a change to real inputs or model
arithmetic. All four maximum-shape cases and their backward/health/runtime
gates remain required. See the [causal evidence and scope](../part_ev_relational_template_sporc/README.md).
Frozen campaigns are unchanged; fresh GH200 admission is still required.

Commit the remaining candidate changes (package, scripts, wrappers, tests and documentation), push, then pull that exact revision into `/home/ryreu/atlas/Fresh_check`. Submission refuses relevant dirty/uncommitted source; an interim commit alone is insufficient. Use the existing aarch64 environment; do not install or modify it. A fresh output is mandatory.

```bash
cd /home/ryreu/atlas/Fresh_check
PY=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python
OUT="$PWD/checkpoints/part_ev_relational_template/relational_gh200_s101_v1"
"$PY" -B scripts/submit_part_ev_relational_template.py --mode plan --output "$OUT"
# Only under later execution authorization: performs actual S2 preflight.
"$PY" -B scripts/submit_part_ev_relational_template.py --mode pipeline --reviewed --platform tigris --output "$OUT"
"$PY" -B scripts/submit_part_ev_relational_template.py --mode status --output "$OUT"
"$PY" -B scripts/submit_part_ev_relational_template.py --mode review --output "$OUT"
```

The pipeline queues `prepare -> benchmark -> summary -> dispatch` together. Summary runs after any benchmark termination and fails if evidence is incomplete. The already queued dispatcher independently reconstructs raw evidence and authenticates owned accounting before submitting exactly one candidate chain: training (or explicitly selected bounded continuations), completion gate, evaluation, reporting. No second manual command is needed after admission. There is no native/unary full training task.

Measured requests must fit actual live limits; they are never truncated. New pipelines require the full measured schedule in one allocation, with unchanged safety margins. Preflight resolves the smaller live partition limit and reviewed aggregate ceiling (normally 480 hours). An explicit allocation cap does not permit shortening or splitting the request: infeasible full work blocks admission. At most eight planned continuations remain available only with an explicit initial `--allow-bounded-continuation` choice. Existing frozen policies and reviewed terminal recovery remain unchanged.

```bash
# After reviewing terminal accounting and committed full state:
"$PY" -B scripts/submit_part_ev_relational_template.py --mode resume --reviewed --output "$OUT"
# Only for explicitly reviewed corrupt-latest rollback:
"$PY" -B scripts/submit_part_ev_relational_template.py --mode resume --reviewed --use-previous --output "$OUT"
# An unknown sbatch acknowledgement must be reconciled from owned accounting:
"$PY" -B scripts/submit_part_ev_relational_template.py --mode reconcile --reviewed --output "$OUT" --journal pipeline --phase benchmark --job VERIFIED_JOB_ID
# A known partial initial chain may then have its verified missing tail repaired:
"$PY" -B scripts/submit_part_ev_relational_template.py --mode repair --reviewed --output "$OUT"
```

Resume restores full Ranger/Lookahead/scaler, modes/trimmer, global/private RNG, attempted/successful/skipped clocks, continuous loader cursors and transactional validation/selection. Loader replay performs no optimization. Two authenticated restart generations and their selected references are retained. Unknown or concurrent/partial submission authority blocks blind retries. No cancellation command is provided.

Actual GH200 AMP and recomputation, ROOT replay, full-shape transient GPU/host peaks, complete timing/I/O/metrics, durable storage, scheduler accounting and live request feasibility remain S2/S3 requirements. Published results cannot establish a win under this recipe in advance. See [implementation decisions](IMPLEMENTATION_DECISIONS.md) for corrections and local verification status.
