# Recent JetClass experiment findings, 2026-12-16

**The recovered results do not establish a large or uniformly better successor
to full layerwise State-EV. Some completed methods show small positive
single-seed accuracy differences, with class-dependent rejection tradeoffs.
Unfinished runs and failed evaluations remain unresolved scientific outcomes.**

This record covers November 25–December 16 inclusive (America/New_York), with
older reference results retained for context. It replaces neither the original
[handoff](ARCHITECTURE_RESEARCH_HANDOFF.md) nor the
[locked comparison contract](LOCKED_JETCLASS_COMPARISON_CONTRACT.md). The handoff's
unknown outcomes should now be read alongside the completed results recovered here.
No model/training-pipeline code, campaign, environment, job, training recipe or checkpoint policy was
changed to produce this record. No model/checkpoint tensors, prediction arrays,
dataset events or independent test data were opened. No evaluation was run.

## Evidence preserved and verification scope

The Tigris `research_history_20261216_tigris_v2` collection, timestamped
2026-12-17T01:34:37Z, captured **5,355 metadata files**, 801,397,854 uncompressed
bytes, with zero capture warnings. The downloaded compressed bundle is
71,818,602 bytes. Its three expected artifact checksums passed locally, and every
archived member's path, length and SHA256 matched the 5,355-entry inventory.
SPORC accounting/current-queue metadata was also downloaded; both recorded
scheduler commands returned success. Its local SHA256 is recorded in the JSON
companion; a separately pasted remote SPORC checksum was not supplied.

Both controller snapshots are read-only accounting evidence, not live scheduler
queries at the time of future cleanup. Together they contain **387 allocations
ending inside the window** (157 Tigris, 230 SPORC), **28 queued jobs**, and metadata
from **172 checkpoint campaign roots**. Allocation completions are not a count
of scientific experiments: preparations, benchmarks, summaries, dispatchers,
evaluations and diagnostics each have their own job records.

The 63 extracted result records include duplicate report/metrics appearances and
reused historical controls. The review identifies **12 recent completed full-5M
evaluations**, **2 recent completed trainings without captured final metrics**, and
**11 recent unfinished validation curves**. Other older evaluations and all 65
archived curves remain in the machine-readable record as context. A recent
metadata timestamp is an inclusion aid; controller End times, not run-directory
names, establish recorded job completion dates. Absence from retained accounting
is not proof a job never ran.

For the reference and each of the 12 completed recent evaluations, the stored
metadata agrees on 1,000,000 attempts, 50 checks numbered 1–50 at 20,000-attempt
intervals, first-maximum checkpoint selection, selected checkpoint identity,
5,000,000 evaluation jets and 500,000 jets per class. These are **metadata
consistency checks**, not fresh training/checkpoint/prediction authentication or
reconstruction of the admission proof. Full raw metadata, hashes, recipes,
runtime descriptions and every rejection operating point are preserved.

Local backup: `C:\Users\22rya\ComputerScience\CERN\research_metadata`.
Keep the original `v1` partial snapshot and the verified `v2` bundle. The v1
coverage problem and correction are documented in the
[storage audit](RECENT_RUNS_AND_STORAGE_AUDIT_20261216.md).

## Reference and completed scientific results

The recovered reference full-5M validation accuracy is **86.27508%**, from
`checkpoints/part_ev_rejection_eval/rejection_launchfix_20261112T174214Z/report.json`,
model `state`. Its checkpoint hash
`7a7144390742fbf9c3584b9d66c850d7800a39632882c9e2966de567b98ceeab`
matches the selected check-49 identity in the full all-eight noncompact
`part_ev_layerwise_ddp/layerwise_2g_20261029T162243Z` training record. That run used
two A100s/SyncBatchNorm, seed 101, Ranger and the full schedule.

Its **86.31508% selection maximum** and **86.26430% check-50 accuracy** are
training-time 1.28M-jet checks. They must not be substituted for its full-5M score.
Likewise, the separately named `SELECTED_STATE_EV_LAYERWISE` result in the older
seven-model campaign is a selected-relations variant, not this all-eight reference.

The following are descriptive differences from that historical full-5M result,
in percentage points. The table order groups experiments; it is not a statistical
ranking. Every listed row has stored full-schedule completion metadata and uses
its accuracy-selected checkpoint for its reported evaluation metrics.


| Method | Execution | Objective | Selected check | Selection max % | Full-5M accuracy % | Delta pp |
| --- | --- | --- | --- | --- | --- | --- |
| [State-conditioned bias](STATE_CONDITIONED_ATTENTION_BIAS_PLAN.md) | 2 A100 / SyncBN | CE | 49 | 86.32977 | 86.30912 | +0.03404 |
| [Direct pair readout](DIRECT_PAIR_CLASSIFIER_READOUT_PLAN.md) | 2 A100 / SyncBN | CE | 46 | 86.31633 | 86.28946 | +0.01438 |
| [Evolving pair memory](EVOLVING_PAIR_MEMORY_PLAN.md) | 2 A100 / SyncBN | CE | 49 | 86.32797 | 86.28330 | +0.00822 |
| [Class-hypothesis readout](CLASS_HYPOTHESIS_REASONING_PLAN.md) | 2 A100 / SyncBN | CE | 49 | 86.33039 | 86.29882 | +0.02374 |
| [Coordinated transport](GLOBALLY_COORDINATED_ATTENTION_PLAN.md) | 2 A100 / SyncBN | CE | 49 | 86.32023 | 86.28162 | +0.00654 |
| [Selective depth routing](SELECTIVE_DEPTH_ROUTING_PLAN.md) | 2 A100 / SyncBN | CE | 49 | 86.30867 | 86.26032 | -0.01476 |
| [Multiscale local-global](MULTISCALE_LOCAL_GLOBAL_PLAN.md) | 1 GH200 / BN | CE | 49 | 86.33977 | 86.28656 | +0.01148 |
| [Persistent global workspace](PERSISTENT_GLOBAL_WORKSPACE_PLAN.md) | 1 GH200 / BN | CE | 45 | 86.30102 | 86.26948 | -0.00560 |
| [Orthogonal learned modes](MULTIPLE_LEARNED_MODES_PLAN.md) | 1 GH200 / BN | CE | 45 | 86.30047 | 86.26148 | -0.01360 |
| [Per-jet adaptive regression](PER_JET_ADAPTIVE_REGRESSION_PLAN.md) | 1 GH200 / BN | CE | 45 | 86.28547 | 86.25616 | -0.01892 |
| [Specialized FFN experts](SPECIALIZED_FFN_EXPERTS_PLAN.md) | 1 GH200 / BN | CE + balancing | 49 | 86.33570 | 86.27736 | +0.00228 |
| [Masked predictive Fast256](MASKED_PREDICTIVE_TRAINING_PLAN.md) | 1 GH200 / BN | CE + masked prediction | 46 | 86.27992 | 86.26570 | -0.00938 |


The strongest recorded accuracy among these rows is state-conditioned bias,
**+0.03404 pp** above the historical full-5M reference; class-hypothesis readout is
**+0.02374 pp**. These are small observed single-seed differences, not established
reproducible gains. The two-A100 rows are closer in execution to the reference,
but identical seeds and nominal recipes do not substitute for a complete matched
source/data/loader/runtime audit. GH200 rows differ in normalization, trimming
populations, loader/runtime execution and numerical behavior from that reference.
A compatible matched GH200 reference and seed-to-seed confirmation are not
established by this review. No new control or confirmation training was performed.

The historical FFN experiment includes router balancing with alpha=0.001; the
masked experiment uses masked latent prediction and a momentum teacher. Their
scores are retained as results under their original contracts, **not CE-only
architecture comparisons under the current locked contract**. No new auxiliary
objective is authorized by their inclusion. Supporting source/configuration:
[FFN design](SPECIALIZED_FFN_EXPERTS_PLAN.md),
[masked design](MASKED_PREDICTIVE_TRAINING_PLAN.md).

Mechanisms and exact campaign/run/checkpoint identities are in the JSON/CSV
companions. In brief: the bias, memory and pair-readout studies change how pair
state influences routing or classification; workspace and multiscale studies
change global/scale organization; class hypotheses, transport, depth routing,
orthogonal modes and per-jet regression test different ways of structuring
reasoning or adaptation. Similar names across corrected campaigns do not make
their source, numerical policy or execution histories interchangeable.

## Class-wise QCD rejection

The table gives stored background rejection, `QCD_total / QCD_accepted`, at the
locked main signal efficiencies. All populations have 500,000 QCD jets. Values
are rounded only for display; the CSV preserves counts, thresholds, achieved
efficiencies and available uncertainty intervals. **Hqql uses 99% and Tbl 99.5%;
the other seven signals use 50%.** All entries for a model use the same selected
checkpoint as its accuracy.

The legacy reference report supplies only R30/R50 for Hqql and Tbl, so its main
high-efficiency comparisons for those two classes are **missing**, not zero,
infinite or interchangeable with R50. Its supplementary R50 has zero accepted
QCD for those channels and reports null rejection, which is finite-sample
censoring rather than a precise infinite measurement. Preserve its evaluation
artifacts until the missing main-point evidence is resolved through a separately
authorized action; this review does not open prediction payloads or rerun evaluation.


| Method | Hbb | Hcc | Hgg | H4q | Hqql @99% | Zqq | Wqq | Tbqq | Tbl @99.5% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Historical reference | 15,625.0 | 4,587.2 | 123.1 | 2,049.2 | -- | 404.2 | 553.1 | 35,714.3 | -- |
| State-conditioned bias | 15,625.0 | 4,310.3 | 124.5 | 2,024.3 | 5,319.1 | 413.9 | 557.4 | 33,333.3 | 18,518.5 |
| Direct pair readout | 13,888.9 | 4,504.5 | 125.9 | 2,016.1 | 5,555.6 | 418.1 | 554.9 | 33,333.3 | 17,857.1 |
| Evolving pair memory | 15,151.5 | 4,587.2 | 124.8 | 2,057.6 | 4,902.0 | 414.3 | 558.0 | 35,714.3 | 16,666.7 |
| Class-hypothesis readout | 15,625.0 | 4,504.5 | 123.5 | 2,040.8 | 5,050.5 | 416.7 | 560.5 | 33,333.3 | 17,857.1 |
| Coordinated transport | 14,705.9 | 4,273.5 | 123.2 | 1,945.5 | 5,208.3 | 416.7 | 549.5 | 35,714.3 | 16,666.7 |
| Selective depth routing | 16,129.0 | 4,201.7 | 123.6 | 1,968.5 | 5,154.6 | 406.8 | 551.9 | 38,461.5 | 18,518.5 |
| Multiscale local-global | 15,151.5 | 4,902.0 | 124.0 | 1,923.1 | 5,154.6 | 414.6 | 563.7 | 38,461.5 | 20,000.0 |
| Persistent global workspace | 14,285.7 | 4,347.8 | 123.6 | 1,945.5 | 5,263.2 | 413.6 | 559.9 | 35,714.3 | 20,833.3 |
| Orthogonal learned modes | 16,129.0 | 4,347.8 | 123.8 | 2,057.6 | 5,263.2 | 407.5 | 554.9 | 26,315.8 | 16,666.7 |
| Per-jet adaptive regression | 13,513.5 | 4,504.5 | 122.3 | 1,960.8 | 5,208.3 | 401.0 | 555.6 | 41,666.7 | 20,000.0 |
| Specialized FFN experts | 13,513.5 | 4,347.8 | 123.2 | 2,049.2 | 5,050.5 | 406.5 | 563.7 | 38,461.5 | 18,518.5 |
| Masked predictive Fast256 | 13,513.5 | 4,201.7 | 123.9 | 1,915.7 | 4,950.5 | 403.9 | 558.0 | 33,333.3 | 19,230.8 |


There is no across-the-board rejection winner in the seven directly comparable
main channels. For example, state-conditioned bias raises recorded Hgg, Zqq and
Wqq rejection, lowers Hcc, H4q and Tbqq rejection, and ties Hbb. Class-hypothesis
readout likewise has mixed directions. Multiscale improves several channels but
reduces Hbb and H4q rejection. These descriptive tradeoffs should be retained
rather than collapsed into a post-hoc composite score.

Rare-background statistics matter: reference Hbb R50 is 15,625 from **32**
accepted QCD jets; class-hypothesis readout also accepts 32. Small count changes
can produce apparently large rejection ratios. Available counting and
signal-threshold intervals are preserved where reported, but do not represent
seed-to-seed uncertainty or a paired significance test. Missing intervals remain
missing; no uncertainty values or p-values were invented. Both stored OVO and OVR
macro AUC fields are preserved separately, not relabeled or averaged.

## Completed training with unresolved evaluation

These methods reached the full recorded training schedule, but their final
evaluations failed at the scheduler level and no full-5M metric artifact was
captured. They must not be described as final scientific failures.


| Method / campaign suffix | Selected check | Selection maximum % | Recorded evaluation outcome |
| --- | --- | --- | --- |
| Support-aware aggregation / support_parityfix_20261121T052407Z | 49 | 86.29297 | 1258592 FAILED; no final metrics |
| Triangle-aware updates / triangles_profilefix_20261122T203522Z | 46 | 86.27914 | 1258607 FAILED; no final metrics |


Training jobs 1258591 and 1258606 completed; their markers and curves record
1M attempts/50 checks. Keep the selected checkpoints and evaluation dependencies.
The cause of the evaluation failures is not established by scheduler state alone.

## Unfinished scientific runs

These are the last committed curves in the snapshot. Best-through-cutoff values
are descriptive; different rows have different exposure. The final column uses
the historical reference's best through the same check cutoff, not its all-50
maximum, and still carries the execution/comparability qualifications above.
No unfinished row is assigned a final classification outcome.


| Method | Committed check cutoff | Best selection accuracy % | Historical same-cutoff delta pp |
| --- | --- | --- | --- |
| Decay hypotheses / Tigris follow-up | 35 | 85.90023 | -0.08523 |
| Reference frames / SPORC | 39 | 86.16844 | -0.01242 |
| Shower grammar / SPORC | 24 | 85.81063 | +0.04141 |
| Many-body / SPORC | 30 | 85.81820 | -0.06930 |
| Unary class templates / SPORC | 43 | 86.24367 | -0.01328 |
| Decay hypotheses / SPORC | 40 | 86.18102 | -0.02117 |
| Many-body / original Tigris | 24 | 85.73109 | -0.03812 |
| Common origin / original Tigris | 14 | 85.52469 | -0.02813 |
| Common origin / SPORC | 35 | 85.94352 | -0.04195 |
| Soft radiation / SPORC | 40 | 86.18492 | -0.01727 |
| Reference frames / original Tigris | 30 | 85.92375 | +0.03625 |


The SPORC grammar run **22219153 was RUNNING** in the queue snapshot. SPORC
template 22219114, frames 22219526, many-body 22220052, origin 22220095 and
radiation 22220225 had FAILED terminal training records on December 16; decay
22212534 failed on December 15. Tigris decay 1364692 and origin 1372944 have
NODE_FAIL records; original Tigris frames 1371312 and many-body 1371325 were
CANCELLED. These states describe execution, not the unobserved completed-model
performance. Preserve restart/selected evidence until a deliberate decision about
resume versus retirement. The snapshots do not establish the detailed failure
cause for each job.

Other attempts without a captured validation curve, such as the cancelled
original Tigris class-template job 1371369, retain unknown scientific outcomes in
the allocation/campaign ledgers. Eleven counts available unfinished curves, not
every implementation or submission attempt.

## Current four directions and other live dependencies

The four new Tigris directions still have no completed production classification
results in this snapshot. Their admission and diagnostic histories are retained
in the raw archive and scheduler ledger, including unsuccessful numerical,
restart, allocation-audit and feasibility attempts. Those failures are not
scientific rejections of the architectural hypotheses.


| Campaign | Current job / snapshot state | Protected relative path |
| --- | --- | --- |
| Tigris forest | 1431355 PENDING | `checkpoints/part_ev_latent_forest/forest_gh200_s101_hostsamplerfix1` |
| Tigris scalar/vector | 1431485 PENDING | `checkpoints/part_ev_scalar_vector/scalar_vector_s101_overflow_logpathfix1` |
| Tigris particle-field stem classifier | 1431685 PENDING | `checkpoints/part_ev_particle_field_stem_classifier/stem_classifier_fp32_s101_inferenceaudit1` |
| Tigris relational solver diagnostic | 1432347 PENDING; no production admission | `diagnostics/relational_solver_efficiency_1431309_v2` and `checkpoints/part_ev_relational_template/relational_template_s101_logpathfix1` |
| SPORC scalar/vector | 22231778 PENDING | `checkpoints/part_ev_scalar_vector_sporc/scalar_vector_2a100_s101_singlealloc1` |
| SPORC particle-field | 22231987 PENDING | `checkpoints/part_ev_particle_field_sporc/particle_field_2a100_s101_cooperativefix1` |
| SPORC forest | 22232013 PENDING | `checkpoints/part_ev_latent_forest_sporc/forest_2a100_s101_pairviewfix1` |
| SPORC grammar | 22219153 RUNNING | `checkpoints/part_ev_frontier_sporc/grammar_cachefix_20261208T080712Z` |


Each pending training pipeline also has dependent completion/evaluation/report
jobs. Keep the full source closure, raw admission proof banks and selected/resume
generations, not just the shell script. Keep both relational scaling and solver
efficiency diagnostic directories, including the v1 preflight-failure evidence.
The Tigris particle-field stem-classifier and SPORC particle-field campaigns have
different registered variant names; their results must not later be silently
merged as one experiment. Nothing has been cancelled or resubmitted here.

## Storage decisions supported so far

The evidence backup is now off the cluster home and locally checksum-verified.
It makes a future cleanup review possible; **it is not authorization to remove
all artifacts outside the four Tigris directories**. The additional SPORC work,
unresolved evaluations, reference evidence and potentially resumable prefixes
are real dependencies.

- Do not delete the 8.4G frontier family wholesale: its repaired grammar campaign
  is live and its other campaigns contain unfinished scientific results.
- Do not delete the 4.5G scalar/vector SPORC family wholesale: `singlealloc1` has
  a pending production chain. Earlier failed benchmark-only campaigns can be
  reviewed individually after their actual sizes and dependencies are checked.
- Keep final selected weights and validation prediction artifacts, especially
  the reference's unresolved Hqql/Tbl main-point evidence and the support/triangle
  evaluation dependencies. Metadata alone cannot recreate them.
- Preserve the 149G dataset area, live environments and frozen sources. Review
  package download archives separately from extracted packages/environment files.
  The earlier 11K pip cache offers no useful savings.

The next useful inventory is exact file/subdirectory sizes inside obsolete
benchmark campaigns and package-download caches. Do not promise savings from
rounded family totals or add overlapping parent/child sizes. Fresh queue/path
checks and a concrete allowlist are still needed before any deletion command.

## Durable companion records

- [Machine-readable findings](research_history_20261216/findings.json): complete
  metrics, recipe/runtime context, checkpoint identities, metadata consistency
  checks, all archived curves and source hashes.
- [Completed-result table](research_history_20261216/completed_results.csv).
- [Every stored class-wise rejection point](research_history_20261216/classwise_rejection.csv),
  including QCD counts, achieved signal efficiencies and available intervals.
- [Unfinished curves](research_history_20261216/unfinished_curves.csv) and
  [training complete without final metrics](research_history_20261216/training_complete_without_evaluation.csv).
- [387 ended allocations](research_history_20261216/scheduler_jobs.csv),
  [28 queued jobs](research_history_20261216/queued_jobs.csv), and
  [172 campaign inventory rows](research_history_20261216/campaign_inventory.csv).

The original verbatim metadata bundle is the evidence source; these companions
organize rather than replace it. Preserve the bundle, its checksum manifest and
this record together. No deletion has been performed.

