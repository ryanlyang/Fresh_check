# Recent-run record and storage audit, 2026-12-16

**The downloaded v2 archive and all 5,355 member hashes have been verified.
Results and both controller snapshots are documented. Exact cleanup-candidate
size/dependency review remains pending; no deletion has been performed.**
Before reviewing cleanup, preserve what was tried, its training exposure and
reported results, and whether an absent result reflects unfinished work,
an engineering failure or an unknown outcome. The requested three-week window
is **2026-11-25 through 2026-12-16 inclusive**, in America/New_York time.

This note records the user's disk/queue inventory, the pasted first collection
overview, the successful v2 collection summary and the metadata collector. The
archived metadata has now been reviewed locally. No checkpoint, prediction or
dataset payload has been opened.
SSH authentication from the agent session remains unavailable. No remote job,
environment, dataset, checkpoint or campaign has been changed.

## What the supplied evidence establishes

The latest Tigris queue contains three admitted production pipelines and one
pending relational diagnostic. Their downstream completion/evaluation/reporting
jobs being queued does not mean those stages have finished.

| Direction | Current job | Evidence and status | Protected campaign or diagnostic |
| --- | --- | --- | --- |
| Latent forest | 1431355 training | Pending; completion/evaluation/report jobs 1431356–1431358 depend on it. No final performance result supplied. | `checkpoints/part_ev_latent_forest/forest_gh200_s101_hostsamplerfix1` |
| Scalar/four-vector | 1431485 training | Pending; completion/evaluation/report jobs 1431486–1431488 depend on it. No final performance result supplied. | `checkpoints/part_ev_scalar_vector/scalar_vector_s101_overflow_logpathfix1` |
| Particle–field stem classifier | 1431685 training | Preparation 1431584, benchmark 1431585, summary 1431586 and dispatch 1431587 completed; training and jobs 1431686–1431688 remain pending. This is operational admission, not a classification result. | `checkpoints/part_ev_particle_field_stem_classifier/stem_classifier_fp32_s101_inferenceaudit1` |
| Relational graph template | 1432347 diagnostic | Pending. Original benchmark 1431309 completed but summary 1431310 failed admission. One-/two-GH200 synthetic diagnostics 1431666/1431667 completed without authorizing training. Production remains unadmitted. | `checkpoints/part_ev_relational_template/relational_template_s101_logpathfix1`; both relational diagnostic v2 directories |

The relational scaling summaries report 1.21–1.29× compute speedup with two
GH200s, approximately 34.80 GiB allocated on one versus 17.46 GiB per rank on two,
passing recorded active-gradient/overflow checks and no skips after warmup.
These are synthetic fixed-512×128 CE/Ranger compute measurements, excluding
loader, validation and I/O. They are neither final-training feasibility admission
nor evidence of classification performance. Keep their raw reports.

Historical context: the handoff records **86.3151%** as the full layerwise
State-EV seed-101 two-A100/SyncBN **training-time selection maximum**, at check 49;
check 50 was 86.2643%. These are not full-5M validation scores or independent-test
scores, and do not establish a matched single-GH200 comparison. Whether recent
completed alternatives outperform the reference remains to be established from
compatible stored results. See the [handoff](ARCHITECTURE_RESEARCH_HANDOFF.md)
and [locked contract](LOCKED_JETCLASS_COMPARISON_CONTRACT.md).

## Collect the existing records

### First collection: captured evidence, incomplete coverage

The user supplied the generated overview collected at
`2026-12-17T01:26:52Z` (December 16 locally). Its three artifact checksums passed.
It captured **1,910 metadata files and 18 model records**, with **3,445 warnings**.
The model count includes duplicate appearances in a report and a metrics file;
it does not mean 18 distinct new architectural experiments.

The pasted warning list identifies the complete warning breakdown:

| Category | Count | Meaning |
| --- | ---: | --- |
| Total metadata byte cap | 3,442 | The collector reached its original 256 MiB uncompressed limit; subsequent metadata was omitted. Alphabetical capture let bulky operational records crowd out later scientific results. |
| Per-file byte cap | 2 | A 34,493,822-byte modes benchmark and 76,883,183-byte particle-field diagnostic exceeded the original 32 MiB/file limit. |
| Standalone diagnostic discovery | 1 | `diagnostics/scalar_vector_22222490_22224052.json` was incorrectly treated as a directory discovery root. |

These are collector coverage problems, not evidence that the runs, checkpoints
or scientific mechanisms failed. Keep `research_history_20261216_tigris_v1`
intact as a partial record. Passing archive checksums verifies captured bytes,
not that every required source artifact was captured.

The overview already reports these candidate full-5M validation accuracies:
FFN experts 86.2774%, class hypothesis 86.2988%, transport 86.2816%, orthogonal
modes 86.2615%, masked-predictive fast256 86.2657%, and multiscale 86.2866%.
Their stored completion markers claim 1M attempts and 50 validation checks.
These values have not been recomputed or checkpoint-audited. Training-recipe,
runtime and objective compatibility still require review; the full layerwise
reference's corresponding full-5M result is absent from this partial overview.
No full-validation improvement relative to that reference can yet be computed.

Some recorded **selection** maxima are slightly above the historical 86.3151%
selection maximum: multiscale 86.3398%, FFN experts 86.3357%, class hypothesis
86.3304% and transport 86.3202%. This is descriptive single-seed evidence with
small differences, not proof of an architectural improvement or independent-test
performance. The unfinished curve prefixes in the overview remain separate from
completed runs. Full class-wise rejection results await archive review.

The corrected collector prioritizes scientific reports, validation metrics,
per-check curves and completion metadata before bulky benchmarks/diagnostics.
Its bounded defaults are now 128 MiB/file and 2 GiB total uncompressed metadata,
with the same 4 GiB free-space reserve. It captures standalone diagnostic JSON,
streams archive hashing, and summarizes warning categories while retaining every
warning in `history.json`. A budget error still marks capture incomplete; no
warning is reclassified as success. These changes affect only this archive tool.

### Second collection: remote metadata capture completed

The user supplied the successful summary for
`diagnostics/research_history_20261216_tigris_v2`:

- 5,355 captured metadata files and 63 result records. Records can include
  duplicate appearances of a model in reports and metrics files; this is not a
  count of distinct experiments.
- Zero warnings and an empty warning-category mapping.
- `metadata_capture_complete_within_scope=true` and `scheduler_complete=true`.
- 801,397,854 bytes of uncompressed captured metadata. This is not the measured
  size of the compressed archive or its download.
- `cleanup_authorized=false` remains in force.

The v2 summary resolves the v1 byte-cap omissions within the collector's declared
metadata scope. It does not authenticate checkpoint/prediction payloads, replace
SPORC accounting or establish a matched scientific comparison. Download all four
v2 artifacts to `C:\Users\22rya\ComputerScience\CERN\research_metadata`, verify
their checksums locally, and review the complete results before cleanup. Keep
v1 intact as the earlier partial snapshot.

**Completed follow-up:** the downloaded compressed bundle is 71,818,602 bytes.
All three expected artifact hashes and every archived member's path, length and
SHA256 matched. SPORC scheduler metadata was downloaded too; both controller
captures report successful accounting/queue queries. The consolidated
[research findings](RECENT_EXPERIMENT_RESULTS_20261216.md) and
[machine-readable companion](research_history_20261216/findings.json) document
12 completed recent evaluations, two completed trainings without final metrics,
11 unfinished curves and 387 ended allocations. The historical full-5M reference
accuracy was recovered as 86.27508%, distinct from its 86.31508% selection maximum.

The SPORC queue adds three pending candidate chains and the running grammar
campaign. In particular, preserve `scalar_vector_2a100_s101_singlealloc1`,
`particle_field_2a100_s101_cooperativefix1`, `forest_2a100_s101_pairviewfix1`, and
`part_ev_frontier_sporc/grammar_cachefix_20261208T080712Z` in addition to the Tigris
paths above. Preserve reference evaluation artifacts: its archived report lacks
the main Hqql-99%/Tbl-99.5% rejection points. No cleanup helper has been applied.

The new [collector](../scripts/collect_part_ev_research_history.py) uses only
Python's standard library. It reads allowlisted JSON/Markdown metadata from
`checkpoints/part_*` and the four directions' named diagnostic directories.
Older reference metadata is included as context because a run can start outside
the window and finish inside it, and reports can reuse older controls.

It preserves report/configuration/source-manifest bytes, SHA256 identities,
complete available per-check validation curves, training completion and
continuation bookkeeping, selected-checkpoint identities, aggregate evaluation
metrics and every stored class-wise rejection result. It does not recompute
metrics, load checkpoint tensors or prediction arrays, read dataset events,
import campaign code, invoke admission/evaluation, or modify source snapshots.
Explicit test-output paths/aggregate labels are excluded from development
comparisons. Missing/oversized/unstable/unreadable metadata and invalid stored
content hashes are recorded as warnings. Payload authenticity and scientific
comparability require a separate review; a self-consistent JSON hash is not a
checkpoint audit.

After copying the collector from this workspace to the same relative path in
the Tigris checkout, run in the existing Tigris shell:

```bash
cd /home/ryreu/atlas/Fresh_check
python3 -B scripts/collect_part_ev_research_history.py \
  --since 2026-11-25 --until 2026-12-17 \
  --controller-label tigris \
  --output /home/ryreu/atlas/Fresh_check/diagnostics/research_history_20261216_tigris_v2
```

This creates a new directory and refuses to overwrite one. Use a new suffix for
a subsequent collection; retain the original. Outputs are:

- `OVERVIEW.md`: stored evaluation results, separate selection-curve summaries,
  training/operational outcomes, jobs ending in the window and coverage warnings.
- `history.json`: full extracted metrics, curves, provenance, raw scheduler
  output, queued-job paths, limitations and a hashed file inventory.
- `metadata.tar.gz`: verbatim captured metadata; no checkpoint/prediction arrays,
  datasets, source trees, proof banks or large training logs.
- `SHA256SUMS`: checksums of those three artifacts. Preserve all four together.

Metadata reads are capped at 128 MiB/file and 2 GiB total uncompressed metadata,
with a 4 GiB free-space reserve. Scientific result files are collected first.
`metadata_capture_complete_within_scope` is false if any warning remains; this
is a metadata-scope statement, not a payload audit or cleanup authorization.
Files can change while jobs run; a stable read of each file is not an
atomic campaign snapshot. Recollect after active runs finish if necessary.
The collector always records `cleanup_authorized=false`.

One bounded `sacct` query captures user allocations for the explicit interval;
actual **End** times determine the recently ended list, including jobs started
earlier. `squeue` captures current dependencies separately. Job steps are omitted
to avoid double-counting, and no per-job RPC loop is used. These choices follow
the [SchedMD accounting documentation](https://slurm.schedmd.com/sacct.html).
Only the contacted controller is covered; retention gaps and missing reports
remain unknown rather than becoming scientific failures.

The Ceph home appears shared with SPORC. Its active jobs and recent accounting
must also be collected before any SPORC artifacts become cleanup candidates.
From **sporcsubmit**, after the same collector is available there:

```bash
cd /home/ryreu/atlas/Fresh_check
python3 -B scripts/collect_part_ev_research_history.py \
  --since 2026-11-25 --until 2026-12-17 \
  --controller-label sporc --accounting-only \
  --output /home/ryreu/atlas/Fresh_check/diagnostics/research_history_20261216_sporc_v1
```

Review the generated overview plus `history.json` and `scheduler.json`, then
write the consolidated research findings. Separate completed full-schedule/full
validation results, completed training awaiting evaluation, preliminary prefixes,
diagnostics, engineering/admission failures and missing evidence. Keep accuracy,
OVO/OVR AUC and the complete rejection vector tied to the same selected
checkpoint and population. Do not rank across unequal exposure, different
objectives or historical runtime differences without explicit qualification.
Existing independent-test results, if encountered, cannot guide new tuning.

Before deleting any artifact, copy the archive and consolidated findings to
storage outside `/home/ryreu`, verify their checksums there, and check that
completion/selection/provenance evidence is sufficient. The metadata archive is
not a substitute for weights needed for future reproduction or reevaluation.

## Storage candidates to investigate after preservation

The supplied `du`/`df` output reports approximately 239G used of 256G, with 18G
available. Figures below use that output's rounded units. Parent/child sizes
overlap and must not be added together.

| Area | Reported size | Current disposition |
| --- | ---: | --- |
| JetClass datasets | 149G | Preserve; not a cleanup target. |
| Fresh_check checkpoints | 61G | Review individual obsolete artifacts only after results/dependency preservation. |
| `part_ev_frontier_sporc` | 8.4G | Largest campaign family to review; includes original and repaired campaigns. Results and SPORC dependencies pending. |
| `part_ev_scalar_vector_sporc` | 4.5G | Several admission/restart/debug campaigns; distinguish obsolete probes from needed evidence. No blanket deletion. |
| `part_selected_production` | 3.5G | Older selected-model evidence; preserve until reference/reuse review. |
| `part_ev_ideas_sporc` / `part_ev_readouts_sporc` | 2.7G / 2.4G | May contain recent scientific results or running SPORC dependencies; inventory first. |
| Miniconda / Miniforge package caches | 6.4G / 1.6G | The subsequent download-only dry runs found no removable archives. Keep extracted package files/live environments; these totals are not cleanup savings. |
| CUDA `ComputeCache` | 2.0G | Potential regenerable cache; review active/pending compiler work and ownership first. |
| Hugging Face cache | 1.6G | Check other projects' dependencies; unrelated work is not disposable by default. |
| pip cache | 11K | Negligible; no useful savings. |

Keep the four campaigns in the first table **in full**, their queued shell/source
dependencies, all reference/control sources and selected checkpoints, current
resume generations, environments and datasets. In particular, production
reconstructs benchmark admission evidence again: completed dispatch does not make
its raw proof banks disposable. Retain relational scaling and efficiency
diagnostics, including the v1 preflight-failure record.

No existing cleanup helper has been applied. A later cleanup decision must name
exact paths, verified dependencies, what remains reproducible, and measured
recoverable bytes. Recording an experiment's score alone does not make all its
weights, predictions, provenance or source disposable.

## First cleanup batch prepared, not applied

The user supplied a deeper `du` breakdown. Superseded probe directories, rather
than single enormous files, account for a substantial share of checkpoint space.
A fixed first batch of 13 retired probe roots totals roughly 10 GiB in rounded
directory sizes. The [cleanup procedure](RETIRED_BENCHMARK_PROBE_CLEANUP_20261216.md)
names all groups and documents the consequence: exact replay of their old debug
benchmarks is retired when the tensor fixtures are removed.

The new helper considers only regular, singly linked `.pt`/`.pth`/`.npz`/`.npy`
files in those exact retired `probes` roots. It preserves metadata, source,
directories and all production/scientific checkpoints. Its receipt binds 88
retained metadata-file hashes to the verified v2 archive. Current queries of both
clusters, frozen source dependency scans, immutable preview identities and
whole-batch preflight are required before removal. Unknown/failed queue or source
checks block removal. Actual eligible byte totals await the remote preview.
No cleanup command has been applied by the agent.
