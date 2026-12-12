# Locked JetClass comparison contract for architecture research

Recorded 2026-12-10. Companion: [research history and evidence](ARCHITECTURE_RESEARCH_HANDOFF.md).

The experiment asks whether a new architectural mechanism improves classification accuracy and class-wise QCD rejection under the same full JetClass training and evaluation protocol. It does not ask which combination of architecture, optimizer tuning, extra data and extra training achieves the highest score.

Full, noncompact, all-eight layerwise State-EV ParT is the strong reference. It need not be the candidate's backbone. A replacement can change message passing, latent representation, normalization inside the model, depth, readout or computational structure when those changes define the scientific hypothesis. Preserve the data interface and training contract; do not impose native ParT blocks on a proposal whose point is to replace them.

This document governs the next research round. It does not modify any historical experiment, authorize new production/control jobs, or retroactively declare old protocol differences fair comparisons.

## Fixed data and information budget

| Item | Locked requirement |
| --- | --- |
| Task | The same ten-class JetClass classification problem. |
| Class order | QCD, Hbb, Hcc, Hgg, H4q, Hqql, Zqq, Wqq, Tbqq, Tbl. |
| Training population | Official 100,000,000-jet training pool and the same verified files/split membership. |
| Validation population | Official 5,000,000 jets; retain the established training-time validation procedure. |
| Test population | Official 20,000,000 jets, reserved from new development use; see historical-use caveat below. |
| Input tensors | Native pf_points, pf_features, pf_vectors and pf_mask only. |
| Shapes before native trimming | Points [B,2,128], features [B,17,128], four-vectors [B,4,128], mask [B,1,128]. |
| Preprocessing | The same JetClass_full.yaml transformations, scales, clipping, masks, constituent order and retention policy. |
| Padding and capacity | Official Weaver wrap padding for particle tensors, constant mask padding, maximum 128 real retained constituents. Padding is not extra evidence. |
| Sampling | Existing continuous training stream, seed/file/shard/loader rules and fetch policy. No extra resampling, class reweighting, harder-example replay, curriculum or validation-to-training transfer. |
| Supervision | The existing ten class labels for training only. No ancestry, origin, colour, teacher-model, tracking-truth or other extra targets. |

Native features include processed kinematics, charge/particle identity, tanh-transformed impact parameters and clipped error fields. Preserve these observations as supplied. A candidate may derive geometry, statistics or latent structure from these same available inputs; it may not silently access unsaturated raw branches, full track covariance, truth records, additional constituents or separate detector information.

The YAML's observer list is not an authorized extension of the model input: do not feed jet substructure observables or other observer branches simply because the loader can expose them. Learned channels are not physical four-vectors. Mask wrapped copies in new reductions, and do not claim information recovery by inverting clipped/saturated transformations.

Source of truth: [native input YAML](../particle_transformer/data/JetClass/JetClass_full.yaml). Data integrity can be checked from approved metadata/hashes without reading independent test events.

## Fixed training recipe

| Item | Locked value or behavior |
| --- | --- |
| Initialization | Fresh from scratch; initial screening seed 101. No donor/benchmark weights, pretraining, distillation or warm-start fine-tuning. |
| Global training batch | 512 real jets per attempted update. Default target is one GH200, local batch 512. |
| Exposure budget | 1,000,000 attempted updates, nominally 512,000,000 training-jet exposures from the same 100M pool. |
| Validation frequency | Exactly 50 checks, after each 20,000 attempted updates. |
| Events per training-time check | 1,280,000 from the same separate continuous validation stream. |
| Main training objective | Unweighted ten-class cross-entropy on the model logits. |
| Optimizer | Reference Weaver RAdam plus Lookahead, using the repository's complete-state Ranger wrapper. |
| RAdam settings | Betas (0.95, 0.999), epsilon 1e-5, weight decay 0. |
| Lookahead settings | k=6 successful optimizer steps, alpha=0.5; preserve actual reference step-counter behavior under AMP skips. |
| Learning rate | Start 1e-3; multiply by 0.01^(1/15) at each reference milestone, ending at 1e-5. No warmup/cosine replacement. |
| LR milestones | Reference epochs 35 through 49 inclusive, where epoch=floor(zero-indexed attempted-update index/20,000). First decay is at index 700,000. |
| Schedule clock | Attempted-update position, including skipped attempts; not successful-step count, walltime or a restarted local segment counter. |
| Gradient clipping | None. Do not introduce clipping to rescue a candidate. |
| Training precision | Existing FP16 autocast, FP32 master parameters and GradScaler. Explicitly declared numerically sensitive new reductions/solves may use FP32/FP64. |
| Validation and final inference | Existing FP32 evaluation policy. No silent alternative inference precision. |
| Early stopping | Disabled; finish the full update/check budget. |
| Reference software | Weaver-core 0.4.17 and source-verified native components; frozen actual dependency versions and source closure. |

The label "50 epochs" in legacy metadata means 50 reporting intervals, not 50 complete passes through 100M jets. There are nominally 5.12 training-pool exposures, not 50. Actual successful optimization and AMP-skipped attempts must be reported separately; do not compensate for skipped attempts by extending training beyond the frozen budget. Excessive skips or unhealthy gradients are admission failures, not permission to change the optimizer or precision recipe.

Use the exact [reference RECIPE and learning_rate implementation](../part_ev_fullscale/protocol.py), [Ranger arithmetic and full state](../part_ev_fullscale/optimizer.py), and the audited single-GH200 stream/execution specialization, for example [reference-frame configuration recipe](../part_ev_reference_frames/config.py) and [runtime](../part_ev_reference_frames/runtime.py). Do not choose the optional AdamW recipe merely because that code also exists in the repository.

Default Tigris execution uses native single-GPU BatchNorm where the reference has BatchNorm, its native SequenceTrimmer, two loader workers, fetch_step 0.01, continuous streams, TF32 disabled and cuDNN benchmarking disabled. Preserve loader/private-generator initialization and replay semantics. A replacement's internal normalization is an architectural choice to declare, not a reason to alter the baseline or input normalization.

## Allowed architectural changes and prohibited shortcuts

Allowed scientific changes include a new interaction operator, latent representation, structured inference programme, physically meaningful representation derived from existing inputs, classifier architecture or complete replacement backbone. Internal branches, experts or latent modes within one jointly trained network are allowed when they constitute the proposed mechanism; they are not independent trained-model ensembles.

Architecture-specific widths, ranks, iteration counts, connectivity, normalization and initialization must be declared and justified before the production comparison. A new architecture does not need byte-identical initialization to a different architecture. When native modules are retained, preserve their initial weights/RNG where intended and test that claim rather than assuming it. Avoid an unreported architecture-specific hyperparameter search.

The following are not allowed by default:

- Changing LR, milestones, warmup, optimizer family, betas, epsilon, weight decay, parameter-group multipliers or clipping.
- More update attempts, a different batch, extra data, pretraining, separately optimized inner-loop training steps, repeated gradient updates on the same batch or extra training stages.
- Extra learned teachers, masked-predictive/distillation objectives, balancing/contrastive/reconstruction losses, new loss weights, class weights, label smoothing, focal losses or rejection-targeted training. A fixed differentiable computation inside the forward graph is allowed; an additional optimization objective is a different experiment.
- New data augmentations or multiple augmented forward views introduced to increase training signal/exposure, beyond unchanged native trimming behavior.
- Selecting seed, checkpoint, class-specific branch, ensemble members or hyperparameters using test outcomes or whichever metric looks favorable.
- Averaging independently trained models, test-time augmentation or repeated stochastic inference to gain accuracy without declaring a different protocol.
- Using true labels to choose an inference path, adapting parameters across evaluation jets, or carrying an evaluation memory bank from earlier labelled/unlabelled test examples.

Older expert and masked-predictive experiments had explicitly different auxiliary objectives. They remain valid historical experiments under their own contracts, but do not authorize carrying those objective changes into this round.

If a proposal fundamentally needs an exception, state it clearly and ask for an explicitly separate experiment before implementing it. Do not describe the exception as an engineering necessity and quietly retain the headline matched-comparison claim. Under this contract, the initial shortlist should work with CE and the fixed optimizer/schedule.

## Capacity and computational fairness

Equal data and optimizer exposure do not imply equal parameters, FLOPs, latency or training cost. There is no invented requirement that every candidate have exactly 2,327,462 parameters, but simply scaling width/depth or duplicating full backbones is not a sufficient scientific hypothesis.

For each proposed candidate, state the total/trainable/deployed parameter counts where known; the number of backbone/solver passes; forward/backward/recomputation complexity; maximum-length activation memory; real-data training throughput; inference cost; and projected full-schedule cost. Distinguish measured values, algebraic estimates and unknowns. Do not estimate runtime from parameter count alone or promise numerical gains.

Target one Tigris GH200 per independent experiment. If a method is infeasible under that resource and fixed recipe, report the constraint. Do not silently shorten the sequence, remove State-EV blocks from a claimed addition, reduce the batch, detach gradients, shrink its mathematical mechanism or understate the required walltime. A deliberately different architecture can have a different backbone, but must be named and evaluated as that architecture, not called the unchanged full State-EV addition.

Capacity-/compute-matched controls, extra seeds and mechanism ablations can strengthen interpretation, but full additional trainings require explicit authorization. Cheap mathematical fixtures and disposable correctness/timing probes are not full control trainings. No candidate gets extra full training or tuning silently because it looks promising.

## Locked checkpoint selection and evaluation

1. Select the highest training-time validation accuracy and retain the first checkpoint on an exact tie. No rejection-based or per-class retrospective selection.
2. Use that same selected checkpoint for accuracy, AUC, confusion patterns and every predeclared rejection operating point. Do not take the best epoch independently for each metric.
3. Final routine evaluation covers the balanced full 5M validation population. It overlaps selection data and is not an independent test result.
4. Keep the official 20M test population out of new architecture, hyperparameter, candidate and checkpoint selection. Final test evaluation requires a separately frozen protocol and authorization; the current work must not open it.
5. For unfinished runs, compare common completed-check cutoffs and full curves. Best-through-cutoff maxima may be shown descriptively, not as statistical proof or comparisons at unequal exposure. Do not change the scheduled validation population or frequency for a candidate.

The baseline and candidates must use the same metric implementation and conventions. Report accuracy differences in percentage points. Report the reference macro AUC definitions explicitly, including OVR versus OVO; do not silently switch one for the other.

For each signal s against QCD, rank by logit_s minus logit_QCD, equivalently the monotone score p_s/(p_s+p_QCD). Rejection is 1/QCD acceptance at the frozen target signal efficiency. The established main working points are:

| Signal classes | Target signal efficiency |
| --- | ---: |
| Hbb, Hcc, Hgg, H4q, Zqq, Wqq, Tbqq | 0.50 |
| Hqql | 0.99 |
| Tbl | 0.995 |

Supplementary R30 or all-class R50 must be declared and identically applied, not substituted after seeing which presentation favors a method. Preserve the reference finite-sample threshold/tie policy, score direction and population accounting; no shard-average ROC replacement. Report passing counts and achieved signal efficiencies. A rejection improvement is a relative ratio, not an accuracy percentage-point change. Zero accepted QCD jets imply limited finite-sample information, not a precisely measured infinite rejection. State uncertainty and whether signal-threshold uncertainty is included.

Do not cherry-pick channels or invent a combined accuracy/rejection score after seeing outcomes. A candidate can help one class and hurt another; report the complete declared vector. Claims of reproducible improvement require matched-seed confirmation, not treating 50 validation checks as 50 independent experiments.

Historical caveat: an older small-data study already reported aggregate results on this official test release. Preserve the no-new-test-development boundary, disclose that history in eventual reporting, and do not claim globally pristine test independence or open new test payloads to resolve the handoff. The historical aggregate scores and current validation scores are different populations/protocols, not one leaderboard.

## Matched reference and claim strength

The full LW reference is defined by [model.py](model.py), not by a compact, last-four, selected-relations or similarly named variant. Historical seed-101 two-A100/SyncBatchNorm best validation accuracy was 86.3151%; that is not an interchangeable matched GH200 control or a test score.

A compatible completed single-GH200 reference may be reused after auditing source/model definition, data/preprocessing, loader/trim behavior, initialization, optimizer/LR, attempted exposure, AMP/BN behavior, validation stream/selection, completion and evaluation policy. One appropriately matched control may serve several candidates. Do not launch fresh controls automatically: if no compatible reference is available, either obtain approval for one or qualify the comparison as historical/cross-runtime. Lack of a new control is not permission to claim isolated architectural causality.

Changing from two A100s to one GH200 preserves the nominal global batch but changes distributed normalization, trimming populations, streams and numerical execution. The user's impression that performance was similar does not establish exact equivalence. Compare on the same platform where evidence permits, and disclose residual differences rather than silently revising the old controls.

## Operational requirements for later implementation

At the current handoff stage, research only is authorized. Later implementation should provide:

```text
independent frozen source and outputs
  -> CPU preparation
  -> actual one-GH200 benchmark
  -> authenticated evidence-based admission
  -> dependent dispatch queued in the initial pipeline
  -> exactly one candidate production train
  -> full-completion gate
  -> evaluation and reporting
```

Dispatch must authenticate and independently recheck raw correctness, active gradients, numerical health, full-capacity memory, complete restart behavior and measured end-to-end runtime. Neither Slurm COMPLETED nor an editable green summary authorizes production. Failures or ambiguous/partial submissions must not silently create another chain.

Benchmarks use disposable state. Production starts fresh seed 101, not from benchmark learning. Runtime estimates include loading, backward, solver/geometry work, recomputation, validation, cold startup/replay, checkpoint/evaluation I/O and a declared margin, checked against live platform limits.

Allocation walltime is separate from the full scientific budget. Shorter allocations can be used only with verified complete-state continuation and bounded storage. Continue the same attempted-update position, Ranger/RAdam moments and Lookahead slow weights/counter, scaler, model buffers, global/private RNG, loader/shard/cursor and trimmer state. Transactionally commit validation/selection. Replay without optimizer steps; do not reset LR or count replay as new optimization. An incomplete run cannot unlock final evaluation merely by exiting successfully.

Serialization and immediate restoration must be exact. Later floating-point trajectories use declared, justified numerical bounds while training/data counters and discrete state remain exact. Method-specific recomputed health observations require explicit policies, complete raw evidence and independent health validation; never loosen all comparisons to avoid a failed diagnostic. See the [scoped covariance example](../part_ev_readouts_sporc/COVARIANCE_CONTINUATION_POLICY.md).

Do not overwrite old snapshots, edit active campaigns, cancel jobs, modify RC environments, delete checkpoints or duplicate datasets. Preserve current SPORC/Tigris work. Additional control trainings, migrations and queue changes need their own authorization.

## Required output from the new research chat

Before listing finalists, establish what our current evidence supports and what remains unknown using the companion handoff. Inspect related implementations and primary research so existing slots, transport, covariance, regression, tree inference or multi-particle ideas are not merely renamed.

For each finalist, provide the limitation addressed; concrete computation; addition/replacement/joint-architecture classification; reason it might improve accuracy and rejection under this exact recipe; distinction from our experiments and prior art; novelty limitations; trainability and one-GH200 feasibility; likely failure modes; and a decisive mechanism-testing ablation. Rank the shortlist, separating engineering confidence from confidence in gains. Do not invent expected numerical improvements.

Do not write implementation plans, implement code or submit jobs at this research stage. Propose candidates that fit this contract; flag exceptions explicitly instead of making a more favorable comparison.

## Audited source anchors

Checkout inspected: aa346970fcdc2661eb47effbcc424e6be5d69285. These byte hashes identify the files inspected for this handoff; they do not replace a future dependency-complete snapshot or certify any remote campaign.

| Source | SHA256 |
| --- | --- |
| part_ev_fullscale/protocol.py | 84e2fe6d068575725b586c30ecb8d67f2a9f1c18036aae72c0db8c944832daa4 |
| particle_transformer/data/JetClass/JetClass_full.yaml | ed1c4a48aad82ad39d5d853d3def55885088cc6b18d56074c301fe0be11c7f50 |
| part_ev_state_compare/model.py | ddab6997bdfc080714fad20357856c8595b3fff3b9239fe0f21870e8450a63be |

Changes to frozen recipe fields require a versioned, explicitly approved experiment. A same-math implementation optimization requires independent value/gradient/restart evidence, not a claim that matching the Python interface proves equivalence. The candidate's mechanism is what may change; the comparison rules may not move after results appear.
