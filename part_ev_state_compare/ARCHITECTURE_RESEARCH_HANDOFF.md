# JetClass architecture research history and handoff

Recorded 2026-12-10. Read this together with [the locked comparison contract](LOCKED_JETCLASS_COMPARISON_CONTRACT.md).

The next research task is to find genuinely different architectural mechanisms for better JetClass classification and class-wise QCD rejection. Full layerwise State-EV ParT is the strong working reference, not a compulsory starting architecture. Additions, replacements and jointly trained parallel pathways are eligible; changing the training recipe to obtain an easier comparison is not.

The evidence supports continuing architectural research, but not declaring every previous extension unsuccessful. Several additions showed small or mixed differences in the available validation prefixes. Many later experiments are still running, have only engineering evidence, or have no final metrics in this handoff. The new chat should explore broadly before selecting ideas, not recycle these mechanisms under different names.

## Evidence categories and interpretation

| Category | What it establishes |
| --- | --- |
| Archived completed evaluation | A result for its stated data, training protocol, seeds and evaluation population; not automatically transferable to the current protocol. |
| Completed validation history | The recorded development trajectory and checkpoint-selection result; not independent-test performance. |
| Preliminary validation prefix | Performance through the stated common cutoff; not the eventual outcome. |
| Operational evidence | A benchmark, admission, dispatch or training job reached a stated stage; not a classification gain. |
| Engineering failure | An implementation or admission condition failed. This does not establish that the scientific mechanism is ineffective. |
| Unknown outcome | The necessary numerical results are not available here. This does not mean that the run failed or that results do not exist remotely. |

Scheduler states below are last supplied observations, not a live queue query. The repository contains no local current-campaign checkpoint tree from which to reconstruct all final scores. Earlier attachment extracts and posted accounting/queue records therefore supplement the source documents. Numerical extracts are reproduced below so another chat does not need access to the old conversation to interpret them.

## What the reference already computes

The native baseline is standard ParT with 17 particle features, four-vectors, angular points, masks and at most 128 retained constituents. Its standard physics-pair encoding contributes attention bias.

Ordinary EdgeValue also sends the attention-weighted pair embedding through a value-message projection. Full State-EV adds nonlinear receiver-state, sender-state and pair-conditioned messages in every particle block. The layerwise reference uses eight width-128 particle blocks, eight heads, rank-32 State-EV throughout, a shared width-64 pair stem with eight independent final bias heads, and two native class-attention blocks. It has 2,327,462 parameters, compared with 2,143,486 for native ParT and 2,209,022 for ordinary EV.

Layerwise does not mean eight independent full pair encoders. Later contextual particle states already contain information from other constituents: State-EV is not restricted to statistically independent pairs or purely second-order functions. The optimized implementation uses query chunks and activation checkpointing without intentionally changing that scientific mechanism.

Sources: [model assembly](model.py), [native ParT and EV](../part_ev_fullscale/model.py), [state and moment mechanisms](../part_ev_message_study/model.py), [optimized State-EV](../part_ev_state_speed/model.py).

## Completed historical evidence

### Earlier small-data EdgeValue study

The archived paper material reports a completed three-seed experiment with 1M balanced training jets, 125k selection-validation jets and evaluation on the official 20M test population. It used AdamW, effective batch 128, BF16 training, a planned 40-epoch warmup/cosine schedule and early stopping. This is a different experiment from the current full-data Ranger programme.

| Configuration | Test accuracy in percent, mean and sample SD over three seeds |
| --- | ---: |
| Standard shared-bias ParT | 82.819 +/- 0.100 |
| Standard layerwise-bias ParT | 82.859 +/- 0.055 |
| Standard shared-bias ParT plus ordinary EV | 83.474 +/- 0.047 |
| Standard layerwise-bias ParT plus ordinary EV | 83.438 +/- 0.052 |
| Selected relations, shared bias, no EV | 83.219 +/- 0.061 |
| Selected relations, layerwise bias, no EV | 83.513 +/- 0.092 |
| Selected relations, shared bias, ordinary EV | 83.604 +/- 0.023 |
| Selected relations, layerwise bias, ordinary EV | 83.847 +/- 0.042 |

Selected relations in this study add PT, TRACK and REGION pair descriptors. These rows are not State-EV results.

The unrounded archived contrasts show ordinary EV improving accuracy by 0.6548267 percentage points with shared bias and 0.5787183 with layerwise bias, positive for all three matched seeds in each case. The paper reports higher mean benchmark rejection for all nine signal classes in both EV comparisons. For shared bias, examples at 50% signal efficiency include H4q, 665.0 to 813.5, and Hbb, 5271 to 5674. These are point estimates under the older protocol, not guarantees for full-data State-EV.

Layerwise bias alone was not a consistent improvement with standard features: the mean change without EV was about +0.040 pp, while with EV it was about -0.036 pp; neither ordering held across all seeds. Shared-versus-layerwise paths also differed in trimming and pair-normalization handling, so this is not a clean bias-sharing-only contrast. Likewise, the study was not universally parameter- or compute-matched.

Useful inference: routing pair information into message content has substantive precedent in our own results; simply making the pair bias layerwise does not universally help. Selected descriptors also helped in this older setting, but that does not establish a full-data State-EV gain.

Sources: [experimental setup](<../paper_write/EdgeValue_Paper(1)/sections/experimental_setup.tex>), [results](<../paper_write/EdgeValue_Paper(1)/sections/results.tex>), [complete overview table](<../paper_write/EdgeValue_Paper(1)/tables/overview.tex>), [archived aggregate metrics and provenance](<../paper_write/EdgeValue_Paper(1)/data/derived_metrics.json>).

These already-produced aggregate reports are historical evidence. No test events, prediction payloads or new test evaluations were opened to prepare this handoff. The official test release has been used historically; do not describe it as globally never inspected across the entire research programme.

### Full-data historical ParT and LW State-EV

A user-supplied 50-check table records the following seed-101 training-time validation results under the full schedule:

| Model | Highest recorded accuracy | Check of maximum | Check 50 accuracy |
| --- | ---: | ---: | ---: |
| ParT | 86.0943% | 46 | 86.0502% |
| Full LW State-EV | 86.3151% | 49 | 86.2643% |

The difference between the two selected validation maxima is +0.2208 pp. These are streaming training-time checks, not full-5M validation evaluation and not independent-test results. The historical ParT used one GPU/native BatchNorm; LW State-EV used two A100s/SyncBatchNorm and segmented execution. The difference is useful descriptive evidence, not an isolated causal estimate of the architecture's effect. There is no multi-seed uncertainty estimate for this comparison here.

The LW run is identified as:

```text
/home/ryreu/atlas/Fresh_check/checkpoints/part_ev_layerwise_ddp/
layerwise_2g_20261029T162243Z/runs/EV_STATE_LAYERWISE_RANGER/seed_101
```

The code also defines a 2,327,894-parameter wider-ParT control with width-601 particle FFNs, and a 2,323,710-parameter shared-bias State-EV arm. Their final comparative metrics are not supplied here. Do not assume capacity matching was empirically resolved simply because those controls exist in code.

Sources: user attachment E1 below; [comparison README](README.md), [control counts and assembly](model.py).

## Preliminary extension results

### State bias, relation multiplication and pair memory

The following later snapshot reports best accuracy through a common completed-check cutoff for each candidate and its reference. Each row has its own cutoff; do not rank rows as if they had equal training exposure.

| Candidate | Cutoff out of 50 | Candidate best | LW best through same cutoff | Difference in pp |
| --- | ---: | ---: | ---: | ---: |
| State-conditioned bias | 38 | 86.1879% | 86.1809% | +0.0070 |
| Relation-state multiplication | 47 | 86.2893% | 86.3083% | -0.0190 |
| Evolving pair memory | 28 | 85.8752% | 85.8388% | +0.0363 |

These candidates ran on two A100s/SyncBatchNorm, closer to the historical LW execution than the one-GH200 comparisons below. Nevertheless, the display was explicitly not a checkpoint/provenance audit. The numerical evidence is small or mixed at these cutoffs, not a demonstrated large gain. Later accounting records show some training/evaluation/report chains completing, including bias and memory, but completion does not supply their missing final numerical results.

Sources: user attachment E2; mechanisms in [bias plan](STATE_CONDITIONED_ATTENTION_BIAS_PLAN.md), [multiplication plan](RELATION_STATE_MULTIPLICATION_PLAN.md), [memory plan](EVOLVING_PAIR_MEMORY_PLAN.md).

### Readout, triangle and support experiments and the first beyond EdgeValue round

An available Tigris comparison contains the following prefixes. The best-through-cutoff columns below are calculated from the displayed, rounded per-check accuracies, so differences are approximate to the last displayed digit.

| Candidate | Completed checks in that snapshot | Candidate best through cutoff | Historical LW best through cutoff | Difference in pp |
| --- | ---: | ---: | ---: | ---: |
| Triangle-aware updates | 16 | 85.5127% | 85.5528% | -0.0401 |
| Multiscale local-global | 21 | 85.7677% | 85.7537% | +0.0140 |
| Specialized FFN experts | 30 | 85.9063% | 85.8875% | +0.0188 |
| Persistent global workspace | 35 | 85.9133% | 85.9855% | -0.0722 |
| Support-aware aggregation | 46 | 86.2829% | 86.3083% | -0.0254 |
| Masked predictive Fast256 | 23 | 85.7570% | 85.7692% | -0.0122 |

All candidates in this table used one GH200/native BatchNorm; the historical LW curve used two A100s/SyncBatchNorm. Fresh controls were not necessarily trained even where paired benchmarks or original paired launchers existed. These differences therefore do not isolate architecture, and the six rows are not final full-budget comparisons. An isolated favorable check or a small negative prefix is insufficient to establish a winner or a failed mechanism.

Operational records later show support, workspace, experts and masked-predictive training completing. Readout's SPORC train/evaluate/report chain also completed, and triangle training later disappeared from the running queue with evaluation shown pending. Final classification/rejection numbers for those later stages are not available here. Do not continue calling the old prefixes the latest measurements, and do not fabricate a final ranking from them.

Two earlier experiments also changed the training objective: experts used CE plus a small load-balancing term; masked predictive training used an auxiliary prediction objective and EMA teacher. They are useful research history, but not proof of an architecture-only improvement under the CE-only contract for the next round.

Sources: user attachment E3; [experts implementation](../part_ev_ffn_experts/README.md), [masked Fast256 implementation](../part_ev_masked_fast_production/README.md), [workspace implementation](../part_ev_workspace/README.md), [multiscale candidate-only controller](../part_ev_multiscale/README.md).

## Mechanisms already explored

This is an exclusion map for superficial repackaging, not a list of disproven ideas. Implementation existence is distinct from measured performance. Each linked plan/package contains the exact experiment; this inventory supplies enough context to recognize overlap.

| Mechanism | What it tests | Available performance interpretation |
| --- | --- | --- |
| [State-conditioned bias](STATE_CONDITIONED_ATTENTION_BIAS_PLAN.md) | Add contextual endpoint information to physics attention scores. | Small mixed preliminary difference; final metrics missing here. |
| [Relation multiplication](RELATION_STATE_MULTIPLICATION_PLAN.md) | Explicit multiplicative relation/state interactions beyond additive fusion. | Near-reference preliminary result; final metrics missing here. |
| [Pair memory](EVOLVING_PAIR_MEMORY_PLAN.md) | Carry and update pair states across depth. | Small preliminary benefit at a partial cutoff; no final verdict here. |
| [Direct pair readout](DIRECT_PAIR_CLASSIFIER_READOUT_PLAN.md) | Let relation information reach classification directly rather than only through particle states. | SPORC chain completed; numerical evaluation not supplied. |
| [Triangle updates](TRIANGLE_AWARE_UPDATES_PLAN.md) | Compose pair relations through shared third constituents. | Mixed early curve; substantial runtime and restart/profiling engineering history. |
| [Support aggregation](SUPPORT_AWARE_AGGREGATION_PLAN.md) | Preserve support/reliability information alongside normalized aggregation. | Late preliminary curve close to historical LW; training later completed. |
| [Global workspace](PERSISTENT_GLOBAL_WORKSPACE_PLAN.md) | Eight per-forward persistent latent tokens with repeated read/mix/feedback stages. | Early/mid-run differences modest; later training completed without final metrics here. |
| [FFN experts](SPECIALIZED_FFN_EXPERTS_PLAN.md) | Context-dependent top-two specialist routing in later FFNs. | Small mixed prefix; larger capacity and auxiliary balance loss are confounders. |
| [Multiscale processing](MULTISCALE_LOCAL_GLOBAL_PLAN.md) | Exchange local, region and global information through a nested hierarchy. | Mixed partial curve; no final metrics here. |
| [Masked prediction](MASKED_PREDICTIVE_TRAINING_PLAN.md) | Learn masked contextual targets using an EMA teacher and auxiliary training views. | Partial curve near reference; a training-strategy change, not CE-only architecture evidence. |
| [Class hypotheses](CLASS_HYPOTHESIS_REASONING_PLAN.md) | Class-role queries retrieve contextual particle and directed pair evidence. | Production observed running; outcome unknown. |
| [Selective depth routing](SELECTIVE_DEPTH_ROUTING_PLAN.md) | Retrieve useful earlier native update groups with causal depth routing. | Production observed running; outcome unknown. |
| [Coordinated attention](GLOBALLY_COORDINATED_ATTENTION_PLAN.md) | Couple sender use across attention rows through finite transport-like capacity updates. | Production observed running; outcome unknown. |
| [Decay combinations](DECAY_HYPOTHESIS_COMBINATIONS_PLAN.md) | Competitive soft prongs and explicit physical combinations at readout. | Production observed running; outcome unknown. |
| [Multiple class modes](MULTIPLE_LEARNED_MODES_PLAN.md) | Replace one affine class score with four learned cosine modes per class. | Tigris production observed running; SPORC numerical admission had failures. Neither is a negative performance result. |
| [Adaptive regression](PER_JET_ADAPTIVE_REGRESSION_PLAN.md) | Fit per-jet feature relationships and expose predictions and directly self-excluded innovations. | Tigris production observed running; outcome unknown. |
| [Factorized many-body messages](FACTORIZED_MANY_PARTICLE_INTERACTIONS_PLAN.md) | Receiver-conditioned products with repeated-index corrections and support normalization. | SPORC production observed running; outcome unknown. |
| [Shower grammar](LATENT_SHOWER_GRAMMAR_PLAN.md) | Exact latent-assignment marginalization on a tie-aware fixed clustering scaffold. | SPORC production observed running; Tigris runtime/packing work is engineering evidence, not a classification result. |
| [Adaptive physical frames](STATE_ADAPTIVE_REFERENCE_FRAMES_PLAN.md) | Construct state-dependent physical composites and feed derived frame features into later interactions. | SPORC production observed running; outcome unknown. |
| [Class-template matching](DISTRIBUTIONAL_CLASS_TEMPLATE_MATCHING_PLAN.md) | Jointly allocate constituent mass to structured class templates with slack and an independent-retrieval reference. | SPORC production observed running; outcome unknown. |
| [Common-origin tracking](LATENT_COMMON_ORIGIN_TRACKING_PLAN.md) | Contextual origin memberships and finite processed-space geometric consistency fitting. | SPORC production observed running; no precision-vertex or certified producer-inversion claim. |
| [Radiation coherence](SOFT_RADIATION_COHERENCE_PLAN.md) | Paired-emitter antenna-inspired contrasts against independent-emitter references. | Corrected SPORC pipeline reached production; outcome unknown. |
| [Covariance geometry](COVARIANCE_GEOMETRY_READOUT_PLAN.md) | Full contextual cross-channel covariance and a finite matrix-square-root readout. | Continuation checker correction implemented; fresh SPORC pipeline queued. No production admission or performance gain established here. |

Other existing code includes EV variance/separate-value-routing studies, grouped attention, compact/selected relation variants, parameter-matched controls and execution optimizations. Do not present marginal variance, generic routing, generic grouping or a speed-only refactor as entirely unexplored. Their unreported outcomes remain unknown; the retired HLT/Luka studies concern a different research programme and are not negative evidence about this full-data task.

Two scientific boundaries matter particularly when recognizing previous work:

- Shower grammar marginalizes latent assignments on a fixed scaffold, not tree topologies or true ancestry. Origin tracking now uses a declared approximate observation map without requiring an exact historical Delphes tag; missing covariance and unresolved producer conventions remain limitations, not secretly recovered information. See [the revised origin implementation](../part_ev_origin_tracking/README.md).
- Transport attention coordinates particle messages, whereas template matching performs a separate class comparison with joint atom allocation. Class queries, pooled modes, workspace tokens, decay slots and origin factors are not interchangeable names for the same operation, but another slot-based proposal must identify what new computation it supplies.

## Latest supplied operational state

The last SPORC snapshot supplied during cleanup had these ten production trainings running:

| Method | Training job |
| --- | ---: |
| Selective depth routing | 22206271 |
| Coordinated attention | 22206971 |
| Class hypotheses | 22210962 |
| Decay combinations | 22212534 |
| Class-template matching | 22219114 |
| Shower grammar | 22219153 |
| Adaptive frames | 22219526 |
| Factorized many-body messages | 22220052 |
| Common-origin tracking | 22220095 |
| Radiation coherence | 22220225 |

Their downstream evaluations/reports were waiting on dependencies. The corrected covariance chain was already queued as prepare 22221012, benchmark 22221013, summary 22221014 and dispatch 22221015. Do not submit a duplicate because old failed covariance records are still visible in accounting.

Earlier supplied Tigris snapshots showed adaptive regression 1370992, learned modes 1370666 and decay 1364692 running. Other pending duplicates changed through user-directed cancellation and walltime updates. Check current metadata before making any operational statement; this handoff does not authorize queue changes on either cluster.

Several allocations were shortened to fit maintenance/queue windows. Six-and-a-half or eight days is an allocation limit, not a new scientific training budget. A run interrupted before 1M attempts and 50 committed checks requires its own complete-state continuation before final evaluation. Never call selected-weight fine-tuning equivalent to that continuation.

## Engineering failures are not failed hypotheses

| Observed issue | Correct interpretation for research planning |
| --- | --- |
| Summary rejected GPU reserved-memory high-water peaks although measured post-step samples were lower. | Samples cannot exclude transient peaks. Fresh campaigns needed a scoped memory-measurement/lifecycle correction, not an invented performance verdict or discarded memory guard. |
| Frames selected control/candidate counters incorrectly. | An implementation-path issue, not evidence that physical frames lack classification information. |
| Radiation physical proxy arithmetic rejected numerical-boundary/layout cases. | Correct physical/numerical treatment and retain rejection of genuinely invalid input; it says nothing about final accuracy. |
| Native-attention source fingerprints and post-forward BN/AMP comparisons failed. | Source compatibility and numerical-reference questions; do not treat them as negative architecture tests. |
| Tigris grammar projected 567 training hours including margin against a 480-hour ceiling. | Measured feasibility failed for that execution. Packing was subsequently optimized; the new full benchmark must establish feasibility without simplifying the scientific method. |
| Covariance continuation compared recomputed health scalars/counters exactly. | Immediate serialization remains exact. A versioned SPORC-only trajectory policy now validates complete health records while retaining original model/optimizer bounds and exact bookkeeping. |

The covariance investigation also found fresh-from-seed optimizer-moment differences outside the original bounds in an extra diagnostic. That finding remains unresolved; the scoped restored-continuation correction does not relabel it as passing. See [the complete policy and claim boundaries](../part_ev_readouts_sporc/COVARIANCE_CONTINUATION_POLICY.md).

Practical lessons are to test active nonzero mechanisms, not just identity initialization; compare exact serialization separately from tolerance-bounded recomputed trajectories; include complete optimizer/private-stream state; and measure real loading, backward, geometry/solver work, validation and I/O. Passing these gates establishes admission, not generalization.

## Research conclusions that are justified

1. Ordinary EV has positive completed historical evidence under a different protocol. Full LW State-EV is a useful, stronger working reference with a favorable historical full-schedule validation comparison, subject to its runtime confound.
2. The available prefixes for several later additions do not demonstrate the large, consistent advantage the user wants. That motivates broader architectural hypotheses, not a claim that all add-ons or all relational methods have failed.
3. Small validation differences need matched execution and repeated-seed confirmation. Best-through-cutoff comparisons are descriptive, not statistical tests; validation checks are not independent training seeds.
4. Many of the most recent structured methods have unknown performance. A new proposal must explain its distinction from them without inventing their failures.
5. No evidence here establishes an accuracy ceiling, proves that extra capacity cannot help, or identifies a universally best architecture. Prefer a new computational inductive bias over merely enlarging a model or stacking every extension.

The user wants a potential research contribution supported by substantive final accuracy and class-wise rejection, not just the strongest model obtained by any means. Novelty requires checking primary work; borrowing a respected ingredient or using a new name is not enough. Neither implementation success nor a predicted gain establishes paper-worthiness.

## Evidence sources and refresh instructions

- E1: user attachment 8213870b-d47c-4a7e-b5d2-98f3e88a27b9, Pasted text.txt. Contains the complete historical ParT/LW 50-check table and an earlier three-extension prefix. The first full-data table above is transcribed from it.
- E2: user attachment 2acb0fc8-3fbc-4bb3-8133-803b22ad96c4, Pasted text.txt, opening matched-progress table. Supplies the later bias/multiply/memory cutoff results reproduced above.
- E3: user attachment e07864bf-b4b7-4f1c-81c9-1339a64531fe, Pasted text.txt. Contains six Tigris validation prefixes, their run paths, progress and the explicit historical two-A100 versus GH200 caveat. The six-row best-through-cutoff table is calculated from its displayed accuracies.
- E4: user-posted accounting/queue records in the preceding conversation, including the Dec 10 cleanup attachment aa1d4c3f-e528-49f3-b3f8-16450632b13f. These establish the latest supplied operational state, not numerical performance. Attachments are local under C:/Users/22rya/.codex/attachments/<attachment id>/Pasted text.txt if retained; this document contains the necessary extracts.
- E5: the archived aggregate paper files linked above, with their own recorded report/plan hashes. They establish historical reported results, not a newly executed audit of original checkpoints or events.
- E6: current repository source and correction documents. They establish implemented definitions/policies, not that a particular remote snapshot contains the latest fix or passed its gates.

Source checkout inspected: aa346970fcdc2661eb47effbcc424e6be5d69285. Older overview/README phrases such as "GPU pending" can be stale; use actual evidence for stage claims. Do not silently replace a frozen campaign's definition with the current checkout.

If newer results are available, refresh this ledger using authenticated completion/validation/evaluation metadata, recording method, run/source identity, platform/BN/precision, attempted and skipped updates, committed checks, selected check, evaluation population, accuracy/AUC and the full declared rejection vector. Keep missing entries unknown. Do not open test data, prediction payloads or model weights merely to refresh a metadata handoff. Final metrics for the older completed additions and matched GH200 controls would be particularly useful, but missing them does not justify blocking all conceptual research.

## Starter instruction for the new chat

Read this handoff and LOCKED_JETCLASS_COMPARISON_CONTRACT.md first. Pursue the goal of identifying four strong, genuinely distinct architectural research directions for better JetClass accuracy and class-wise rejection. Treat full LW State-EV as the reference to beat, not a required backbone: replacements and jointly trained parallel architectures are welcome when justified.

Explore broadly and inspect relevant repository mechanisms and primary research, including work outside particle physics, before selecting a shortlist. Explain the missing capability, concrete computation, distinction from existing experiments/prior art, trainability under the unchanged recipe, likely one-GH200 costs, failure modes and a decisive mechanism ablation. Separate engineering confidence from performance confidence. Do not invent expected numerical gains or turn unknown outcomes into negative findings. Rank the finalists and justify the ranking.

Research and discuss only at this stage. Do not implement, write implementation plans, submit/cancel jobs, alter environments/campaigns, add control trainings or open independent test data. Do not work around the comparison contract with LR/optimizer changes, extra exposure, auxiliary objectives, larger input information or ensembles. Flag a proposal requiring a protocol exception instead of silently granting it.
