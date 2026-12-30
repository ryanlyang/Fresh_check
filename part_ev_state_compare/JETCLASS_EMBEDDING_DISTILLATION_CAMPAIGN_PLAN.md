# JetClass embedding distillation with ParT and L-GATr-slim

**Campaign specification · 29 December 2026 · Implementation available · No production release**

The [SPORC runbook](../jetclass_embedding_distillation/README.md) maps this design to the [fixed fit registry](../jetclass_embedding_distillation/campaign_spec.json), storage layout, acceptance tests and launch commands. It distinguishes the local CPU evidence from pending real-data, CUDA and resource checks.

**Primary question.** On ordinary ten-class JetClass, does a fresh ParT classify more jets correctly if it learns to predict a frozen graph teacher's description of each jet? Compare **P1 against P0** on the same 5M validation jets. Then ask whether the gain transfers to L-GATr-slim and whether two different teachers help more than either alone.

**Agreed scope.** Ten student configurations include two native baselines and eight distilled students. Three teacher fits supply reusable targets, giving **13 fits** from scratch. Each deployed student uses one ordinary forward.

**Implemented design.** Match students within each family at seed 101. Use fixed teacher banks from seed 404, a total auxiliary weight of 10 ramped over 200k attempts, and two same-node A100s on SPORC if qualified. The implementation fixes these settings for the screen. This document does not authorize installation, jobs or access to the independent test set.

[Comparisons](#1-what-would-constitute-a-fair-win) · [Run matrix](#2-exact-ten-row-screen) · [Data](#3-common-training-and-evaluation-inputs) · [Models](#4-models-and-targets) · [Loss](#5-one-additive-training-objective) · [Compute](#6-sporc-execution-and-full-cost) · [Implementation](#7-implementation-order-and-acceptance-evidence) · [Reporting](#8-scoring-and-what-the-results-can-establish) · [Freeze checklist](#9-decisions-to-settle-before-freezing)

### Follow one jet through P1

```text
Once per unique TRAIN jet
    real four-momenta → C/A splitting tree → selected T02 → E[128] → standardized target t_G
                                                                             │
Every time the same TRAIN jet is drawn                                       │
    native JetClass inputs → ParT → h[128] ──→ training MLP → prediction ─────┘ Smooth L1
                                       └────→ native classifier → 10 logits → truth CE

Validation and deployment
    native JetClass inputs → ParT → h[128] → native classifier → 10 logits
```

ParT already relates particles through pairwise kinematics. After two particles merge in a Cambridge/Aachen (C/A) tree, T02 can relate their **summed four-momentum** to another branch. For a four-prong jet this can expose the relative geometry of two composite systems. A prediction head rewards the student for retaining enough information to reproduce the graph summary. It does not require any particle-to-split assignment or a tree at inference.

The [Run 3 observation](../../HLT_Classification/docs/RUN3_T02_GRAPH_TEACHER_HANDOFF.md) motivated this experiment. There the student used degraded inputs and already had multiple teachers. Here the graph uses only momenta available in the student's original capped input. The possible benefit comes from how the teacher organizes those measurements. The risk is that predicting a kinematics-only summary diverts capacity from useful PID and tracking evidence. Watch the H4q and Tbqq confusion patterns alongside Hbb and Hcc, while reporting all classes.

[Jet-tagging distillation on smaller students](https://arxiv.org/abs/2610.29439) tested soft class predictions on binary top tagging. This screen asks about hidden representations in full-sized ten-class students. A gain would establish the usefulness of this training recipe under the measured conditions. It would leave the value of embeddings over logits and the contribution of tree edges to separate controls.

## 1. What would constitute a fair win?

Keep the [locked JetClass architecture comparison](LOCKED_JETCLASS_COMPARISON_CONTRACT.md) intact. This separate training study allows three additional teacher fits, TRAIN-only target tables and auxiliary prediction heads and losses. Compare students at fixed training exposure and fixed deployed architecture within each family. Report teacher computation, preprocessing, storage and incremental training costs separately. Equal student updates do not imply equal end-to-end compute.

[Qu, Li and Qian, section 5.1](https://proceedings.mlr.press/v162/qu22b/qu22b.pdf#page=6) specifies the full JetClass inputs, cross-entropy, Lookahead with RAdam, batch 512, one million iterations, the learning-rate decay and accuracy-based checkpoint selection. The [authors' launcher](https://github.com/jet-universe/particle_transformer/blob/main/train_JetClass.sh) supplies the 50 reporting intervals, 1.28M selection sample size and AMP setting. Our attempted-update clock, first-tie rule, distributed layout and full-validation reporting are explicit local conventions. The paper reports final test performance. This campaign uses development validation.

Use the [local recipe](../part_ev_fullscale/protocol.py) and [complete Ranger implementation](../part_ev_fullscale/optimizer.py) as executable references. Match initialization, native input order, trimming, stochastic streams, platform, batch normalization, optimization and selection **within a student family**. Test that adding heads with zero loss weight leaves native results unchanged before drawing conclusions.

| Question | Primary comparison | Interpretation |
|---|---|---|
| Does tree supervision improve ordinary ParT? | P1 − P0 | Primary study endpoint, full-5M accuracy difference in percentage points |
| Does the same target help L-GATr-slim? | L2 − L0 | Prespecified transfer of the P1 intervention |
| Does an independently trained ParT help? | P2 − P0 and L1 − L0 | Same-family and cross-family supervision |
| Can students benefit from contextual pair messages? | P3 − P0 and L4 − L0 | Effect of the LW State-EV target on each student |
| Are two targets preferable at fixed total weight? | L3 vs L1 and L2, L5 vs L4 and L2 | Compare each mixture with both of its single-teacher alternatives |

Full LW State-EV is a secondary performance reference. The [historical 5M comparison](LW_STATE_EV_VS_PART.md) gives 86.08190% for ParT and 86.27508% for LW State-EV across different executions. Neither score replaces a matched baseline. The [December 16 findings](RECENT_EXPERIMENT_RESULTS_20261216.md) also include masked latent prediction with a momentum teacher. Here each target is the whole-jet representation of a separately supervised classifier.

## 2. Exact ten-row screen

All students start from scratch at seed **101**. Use one immutable teacher bank per column across the entire screen. Entries are proposed **peak coefficients** in the loss defined in section 5. A dash means there is no head, target read or auxiliary objective for that teacher.

| ID | Deployed student | G · T02 | P · independent ParT | S · full LW State-EV | Matched baseline |
|---|---|---:|---:|---:|---|
| P0 | ParT | — | — | — | CE baseline |
| P1 | ParT | 10 | — | — | P0 |
| P2 | ParT | — | 10 | — | P0 |
| P3 | ParT | — | — | 10 | P0 |
| L0 | L-GATr-slim | — | — | — | CE baseline |
| L1 | L-GATr-slim | — | 10 | — | L0 |
| L2 | L-GATr-slim | 10 | — | — | L0 |
| L3 | L-GATr-slim | 5 | 5 | — | L0 |
| L4 | L-GATr-slim | — | — | 10 | L0 |
| L5 | L-GATr-slim | 5 | — | 5 | L0 |

**Teacher identity.** The proposed teacher seed is **404** for each architecture, reserved outside the student seed set. The P teacher has a different initialization and shuffle from P0. It is trained on the same TRAIN pool. All targets are in-sample teacher outputs, so a high training agreement may reflect teacher memorization. Freeze one checkpoint per teacher before exporting targets. Never choose a teacher seed based on student performance.

- G supplies P1, L2, L3 and L5. P supplies P2, L1 and L3. S supplies P3, L4 and L5.
- P0 and L0 can run independently of the teachers. Prioritize G and P0 to enable P1 early. Run each remaining row once its own parents are verified. An invalid bank blocks only affected rows. Valid weak scores never cancel later rows.
- A historical teacher is reusable only after the same architecture, training, seed, label order, input membership, checkpoint and replay requirements are verified. Record a different seed or execution as a design change before fitting students. The six-class Run 3 weights and targets are ineligible.
- No logit KD, shuffle controls, loss sweep, extra baseline, full multivector L-GATr or repeat seeds are included in these ten rows.

### What can be learned from the existing rows?

- **Teacher choice.** Compare P1 with P2 and P3, and L2 with L1 and L4. Within each family these single-teacher comparisons have identical predictor capacity. Keep results even if a teacher has lower standalone accuracy. A teacher comparison changes both what it learned and how well it learned it.
- **Transfer across backbones.** For the same frozen G bank, report the difference of gains `(L2 − L0) − (P1 − P0)` in percentage points. Compute it on the same resamples as the individual gains. This tests sensitivity to the student family under this recipe. It cannot attribute a difference specifically to Lorentz equivariance.
- **Mixture benefit.** Estimate `L3 − max(L1, L2)` and `L5 − max(L4, L2)` on accuracy, recomputing the maximum per resample. Also compare each mixture with L0. A mixture can improve on its components even if all three trail L0. Always show both single-teacher differences.

## 3. Common training and evaluation inputs

| Item | Proposed invariant |
|---|---|
| Populations | Official Pythia JetClass TRAIN 100M and validation 5M. Omit the 20M test set from development manifests, loaders and jobs. |
| Class order | QCD, Hbb, Hcc, Hgg, H4q, Hqql, Zqq, Wqq, Tbqq, Tbl |
| Inputs | Pinned [JetClass_full.yaml](../particle_transformer/data/JetClass/JetClass_full.yaml), native points, 17 processed scalars, four-vectors and validity mask. Preserve source order, 128 cap, clipping and wrap padding. |
| Student pass | One ordinary forward per batch. Use the pinned native rank-local SequenceTrimmer once on aligned particle tensors in both families. Insert slim special tokens only afterwards. No extra augmented views or additional particle records. |
| Supervision | Mean unweighted ten-class truth CE with coefficient 1 for every fit. Only the eight indicated students add section 5 terms. |
| Duration | Global batch 512 × 1,000,000 attempted updates = 512M training presentations per fit, nominally 5.12 pool passes. No early stopping. |
| Ranger | RAdam β = (0.95, 0.999), ε = 1e−5, weight decay 0. Lookahead k = 6 successful steps, α = 0.5. No gradient clipping or LR warmup. |
| Learning rate | For zero-based attempted index i use the local learning_rate(i). Start at 1e−3, multiply by 0.01^(1/15) at indices 700,000 through 980,000 every 20,000, finish at 1e−5. |
| Precision | Student and P/S teacher FP16 autocast with FP32 master weights and GradScaler. FP32 auxiliary computations, validation and export. Disable TF32. For G use the FP32 graph path in section 4. |
| Selection | Every 20,000 attempts consume the next 1.28M validation jets in FP32. Complete all 50 checks. Retain the earliest maximum native accuracy, including for teachers. |

Do not retry a skipped attempt after AMP overflow. Advance the attempted clock and consumed-data cursor, preserve the optimizer and Lookahead on skips, and record both counts and scaler history. These rules implement the local interpretation of the paper's iteration budget.

### Preserving jet identity through Weaver

The [native streamer](../part_ev_fullscale/data.py) delegates its infinite shuffled streams to Weaver 0.4.17. Introduce a campaign-local adapter that carries the source file identity and **original zero-based ROOT entry** through the actual read, concatenation, selection, permutation, sharding and batching. Never infer identity from the training step, batch position, class, features or a separately shuffled iterator.

1. Freeze a canonical list of files with content hashes, split, tree name, entry count and cumulative offset. Obtain the original entry at each fetch before transformation. Derive a dense int64 row key from the verified file offset and entry.
2. Keep the key alongside the example as metadata. Do not insert it into any model tensor. Keep validation IDs in a separate namespace. Bind the TRAIN manifest once at attachment and check the gathered key and label for every occurrence.
3. Test tagged and original loaders on identical real ranges. Require identical native tensor bytes, labels, sequence order and RNG progression. Independently reread sampled file/entry pairs through the native preprocessing to prove the keys point to those exact jets. Cover same-label permutations, repeated jets, file boundaries, both ranks and resumed cursors.
4. For a batch of keys, gather targets in precisely that order, including duplicates. Check full key coverage and uniqueness in the **export**, while preserving ordinary repeated presentations in **training**.

**Concrete Weaver path.** Pin the installed `weaver-core==0.4.17` source. In its `utils/dataset.py`, the training configuration drops observers. Simply adding an observer to the YAML will lose the ID. Use a local, versioned iterator adapter. The fixed YAML has no selection or reweighting.

- At `_load_next`, pair the table with keys derived from the actual ordered file list and entry bounds used by the strict reader. Respect per-file truncation, the minimum-one-row rule and end clipping. Check the returned length of each range. Freeze and reject changes to selection, ordering or reweighting assumptions.
- Run the same `_preprocess` once, keep its exact shuffled indices, and move the sidecar with its own prefetched table. At `get_data(i)`, return key `keys[i]` as separate metadata. The cursor is an index into the permutation. A key queued for the next fetch must never replace the active table's key.
- Example with file offset 200,000 and entries 17, 18, 19 in source order. For shuffled table positions [2, 0, 1], gather [200019, 200017, 200018]. Deliberately swap two same-class targets in a test and require integrity checks to fail.
- Use a finite, unshuffled, full-coverage pass for tree preparation and target export. Iterate TRAIN files 000–099 per class once and keep partial final batches. Use validation files 120–124 only for teacher validation inputs and evaluation. The infinite training stream is unsuitable for either export or final scoring.

**Trimming.** The native trimmer bypasses the first five enabled calls, then randomly permutes and trims in training. Preserve its counter and its Python and Torch RNG. Build teacher exports and G trees from the original real constituents within the 128 cap. Evaluation can discard padding only. When training drops real particles, the target still describes the full capped jet. Record the fraction of affected jets and removed-particle counts. This denoising effect is a possible contributor to gains. Do not call the trimmer a second time to collect diagnostics.

## 4. Models and targets

### P0–P3 and the P teacher

Use [native ParT](../part_ev_fullscale/model.py), shared pair bias, eight particle blocks and two class blocks, width 128 and 2,143,486 deployed parameters. Tap the exact normalized 128-vector entering the native ten-logit linear classifier. In Weaver 0.4.17 this is `mod.norm(cls_tokens).squeeze(0)` immediately before `mod.fc`. Preserve the [wrapper](../part_ev_fullscale/model.py) and use this tensor from the same forward. Test `mod.fc(h)` against the returned raw logits. Use no softmax or extra normalization in this path. Prove that exposing it preserves the native logits, gradients, buffers and trim counter.

### S teacher

Use [state_layerwise](model.py), full noncompact State-EV in all eight particle blocks, rank 32, shared 64-channel pair stem, eight independent final bias mappings, ordinary EV and two class blocks. Require 2,327,462 parameters. Retain the established chunked and checkpointed implementation. Export the same pre-classifier 128-vector as for P. Exclude shared-bias, selected-relations, compact and partial-depth variants.

### G teacher

Port the [Run 3 T02 method](../../HLT_Classification/docs/RUN3_T02_GRAPH_TEACHER_HANDOFF.md) using [graphs.py](../../HLT_Classification/src/hlt_classification/run3_hydra/graphs.py) at donor commit `7712c601ae424c11f8009f82ff481529ca6c8e61`. Preserve the donor reference fixtures. Extract the scientific functions into the new study with provenance and parity tests. Do not import the Run 3 registry, sampler, six-class contract, HLT views or scheduler.

1. Gather only masked JetClass four-vectors in GeV, ordered (px, py, pz, E). No Run 3 charged/neutral caps. Cluster all retained particles by exclusive Cambridge/Aachen in FP64 using rapidity, wrapped azimuth, deterministic subtree ties, harder-first ordering and four-vector addition. Keep the root. Reject empty jets and invalid momenta under the reference tolerance. Audit these on real TRAIN data before bulk construction.
2. For every split, let d be rapidity–azimuth separation and b the softer branch. Store log(pT_b × d), log(d), log(z), log(parent mass) and atan2(Δy, wrapped Δφ)/π, with z = pT_b/(pT_a + pT_b). Preserve donor floors of 1e−8 for logged arguments and zero-denominator and coincident conventions. Store up to 127 splits per jet. Remove every donor assumption of 149 padded rows.
3. Compute population means and SDs over valid splits across unique TRAIN jets, using deterministic FP64 reductions with an SD floor of 0.001. Freeze for validation and replay. Store compact per-file arrays of offsets, normalized FP32 features and int16 child-split pairs. Check child bounds, root closure and counts.
4. Use the six two-linear EdgeConv blocks of widths 32, 32, 64, 64, 128, 128 on fixed bidirectional split edges. Retain the single-split self-edge and learned empty vector for a one-particle jet. Concatenate the six states, project 448 → 384, normalize, activate and mean-pool valid splits. Apply 384 → 256, ReLU, dropout 0.1, 256 → 128, LayerNorm, then a **ten-output** classifier. Expected count is 426,698 with the donor parameterization.
5. Fit with the common CE schedule, FP32 graph math and no stochastic leaf trim. This is a JetClass adaptation of the Run 3 fit. For two GPUs, synchronize statistics over valid edges or nodes only, weighting by their actual counts. Both ranks must participate even when one is empty. Fall back to stored statistics only for a global count below two. Verify gradients and running statistics against a concatenated reference.
6. Export the post-LayerNorm 128-vector. No charge, identity, displacement, generator history or truth labels enter the tree. The tree represents a clustering history.

**Graph acceptance fixture.** For particles (4,0,0,4), (3,1,0,√10) and (0,2,0,2) in donor order, the first two merge first. The root is (7,3,0,6+√10). The two split nodes have children [−1,−1] and [0,−1] in split-index space and two directed edges. Check all five values against the [donor example](../../HLT_Classification/docs/RUN3_T02_GRAPH_TEACHER_HANDOFF.md#53-a-three-particle-example). Batch this jet with one-leaf and two-leaf cases. The three split counts must be [2,0,1], with directed edges (0,1), (1,0), (2,2) after compacting. Test the ±π boundary, massive intermediate rapidity, duplicate leaves and negative mass-squared tolerance as separate cases. No silent jet removal or energy correction is allowed for G.

### L0–L5

Use **L-GATr-slim** with the JetClass size from [Appendix A](https://arxiv.org/pdf/2512.17011#page=17). The [Table 2 reproduction instructions](https://github.com/heidelberg-hepml/tagger-quantization/blob/4e413d4ebcbc083dfc9238926ca03debd0567135/REPRODUCE.md) select `tag_slim` and `jc_ParT`. The [training preset](https://github.com/heidelberg-hepml/tagger-quantization/blob/4e413d4ebcbc083dfc9238926ca03debd0567135/config/training/jc_ParT.yaml) inherits [Ranger and batch 512](https://github.com/heidelberg-hepml/tagger-quantization/blob/4e413d4ebcbc083dfc9238926ca03debd0567135/config/training/top_ParT.yaml). Use the campaign's exact schedule, selection and validation policy for every L row.

**Pin the architecture and separate it from the trainer.** Use the authors' [model configuration](https://github.com/heidelberg-hepml/tagger-quantization/blob/4e413d4ebcbc083dfc9238926ca03debd0567135/config/model/tag_slim.yaml) and [wrapper](https://github.com/heidelberg-hepml/tagger-quantization/blob/4e413d4ebcbc083dfc9238926ca03debd0567135/experiments/tagging/wrappers.py) at `4e413d4ebcbc083dfc9238926ca03debd0567135`. The proposed [lgatr v1.4.4 core](https://github.com/heidelberg-hepml/lgatr/blob/c908990e1e0464382a7dda26d0a47e5a24c48252/lgatr/nets/lgatr_slim.py) is `c908990e1e0464382a7dda26d0a47e5a24c48252`. The [paper repository](https://github.com/heidelberg-hepml/tagger-quantization/blob/4e413d4ebcbc083dfc9238926ca03debd0567135/requirements.txt) allows multiple versions. This is a reproducible source choice for qualification, without claiming the original training wheel. Do not substitute the [local coupled scalar/vector architecture](COUPLED_SCALAR_VECTOR_BACKBONE_PLAN.md) or the differently sized [later scaling preset](https://github.com/heidelberg-hepml/tagging-guide/blob/main/config/model/slim.yaml).

| Interface | Exact campaign choice |
|---|---|
| Backbone | One vector input channel, 18 scalar inputs including the global flag. 12 blocks, 8 heads, 32 hidden vectors, 96 hidden scalars, MLP ratio 4, attention ratio 1, GELU, no added dropout. Ten scalar outputs and zero vector outputs. |
| Membership | Apply the native trimmer once, then compact strictly by the returned mask. Allow up to 128 real particles plus four special tokens per jet. Wrapped copies may have nonzero momenta. Never infer validity from momentum values. |
| Scalar features | Take native `pf_features` in zero-based order `[5,6,7,8,9,10,11,12,13,14,0,1,2,3,16,15,4]`. This gives ten charge/PID/track channels, then four log kinematics, Δφ, Δη and ΔR. Append a zero global flag. Preserve the native scales, clipping and signs. |
| Vectors | Make an FP64 working copy in (E, px, py, pz) order using indices [3,0,1,2] from `pf_vectors`. Follow the pinned [embedding code](https://github.com/heidelberg-hepml/tagger-quantization/blob/4e413d4ebcbc083dfc9238926ca03debd0567135/experiments/tagging/embedding.py) and [reference settings](https://github.com/heidelberg-hepml/tagger-quantization/blob/4e413d4ebcbc083dfc9238926ca03debd0567135/config/tagging.yaml) below. Never mutate the shared four-vectors. |
| Packing | Per jet, order tokens as global, +z beam, −z beam, time, real particles. Use a block-diagonal attention mask over jets. For n real particles the segment length is n + 4. Pack vectors as [1, total tokens, 1, 4] and scalars as [1, total tokens, 18]. |
| Readout | Use the 96 scalars at each global token after block 12, before `net.linear_out`. Run the ordinary output projection and gather its ten scalar logits for those same tokens. Give the auxiliary head the unmodified 96 scalars. No mean pooling, extra LayerNorm or flattened vector components. |

Follow the wrapper's order for vector preprocessing. Prepend (1,0,0,1), (1,0,0,−1) and (1,0,0,0). Apply the upstream mass regulator to this private list including the beams. Where E² − |p|² < 0.005², replace E by √(|p|² + 0.005²). Divide only real particle four-vectors by 20. Keep the references unscaled and disable rest-frame boosting. Add the global token with zero vector, 17 zero scalars and flag one. Reference tokens have 18 zero scalars. Cast the packed vectors to FP32 before the network. Scope mass regularization to the slim adapter alone.

**Three fidelity checks matter.**

1. The [upstream YAML](https://github.com/heidelberg-hepml/tagger-quantization/blob/4e413d4ebcbc083dfc9238926ca03debd0567135/experiments/tagging/miniweaver/configs_jetclass/default.yaml) ends with Tbqq, Tbl, Wqq, Zqq. Our last four classes are Zqq, Wqq, Tbqq, Tbl. Construct all ten campaign logits and truth labels directly in campaign order. Only when converting an upstream-order comparison tensor, gather its class axis with `[0,1,2,3,4,5,9,8,6,7]`. Test ten one-hot rows by name. Never permute already aligned outputs.
2. The upstream implementation derives seven kinematics from its packed four-momenta. To retain the same processed scalar observations across backbones, use the native scalar permutation above, including supplied jet-relative quantities after trimming. The [upstream data defaults](https://github.com/heidelberg-hepml/tagger-quantization/blob/4e413d4ebcbc083dfc9238926ca03debd0567135/config/jctagging.yaml) also use different validation coverage and enable test evaluation. Bypass that trainer. Compare the pinned wrapper and our forward on **identical prepared inputs**, and test the intentional input differences independently. Label results as a matched JetClass adaptation.
3. The wrapper sets an internal autocast context. Verify actual dtypes rather than relying on an outer context. Preserve the core's FP32 guards for vector arithmetic, normalization and attention. Use the same AMP policy, backend and compile mode for L0–L5. Start with eager parity, then qualify the pinned xFormers packed path and compilation. Test one jet alone and together with unrelated jets in eval mode. Changing another segment must leave its logits and hidden state unchanged within declared tolerances. Check gradients against a per-jet reference and inspect disconnected or zero-width final vector parameters before DDP qualification.

The expected slim parameter scale is about 2.03M. Record the actual instantiated count, active-gradient inventory and measured inference cost before freezing. The aim is to compare like-for-like L runs, with no claim of exact reproduction of a published test number.

### Bank creation and verification

Restore each selected teacher with all buffers, disable training randomness and gradients, and export one raw FP32 128-vector per unique TRAIN row. Retain the selected state, per-shard digests and replay evidence. For all three teachers verify the native classifier on the **raw** embedding reproduces the original logits before any standardization. Teacher validation uses frozen input statistics. Student validation needs no teacher.

For coordinate j, compute TRAIN-only FP64 population statistics with each **jet** counted once. Use `t_j = float32((E_j − mean_j) / max(sd_j, 0.001))`. Leave targets unclipped and retain constant coordinates as zero. These moments are separate from split normalization. Use a fixed-order streaming reduction checked against dense fixtures, then a second pass over staged embeddings. No per-shard fitting.

Bind teacher architecture, code, selected weights, TRAIN manifest, row key ranges, labels, features, moments, dimension, dtype and checksums in each bank manifest. Publish completed shards atomically. Check coverage and sampled fresh exports before attaching a read-only bank. Reject missing, foreign, reordered, stale or corrupt targets. Resume only verified shards. Do not rebuild trees for each student.

**Logical storage contract.** Each original TRAIN file defines a `targets[N,128]` FP32 array, aligned `labels[N]` uint8, and a manifest with the file hash, starting dense key, row count, ordered key digest, raw-output digest and payload hashes. Row i is original entry i. Fit one pair of FP64 length-128 moment arrays for the whole bank. On publication check finite coordinates, zero/floored counts, standardized means and SDs against the expected transformation. A floored SD can give a standardized SD below one. In the export loop compare input keys to destination keys before writing each row. Hashing a mislabeled permutation after the fact cannot detect a bad join.

**Preferred SPORC layout for qualification.** Keep one immutable copy of each bank on shared scratch. Pack the canonical per-file slices into contiguous blocks by teacher, global rank and actual Weaver entry range. Record each file's identity, integer entry bounds and block offset. Reconstruct and check the logical arrays against the reference file layout before approval. Read and verify the next block in a background thread while using the current block. Use the actual source keys to gather shuffled targets. Never assume all fetches have exactly 1,000 rows per file. A cache miss at restart must trigger verified reconstruction from the selected teacher or stop that dependent job.

Carry each teacher's own identity through every lookup. For L3 gather G and P by the same key vector into **separate** [B,128] targets. Never average the vectors themselves. The teachers' hidden coordinate systems are unrelated. A changed selected checkpoint or moment table invalidates all dependent targets and student resumes.

## 5. One additive training objective

For each active teacher k, add an independent biased MLP with a D → 128 linear layer, GELU and a 128 → 128 linear layer. Use D = 128 for ParT and D = 96 for slim. This adds 33,024 or 28,928 training parameters per teacher respectively. No dropout, final normalization or teacher classifier enters these heads.

```text
u          = one-based attempted update, 1 through 1,000,000
ramp(u)    = min(1, u / 200000)
loss_k     = mean over jets and 128 coordinates of SmoothL1_beta=1(head_k(h), t_k)
loss_total = CE(native_logits, y) + ramp(u) × sum_k(peak_k × loss_k)
```

Compute the head and regression in FP32 with gradients to the shared representation h and detached targets. Apply each coefficient once. With equal 256-jet batches per rank, DDP averages local means to the global mean. Construct the native model first. For each head use default PyTorch Linear initialization inside an isolated CPU RNG context, seeded by the low 63 bits of the first eight bytes of SHA-256 of UTF-8 `jc-embed-v1/{family}/{seed}/{teacher}` interpreted big-endian. Use family P or L, decimal seed and teacher G, P or S. Register heads in G, P, S order, skipping absent teachers. A shared target gets the same initial head in the single and mixed rows. Construct all trainable parameters before optimizer and DDP setup.

**Numerical fixture.** With every residual equal to 0.5, the coordinate loss is 0.125. At attempt 100,000, P1 adds 0.625 to CE. At attempt 200,000 it adds 1.25. For L3 at full weight, if the G residuals are 0.5 and P residuals are 2, the two terms are 5 × 0.125 and 5 × 1.5, adding **8.125** to CE. Use deliberately different losses on the two ranks to catch a second division by world size. Test the first and last ramp steps, a skipped step and a resume at the boundary.

Peak 10 follows the T02 handoff. The 200k ramp transfers the original 3/15 training fraction. Both are testable defaults. Run 3 added this term to an already distilled student, so its optimum for CE-only JetClass is unknown. Splitting the coefficient 5 + 5 holds the total nominal weight fixed. Gradient norms can still differ. L3 and L5 measure the usefulness of a mixture at this budget. Testing a formal interaction at unchanged per-teacher weights would require additional rows.

**Trace the extra gradient.** For every reporting interval log mean native CE, each raw and weighted loss, total loss, observed ramp range, target and prediction dispersion, cosine agreement and AMP skips. Average per-step weighted values directly. At attempted updates 1, 20k, 200k and 800k, use an isolated diagnostic copy on the current batch with identical stochastic state. Compare the shared encoder gradients of CE, each weighted auxiliary term and their sum. Record norms, auxiliary-to-CE norm ratios and cosine with CE for the full encoder and readout separately. Mark zero denominators as undefined. Preserve production RNG, buffers, cursor and gradients. Never tune the weight from these readings during the screen.

| Observation | Check before interpreting |
|---|---|
| Auxiliary loss falls while native accuracy stalls | Compare gradient directions with CE and inspect which classes gained or lost. A good predictor can be irrelevant to the native decision. |
| Early large spikes or excess skips | Verify FP32 residuals, floor counts, mean over 128 coordinates, one application of the weight and correct global reduction. |
| Healthy regression with suspiciously few working coordinates | Check variance across unique jets and between and within truth classes. A representation dominated by class means may provide very little jet-specific structure. |
| P1 improves and P2 improves similarly | Report both. The additional teacher objective may explain much of the gain. No tree-specific causal claim follows. |

Save two distinct artifacts. The restart state includes heads and optimizer. The deployment checkpoint contains only the native student and necessary buffers and counters. Load it strictly in a clean process without teacher files or targets. Compare FP32 logits and accepted counts with the selected wrapped student in eval mode. Confirm identical deployed parameter inventory to P0 or L0.

## 6. SPORC execution and full cost

**Preferred benchmark** · two same-node A100s via sporcsubmit, one NCCL rank per GPU. Follow the [existing SPORC execution pattern](../part_ev_transformer_sporc/README.md) with fresh source and output roots. Historical tier3 settings are starting points. Check current GPU capacity, account, queue limits, environment, storage and CPU allowance on the target before specifying requests.

| Property | Two-A100 design |
|---|---|
| Training | 256 jets per rank, disjoint native file shards, one persistent worker per rank, fetch step 0.01, continuous iterators |
| Validation checks | Rank 0, world size one, two persistent workers, batch 512, 2,500 batches per check. Run the unwrapped eval model with frozen statistics and no distributed forward collectives. Synchronize ranks around validation. |
| Initialization | Same native CPU initialization and state broadcast per family. Freeze CPU thread count. Seed model-process randomness by fit seed plus rank after loader construction. Keep worker and head RNG independent. |
| Normalization | SyncBatchNorm wherever native BN exists, preserving each module's population and buffers. Test uneven occupancy and graph-specific empty cases. |
| Numerical execution | Require both ranks to agree on overflow, optimizer steps, Lookahead state, termination and checkpoint boundaries. Qualify actual CUDA/NCCL execution. |

The [upstream launcher](../particle_transformer/train_JetClass.sh) divides the per-rank epoch sample budget by GPU count while specifying batch 512. Do not copy its distributed invocation blindly. Assert 20,000 global attempts per interval and 512 total jets per attempt. A single GH200 with local batch 512 is an alternate execution requiring a separate benchmark and a matched family baseline. Keep each paired comparison on one platform and never transfer a partial run between layouts.

### Storage and timing worksheet

The [SPORC storage pilot](../jetclass_embedding_distillation/STORAGE_PILOT.md) records the 29 December account check and compares file-aligned reads, packed fetches, host RAM and job-local staging. The initial persistent budget is 8 GiB across the campaign. Keep reproducible bulk payloads off home. The pilot measures synthetic I/O. Validate any change to the section 4 bank layout against real file and entry keys before use.

**Storage decision.** CPU jobs 22273082 and 22273164 verified two-teacher samples on two compute nodes. The slowest subsequent packed scratch window took 1.821 s including checksums. The two buffers need about 1.91 GiB of target payload across both ranks. Use this as the default for implementation. Keep job-local XFS staging as a contingency for contention. Benchmark against rank-partitioned RAM residency on the same two A100s, including segment startup and replay. Target less than 2% additional end-to-end time. Before bulk export check scratch usage limits and retention, size the graph phase separately, and prove recovery after loss of a shard.

| Item | Arithmetic estimate, decimal units |
|---|---:|
| One standardized bank, 100M × 128 × 4 bytes | 51.2 GB |
| Three retained banks | 153.6 GB |
| Temporary raw export, one teacher at a time | 51.2 GB |
| Additional dense key table if stored explicitly, 100M × int64 | 0.8 GB |
| Graph cache, 24 bytes per valid split plus int64 offsets | 2.4 GB × mean splits per TRAIN jet + about 0.8 GB, about 305.6 GB at the 127-split cap |
| Logical target reads per bank per full student, 512M × 512 bytes | 262.144 GB |

The eight distilled students consume **ten full schedules of bank reads** across the screen, four G, three P and three S. That is **2.62144 TB** of logical target reads over the full student schedules before replay. At mean split count m, one graph training pass over 512M presentations needs approximately 12.288 × m GB of split payload alone. Measure graph reads too.

Before reserving scratch, compute peak concurrent bytes by phase. Include the temporary **raw** tree pass needed to fit the moments, normalized trees, validation trees, every bank still in use, current raw export, concurrent restart generations, predictions, proof files and headroom. If storing unnormalized splits in FP64, budget 44 bytes per split for five coordinates and two int16 children plus offsets. Normalize verified shards incrementally so two full copies need not coexist. Preserve a reproducible rebuild path. No campaign owns any other campaign's storage. A two-bank student need not load both banks into GPU or host memory. Benchmark file-aligned sharding and bounded host caches against actual shuffled fetches. Logical bytes exclude filesystem read amplification. Measure throughput with realistic concurrency.

The reference clustering heap handles quadratically many candidate pairs per jet. Time a stratified TRAIN sample including high multiplicities on CPU. A compiled implementation must reproduce clustering, ties, child ordering and tolerances against the donor before scaling. Estimate CPU-hours, shard count, peak worker memory, scratch space and actual read rates from the sample. Do not assume that usable GPU throughput compensates for tree preparation.

Measure representative CE-only, one-bank and two-bank paths per applicable family, all teacher paths, full local 256 × 128 backward and rank-zero 512 × 128 inference. Include actual ROOT and bank I/O, compiler startup, synchronization, checkpoint writes and restart replay. Compare wall-clock time and GPU-hours separately. Two A100s are preferred provisionally. No speedup is established for this campaign.

For each fit, multiply measured seconds per attempted global update by 1M and add 50 checks, startup, checkpointing, final evaluation and reporting. Show separate bank/export and tree costs, cold and amortized totals and the critical path. Count each teacher once at campaign level. Use the prior SPORC 30% planning margin plus measured shutdown reserve and check live limits. If a run exceeds the allocation limit, require verified continuation or report the constraint. Preserve the full scientific budget.

## 7. Implementation order and acceptance evidence

Create a separate package and campaign directory in Fresh_check. Reuse audited mathematics and isolated utilities. Existing dispatchers and hard-coded seed-101 registries are unsuitable as general multi-fit authorities. The revised plan was checked against Fresh_check `1149138f2d4840d414d8da02f35c79121c1e0200`. Freeze the actual release, environment, dependency closure, data and output locations separately. Preserve the existing [SPORC benchmark and production distinction](../part_ev_transformer_sporc/README.md).

### Dependency order and artifacts

```text
source + split manifests → verified loader and native baseline checks
    ├── P0, L0                              → selected native students
    ├── train and validation trees → G fit  → selected G → G bank
    ├── P fit                               → selected P → P bank
    └── S fit                               → selected S → S bank

verified bank set per row → student fit → deployment replay → full validation
complete aligned validation scores + matching baseline → paired report
```

Keep these records in a new campaign root. File names are suggested interfaces. Each consumer verifies its parents and input digests before reuse. An incomplete write cannot mark a stage complete.

| Record | Required contents |
|---|---|
| `campaign.json` | Schema, source/environment digests, split manifest and ordered class names, 13 fit IDs, initial states, seeds, row coefficients, topology, release status and qualifying evidence |
| `trees/<split>/manifest.json` | Source mapping, clustering version, split moments, per-file offsets, counts, validation checks and digests |
| `banks/<teacher>/manifest.json` | Selected teacher digest, exact tap, TRAIN key coverage, labels, raw and standardized shard digests, moments and replay checks |
| `fits/<id>/` | Resolved configuration and parent receipts, attempted and successful counts, rank states, committed selection ledger, restart generations and selected native weights |
| `evaluation/<id>/` | Finite per-file key, truth and ten-logit arrays, selected digest, coverage, metric version, resource measurements and deployment replay result |
| `reports/` | Ten student results, three separately identified teachers, eight baseline deltas, teacher and mixture contrasts, uncertainty and missing-result reasons |

### Qualification ladder

| Stage | Deliverable and exit evidence |
|---|---|
| 1 · Specification | Machine-readable ten-row matrix and three teachers, immutable split/label and parent definitions, schedule, precision, topology, versions and output identities. Reject unknown rows or extra losses. |
| 2 · Data and keys | Tagged Weaver stream with the section 3 equivalence proof. Real bounded TRAIN and validation fixtures. Reject repeated export IDs, missing rows, same-class swaps, invalid masks, tampered shards and test access. |
| 3 · Models | Native P and S logit parity, author-slim forward and gradient fixtures, T02 hand example, independent clustering and pack tests, permutation/tie and ±π cases, one-leaf and maximum-length fixtures. |
| 4 · Targets and losses | Deterministic moments, export/reload parity and repeated-row gathers. Independently check loss and gradients at attempts 1, 100k, 200k and 1M. Zero-weight parity, nonzero encoder gradients, no auxiliary gradient to native classifier weights and no teacher gradient. |
| 5 · Distributed engine | Compare serial and two-rank global means, BN statistics, every trainable gradient and subsequent updates with matching inputs and controlled stochasticity. Inject a one-rank overflow. Test hard interruption during validation and a mid-ramp resume. |
| 6 · Disposable miniature | Use real TRAIN and validation ranges with production workers. Complete teacher selection, bank export, all ten paths, a two-bank resume and standalone inference. Verify fresh starts and no inherited miniature weights. |
| 7 · Resource review | Independently verify raw benchmark evidence on actual hardware, including allocator and process peaks, stopped workers, restart, headroom, quota and measured full costs. Dry-run the exact dependency graph and detect duplicate or partial submissions. |
| 8 · Separate production release | Only after explicit launch authorization, verify each fit's prerequisites, record job IDs and commit one training chain per fit. Verify completion before final validation, then compare all rows with aligned identities. |

**Miniature sequence.** First run a small G → P1 path alongside P0. Include multiple original files per class, both ranks, two selection boundaries, a deliberately skipped AMP attempt, and restoration while the ramp is active. Next exercise all three teacher exports and all ten rows on the same bounded fixture. Force a shard boundary and an interrupted dual-target resume. Reject a deliberate same-label swap, a swapped teacher and a partial write. Shortened durations and any accelerated ramp belong to a separately named disposable fixture. Check the true production milestone arithmetic without waiting a million steps.

**Release evidence.** Show ordered identity digests per rank and interval, the same validation stream for all members of a family, matching native step-zero weights and identical trim choices for controlled batches. Compare zero-coefficient outputs, gradients and a complete six-successful-update Lookahead cycle with the baseline. Active tests then require a finite gradient from each true auxiliary loss to its own head and the shared encoder on nondegenerate inputs. A zero gradient on the first step of a particular production batch is not a reason to discard a result. Fix numeric tolerances against independent reference fixtures before qualification. Record special handling for parameters structurally disconnected from the scalar readout.

For restart, capture model and all training heads, RAdam moments and cache, Lookahead slow weights and counter, LR, attempted/successful counts, scalers, buffers, trimmer state, per-rank Python/NumPy/CPU/CUDA RNG, worker generators, file shards, consumed cursors and next-row witnesses, parent manifests and selection history. Recreate streams without model updates, restore model RNG and verify the next batch and targets. Require exact immediate restoration, exact discrete continuation and declared numeric tolerances for recomputed trajectories. Commit validation and winner selection atomically and retain the last two recoverable generations.

Benchmark and production use separate roots and budgets. Before dispatch, verify ownership, target space, peak allocated and reserved GPU memory, host high-water usage, measured cost, full source closure and live scheduler limits. Validate a fresh restore across a validation transaction, including interruption after scoring but before commit. Reconcile uncertain submissions by recorded IDs before any retry. A restart does not begin another fit.

Treat corrupt data, inconsistent parentage, numerical failures or incomplete evidence as execution issues. Preserve valid unfavorable scientific results. An allocation exit or scheduler completion code alone never establishes a finished fit.

## 8. Scoring and what the results can establish

Use the [native metric definitions](../part_ev_fullscale/metrics.py). Evaluate each model once at its accuracy-selected checkpoint on all 50 validation files, 500,000 jets per class. Pair on file/entry and truth. Publish the selected check, all 50 checks, full accuracy, CE, confusion counts, macro one-vs-one AUC and separately labeled one-vs-rest AUC. Keep the complete score vector from that checkpoint.

| Signal | Primary signal efficiency | Supplementary |
|---|---:|---:|
| Hbb, Hcc, Hgg, H4q, Zqq, Wqq, Tbqq | 50% | 30% |
| Hqql | 99% | — |
| Tbl | 99.5% | — |

Rank by signal logit minus QCD logit. At requested fraction f take the signal score of descending rank ceil(f × signal count), include ties, and report achieved efficiency, threshold, both accepted counts and rejection = QCD total / QCD accepted. Zero QCD survivors give a censored estimate. Report paired accuracy differences in percentage points and relative rejection changes wherever defined.

### Paired uncertainty and decision rule

For any candidate C and its matched baseline B, count fixes (B wrong, C correct) and regressions (B correct, C wrong) on exactly the same rows. Verify `Δaccuracy_pp = 100 × (fixes − regressions) / 5,000,000` against the accuracy difference. Report both counts by class. For a finite rejection pair report `100 × (R_C / R_B − 1)` and the change in QCD survivors. Keep the directions explicit because fewer survivors means better rejection.

Use 2,000 paired class-stratified validation bootstrap resamples. For replicate b = 0…1999 and class index c, draw 500,000 row indices with replacement in canonical order using NumPy PCG64 seeded by [101, b, c, 29]. Use identical draws for every model and reuse the same QCD draw across signals. Recompute each model's threshold from its resampled signals. Save the 2.5th and 97.5th percentiles of paired differences, finite counts and censoring. If the observed ratio is undefined or fewer than 95% of draws are finite, suppress the two-sided ratio interval. Otherwise label the interval conditional on finite draws. Always show the raw QCD counts.

Bootstrap the accuracy contrasts and rejection changes. AUC and CE are secondary point estimates. Pre-sort scores once per model and class, use resampling multiplicities to recover thresholds and survivor counts, and check against explicit row expansion on small tied and censored examples. Avoid materializing a 2,000 × 5M × models array. Budget this analysis separately from inference.

| Observed outcome | Permitted conclusion |
|---|---|
| P1 − P0 ≤ 0 | No primary accuracy improvement at this seed. Report any rejection benefits separately. |
| P1 − P0 > 0 and the paired interval includes zero | Positive point estimate with unresolved validation sampling uncertainty. |
| P1 − P0 > 0 and the paired interval lies above zero | Candidate for independent-seed confirmation. The checkpoint pair favored P1 on development data. |
| Higher accuracy and mixed rejection | Report the trade-off, naming regressions and their passing counts. No overall rejection win from a subset of classes. |
| Only a secondary row improves | Report the specific secondary result. Keep the primary finding unchanged. |

Keep every valid row in the study regardless of these results. Report full validation separately from the 1.28M streaming maxima. Validation overlaps selection, including teacher selection. The intervals describe fixed checkpoints and do not capture training variation, selection effects or possible dependence between jets. Do not treat 50 checks as 50 seeds or report the best of eight interventions as a prespecified primary win.

**Confirmation proposal, outside the screen.** Before new fits, select the comparisons to confirm and freeze the rules. For the primary comparison, repeat both P0 and P1 at 202 and 303 and report every paired difference alongside 101. Apply the same pairing to any L family claim. Keeping teacher banks fixed tests student-seed sensitivity. New teacher fits are needed to measure teacher-seed sensitivity. Test evaluation requires a separate finalist and execution lock with disclosure of historical test use.

**What would explain a gain?** The following optional controls require their own decisions and fits. Prioritize one based on the claim being investigated.

| Follow-up question | Decisive comparison | Remaining limitation |
|---|---|---|
| Does the right jet matter? | Replace G with a fixed within-class derangement of TRAIN keys. Keep target distributions, architecture, head and loss schedule unchanged. Compare with P1. | A gain over shuffled targets supports jet-specific information. It does not identify the physical feature. |
| Does the hidden target add value over soft predictions? | Compare P1 with conventional logit KD from the identical G checkpoint, using a separately frozen KD weight and temperature. | Different objectives impose different gradient scales. |
| Do edges help beyond the split features? | Train a G variant retaining every split feature and the readout, replacing neighbor messages with self-only updates. Distill it with the same recipe. | This tests adjacency beyond features already derived from the hierarchy. |

## 9. Decisions to settle before freezing

| Item | Recommendation | Evidence still needed |
|---|---|---|
| Scientific settings | Freeze the ten rows as written, teacher seed 404, student 101, peak 10 or 5 + 5 and the 200k ramp. Leave the earlier 1/3/10 sweep outside this budget. | Reviewed specification, exact seed derivation, independent row and schedule validation |
| Slim baseline | Use the section 4 source revisions and the campaign's native features and label order. | Resolved package versions, verified backend and precision, CPU reference and CUDA parity on the chosen adapter |
| Data and resources | Start with two A100s on SPORC, packed scratch banks and two host buffers per active teacher and rank. | Real row alignment, graph construction rate, working-set and scratch peaks, throughput including dual banks, restart and timing evidence |
| Production readiness | Require the section 7 miniature, benchmark evidence, full dry run and separate launch authorization. | The local dry run covers the task graph. Cluster qualification, row-specific resource admission and explicit authorization remain necessary before full training. |

**Checks performed while preparing this revision.** Synthetic CPU fixtures exercised the existing donor clustering, the three-jet graph packing example, a donor graph with its final layer replaced in memory for ten classes, and the native ParT and full LW State-EV readouts. On those inputs the tapped embeddings reproduced the returned logits. The two MLP parameter counts and numerical loss examples also passed. These checks used the existing source and a toy batch. These design-stage checks predate the new local integration tests. The [runbook](../jetclass_embedding_distillation/README.md) records the current evidence and remaining gates.

**First implementation milestone.** Demonstrate a tiny G → P1 path alongside P0 with the correct original jet keys before and after a restart. Remove all teacher and head access and reproduce the selected native logits. Do this before committing to a 100M-jet tree cache.
