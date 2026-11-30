# Five next directions for full Layerwise State-EV

Recorded: 2026-11-29. **Research and design overview.** Candidate A now has an
[implemented Tigris pipeline](../part_ev_class_hypothesis/README.md) (2026-11-30);
actual GH200 benchmark admission remains pending. Candidates B–E remain plans.
This document records five separate candidates, why
they might improve classification and rejection, and the performance-oriented
choices to resolve in their later implementation plans. It changes no existing
model, job, snapshot, environment, dataset, or earlier experimental plan.

"Preferred" means a reasoned starting hypothesis, not an experimentally
established optimum. Neither the literature nor our current results justify
predicting a particular accuracy gain. Novelty and paper-worthiness require
their own prior-art review, controlled experiments, and substantive results.

## 1. Objective and common foundation

The objective is better final generalization and physics-useful discrimination
than our full LW State-EV reference, at a measured and defensible compute cost.
It is not simply to exceed one historical validation maximum or find a favorable
rejection entry after searching many configurations.

Use the noncompact, standard-relations, all-eight model assembled by
[`build_model('state_layerwise', ...)`](model.py):

- Eight width-128 particle blocks and eight attention heads.
- Ordinary EV and width-32 State-EV in every particle block.
- A shared width-64 physics-pair stem and eight independent final bias heads,
  not eight independent full pair encoders.
- The existing two class-attention blocks and classifier unless a candidate
  explicitly changes the readout/head below.
- Existing same-math pair-normalization caching, query chunking and activation
  checkpointing. Do not substitute the compact or last-four State-EV model.
- The same 17 input features, retained-particle policy and 128-particle capacity.
- **2,327,462 parameters before candidate-specific changes.** Exact new counts,
  active computation, memory and throughput must be measured after design freeze.

The historical seed-101 reference reached **86.3151% training-time validation
accuracy at check 49/50**, using two A100s/SyncBatchNorm and segmented execution.
It is not an independent test result or a reproducibility estimate. A comparison
with one-GH200/native-BN execution does not isolate an architectural effect.

The latest supplied curves show little separation from that historical reference
for several additions. They motivate more distinct hypotheses, but do not prove
a performance ceiling or establish negative results for every implemented idea.
Some runs, matched controls and final evaluations remain to be assessed.

### Five candidates, not one stacked model

| Candidate | What changes on LW State-EV | Mechanism being tested |
| --- | --- | --- |
| Class-hypothesis reasoning | Add a class-specific particle/relational readout | Different competing decisions can retrieve different evidence |
| Selective depth routing | Add selective reuse of earlier particle updates | Useful computations remain directly accessible at later depths |
| Relaxed transport attention | Modify attention normalization inside selected blocks | Receivers coordinate which senders supply evidence |
| Decay-hypothesis combinations | Add an explicit combinatorial readout over candidate prongs | Structured combinations matter beyond generic group summaries |
| Multiple prototypes per class | Replace the final classification head | Each class can have several explicitly represented feature-space modes |

Preserve the successful backbone where appropriate, but do not force every idea
into the same extra-branch template. In particular, transport is an internal
attention change and prototypes are a classifier change. First train each
candidate separately. Combinations are later, separately identified experiments.

## 2. Candidate A: class-hypothesis-conditioned relational reasoning

The [full Tigris-only implementation plan](CLASS_HYPOTHESIS_REASONING_PLAN.md)
now refines this sketch: it preserves head-specific pair evidence and fixes a
reliability-shrunk pair normalization, exact parameter inventory and full
benchmark/production/test protocol. Its implementation and tested queue commands
are in [the independent package README](../part_ev_class_hypothesis/README.md).

### Idea and reason it could help

Instead of asking one generic class token to summarize everything, let learned
queries ask different questions: what supports Hbb, Hcc, a hadronic top, QCD,
and each other class? All ten hypotheses are evaluated for every jet.

The hypothesis is that different decisions need different subsets and
combinations of evidence. The current representation may contain this evidence
without making it equally easy to retrieve for every class. State-EV's
contextual pair messages make class-specific relational retrieval particularly
interesting, rather than merely adding more generic pooling queries.

[Query2Label](https://arxiv.org/abs/2107.10834) is a precedent for label-associated
queries in multi-label vision classification. Our proposed single-label,
relation-aware adaptation is not an experimentally demonstrated consequence
of that paper. The design choices below are our hypotheses, not its recipe.

### Preferred first design

1. Keep the full particle backbone and original class-attention route. Add a
   late decoder with **two learned role queries per class**, twenty total,
   using shared decoder weights rather than ten separate networks.
2. Let the queries read the final particle states through two small shared
   cross-attention/FFN stages at width 128. Class and role embeddings distinguish
   the questions; no hard assignment gives a role a claimed physical meaning.
3. Add a shared relational evidence pathway. A schematic class-specific pair
   summary is:

   ```text
   a_ci, b_cj = particle attention from the two queries for class c
   g_c = sum_{valid i != j} a_ci * b_cj * psi(r_ij) / Z_c
   Z_c = sum_{valid i != j} a_ci * b_cj
   ```

   Here `r_ij` is the existing final particle block's directed State-EV feature,
   and `psi` is shared across classes. Preserve individual query evidence too:
   a class must not require two distinct salient particles to be recognized.
   If there is no supported off-diagonal pair, return a zero pair summary and
   an explicit support indicator instead of dividing by a tiny normalizer.
4. A shared scorer reads the two query states, pair summary and native jet
   context to produce one correction per class. Start with a zero-initialized
   final correction projection and add the corrections to native logits.
   Earlier new projections must be nonzero so the branch can learn.
5. Train one ordinary ten-class cross-entropy on the resulting logits. Do not
   change to ten unrelated binary losses or introduce query diversity penalties
   in the first version.

The class embeddings are fixed learned parameters indexed over all classes;
**the true label never chooses a query or enters the forward inputs**. Labels
are used only by the loss. Do not use teacher-forced class routing in training.

### Choices intended to maximize useful gains

- Queries must access relational evidence, not only another generic averaged
  particle vector. Compare against the same query decoder without pair access.
- Stream/factorize the pair pooling. Never materialize a tensor proportional to
  `batch * classes * particles^2 * pair_width` or recompute a full backbone per
  class. An extra final-layer pair-feature pass, if needed, counts in the cost.
- Specify the source time precisely: existing final-block State-EV features
  originate from states entering that block, while final particle states follow
  it. Capture/recompute those exact features; do not read a cleared pair cache
  or silently redefine them using post-block states.
- Keep independent role initializations and inspect query specialization and
  classwise errors. Similar-looking attention maps alone do not prove failure,
  and different maps do not prove the mechanism improves classification.

**Main risk:** this could duplicate the existing classifier, or learn only an
extra nonlinear logit correction. The query-only and capacity/readout controls
are needed before attributing a gain to class-conditioned relational reasoning.

## 3. Candidate B: selective routing of computations across depth

The [full Tigris-only implementation plan](SELECTIVE_DEPTH_ROUTING_PLAN.md)
now specifies native-update groups that exclude direct earlier routing copies,
four head-specific depth mixtures with a null source, exact initialization and
parameter counts, and the complete benchmark/production/evaluation contract.
It is a specification, not implemented model code.

### Idea and reason it could help

Later particle blocks currently receive an accumulated representation. They
could instead also retrieve particular earlier updates: precise early evidence,
intermediate structural evidence, or a useful change introduced by one block.

The hypothesis is easier access and better optimization, not that residual
connections necessarily erase information. We have not yet established that
our eight-layer reference suffers from a depth-information bottleneck.

[Attention Residuals](https://arxiv.org/abs/2603.15031) explores depth-wise
retrieval. [Delta Attention Residuals](https://arxiv.org/abs/2605.18855) routes
block/sublayer changes rather than highly overlapping cumulative states and
preserves the current stream with additive routing. Their language-model
results motivate this experiment; they are not jet-tagging performance evidence.

### Preferred first design

1. Retain native residual connections, scales, attention, FFNs and all eight
   State-EV branches. Do not replace the working stream with a weighted average
   of old states.
2. Form a small bank of block-level changes, initially around two-block groups:

   ```text
   delta_1 = H_2 - H_0
   delta_2 = H_4 - H_2
   delta_3 = H_6 - H_4
   ```

   `H_0` is the particle embedding and `H_k` follows particle block k. All sources
   refer to the same retained constituents. Padded particle entries stay zero.
3. Before later blocks, use a small particle-wise router to score available
   earlier deltas from current state and normalized source views. Retrieve a
   weighted update through an additive residual correction. Include a null
   source so retrieving nothing is a legitimate choice.
4. Use safe, near-identity/identity residual initialization, with nonzero source
   projections and a learnable output path. A later plan must define the exact
   normalization, source lifetime and initialization rather than assuming that
   a uniform average of deltas reproduces the baseline.
5. Keep the ordinary classifier and CE unchanged in this arm. Do not also add
   multi-depth classifier heads or class-hypothesis queries.

### Choices intended to maximize useful gains

- Prefer a few distinct update sources over many redundant snapshots. Preserve
  gradients into useful early computations; do not detach the history merely
  to reduce memory without identifying a different scientific model.
- Keep routing particle-wise and cheap. This is attention over depth, not a
  new pairwise matrix for each history source.
- Allow the remaining State-EV blocks to use the enriched current states; do
  not bypass the message mechanism we are trying to improve.
- Record route usage, null usage, source ablations and gradient distribution.
  Compare dynamic routing with a static learned mixture using the same sources.
- Account for retained activation memory and checkpoint recomputation. Do not
  let a backward closure depend on mutable or cleared history/cache objects.

**Main risk:** eight blocks may not be deep enough for this change to matter;
extra routes may only recirculate redundant information. This remains my
preferred compute-conscious hypothesis, not a guaranteed inexpensive gain.

## 4. Candidate C: relaxed, globally coordinated transport attention

The [full Tigris-only implementation plan](GLOBALLY_COORDINATED_ATTENTION_PLAN.md)
now fixes learned nonuniform budgets, the exact five-step column-relaxed solver,
native/EV/State-EV sharing of mixed weights and dropout, precision/masking,
parameter counts, tests, controls and the full benchmark/production contract.
It is a specification, not implemented model code.

### Idea and reason it could help

Ordinary softmax normalizes each receiving particle's attention independently.
Many receivers can concentrate on the same few senders. That is sometimes
physically correct, but it may also neglect complementary evidence.

The proposed change coordinates these choices across receivers. This differs
from adding support statistics after aggregation, and from correcting each EV
row independently before another ordinary row-wise softmax.

[Sinkformers](https://arxiv.org/abs/2110.11773) uses row/column normalization
to construct doubly stochastic attention, with classification experiments
including 3D shapes. We propose a relaxed, nonuniform adaptation, not a claim
that equal importance is appropriate for particles or that ParT sparsity is bad.

### Preferred first design

1. Keep native Q/K/V projections, the existing physics bias, ordinary EV and
   State-EV. Initially modify attention weighting in the **last four blocks**;
   all eight State-EV branches remain present. This is not last-four State-EV.
2. Construct a transport alternative from the same pre-dropout scores. Require
   a unit outgoing mass for each valid receiver, but only softly encourage
   nonuniform incoming masses for senders. A schematic objective is:

   ```text
   maximize <T, S> + epsilon * entropy(T)
                    - tau * KL(column_sums(T) || c)
   subject to: valid row_sums(T) = 1, T >= 0
   ```

   `S` contains native content and physics scores; `c` is a positive sender
   importance budget summing to the number of valid receivers. A small shared
   state-based importance network can provide `c`. `tau` is finite: a sender
   may exceed its preferred budget when the evidence warrants it.
3. Use a small fixed number of log-domain normalization iterations, initially
   five. Freeze epsilon, penalty strength and the precise finite-iteration
   algorithm before production; do not vary convergence per jet or iteration.
4. Mix native and transport weights with a learned per-head gate, initialized
   weakly toward transport. A finite sigmoid gate is not exactly zero: report
   this honestly. Provide an explicit zero-transport bypass for native-parity
   tests instead of claiming an exact identity that the parameterization lacks.
5. Apply the existing attention-dropout realization **once after mixing**, then
   use those same weights for native values, ordinary EV and State-EV. Separate
   dropout draws or inconsistent routes would introduce additional changes.

### Choices intended to maximize useful gains

- Never force equal sender importance or equate importance with pT alone. A
  soft displaced track or lepton can legitimately be decisive.
- Maintain padding masks, exact finite empty-row handling and valid singleton
  behavior. Perform normalization/reductions in FP32 with stable log operations.
- Keep the native route available. The method should learn where coordination
  helps, not impose coverage on every head and every jet.
- Inspect sender concentration, how often budgets are exceeded, transport-gate
  usage and classwise errors. Correlation between concentration and errors is
  useful motivation, not causal proof.
- Compare against a gate/temperature-only control and, later, fixed versus
  learned nonuniform budgets. Additional normalizations have real runtime and
  memory costs even if the parameter count changes little.

**Main risk:** important attention hubs could be suppressed, normalization could
become unstable, or the relaxed optimum could simply reproduce ordinary
attention. Sparse attention can be useful; this is not a campaign to remove it.

## 5. Candidate D: explicit decay-hypothesis combinations

The [full Tigris-only implementation plan](DECAY_HYPOTHESIS_COMBINATIONS_PLAN.md)
now fixes competitive soft prongs/background, momentum-conserving physical pooling,
231 symmetry-respecting hypotheses, mean-calibrated null readouts, exact
architecture/counts and an essential grouping-only control. It includes the
full correctness, benchmark, production and held-out assessment contract.
It is a specification, not implemented model code.

### Idea and reason it could help

Representing groups is not itself a new idea here: our earlier grouped models
already form competitive groups and group four-momenta. The new question is
whether explicitly evaluating **combinations and alternative pairings** helps
more than passing group features through generic attention.

For example, a pair nested inside a triplet and two complementary pairs inside
a four-part structure represent different explanations of a jet. A small,
shared hypothesis scorer could make these configurations easier to learn.

[CoReNet](https://arxiv.org/abs/2610.40749) provides a precedent for encoding
decay structure and combining assignment hypotheses without generator-level
assignment labels, for event-level classification. The within-jet design below
is our proposed adaptation, not a demonstrated result from that work.

### Preferred first design

1. Keep the full backbone, native class route and CE. Construct a late, bounded
   set of candidate prongs from final particle states, initially eight slots
   including an explicit unassigned/background component.
2. Use competitive soft memberships whose sum over slots is one per valid
   particle. Pool hidden content with normalized weights, but compute each slot
   four-momentum as a **weighted sum**, not an average. Total four-momentum is
   conserved across all slots, including background, before numerical masking.
3. Enumerate bounded sets of distinct-slot pairs, triplets and disjoint
   pair-of-pairs. Never enumerate all constituent quadruplets or reuse a slot
   twice inside the same hypothesized configuration.
4. Score combinations with shared functions of learned slot content and
   physical features: composite masses, mass ratios, energy shares and angular
   relationships. Retain useful absolute scales as well as dimensionless ratios.
5. Aggregate alternative assignments with a permutation-respecting set readout,
   then supply a zero-initialized correction to the native logits. Do not also
   add Candidate A's class-query decoder in this first arm.

### Choices intended to maximize useful gains

- Use soft, learnable compatibility, not hard truth-mass windows. Allow
  off-shell structures, missing/merged prongs and background alternatives.
- Preserve exchange symmetries for interchangeable objects and avoid duplicate
  permutations artificially multiplying evidence. Use normalized candidate
  pooling; if candidate count is informative, expose it explicitly instead of
  accidentally adding a log-count bias to a class score.
- Do not claim slots are physical subjets merely because they were given that
  name. Check spatial coherence, occupancy, overlap and stability post hoc.
- Avoid compulsory equal-size groups. Safeguard nearly empty slots, low particle
  counts, negative mass-squared roundoff and absent candidate configurations.
- Preserve the native route for jets whose useful evidence does not fit a
  simple decay template, including important flavor/PID/displacement evidence.
- Compare the same grouping/readout capacity **without explicit combinations**.
  That is the essential test against repeating the older grouped experiment.

**Main risk:** candidate prongs may be unreliable or the templates too
restrictive. This is the most physics-specific, higher-risk proposal and the
one with the clearest overlap with prior grouping work. Its added contribution
must be isolated explicitly.

## 6. Candidate E: multiple learned modes per class

The [full Tigris-only implementation plan](MULTIPLE_LEARNED_MODES_PLAN.md)
now fixes four cosine prototypes per class, robust direction normalization,
bounded learned scale, log-mean-exp scoring, distinct initialization, exact
counts and the one-mode/nonlinear-head controls. It includes complete testing,
benchmark-gated production, recovery and held-out evaluation requirements.
It is a specification, not implemented model code.

### Idea and reason it could help

A single physical class contains jets with different momenta, visible decay
patterns and constituent composition. The current backbone can already encode
multiple modes: ordinary CE does not force unimodal classes. This experiment
makes multiple class representatives explicit in the final decision rule.

[SoftTriple](https://arxiv.org/abs/1909.05235) is a precedent for learning several
centres per class in fine-grained recognition. We would test a small,
discriminatively trained multi-prototype head, not claim that its published
loss automatically improves JetClass or copy its complete recipe unchanged.

### Preferred first design

1. Preserve the entire particle and two-class-attention backbone. Replace the
   final affine classifier with **four learned prototypes per class**, forty
   total, operating on the existing width-128 jet representation.
2. Normalize jet/prototype directions with guarded L2 norms. Use a learned,
   positive, bounded similarity scale, initialized at a moderate value. Avoid
   extreme scores or introducing an angular margin in the first experiment.
3. Combine prototype scores into one logit per class with smooth log-mean-exp:

   ```text
   u = z / max(norm(z), epsilon)
   s_ck = scale * dot(u, normalized_prototype[c, k])
   logit_c = logsumexp_k(s_ck) - log(4) + class_bias_c
   ```

   Use one ten-class CE on these logits. Subtracting log(4) prevents the number
   of prototypes itself from adding a class-score offset. There is no teacher,
   extra masked forward or additional particle-processing network.
4. Initialize prototypes distinctly from an isolated RNG stream. Preserve the
   initialization and RNG behavior of the unchanged backbone. A replaced head
   need not have identical initial logits to the native affine head; validate
   the unchanged feature path separately.

### Choices intended to maximize useful gains

- Use soft aggregation, not a discontinuous winner-only prototype. Inspect
  responsibilities within each class, prototype similarities and gradients.
- Do not force equal within-class mode occupancy: genuine modes can be very
  unequal. A mode-separation regularizer is a separately versioned follow-up
  if collapse is measured, not a silently enabled adaptation during production.
- Compare against a single-prototype cosine head with the same normalization
  and scale, and against an appropriate small nonlinear-head control. Otherwise
  gains could come from normalization or extra head capacity, not multimodality.
- Check whether removing representation magnitude harms discrimination. If it
  does, a magnitude-preserving residual head is a separate declared variant,
  not an undocumented change to the first classifier.
- Evaluate probability rankings and rejection directly. Better embedding
  clusters or training accuracy do not guarantee better ROC tails.

**Main risk:** prototypes may collapse or learn nuisance subdivisions, and the
existing feature space may already make the affine classifier sufficient.
This is a relatively inexpensive test of decision geometry, but an off-the-shelf
prototype substitution alone has a weaker methodological-novelty claim.

## 7. Shared decisions intended to improve final performance

### Preserve the known reference and isolate one change

Start each arm fresh from the same unchanged-backbone initialization, initially
seed 101. No model starts from disposable benchmark weights or silently from
the trained historical reference. New initialization must not consume native
dropout/trimming RNG streams or alter unchanged parameter initialization.

Keep the original full `ranger_full_v1`: global batch 512, 1,000,000 attempted
updates from the 100M training pool, original LR milestones/optimizer settings,
and 50 checks every 20,000 updates. Record successful updates and AMP skips.
Do not simultaneously change optimizer, weight decay, dropout, input features,
particle capacity or training exposure to make a new mechanism appear better.

Proposed widths, role counts, source banks, iteration counts and prototype
counts above are starting choices. Later per-method implementation plans must
freeze exact equations, all constants, precision, initialization, empty cases,
and the training/comparison contract before production. Hyperparameter pilots
are validation-only, versioned and budgeted equally where appropriate; they
are not a hidden search scored on the independent test population.

### Give promising mechanisms a fair opportunity without hiding their costs

- Prefer shared encoders and bounded late processing over five larger parallel
  networks. Do not remove successful State-EV blocks just to fund an addition.
- Use residual/near-identity integration where the mechanism supports it, while
  verifying that all intended new parameters actually learn. Preserve useful
  baseline paths without making the new route effectively unreachable.
- Use FP32-sensitive reductions, masks, scores and normalizers where required;
  keep established mixed-precision matrix operations where safe. No live-buffer
  mutation or detached gradient shortcuts masquerading as same-math speedups.
- Record train CE, validation curves and mechanism-specific diagnostics. Distinguish
  underuse, optimization trouble, overfitting and genuine lack of benefit rather
  than diagnosing them from accuracy alone.
- Benchmark maximum-length and low-multiplicity jets, sustained real-data
  throughput, inference, memory, checkpoint I/O and complete restarts. A small
  parameter increase does not establish a small latency or training increase.
- Add capacity/compute controls when interpreting a promising effect. A later
  four-way ParT / ParT+method / LW State-EV / LW State-EV+method study can test
  generality and interaction; it is not five additional baselines by default.

## 8. Accuracy, rejection and honest final testing

### Selection and development

Use the same training-time validation stream and 1.28M-event check procedure as
the matched control. These checks are not full passes over the dataset. For the
initial comparison, select the checkpoint with highest validation accuracy and
retain the first tie, as in the reference recipe.

Report AUC and rejection at **that same checkpoint**. Do not independently pick
the best epoch for each class, metric or operating point. If a later scientific
objective requires rejection-selected checkpoints, freeze that policy before
training and apply it equally to the control.

Evaluate full balanced 5M validation after training. It overlaps the population
used for selection and is not an independent test. Use full curves, common
update cutoffs and matched controls, not only best-so-far maxima or isolated
favorable checks. Different validation checks are not independent seeds.

### Rejection targets

For signal class `s`, use the existing signal-versus-QCD discriminator
`D_s = p_s / (p_s + p_QCD)` and the existing declared signal-efficiency points.
At 50% signal efficiency, `R50 = 1 / epsilon_QCD` where that operating point is
part of the existing evaluation. Retain the established high-efficiency points
for the leptonic channels rather than replacing all working points with 50%.

- Report classwise rejection, macro OVO AUC, confusion patterns and accuracy.
  Check fixed pT/multiplicity slices to see whether a gain is concentrated in a
  narrow regime. Freeze slice definitions before comparing final candidates.
- A rejection change is `100 * (R_new / R_control - 1)%`, not an accuracy
  percentage-point difference. Report both underlying acceptances and counts.
- Zero background acceptances are not a precise infinite rejection estimate.
  Include uncertainty/limits, and account for uncertainty in the signal-derived
  threshold. Use paired comparisons on the same evaluation events where useful.
- A small average-accuracy gain can coexist with a useful rejection gain, or
  with serious regressions in particular classes. Do not select only the best
  channel afterward or average raw rejection ratios into a misleading headline.
- Predeclare how accuracy/rejection tradeoffs will be judged. The first study
  retains accuracy-based checkpoint selection and reports the full working-point
  vector; no universal scalar score is invented after seeing results.

### Independent test and confirmation

Keep the official independent 20M test population unopened during architecture,
hyperparameter, checkpoint and candidate selection. Freeze finalists, seeds,
discriminators, metric code and operating-point definitions using validation.
Then evaluate the frozen models and controls on test data under that protocol.
If a threshold is specified as achieving a fixed signal efficiency on the final
evaluation population, state that standard ROC convention explicitly; do not
use its result to retune the model or choose another checkpoint.

Confirm promising validation effects with matched seeds before making a strong
generalization claim. Report all prespecified finalist metrics and uncertainty,
including unfavorable channels. A one-seed accuracy maximum does not establish
a reliable improvement, and a good validation rejection is not a test result.

## 9. Comparison and future execution intent

One compatible matched LW State-EV control can serve several arms when source,
initialization, loader/trim behavior, optimizer, exposure, checkpoint policy,
precision, BN/DDP semantics and runtime actually match. Audit these identities
before reuse. Do not relaunch duplicate controls automatically or assume the
historical two-GPU result is interchangeable with native-BN Tigris controls.

Updated user direction on 2026-11-29: these new ideas will target **Tigris,
one GH200 per GPU job**, retaining its validated global-batch, native-BN and
loader policy. Do not implement a new SPORC/multi-GPU pipeline for this programme
by default. Existing SPORC and Tigris jobs/campaigns remain untouched; no
cross-cluster winner selection, cancellation, migration or dependency is implied.

Benchmark first, then use explicitly reviewed, benchmark-gated production
dispatch only if numerical, memory, restart and measured walltime gates pass.
Use immutable source snapshots, fresh output roots, atomic latest full-state
checkpoints, student/model selection artifacts and resumable evaluation. Honor
the user's existing storage policy: own remaining budget plus a shared reserve
is a hard gate; other campaigns' speculative reservations are advisory.

These are future requirements, **not working queue commands or permission to
submit anything now**. All five candidates now have full implementation
specifications. Their model/benchmark/production implementations remain separate
work; these documents do not make them queue-ready. Current jobs and campaign
files must remain unchanged.

## 10. Working priorities and claim boundaries

The first three are the most distinct next hypotheses: class-specific evidence,
depth-wise information access and coordinated attention. The decay head is the
more physics-structured, higher-risk follow-up; prototypes are the relatively
low-cost classifier experiment. All five are worth evaluating, not established
winners or a ranking by expected numerical gain.

Keep each first arm independent. Combine only mechanisms with evidence of
complementarity, using an explicit factorial comparison rather than assuming
their individual gains add. Do not call a more complicated model successful
merely because it reproduces the reference at greater cost.

The literature links above establish precedents, not novelty certificates.
The research contribution would be the precise method, evidence for its
mechanism, reproducible accuracy/rejection gains and measured tradeoffs on top
of a strong reference. These designs do not require replacing ParT with an
L-GATr-style geometric-algebra backbone, but that distinction alone is not a
novelty claim.
