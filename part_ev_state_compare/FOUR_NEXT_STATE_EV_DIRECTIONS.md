# Four next research directions for LW State-EV on Tigris

Recorded: 2026-12-06. **Research overview only: four independent proposals.**
No model, launcher, campaign, environment, dataset or existing queue is changed.
Detailed equations, interfaces, tests and submission procedures belong in four
later implementation plans. The rejection-targeted training idea discussed in
chat is not part of this four-model proposal.

## Common foundation and scientific objective

Seek better final generalization and class-wise QCD rejection than the
noncompact, standard-relations, all-eight LW State-EV reference in
[`model.py`](model.py): eight width-128 particle blocks, eight heads, ordinary
EV and width-32 State-EV in every block, and a shared width-64 pair stem with
independent layerwise bias heads. Preserve the native class-attention route,
17 input features, four-vectors, 128-particle capacity and preprocessing. The
reference has **2,327,462 parameters**; additions are not assumed parameter- or
compute-matched. Retain existing same-math execution optimizations.

Each candidate trains from scratch, end-to-end, separately on **one Tigris
GH200**, using the agreed full Ranger/JetClass recipe: the official 100M training
pool, batch 512, **1,000,000 attempted updates and 50 validation checks**, one
every 20,000 attempts on 1.28M validation events. These are reporting intervals,
not complete dataset epochs. Preserve the existing optimizer, LR schedule,
streams and accuracy-based checkpoint selection; no extra pretraining or
auxiliary loss is proposed initially. See the existing
[full-schedule contract](CLASS_HYPOTHESIS_REASONING_PLAN.md#16-training-contract-and-accuracyrejection-assessment).

The historical 86.3151% best accuracy is single-seed training-time validation,
not independent test performance. Its two-A100/SyncBatchNorm execution is not a
runtime-identical control for GH200/native-BN training. Existing unfinished or
preliminary comparisons do not establish that earlier additions cannot help.

Report accuracy, AUC and all declared class-wise rejection points, including
R50 where applicable, at the same selected checkpoint. Full-5M validation
overlaps checkpoint selection; keep independent test data sealed during design
and candidate selection. Research claims require repeated seeds, appropriate
same-platform and capacity/compute comparisons, and rejection uncertainties,
especially when very few QCD jets pass. No numerical gains are predicted here.

## 1. Per-jet adaptive regression

**Hypothesis.** Useful evidence may lie in how a particle fits the relationships
among features within its particular jet. Fit a small relationship model from
the current jet, then expose what it predicts and what remains unexplained.
Residual direction and context matter: an unusual particle is not automatically
signal. Such evidence might distinguish classes with similar individual
constituents but different joint energy, identity or displacement patterns.

**Preferred initial design.** After particle blocks 4 and 6, project particle
states into separate nonlinear key/value views and solve a regularized,
16-dimensional weighted ridge-regression problem per jet. Use normalized keys,
positive regularization and FP32 linear solves. Fuse predicted features and
signed leave-one-out residuals through a residual particle update, leaving the
native route intact. Leave out each particle's direct fitted association so it
cannot trivially retrieve itself; upstream contextual states still contain
information from the whole jet, so this is not statistical independence.
Begin with cross-entropy alone and a baseline-preserving output initialization.

One compact fit per stage, with analytic leave-one-out evaluation, is preferred
to a separate solve per receiver or repeated inference-time gradient descent.
Permutation-invariant sufficient statistics avoid an arbitrary particle order.
The fitted matrix exists only for the current jet/forward pass: no labels at
inference, cross-jet adaptation or persistent memory bank.

**Distinctness and prior art.** Unlike our workspace and FFN experts, this
constructs a data-dependent regression operator rather than selecting learned
tokens or fixed expert networks. Unlike EV variance, it models cross-feature
relationships and signed prediction errors, not only marginal second moments.
[Test-time regression](https://arxiv.org/abs/2501.12352) provides the associative
memory/regression framework; the proposed leave-one-out State-EV fusion is our
adaptation, not a result established by that paper. Regression layers themselves
are not new. The potential contribution is useful, stable, jet-conditioned
relational reasoning with a demonstrated advantage over simpler statistics.

**Risks and cost.** Views can collapse into redundant copies, fits can be poorly
conditioned, and residuals can highlight irrelevant fluctuations. Small jets
need explicit shrinkage and support handling. Low-dimensional solves avoid a
new dense pair-width tensor, but batched solver latency and backward stability
must be measured; small matrices do not guarantee negligible runtime.

## 2. Factorized many-particle interaction messages

**Hypothesis.** Several modest pieces of evidence may become discriminative
only when present together around a receiving particle. Explicit joint messages
could make these conjunctions easier to learn than repeatedly reconstructing
them through pairwise aggregation. State-EV already captures higher-order
dependencies implicitly; the claim is a useful inductive shortcut, not a new
capability that the baseline fundamentally lacks.

**Preferred initial design.** In particle blocks 7 and 8, construct compact,
receiver-conditioned neighbor factors from particle states and existing pair
features. Start with rank-32 factors and learned products giving three- and
four-body terms, counting the receiver. Subtract repeated-index terms when
distinct constituents are required; normalize each order for its available
support, and retain lower-order/native messages for small jets. Project the
joint features into a residual particle update with baseline-preserving output
initialization. This tests whether joint energy-sharing, geometry and particle
properties help reject QCD look-alikes while improving class separation.

Products of reduced neighbor sums and repeated-index corrections are preferred
to explicit triplet/quadruplet enumeration. No full cubic/quartic constituent
tensor, hard prong assignment or replacement equivariant backbone is intended.

**Distinctness and prior art.** Triangle updates compose two-hop relations to
update pairs; this computes simultaneous multi-neighbor evidence to update a
particle. Decay hypotheses enumerate selected prong combinations at readout;
this acts inside the backbone without assigning decay roles.
[MACE](https://arxiv.org/abs/2206.07697) motivates higher-body messages, but
[G-MACE](https://proceedings.neurips.cc/paper_files/paper/2023/file/ad1f2197941348b1c4373fd6c19ee0b4-Paper-Conference.pdf)
already includes jet tagging, and
[Energy-Energy Flow Networks](https://arxiv.org/abs/2510.06314) study higher-point
jet correlations. Neither higher-order jet features nor transferring MACE to
jets is a new claim. The potential contribution is an efficient,
State-EV-conditioned expansion whose interaction terms outperform equally
costly nonmultiplicative additions.

**Risks and cost.** Products may amplify noise, duplicate existing FFN
nonlinearities or exploit multiplicity shortcuts. Factorization limits which
joint patterns are represented; these are not arbitrary dense higher-order
interactions. Stable scaling, exact masking and repeated-index handling matter.
Extra pair-factor projections and saved backward activations still cost memory
and compute even without cubic tensors. No speedup is assumed.

## 3. Latent shower grammar

**Hypothesis.** A QCD jet may imitate several local signal features without
having the same coherent sequence of branching patterns. Score the consistency
of an entire clustering tree through compatible latent parent/child states,
rather than treating its splitting features independently.

**Preferred initial design.** Build one angular Cambridge/Aachen-style binary
tree over the retained constituents. Attach contextual features from final
State-EV particle states, subtree four-momenta and derived splitting variables.
Start with eight shared latent states per node and a factorized parent/children
compatibility model. Differentiable bottom-up sum-product inference marginalizes
latent assignments on this fixed tree; root and marginal-based summaries supply
a residual correction to native logits under the same cross-entropy loss.
Treat unordered children consistently. No truth ancestry, true-label-selected
path, separate backbone per class or sum over every possible tree is proposed.

A late tree pathway is preferred initially to changing particle processing at
every depth: it isolates the value of global structural compatibility while
reusing the successful representation. It is a discriminative latent model,
not automatically a normalized jet likelihood or recovered physical shower.

**Distinctness and prior art.** Selected relations encode tree-derived pair
descriptors; multiscale processing exchanges pooled region information; decay
hypotheses score a small set of prong combinations. None of those operations is
this explicit marginalization of jointly compatible states across the full
tree. Tree-based probabilistic discrimination is established in
[Binary JUNIPR](https://arxiv.org/abs/1906.10137); differentiable graphical-model
inference has precedent in
[Structured Attention Networks](https://arxiv.org/abs/1702.00887). The possible
contribution is contextual, efficiently marginalized shower-structure evidence
that adds measurable value beyond tree features and ordinary tree pooling.

**Risks and cost.** The clustering tree is a scaffold, not truth; its hard
choices may impose the wrong bias. Latent states can collapse, while contextual
potentials can hide a generic extra classifier. Factorized compatibility and
batched tree-level processing bound computation, but irregular dependencies,
tie handling and tree construction could recreate selected-model bottlenecks.
This has the greatest engineering uncertainty of the four candidates. Avoid
dataset-wide tree caches or per-jet persistent artifacts as a shortcut.

## 4. State-adaptive physical reference frames

**Hypothesis.** Energy sharing and angular structure may become easier to
recognize in a suitable rest frame. Let the current jet state choose useful
physical views, then use them to refine later particle interactions. The
information is derived from existing four-vectors, not new measurements.

**Preferred initial design.** After block 4, use shared particle scorers to
construct two soft, positive-weight composite four-vectors. Require valid
future-timelike frames, with a documented whole-jet fallback for unsupported or
near-null cases. Derive frame-relative energies and interparticle angles, using
Lorentz scalar products where possible instead of arbitrary spatial axes.
Reuse these two frames through blocks 5-8, supplying compact corrections to
attention biases and value conditioning while preserving native State-EV.
This lets later reasoning exploit the new views without multiple backbones.

Two frames provide alternative views without an expensive unrestricted frame
search. Preserve original energy scales and native features alongside them;
do not transform detector-frame impact parameters as though they were momentum
components. Frame weights depend on the input jet, never its true class.

**Distinctness and prior art.** This changes state-conditioned physical
coordinates used inside later interactions, rather than simply adding static
pair descriptors or scoring explicit decay combinations at readout.
[Lorentz Boost Networks](https://arxiv.org/abs/1812.09722) already learn particle
combinations and rest frames. The possible contribution is their adaptive
integration with State-EV message passing, not inventing learned boosts. This
is not an L-GATr replacement, and using physical frames alone does not make the
whole classifier Lorentz-equivariant, particularly with detector-frame inputs.

**Risks and cost.** Frames may collapse to equivalent views, duplicate existing
pair information, or obscure helpful lab-frame patterns. Near-lightlike boosts
and low-energy angle denominators need stable treatment. Shared projections and
reusing frames limit repeated work, but two new dense pair geometries can still
be costly. Stream their features rather than retaining every frame/pair/channel
combination; actual inference and training overhead remain unmeasured.

## Recommended priorities and next documents

1. **Adaptive regression:** first priority for a distinct, compact per-jet
   computation. Resolve useful key/value views and regularization without
   introducing a trivial self-prediction path.
2. **Factorized many-particle messages:** co-leading performance hypothesis.
   Resolve the exact interaction basis and distinct-constituent normalization;
   establish why products help beyond extra width and nonlinearities.
3. **Latent shower grammar:** ambitious structured-reasoning candidate. Resolve
   compatibility factorization and batched inference before committing to its
   full computational cost.
4. **Adaptive reference frames:** complementary physics-representation candidate.
   Resolve frame validity, robust features and feedback integration. Fourth is
   an experimentation priority, not a prediction that its gain will be smallest.

These are reasoned starting designs, not established optima. Keep the four
experiments independent and reserve combinations for later evidence. Their
individual plans should turn the preferred designs into precise specifications,
with measured benchmark admission before any future automatic production
submission. No parameter counts, FLOP ratios or walltimes for the additions are
claimed yet. A paper requires substantive, reproducible gains and a defensible
mechanism; borrowing a respected ingredient or improving one selected metric
does not establish either.
