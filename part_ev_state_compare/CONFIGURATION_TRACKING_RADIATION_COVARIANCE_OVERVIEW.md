# Configuration, tracking, radiation and covariance: four research candidates

Recorded: 2026-12-07. Research overview only; not implementation or production
authorization. This supplements, rather than replaces, the
[previous four-direction overview](FOUR_NEXT_STATE_EV_DIRECTIONS.md).

## Shared foundation and evidence boundary

These are four independent additions to [full LW State-EV ParT](model.py):
eight particle blocks, ordinary EV and rank-32 State-EV throughout, shared pair
stem with independent layerwise bias heads, and the native class-attention and
classifier route. Preserve noncompact capacity, native inputs/preprocessing and
128-particle retention; do not stack the four proposals initially.

Each targets one Tigris GH200, fresh seed 101, the full JetClass 100M training
pool and unchanged Ranger recipe: batch 512, 1,000,000 attempted updates and
50 validation checks, every 20,000 attempts. These are not dataset epochs.
Keep accuracy-based checkpoint selection; report accuracy and class-wise
background rejection at the same checkpoint. Keep independent test data sealed.
Additional control trainings require separate authorization, not implicit jobs.

Repository implementations establish mechanisms, not test improvements.
Preliminary curves, unfinished experiments and engineering failures are not
negative scientific findings. Published results below motivate hypotheses;
none establishes gains on our backbone. Later plans must benchmark backward
memory and end-to-end runtime before admitting production.

## 1. Distributional class-template matching

**Hypothesis and design.** Individually plausible particles may not collectively
form a convincing class configuration. Match the distribution of final
contextual particle features to a learned multi-part template for each class.
Start with 32-dimensional features and eight atoms per class. Entropy-regularized
transport couples allocations through finite source budgets and positive
template demands. Reuse one class-independent source-mass distribution in
every class comparison; classes do not compete for a single shared allocation.
Use bounded learned masses, not exclusively transverse-momentum weights, so
soft displaced tracks remain usable. Bounded background slack accommodates
irrelevant constituents without letting the entire template go unmatched.
Costs, coverage and matching residuals feed a zero-output-initialized correction
alongside native logits. All classes execute without inference labels.

Joint budgeting is the experiment: one suggestive particle cannot supply
unlimited evidence to every template component. Fractional transport can still
split that particle's mass; it does not guarantee distinct-particle assignments.
This might reject QCD look-alikes that satisfy separate cues but not their
joint distribution.

**Distinctness and precedent.** Our [transport attention](../part_ev_transport/README.md)
coordinates particle-to-particle messages; [class queries](../part_ev_class_hypothesis/README.md)
retrieve class-specific pair evidence. [Learned modes](../part_ev_modes/README.md)
compare one pooled jet vector with prototypes. Here allocation couples an
entire constituent distribution to a structured template.
[DeepEMD](https://openaccess.thecvf.com/content_CVPR_2020/papers/Zhang_DeepEMD_Few-Shot_Image_Classification_With_Differentiable_Earth_Movers_Distance_and_CVPR_2020_paper.pdf)
already classifies local feature sets through structured EMD matching;
[LOT](https://arxiv.org/abs/2008.08604) already applies optimal transport to
collider classification. The contribution would be a controlled study of
class-configuration allocation beyond State-EV, not inventing transport or
structured classifiers.

**Risk and decisive ablation.** Atom collapse, inappropriate mass constraints
and solver gradients could outweigh useful structure. Small templates avoid
class-expanded particle-pair banks, but iterative backward cost needs measuring.
Compare coupled allocation with independent atom retrieval using the same
features, atoms and scoring head.

## 2. Latent common-origin tracking

**Hypothesis.** Correlated track displacements may indicate shared production
origins more clearly than isolated impact-parameter magnitudes. Collective
consistency could help heavy-flavour classes reject superficially similar QCD
jets; it is not automatically useful for every class.

**Audit-gated design.** First establish measurement signs, units, reference
points, smearing and usable direction conventions. The
[native configuration](../particle_transformer/data/JetClass/JetClass_full.yaml)
applies tanh to impact-parameter values and clips their errors to [0, 1]; it
does not supply full track covariances. Do not blindly invert saturated values,
treat clipped errors as calibrated covariance, or assume straight trajectories
are adequate without checking.

If justified, introduce four soft common-origin factors after block six, with
prompt/unassigned routes. Contextual states propose charged-track memberships;
bounded differentiable fitting evaluates approximate direction-dependent
common-origin consistency. Prefer predicting observations through the known
preprocessing over reconstructing unavailable raw measurements. Feed residuals,
support and conditioning information into later particle processing and
readout, retaining the native route. Begin with classification supervision only:
no added truth vertices, track-origin labels or measurements. If the audit
cannot support meaningful geometry, stop or explicitly revise the proposal;
generic clustering is not an equivalent substitute.

**Distinctness and precedent.** Unlike decay combinations or shower trees,
this concerns detector displacement geometry, not momentum branching.
Unlike [adaptive regression](../part_ev_regression/README.md), the fit tests a
specific measurement-consistency hypothesis rather than learned feature
predictability. [NDIVE](https://arxiv.org/pdf/2310.12804) demonstrates
differentiable vertex fitting in transformer flavour tagging, but uses perigee
parameters, covariances and truth-supervised vertex/auxiliary objectives.
Our restricted-input, classification-only experiment is materially different;
its outputs would be common-origin evidence, not precision vertex reconstruction
or calibrated physical chi-square probabilities.

**Risk and decisive ablation.** Nearly parallel tracks, sparse support,
assignment collapse and missing covariance may defeat identifiable fitting.
Small batched GPU fits are plausible; per-jet CPU optimization is undesirable.
Keep grouping and readout unchanged but remove direction-dependent fit residuals
to test whether geometry, rather than extra slots, supplies the benefit.

## 3. Soft-radiation coherence

**Hypothesis and design.** Jets with similar hard prongs can differ in where
softer radiation appears relative to those prongs. Explicit antenna-inspired
dependence may expose colour-connection evidence that generic attention learns
less efficiently, improving rejection where hard kinematics alone are ambiguous.

Use a late branch with approximately four context-informed hard axes, retaining
all native particles. Score softer retained constituents against axis pairs
through regularized antenna-inspired angular/energy features, alongside
independent-emitter alternatives. Aggregate pair-conditioned emission evidence
into a residual logit correction. Smooth softness weighting and unsupported-axis
handling are preferable to silently discarding particles. The branch operates
over particles times a small number of axis pairs, not dense constituent
triplets. Stabilizing collinear limits and axis gradients is essential.

**Distinctness and precedent.** A hard/soft split alone is insufficient.
[Decay combinations](../part_ev_decay_hypotheses/README.md) evaluate composite
hard configurations; [many-particle messages](../part_ev_manybody/README.md)
encode generic joint products; shower grammar reasons over a fixed scaffold.
This tests a specific emission-pattern dependence around paired emitters.
The [jet colour ring](https://arxiv.org/abs/2006.10480) derives discrimination
from soft-limit matrix-element ratios, optimal only within its approximation.
[Lund-plane Higgs tagging](https://arxiv.org/abs/2105.03989) also establishes
radiation-sensitive classification precedent. The potential contribution is
learnable contextual antenna evidence beyond State-EV, not discovering colour
flow as a tagging tool.

**Risk and decisive ablation.** Wrong axes, hadronization/detector dependence
and loss of soft particles through retention limits may erase the signal.
We observe neither the full colour graph nor out-of-jet radiation and define
no exact shower likelihood. Compare the same axes, softness weights and head
using independent-emitter kernels without pair-antenna dependence. Otherwise
any improvement could merely reflect generic hard/soft processing.

## 4. Covariance-geometry readout

**Hypothesis and design.** Two jets may have similar means and marginal
variances but different correlations between learned particle features.
Expose this cross-channel structure directly instead of relying on class
attention to reconstruct it.

Project final states to approximately 32 channels; compute masked means and
the full within-jet covariance. Use support-aware shrinkage and a stable,
GPU-friendly matrix-square-root representation, retaining overall scale and
multiplicity alongside normalized geometry. Fuse it through a residual head
beside the native classifier. These are covariances of contextual features,
not measurement uncertainties, independent samples or a Gaussian jet likelihood.

**Distinctness and precedent.** Existing EV variance uses marginal moments;
[support aggregation](../part_ev_support/README.md) supplies weighted means and
counts. Regression uses cross-statistics to predict particle views and expose
leave-one-out innovations. This proposal instead classifies global off-diagonal
structure. [iSQRT-COV](https://arxiv.org/abs/1712.01034) already establishes
matrix-square-root covariance pooling in vision. Standalone novelty is
comparatively weak: a useful result would establish what second-order structure
adds beyond a strong jet backbone, not a new pooling principle.

**Risk and decisive ablation.** Small jets yield noisy, rank-deficient covariance;
contextual correlations may be redundant. Projected covariance costs roughly
particles times squared feature width, plus small matrix iterations, without a
new particle-pair bank. Compare full covariance with mean-plus-diagonal features,
preserving count and scale in both. Separately authorize a capacity-matched
head control before attributing gains to covariance rather than extra capacity.

## Recommended priorities

Research priority: template matching first; common-origin tracking second
conditional on a successful audit; radiation coherence third; covariance fourth.
Audit tracking conventions early before investing in its solver.

Engineering confidence is highest for covariance, moderate for small-template
matching, moderate for radiation, and conditional for tracking. Confidence in
performance improvement is substantially lower for all four: matching offers
the best current balance; tracking has strong physical motivation but the
largest input limitations; radiation is plausible but fragile; covariance is a
practical, incremental bet. None has demonstrated gains here. Mechanism ablations,
compatible controls and eventual repeated-seed evidence are needed to turn an
interesting validation result into a defensible research claim.
