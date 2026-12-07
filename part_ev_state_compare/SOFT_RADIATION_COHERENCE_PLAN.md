# Soft-radiation coherence on full layerwise State-EV ParT

Recorded: 2026-12-07. **Implementation specification only.**
This document implements no model, changes no environment/campaign/queue,
submits no jobs and opens no independent test data.

Implementation status (2026-12-07): the independent `part_ev_radiation` model,
benchmark/admission and initially queued automatic production dispatcher are
implemented. See [queue instructions and actual verification](../part_ev_radiation/README.md)
and [documented numerical/engineering decisions](../part_ev_radiation/IMPLEMENTATION_DECISIONS.md).
This plan remains the scientific specification, not GPU admission or a
classification-performance claim. No jobs were submitted during implementation.

Starting hypothesis:
[the four-candidate overview](CONFIGURATION_TRACKING_RADIATION_COVARIANCE_OVERVIEW.md).
Target: one independent candidate on one Tigris GH200, with the unchanged full
JetClass/Ranger schedule and a benchmark-gated automatic production dispatcher.

## 1. Research question and concrete primary design

Can explicitly comparing **paired-emitter antenna patterns against additive
independent-emitter patterns** expose useful information that our strong
LW State-EV backbone learns less efficiently?

Hard prong configurations alone do not specify where softer radiation should
appear. Radiation distributed between or around two candidate emitters can
reflect colour connections. But a detector constituent is not an identified
soft gluon, and a learned axis is not a known parton. The experiment is an
antenna-inspired inductive bias, not reconstruction of a complete colour graph.

Choose one late residual branch:

1. Use final particle states H8 to build a bounded 32-channel contextual view.
2. Find up to four geometry-seeded hard cores, then perform exactly three
   differentiable, shared contextual axis-refinement rounds.
3. For all six unordered axis pairs, score every retained geometrically usable
   constituent through regularized antenna and independent-emitter kernels at
   two angular scales.
4. Use both soft-pT-weighted and soft-count-weighted views. Retain normalized
   pattern contrasts **and** relative kernel amplitude; normalization alone
   would cancel the antenna's opening-angle numerator.
5. Encode pair evidence with a shared network and invariant pooling, then add a
   zero-output-initialized correction beside the untouched native classifier.

Do not add particle-message feedback in this first experiment. H8 already
contains all eight State-EV blocks; a late branch isolates the radiation
hypothesis and avoids conflating it with another attention/value modification.
This is a deliberate primary choice, not an assertion that readout-only
integration is universally best.

The main expected opportunity is useful classification/rejection information
beyond hard morphology, especially where colour configurations differ.
There is no promised gain, no assumed improvement for every JetClass category,
and no estimated numerical accuracy or rejection increase.

## 2. Research basis, prior art and novelty boundaries

[Gallicchio and Schwartz, Seeing in Color](https://arxiv.org/abs/1001.5027)
introduced jet pull as a practical handle on colour-flow information connecting
jets. Colour-sensitive classification is therefore established, not a new claim.

[Buckley et al., An Optimal Observable for Color Singlet Identification](https://arxiv.org/html/2006.10480v2)
derive the jet colour ring from a soft-limit matrix-element ratio, optimal only
under their approximations. Their discussion also shows why performance can
deteriorate without the appropriate flavour/constituent restrictions. Our
multi-axis, detector-input ten-class model must not inherit that optimality
claim or assume flavour-identified emitters.

[Dreyer, Salam and Soyez, The Lund Jet Plane](https://arxiv.org/abs/1807.04758)
establish declustering-based representations of radiation and their use for
tagging. [Khosa and Marzani](https://arxiv.org/pdf/2105.03989) study Higgs tagging
with Lund-plane images and compare with the colour ring, including differences
between heavy- and light-parton final states. A useful single observable in one
binary task does not establish broad gains over our full classifier.

[Cavallini et al.](https://arxiv.org/pdf/2112.09650) combine colour-sensitive
observables with Lund-plane information and study detector effects. Their
results motivate explicitly testing detector robustness rather than assuming
parton-level patterns survive unchanged.

[Chakraborty, Lim and Nojiri](https://arxiv.org/abs/1904.02092) already use
interpretable two-point jet spectra for colour-sensitive two-prong
classification. [Jet Flow Networks](https://arxiv.org/abs/2305.08979) further
study soft/collinear sensitivity and discrimination using reconstructed subjets.
Neither generic hard/soft processing nor neural radiation summaries are new.

The possible contribution is a **controlled, contextual antenna-versus-additive
radiation pathway in full LW State-EV**, with count and pT views, explicit
normalization/amplitude accounting and a serious mechanism ablation.
Differentiable substructure, physical kernels, set pooling and residual heads
are established tools. Check broader literature again before a paper novelty
claim; this plan does not certify first use.

The soft angular eikonal motivates the construction below, but we omit unknown
colour operators, external legs, coupling/running scales, emissions outside
the retained jet, virtual corrections and shower histories. No exact matrix
element, normalized shower probability or generative likelihood is defined.

## 3. Repository and input contract

Relevant inspected integration points:

- [Full comparison model](model.py): state_layerwise has 2,327,462 parameters,
  eight width-128 particle blocks, eight heads, ordinary EV and rank-32
  State-EV throughout, shared pair stem and independent layerwise bias heads.
- [Native fullscale model](../part_ev_fullscale/model.py): source-pinned Weaver
  0.4.17, native class attention/normalization/classifier and initialization.
- [JetClass YAML](../particle_transformer/data/JetClass/JetClass_full.yaml) and
  [strict streaming data code](../part_ev_fullscale/data.py).
- [Decay-hypothesis slots/head](../part_ev_decay_hypotheses/slots.py),
  [multiscale geometry](../part_ev_multiscale/geometry.py),
  [physical frames](../part_ev_reference_frames/geometry.py),
  [many-particle messages](../part_ev_manybody/README.md) and
  [shower grammar](../part_ev_shower_grammar/README.md).
- [Class-template forward](../part_ev_class_template/model.py) and its
  [lifecycle](../part_ev_class_template/README.md) as reviewed engineering
  references for a late independent candidate, not an admission dependency.

Keep the four public inputs: points [B,2,N], features [B,17,N],
vectors [B,4,N] in px,py,pz,E order and mask [B,1,N], N<=128.
Native features/vectors use wrap padding but the mask is constant-padded:
wrapped entries are not additional radiation or axis support.

Stored deta has a hemisphere convention and is not an absolute physical
rapidity. Derive the branch's rapidity/azimuth from the native four-vectors,
not by treating deta as a detector coordinate. Do not use observer-only jet
variables as extra inputs.

Native IP values remain tanh-transformed and their error fields clipped as
specified by the YAML. Do not invert them, boost them, derive track origins or
change their meaning. They can influence H8, like all existing native features;
the new physical formulas use only supplied four-vectors and derived axes.

Retain all native particles and the 128-particle limit, trimmer, pair stem,
FFNs, native attention/dropout, all eight full State-EV branches, two class
blocks and original classifier. No compact/selected substitute, extra class
queries, previous extension stacked into the model, or donor weights.

## 4. Frozen science, numerical choices and schedule

Primary constants, to be encoded in a future immutable config:

| Setting | Primary value |
| --- | --- |
| Axis capacity / unordered pairs | 4 / 6 |
| Context view | LN(128), 128→64 SiLU→32 tanh |
| Hardness fraction scale | z_h=0.02 |
| Farthest-seed separation scale | r_seed=0.10 in rapidity–azimuth distance |
| Axis refinement | 3 rounds; sigma_axis=0.12; contextual score bound 2 |
| Physical seed anchoring | alpha=0.25 |
| Softness scale | pT_soft=0.10 times the pair's harmonic hard scale |
| Kernel smoothing | delta=0.02 and 0.08; epsilon_delta=delta^2/2 |
| Pair-separation support scale | r_sep=0.05 |
| Axis-fraction / soft-mass support scales | 0.02 / 0.02 |
| Geometry-only numerical pT eligibility | pT>=1e-9 GeV, not a physics track cut |
| Branch arithmetic | FP64 geometry/axis reductions/kernels/statistics; FP32 neural layers |
| Pair encoder | 356→128 SiLU→64 SiLU→32 tanh |
| Final adapter | 199→128 SiLU→10 |
| Pair pooling | Mean and normalized logsumexp, beta=2 |
| Additional trainable objective | None |

These are justified initial settings, not tuning outcomes or detector-resolution
measurements. The two delta values are smoothing scales, not promises about
tracking/calorimeter resolution. Any material change after benchmark admission
requires new science identity and appropriate new evidence.

Fresh seed 101, full 100M training pool, batch 512, 1,000,000 **attempted**
updates and fifty 1.28M-event validations every 20,000 attempts. These are not
full dataset epochs.

Preserve the [Ranger recipe](../part_ev_fullscale/protocol.py): RAdam plus
Lookahead, betas (0.95,0.999), epsilon 1e-5, zero weight decay, Lookahead k=6,
alpha=.5, native start/end LR and late schedule, no new gradient clipping,
no early stopping and accuracy-based first-tie checkpoint selection.
AMP-skipped attempts consume data/schedule progress but not successful optimizer
or Lookahead updates. Keep continuous private train/validation streams.

Use one GH200, global/local batch 512, native single-rank BatchNorm, workers=2,
threads=4. Native training uses FP16 autocast, FP32 master parameters and
GradScaler; validation/inference uses FP32 neural execution with the physical
branch still FP64. Record TF32/cuDNN/runtime settings rather than change them
silently. No test-time parameter updates or state shared between jets.

## 5. Physical coordinates, validity and shapes

### 5.1 Causal branch proxy and rapidity

Mask padding before arithmetic. Require finite valid vectors and nonnegative
energy. For a small native-FP32 causal deficit satisfying

\[
 0<|\vec p|-E\le10^{-5}\max(E,|\vec p|,10^{-9}\ {\rm GeV}),
\]

allow a branch-only proxy E_hat=max(E,|p|). Record every such lift.
A larger deficit, negative energy or a nonfinite valid input is a physical
health failure, not permission to repair native input or hide the branch.
The native model always receives its unchanged vectors.

For geometrically usable particles, pT>=1e-9 GeV, define

\[
 m^2=(\widehat E-|\vec p|)(\widehat E+|\vec p|),\quad
 m_T=\sqrt{p_T^2+m^2},\quad
 y=\operatorname{asinh}(p_z/m_T),\quad \phi=\operatorname{atan2}(p_y,p_x).
\]

Use FP64 and a roundoff check before any nonnegative mass correction.
For FP64 composite sums, require E>=|p| or a deficit <=1e-12 times
max(E,|p|,1e-9 GeV); only the latter permits a recorded branch-only lift.
Larger composite deficits are fatal, not an additional loose input tolerance.
Safe dummy vectors/denominators precede evaluation for unusable rows; do not
evaluate 0 times NaN or atan2(0,0) and hope a later mask fixes backward.

Zero/near-zero-pT constituents remain native inputs; only their undefined
angular contribution is absent from this branch. Count/report those exclusions.
Do not discard ordinary low-pT charged tracks: the threshold is a numerical
direction guard, not grooming. Jets with fewer than three usable constituents,
fewer than two active axes, or undefined retained-jet transverse direction have
exactly zero new correction.

If an active refined composite itself has pT<1e-9 GeV, the whole new branch
is unsupported for that jet for the remainder of the forward. Use finite
dummies for arithmetic, record the event, and do not replace its seed, add an
extra refinement or silently renormalize a different axis set. Require zero
such direction failures in ordinary real-stream benchmark evidence; synthetic
degenerate fixtures must verify the explicit zero-correction behavior.

Define S=sum_i pT_i over usable rows, z_i=pT_i/S, n=usable count and
P_J=sum usable proxy vectors. P_J is a derived retained-jet reference, not an
observer-only full jet. Its rapidity/azimuth give canonical relative coordinates
for seed tie-breaking.

### 5.2 Null-direction proxy and angular distance

For a particle or physical composite with rapidity y and azimuth phi, define

\[
 q(y,\phi)=(\cosh y,\cos\phi,\sin\phi,\sinh y).
\]

This auxiliary vector is null in (+---) convention. It is a massless direction
at the object's rapidity, **not the object's measured massive four-vector**.
Keep that approximation explicit.

For two such directions,

\[
 d_{ab}=q_a\cdot q_b
 =\cosh(y_a-y_b)-\cos(\phi_a-\phi_b)
 =2\sinh^2((y_a-y_b)/2)+2\sin^2((\phi_a-\phi_b)/2).
\]

Use the last expression to avoid cancellation at collinearity. For axis
refinement and support, use

\[
 D_{ab}^2=(y_a-y_b)^2+
 \operatorname{wrap}(\phi_a-\phi_b)^2,
\]

with wrap=atan2(sin,cos). Kernel distances d need no wrapped angle or square root.
The refinement chart has the usual azimuth branch boundary; gradients are
piecewise there, not claimed globally smooth.

### 5.3 Tensor interfaces

| Quantity | Shape at capacity | Dtype |
| --- | --- | --- |
| Final native H8 / class context | [B,N,128] / [B,128] | Native, then FP32 branch copy |
| Context X | [B,N,32] | FP32 |
| Proxy vectors, coordinates | [B,N,4], [B,N,2] | FP64 |
| Seed/axis vectors and masks | [B,4,4], [B,4] | FP64 / bool |
| Assignments | [B,N,4] | FP64 |
| Axis contextual means | [B,4,32] | FP64 internal |
| Axis–particle distances | [B,4,N] | FP64 |
| Pair/view log weights | [B,6,2,2,N] | FP64 |
| One pair/view summary | [B,6,2,2,70] | FP64 → FP32 |
| Pair encoder input/output | [B,6,356] / [B,6,32] | FP32 |
| Invariant global summary | [B,71] | FP32 |

The two view dimensions are pT/count and delta scale. No [B,N,N,N] or
class-expanded particle-pair tensor is allowed.

## 6. Four hard axes without uniform-slot initialization collapse

### 6.1 Deterministic geometric seeds

All ranking decisions are detached, input-order-independent and per jet.
No trainable seed positions or absolute detector-coordinate parameters.

Choose the first seed with maximal pT. For each of the next three seeds,
score candidate i by

\[
 s_i=p_{Ti}\,{D_{i,\rm nearest}^2\over
                         D_{i,\rm nearest}^2+r_{\rm seed}^2}.
\]

Select the maximal positive score among usable rows not already at a selected
direction. Stop if no positive score remains; unused axes are masked.
This uses four vectorized passes over particles, not a full clustering tree or
a CPU per-jet routine.

Resolve exact score ties lexicographically using physical, retained-jet-relative
keys: delta-y, wrapped delta-phi, pT, mass squared, then complete proxy components
in the jet-azimuth-rotated frame. Never use input index or a hidden random draw.
Where the chosen complete physical key has duplicates, construct its anchor as
the mean of all matching vectors. Equal duplicates then share the conditional
input gradient instead of routing it arbitrarily to the first row.

Record seed ties and first/second score margins. The mathematical selection
rule is permutation-invariant; finite-precision near-ranking ambiguities require
explicit diagnostics and stable test fixtures. Do not claim a hard ranking is
globally differentiable or require a central derivative across a changed seed
cell. At exact duplicate keys, test forward invariance and the declared
shared-gradient rule.

A seed is a geometric initialization, not a truth parton, b-tagged subjet or
exclusive reconstructed jet. If the source contains duplicate physical entries,
their counts do not establish independent emitters.

### 6.2 Contextual positive-composite refinement

Let h_i=z_i/(z_i+z_h). This hardens axis construction without removing softer
particles from radiation scoring. Define the contextual vector
X_i=tanh(V2 SiLU(V1 LN(H8_i))) as in Section 4; X is not the scalar azimuth phi.

Initialize axis P_a^(0) to its seed proxy. Compute an initial spatial assignment

\[
 m_{ia}^{(0)}=\operatorname{softmax}_{a\ {\rm active}}
       [-D_{ia}^2/(2\sigma_{\rm axis}^2)]
\]

and contextual mean

\[
 c_a^{(0)}
 ={\sum_i m_{ia}^{(0)}h_ip_{Ti}X_i
      \over\sum_i m_{ia}^{(0)}h_ip_{Ti}}.
\]

For t=0,1,2, perform exactly

\[
 L_{ia}^{(t+1)}
 =-D_{i,a^{(t)}}^2/(2\sigma_{\rm axis}^2)
  +2\tanh(X_i\cdot c_a^{(t)}/\sqrt{32}),
\]
\[
 m_{ia}^{(t+1)}=\operatorname{softmax}_{a\ {\rm active}} L_{ia}^{(t+1)},
\]
\[
 P_a^{(t+1)}
 =\alpha P_{{\rm seed},a}
 +(1-\alpha)\sum_i m_{ia}^{(t+1)}h_i\,\widehat p_i,\qquad
 c_a^{(t+1)}
 ={\sum_i m_{ia}^{(t+1)}h_ip_{Ti}X_i
       \over\sum_i m_{ia}^{(t+1)}h_ip_{Ti}}.
\]

Use final P^(3), c^(3), m^(3). The final contextual mean and physical composite
refer to the same assignment. Do not do an unrecorded fourth E-step.

Assignments are normalized only over active axes and valid rows. An all-inactive
jet uses a finite dummy softmax row and is then completely masked, not softmax
of all negative infinities. Guard empty contextual means explicitly.

These are nonnegative combinations of future-causal proxy vectors.
Their total is alpha times the seed sum plus (1-alpha) times sum h_i p_i,
**not** the original jet sum. They are hard-emitter proxies, not a claimed
exclusive physical decay partition. Do not infer mass reconstruction accuracy
from this construction.

The anchor limits collapse and gives distinct initial geometry. Bounded
contextual scores let H8 adjust the geometry without arbitrary unbounded
attention. No balance/entropy/axis-separation auxiliary loss is added.

Within fixed seed/mask cells, differentiate through all assignments, composites,
directions, contextual means and three rounds. The discrete ranking itself
has no pathwise derivative. Raw measured-vector derivatives are tested in the
standalone physical core; native production trimming remains under its
unchanged no-grad input handling. Gradients from classification to H8 and the
new view parameters through refined axes must remain attached.

## 7. Soft-particle views and pair support

For each active final axis, define its nonnegative coefficient on particle i:

\[
 \xi_{ia}=\alpha\,\tau_{ia}+(1-\alpha)m_{ia}^{(3)}h_i,
\]

where tau is the normalized matching-key anchor membership. Thus
P_a=sum_i xi_ia p_i. Define

\[
 H_a=\sum_i\xi_{ia}p_{Ti},\quad f_a=H_a/S,\quad
 N_a={H_a^2\over\sum_i(\xi_{ia}p_{Ti})^2}.
\]

H_a is scalar constituent pT support, not necessarily the transverse magnitude
of P_a. Guard unsupported denominators; a single hard constituent is a valid
emitter proxy and is not forced to have multi-track support.

Measure assignment overlap by

\[
 O_{ab}={\sum_i p_{Ti}m_{ia}m_{ib}\over
        \sqrt{(\sum_i p_{Ti}m_{ia}^2)(\sum_i p_{Ti}m_{ib}^2)}}.
\]

This is a similarity of memberships, not a probability that two physical
partons coincide. Require [0,1] up to FP64 roundoff, rejecting larger violations.

Use the harmonic hard scale and smooth pair-specific softness

\[
 H_{ab}={2H_aH_b\over H_a+H_b},\qquad
 \sigma_{abi}={1\over1+[p_{Ti}/(0.10H_{ab})]^2}.
\]

Before ratios, supply safe inactive denominators and zero all inactive results.
The two base measures are

\[
 u_{abi}^{p_T}=\sigma_{abi}z_i,\qquad
 u_{abi}^{C}=\sigma_{abi}/n.
\]

All usable retained particles can contribute; no highest-emission selection,
hard grooming, IP-based cut or removal by axis membership. A soft charged track
has a count-view path that does not vanish solely because its pT fraction is
small. There is no assertion that each weighted constituent is perturbatively
soft; sigma smoothly emphasizes that regime rather than proves it.

Let U_v=sum_i u_i^v and N_v=U_v^2/sum_i (u_i^v)^2 for v=pT,C.
Do not demand multiple effective soft emissions: a single resolved soft emission
can be informative. Counts/effective supports refer to weighted entries, not
independent physical samples.

Define the pair gate

\[
 g_{ab}=I_{\rm active}\,
 {f_a\over f_a+.02}{f_b\over f_b+.02}\,
 {D_{ab}^2\over D_{ab}^2+.05^2}\,
 (1-O_{ab})\,{U_C\over U_C+.02}.
\]

It vanishes for absent/coincident/fully overlapping axes and shrinks weak pairs.
Use linear overlap suppression rather than squaring it, to avoid unnecessarily
starving partially overlapping but resolved boosted cores of gradient.
Compute exact zero for the declared unsupported cases. Do not renormalize away
all weak support or force four axes to count as four emitters.

There is deliberately no full nonlinear leave-one-particle-out axis refit.
Radiator constituents also influence H8 and refined axes. Hard-biased composites
reduce but do not remove that self-dependence. Do not claim independent
held-out emissions; test fixed-axis references and soft-particle perturbations.

## 8. Antenna versus additive-emitter kernels

For each pair ab, particle i and smoothing scale delta, let

\[
 a_i=d_{ai}+\epsilon_\delta,\quad b_i=d_{bi}+\epsilon_\delta,\quad
 \epsilon_\delta=\delta^2/2,
\]
\[
 K^A_{abi}={d_{ab}\over a_ib_i},\qquad
 K^I_{abi}={1\over a_i}+{1\over b_i}.
\]

A is the positive angular antenna-inspired kernel. I is a specified additive
independent-emitter reference, **not the complete QCD background amplitude**.
The supplied directions have been projected to null rays; no unknown colour
factors, negative interference coefficients, external colour partner or
unobserved energy is invented.

Both kernels are dimensionless angular surrogates. We do not include the
soft-gluon energy denominator as a likelihood: measured pT/count weighting
defines our discriminative summaries instead.

For any noncoincident pair,

\[
 {K^A_i\over K^I_i}={d_{ab}\over d_{ai}+d_{bi}+2\epsilon_\delta}=r_i .
\]

In the small-angle, unsmoothed limit this is proportional to the inverse
colour-ring geometry. The numerator and simultaneous dependence on both
endpoints distinguish the antenna from a sum of unary emitter kernels.

### 8.1 Normalized patterns without losing the opening amplitude

For each base view u, use log-domain normalization:

\[
 \log \pi^A_i=\log u_i-\log a_i-\log b_i
       -\operatorname{LSE}_j(\log u_j-\log a_j-\log b_j),
\]
\[
 \log \pi^I_i=\log u_i+\log(e^{-\log a_i}+e^{-\log b_i})
       -\operatorname{LSE}_j[\log u_j+\log(e^{-\log a_j}+e^{-\log b_j})].
\]

Use logaddexp for the inner sum. Keep masks outside log evaluation through safe
arguments, then explicitly zero invalid probabilities.

The constant d_ab **cancels from normalized pi_A**. Do not claim that pi_A alone
preserves antenna strength or opening-angle information.

Retain the relative kernel mass through the stable identity

\[
 R_{ab}^{v,\delta}
 ={ \sum_i u_i K^A_i\over\sum_i u_i K^I_i}
 =\sum_i\pi^I_i r_i .
\]

This avoids log(d_ab) at collapse. At d_ab=0, the physical A and R are zero.
The finite shape formula pi_A has a continuous computational extension there;
it is not a physical nonzero antenna, and the whole pair correction is gated
to zero. No epsilon is secretly added to the opening numerator.

These distributions normalize weights **over observed constituents**, not over
all angular phase space. R is a ratio of weighted kernel sums, not a Poisson
emission rate, integrated antenna probability or calibrated likelihood ratio.

### 8.2 One 70-channel summary per view/scale

Let p0_i=u_i/U and B(x)=log1p(x)/(1+log1p(x)), x>=0.
For each of four view/scale combinations compute:

- mu_I=sum_i pi_I_i X_i (32 channels).
- Delta_mu=sum_i (pi_A_i-pi_I_i) X_i (32 channels).
- B(R).
- sum_i p0_i B(r_i).
- sum_i p0_i B(r_i)^2.
- Jensen–Shannon divergence between pi_A and pi_I.
- N_A/n and N_I/n, where N_P=1/sum_i pi_P_i^2.

The last six are scalars: 32+32+6=70. Define JS with the exact finite
normalized distributions and logaddexp, giving [0,log 2] up to roundoff.
Use zero-row handling explicitly, not a blanket epsilon-modified probability
distribution or post-hoc marginal repair.

This supplies contextual evidence location, pure angular contrast, relative
amplitude and concentration. It does not assume that stronger antenna agreement
always means signal; the classifier learns the association with ten classes.

The native transformer or a sufficiently rich unary architecture can in
principle approximate these functions. The hypothesis is useful explicit
structure and sample/optimization efficiency, not an information-theoretic
impossibility for ordinary attention.


## 9. Shared pair encoder and native-plus-radiation classifier

### 9.1 Exactly 356 channels per pair

Concatenate:

- c_a+c_b and (c_a-c_b)^2: 64 contextual endpoint channels.
- Four 70-channel blocks, ordered pT/delta=.02, pT/.08, count/.02, count/.08:
  280 radiation channels.
- These twelve symmetric physical/support scalars:
  1. f_a+f_b.
  2. (f_a-f_b)^2.
  3. D_ab^2/(D_ab^2+R0^2), R0=.8.
  4. O_ab.
  5. (N_a+N_b)/(2n).
  6. (N_a-N_b)^2/n^2.
  7–8. U_pT and U_C.
  9–10. N_pT/n and N_C/n.
  11. g_ab.
  12. 4*f_a*f_b/(f_a+f_b)^2.

Guard unsupported scalars before division; absent pairs have all-zero inputs,
embedding and gate. Endpoint exchange must leave every channel invariant.
No raw axis index, absolute azimuth, class label, truth flavour or parent colour
assignment enters the encoder.

Use a shared MLP and support gate:

\[
 e_{ab}=g_{ab}\tanh[
 W_3\,\operatorname{SiLU}(W_2\,\operatorname{SiLU}(W_1 F_{ab}))],
\]

with widths 356→128→64→32, biases included. This is not a probability that ab
is a physical colour dipole. There is no requirement for edges to form a
perfect matching or satisfy a full colour graph.

### 9.2 Invariant summary and residual logits

For the fixed six slots, including zero unsupported entries, compute

\[
 \overline e={1\over6}\sum_{ab} e_{ab},\qquad
 e_{\rm LME}={\operatorname{LSE}_{ab}(2e_{ab})-\log6\over2}.
\]

Both are channel-wise, 32 channels each. Mean captures distributed evidence;
normalized logmeanexp retains stronger localized evidence without hard max
selection. It does not enumerate compatible disjoint dipole configurations.

Append seven scalars, total width 71:
n/128, active_axes/4, sum_a f_a, mean_pair(g), mean_pair(g^2),
mean_pair(U_pT), mean_pair(U_C). Missing pairs contribute zero.

Concatenate this with the native normalized class context z_native [B,128].
Use the 199→128→10 SiLU adapter and

\[
 g_J=I_{\rm jet}\,[1-\prod_{ab}(1-g_{ab})],\qquad
 \Delta\ell=g_J\,W_{\rm out}
       \operatorname{SiLU}(W_{\rm hidden}[z_{\rm native},s]),
\]
\[
 \ell_{\rm final}=\ell_{\rm native}+\Delta\ell.
\]

W_out includes its bias. Gate the **whole** adapter, including bias and native
context: otherwise unsupported jets could learn an unrelated extra classifier.
I_jet enforces the declared geometry/constituent/axis eligibility. When no
pair is supported, the correction is exactly zero.

No new attention call, alternate class token, inference-time class choice,
physical tracking transformation or per-particle feedback is added.

### 9.3 Initialization and count

Initialize the native state_layerwise model first. Construct new parameters
under an isolated SHA-derived CPU RNG scope based on seed 101/schema, preserving
native values/order, global RNG and trimmer counters.

Use ordinary LayerNorm initialization, Xavier hidden linears and zero hidden
biases. Only the final ten-class output weight/bias start at zero. Do not also
zero an upstream gate. Axis construction, kernels, health checks and all
statistics still execute at zero output; identity cannot hide invalid math.

| Added component | Parameters |
| --- | ---: |
| LN(128), contextual 128→64→32 view | 10,592 |
| Shared 356→128→64→32 pair MLP | 56,032 |
| Shared 199→128→10 fusion MLP | 26,890 |
| Total addition | 93,514 |
| Native backbone | 2,327,462 |
| Candidate total | 2,420,976 |

This is an analytic proposed count across sixteen new parameter tensors, not
measured implementation evidence. Axis seeds, refinement scores, smoothing,
gates and pooling have no additional learned parameters. Assert complete named
inventory and no aliases when implemented.

At startup final logits match the native route with aligned execution/RNG.
Upstream new-module gradients may be zero on the first step because the final
output is zero; active nonzero-head tests and later learning updates are
mandatory. Zero-head equivalence alone proves little about the mechanism.

## 10. Numerical, gradient and symmetry contracts

### 10.1 Precision and bounds

Run all vector-derived quantities, seed/axis geometry, axis contextual
reductions, score/assignment normalization, kernels, logsumexp probabilities,
JS and weighted moments in FP64. The view, pair encoder, fusion and final logit
addition run FP32 with autocast disabled. Native AMP remains unchanged.

Promote X to FP64 at contraction boundaries, then cast the small 356-channel
packet to FP32. Do not round the measured vectors or directions to FP16 first.
No FP64 particle-pair/native attention bank is introduced.

Require masks to exclude padded rows before nonlinear operations, and safe
inactive values before any log/division/atan2. Check finite preactivation
geometry/normalizers, not merely post-tanh or zero-gated output.
Also check each new normalization/linear preactivation before saturating
nonlinearities. Nonfinite forward physics/FP32 branch values are fatal.
Standard backward AMP overflow remains a separately recorded GradScaler skip
only when forward health passed; do not relabel a forward domain failure as
an ordinary skipped update.
Use logaddexp/logsumexp, not exp of unbounded kernel logits.

For normalized distributions, require valid-row sums within 1e-10 in FP64,
nonnegative probabilities, support within [1,n] where applicable, and
JS in [-1e-12,log(2)+1e-12]. O must lie in [-1e-10,1+1e-10].
Only clip declared roundoff excursions to their mathematical interval; larger
violations fail health. Negative moments/sums are not generally repaired.

Do not add epsilon to all denominators indiscriminately. Named smoothing
epsilon_delta is part of the scientific kernel; zero-row dummy denominators
only protect explicitly unsupported rows. These are different operations.

### 10.2 Collinear, overlapping and soft limits

- Collinear radiation at an axis: smoothing bounds kernels and derivatives;
  no 1/zero, unrecorded angular cut or forward-only clamp.
- Coincident axes: physical K_A and R vanish, computational shape extension is
  explicitly masked by g_ab. The complete correction vanishes if every pair
  collapses, including fusion bias/context.
- Overlap/weak axes: support gates decrease evidence without relabeling
  degenerate factors as distinct emitters.
- Vanishing radiator pT: pT-view mass decreases, but count-view mass need not.
  This deliberately retains potentially useful tracking/particle information.
- Collinear splitting can change count support, learned context, hardness and
  discrete seeds. Consequently **neither this branch nor the complete native
  classifier is claimed IRC safe**. Energy weighting in one subview does not
  change that fact.
- Native retention hides dropped constituents and out-of-jet radiation.
  Do not append an imagined energy-conserving completion or infer missing
  colour partners from an inaccessible full event.

### 10.3 Permutations and differentiation

Particle permutations must preserve final logits and pooled geometry within
declared reduction tolerances, and permute per-particle assignments.
Native stochastic trimming/dropout requires aligned RNG or trim=False for
deterministic tests.

Relabel active axis seeds and all associated tensors: refinement must be
equivariant, pair features reorder consistently, endpoint swapping is invariant,
and final pooling/logits remain invariant. Invalid slots do not gain occupancy
through a softmax dummy.

The geometry alone is invariant under common azimuth rotations and longitudinal
boosts of physical inputs in a stable selection cell, using true rapidity and
consistently transformed relative keys. Test these as core identities; they do
not establish full Lorentz equivariance of H8 or the detector-feature classifier.
The anchor/refinement uses retained constituents, not a known partonic frame.

Autograd must reach the contextual view, all three refinement rounds,
assignments, physical composites, both kernel normalizers, relative amplitude,
JS/weighted means, shared pair encoder and final residual. No detach of axes
or probabilities after seeded selection. Both numerator and denominator
gradients matter.

Differentiability is conditional on the discrete seed/validity cell and away
from azimuth chart boundaries. Test derivatives there; test one-sided/ranking
behavior separately at boundaries rather than falsely claiming a smooth
global clustering operator.

### 10.4 Graph lifetimes and recomputation

Checkpoint each refinement round with non-reentrant checkpointing and explicit
tensor arguments. After axis construction, process unordered pairs in tiles
of two; checkpoint complete tile statistics/encoding with explicit X,
coordinates, axes, assignments and masks.

Do not materialize [B,6,2,2,N,32] copies of particle features. Contract
probabilities with the shared [B,N,32] view using batched matrix products or
equivalent unexpanded reductions.

No mutable last-axis cache, hidden prior-forward state, CPU per-jet worker,
auxiliary GPU stream race or stochastic branch dropout. Preserve native
pair/state cleanup in finally blocks. Every forward has its own immutable
geometry arguments. Test two outstanding forwards before backward, an injected
exception, eval/train transitions and eager/checkpointed gradients.

Raw-vector gradients tested inside the physical core do not imply that the
native trimmer should stop using no-grad handling for observed inputs.
The trainable pathway through H8/refinement remains required.

## 11. Independent oracles and mechanism-specific tests

### 11.1 Physics and kernel references

Implement independent scalar FP64 references, not a second import of production
helpers:

1. Null-vector Minkowski dot versus the half-angle cylinder formula on ordinary
   cases; analytic/high-precision series for nearly collinear cases where the
   naive dot product itself cancels.
2. Direct scalar rational kernels versus log-domain normalized weights.
   Verify K_A/K_I=r and R=E_piI(r), including opening-angle amplitude and both
   views/scales.
3. Small-angle expansion versus exact cylinder geometry as angular scale shrinks.
   This checks an asymptotic relation, not equality at finite wide angle.
4. Independent causal/vector/rapidity reference, input roundoff lifts, massive
   composites, forward/azimuth-boundary directions and zero-pT dummy handling.
5. An exact scalar seed/reference loop using canonical physical keys, followed
   by an independently expressed three-round refinement. Compare seeds,
   assignments, composites, support, feature ordering and summaries.

No generated fixture may call production geometry to define its expected result.

### 11.2 Antenna dependence must be exercised

Use fixed-axis fixtures to isolate radiation from axis adaptation:

- Two equal hard emitters with radiation between them, near one endpoint and
  outside the pair. Do not assert that every middle point is the strongest
  antenna: compare the actual defined kernels and the independent reference.
- Keep endpoint contexts/hard scales fixed and move a soft constituent along
  a contour of equal additive intensity I. Verify that A/I can change:
  equality of unary intensity at one scale does not fix joint antenna geometry.
  Solve the contour with an independent scalar reference; use exact cylinder
  distances, not approximate small-angle coordinates as exact expectations.
- With one soft contribution, normalized A and I both concentrate on that
  contribution. The relative-amplitude channel must still distinguish differing
  A/I. This catches the opening-numerator cancellation bug.
- With multiple emissions, use identical X values to check pure angular
  channels, then distinct fixed context vectors to test pattern/context correlation.
- Compare equal means/marginal endpoint-distance summaries with different
  endpoint associations where geometrically realizable. Report which reference
  statistics actually match; do not claim every richer unary network is blind.
- Include no soft activity, a lone useful soft track, two distinct hard pairs,
  one weak extra axis, all coincident directions, identical duplicates,
  all-neutral jets, a soft displaced track, N=1,2,3,128 and wrap padding.

The nonzero-head candidate must respond through the antenna contrast/amplitude,
not only through native class context or hard pair metadata. Use controlled
weights/finite differences for this assertion, not hoped-for classification
labels on a synthetic event.

### 11.3 Value and gradient checks

Compare:

- Direct versus log-domain probability normalization and all seventy channels.
- Analytic identities and scalar loops versus vectorized/tiled contractions.
- Eager versus checkpointed forward/backward, including intermediate masses,
  means, support gates and all neural parameter gradients.
- Autograd versus central-difference directional gradients through physical
  vectors, X, refinements, smoothing-normalized kernels and encoder outputs.
- Whole-model active gradients to every native State-EV branch/layerwise bias,
  new view, pair MLP and fusion. Zero-head initialization is tested separately.

Initial predeclared ordinary FP64 bounds: value atol=1e-9, rtol=1e-8;
gradient atol=1e-8, rtol=1e-6 with finite-difference step-size convergence.
Near-zero quantities need absolute bounds. Extreme conditioned cases require
finite health plus documented condition/series-derived error envelopes, not
post-failure blanket tolerance increases.

Active FP32 packet/model comparisons: atol=2e-5, rtol=2e-4 for outputs;
atol=2e-4, rtol=1e-3 for gradients. Full native AMP comparisons against the same
program/reference may use atol/rtol=2e-3 for logits and atol=1e-3, rtol=1e-2
for gradients. The physical core keeps its stricter FP64 gates.

Report worst tensor paths, maximum absolute/normalized error and actual dtype.
Do not demand central derivatives at a changed seed, invalid-row boundary or
azimuth cut. Explicitly test those discrete cases for the documented behavior.

### 11.4 Integrated trainability and identity

Require exact fresh native parameter/RNG identity, aligned zero-output logits,
unchanged trimmer/pair/class-block execution and one native attention/dropout
calculation per block. Confirm no dormant extra parameters outside inventory.

A sixteen-successful-update learning smoke on physically valid, supported
fixtures must populate Ranger/Lookahead/scaler state, activate the final head
and subsequently give gradients/updates to the view and pair encoder.
It is a numerical trainability check, not proof of final efficacy.

Run inference batch-composition tests: no across-jet adaptation or fit memory
in eval. Account for expected native training BatchNorm behavior separately.

## 12. Ablations and scientific interpretation

The default pipeline submits **one full candidate only**. Each extra full
training below requires separate authorization.

### 12.1 Primary capacity-preserving additive-emitter comparison

Keep identical seeds, axis refinement, softness measures, delta scales, masks,
support policy, all 356 feature positions, encoders and training recipe.
Replace A by another explicitly additive unary reference

\[
 J_i={1\over d_{ai}+2\epsilon_\delta}
       +{1\over d_{bi}+2\epsilon_\delta}.
\]

Then replace pi_A by normalized u*J, r_i by J_i/I_i, R by E_piI(J/I), and
every contrast/JS/concentration consistently. No antenna product or d_ab
numerator enters that radiation branch. Opening/hard metadata remain shared
between arms to isolate the kernel choice rather than hide hard geometry from
the control.

This keeps the full feature/head capacity active, unlike simply zeroing the
antenna channels. It tests whether the particular joint antenna filter helps
beyond extra unary angular scales. A rich nonlinear unary architecture might
still approximate joint functions; the ablation tests an inductive bias, not
an impossibility theorem.

A fixed-input A:=I knockout is also useful diagnostically, but collapses some
channels to constants and is not the sole capacity-control claim.

### 12.2 Secondary questions

- Fixed geometric seeds versus contextual refinement: does adaptation help,
  or is the candidate mostly another fixed substructure observable?
- Pattern-only versus amplitude-only versus both, especially single-emission
  fixtures: test the normalization issue directly.
- pT-only versus pT-plus-count views: determine whether gains rely on useful
  soft tracking or generator-sensitive multiplicity information.
- One versus two smoothing scales, using identical inputs/schedule.
- Native classifier plus a capacity-matched late context head, if separately
  authorized, to test generic extra capacity.
- Permute direction–context associations **only inside the new branch** while
  preserving the native inputs; a deliberately unphysical diagnostic, not a
  replacement candidate.

Do not combine all old extensions or add a hyperparameter sweep silently.
A positive single-seed validation difference needs mechanism controls, further
seeds and eventual locked test evaluation before a strong paper conclusion.

## 13. Distinctness from our existing experiments and main risks

- Decay hypotheses classify composite hard configurations. Here the important
  evidence is the distribution of additional radiation relative to two axes,
  compared with an additive-emitter alternative.
- Multiscale processing exchanges local/global representations; a hard/soft
  split alone does not supply the specified antenna contrast.
- Physical reference frames derive adaptive geometric views/attention/value
  features. This branch uses detector-frame rapidity/azimuth radiation without
  boosts or changes to tracking.
- Many-particle messages encode general products of contextual roles; no
  soft-emission or colour-inspired kernel is prescribed there.
- Shower grammar reasons over latent assignments on a fixed clustering scaffold;
  neither its tree nor our emitter proxies are truth ancestry.
- Ordinary pairwise attention can in principle learn these relationships.
  Explicit filtered summaries may make them easier to exploit, or may simply
  be redundant. This is an empirical question.

Main scientific risks: axis proxies do not correspond to relevant emitters;
four axes miss complex topologies; dominant antenna singular regions swamp
useful wide-angle evidence; the independent-emitter reference is not the true
background; count information learns detector/generator artifacts; soft tracks
or wide-angle radiation were already removed by native retention; IP/context
cues dominate while angular coherence contributes little; and full State-EV
already captures most available structure.

Engineering risks: numerical axis/selection boundaries, log/causal handling,
weak/collapsed support, backward recomputation, unexpanded-contraction mistakes,
kernel-launch overhead and complete loader/Ranger continuation.
Small parameter count is not evidence of a short training runtime.

Existing implementations and early curves do not establish that previous ideas
failed scientifically. Do not label incomplete runs, benchmark failures or
unfinished evaluations as negative classification results. This candidate has
no completed performance evidence.


## 14. Repository integration and implementation sequence

Create an independent future package part_ev_radiation:

| Module | Responsibility |
| --- | --- |
| config.py | Frozen primary settings, count, recipe, precision, parity and resource policy. |
| geometry.py | Native-order px,py,pz,E validation/proxy, coordinates, stable angular identities. |
| axes.py | Canonical seeds, duplicate-key anchor means, three contextual refinements. |
| antenna.py | Two kernels/two views/two scales, stable normalizers and seventy-channel summaries. |
| head.py | Symmetric 356-channel pair packets, shared encoders, support-gated fusion. |
| model.py | Source-pinned late integration preserving one complete native forward. |
| oracle.py / verification.py | Independent scalar/physics/gradient/active-model tests. |
| runtime.py / restart.py | Native Ranger/scaler/loaders, complete state and restart evidence. |
| retention.py / engine.py | Transactional progress, bounded artifacts, train/evaluate/report. |
| benchmark.py / evidence.py | Raw measured probes and independent fail-closed admission. |
| protocol.py / submission.py / status.py | Snapshots, authority, storage, safe automatic dispatch and read-only progress. |
| README.md | Queue instructions and honest local/remote evidence boundaries. |

Proposed entrypoints are scripts/run_part_ev_radiation.py,
scripts/submit_part_ev_radiation.py, sbatch/run_part_ev_radiation.sh and
sbatch/submit_part_ev_radiation.sh. They are not created by this MD.

Reuse unchanged fullscale model/data/checkpoint/metric helpers and reviewed
class-template lifecycle patterns where appropriate. Do not import another
campaign's outputs, admit its hardware measurements as this candidate's evidence,
or modify its frozen source. Beware that some physical-frame helpers use
energy-first internal arrays; this branch's public order remains px,py,pz,E.
Any reuse needs an explicit conversion and tested shape/order identity.

Implementation sequence:

1. Lock equations/feature order/constants and input/physical-unit audit.
2. Implement scalar coordinate/kernel references, masking/causal/zero-row tests.
3. Implement vectorized canonical seeds/refinement with permutation/tie and
conditional gradient oracles.
4. Implement antenna/reference summaries and cancellation/collision fixtures.
5. Implement symmetric pair/fusion head, count/inventory and active gradients.
6. Integrate native-first initialization, source identity, one-MHA parity,
   cache cleanup and multi-forward checkpoint lifetimes.
7. Implement complete Ranger/cursor continuation and transactional storage;
   run populated exact/trajectory/real-stream probes.
8. Implement benchmark/evidence/admission and initially queued automatic
   dispatcher; mock all scheduler/retry/partial-submission paths.
9. Run local CPU tests, dependency-closure snapshot and shell/CLI checks.
   Report actual results and identify all remaining GH200-only evidence.

No in-place native monkey patch, shared environment edit, external compiler
backend, new dataset cache or mandatory additional full training is required.
Necessary scientific departures must be documented and reviewed rather than
silently changing the comparison.

## 15. Full continuation and transactional validation

### 15.1 Complete training payload

A restart is not just model weights. Serialize and authenticate:

- All model parameters/buffers, new view/pair/fusion tensors and named inventory,
  native BatchNorm buffers/trimmer counters and exact module modes.
- RAdam moments/counters/cache needed by the installed optimizer.
- Lookahead slow weights for every parameter and its update/synchronization
  counter; do not assume ordinary optimizer.state_dict includes everything.
- GradScaler scale/growth/backoff and overflow/skip accounting.
- Attempt, successful optimizer and Lookahead counters, LR/schedule position,
  complete immutable recipe, checkpoint-selection state and committed checks.
- Python, NumPy, Torch CPU, all CUDA RNG and private loader generators.
- Deterministic stream identities, file/entry order, consumed train/validation
  batch cursors, worker/fetch/prefetch policy and validation phase/start cursor.
- Source/science/YAML/input/runtime/environment identities, admitted evidence
  hashes and selected-weight references.

Per-jet seeds/axes/assignments/kernel banks are ephemeral forward intermediates,
not persistent memory. Recompute them for the next batch; do not serialize
autograd graphs or data-specific axis histories.

Save every 1,000 attempted updates, at validation transaction boundaries,
handled termination and completion. Keep the newest two committed full restart
states plus at most one temporary payload. Best-validation weights are separate:
resume from **latest complete state**, never from best weights alone.

### 15.2 Restore and stream replay

Recreate controlled model/optimizer/loaders, validate payload/inventory/authority,
restore full state and replay only data loading to the consumed cursors.
Restore saved global/private RNG, modes and trimmer state at the correct
boundary after replay. Do not run replayed model forwards, update BatchNorm,
advance optimizer/LR, redraw native dropout, or count replay as new exposure.

Actual ROOT replay must verify future batch hashes and model continuation, not
just a synthetic cursor counter. Include private worker generators/prefetch
effects. Streams stay continuous between validation checks; recreating a fresh
iterator every check is not the native schedule.

### 15.3 Atomic validation commit and completion

Before each 20k boundary validation, publish a complete pre-validation state
including its start cursor. Process exactly 1,280,000 validation events.
Stage check metrics/selected weights, flush/fsync, atomically publish payloads,
then atomically publish the authoritative index linking all hashes and cursors.
Keep referenced old generations until that index is durable.

Crash injection before/after every publication step must recover either the
old complete transaction or the new one. Resume an interrupted validation from
its saved start; no duplicate check, half-selected checkpoint or falsely advanced
validation cursor. Highest accuracy selects weights, first check on a tie.

A production completion marker requires all 1M attempts, fifty committed checks
and valid complete/selected payloads. Exit zero is insufficient.
Evaluate independently checks that completion record and all identities.

One long production allocation is intended. A pre-walltime deadline/TERM handler
must safely checkpoint and exit nonzero if incomplete; it must not release
afterok evaluation. Explicit reviewed resume can later reuse this frozen output
only when every previous writer/job is confirmed terminal. No hidden three-day
segmentation or duplicate production writers.

### 15.4 Exact serialization versus later trajectories

Immediately after save/load, require **bitwise equality** of every restored
tensor/buffer, optimizer moment, Lookahead state, scaler/RNG component, counter,
mode and cursor. Missing fields, dtype/shape drift and hash mismatch are not
tolerated numerical differences.

Separately compare uninterrupted-repeat, disk-restored and replay-restored
short trajectories on the admitted runtime. Start with populated Ranger state
across multiple six-update Lookahead cycles, active nonzero radiation heads,
a validation boundary, train/eval mode restoration and an actual AMP-overflow
skip fixture.

Use the predeclared short-trajectory floating full-state bound

\[
 |x-x_{\rm ref}|
 \le\min(10^{-4},10^{-5}+10^{-4}|x_{\rm ref}|).
\]

Counters, successful/skip schedules, data hashes, RNG and structural state remain
exact. Losses additionally require absolute difference <=2e-4 and
<=1e-4+1e-5*|reference loss|. Record worst paths, normalized errors and first
divergence for repeat and resume independently.

These bounds are short numerical consistency tests, not a guarantee of
million-step bitwise CUDA equality. A numerical difference between two
uninterrupted runs is relevant context, not permission to ignore a restore-
specific failure or loosen the gate after inspecting results.

## 16. Bounded persistent storage

Use only a new checkpoints/part_ev_radiation/<unique_id> output.
No deletion, relocation or mutation of existing campaigns, environments or data.
Resolve owned paths and reject symlink escapes. Prune only authenticated,
unreferenced owned generations after durable replacement.

For P=2,420,976, provision:

- Three full payloads including temporary, each <=24P+16 MiB.
- Four conservative selected/deployment/reference payloads, each <=8P+2 MiB.
- One final finite five-million-event validation prediction set,
  <=48 bytes/event including logits/labels/overhead: ten FP32 logits and one
  int32 class label use 44 bytes/event before bounded chunk/container overhead.
- <=256 MiB diagnostics/rolling logs and <=64 MiB metadata.
- <=2 GiB disposable benchmark evidence/artifacts, with no dataset cache.
- <=256 MiB dependency-complete frozen source.
- A 4 GiB operating reserve.

Conservative requested free-space budget:

\[
 3(24P+16\,{\rm MiB})+4(8P+2\,{\rm MiB})
 +5{,}000{,}000(48\,{\rm bytes})
 +256\,{\rm MiB}+64\,{\rm MiB}
 +2\,{\rm GiB}+256\,{\rm MiB}+4\,{\rm GiB}
 \simeq7.08\,{\rm GiB}.
\]

Measure populated checkpoint/weight/prediction sizes in the benchmark.
A bound breach requires an explicit corrected budget/retention decision, not
unrequested cleanup. No per-check prediction copies, per-event memberships,
axis banks, ROOT caches or unbounded profiler traces.

Retain two complete restart generations and at most their necessary selected
references plus temporary/final deployment payloads inside the stated envelope.
Validation/checkpoint indices are the reference authority, not filename age.

Plan/dispatch check actual free space against this campaign's **remaining owned
requirement** plus reserve, crediting only authenticated existing owned bytes.
Show other speculative campaign reservations as advisory; do not sum every
stale reservation into an arbitrary global refusal. Other jobs can consume
free space, so recheck before writes/large evaluation publications.
Never delete anything automatically to make an admission pass.

Sampled detached diagnostics every 1,000 attempts record collapse/support,
seed margins, axis motion, normalizers/contrast/JS, corrected-input counts,
gradient/logit scales, skips, throughput and allocated/reserved/host memory.
Record compact aggregates, not per-track/event dumps.

## 17. Benchmark, feasibility and substantive admission

### 17.1 Computational accounting

Axis seeding costs four O(BN) geometric passes. Refinement is O(BNKA*T)
with K=4,T=3,A=32 contextual channels, plus small physical reductions.
Radiation scoring scales with six pairs, two scales, two base views and N;
it does not enumerate all constituent triplets.

At B=512,N=128:

- A complete [B,6,2,2,N] FP64 probability/log bank is 12 MiB each, before
  other workspaces/gradients. Pair tiles of two reduce each tile bank to 4 MiB.
- The shared FP64 X copy is 16 MiB; do not replicate it for every view/pair.
  The prohibited expanded feature bank would alone be 384 MiB.
- Axis–particle distance/assignment banks are about 2 MiB each at capacity.
  Refinement backward retains/recomputes nonlinear coordinates and means.
- The contextual-view linears require about 0.671 billion MACs, pair MLP
  0.171 billion and fusion 0.014 billion per full-capacity forward:
  approximately 1.71 billion conventional two-FLOP MAC operations, before
  normalization/nonlinearities, FP64 physics and any backward/recomputation.
- Each pair/view contextual contraction across all pairs/views is about
  50.3 million FP64 MACs. Both means/contrasts, axis refinement, logarithms,
  softmax, trigonometric functions, support and backward add substantial work.

These counts are accounting, **not runtime measurements**. Profile view,
seeding/ties, each refinement round, geometry, kernels/normalization, statistics,
pair MLP, fusion, native blocks, loss/backward/optimizer, loader wait and I/O.
List uncounted/reduction/transcendental work; parameter count or matmul FLOPs
cannot determine GH200 time.

### 17.2 Resource proposal and real probes

Use the existing interpreter
/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python unchanged.

| Phase | Proposed allocation / initial limit |
| --- | --- |
| Prepare | CPU only; 8 CPUs, 64 GiB; 2 h |
| Benchmark | One GH200; 12 CPUs, 128 GiB; 5 h 30 min, internal work ceiling 5 h |
| Summary/admission | CPU only; 2 CPUs, 4 GiB; 15 min |
| Dependent dispatch | CPU only; 2 CPUs, 4 GiB; 30 min |
| Candidate train/evaluate | One GH200; 12 CPUs, 128 GiB; measured walltimes |
| Report | CPU only; 2 CPUs, 8 GiB; 1 h |

Preparation authenticates native YAML/runtime/source/input units and masks,
executes CPU physical/value/oracle tests and prepares a new immutable spec.
It does **not** require closing the separate common-origin tracking audit:
this candidate leaves IP measurements opaque/native and fits no track geometry.
It does require the actual four-vector/input conventions described here.

GPU benchmark requires:

1. Physical/value/conditional-gradient oracles on the actual GH200 runtime,
   active full-model/eager-checkpoint tests and observed dtype checks.
2. Sixteen-successful-update learning smoke, full populated-state exact restore,
   separately bounded repeats/resumes, actual ROOT replay/model continuation
   and validation crash/skip transactions.
3. Short disposable native and candidate real-stream timing arms, each twenty
   warmup plus 4,200 measured attempts: four 1k windows and a 200-attempt tail.
   Production starts fresh; no extra full control is submitted.
4. Supported active N=128,batch=512 forward/backward stress, plus soft/collinear,
   overlapping-axis, mass-roundoff, missing-axis and tie/duplicate cases.
   A zero-head or all-unsupported path is not a representative stress test.
5. At least 128,000 streaming validation events through FP32 neural/FP64
   physical inference and full metrics.
6. A finite real 100,000-event validation file including reading, prediction
   write/read and metrics, plus a synthetic five-million-event metric-memory/
   timing probe. Synthetic predictions provide systems evidence only.
7. Actual populated full-state/weight write/read/restore bytes and times.
8. Fixed128 inference throughput, batch-one latency, allocated/reserved GPU
   peaks, host RSS and post-backward window stability.

Require no domain/nonfinite failures, actual solver-free physical/kernel health,
all oracles/active gradients, exact structural state and complete restart proof.
GPU allocated/reserved peak <90% actual device memory; host <90% allowance;
post-backward steady-window allocation growth <=64 MiB; measured AMP skips <=5%.
Missing stages fail admission. Support/collapse/exclusion rates must be visible,
not masked as a successful all-native fallback.

A five-hour internal deadline produces partial raw evidence and a failure,
not an abbreviated passing benchmark. Extending a benchmark requires review
within platform limits; never reduce N/batch/scales/rounds or disable active
gradients silently to fit the requested window.

### 17.3 Runtime-derived requests

Use the slowest complete candidate real-stream attempt window:

\[
 T_{\rm train}=1.30[
 10^6t_{\rm attempt,slow}
 +500T_{\rm val,128k}
 +1102T_{\rm restart-write}
 +51T_{\rm selected-write}
 +T_{\rm startup}].
\]

Five hundred 128k units correspond to fifty complete 1.28M checks.
Use the largest populated-state write measurement, not empty optimizer timing.
Round requests upward; report every term unrounded in evidence.

Project finite full-5M validation evaluation from the slower applicable
streaming and actual finite-file inference rates, plus fifty prediction
writes/reads, weight loading, complete global metrics and startup, with 30%
margin. Average-of-file AUC/rejection is not equivalent to full-population
metrics and cannot replace its cost.

Require the measured requests to fit reviewed ceilings of 480 h training and
24 h evaluation **and** live partition/account/QoS limits. Read those limits,
including maintenance/reservation constraints, at dispatch. If infeasible,
report and stop: no clamping a longer estimate, changing the architecture,
hidden segmentation or automatic lower-batch fallback.

No production walltime is asserted before measurement. Queue gaps, future
replay, maintenance and unmeasured long-run stalls remain explicit exclusions;
the margin is not a guarantee.

## 18. Frozen automatic pipeline and dispatch authority

### 18.1 Initial queue graph

A reviewed pipeline submission must initially queue all four jobs:

~~~text
prepare --afterok--> benchmark --afterany--> summary/admission
                                                |
                                              afterok
                                                v
                                            dispatch
                                                |
                                 independently recheck raw evidence
                                                |
                                      one fresh candidate train
                                                |
                                              afterok
                                                v
                                             evaluate
                                                |
                                              afterok
                                                v
                                              report
~~~

Summary runs after any benchmark termination to explain failures but exits
nonzero unless every admission gate passes. Handle never-started/cancelled
upstream dependencies explicitly. A preparation failure cannot turn into a
green missing-evidence summary.

Dispatch is already in the queue. After legitimate admission it automatically
submits exactly one candidate train→evaluate→report chain without another manual
command. No implicit native full training, ablation or cross-platform duplicate.

Benchmark-only mode intentionally omits dispatch. Reviewed manual dispatch and
resume modes are recovery conveniences, not the normal post-benchmark workflow.

### 18.2 Independent authentication and gates

Freeze dependency-complete source, required package initializers/dynamic-load
modules, native YAML, immutable config/parameter inventory, resolved environment/
source identity and train/validation manifests. Exclude datasets, test files,
old checkpoints, output trees, bytecode and unrelated large directories.
Require source inventory/hash consistency and isolated frozen imports, not
whatever later checkout/PYTHONPATH/user site happens to resolve.

Raw evidence must identify the tested candidate, science/source/runtime/input/
recipe hashes, actual device/precision, all oracle/gradient/health stages,
restart/transaction results, support strata, complete timing windows, I/O,
memory and bytes. Keep explicit missing/failure lists.

Summary and dispatch independently reconstruct pass/fail and runtime requests
from authenticated raw evidence. A passing summary field, edited recommendation,
zero exit, Slurm COMPLETED or --reviewed flag does not authorize production.
Rehash referenced evidence and validate actual job identity/completion.
Hashes ensure integrity, not truth of a fabricated measurement.

Before dispatch recheck live resources, environment/source identity, free space,
existing production state and any live/unknown writer. Refuse moved authority,
symlink escape, stale evidence or different model/precision settings.

### 18.3 Exactly-once intent, partial submissions and unknown results

Use a per-output lock and durable per-phase submission-intent journal.
Write intent before sbatch, store acknowledged IDs and exact dependencies after
each call. A repeated dispatcher returns the authenticated existing chain.

If sbatch might have succeeded but acknowledgement was lost, reconcile Slurm
using a unique campaign/phase identifier. An unresolved result is an
unknown-submission blocker, not permission to retry train. Recover known
partial evaluate/report submission without duplicating training.

Mock tests must cover concurrent/repeated dispatch, lost stdout, train submitted
but evaluation failed to submit, altered raw evidence, insufficient space,
account/time-limit drift, moved/symlink outputs, unknown/live jobs and resumed
training. No cancellation or mutation of unrelated jobs.

### 18.4 Proposed CLI contract, not implemented commands

Provide plan, pipeline, benchmark, review, status, dispatch and explicit resume
modes. The intended future pipeline usage is:

~~~bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  RADIATION_ROOT="$PWD/checkpoints/part_ev_radiation/radiation_$(date -u +%Y%m%dT%H%M%SZ)"

  bash sbatch/submit_part_ev_radiation.sh \
    --mode plan --platform tigris --output "$RADIATION_ROOT"

  bash sbatch/submit_part_ev_radiation.sh \
    --mode pipeline --platform tigris --output "$RADIATION_ROOT" --reviewed
)
~~~

Plan/review/status are read-only and do not create mutable campaigns, load model
checkpoint payloads or open test data. Pipeline creates only its independent
output/snapshot; all workers use frozen source so later pulls cannot change
queued jobs. Never rewrite old snapshots to repair a benchmark.

Status separates benchmark/admission/dispatch/production states and reports
attempts/1M, committed checks/50, log age and percentage toward the next 20k
training boundary. Reaching that boundary is not validation completion.
Do not fabricate a live validation percentage from training throughput.

**These interfaces are requirements for later implementation. This MD creates
no launcher and is not a command to queue anything now.**

## 19. Evaluation boundaries and completion criteria

Select the highest-accuracy training-time validation checkpoint, first tie.
At training completion, evaluate that same selected model over the finite
five-million-event validation population with complete chunk accounting.
Do not select separately for each rejection target or average per-file metrics.

Report loss, accuracy, macro AUC OVO (OVR separately labelled), per-class
accuracy/confusion, and native signal-vs-QCD log-odds rejection. Preserve
30%/50% signal working points except the native Hqql 99% and Tbl 99.5% points.
Show achieved efficiencies, numerator/denominator counts and counting intervals.
Zero observed QCD survivors do not justify a finite measured infinite rejection.

Attach source/science/selected-weight/input identities, support/collapse and
causal-lift diagnostics, native/branch runtime and memory, actual storage and
hardware/normalization comparison caveats. Do not report latent axes as known
partons, colour-edge precision, truth colour reconstruction or exact radiation
likelihood.

Independent test data stays sealed during preparation, benchmarking, admission,
training selection and validation reporting. Final independent-test accuracy/
rejection requires a later separately authorized locked evaluation protocol,
including threshold-selection rules. No validation gain proves a test gain,
and no single seed proves a general improvement.

Future implementation is queue-ready only when:

- The concrete kernel contrast/amplitude design, not generic hard/soft pooling,
  is implemented with the full native backbone and exact parameter contract.
- Independent physical/value/gradient/active-model tests, seed/tie/mask cases
  and graph-lifetime checks pass locally where available.
- Complete Ranger/RNG/private-stream continuation, transactional retention and
  frozen dependency closure are verified.
- Automatic dependent dispatch and duplicate/partial/unknown submission safety
  are demonstrated with a mocked scheduler.
- Local versus remote-only verification is reported explicitly; actual GH200
  benchmark evidence still controls production admission.
- No old campaign/environment/queue was altered, no extra full controls were
  silently submitted and no independent test input was opened.

**Research status:** physically motivated, concrete and testable, not demonstrated
to beat State-EV. The decisive result is whether the prescribed paired-emitter
filter improves locked classification/rejection beyond matched additive-emitter
and capacity explanations—not merely whether the software executes.
