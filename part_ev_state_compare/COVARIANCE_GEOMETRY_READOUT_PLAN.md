# Covariance-geometry readout on full layerwise State-EV ParT

Recorded: 2026-12-07. **Implementation specification only.**
This document implements no model, submits no jobs, changes no environment or
campaign and opens no independent test data.

Implementation status (2026-12-07): the independent `part_ev_covariance` model,
benchmark/admission and initially queued automatic candidate dispatcher are
implemented. See [queue instructions and verification](../part_ev_covariance/README.md)
and [documented decisions](../part_ev_covariance/IMPLEMENTATION_DECISIONS.md).
This specification is not GPU admission or a demonstrated classification gain.
No jobs were submitted during implementation.

Starting hypothesis:
[the four-candidate overview](CONFIGURATION_TRACKING_RADIATION_COVARIANCE_OVERVIEW.md).
Target: one independent candidate on one Tigris GH200 with the unchanged full
JetClass/Ranger schedule and an initially queued benchmark-gated dispatcher.

## 1. Research question and primary decision

Can the **full cross-channel covariance of contextual constituent features**
provide useful classification and class-wise QCD rejection beyond our full
LW State-EV classifier?

Two jets can have matching feature means and marginal variances yet different
correlations: features associated with displacement, particle identity and
kinematics might occur together in one jet and in different constituents in
another. A matrix readout exposes that arrangement directly. It does not add
new detector information or establish that the backbone cannot already learn it.

Choose one late, classification-only residual branch:

1. Project final H8 states to a bounded 32-channel feature view.
2. Compute one per-jet weighted, centered **full** 32×32 covariance. A half-uniform
   floor in learned weights preserves every retained particle.
3. Apply explicitly support-dependent isotropic shrinkage plus a fixed positive
   floor. The estimator is a descriptive contextual moment, not an unbiased
   independent-sample covariance estimate.
4. Compute a scale-compensated matrix square root using exactly twelve coupled
   Newton–Schulz steps, with fully differentiated pre-normalization,
   post-compensation and finite iterations.
5. Encode all 528 independent symmetric entries, alongside mean, marginal
   scale and support statistics, then add a zero-output-initialized residual
   beside the native classifier.

Use FP32 neural projections/readout and an entirely FP64 small moment/matrix
core. This is a deliberate numerical choice for a 32-dimensional matrix on a
GH200, not an assumption that double precision is free. Runtime must be measured.

Do not feed covariance back into particle blocks initially. A final-state
readout tests the second-order hypothesis cleanly and avoids simultaneously
changing attention, EV messages or the training objective.

No numerical gain is predicted. The native network can represent related
functions, and covariance might be redundant, noisy or less useful than the
already successful class attention.

## 2. Primary research, contribution and limitations

[Li et al., MPN-COV](https://arxiv.org/pdf/1703.08050) establish matrix-power
normalized covariance pooling for visual recognition, addressing small-sample,
high-dimensional feature statistics and nonlinear matrix representations.
Covariance pooling and spectral power normalization are not new proposals.

[Li et al., iSQRT-COV](https://arxiv.org/pdf/1712.01034) use pre-normalization,
coupled matrix iterations and post-compensation for GPU-oriented covariance
square-root pooling, differentiating the finite iteration program.
Their vision results do not establish performance or preferred iteration count
for JetClass, contextual particle features or our training schedule.

[Song, Sebe and Wang](https://arxiv.org/abs/2105.02498) examine why approximate
matrix-square-root pooling can outperform accurate SVD-based alternatives,
including gradient smoothness and data precision. More accurate numerical
evaluation is **not automatically a better classifier**. We choose twelve
steps for a stable, controlled representation under the spectral bounds below,
not because the literature proves twelve is optimal for classification.

[Energy flow polynomials](https://arxiv.org/abs/1712.07124) already establish
systematic multiparticle correlations in jet substructure. Our covariance of
learned contextual channels is not an EFP basis, an IRC-safe construction or
a strict two-body expansion: each contextual state already depends on the jet.

The potential contribution is an empirical answer to what **off-diagonal
learned feature structure** adds beyond a strong particle transformer/State-EV
baseline, with controlled estimation, complete numerical evidence and proper
ablation/capacity controls. Standalone novelty is comparatively weak.
Do not claim a novel matrix solver, first use of second-order jet information
or a new Gaussian model.

These matrices are not detector measurement covariances, track-parameter
uncertainties, independent observations or a calibrated Gaussian jet
likelihood. No precision-vertex or probabilistic chi-square interpretation is
introduced. First and second moments do not determine a general distribution;
different multimodal jets can share both.

## 3. Repository and unchanged scientific contract

Relevant inspected sources:

- [Full comparison model](model.py): native state_layerwise count 2,327,462,
  eight width-128 particle blocks, eight heads, ordinary EV and full rank-32
  State-EV, shared pair stem and independent layerwise bias heads.
- [Native model/source identity](../part_ev_fullscale/model.py),
  [native recipe](../part_ev_fullscale/protocol.py),
  [strict data streaming](../part_ev_fullscale/data.py) and
  [JetClass preprocessing](../particle_transformer/data/JetClass/JetClass_full.yaml).
- [Diagonal EV moments](../part_ev_message_study/model.py),
  [support statistics](../part_ev_support/aggregation.py) and
  [adaptive regression](../part_ev_regression/regression.py).
- [Class-template late forward](../part_ev_class_template/model.py),
  [restart](../part_ev_class_template/restart.py),
  [retention](../part_ev_class_template/retention.py) and
  [admission](../part_ev_class_template/evidence.py) as reviewed engineering
  references, not evidence admitting this candidate.

Preserve the full, noncompact all-eight architecture, native FFNs, pair stem,
all layerwise heads, original EV/State-EV rank and query chunk 64, two native
class-attention blocks, normalization and classifier. Projecting the **new
readout** to 32 channels does not compact the backbone.

The four public tensors remain points [B,2,N], features [B,17,N],
vectors [B,4,N] in px,py,pz,E order and mask [B,1,N], N<=128.
Features/vectors use wrap padding; the native mask is constant-padded.
Wrapped copies are not additional support or covariance samples.
Use the same native trimmer permutation once; do not mix untrimmed masks with H8.

No new input fields or raw observations are required. Native impact-parameter
tanh/error clipping, detector-frame meanings, kinematics and particle identity
remain unchanged. This experiment does not depend on resolving the separate
common-origin tracking geometry audit, because it does not interpret those
measurements as fitted coordinates.

Fresh seed 101; full 100M pool; global/local batch 512; 1,000,000 **attempted**
updates; fifty validations of 1,280,000 events every 20,000 attempts.
Checks are not dataset epochs. Retain continuous private train/validation streams.

Use unchanged Weaver Ranger/RAdam plus Lookahead, betas (0.95,0.999),
epsilon 1e-5, weight decay 0, k=6, alpha=.5, native start/end LR and late
decay boundaries, no extra gradient clipping or early stopping.
AMP-skipped attempts consume inputs and schedule progress but not successful
optimizer/Lookahead updates.

One GH200, workers=2, threads=4, native single-rank BatchNorm.
Native training keeps FP16 autocast with FP32 masters and GradScaler.
Native validation/inference is FP32; the covariance core stays FP64.
No auxiliary reconstruction, covariance, diversity or label-conditioned loss.
No warm-started benchmark weights, extra exposure, class-specific weighting,
test-time learning or state across jets.

## 4. Particle view, weights and centered covariance

### 4.1 Bounded learned view

Let H_i in R^128 be the final state of a valid constituent. Define

\[
 X_i=\tanh[V_2\,\operatorname{SiLU}(V_1\,LN(H_i))]\in\mathbb R^{32},
\]

with widths 128→64→32. LN is per particle across its 128 channels, not a new
cross-jet BatchNorm or a jet-wise feature whitening operation.
Check preactivations before tanh; saturation must not conceal Inf.

Execute neural layers in FP32 with autocast disabled. Mask H before branch
arithmetic and mask X after projection. Padded queries can have nonzero native
states; they are not valid rows merely because their tensor values are finite.

All downstream moment/matrix arithmetic promotes the actual FP32 X values to
FP64. Double precision improves accumulation and matrix behavior; it cannot
recover information lost by upstream/native rounding.

### 4.2 Class-independent weights with a uniform floor

For valid i, define the bounded score and normalized masses

\[
 s_i=2\tanh(w^TX_i+b),\quad
 q_i={e^{s_i}\over\sum_{j\in M} e^{s_j}},\quad
 u_i={1\over2n}+{q_i\over2},\quad
 \pi_i={u_i\over\sum_{j\in M}u_j}.
\]

n is the number of valid retained constituents; invalid rows have zero u/pi.
Compute normalization in FP64, retaining derivatives through every denominator.
The final mass renormalization is mathematically redundant but explicitly
part of the finite program; it is not a last-row repair or detached correction.

In exact arithmetic pi_i>=1/(2n), sum pi=1 and scores lie in [-2,2].
At initialization set w=b=0, giving uniform weights. The network can emphasize
useful constituents without completely discarding soft displaced tracks.
Do not impose energy weighting or use tracking-error fields as covariance
precision. Weight collapse is limited, not made statistically impossible.

Define

\[
 n_{\rm eff}=1/\sum_i\pi_i^2,\qquad 1\le n_{\rm eff}\le n.
\]

This is a concentration/support statistic, **not a count of independent
observations**. Contextual features are correlated by the transformer.
No labels select weights at inference.

All-empty public jets are invalid. For nonempty singleton jets, use the same
safe formulas and the exact zero-correction support contract below.

### 4.3 Centered accumulation without subtraction of raw moments

Compute an FP64 unweighted anchor mean and weighted correction,

\[
 r={1\over n}\sum_{i\in M}X_i,\qquad
 \mu=r+\sum_i\pi_i(X_i-r).
\]

This is the weighted mean mathematically. The anchored finite evaluation
improves nearly constant cases and makes exactly constant FP32 feature rows
center to zero under the specified FP64 accumulation.
It is not an input-index reference or a learned nuisance parameter.

Set D_i=X_i-mu on valid rows, zero otherwise. Form

\[
 F_i=\sqrt{\pi_i}\,D_i,\qquad C=\operatorname{sym}(F^TF),\qquad
 \operatorname{sym}(A)=(A+A^T)/2.
\]

For padding, take the square root of a safe positive dummy mass **before**
masking it to zero. Do not evaluate sqrt(0) on a differentiable padded mass
and create an Inf-times-zero backward path.

Do not use sum pi*X*X^T-mu*mu^T as the production implementation: that subtracts
nearly equal raw moments. Do not add a Bessel divisor 1-sum(pi^2) or call this
an unbiased estimator. It is the defined within-jet population moment.

C is PSD mathematically, rank <=min(32,n-1), and trace(C)<=32 because each
X channel is bounded in [-1,1]. Symmetrization removes accumulation skew; it is
not arbitrary eigenvalue clipping. Keep a diagnostic pre-symmetry residual.

### 4.4 Mean, marginal scale and multiplicity remain available

Let d=32 and delta_abs=2^-12 in squared feature units. Preserve

\[
 v_j=\sqrt{C_{jj}+\delta_{\rm abs}}-\sqrt{\delta_{\rm abs}},
 \quad j=1,\ldots,32.
\]

This is a stabilized monotone encoding of the raw marginal variance, not a
replacement for full covariance. It avoids a singular sqrt derivative at
zero. Do not normalize every channel to unit variance or replace C by a
correlation matrix.

Keep mu, v and explicit count/scale statistics beside the matrix representation.
Trace normalization used by the solver must not silently discard global scale.

## 5. Support-dependent shrinkage and spectral contract

Choose one disclosed shrinkage policy:

\[
 \alpha(n_{\rm eff})
 =0.05+0.45\,{d\over d+n_{\rm eff}-1},\qquad
 \tau={\operatorname{tr}C\over d},
\]
\[
 S=(1-\alpha)C+\alpha\tau I+\delta_{\rm abs}I.
\]

Alpha is not learned, but its derivative through n_eff/pi remains present.
This shrinks more at low support while retaining at least half the off-diagonal
covariance whenever it exists. It is a fixed descriptive regularizer, not an
estimated optimal Ledoit–Wolf coefficient, detector-noise model or calibrated
Bayesian posterior.

For n<=128,

\[
 \alpha\in[\alpha_{\min},0.5],\qquad
 \alpha_{\min}=0.05+0.45(32/159)\simeq0.140566,
\]
\[
 t=\operatorname{tr}S=\operatorname{tr}C+d\delta_{\rm abs}>0,\qquad A=S/t.
\]

In exact arithmetic the spectrum obeys

\[
 \lambda_{\min}(A)\ge {\alpha_{\min}\over d}\simeq0.00439269,\quad
 \lambda_{\max}(A)\le1-(d-1){\alpha_{\min}\over d}<1.
\]

The normalized condition-number bound is about 196.66.
The absolute floor also bounds the square-root derivative near zero covariance.
Neither n_eff nor shrinkage creates independent samples or guarantees the
observed covariance is a useful physical statistic.

Do not shrink to an identity matrix and omit the original scale/diagonal
statistics. Here S retains orientation and regularized anisotropy; mu, raw
marginal-scale features and trace(C) are separately exposed.

For C=0, S=delta_abs*I is valid and isotropic, not an inversion failure.
Use the support/variance gate to avoid classifying a zero-covariance jet
through a generic extra mean/native-context head.

## 6. Fixed matrix-square-root program and gradients

### 6.1 Twelve coupled Newton–Schulz steps

Initialize Y0=A, Z0=I. For k=0,...,11, compute exactly

\[
 T_k={1\over2}(3I-Z_kY_k),\quad
 Y_{k+1}=\operatorname{sym}(Y_kT_k),\quad
 Z_{k+1}=\operatorname{sym}(T_kZ_k).
\]

Both updates use the **old** Y_k,Z_k. Updating Z with an already overwritten Y
implements a different program. Symmetrization is part of this finite
specification, controlling roundoff skew; independent program oracles must
include it.

Post-compensate:

\[
 R_{12}=\sqrt t\,Y_{12}.
\]

All covariance, normalization, iterations, compensation and their backward run
FP64. No production eigendecomposition/SVD, matrix inversion, detached solve,
custom implicit gradient, inverse-square-root substitution or convergence-based
variable iteration count.

The representation is the twelve-step program. In exact arithmetic it
approaches the principal SPD square root of S; it is not defined as the exact
root with a different backward.

For a scalar eigenvalue lambda, the ideal coupled product error follows

\[
 e_0=1-\lambda,\qquad e_{k+1}=e_k^2(3+e_k)/4.
\]

At the derived worst lower eigenvalue, e_12 is approximately 4.9e-21 in this
scalar exact-arithmetic calculation. This justifies twelve steps as a
well-resolved starting program; it is **not a measured CUDA error bound**.
Matrix roundoff, gradients and actual runtime must be verified independently.

Use native FP32 neural layers and FP64 batched matrix multiplications for the
small core. Do not assume dtype alone proves execution policy; record actual
runtime/precision/backend settings and validate values/gradients on GH200.

### 6.2 Forward health, no hidden spectral fallback

Every forward checks:

- Finite view/score preactivations, masses, means, C, S, trace, A and iterates.
- Valid mask/nonempty jets, normalized masses and stated weight/support bounds.
- PSD construction/diagonal/trace/skew bounds and strictly positive t.
- Detached Cholesky status for S and R12 as health checks only.
- Relative root residual ||R12^2-S||_F/||S||_F <=1e-9.
- Coupled residual ||I-Z12*Y12||_F/sqrt(d) <=1e-9.
- Finite final packets, logits and appropriate backward gradients.

The two residual products and detached factorization checks have real cost;
include them in production timing. They are not used to compute the root or
its gradient. Benchmark eigenvalue diagnostics may independently test the
spectral bound; production does not differentiate eigenvectors.

If a gate fails, record component/worst-case evidence and block optimization.
No eigenvalue clipping, extra iterations, identity-root fallback, detached
gradient or diagonal-only replacement may make the same candidate pass.
Legitimate unsupported/singleton/constant-feature cases still execute valid
math and receive their declared zero correction.

Allow only explicit FP64 roundoff tolerances: mass sum error <=1e-12;
weight floor/support slack <=1e-10; trace(C)<=32+1e-9; diagonal negativity no
larger than 1e-12*max(trace(C),1). If a diagonal needs that tiny nonnegative
repair for its separate v feature, record it; do not project the whole matrix
onto an altered PSD cone. Larger deviations are failures.

### 6.3 Repeated eigenvalues are not a license for unstable gradients

The SPD square-root Frechet derivative L in direction E solves

\[
 R_*L+LR_*=E,\qquad R_*=S^{1/2}.
\]

In an eigenbasis its denominator is sqrt(lambda_i)+sqrt(lambda_j), **not an
eigenvalue gap**. The regularized root is differentiable even when eigenvalues
repeat. A naive differentiation of individual eigenvectors can manufacture
instability not intrinsic to the matrix function.

Production differentiates the actual finite twelve-step program. A converged
root/Sylvester derivative is an independent reference, not a silent replacement.
Test repeated/clustered eigenvalues, isotropic S and rank-deficient raw C.

### 6.4 Symmetric vectorization

Use row-major upper-triangle svec(R12), length d(d+1)/2=528, multiplying each
off-diagonal entry by sqrt(2). Then

\[
 \operatorname{svec}(U)^T\operatorname{svec}(V)=\operatorname{tr}(U^TV)
\]

for symmetric matrices in exact arithmetic. This preserves the Frobenius inner
product without duplicating symmetric coordinates.

Do not elementwise-square-root negative off-diagonal entries, take absolute
values, normalize away their sign, or apply a second undocumented spectral
transform. R12 contains signed cross-channel structure.
It is not a whitened feature set or an affine-invariant classifier.

## 7. Residual classifier, initialization and parameter count

### 7.1 Geometry and statistics streams

Geometry encoder: 528→128 SiLU→64, using the full svec in FP32.

Statistics packet has seventy channels:

- mu (32);
- stabilized raw marginal scale v (32);
- log(1+n)/log129;
- log(1+n_eff)/log129;
- n_eff/n;
- alpha;
- log(1+trace(C))/log33;
- g_var=trace(C)/(trace(C)+d*delta_abs).

Its encoder is 70→64 SiLU→32. Do not include full-covariance condition numbers,
eigenvectors, determinants or off-diagonal norms in this auxiliary packet:
they would leak correlation information into a purported diagonal-only control.

Concatenate geometry 64, statistics 32 and the native normalized class context
128, giving 224 channels. Use 224→128 SiLU→10 and

\[
 g_{\rm supp}={n_{\rm eff}-1\over n_{\rm eff}+3},\qquad
 \Delta\ell=g_{\rm supp}\,g_{\rm var}\,
   W_{\rm out}\operatorname{SiLU}(W_{\rm fuse}[z_{\rm native},h_C,h_s]),
\]
\[
 \ell_{\rm final}=\ell_{\rm native}+\Delta\ell.
\]

Gate the whole adapter, including bias and native context. Singleton and exactly
constant-feature jets have exactly zero correction; they must not gain a
generic extra classifier behind an unused covariance branch.
Near-zero covariance is intentionally shrunk/gated, not magnified as precise
geometry. The floor/gate may suppress a real tiny-variance cue; it is a disclosed
stability/inductive-bias tradeoff, not lossless preservation.

No second attention/dropout calculation, new class token or per-particle
feedback. The native logits/classifier remain intact.

### 7.2 Initialization and trainable inventory

Build/seed the native model first. Construct new modules under an isolated,
schema-specific seed derived from 101; preserve native parameter values/order,
global RNG, dropout/trimmer state and source identity.

Use standard LayerNorm initialization, Xavier hidden/view linears, zero biases,
zero weight-scorer w/b and only a zero final ten-class output weight/bias.
Upstream encoders stay nonzero. Do not zero a second learned gate and block
learning. All numerical paths execute despite the initial zero correction.

| Added module | Parameters |
| --- | ---: |
| LN(128), 128→64→32 contextual view | 10,592 |
| 32→1 weight scorer | 33 |
| 528→128→64 geometry encoder | 75,968 |
| 70→64→32 statistics encoder | 6,624 |
| 224→128→10 fusion | 30,090 |
| Addition | 123,307 |
| Native backbone | 2,327,462 |
| Candidate total | 2,450,769 |

Analytic proposed count: twenty new parameter tensors. Identity/index/constants
are buffers/configuration, not extra learned spectral or shrinkage parameters.
Implementation must assert shapes, names, ownership and no aliases.

At zero output, logits reproduce the aligned native route. First-step upstream
zero gradients can be legitimate; active nonzero-head and later learning tests
are required. Do not advertise zero-head parity as a full gradient test.


## 8. Shapes, precision, invariances and graph ownership

### 8.1 Exact interfaces

| Quantity | Shape at batch 512, N<=128 | Precision |
| --- | --- | --- |
| Final H8 / native normalized class context | [B,N,128] / [B,128] | Native then FP32 branch copy |
| Projected X / neural scorer | [B,N,32] / [B,N] | FP32 |
| Masses, mean, effective support | [B,N], [B,32], [B] | FP64 |
| Centered/weighted rows | [B,N,32] | FP64 |
| C,S,A,Y_k,Z_k,R12 | [B,32,32] | FP64 |
| Geometry svec / statistics | [B,528] / [B,70] | FP64 then FP32 encoders |
| Encoded geometry / statistics | [B,64] / [B,32] | FP32 |
| Fusion / correction | [B,224] / [B,10] | FP32 |

Use explicit names such as weighted_rows and ns_inverse_iterate to distinguish
the row factor F from the coupled square-root iterate Z. Never cache either as
across-jet state. There is no [B,N,N] empirical covariance: covariance is across
32 feature channels, not constituents.

Mask before nonlinearities and safe square roots, not after producing NaN.
Public all-masked jets fail; standalone math fixtures may represent unsupported
rows only under an explicit non-production test interface. Valid public NaNs
or invalid masks do not become benign because a gate later equals zero.

### 8.2 Gradient and precision contract

Autograd must include X, score normalization, uniform mixture/mass
renormalization, centered mean, covariance, n_eff, alpha, trace normalization,
all twelve iterations, compensation, statistics, gates and the residual head.
No detached covariance, stopped mass denominator, frozen shrinkage dependency
or backward through a different matrix function.

Use non-reentrant checkpointing around four consecutive three-iteration
segments, preserving the exact twelve-step program. Segment inputs/outputs are
explicit tensors; checkpointing may recompute operations but not change their
precision or read mutated state. Checkpoint projection/moment assembly only
as a separately verified pure function if needed.

Native dropout/trimming remains native and executes once. The new branch has
no stochastic layers, running covariance, cross-jet BatchNorm, test-time
optimizer or fitted memory. Native pair/state caches must clear in finally
blocks, including exceptions.

Forward nonfinite FP64/core or FP32 branch values are health failures.
Genuine backward AMP overflow is separately recorded through GradScaler only
when forward health passed. Do not relabel an incorrect root/domain failure
as an ordinary skipped optimizer step.

### 8.3 Symmetries and intentional non-invariances

Particle permutations must preserve moments/root/final logits within reduction
tolerances, and permute masses consistently. Align native RNG/trim or use
trim=False for deterministic tests. Wrap-padding extension must not change any
support or statistic.

Channel basis rotation Q is a useful **core** oracle: with fixed/transformed
compatible masses and X'=XQ, covariance/shrunk root transform as Q^TCQ and
Q^TRQ. Choose bounded test views so the transformed X remains in the permitted
domain. The learned projection, diagonal auxiliary packet and fixed classifier
are not claimed invariant to arbitrary basis changes.

Duplicates are valid entries, not proof of independent observations. If every
projected row is replicated and masses divided accordingly, raw C is unchanged
mathematically; n_eff/counts and therefore shrinkage/gates intentionally change.
Test raw-moment identity separately from support-aware output, not a false
whole-classifier duplicate-invariance theorem. Wrapped invalid copies never
count as such replications.

The branch is not Lorentz equivariant or IRC safe merely because its matrix
representation is symmetric. H8 includes contextual detector features and
learned weights, not physical four-vectors or independent random samples.

### 8.4 Storage lifetime tests

Two outstanding forwards must have independent X/moment/iteration tensors;
backward of either must not read last-forward matrices. Test eager/checkpointed
values and gradients, exception cleanup, train/eval transitions, inference
batch composition and fresh deployment reload. In eval, one jet's logits
must not depend on unrelated jets sharing a batch, apart from declared native
behavior—which should itself be fixed-statistics BatchNorm at inference.

Do not detach intermediates merely to avoid retained memory. Bound and profile
recomputation explicitly.

## 9. Independent covariance, matrix-function and gradient oracles

Tests use mathematical fixtures and permitted train/validation streams only.
They must not define expected values by calling production helpers.

### 9.1 Covariance and support references

Use scalar FP64 loops independently implementing weights, normalization,
anchored mean and centered outer products. Compare against the production
weighted-Gram result and, on well-conditioned ordinary cases, a separately
computed raw-moment identity as an oracle—not the production formula.

Cover uniform weights; bounded extreme scores; masks/wrap padding; n=1,2,3,32,128;
identical/nearly identical features; constant channels; rank-deficient C;
opposite correlations; one influential track; and nonfinite-input rejection.
Verify every denominator derivative and scalar n_eff/alpha/gate.

Exactly constant FP32 X rows must produce zero centered C and whole correction.
Nearly constant rows must remain finite with the expected small scale, not
negative variance from cancellation. Masked square-root gradients must be zero
and finite.

Uniform scorer startup gives n_eff=n and the specified shrinkage. Tests for
bounded high/low scores verify that soft constituents retain their mass floor.
A finite saturated scorer can have small/zero gradients legitimately; concealed
nonfinite preactivations cannot pass.

### 9.2 Finite-program value/gradient oracle

Implement an independent NumPy/scalar twelve-step reference with the exact
symmetrizations, trace normalization and compensation. Verify Y_k,Z_k and
final svec at every stage, not only a scalar root residual.

For gradients, use complex-step directional differentiation of a separately
implemented analytic finite program on ordinary interior fixtures, or an
equally independent forward/dual-number reference. In a complex-step oracle,
use ordinary transpose, **not conjugate transpose**: it is the analytic
extension of a real symmetric covariance program. Fixed masks and positive
mass/variance floors allow analytic directions.

Certify the unperturbed real fixture's health first. Do not apply Cholesky,
absolute-value health comparisons or nonanalytic pass/fail branches to the
complex perturbation; differentiate the defined finite numerical program
within its fixed valid region.

Use bounded direct exponentials for the small reference softmax, or keep its
real shift fixed; do not introduce a nonanalytic max/absolute value into the
oracle. Apply no branch-specific clipping in these interior gradient tests.
Boundary/roundoff repairs get separate one-sided tests.

Probe arbitrary contractions with the full svec, mu/v and support packet.
A gradient of trace(R) or root residual alone is insufficient: it can miss
off-diagonal and weighting errors.

### 9.3 Converged-root and Frechet references

For small/representative SPD S, obtain an independent principal root through
a value-only eigendecomposition or trusted Schur method. Do not differentiate
its eigenvectors.

For a direction E, solve the Sylvester equation R_*L+LR_*=E independently.
Small-dimension fixtures can explicitly solve the Kronecker linear system.
Alternatively use a detached eigensystem and the stable divided-sum formula

\[
 L=Q\left[{(Q^TEQ)_{ij}\over r_i+r_j}\right]Q^T,\quad r_i>0.
\]

Repeated r_i are harmless here. Compose dS from an independently differentiated
moment/shrinkage program to test the full path, including n_eff, alpha and
scale compensation.

Distinguish three questions:

- Does production match its **finite** twelve-step reference?
- Does that finite program approximate the converged value/derivative within
  the declared spectral regime?
- Does native mixed-precision full-model continuation satisfy its separately
  bounded trajectory contract?

They are not interchangeable. No converged oracle becomes the production
backward merely because it is convenient.

### 9.4 Required matrix fixtures and bounds

Use diagonal spectra; isotropic/repeated eigenvalues; random orthogonal
rotations; raw rank 0/1/n-1; very anisotropic raw C; maximal permitted trace;
and smallest floor-dominated S. Include S with nearly equal eigenvalues and
directions not commuting with S.

Initial predeclared ordinary FP64 bounds:

- Covariance/finite-program values: atol=1e-10, rtol=1e-9.
- Finite-program directional gradients: atol=1e-8, rtol=1e-6, with step-size/
  complex-step stability checks and nontrivial off-diagonal probes.
- Converged root comparison: relative Frobenius error <=1e-9.
- Converged Frechet versus finite derivative: relative directional error <=1e-6
  with an absolute 1e-8 bound near zero.
- Production root/coupled residual and health limits from Section 6.

A documented conditioning-derived envelope may be needed for deliberately
out-of-regime diagnostic matrices; such matrices must not silently authorize
a changed production regime. Tests of unsupported n>128/d!=32 policies are
rejections, not permission to reuse this spectral proof for a larger setup.

FP32 neural packet/model tests start with output atol=2e-5, rtol=2e-4 and
gradient atol=2e-4, rtol=1e-3. Full native AMP comparisons against the same
execution reference may use output atol/rtol=2e-3 and gradient atol=1e-3,
rtol=1e-2. The core retains FP64 gates.

Record actual precision, tensor paths, maximum absolute/normalized errors and
coverage, not just allclose=True. Do not tune thresholds on validation/test
classification performance.

### 9.5 Correlation-collision fixtures

Construct two projected sets using equal masses and a,b within the tanh range:

~~~text
X_plus:  ( a, a), (-a,-a), ( b, b), (-b,-b)
X_minus: ( a,-a), (-a, a), ( b,-b), (-b, b)
~~~

Embed the remaining thirty channels as zeros; use a=.5,b=.25 initially.
Both have zero mean, identical marginal variances/count/support/shrinkage and
the same covariance eigenvalues, but opposite signed cross-channel covariance.
The full root/svec must preserve that distinction.

The diagonal-only control defined below must be identical on these packets.
Use active controlled encoder/output weights selecting off-diagonal evidence
to demonstrate different logits while holding native context fixed.
This is a mathematical readout test, not a synthetic accuracy result or proof
that two real jets have identical native representations.

Also compare different correlation magnitudes with the same marginal variances.
This catches an invalid control that zeros the **root** off-diagonal entries:
its diagonal can still reveal correlations. Test sign and magnitude separately.

Use further full-rank SPD fixtures constructed by independent balanced samples,
not only the rank-one sign example. Verify sensitivity to cross-channel structure
under nonzero-head gradients and preservation of raw mean/scale features.

### 9.6 Integrated identity/trainability

Require native-first parameter/RNG parity, aligned fresh zero-output logits,
one complete native forward, unchanged all-eight State-EV/class attention and
strict named inventory.

Active nonzero-head tests must send classification gradients through off-diagonal
C/root entries to X, scorer, projection and all native State-EV/bias branches.
Test eager/checkpointed full model and two outstanding forwards.

A sixteen-successful-update numerical learning smoke must populate Ranger/
Lookahead/scaler state and update upstream view/scorer after zero-head startup.
First-step zero scorer-bias gradients or a saturated synthetic fixture are not
alone failures; the active supported test must prove the intended paths exist.
This is trainability evidence, not a promised final classification improvement.

## 10. Mechanism and capacity controls

The default pipeline queues exactly **one full candidate**. All additional
full trainings require separate authorization.

### 10.1 Decisive full covariance versus diagonal-only

Keep identical native backbone, X/scorer/weights, mean, raw variance, n/n_eff,
alpha, trace, support/variance gate, neural encoder shapes and recipe.
For full training, identical means the same component definitions, initial
native/view/scorer parameters and policy; each arm is independently optimized.
Do not freeze a trained candidate's features in its control or share mutable
weights across campaigns. Fixed-parameter oracle ablations do hold their input
view/masses identical to isolate the mathematical operation.
Replace C by

\[
 C_D=\operatorname{diag}(C_{11},\ldots,C_{dd})
\]

**before** shrinkage, trace normalization and the twelve-step root.
Compute S_D/R_D with the same program, encode the same 528 positions and keep
all auxiliary seventy channels unchanged. Full and diagonal covariances have
the same trace, so this preserves the solver's scale/support policy.

Never merely zero off-diagonal entries of R12: its diagonal already depends
on cross-channel covariance. Never pass full-matrix condition/eigenvalue/
determinant diagnostics through the diagonal arm's statistics or gates.

The nominal parameter inventory is identical, but off-diagonal input columns
are inactive in the diagonal arm. Be candid that this is not equal effective
input dimensionality or proof against all generic classifier-capacity effects.
That motivates the separate capacity control below.

### 10.2 Explicit optional capacity-matched mean/diagonal head

Retain the shared contextual view and scorer: 10,625 parameters.
Here shared denotes the same architecture/initialization, not cross-job state;
the separately authorized control trains its own parameters independently.
Use only native context 128 plus mean/marginal/support packet 70, total 198,
then an MLP 198→539 SiLU→10, under the same support/variance gate.

Its added parameter count is

\[
 10{,}625+(198\cdot539+539)+(539\cdot10+10)=123{,}286,
\]

versus the candidate's 123,307: **21 fewer parameters**, the closer of the
neighboring integer hidden widths. This is an almost parameter-matched
capacity control without hidden cross-covariance inputs, not equal FLOPs,
equal optimization geometry or an identical architecture.

It is a recommended separately authorized full experiment, not a production
job the launcher may add automatically.

### 10.3 Secondary questions

- Uniform versus bounded learned constituent weights.
- Matrix-square-root versus a separately specified raw-covariance representation,
  preserving mean/scale/support and explicit units.
- Support-dependent versus fixed shrinkage, with independently valid numerical
  admission; no silent removal of the positive floor.
- Mean/scale auxiliary packet ablation to determine whether a gain really comes
  from off-diagonal geometry.
- A different finite iteration count only under an explicitly new representation
  contract and corresponding approximation/health bounds.

Do not authorize a sweep implicitly. Numerically changing the root or its
backward after seeing a validation result changes the experiment.
A full-covariance gain over native alone is insufficient evidence that
correlations caused it without the mechanism/capacity comparisons.

## 11. Distinctness and scientific risks

[EV variance](../part_ev_message_study/model.py) computes marginal moments of
normalized pair-stem features under receiver/head attention weights, adding a
message term. It does not expose a final full cross-channel constituent matrix.

[Support aggregation](../part_ev_support/aggregation.py) exposes gated means,
counts and fractions. Counts and individual dispersions do not specify
off-diagonal covariance.

[Adaptive regression](../part_ev_regression/regression.py) uses cross-statistics
to fit a conditional mapping between learned views and produce deleted-row
innovations. It is not a classification embedding of one full marginal
covariance. This proposal performs no per-jet regression, target prediction,
observation deletion or fitted residual analysis.

[Class-template matching](DISTRIBUTIONAL_CLASS_TEMPLATE_MATCHING_PLAN.md)
compares an empirical feature distribution with class templates using coupled
allocation. Covariance is much less expressive: it loses general multimodality
and higher moments, but avoids class-expanded iterative transport.

A generic extra classifier could help without covariance. That possibility is
why count/scale/mean are preserved in the diagonal comparison and the near-
parameter-matched head is specified explicitly. Do not conflate the controls.

Risks include redundant contextual correlations, poorly chosen view basis,
near-constant/saturated projections, noisy low-support covariance, learned
weights exploiting detector/generator artifacts, shrinkage hiding useful rare
directions, extra capacity rather than matrix geometry explaining a gain,
and small-kernel/backward overhead exceeding simple FLOP estimates.

Monitor mass entropy/concentration, n_eff, alpha, trace and marginal scales,
off-diagonal energy, projection/scorer saturation, root residuals/gradient norms
and correction/native-logit scale. Off-diagonal energy/eigenspectra are detached
diagnostics, never undeclared auxiliary inputs or losses.
Eigenspectra are limited to preparation/benchmark probes, not a production
root/readout path; production monitors moments, residuals and factorization
health without an eigendecomposition.

The independent-sample/Wishart/Gaussian assumptions used in some statistical
pooling interpretations are not established here. A good numerical matrix
estimate does not prove an accurate physical model or improved classification.

Earlier unfinished runs, implementation failures and preliminary curves are
not negative scientific results. This candidate has no completed performance
evidence. A healthy null result is possible and should be reported honestly.

## 12. Implementation interfaces and sequence

Create a future independent package part_ev_covariance:

| Module | Required responsibility |
| --- | --- |
| config.py | Immutable science, dimensions/counts, precision, bounds and recipe. |
| moments.py | Mask-safe weights/anchored centering/Gram covariance/statistics. |
| matrix_root.py | Shrinkage, normalized finite twelve-step program, compensation and health. |
| head.py | svec, geometry/statistics encoders and fully gated residual fusion. |
| model.py | Native source-pinned late forward, isolated initialization and inventory. |
| oracle.py / verification.py | Independent moment, finite-program, Frechet and active-model tests. |
| runtime.py / restart.py | Native Ranger/scaler/private streams and complete continuation evidence. |
| retention.py / engine.py | Atomic validation/checkpoints, bounded storage and execution. |
| benchmark.py / evidence.py | Raw measured stages and independent admission reconstruction. |
| protocol.py / submission.py / status.py | Frozen authority, ownership/storage and exactly-once dispatch. |
| README.md | Commands, numerical meaning and honest local/remote verification status. |

Future entrypoints: scripts/run_part_ev_covariance.py,
scripts/submit_part_ev_covariance.py, sbatch/run_part_ev_covariance.sh and
sbatch/submit_part_ev_covariance.sh. They are not created by this document.

The model interface accepts the four standard inputs and returns whole-model
ten-class logits. Reject sparse/selected relation inputs and incompatible
native probability-output modes rather than silently changing their meaning.
Deployment reload must restore the complete native-plus-covariance model,
including new parameters/buffers/config, not a standalone head alone.

Implementation order:

1. Freeze formulas/feature order/counts and independent synthetic fixtures.
2. Implement moments with scalar/complex-step references and mask/constant tests.
3. Implement the finite root, spectral/health checks and independent
   value/Frechet/finite-program gradient coverage.
4. Implement svec/encoders/gates, collision tests and analytic parameter checks.
5. Integrate late native-first forward, active gradients, cache/RNG parity and
   multi-forward/checkpoint lifetimes.
6. Implement complete Ranger/stream continuation, exact serialization,
   bounded trajectories and validation crash transactions.
7. Implement benchmark/raw-evidence admission, initially queued dependent
   dispatcher and all mocked scheduler safety/failure cases.
8. Verify dependency-complete frozen imports, CLI/shell and local CPU tests;
   identify remaining GH200-only evidence.

Reuse unchanged fullscale helpers and reviewed class-template lifecycle
patterns where suitable. Do not import donor weights or another campaign's
authority/evidence. Never modify native/source files or old frozen snapshots
to make this independent candidate pass.


## 13. Complete continuation and transactional validation

### 13.1 What is serialized

A full restart must contain:

- All model parameters/buffers, view/scorer/encoders/fusion, native BatchNorm
  buffers, trimmer counters and exact module train/eval/AMP modes.
- RAdam moments/counters and implementation cache needed for continuation.
- Lookahead slow weights for every parameter and synchronization counter/phase;
  ordinary optimizer.state_dict is not presumed complete.
- GradScaler scale/growth/backoff and overflow/skip accounting.
- Attempt, successful optimizer and Lookahead updates, LR/schedule state,
  complete immutable recipe, best accuracy/first-tie selection and check history.
- Python, NumPy, Torch CPU and all CUDA RNG, plus private loader generators.
- Exact train/validation consumed cursors, file/entry ordering/identities,
  worker/fetch/prefetch policy and validation start/subphase.
- Parameter inventory, source/science/YAML/input/environment/runtime authority,
  selected-weight hashes and active transaction/completion metadata.

Do not serialize per-jet C/S/R, masses or iteration graphs as recurrent state.
They are deterministic forward intermediates. Fixed identity matrices, svec
indices and numerical policy must be authenticated at restore.

Save every 1,000 attempted updates, around validation transactions, on handled
termination and at completion. Keep the latest two committed complete states
plus at most one temporary. Best-validation weights are separate; **resume
latest complete training state, not best weights alone**.

### 13.2 Restore and real stream replay

Recreate model/optimizer/loaders under controlled initialization, validate
authority and complete payload, restore full state and replay only loading to
the exact consumed cursors. Restore global/private RNG, trimmer state and modes
at the correct boundary after replay.

Replay must not execute model forwards, change BatchNorm, advance optimizer/LR,
redraw native dropout/trimming, or count old examples as new exposure.
Private worker/prefetch generators matter: cursor integers alone are not proof.
Verify future batch hashes and actual model continuation after ROOT replay,
not only a synthetic fixed-batch save/load.

Keep train and validation iterators continuous between checks. No restarting
the same first-percent data range on every reporting boundary.

### 13.3 Validation commits and completion

Before each 20k validation, publish a complete pre-validation state including
its start cursor. Process exactly 1,280,000 events. Stage metrics and selected
weights, flush/fsync and atomically publish their payloads, then publish the
single authoritative index linking check, cursors and hashes.

Crash-inject before/after every publication boundary. Recover either the old
complete transaction or the new one; no half-selected checkpoint, duplicate
check or falsely advanced validation cursor. Interrupted validation restarts
from its saved start with restored modes/RNG.

Completion requires all 1M attempts, fifty committed checks and valid complete/
selected payload identities. Exit zero alone is insufficient. Evaluation
independently verifies the completion marker and selected model.

Use one long measured production allocation. A pre-walltime margin/TERM handler
checkpoints safely and exits nonzero if incomplete, blocking afterok evaluation.
A later explicitly reviewed resume may reuse the frozen authority only after
all prior writers/jobs are confirmed terminal. No hidden three-day chain,
automatic duplicate training or benchmark-weight warm start.

### 13.4 Exact serialization versus numerical trajectories

Immediately after disk restoration, require bitwise equality of every serialized
tensor/buffer, optimizer moment, Lookahead state, scaler/RNG state, mode, cursor
and counter. Hash/shape/dtype/inventory and structural identities are exact.
A numerical tolerance cannot excuse an omitted slow weight or loader state.

Separately compare uninterrupted-repeat, disk-restored and real-stream-replayed
short continuations on the admitted GH200 runtime. Use populated Ranger state
across more than one six-update Lookahead cycle, active heads, a shortened
explicit diagnostic validation boundary, mode changes and a genuine AMP
overflow/skip fixture.

Predeclare the floating full-state short-trajectory bound

\[
 |x-x_{\rm ref}|
 \le\min(10^{-4},10^{-5}+10^{-4}|x_{\rm ref}|).
\]

Counters, masks, RNG states, batch hashes and successful/skip schedules remain
exact. Losses additionally require absolute difference <=2e-4 and
<=1e-4+1e-5*|reference loss|. Record worst tensor paths, normalized errors and
first repeat/resume divergence.

These are short consistency checks, not a million-step bitwise CUDA guarantee.

SPORC-only reviewed clarification (2026-12-10): new two-A100 covariance campaigns
use `covariance_recomputed_health_v1` for actual ROOT checkpoint continuation.
Immediate restoration remains exact for every field, and all model/optimizer
bounds above remain unchanged. Data/training counters remain exact; separately
recomputed activation-threshold counts and floating health extrema are validated
against the original physical limits and recorded with their raw differences,
not required to be identical across bounded numerical trajectories. This is an
explicit verification-policy amendment, bound into the new SPORC science hash;
it does not reinterpret old snapshots or change Tigris behavior. See
`part_ev_readouts_sporc/COVARIANCE_CONTINUATION_POLICY.md` for exact scope,
independent admission and regression requirements. The extra fresh-from-seed
GPU optimizer discrepancy remains recorded and unresolved, not a passing proof.
Uninterrupted repeat variation helps diagnose kernel effects; it does not
exonerate restoration-specific drift or justify a post-failure relaxed gate.

## 14. Bounded persistent storage and output isolation

Own a new checkpoints/part_ev_covariance/<unique_id> only.
Resolve paths, reject symlink escapes, and prune only authenticated unreferenced
owned generations after a durable replacement index. Never clean another
campaign, environment, package cache or dataset to satisfy admission.

For P=2,450,769 provision:

- Up to three full training payloads including temporary,
  each <=24P+16 MiB.
- Four conservative selected/deployment/reference payloads,
  each <=8P+2 MiB.
- One full five-million-event validation prediction set, <=48 bytes/event:
  ten FP32 logits plus an int32 label use 44 bytes/event before bounded
  chunk/container overhead.
- Diagnostics/rolling logs <=256 MiB; metadata <=64 MiB.
- Disposable benchmark artifacts <=2 GiB; dependency-complete source <=256 MiB.
- A 4 GiB operating reserve.

Conservative requested free space is

\[
 3(24P+16\,{\rm MiB})+4(8P+2\,{\rm MiB})
 +5{,}000{,}000(48\,{\rm bytes})
 +256\,{\rm MiB}+64\,{\rm MiB}
 +2\,{\rm GiB}+256\,{\rm MiB}+4\,{\rm GiB}
 \simeq7.08\,{\rm GiB}.
\]

Measure populated full-state/weight/prediction sizes, not empty optimizer files.
A bound breach requires an explicit budget/retention correction, not deletion
of user data. No saved per-check predictions, covariance archives, per-event
features, raw ROOT caches or unbounded profiler dumps.

The remaining owned requirement plus reserve governs current free-space
admission, crediting only authenticated existing owned bytes. Show other
speculative/stale campaign reservations as advisory rather than summing them
into an arbitrary global refusal. Actual concurrent consumption still matters:
recheck before periodic writes and large evaluation publications.

Maintain a per-output lock/scheduler identity for a single writer.
No cross-campaign concurrency cap or cancellation policy is imposed.
Existing queued snapshots remain independent of later pulls.

## 15. Compute, memory and benchmark contract

### 15.1 Forward/backward accounting

At B=512,N=128,d=32:

- The contextual-view linears cost about 0.671 billion FP32 MACs; scorer and
  geometry/statistics/fusion linears add about 0.060 billion more.
- The centered covariance Gram costs 67.1 million FP64 MACs.
- Twelve iterations with three matrix products each cost about 604.0 million
  FP64 MACs. Final root/coupled residual checks add about 33.6 million.
- Two detached Cholesky health factorizations and normalization/statistics/
  activations/reductions add further work. Do not omit their cost from timing.
- A full [B,N,32] FP64 row bank is 16 MiB; each [B,32,32] FP64 matrix is 4 MiB.
  Keeping all twelve Y/Z/T triples naively uses roughly 144 MiB before moment
  banks, neural activations, workspaces and backward.
- Four three-step checkpoint segments retain about 32 MiB of boundary Y/Z
  inputs plus other required state, but recompute matrix products in backward.

Batched matmul backward normally needs additional operand-gradient products;
checkpointing adds another evaluation of the finite program. A forward-only
FLOP or matrix-storage count is not the training budget. Native feature
activations, full State-EV/pair attention and its backward remain substantial.
Do not call the entire model a few-MiB operation.

Profile view/scorer, masses/centering/Gram, shrinkage/normalization, each root
segment, health checks, svec/encoders/fusion, native backbone, loss/backward/
optimizer, loader wait, checkpoint I/O and validation. Separate FP32/FP64
operator work and uncounted reductions/launch overhead.

The GH200 target makes a small FP64 matrix core a plausible starting choice,
not a speed guarantee. If measured time/memory is infeasible, stop and request
a reviewed redesign/new benchmark; do not silently change to FP32, fewer steps
or diagonal-only math.

### 15.2 Initial allocations

Use the unchanged existing interpreter:
/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python.

| Phase | Proposed resources / initial limit |
| --- | --- |
| Preparation | CPU only, 8 CPUs, 64 GiB, 2 h |
| Benchmark | One GH200, 12 CPUs, 128 GiB, 5 h 30 min; internal work ceiling 5 h |
| Summary/admission | CPU only, 2 CPUs, 4 GiB, 15 min |
| Dependent dispatch | CPU only, 2 CPUs, 4 GiB, 30 min |
| Candidate train/evaluate | One GH200, 12 CPUs, 128 GiB; measured walltimes |
| Report | CPU only, 2 CPUs, 8 GiB, 1 h |

Discover actual device memory, relevant runtime/source identity and live
partition/account/QoS limits. A different GPU/runtime is not interchangeable
admission. Do not install or modify an RC environment.

### 15.3 Required preparation and GPU evidence

Preparation freezes sources/YAML/manifests/config, runs CPU mathematical/model/
launcher checks and reports every missing stage. It does not open test data.

GPU benchmark must include:

1. Actual GH200 covariance/finite-program/Frechet/active-gradient oracles,
   collision fixtures, dtype/normalizer/spectral and full-model parity checks.
2. Sixteen-successful-update learning smoke, populated exact serialization,
   separately bounded repeat/resume, actual ROOT replay with model continuation,
   validation crash transactions and real AMP skip accounting.
3. Short disposable native and candidate timing arms, each twenty warmup plus
   4,200 real-stream measured attempts: four 1,000-attempt windows plus 200.
   Production starts fresh; these are not implicit full control trainings.
4. Active N=128,batch=512 forward/backward stress with off-diagonal covariance;
   repeated-eigenvalue, rank-deficient and floor-dominated cases; no timing
   restricted to zero-head/all-constant shortcuts.
5. At least 128,000 streaming validation events with FP32 neural/FP64 core
   and actual classification metrics.
6. Finite real 100k-event validation-file inference, prediction write/read and
   metrics; synthetic five-million-event global-metric memory/time probe.
   Synthetic predictions measure systems cost, not performance.
7. Actual populated restart/selected-weight serialization/read/restore bytes/times.
8. Fixed128 inference throughput, batch-one latency, allocated/reserved GPU peak,
   host RSS and steady-window post-backward allocation stability.

Require every correctness/health/restart stage, no forward numerical failure,
actual active off-diagonal coverage and complete raw measurements.
Peak allocated/reserved <90% actual GPU memory; host <90% allowance;
post-backward steady-window growth <=64 MiB; measured AMP skips <=5%.
Record projection/weight collapse and off-diagonal/trace/support strata rather
than allowing an inactive native-only branch to masquerade as a valid stress test.

The five-hour internal deadline records incomplete raw evidence and fails closed.
A reviewed longer benchmark may be requested within platform limits.
Never silently cut validation, batch, matrix precision, iterations or backward
coverage to turn a missing stage into admission.

### 15.4 Measured walltimes and ceilings

Use the slowest complete candidate attempt window, not peak synthetic speed:

\[
 T_{\rm train}=1.30[
 10^6t_{\rm attempt,slow}
 +500T_{\rm val,128k}
 +1102T_{\rm restart-write}
 +51T_{\rm selected-write}
 +T_{\rm startup}].
\]

Five hundred 128k units represent the fifty full 1.28M checks.
Use the largest observed populated-state write cost; retain unrounded terms
in evidence and round requested hours upward.

Project full-5M validation evaluation from the slower applicable streaming
and actual finite-file rates, fifty prediction writes/reads, selected-weight
loading, complete global metrics and startup, with the same 30% margin.
Do not average file AUC/rejection to avoid the full-population metric cost.

The measured recommendation must fit reviewed ceilings of 480 h training and
24 h evaluation **and** live partition/account/QoS/time/reservation constraints.
An estimate exceeding a ceiling is infeasible under this contract: do not
clamp it, split silently, lower batch/retention or reuse a faster control's rate.
No numeric production duration is asserted before remote measurement.

Queue gaps, future replay, maintenance and unmeasured long-run stalls remain
explicit exclusions; the margin is not a guarantee of finishing.

## 16. Automatic pipeline and admission authority

### 16.1 Queue dispatch in the initial submission

The reviewed pipeline initially queues all four phases:

~~~text
prepare --afterok--> benchmark --afterany--> summary/admission
                                                |
                                              afterok
                                                v
                                            dispatch
                                                |
                                  independently recheck evidence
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

Summary runs after any benchmark termination to explain failures, but returns
nonzero unless every substantive gate passes. Handle failed preparation,
cancelled/never-started dependencies and missing evidence explicitly.
A green Slurm job alone is not scientific authorization.

Dispatch is already queued. After genuine admission it submits exactly one
candidate train→evaluate→report chain automatically, without another command.
No full native, diagonal or capacity-control training is added implicitly.

Benchmark-only mode intentionally omits dispatch. Reviewed manual dispatch or
resume is a recovery path, not the usual post-benchmark workflow.

### 16.2 Frozen evidence and independent rechecks

Freeze dependency-complete source, required package initializers/dynamic imports,
native YAML, config/counts/recipe/precision policy, environment/source identity
and train/validation manifests. Exclude datasets, independent test inputs,
bytecode, old checkpoints and unrelated output trees. Use isolated frozen
imports, not live checkout/PYTHONPATH/user-site overrides.

Raw evidence must authenticate the candidate/science/source/runtime/input
identities, actual precision/device, every oracle/gradient/model/health stage,
restart/stream/validation transaction results, support/spectral diagnostics,
complete timing windows, memory and actual artifact bytes. Include explicit
missing/failure lists, worst tensor paths and exact tested numerical policy.

Summary and dispatch separately reconstruct pass/fail and time requests from
raw evidence and rehash referenced files. Edited passed fields, a successful
summary, --reviewed, or Slurm COMPLETED do not bypass any gate.
Hashes establish integrity, not truth of a fabricated measurement.

Dispatch rechecks current source/environment, resources, free space, output
ownership, prior production state and any live/unknown writer. Refuse moved
authority, symlink escapes, incompatible precision or stale/incomplete evidence.

### 16.3 Exactly-once scheduler behavior

Hold a per-output lock and write durable phase intents before sbatch.
Record acknowledged IDs/dependencies after every call. Repeated successful
dispatch returns the known authenticated chain, never a second candidate.

If submission may have succeeded but acknowledgement was lost, reconcile
Slurm using a unique campaign/phase identifier. Unresolved submission is a
blocker, not permission to retry training. Recover known partial evaluate/
report submission without duplicating train.

Mock tests must cover duplicate/concurrent dispatch, lost stdout, partial
submissions, edited evidence, source/runtime drift, insufficient storage,
live/unknown jobs, time/account limits, moved/symlink outputs and explicit resume.
Do not cancel unrelated jobs or rewrite an old snapshot to retrofit evidence.

### 16.4 Future CLI contract, not implemented commands

Require plan, pipeline, benchmark, review, status, dispatch and explicit resume.
The intended future pipeline invocation is:

~~~bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  COVARIANCE_ROOT="$PWD/checkpoints/part_ev_covariance/covariance_$(date -u +%Y%m%dT%H%M%SZ)"

  bash sbatch/submit_part_ev_covariance.sh \
    --mode plan --platform tigris --output "$COVARIANCE_ROOT"

  bash sbatch/submit_part_ev_covariance.sh \
    --mode pipeline --platform tigris --output "$COVARIANCE_ROOT" --reviewed
)
~~~

Plan/review/status are read-only, create no mutable campaign, do not load model
checkpoint payloads and never open test data. Pipeline creates only a new
independent output/snapshot. Later pulls cannot change frozen queued workers.

Status separates prepare/benchmark/admission/dispatch/production states and
shows attempts/1M, committed checks/50, log age and progress toward the next
20k training boundary. That percentage is not a live validation completion
percentage; reaching a boundary does not mean its check committed.

**These are required future interfaces. This MD does not create a launcher
or authorize executing these commands now.**

## 17. Evaluation, reporting and definition of done

Select highest training-time validation accuracy, first tie.
At completion evaluate that same checkpoint over the finite five-million-event
validation population with complete chunk/hash accounting. Do not select a
different checkpoint per rejection target or average file-wise AUC/rejection.

Report global loss/accuracy, macro AUC OVO (OVR separately labelled), per-class
accuracy/confusion and native signal-vs-QCD log-odds rejection.
Preserve 30%/50% signal working points except Hqql 99% and Tbl 99.5%.
Show achieved signal efficiency, signal/QCD counts and counting intervals;
zero QCD survivors do not establish a finite measured infinite rejection.

Attach source/science/selected-weight/data identities, matrix numerical health,
support/shrinkage/collapse diagnostics, runtime, GPU/host memory and actual
persistent storage. Historical one-GPU/native-BatchNorm and two-A100/
SyncBatchNorm comparisons retain their hardware/normalization caveats.

Independent test data remains sealed through preparation, benchmarks, admission,
training selection and validation reporting. Final independent-test accuracy/
rejection needs a later separately authorized locked protocol, including
threshold selection. Validation changes are not test gains, and a single seed
does not establish general improvement.

Future implementation is queue-ready only when:

- The full off-diagonal covariance/root path, not merely mean/variance pooling,
  is implemented with the prescribed full backbone and parameter contract.
- Independent finite-program/converged/Frechet/gradient, correlation-collision,
  mask/degenerate/repeated-eigenvalue and active model tests are verified.
- Complete Ranger/private-stream continuation, transactional bounded retention
  and dependency-complete frozen imports are demonstrated.
- Initially queued automatic dispatch and partial/duplicate/unknown-submission
  safety pass mocked-scheduler tests.
- Actual local verification and missing remote-only GH200 evidence are reported
  honestly; production still requires authenticated device-specific admission.
- Existing files/campaigns/environments/queues remain untouched, no extra full
  controls are silently scheduled and independent test data was not accessed.

**Bottom line:** this is a concrete, numerically controlled second-order readout,
not a demonstrated gain or a strong standalone novelty claim. The convincing
result would be improved locked classification/rejection attributable to
cross-channel structure beyond diagonal statistics and matched head capacity.
