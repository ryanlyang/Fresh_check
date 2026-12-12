# Particle–field neural operator replacement

Recorded 2026-12-11. **Implementation specification only:** no implementation, environment modification, submission, cancellation, campaign change or independent-test access is performed or authorized here. This develops direction 2 of the [overview](GEOMETRIC_FIELD_GRAPH_FOREST_OVERVIEW.md), after reading the complete [research handoff](ARCHITECTURE_RESEARCH_HANDOFF.md) and [locked comparison contract](LOCKED_JETCLASS_COMPARISON_CONTRACT.md). The contract governs discrepancies. Source inspection refers to checkout `aa346970fcdc2661eb47effbcc424e6be5d69285`; a future implementation requires its own committed, dependency-complete snapshot.

## 1. Decision, hypothesis and evidence

Build **`particle_field_chebyshev_fourier_v1`**, an independent replacement with twelve width-128 particle blocks. Every block constructs two spatial fields from its current particle representations, filters their signed coefficients, evaluates them back at every constituent, then nonlinearly updates individual particle states. There are no learned workspace tokens, pooled regions, image pixels, persistent field states or internal State-EV backbone. A small fixed-radius particle contrast complements the finite field bandwidth.

The unchanged comparison reference is [full, noncompact, all-eight layerwise State-EV](model.py), with 2,327,462 parameters, eight width-128 particle blocks, rank-32 State-EV in all eight, ordinary EV, a shared standard pair stem with eight independent final bias heads, and both native class-attention blocks. The candidate deliberately replaces its pair-bias/value machinery and class-attention stack. Its calculated parameter count is **2,458,763**, 5.64% above the reference. Capacity equality is not a contract requirement, but this difference and actual computational costs must be reported.

The hypothesis is that successive spatial interpretations of **changing particle content** make extended radiation patterns and multi-prong arrangements easier to classify, while an individual-particle stream retains PID, displacement and fine constituent evidence. This may help distinguish Hgg/H4q or hadronic heavy-particle configurations from QCD, but offers no guaranteed class ordering or numerical gain. Useful soft displaced tracks receive an explicit unweighted route rather than relying on energy dominance.

The reference already has contextual many-particle information. This is an inductive-bias hypothesis, not a claim that State-EV only sees independent pairs. Historical EV has positive completed evidence under another recipe; the favorable historical full-LW validation comparison has an execution confound. Later partial curves are small or mixed, many final outcomes are unknown, and engineering failures are not negative scientific results. Successful local implementation establishes benchmark queue-ready software; production admission additionally requires the queued preparation/GH200 evidence. Neither milestone establishes improved generalization.

Material decisions beyond the overview are: a fixed mixed nonperiodic/periodic basis; channel-rank factorization with pseudorapidity-mode mixing; signed real phase pairs; a constant density channel; two explicitly normalized measures plus absolute amplitude/count inputs; and a local contrast that covers some unresolved short separations. These are one frozen initial architecture, not an implementation-time menu or a hidden architecture search.

## 2. Primary research and contribution limits

[Fourier Neural Operator](https://arxiv.org/html/2010.08895) already combines spectral integral operations with pointwise nonlinear updates through depth. Repeated nonlinear spectral processing is established. Our finite empirical-particle classifier is not a PDE solution operator; its irregular samples, feature-dependent measures and task do not inherit continuum approximation, discretization independence or PDE benchmark guarantees.

[Point Cloud Neural Operator](https://arxiv.org/html/2501.14475) directly precedes nonuniform spectral integration on point clouds and combines it with a local differential contribution. Its choices of density, integration weights, learned length scales and geometry differ from this proposal. Here particles are observations with count and energy significance, not a mesh to be reweighted toward a uniform volume measure. The local contrast below is not PCNO's least-squares gradient reconstruction.

[PHAT-JeT](https://arxiv.org/html/2605.21789) is particularly relevant: its geometric module sums particle embeddings into a coarse angular grid, convolves the grid, and returns features to particles; patch attention supplies hierarchical communication. Its Adam/batch-scheduling/early-stopping comparisons differ from our full Ranger protocol. Our unbinned mixed-basis exchange is a different computation, but lift/filter/return itself is not new.

[Multiscale jet morphology](https://arxiv.org/pdf/2612.11950) applies Starlet wavelets to angular images and derives morphology/reconstruction information. It establishes direct jet prior art for spatial scale separation, not evidence for this classifier or permission to change constituents. [Jet-Images](https://arxiv.org/abs/1511.05190) precedes image-based learning, while [Energy Flow Networks](https://arxiv.org/abs/1810.05165) precedes energy-weighted set representations. Neither spatial filtering nor weighted/unweighted aggregation is a novelty claim here; this detector-informed classifier is not asserted infrared/collinear safe.

The potential contribution is a controlled finding that repeated, phase-preserving **particle–field exchange with constituent retention** improves beyond the strong contextual reference under the locked recipe, and that it outperforms appropriate phase-blind/static-field controls. The mixed basis and factorization are engineering/modeling adaptations, not claimed first inventions. An equivalent repeated spatial-kernel network is not a different scientific mechanism simply because one implementation uses coefficients. Published results establish no win under our recipe.

Distinguish existing repository work explicitly:

- [Multiscale local–global processing](MULTISCALE_LOCAL_GLOBAL_PLAN.md) uses nested fine/coarse memberships and region attention. This model uses overlapping analytic spatial functions, with no memberships or hierarchical cuts.
- [Persistent workspace](../part_ev_workspace/README.md) carries learned latent tokens within a forward. These coefficients are deterministic spatial analyses rebuilt from current particles every block; they have fixed spatial meanings, no free-token identities and no persistent update independent of particles.
- The [local residual-field programme](../teacher_logit_reco/LOCAL_PARTICLE_RESIDUAL_FIELD_PLAN.md) predicts missing offline information for degraded HLT particles using a separate supervision/data regime. This model predicts no offline target and uses no teacher, reconstructed particle cache or extra supervision. The shared word “field” does not identify the same experiment.

## 3. Locked experiment and public interface

| Requirement | Frozen setting |
| --- | --- |
| Task | `PARTICLE_FIELD_OPERATOR_RANGER`; fresh seed 101; one candidate production trajectory |
| Data | Official 100M training pool, unchanged official files and preprocessing; 5M validation; no new test access |
| Inputs | `pf_points [B,2,128]`, `pf_features [B,17,128]`, `pf_vectors [B,4,128]`, `pf_mask [B,1,128]` |
| Preprocessing | Exact [JetClass_full.yaml](../particle_transformer/data/JetClass/JetClass_full.yaml), native order/retention, transformations/clipping, wrap padding and constant mask; at most 128 retained constituents |
| Exposure | Batch 512 locally/globally on one GH200; 1,000,000 attempted updates |
| Objective | Unweighted ten-class CE only |
| Validation | 50 checks after each 20,000 attempts, 1.28M events/check, 2,500 batches/check, separate continuous iterator |
| Optimizer | Unchanged Weaver RAdam plus complete Ranger Lookahead: betas `(0.95,0.999)`, epsilon `1e-5`, weight decay 0, Lookahead k=6 successful steps, alpha=0.5 |
| LR | Existing attempted-index `learning_rate` implementation; `1e-3` start, fifteen factors `0.01**(1/15)` at intervals 35–49, first zero-index milestone 700,000, final `1e-5` |
| Precision | FP16 autocast, FP32 masters and GradScaler; declared sensitive FP32/FP64 calculations below; FP32 evaluation |
| Selection | Highest streaming validation accuracy, first exact tie, one selected checkpoint for every final metric |
| Execution | One GH200; native reference BatchNorm; two loader workers, fetch 0.01, continuous streams, TF32 off, cuDNN benchmarking off |

Use `forward(points,features,vectors,mask) -> logits [B,10]`, in class order `QCD,Hbb,Hcc,Hgg,H4q,Hqql,Zqq,Wqq,Tbqq,Tbl`. All 17 processed features remain in the particle route, including PID, charge, transformed displacement and clipped uncertainty information. The four supplied momentum components enter as ordinary features after a fixed internal signed `asinh(component/(20 GeV))` transform, in supplied `(px,py,pz,E)` order. Both supplied angular points also enter the embedding, after the 17 features and before these four momentum channels. No observer branches, unprocessed tracking measurements, extra particles or truth quantities enter the model. Do not invert clipped features or claim information beyond the authorized inputs.

Reuse the pinned native SequenceTrimmer once on concatenated `[B,19,N]` features/points with the supplied vectors and mask, aligning all inputs through its exact permutation/truncation. Preserve first-five-call counter, train/eval behavior, enabled flag and RNG consumption. Build field geometry after trimming. There is no extra cropping, constituent sorting, merging, binning, augmentation or truncation beyond native behavior. The candidate introduces no extra tokens.

The optimizer clock follows attempts, including AMP skips. A skipped attempt consumes its batch and advances LR/attempt position; RAdam/Lookahead successful counters do not advance. Do not compensate with extra attempts. No clipping, optimizer substitution, warmup, parameter-group LR multiplier, auxiliary loss, pretraining, balancing objective, teacher, ensemble or additional full control training is permitted. The replacement uses its own declared RMS normalization without changing reference BatchNorm or data normalization. Historical multi-seed/paired task defaults and optional AdamW code paths must be rejected.

## 4. Frozen architecture and spatial basis

| Choice | Primary specification |
| --- | --- |
| Particle width/depth | 128, twelve independent blocks |
| Particle embedding | Biased `23 ->128`, exact GELU, biased `128 ->128` |
| Field values | 32 channels: constant 1 plus 31 learned `tanh` channels |
| Measures | Unweighted empirical mean and energy-weighted measure with uniform floor 1/4 |
| Eta basis | Eight Chebyshev functions, degrees 0–7, after `x=(2/pi)*atan(eta/0.3)` |
| Phi basis | Exact period `2*pi`; constant plus real cosine/sine pairs for m=1–16 |
| Real basis size | `8*(1+2*16)=264` |
| Filter | Rank 8 in channels; independent two-measure factors; full 8-by-8 eta-mode mixing per azimuthal frequency/rank; paired real/imaginary responses |
| Local contrast | Smooth compact kernel of chordal angular radius 0.2; unweighted feature differences; no learned neighbor selection |
| Feedback | Field 32+32, local 31, global statistics 4; biased `99 ->128` |
| Particle FFN | Two biased `128 ->384` maps, `GELU(Uh)*Gh`, biased `384 ->128` |
| Normalization | Two independent per-particle affine-gain RMSNorms/block, final RMSNorm; epsilon `1e-5`, no norm bias |
| Residuals/dropout | Fixed `1/sqrt(24)` per residual sublayer; output dropout 0.1; no zero-initialized bypass |
| Readout | Unweighted and energy-weighted means of final particle states plus four global statistics; `260 ->128 ->10` |

Write supplied angular coordinates as `eta_i=pf_points[0,i]`, `phi_i=pf_points[1,i]`. They are the provided jet-relative quantities; no observer jet axis is recomputed. Let

$$
x_i=\frac{2}{\pi}\arctan(\eta_i/0.3),\quad
T_0(x)=1,\ T_1(x)=x,\ T_{a+1}(x)=2xT_a(x)-T_{a-1}(x),
$$
$$
Y_a(\eta)=\sqrt{2-\delta_{a0}}\,T_a(x(\eta)),\qquad a=0,\ldots,7.
$$

This bounded, nonperiodic map is defined for every finite eta; there is no finite-domain crop, repeated eta boundary or reflected padding. Its scale 0.3 is fixed, not fitted. Large-|eta| tails approach opposite endpoints and are increasingly compressed, an explicit limitation. These are polynomial functions on a compactified coordinate, not a claim of orthogonality under the physical particle distribution. Raw supplied eta remains in the particle features and in local distances.

For azimuth use

$$
P_0(\phi)=1,\quad P_{c_m}(\phi)=\sqrt2\cos(m\phi),\quad
P_{s_m}(\phi)=\sqrt2\sin(m\phi),\quad m=1,\ldots,16,
$$
$$
\Psi_{i,a,f}=Y_a(\eta_i)P_f(\phi_i),\qquad M=264.
$$

Use mode order `f=(0,c1,s1,...,c16,s16)` and flatten `(a,f)` in that order. Integer frequencies enforce a `2*pi` period, not an artificial short period across the jet cone. Internal modular reduction for trigonometry does not modify the native scalar inputs. Real sine/cosine pairs retain positional phase and signed amplitudes. Do not replace coefficients by magnitude/power in the primary model. The constant eta/phi mode is present.

The spectral filter below commutes with a simultaneous azimuthal shift of all coordinates **if source features/measures are held fixed**. It does not enforce phi reflection: the odd response is learned. Eta-mode mixing allows both parities, so no eta-reflection or eta-translation symmetry is imposed. An arbitrary rotation of the eta–phi plane is not a symmetry of this anisotropic basis. The complete detector-informed classifier also sees ordinary coordinates and lab-frame momentum features; it has no blanket angular-shift, reflection or Lorentz-invariance guarantee. Only particle permutation invariance is a whole-model requirement at deterministic evaluation.

Finite modes do not preserve all spatial relations. At m=16 the shortest azimuthal sinusoid has wavelength `2*pi/16`; this is not a hard two-particle resolution guarantee. Eta resolution varies with the compactification. Irregular samples have no single grid Nyquist theorem; modes can be poorly conditioned or aliased on particular point sets. Even though 264 modes exceed the maximum particle count, feature/measure mixing, finite rank and nearly coincident basis rows need not preserve distinguishable relational evidence. Coincident particles remain separate states but cannot be separated by field position alone. Repeated nonlinear updates can use new contextual content; they do not reconstruct information uniquely lost by a projection. No de-aliasing theorem or continuum convergence claim is made.

## 5. Measures, amplitudes and useful soft tracks

For each jet let `m_i` be the boolean mask and `n=sum m_i`. Empty jets are invalid. Valid supplied physical energies must be finite and nonnegative; zero-energy constituents and all-zero-energy jets are supported. Preparation must audit this condition; an unexpected negative-energy valid input is a diagnosed incompatibility, not permission to drop, clip or repair it. Other momentum components may be signed and need not pass a new causal-mass test.

At block l, normalize the current particle state `H_i` to `h_i` with

$$
N(h)_k=\gamma_k h_k/\sqrt{128^{-1}\sum_k h_k^2+10^{-5}}.
$$

A biased `128 ->1` scorer gives `g_i=0.5+sigmoid(score(h_i))`, between 0.5 and 1.5. This bounded emphasis cannot arbitrarily concentrate learned weights, although physical energy can be concentrated. Define fixed `E0=1 GeV`, `lambda=1/4` and

$$
\mu_i^u=m_i/n,\qquad
\mu_i^e=m_i\left[\frac{\lambda}{n}+(1-\lambda)
\frac{E_i g_i+E_0/n}{\sum_{j\,valid}E_jg_j+E_0}\right].
$$

Both measures sum to one; each retained particle has mass `1/n` in the unweighted measure and at least `1/(4n)` in the energy measure. When all energies vanish, both become uniform. Padding has zero mass, including its stabilizing `E0/n` term. No softmax over energy or learned source gate can remove the uniform route.

Implement the energy fraction stably: precompute FP64 `E_total=sum E`, `e_i=E_i/(E_total+E0)` and `e0=E0/(E_total+E0)`, then retain normalized fractions in FP32. The per-block denominator `sum e_i*g_i+e0` lies between 0.5 and 1.5 in real arithmetic. Thus the weighted fraction can be computed in FP32 without summing enormous energies. Calculate total-amplitude logs from FP64 raw-energy reductions, not by multiplying large FP32 totals.

Normalized means alone erase total count/amplitude. Every block therefore receives four broadcast statistics

$$
b_l=[n/128,\ \log(1+E_{total}/(20\,\mathrm{GeV})),
\log(1+\sum E_i g_i/(20\,\mathrm{GeV})),\ n_{eff}^e/n],
\qquad n_{eff}^e=1/\sum_i(\mu_i^e)^2.
$$

The final readout recomputes the same quantities with its own scorer. Effective support is a descriptor, not extra supervision. The constant field-value channel below exposes spatial density independently of signed feature cancellation; its zero-frequency coefficient equals one for each normalized measure. Unnormalized count and energy mass are exposed explicitly through `b_l`, not falsely attributed to that constant coefficient.

The unweighted field, unweighted final pooling and energy floor make useful soft tracks available, but the trained classifier can still ignore them. Normalization does not guarantee their usefulness. Energy-dominated and count-sensitive cues can disagree; that disagreement is part of the hypothesis. Do not enforce splitting/duplication invariance: count-sensitive detector information deliberately distinguishes one constituent from several.

## 6. Exact lift, factorized filter and return

Use arrays `H [B,N,128]`, `mask [B,N]`, `Psi [B,N,8,33]`, and two measures `[B,2,N]`. All particle arrays refer to native post-trim constituents; N never exceeds 128.

The shared within-block value map is

$$
Z_i=[1,\tanh(W_z h_i+b_z)]\in\mathbb R^{32},\qquad W_z:128\to31.
$$

Mask its entire output, including the constant, at padding. No feature channel is declared Lorentz invariant. PID, displacement and geometry can affect values and learned energy emphasis at every depth.

Analyze both empirical measures directly at particle locations:

$$
C^s_{a,f}=\sum_{i\,valid}\mu_i^s\Psi_{i,a,f}Z_i,
\quad s\in\{u,e\},\qquad C:[B,2,8,33,32].
$$

This is an atomic-measure moment computation, not an FFT, image rasterization or an inverse transform pair guaranteed to recover the samples. Including self contributions is intentional.

For each block register bias-free packed channel factors `U [2,32,8]`, `D [2,8,32]`, real response `theta_R [2,17,8,8,8]` and imaginary response `theta_I [2,16,8,8,8]`. Response axes are measure, frequency, channel rank, receiver eta mode a, source eta mode b. There is no imaginary zero-frequency parameter. All blocks have independent parameters.

For positive frequency m, suppress the measure/frequency indices on coefficient vectors and label their components explicitly as cos/sin; the subscript s on U/D/theta still denotes the measure. Set `q_cos[b]=D_s C_cos[b]`, `q_sin[b]=D_s C_sin[b]`. The filtered coefficients are

$$
\widetilde C^{\mathrm{cos}}_a=C^{\mathrm{cos}}_a+U_s\sum_b[
\theta^R_{s,m,:,a,b}\odot q^{\mathrm{cos}}_b+
\theta^I_{s,m,:,a,b}\odot q^{\mathrm{sin}}_b],
$$
$$
\widetilde C^{\mathrm{sin}}_a=C^{\mathrm{sin}}_a+U_s\sum_b[
\theta^R_{s,m,:,a,b}\odot q^{\mathrm{sin}}_b-
\theta^I_{s,m,:,a,b}\odot q^{\mathrm{cos}}_b].
$$

For m=0 use `Ctilde_a0=C_a0+U_s sum_b(theta_R[s,0,:,a,b]*D_s C_b0)`. The identity coefficient path retains all 32 channels; the learned correction has channel rank at most eight for each eta-mode pair/frequency. Eta modes mix fully, while different phi frequencies do not mix linearly. Nonlinear particle updates can couple their effects across blocks. Responses are unconstrained learned filters, not learned frequencies; growth must be monitored rather than hidden by clipping.

The sign convention corresponds to analysis `C_cos-i*C_sin` and multiplier `R+i*I`. The real pair action enforces the conjugate relation required by real outputs. It supports odd spatial responses while using real arithmetic only. Do not allocate negative-frequency copies or assume complex-half GEMMs work under AMP.

Evaluate the filtered field back at the same constituent positions:

$$
F_i^s=\frac1{264}\sum_{a,f}\Psi_{i,a,f}\widetilde C^s_{a,f}
\in\mathbb R^{32}.
$$

The fixed factor `1/264` controls basis accumulation and is identical across blocks and controls. It is not a sample-dependent inverse Gram matrix or a fitted normalization. Signed near-zero coefficients are legitimate; there is no magnitude floor in the primary field.

For independent verification, define dense channel matrices

$$
R^s_{abm}=\delta_{ab}I_{32}+U_s\operatorname{diag}(\theta^R_{s,m,:,a,b})D_s,
\quad I^s_{abm}=U_s\operatorname{diag}(\theta^I_{s,m,:,a,b})D_s.
$$
$$
K^s_{ij}=\frac1{264}\sum_{a,b}Y_a(\eta_i)Y_b(\eta_j)
\left[R^s_{ab0}+2\sum_{m=1}^{16}
\{R^s_{abm}\cos(m(\phi_i-\phi_j))-
I^s_{abm}\sin(m(\phi_i-\phi_j))\}\right].
$$

Then **exactly** `F_i^s=sum_j mu_j^s K_ij^s Z_j`. This supplies a spatial-kernel reference, including the imaginary-response sign. A single linear lift/filter/return introduces no capability beyond this kernel. The complete block is nonlinear because values and measures depend on current H, and later blocks lift the **updated** H. This makes later communication depend on earlier contextual interpretations; stacked spatial kernels with those same updates are mathematically the same mechanism. Do not market the coefficient implementation as reasoning unavailable to ordinary spatial networks.

## 7. Local detail, particle updates and classification

The primary includes one modest local contrast in each block. With `rho=0.2` define

$$
d_{ij}^2=(\eta_i-\eta_j)^2+4\sin^2((\phi_i-\phi_j)/2),\qquad
w_{ij}=m_i m_j\mathbf1_{i\ne j}\,[\max(1-d_{ij}^2/\rho^2,0)]^3,
$$
$$
L_i=\frac{\sum_jw_{ij}(Z_{j,1:31}-Z_{i,1:31})}{1+\sum_jw_{ij}}
\in\mathbb R^{31}.
$$

The chordal phi distance is exactly periodic and approximates angular separation locally. The cubic cutoff is C2 at the support boundary and finite at coincident points; no square root or inverse distance is required. Self edges are excluded, but distinct coincident constituents remain separate. Singleton L is exactly zero. Each local feature difference is bounded by two before aggregation. The constant density channel is omitted here because its difference is identically zero, which would create a dead feedback column.

This local route is justified by finite-bandwidth conditioning, not by a claim that a particular wavelength defines exact resolution. It gives nearby PID/displacement contrasts a direct path while fields handle broad arrangements. It is neither a region hierarchy nor a second attention backbone. It does add quadratic `N*N*31` work and can itself account for gains, so a field-removal control is needed for strong attribution. It does not guarantee preservation of every fine relationship.

Use the same learned Z projection for local and field values. Form

$$
A_i=\operatorname{Linear}_{99\to128}([F_i^u,F_i^e,L_i,b_l]),\qquad
H'_i=H_i+\alpha\operatorname{Dropout}_{0.1}(A_i),\quad\alpha=1/\sqrt{24},
$$
$$
v_i=N_{ffn}(H'_i),\quad
H_i^{next}=H'_i+\alpha\operatorname{Dropout}_{0.1}
\left(W_o[\operatorname{GELU}(W_uv_i+b_u)\odot(W_gv_i+b_g)]+b_o\right).
$$

Both hidden FFN maps have width 384; output width is 128. Every linear here has scalar bias. Normalize independently before the field construction and before the FFN. Reapply the particle mask after both residual additions. Dropout is elementwise, disabled at evaluation, and uses one output realization per sublayer; no stochastic field resampling or additional input view occurs. The first nonlinearity after returned-field injection is the FFN. Each subsequent block rebuilds values, learned weights and coefficients from its new state.

After block 12, apply a final per-particle RMSNorm. Compute a fresh final energy scorer/measure and statistics using the same formulas. Concatenate unweighted mean of the 128 normalized particle channels, energy-weighted mean of those channels, and the four statistics, giving 260 features. Apply biased `260 ->128`, exact GELU, biased `128 ->10`. There is no max pooling, field-power readout, classifier dropout, class-token stack or additional objective. Return logits in contract order. This pooling is permutation invariant, not an assertion that every constituent relation survives compression.

Initialize all ordinary linear weights with Xavier uniform, gain one; scalar biases zero; RMS gains one. Initialize each measure's U/D matrix separately with channel fan-in/fan-out Xavier uniform, gain one. Initialize response tensors from `Normal(0,0.1/sqrt(8))`. The coefficient identity path plus nonzero filters/fusion make field communication active immediately. No zero-output native-identity initializer is used. Explicitly initialize in lexicographic parameter-name order with a private CPU generator seeded 101; for packed factors iterate measure index in order. Record hashes and canonical Ranger registration order; reseed global training RNG after loader construction as in existing fresh-run execution.

| Component | Count |
| --- | ---: |
| Input embedding `(23*128+128)+(128*128+128)` | 19,584 |
| Two RMS gains/block | 256 |
| Value `128 ->31` with bias | 3,999 |
| Energy scorer/block | 129 |
| U/D factors: `2*2*32*8` | 1,024 |
| Real responses: `2*17*8*8*8` | 17,408 |
| Imaginary responses: `2*16*8*8*8` | 16,384 |
| Feedback `99 ->128` with bias | 12,800 |
| GLU FFN: `2*(128*384+384)+(384*128+128)` | 148,352 |
| **Per block / twelve blocks** | **200,352 / 2,404,224** |
| Final RMS gain and scorer | 257 |
| Classifier `(260*128+128)+(128*10+10)` | 34,698 |
| **Total** | **2,458,763** |

Packed filter factors/responses give 18 trainable tensors/block; with four embedding tensors and seven readout tensors the expected inventory is 227 trainable tensors. All parameters are deployed and intended to receive gradients. Constants/basis metadata are validated buffers/configuration, not trainable parameters. Assert actual counts and inventories during preparation.

## 8. Masking, differentiation, precision and checkpoint execution

Mask inputs before arithmetic with `where`/selection, not `NaN*0`. Invalid wrapped copies contribute no energy, count, density, coefficients, local edges, pool mass or gradients. The core supports mask holes as well as prefixes. Public valid inputs and derived states must be finite; do not skip invalid events, substitute baseline logits or repair momenta. Padding robustness in core tests does not authorize nonfinite public production inputs.

The complete finite computation differentiates through value/scorer maps, normalized measures, amplitudes, both coefficient components, all filter factors/responses, phase-dependent return, local contrast, RMS norms, residual FFNs and readout. Fixed frequencies are not trainable. Masks/counts are discrete inputs. Native trimming/sorting/quantiles intentionally retain their existing nondifferentiable behavior. Modular reduction has a representational seam, but its periodic trigonometric composition is smooth on the circle; do not demand whole-classifier periodicity while ordinary native angular features change. The compact local kernel is differentiable for required first derivatives, including duplicates and its zero-support boundary. No learned route is detached.

| Operation | Training policy |
| --- | --- |
| Signed momentum `asinh`, eta compactification, phi modular reduction | Small input-only FP64 geometry, then FP32 storage |
| Energy totals/amplitude logs | FP64 reductions; normalized fractions/statistics stored FP32 |
| Chebyshev recurrence and sine/cosine basis evaluation | FP32 outside autocast; FP64 retained in mathematical oracle mode |
| Compact local geometry | FP64 distance/cubic cutoff in receiver tiles of 32, then FP32 cached kernel |
| Embedding, value/scorer/fusion/FFN/classifier linear maps | Native FP16 autocast, FP32 masters |
| Exact GELU in embedding/FFN/readout | Input activation dtype: FP16 during AMP training, FP32 at evaluation |
| Field analysis/return, U/D channel contractions, eta-mode response contractions | Explicit FP32, real arithmetic |
| `tanh`, sigmoid, normalized weights, effective support, RMS, GLU products, residual/pool sums, CE | FP32, except the declared FP64 amplitude reductions |
| Evaluation | FP32 learned computation; the same small declared FP64 input/geometry reductions |

These are scoped sensitive geometry/reduction exceptions, not whole-model FP32 training. Explicit FP32/FP64 means an autocast-disabled region around the actual operation, including checkpoint recomputation; casting inputs alone does not prevent autocast from downcasting a bmm/einsum. Cast both FFN hidden factors to FP32 before their GLU product. Verify actual scalar GEMMs use FP16. Never silently switch to BF16, complex-half arithmetic, TF32, all-FP32 training or FP64 field banks. A double-precision test mode must preserve FP64 instead of hard-coding casts that invalidate gradcheck.

Field analysis is batched `Psi.T @ (mu*Z)`; return is `Psi @ Ctilde /264`. Compute measures separately or as a bounded batched dimension; do not broadcast to `[B,N,M,C]`. Filter via rank-8 reductions and small eta matrices, not dense `[M,32,32]` production kernels. Compute local messages as `w @ Z_features - row_sum(w)*Z_features`, with the declared denominator; never materialize `[B,N,N,31]` differences. Dense matrices exist only in small independent references. Precision/profile evidence records critical intermediate shapes as well as dtypes, so a hidden large broadcast cannot pass simply because it happens to fit memory.

Cache Psi, local kernel and energy inputs once **as forward-local tensors**, passed explicitly to the twelve block checkpoints. No mutable module field holds a graph, coefficient bank or another forward's geometry. Production input geometry does not need a parameter gradient; nevertheless the already-trimmed diagnostic core must support coordinate/energy derivatives without artificial detaches. Native trimming itself is not the input-gradient oracle.

Checkpoint each complete block non-reentrantly with RNG preservation. Input geometry and readout are outside; evaluation uses no backward/checkpoint graph. Dropout draws occur in block order, feedback output then FFN output, using the same FP32 uniform/inverted-keep rule in eager and checkpointed implementations. Explicit masks support oracle comparisons. Detached diagnostics run only on original forwards, never twice during backward recomputation. Two outstanding forwards/backwards must not share mutable state. Use eager PyTorch first; no new extension, `torch.compile` dependency or environment installation is assumed.

Cancellation is expected when signed coefficients nearly vanish. Compare FP32 sums against FP64 evaluation of the **same rounded operands**, using an absolute scale proportional to sums of absolute terms, not relative error to zero. Enforce phase-pair signs and constant-mode identities. Input scaling makes raw vector extremes manageable but cannot recover rounded native information. Field responses/RMS gains remain learned and can grow; finite outputs are not a proof of million-update stability. Nonfinite forward/parameters/optimizer state are fatal. Native gradient overflows follow scaler skip accounting; encode diagnostic flags/null magnitudes without JSON NaNs. Excessive skips fail admission rather than triggering clipping or more training.

## 9. Independent correctness, mechanism and learning tests

Create two independent references: an explicit particle-sum coefficient/filter/return implementation, and the dense spatial-kernel formula above. Neither imports production basis/filter/reduction helpers. Verify primitive values, intermediate coefficients, both return components and derivatives, not merely final logits. Build dense channel kernels from copied U/D/response values independently; use tiny cases to avoid production-size pair-channel tensors.

Freeze a tolerance/case policy before remote evidence. FP64 analytic-reference forward comparisons use `rtol=1e-8, atol=1e-10`; gradients `1e-7,1e-9`. Well-scaled FP32 forward/gradient comparisons use `2e-5/2e-6` and `2e-4/2e-5`; actual AMP versus FP32 uses `2e-3/2e-3` forward and `1e-2/1e-3` gradients. Contraction-specific cancellation envelopes use the stated summands and reduction lengths, not a blanket larger model tolerance. Publish failed paths and maximum tolerance ratios. Gradcheck starts at step `1e-6`, `rtol=1e-3, atol=1e-5`; directional finite differences use `1e-4,1e-5,1e-6` with reported convergence on well-conditioned fixtures.

Required evidence includes:

1. **Basis/domain:** independent Chebyshev recurrence/polynomial values, constant modes, signed cosine/sine convention, `2*pi` periodicity, opposite sides of the phi seam, broad eta/tail inputs, both eta parities and a deliberately nonzero odd filter. Verify the field's conditional shift property while holding source states/measures fixed; do not falsely assert full classifier shift/reflection invariance.
2. **Filter/kernel equivalence:** identity and nonzero rank factors, full eta mixing, isolated real/imaginary responses, zero-frequency treatment, dense versus factorized channels, and explicit pair-sum versus analysis/filter/return. Match gradients for inputs, measures, U/D and every response tensor. An equivalent kernel execution is correctness evidence, not a trained scientific ablation.
3. **Measures/support:** exact singleton and all-zero-energy limits, totals/floors/denominator bounds, count changes, energy-scale changes around E0, concentrated energies, near-collapsed scorer outputs, soft displaced particles and distinct coincident particles. Verify the constant channel's normalized zero mode and explicit amplitude/count statistics separately. Do not demand false invariance under duplicating/splitting constituents.
4. **Masks/sets:** eval permutations and per-particle equivariance with trimming/dropout disabled; mask holes, wrapped copies, padded perturbations and zero masked gradients; batch independence; lengths `1,2,17,65,97,128`. Padded output rows stay zero after biased projections/residuals. Native wrapper tests separately verify exact native trim outputs/RNG/counter behavior.
5. **Extremes/cancellation:** opposite signed feature contributions, almost zero coefficients, equal coordinates/unequal PID, local support boundary, tiny/zero energies and finite vector components up to `1e30` before internal `asinh`. Test large eta in the geometry core and realistic bounded detector features under actual AMP; do not claim arbitrary enormous ordinary features are safe for FP16 GEMMs. Negative valid energy, empty jets and valid NaN/Inf fail descriptively.
6. **Full-model active gradients:** every one of 227 trainable tensors has finite nonzero gradient over a diverse fixture union; every intended family changes in a populated learning probe. Include field factors, real and imaginary responses in all twelve blocks, scorer/value maps, both normalized measures' learned consequences, local feedback columns, both FFN maps, norms and readout. Use local-neighbor, nonzero-sine and nonzero-energy fixtures so a structurally disabled path cannot pass accidentally. Require explicit derivative/perturbation paths from displaced/PID features through fields to other particles, from phases through returns, and from early field output into later field coefficients. Fixed-weight route cuts establish activity, not generalization.
7. **Execution purity:** independent dense/eager versus factorized/checkpointed whole models, matching dropout masks, two live graphs, backward recomputation and exception cleanup. Parameter and already-trimmed-core input gradients must agree; no native-ParT initial-logit identity is required.
8. **Actual Ranger learning:** fresh full-depth disposable model, locked starting LR/CE/dropout, 16 successful updates within at most 64 attempts on a frozen learnable synthetic ten-class fixture. Require lower mean CE over the final four successful updates than the first four, finite parameter/moment updates and route coverage. Repeat with real allocated-GH200 FP16/scaler execution. No probe state enters production and no fixture result is a classification claim.
9. **AMP skips and LR:** injected gradient overflow advances attempted/data/LR position but not RAdam/Lookahead state; scaler evolves correctly. A nonfinite forward cannot publish a selected checkpoint. Verify milestones across index 700,000 and subsequent boundaries with unit fixtures, not extra production exposure.

Diagnostics retain bounded scalar distributions: count/energy/support strata, eta tails, field coefficient amplitudes and cancellation scales, real/imaginary contributions, return magnitudes, local neighbor mass, update/residual ratios, U/D/response/norm-gain magnitudes, scorer saturation, per-family gradients and scaler/skips. Probability sums agree with one within `2e-5`; energy denominators obey `[0.5,1.5]` with `1e-5` slack; support is within `[1,n]` with rounding slack; mask/constant identities are independently checked. Saturation counts are observations, not an invented objective or automatic performance criterion.

## 10. Integration and implementation sequence

Create a new `part_ev_particle_field/` package and fresh `checkpoints/part_ev_particle_field/<run-id>/` namespace. Proposed files/interfaces below are future work; no existing campaign package is patched by this plan.

| Proposed files | Responsibility/reuse |
| --- | --- |
| `config.py` | Torch-free `part_ev_particle_field_v1` schema, science/execution identity, one task, inventory/counts, recipe specialization, tolerances, budgets and source allowlist |
| `basis.py`, `measures.py`, `geometry.py` | Mixed basis, stable energies/statistics, mask-safe compact local kernel; explicit dtype policy |
| `field.py`, `block.py`, `model.py` | Packed factorized real-pair filter, repeated particle exchange, native trimmer/input embedding and invariant readout |
| `oracle.py`, `fixtures.py`, `verification.py` | Independent sum/kernel math, frozen cases, gradients, activity and Ranger probes |
| `precision.py`, `observations.py`, `diagnostics.py` | Actual functional GEMM/bmm/einsum dtype inventory, pure detached health, process-tree/cgroup peaks and bounded profiles |
| `runtime.py`, `restart.py`, `retention.py`, `engine.py` | Native recipe steps, complete continuation, transactional selection, two-generation publication and finite-file evaluation |
| `protocol.py`, `benchmark.py`, `evidence.py` | Immutable closure/data/environment authority, complete measurements, independent raw-evidence admission |
| `metrics.py`, `submission.py`, `status.py` | Shared metric conventions, duplicate-safe scheduler state, full-completion gate, honest read-only status |
| `scripts/submit_part_ev_particle_field.py`, `scripts/run_part_ev_particle_field.py` | Read-only plan plus prepare/benchmark/summary/dispatch/train/complete/evaluate/report/status/reconcile/resume phases |
| `sbatch/submit_part_ev_particle_field.sh`, `sbatch/run_part_ev_particle_field.sh` | Frozen-source/interpreter checks, allocated-device preservation, CPU/GPU phase separation and signal handling |
| `tests/test_part_ev_particle_field_*.py` | Math/model/precision/learning/restart/engine/metrics/protocol/evidence/benchmark/launcher and crash tests |

Expose `build_model(seed=101,trim=True,checkpointed=True)`, four-input `forward`, an already-trimmed diagnostic core, `deployment()` and ordered parameter/buffer inventory. Production cannot change mode counts, ranks, local radius, normalization or checkpoint execution to pass capacity. Test-only small-width models and dense references never authenticate production evidence.

Reuse [RECIPE/learning_rate](../part_ev_fullscale/protocol.py), [Ranger](../part_ev_fullscale/optimizer.py), [data streams](../part_ev_fullscale/data.py), [RNG/atomic-save primitives](../part_ev_fullscale/checkpoint.py), [metric math](../part_ev_fullscale/metrics.py) and [finite validation loader/fingerprints](../part_ev_screen/data.py), with new run authority. Preserve exact YAML bytes and reject adjacent generated auto-YAML; verify train/val membership, content hashes and entry counts with strict readers. Reuse the transactional patterns in [class-template engine](../part_ev_class_template/engine.py), [retention](../part_ev_class_template/retention.py), launcher and [covariance evidence](../part_ev_covariance/evidence.py), adapting rather than importing hardcoded campaign schemas/tasks.

Audit native assumptions explicitly: replace native-logit identity with independent model/gradient references; reference parameter inclusion with the replacement's exact inventory; eight MHA/32 State-EV gradient counts with twelve active field blocks; zero-output initialization checks with nonzero field learning; BN-update and `.mod.use_amp` assumptions with RMS/mode/dtype evidence. The untouched reference keeps its own native checks in disposable timing. Strong replacement evidence is required, not simply deletion of failing gates.

Implementation order is: (1) frozen science/inventory and independent basis/measure/kernel oracles; (2) field/local/block/model mathematics and gradients; (3) AMP tracing, checkpoint purity and Ranger learning, with actual remote cases encoded as pending; (4) complete-state restart/transactional engine and finite metrics with failure/rejection tests; (5) immutable closure, authenticated admission and duplicate-safe pipeline, including initially dependent dispatch. Applicable local verification through step 5 establishes S1 benchmark queue-ready software. Under later execution authorization, step (6) begins with S2 actual Tigris submission preflight, then the initial pipeline queues preparation/benchmark to produce S3 compatibility/capacity/numerical/timing/continuation evidence. Summary and the already-queued dispatcher independently authenticate admission before automatically submitting one candidate production chain, without a second manual command. S4 actual training completion precedes evaluation; S5 actual evaluation completeness precedes completed reporting.

## 11. Complete restart and transactional validation

Serialize schema/science/source/data/environment/run authority, every parameter/buffer, validated basis constants, full Ranger inner RAdam moments/per-parameter steps/ten-entry cache, all Lookahead slow weights/counter, GradScaler state, Python/NumPy/CPU/CUDA RNG, every module training mode, native trimmer enabled flag/counter, private loader generators, split seeds/shards/file inventory/cursors, attempted/successful/skipped counts, consumed train/validation batches, validation phase/history and selected-checkpoint references/hashes. Ephemeral basis/coefficients are regenerated, not stored as dataset-wide state. No autograd graph is serialized.

Enforce `attempts=successful+skipped=train_batches_consumed`, `lookahead_counter=successful %6`, `validation_batches_consumed=2500*committed_checks`; at most one scheduled check is pending. Validate exact optimizer parameter mapping and all populated moments. Resume full state, never selected inference weights. Rebuild both loaders at epoch zero with original worker/file/seed rules; replay consumed batches with **no model/optimizer work**, verify private generators and subsequent raw fingerprints, then restore global RNG and module/trimmer state. Do not restart validation streams at each check or reset LR per allocation.

At each scheduled boundary, commit complete post-attempt state as `validation_pending` with the pre-validation cursor/RNG. Evaluate the next 2,500 batches in FP32 without advancing training. Publish any strictly improving selected weights and check record durably, then atomically commit a new restart pointer referencing the post-validation state, metrics and selection. Only that pointer makes the check visible. An interrupted validation retries from its committed pre-validation cursor; it cannot retain a metric from another cursor or train past an uncommitted check. Exact ties keep the first best checkpoint.

Save every 1,000 attempts, at initial/final boundaries, before/after validation and controlled stops. Retain two committed full generations plus one write temporary, selections referenced by either generation and the final deployment file. Write/fsync payload and references, atomically replace the index, then reclaim only unreferenced owned files. Corrupt latest state requires explicit reviewed previous-generation fallback with recorded rollback, never silent selection of any loadable file. An unexpected hard-kill tail is discarded; continue the canonical committed trajectory, report lost/recomputed work separately and never merge uncommitted metrics. Loader replay itself never repeats optimization.

Keep **exact restoration** separate from **recomputed trajectory** comparison. Immediate serialization/load/restore of every stored field, including health, is exact. For subsequent numerical model/moment/slow tensors require elementwise `abs(delta)<=min(1e-4,1e-5+1e-4*abs(reference))`; CE uses `min(2e-4,1e-4+1e-5*abs(reference))`. Data hashes, RNG/private generators, attempts, LR, modes/trimmer, skips/scaler and discrete training state remain exact. Independently validate complete numerical-health records on both paths. Use a versioned `particle_field_trajectory_v1` policy in science/evidence authority, with these explicit categories:

| Health category | Comparison rule |
| --- | --- |
| `jets`, `valid_particles`, `singletons`, `zero_energy_jets`, raw-eta-tail count, block/mode inventory and input/mask fingerprints | Exact; input populations cannot drift with activations |
| Measure-sum/floor residuals, energy-denominator/support extrema, coefficient/return magnitudes, local mass, factor/gain/gradient magnitudes and update/residual ratios | Independently finite, well typed and within their declared mathematical/health bounds on both paths; retain both values and every difference |
| `gate_saturated` and `coefficient_near_zero` | Feature-dependent observations, not training counters; both complete counts must lie within their populations, with differences and bounded raw crossing examples retained |

Define saturation on sigmoid probabilities outside `[0.01,0.99]` and near-zero coefficients by `abs(C)<=1e-6`, evaluating predicates on the stored rounded FP32 values promoted to FP64. These predicates affect diagnostics only. A nearby ULP can change a threshold count without changing the training state; it cannot excuse any model/moment/RNG/cursor error. Missing/nonfinite/malformed health or failed bounds on either path remain fatal. Do not exempt fields by a name substring, round away discrepancies or stop inspecting numerical state after the first observation difference. This policy does not loosen the tensor tolerances or exact restoration.

After 16 successful learning updates, compare twelve more updates with a disk split after three, crossing Lookahead at successful steps 18 before and 24 after restoration. Include uninterrupted repeat, restored continuation and restored repeat as separate verdicts; add authentic ROOT next-batch and validation-boundary probes. Fresh-from-seed repeatability is separately reported. The [SPORC covariance policy](../part_ev_readouts_sporc/COVARIANCE_CONTINUATION_POLICY.md) explains a scoped health-check correction, not an automatic amendment to this Tigris experiment; its unresolved fresh-run moment differences remain unresolved.

## 12. Automatic Tigris pipeline and submission integrity

Target one GH200 on Tigris, Linux aarch64, remote repo `/home/ryreu/atlas/Fresh_check`, interpreter `/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python`. Initial GPU requests use 12 CPUs/128 GiB host memory, two workers and four compute threads. Verify actual site syntax, environment/source compatibility and live account/partition/QoS limits later. No environment modification or SPORC port is implied; x86/DDP/SyncBatchNorm execution is a different specialization.

### Milestones and gate timing

These are distinct milestones; completing an earlier one does not assert evidence from a later stage.

| Stage | Milestone and required evidence | Action blocked by missing or failed requirements |
| --- | --- | --- |
| S1 | **Benchmark queue-ready software:** candidate and pipeline implemented; applicable local mathematical, gradient, learning, checkpoint, transaction, source-closure and submission tests pass. Remote-only checks are implemented as substantive gates and explicitly pending. The completion/evaluation gate software must reject incomplete or forged fixtures. | Declaring the software ready to queue its benchmark; no GH200 benchmark run is required to reach S1. |
| S2 | **Remote submission preflight:** before submitting the initial pipeline, verify the actual environment/source compatibility, storage, account/partition/QoS and feasibility of its initial job requests. | Initial pipeline submission. This does not establish benchmark-derived full-training/evaluation feasibility. |
| S3 | **Production admission:** actual queued preparation and GH200 benchmark pass all required correctness, numerical-health, memory, restart and measured-runtime gates. Summary and the already-queued dispatcher independently authenticate and reconstruct the evidence and production requests. | Automatic submission of the one candidate production chain. Missing or failed benchmark admission still blocks production. |
| S4 | **Training completion and evaluation eligibility:** after production, authenticate all 1,000,000 attempted updates, 50 committed validation checks, complete continuation bookkeeping and the selected checkpoint. | Final evaluation; passing software tests of this gate at S1/S3 is not actual training completion. |
| S5 | **Evaluation completion and reporting:** authenticate the complete required evaluation population and prediction chunks bound to the matching selected checkpoint before publishing completed final results. | Completed final-result reporting. Failure/status reports may still describe incomplete work. |

Local tests establish S1 evidence only for the execution they exercise; actual ROOT/GH200 instances remain mandatory at S3. Source/environment/storage/request identities are rechecked at their existing later boundaries. S4/S5 gate implementations and failure tests are verified before production, but the actual full-training and final-evaluation artifacts cannot be required at S3.

After S1 software verification and S2 remote submission preflight, the later initial submission freezes source/authority and queues **prepare -> benchmark -> summary -> dispatch** together. Benchmark depends `afterok` on preparation; summary uses `afterany` of benchmark to report failures but returns nonzero on incomplete/failed S3 pre-production evidence; dispatch uses `afterok` on summary. Dispatch is already queued, with explicit one-candidate auto-production authority. Successful admission requires no second manual command. Initial request ceilings are preparation 120 minutes, benchmark 330, summary 15, dispatch 30 and report 60; verify each against live limits before submission. They are disposable-phase ceilings, not measured full-training estimates. An incomplete timed-out probe cannot publish complete evidence or authorize production. Preparation/controllers are CPU jobs; metric reporting requests 16 GiB and must demonstrate an isolated 5M-event metric peak below 8 GiB. GPU benchmark/train/evaluation use the declared 128 GiB host request.

Dispatch independently reopens authenticated raw evidence and reconstructs case coverage, numerical conclusions, resource bounds and requests. It validates owned preparation/benchmark allocations through Slurm accounting: user, account, partition, phase resources (CPU preparation, exactly one GH200 benchmark), commands, paths, dependencies, job identities and successful terminal status. `COMPLETED` alone or an editable green summary is insufficient; missing accounting blocks admission. Then seal production authority and automatically queue exactly one fresh seed-101 chain: **train -> CPU full-completion gate -> full-validation evaluate -> report**. Probe/timing states never seed production.

After production, the S4 completion gate independently verifies final restart authority, one million attempts, all 50 correctly placed checks, 125,000 validation batches, coherent optimizer/cursors and selected-checkpoint provenance. Evaluation repeats the audit. A shortened run exiting zero cannot unlock evaluation. Pre-production rejection tests verify the gate software, not actual completion. At S5, authenticate the complete balanced evaluation population and all matching prediction chunks/checkpoint identity before publishing completed final results.

Freeze a committed allowlisted archive containing every local transitive import required by workers/controllers/reference timing/data/metrics. Reject relevant dirty executable source, missing closure, symlinks/path escapes and imports from the live checkout. Verify native Weaver 0.4.17 source and actual Python/PyTorch/CUDA/cuDNN/NumPy/uproot/awkward identities. Test import/build with the live checkout removed. Hash source/data/environment/launch/raw proof and bind production to them. Hashes establish owned-artifact integrity, not security against an owner rewriting all manifests.

Persist each exact submission intent before `sbatch`; record a strictly parsed acknowledged ID afterward. Missing/malformed acknowledgments remain unknown and are never automatically retried or declared absent from `squeue`. Reconcile against owned `scontrol`/`sacct` command, user, paths and dependency evidence. Nonblocking dispatch locks prevent concurrency; complete recorded chains are idempotent. Partial chains require reviewed reconciliation and may submit only a verified missing tail, never a second training root. Failed/running/unknown prior jobs must be accounted for; do not cancel or replace existing campaigns automatically.

Sanitize inherited Slurm/rank/NCCL and allocator overrides at submission; workers preserve Slurm's allocated `CUDA_VISIBLE_DEVICES`, require one visible GH200, and import frozen source only. CPU controllers hide CUDA. Pin thread/TF32/cuDNN settings and record relevant remaining environment. TERM/USR1 handlers request a safe checkpointed stop, wait for the child and propagate its actual exit status. A wrapper must not convert a failed benchmark to success.

## 13. Measured feasibility, allocation continuation and storage

No GPU measurements have been performed for this candidate. Before admission, independently benchmark fresh disposable reference and candidate arms with identical first real-batch hashes and the same data/execution policy. This is short timing/correctness work, not a new full control training.

Required measurements: 20 settling plus 4,200 real-data batch-512 attempted updates in complete windows `[1000,1000,1000,1000,200]`, including fetch/transfer, forward, backward, recomputation, Ranger and ordinary diagnostics; 10 settling plus 40 full-length backward/optimizer attempts with trimming disabled only in that named stress probe and **128 valid constituents**; actual AMP numerical/skip histories; 128k-event FP32 streaming validation; one authentic finite 100k validation file. FP32 inference uses maximum-length inputs: batch-256 throughput with 10 settling/20 measured forwards, batch-512 capacity with one settling/three measured forwards, and synchronized batch-one latency with 10 settling/100 measured forwards. Settling steps are not an optimizer warmup. Raw synthetic stress batches are prepared outside the measured step; each step still constructs its own basis/kernel and includes transfer, forward/backward/recomputation and optimizer work.

Also measure three fully populated restart/selected writes each and use the worst, including CPU copies, source/storage verification, fsync/index/reclaim; exact load/restore; full process-entry cold startup including imports/CUDA/first fetch; loader-only replay at representative cursors and its worst projected cumulative cost; and 5M-event global metrics in an isolated CPU process. Do not extrapolate only forward speed or ignore geometry/local computation.

Reset/read CUDA peak **allocated and reserved** counters over complete training/recomputation/inference paths. Require `allocated<=reserved<=0.90*actual_device_total`. Measure process-tree/cgroup transient host peaks including workers and metric child, below 90% of allocated host memory, without OOM events. Post-step samples do not exclude peaks. Per-process high-water sums are conservative, not simultaneous peaks; use cgroup peaks or continuous tree sampling. Four settled post-graph-free live-allocation checks must vary by at most 64 MiB; this supplements peak checks. Missing resource evidence fails admission.

Calculated maximum-length accounting, not measured peaks:

| Quantity | Estimate |
| --- | ---: |
| FP32 weights | 9.38 MiB |
| Weights + two RAdam moments + Lookahead slow weights | 37.52 MiB before metadata/buffers; gradients add 9.38 MiB |
| Particle state `[512,128,128]` FP32 | 32 MiB |
| Shared basis `[512,128,264]` FP32 | 66 MiB |
| Two-measure coefficients `[512,2,264,32]` FP32 | 33 MiB each for original/filtered banks |
| Rank coefficients `[512,2,264,8]` FP32 | 8.25 MiB |
| Shared local matrix `[512,128,128]` FP32 | 32 MiB |
| One FFN width-384 activation FP16 / FP32 product | 48 / 96 MiB |
| Twelve saved checkpoint-input particle states | Approximately 384 MiB, before other activations and shared geometry |
| Forbidden broadcast `[512,128,264,32]` FP32 | **2,112 MiB per measure**; never allocate this production tensor |

These are individual arrays, not an additive peak proof; multiple coefficient/activation/geometry workspaces and allocator reservations coexist. Receiver-tiled FP64 local geometry also needs temporary space, and test-mode coordinate gradients retain more graph than fixed production inputs. Include actual backend copies/workspaces rather than assuming every transpose is free.

Per jet/block, calculated projection work is `128*164224` MACs; analysis+return `4*128*264*32=4325376` MACs; rank/channel/eta filtering 336,896 MACs; local aggregation `128*128*31=507904` MACs. Twelve bodies total **314,290,176 MACs/jet**, about **0.629 GFLOPs/jet** at multiply-add=2, excluding embeddings/readout, basis/local construction, norms/nonlinearities, weight/statistic reductions and other arithmetic. The entire network is not asymptotically linear in particles because local geometry/messages are quadratic. Backward plus checkpoint recomputation adds roughly three forward-equivalent bodies beyond forward as an accounting approximation. FP32 field contractions and FP16 dense maps have different efficiency; parameter/FLOP estimates do not predict GH200 hours. Profile all stages and label unsupported profiler FLOPs honestly.

Let `tau_a` be the larger of the slowest complete real-data window per attempt and full-length stress step time plus measured real loader-only fetch time. This conservatively checks the native trim-length distribution against the maximum-length path rather than assuming the margin covers that difference. Let `tau_v` be measured time per 128k validation and `tau_r,tau_w` worst restart/selected-write times. With `m` planned continuations use

$$
T_{train}=1.30[10^6\tau_a+500\tau_v+(1105+3m)\tau_r+51\tau_w
+(m+1)\tau_{cold}+\sum_j\tau_{replay,j}+T_{audit}].
$$

Verify the implementation's save-call bound. Project evaluation separately from the slower authentic finite/streaming rate, 50 chunk publications, selected load, startup and full global metrics with the same 1.30 margin. Require measured skip fraction below 5% in admission and at production checkpoints; never extend exposure. Include queue/allocation versus active-work hours separately in reporting.

Prefer one allocation when the measured full request fits live account/partition/QoS limits. Historical 480/24-hour defaults are not current facts and must not clamp projections. If shorter allocations are needed, admission requires a tested finite continuation policy: at most eight predeclared continuations in one serial production chain, with segment counts/times derived from measured work **and increasing replay costs**. Dispatch queues the bounded segment chain and final completion gate. Successor `afterany` dependencies are allowed only with explicit predecessor authentication: continue a verified controlled-stop exit 75, no-op after full completion, fail closed after unexpected failure/unknown state. Each segment restores complete state; the final gate demands the whole scientific budget. Reserve at least 900 seconds or measured worst save/shutdown time, whichever is larger, and avoid starting validation without time to finish/commit it. If no reviewed policy fits, report infeasibility; do not shrink bandwidth, remove local detail, detach gradients, lower batch or shorten training silently.

Evaluation resumes authenticated finite-file chunks under the same bounded allocation principle. A timeout or partial population is not completed evaluation. Unplanned terminal-job recovery and previous-generation fallback remain reviewed actions, not automatic duplicate submissions.

For `P=2458763`, budget selected files by `W=8P+2 MiB`, full restart payloads by `R=24P+16 MiB`, checked against actual populated bytes. Peak owned storage allowance is

`4W + 3R + 5M*48 bytes predictions + 256 MiB logs + 64 MiB reports + 2 GiB disposable proofs + 256 MiB source + 4 GiB free reserve`,

approximately **7.08 GiB**. This covers two referenced selections/final copy/temporary, two restart generations/temporary, 50 file-sized prediction chunks (ten FP32 logits plus int64 label), bounded proofs and reserve. Do not persist dataset-wide field coefficients, activations, per-event archives or copied ROOT data. Reconcile only authenticated owned temporary namespaces and unreferenced files; foreign/old campaign files cannot be deleted or credited as reusable free space. Recheck remaining storage before large writes. Exceeding an allowance requires revised declared accounting and renewed admission, not ignored disk growth.

## 14. Failure injection and stage-specific admission matrix

Adapt existing [class-template restart](../tests/test_part_ev_class_template_restart.py), [engine](../tests/test_part_ev_class_template_engine.py), [launcher](../tests/test_part_ev_class_template_launcher.py), [covariance admission](../tests/test_part_ev_covariance_admission.py) and [continuation-comparison](../tests/test_part_ev_covariance_continuation_comparison.py) scenarios. Their stubs establish controller logic, never GH200 capacity or mathematical field correctness.

Inject failures before/after payload fsync and pointer commit/reclaim; during validation and selected/check-record publication; after attempt one million before completion publication; and during prediction chunk writes. Verify bounded retention, exact selected references/cursors/RNG, first ties and idempotent finalization without replaying completed million-batch streams. Test disk exhaustion, corrupt latest state, missing selected reference, stale temporaries, path/symlink escape and unrelated files surviving cleanup.

Scheduler tests cover unknown acknowledgments, duplicate/concurrent dispatch, partial chains, failed/foreign allocations, absent accounting, changed dependencies/live limits, wrapper exit propagation, controlled stops versus unexpected failures, missing frozen imports and resealed but semantically incomplete raw evidence. Remove each mandatory evidence family and violate every numeric bound in turn; a green outer flag/hash must not authorize production. Read-only status/plan must show committed progress separately from observations and current admission separately from saved summary.

| Gate | Required substantive evidence | Checked at / action blocked | Blocking examples |
| --- | --- | --- | --- |
| Science/input/source | Exact single task/recipe/YAML, train/val-only membership/content, compatible immutable environment/closure | S1 local specification/closure → benchmark queue readiness; S2 actual runtime/source → initial submission; S3 prepared data authority → production | Extra control/seed, changed preprocessing, test inventory or stale executable source |
| Model inventory | Actual 2,458,763 count/227 tensors, twelve field exchanges, fixed modes/rank/radius, buffer values | S1 local inventory → benchmark queue readiness; S3 authenticated prepared inventory → production | Hidden topology change, bypass, dead expected parameter |
| Field mathematics | Independent particle-sum and spatial-kernel values/gradients, complex-sign and eta-mixing cases | S1 applicable local tests → benchmark queue readiness; S3 required preparation/benchmark evidence → production | Coverage or numerical bounds fail |
| Geometry/measures | Periodicity/boundaries, count/amplitude/floor/support identities, local limits and cancellation | S1 local tests → benchmark queue readiness; S3 required preparation/benchmark cases → production | Lost padding control, malformed measure, undefined small/extreme jet |
| Active learning | All intended route gradients/changes and real Ranger CE learning | S1 local Ranger/route tests → benchmark queue readiness; S3 actual GPU learning → production | Finite outputs only, disabled fields or disconnected later exchange |
| Precision/execution | Actual scalar AMP and declared sensitive dtypes; checkpoint/eager gradients and two graphs | S1 local execution tests → benchmark queue readiness; S3 actual GH200 AMP/recomputation → production | Unobserved operation, hidden BF16/all-FP32 or mutable graph cache |
| Exact restart | Complete populated state serialization/immediate restoration | S1 local populated restore → benchmark queue readiness; S3 required GPU restore → production | Any missing/changed stored model/optimizer/RNG/cursor/mode state |
| Numerical continuation | Split twelve-update and real-stream paths, original tensor bounds, exact discrete state and independent health | S1 local continuation → benchmark queue readiness; S3 actual GPU/ROOT continuation → production | Moment/weight tolerance failure, wrong input/RNG/LR or unexamined health |
| Transactions/failures | Validation/retention/completion/evaluation crash matrix | S1 software/fault tests → benchmark queue readiness; S3 authentication of required test evidence → production | Uncommitted metrics reused, unsafe fallback/cleanup or optimization during loader replay |
| Full capacity | Actual GH200 global-512/length-128 backward/recompute, allocated/reserved and host transient peaks | S3 actual GH200 benchmark → production | OOM, margin violation, missing measurement or retained graphs |
| Full cost/storage | Complete timing windows, I/O/cold/replay/metrics, complete schedule request and bounded storage | S3 complete measured cost/storage evidence → production; S2 initial storage/request feasibility is checked separately below | Incomplete evidence, understated request or untested segmentation |
| Dispatch authority | Owned evidence allocations, raw re-review, live limits, prequeued dispatch, durable submission journal | S3 actual owned evidence allocations and reconstructed production requests → automatic production submission | Scheduler label/green summary alone, unknown/duplicate/partial authority |
| Completion/evaluation gate software | Tests reject incomplete or forged training records, mismatched selected checkpoints, partial/forged prediction chunks and invalid global metrics; completion/evaluation crash and recovery tests | S1 software verification → benchmark queue readiness; S3 authentication of required pre-production test evidence → production | A gate trusts a completion flag, accepts incomplete/forged fixtures or mixes checkpoint identities |
| Remote submission preflight | Actual environment/source compatibility, storage, account/partition/QoS and feasible initial pipeline job requests | S2, before initial submission → initial pipeline submission | Unsupported runtime, insufficient initial storage, invalid account/resources or infeasible initial requests; no benchmark-derived feasibility is inferred |
| Submission software | Local source-closure, initial dependency/dispatch, durable-intent, duplicate/unknown/partial-chain and failure tests | S1 software verification → benchmark queue readiness; S3 required submission-evidence authentication → production | Dispatch omitted from the initial pipeline, unsafe retry, duplicate train root or a green-summary bypass |
| Training completion / evaluation eligibility | Actual authoritative full 1,000,000 attempts, all 50 committed checks, complete optimizer/continuation/cursor bookkeeping and the single selected-checkpoint identity | S4, after production → final evaluation | Short/incomplete/forged run, missing check, incoherent continuation or selected provenance; Slurm success alone |
| Evaluation completion / reporting | Actual complete balanced 5M validation population, matching authenticated prediction chunks and selected checkpoint, global metrics/tie/rejection conventions | S5, after evaluation → publishing completed final results | Partial population, mismatched chunks/checkpoints, shard-average ROC or incomplete results presented as final; diagnostic failure reporting remains allowed |

Each requirement is mandatory at its listed stage (S1–S5 above). The CPU summary and dependent dispatcher independently reconstruct S3 production admission, including required pre-production software proofs, from bound raw cases, arrays/counts/error ratios and allocation identities. Actual S4 training completion and S5 final-evaluation completeness are checked only after their respective runs. Preserve enough bounded numerical proof to validate conclusions; do not replace independent checks with `passed=True`. No accuracy threshold is an engineering admission gate.

## 15. Scientific controls and evaluation interpretation

Additional full control/ablation trainings require separate authorization. Cheap fixed-weight diagnostic cuts do not substitute for trained controls.

**Phase-preserving versus phase-blind field carrier.** Keep particles, local path, measures, basis counts, factor parameters, depth, normalization, initialization seed and recipe. For m>0, replace input coefficient pair by `(A_epsilon(Cc,Cs),0)`, where `A_epsilon(x,y)=sqrt(x*x+y*y+epsilon_p*epsilon_p)-epsilon_p`, `epsilon_p=1e-4`, componentwise. Apply the same paired filter. Replace its phi-dependent return by `sqrt(2)*A_epsilon(Dc,Ds)` broadcast over phi, retaining receiver eta basis and `1/264`; retain signed m=0 processing. Thus nonzero modes supply amplitudes without source/receiver azimuthal phase correspondence; imaginary parameters still affect post-filter amplitudes and are not silently dead. Native particle angular features remain, so this removes field-carrier phase, not every possible angular cue. This control also loses signed/cross-channel phase information and changes activation distributions; it is not a perfectly isolated symmetry intervention. Record initial field RMS/gate/gradient statistics on identical bounded fixtures without fitting a compensating scale or temperature. Better full-model performance would support useful phase-sensitive exchange, subject to these conditioning limits; equal/worse performance would weaken this particular phase-carrier hypothesis, not disprove all spectral methods.

**Repeated refreshed versus static-source fields.** In every block of the control, compute its field normalization/Z/scorer/measure and associated amplitude/support statistics from the embedded initial particle state H0 rather than current Hl. Retain twelve independent filters, returns, particle FFNs and current-state local contrasts. Reuse each block's normalization/value map on current Hl for its local path, requiring a second small normalization/projection invocation in the control; disclose that extra work. All field parameters remain active, with the same parameter count, modes and normalization parameters. Particle nonlinearities can combine static spatial features, but later fields cannot reinterpret earlier contextual particle updates. This is the primary test of refreshed nonlinear exchange. It is a static-field control, not falsely called one linear layer. A further single-exchange model would remove late field parameters/compute and need its own declared capacity accounting/authorization. Better refreshed performance supports contextual reanalysis, not novelty over all stacked spatial convolutions.

**Field necessity and soft-track measures.** A local-plus-particle control removes both field returns while retaining the same local/FFN/readout system and the four amplitude/support statistics. Remove the unused filters and reduce feedback from 99 to 35 inputs; this removes 516,096 parameters, leaving 1,942,667, so capacity/compute differ materially. Separate energy-only versus two-measure controls can test soft/count evidence, but changes in mass normalization and available channels must be disclosed. These are important if an overall candidate win could be explained by local processing or count statistics alone. They are not automatic production arms. A capacity-/compute-matched ordinary backbone and matched-seed repeats would strengthen interpretation and also need authorization.

Use the accuracy-selected checkpoint for full-5M validation accuracy, explicit macro OVO and OVR AUC, confusion information and every rejection point. Rank signal s against QCD by `logit_s-logit_QCD`; main points are R50 for Hbb/Hcc/Hgg/H4q/Zqq/Wqq/Tbqq, R99 Hqql and R99.5 Tbl. Predeclare the repository's supplementary R30 for the first seven identically for candidate/reference. Preserve native `ceil(eff*n_signal)` sorted-signal threshold, inclusive ties, achieved efficiencies, accepted QCD counts and score direction. Merge all 50 finite validation-file chunks globally, verifying five million entries and 500,000 per class; never average per-shard ROC/rejection. Each resumable chunk and its sidecar bind file identity, source/data authority, selected-checkpoint hash, precision, event count, shape/dtype and content checksum. Reuse only a complete verified matching chunk; never combine predictions from different checkpoints.

Report finite-sample uncertainty and whether signal-threshold uncertainty is included; zero QCD survivors give limits, not a precise infinite rejection. Resampling stored scores for uncertainty is allowed without repeated inference or checkpoint selection. Full-5M evaluation overlaps selection data and is **validation**, not independent test. Historical official-test use remains disclosed, and future test evaluation requires a separately frozen protocol/authorization. Audit any reused completed single-GH200 reference before claiming a matched improvement; missing compatible reference means historical/cross-runtime qualification or separately authorized full control, not silent new training. One seed and 50 correlated checks do not establish reproducibility.

## 16. Frozen release, remaining checks and acceptance

The primary release is exactly the twelve-block, 128-channel, two-measure, 264-real-mode/rank-8 model above, with nonperiodic compactified eta, periodic signed phi pairs, eta-mode mixing, density channel, bounded energy emphasis/floor, fixed local contrast, GLU-384 updates, mean-based constituent readout, nonzero initialization and declared checkpoint/precision execution. It needs no recipe exception on its intended native inputs. Any incompatibility requiring optimizer/exposure/input changes must be flagged as a different experiment before implementation, not granted as an engineering fix.

**S1 benchmark queue-ready software** means the candidate and pipeline are implemented and applicable local intermediate/full-model math, gradient, route-learning, precision, checkpoint, transaction, source-closure and submission/failure tests pass. Exact restoration and bounded local recomputation are separately proved; completion/evaluation software rejects incomplete or forged fixtures. The initial-pipeline definition includes dependent dispatch and all substantive remote requirements, explicitly pending. Reaching S1 does not require a completed GH200 benchmark or benchmark-derived production walltimes.

**S2 remote submission preflight** verifies actual environment/source compatibility, storage, account/partition/QoS and feasible initial requests before later authorized pipeline submission. **S3 production admission** then requires actual queued preparation/GH200 correctness, AMP/health, batch-512/length-128 peaks, restart and measured full-cost evidence, unchanged bounded continuation/storage requirements, and independent summary/dispatch authentication before automatically submitting one production chain. **S4** authenticates the actual full training and selected checkpoint before evaluation; **S5** authenticates the complete matching evaluation population/chunks before completed final reporting. Software tests of S4/S5 remain pre-production requirements, not evidence that the actual runs have completed.

Remote-only unresolved checks are actual aarch64 package/native-source compatibility, GH200 AMP/bmm/recomputation behavior, transient device/host peaks, authentic ROOT replay/private generators, measured stage/full-budget costs, populated serialization/durability/quota, Slurm accounting and current account/partition/QoS limits. No such measurements or operational changes were made to write this plan.

Scientific uncertainties remain bandwidth/eta-tail limitations, possible redundancy with existing detector features, loss of effective pair-value inductive bias, filter growth/cancellation, whether soft evidence is actually used, and whether any benefit comes from fields rather than local processing/capacity. Engineering feasibility has moderate confidence pending measurement; confidence in performance improvement is low–moderate. A completed candidate can establish promise or underperformance for this concrete design. Causal, repeatability and eventual independent-test claims need the separately authorized evidence described above.
