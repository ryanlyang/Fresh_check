# Mixed orthogonal/interaction attention: implementation-ready plan

Recorded 2026-12-16. Scientific identifier `mixed_mean_preserving_cayley_state_ev_v1`; controller schema `part_ev_mixed_orthogonal_v1`; task `MIXED_ORTHOGONAL_INTERACTION_RANGER`, fresh seed 101. This document specifies one candidate; it implements and authorizes no code execution, jobs, environment/campaign changes or independent-test access. The present request authorizes a plan despite the earlier research-stage restriction; the [locked comparison contract](LOCKED_JETCLASS_COMPARISON_CONTRACT.md) otherwise governs unchanged. No applicable ancestor/target-directory `AGENTS.md` was found. Source inspection used checkout `cf2f3f8d0d3f4c9b789215228d3a6bca9f172af6`.

## 1. Scientific decision and evidence

Use eight width 128 particle blocks and two native class blocks. Preserve particle blocks 0–3 exactly. In blocks 4–7 replace **physical value heads 6 and 7**, zero-based, with two mean-preserving orthogonal constituent-mixing heads, each value width 16 and query/key rank 8. Keep six conventional physics/ordinary-EV/contextual-State-EV heads 0–5 in those blocks. All FFNs, total particle width 128, class attention and readout remain native.

This is a **changed backbone**, not unchanged full all-eight State-EV with a free extra pathway. Rotating heads execute no native softmax, physical pair bias, ordinary pair values or contextual pair values. Their later states can still receive physical information through early blocks and the six retained heads. The scientific experiment is constrained signed transport alongside conventional interaction, with no extra latent tokens, width or training objective.

The hypothesis is that a limited route preserving projected constituent contrast can complement content-selective aggregation, including when a rare displaced/PID/lepton cue is easy to dilute. This is not evidence that the reference loses rank, or a theorem that preserved contrast is useful signal. Removing some successful interaction heads may hurt. Positive row-normalized attention need not be a Euclidean contraction for every matrix; the proposal does not depend on that false generalization.

The [complete handoff](ARCHITECTURE_RESEARCH_HANDOFF.md) separates positive older EV evidence, small/mixed prefixes, missing outcomes and engineering failures. Its historical streaming-validation maxima86.0943%/86.3151% compare different single-GPU/two-A100 normalization and are not independent-test results. The subsequently recovered [results review](RECENT_EXPERIMENT_RESULTS_20261216.md) now supplies12 completed full-5M evaluations consistent at the **metadata** level with full schedules/selection. The historical full-5M LW reference is 86.27508%, distinct from its selection maximum. State bias's descriptive +0.03404 pp and class-hypothesis readout's +0.02374 pp are small single-seed differences with rejection tradeoffs; GH200 comparisons still lack a demonstrated compatible GH200 control. The reference's Hqql/Tbl main high-efficiency rejection points are missing. Do not replace them by R50.

Those recovered outcomes supersede some earlier unknowns without proving a universally better model or disproving broader mechanisms. Support/triangle final evaluations remain unresolved; the four geometric/field/template/forest directions have no completed classification result in that snapshot. Recorded job failures remain operational evidence. The results assessment used local research/metadata documents only: no cluster query, collector, checkpoint tensor, prediction payload or test event was opened.

Material refinements to the [research assessment](NEW_TRANSFORMER_DIRECTIONS_RESEARCH_20261216.md):

| Decision | Justification |
| --- | --- |
| Two rotating heads only, in the last four blocks | Preserve early physical processing and most late interaction capacity; no expanded backbone |
| Center factors over valid particles | Fix the constant mode, preserve the jet mean and avoid creating particle patterns merely by rotating a constant value bias |
| Bounded smooth factor normalization plus bounded learned strength | Gives explicit conditioning bounds without spectral clipping, QR or extra losses |
| Direct rank 16 Woodbury solve | Defined for dependent factors and n<16; no assumed differentiable orthogonal basis |
| Remove unused late bias/EV/State output channels | Truthful computation/parameter inventory, no registered dead native heads |
| No probability-entry dropout on orthogonal transport | Entry dropout destroys orthogonality; native conventional attention dropout and common output dropout remain |
| Damping control preserves the mean, without post-hoc energy rescaling | Keeps contraction explicit; scalar compensation can undo contraction on some modes |

The calculated candidate has **2,298,006 parameters**, slightly fewer than the 2,327,462 reference. Engineering feasibility is plausible but requires measured admission; confidence in better final accuracy/rejection is lower and unproven.

## 2. Primary research and novelty limitations

[Orthogonal Self-Attention, Zhang and Martens](https://arxiv.org/html/2602.05996) uses a low-rank query/key skew matrix and its **matrix exponential** in skipless, normalization-free models. It discusses QR and finite Newton–Schulz basis construction, including rank-deficiency and finite orthogonality issues. Its initial classification evidence is MNIST with a different optimizer/clipping recipe. We borrow neither that recipe nor its whole-network initialization claims.

[Stable Transformers for Graph Generation, Miglior et al.](https://arxiv.org/html/2609.39739) establishes Cayley node mixing, permutation equivariance and a damping comparison. It also uses orthogonal channel mixing and a different graph-generation architecture. Its conditional transport/isometry reasoning cannot make our input-dependent, normalized residual classifier's Jacobian orthogonal. Neither paper establishes a JetClass gain.

The papers/arXiv records, the [graph paper author's publication page](https://home.vornao.com/publications/) and targeted repository searches were examined. No verifiable released author implementation for those two particular attention models was located; this is a search limitation, not a claim that none exists. Available earlier author code was inspected: [scoRNN's TensorFlow cell](https://github.com/SpartinStuff/scoRNN/blob/master/scoRNN.py), associated with [Helfrich et al.](https://proceedings.mlr.press/v80/helfrich18a.html), constructs a skew matrix and Cayley-derived recurrent weights. Its separately maintained recurrent weights/optimization are **not** our input-dependent fully differentiated forward solve. No external model code or weights are dependencies here.

Orthogonal attention, Cayley maps, low-rank identities and damping are established. The potential contribution is controlled evidence for a mean-preserving signed route inside a detector-informed classifier, including whether orthogonality helps beyond signed transport and losing/reallocating interaction heads. Smooth bounded conditioning is an engineering/design choice, not a first-ever mathematical claim. The [pure-attention rank-collapse result](https://proceedings.mlr.press/v139/dong21a.html) does not diagnose our residual/FFN State-EV network.

Unlike [separate value routing](../part_ev_message_study/model.py) and [coordinated transport](GLOBALLY_COORDINATED_ATTENTION_PLAN.md), C has signed entries and constrained singular values, not nonnegative sender allocation/budgets. Unlike the [scalar/vector backbone](COUPLED_SCALAR_VECTOR_BACKBONE_PLAN.md), it rotates the constituent index of ordinary latent values, not physical momentum components. Subtracting two softmax maps is different from a Cayley constraint. No Lorentz covariance, IRC safety, physical ancestry, independent-evidence decomposition or new information recovery is claimed.

## 3. Locked scientific comparison

| Item | Frozen requirement |
| --- | --- |
| Data/interface | Official 100M training/5M validation; only points/features/vectors/mask, shapes `[B,2/17/4/1,128]`, original membership and retention |
| Preprocessing | Exact [JetClass_full.yaml](../particle_transformer/data/JetClass/JetClass_full.yaml), transforms/scales/clipping, native particle wrap and constant mask |
| Production | One GH200, batch 512, fresh seed 101, exactly 1,000,000 attempted updates including AMP skips |
| Objective | Unweighted ten-class CE on raw logits; no auxiliary objective |
| Ranger | [Reference complete wrapper](../part_ev_fullscale/optimizer.py), RAdam(.95,.999), eps 1e-5, WD0; Lookahead k6 successful steps, alpha.5 |
| LR | Exact [reference schedule](../part_ev_fullscale/protocol.py):1e-3, fifteen factors `0.01**(1/15)` at zero-index intervals 35–49, first decay 700000, final 1e-5 |
| Validation |50 scheduled checks every 20000 attempts;2500 batches/check=1.28M from the same separate continuous stream |
| Selection | Highest scheduled validation accuracy, first exact tie; one selected checkpoint for every metric |
| Precision | Native FP16 autocast, FP32 masters/GradScaler; scoped new FP32 core below; FP32 validation/inference |
| Execution | Native local BN/SequenceTrimmer, two workers/fetch.01/epoch-zero continuous streams/private seeds; TF32/cuDNN benchmarking off |
| Routine final evaluation | Complete balanced 5M validation; independent 20M test sealed during development |

No warmup, clipping, optimizer/LR change, added exposure, pretraining, teacher, class weighting, auxiliary orthogonality/contrastive/reconstruction loss, augmentation, ensemble or test-time iteration expansion. New centering/tanh/bounded factors define the forward architecture; they are not gradient clipping or optimizer projection. Additional full controls/seeds require separate authorization.

Retain all native 17 processed observations, input embedding/BN, trimmer, physical geometry/floors/self pairs, shared width 64 pair stem and original padded BN populations. No raw track recovery, covariance interpretation, new missingness meaning, observer inputs, neutral/soft cuts or direct extra momentum embedding. Points remain in the interface and unused as in native ParT; vectors retain physical-pair use. No data/preprocessing change is hidden in the new operator.

Native source: Weaver 0.4.17 ParticleTransformer.py SHA256 `246be11c969fabf87a94fa2f68522da82a7f002069b370f4e4d7e3030fab1ce2`, verified locally. Inspect [reference assembly](model.py), [EV/native wrapper](../part_ev_fullscale/model.py), [State implementation](../part_ev_message_study/model.py), [optimized cache/chunks](../part_ev_state_speed/model.py) and [layerwise head wrapper](../part_layerwise_screen/model.py). Their definitions, not similarly named compact models, govern retained components.

## 4. Allocation, shapes and physical processing

At late block l, let `u[N,B,128]` be the **native pre-attention LN output**. It already contains contextual information. Let m[B,N] indicate retained particles, n=sum(m)>=1. Public validation requires the four native shapes, maximum 128 and a bool or finite binary 0/1 mask; reject empty jets, malformed labels and nonbinary quality weights. Select invalid u to zero before late projections. Real production input/wrapped values must remain finite; poison tests apply at the isolated masked core, not through native input/pair BN.

Late packed conventional projection is biased `128->320`, ordered `[Q_0..5 (96), K_0..5 (96), V_0..7 (128)]`. Each value head remains 16 channels. New bias-free `128->32` projects rotating Q/K, ordered `[Q6(8),Q7(8),K6(8),K7(8)]`. Each rotating head owns an independent scalar strength raw parameter; the packed weight is one registered tensor. Every late block has independent parameters.

| Tensor | Logical shape |
| --- | --- |
| Conventional Q/K/V and probability | `[B,6,N,16]`, `[B,6,N,N]` |
| Rotating raw Q/K | `[B,2,N,8]` each |
| Rotating values/result | `[B,2,N,16]` |
| Combined centered factor F / normalized U | `[B,2,N,16]` |
| Gram/system/solve RHS | `[B,2,16,16]` |
| Concatenated ordinary/extra paths | `[N,B,128]` each |
| Native class token / logits | `[1,B,128]` / `[B,10]` |

Blocks 0–3 keep eight native softmax heads, ordinary EV and rank 32 State-EV. Blocks 4–7 keep six conventional distributions with native scaling 1/sqrt16, native physical biases 0–5 and native attention-dropout. Those same dropped distributions weight ordinary values, pair-stem EV and contextual messages. Their rank 32 receiver/sender/edge feature computation still reads full 128-channel contextual states and the shared 64-channel stem; only its final head output tensor becomes `[6,16,32]`. EV output is `[6,16,64]`. Keep native query chunks 64, shared per-forward normalized pair cache and graph-connected pair gradients.

For completeness, the retained six-head message equations use native non-affine LN with eps1e-5, learned bias-free maps and exact GELU. With `z_ij` the masked learned 64-channel stem, `h_i=LN128_nonaffine(u_i)`, `p_i=W_receiver*h_i`, `s_j=W_sender*h_j`, define

$$
r_{ij}=m_i m_j\,\operatorname{GELU}\{\operatorname{LN}_{32}^{nonaffine}
[W_{edge}\operatorname{LN}_{64}^{nonaffine}(z_{ij})+p_i+s_j+p_i\odot s_j]\},
$$
$$
v_{hi}=\sum_jD_{hij}V_{hj},\qquad
v^{EV}_{hi}=E_h\sum_jD_{hij}z_{ij},\qquad
v^{state}_{hi}=T_h\sum_jD_{hij}r_{ij}.
$$

Here D is the **same post-dropout conventional distribution** for all three routes; E_h is 16x64, T_h is 16x32. Mask via `where`, not arithmetic multiplication of poisoned values. Retain native dtype/cast points for these formulas; the new FP32 core policy does not convert native State products/GEMMs to a different precision. Geometry uses native `[log kt,log z,log DeltaR_yphi,log m_pair²]` order, rapidity/wrapped phi/floors and no-grad input computation.

Late final physical heads become `Conv1d(64,6)+BN6+GELU`; early heads stay width 8. Shared stem/physical features/packing are unchanged. Concatenate learned pair outputs as eight ordered heads of widths `[8,8,8,8,6,6,6,6]`, followed by stem 64: **120 channels**,56 bias+64 stem. Native PairEmbed scatter uses out_dim 120. A new layerwise binder splits those exact offsets, binds early 8/late 6 distributions and the same masked stem, and returns the first 8 channels for the unchanged native Transformer forward's expected dummy/global mask. Late attention uses its own bound 6-head bias, never the dummy mask. No unused two-head biases/projections survive in late modules.

An ordinary symmetric physical bias vanishes in `B-B.T`. Therefore **no direct pair bias or relation-dependent skew term** enters rotating heads. Their geometry is contextual/indirect, supplied by previous interactions. Adding arbitrary pair-conditioned skew scores would usually destroy rank 16 structure and would be another design requiring fresh counts, cost and controls.

## 5. Exact mean-preserving, rank-safe Cayley computation

All formulas in this section operate independently per jet and rotating head. Use column-oriented constituent matrices `[N,r]`, r=8, s=2r=16, and no cross-jet reduction. For finite projected q0,k0, compute valid-only bounded centered factors:

$$
\bar q_i=m_i\left[\tanh(q^0_i)-\frac1n\sum_{j:m_j=1}\tanh(q^0_j)\right],\quad
\bar k_i=m_i\left[\tanh(k^0_i)-\frac1n\sum_{j:m_j=1}\tanh(k^0_j)\right],\quad
F=\frac{[\bar q,\bar k]}{\sqrt n}.
$$

Mask before tanh/reductions and after centering. Sequence scaling uses the **valid count**, not padded N, maximum 128 or a batch count. Build a smooth spectral upper normalization without EVD/QR:

$$
G_0=F^TF,\quad H_0=G_0G_0,\quad
b=(\sum_{ab}(H_0)_{ab}^2+10^{-8})^{1/8},\quad U=F/b,
\quad \alpha=1.5\,\operatorname{sigmoid}(\theta).
$$

This is a regularized Schatten8 normalization: in exact arithmetic `sum(H0²)=sum(sigma(F)^8)`, so ||U||2<=1, including dependent/zero factors. b>=.1. Tanh/count scaling keeps Gram arithmetic bounded even for large finite projected scores. Do not replace b by a detached estimate, a max singular value, an iterative orthogonal basis or a Frobenius normalization with different scale.

Define fixed J and the skew generator:

$$
J=\begin{pmatrix}0&I_8\\-I_8&0\end{pmatrix},\qquad
S=\alpha UJU^T,\qquad
C=(I-S/2)^{-1}(I+S/2).
$$

S.T=-S, rank(S)<=min(16,n-1), ||S||2<=alpha<1.5 and S*1_valid=0. The real dense Cayley inverse exists without full-rank U. At most 16 constituent directions rotate; the orthogonal complement is the identity. The finite Cayley family excludes matrices with a `-1` eigenvalue, and the bounded generator restricts it further.

**Production computes the action without dense NxN S/C**. Mask V to zero on invalid rows, recompute `G=U.T@U` from normalized U, form `M=I16-(alpha/2)*J@G`, and compute

$$
R=J U^T V,\quad Z=\operatorname{solve}(M,R),\qquad Y=V+\alpha UZ.
$$

Use `torch.linalg.solve`, one batched16x16 system per jet/head with 16 RHS channels; no inverse, QR, pseudoinverse, ridge, truncated inverse series, rank threshold or adaptive fallback. Implement multiplication by J as a signed row permutation, not a learned matrix. This Woodbury identity remains valid for singular G, zero factors, Q=K and n<16. Since ||J G||2<=1, sigma_min(M)>=1-alpha/2>.25 and sigma_max(M)<=1+alpha/2<1.75: condition2(M)<7 in exact arithmetic. The dense `I-S/2` has minimum singular value>=1. These bounds are properties of the actual forward parameterization, not an assumed training outcome.

On the valid subspace C is orthogonal and fixes the constant mode. On padded positions the extension is **identity with zero cross blocks**, because every U row there is zero. Apply it to masked V and mask returned Y again; padding cannot enter valid mixing or become a new value route. For n=1 centered factors vanish; for n=2 the centered space has dimension1 and its skew generator is zero. Thus these heads are identity value transport for n<=2 in exact arithmetic, with legitimately zero generator gradients. No special solver/normalization branch is introduced. Equal constituents can also give zero factors; duplicates remain distinct, and no splitting/clone invariance is claimed.

For the computed V, before output casts/projections/dropout, `Y.T@Y=V.T@V`, singular values/rank and Frobenius norm are preserved. Because C fixes the mean, the channel Gram and total energy of **centered** V are also preserved. Individual pairwise particle distances may change. V itself is a learned projection, and C depends on the states: neither useful classification information nor the full input-output Jacobian is guaranteed preserved. No theorem is extended through output projection, normalization, residual addition, other heads or FFNs.

## 6. Integration, initialization and complete gradients

Form ordinary head values `[A_drop@V_0..5, Y_6,Y_7]` in native physical-head order. Cast Y to the ordinary value-result dtype before concatenation (FP16 under training AMP, FP32 at evaluation, FP64 in double tests). Project that128-channel concatenation through the **native output weight and bias once**. Separately concatenate six EV+State head messages with 32 exact zero channels, apply the same native output weight **without bias**, mask invalid query extra messages and add to the ordinary projected result at the native arithmetic point. Preserve the original two-output-projection evaluation; do not quietly fuse it into a differently rounded projection of a sum.

Retain native `Block.forward` unchanged: its actual `c_attn` transpose/scale, post-attention LN128, output dropout.1 and in-place residual cast; then native pre-FFN LN128, biased128->512, GELU, activation dropout.1, post-FFN LN512, biased512->128, output dropout.1, `w_resid*residual` and in-place addition. Both class blocks and final classifier stay exact native modules. No post-C head norm, extra gate, new FFN or orthogonal channel constraint is added.

Conventional attention dropout.1 executes once on `[B,6,N,N]` in modified blocks, shared by all its value routes; early native 8-head dropout stays unchanged. Rotating transport has **no entry/probability dropout**, because multiplying C entries by a Bernoulli mask destroys orthogonality. Native common output dropout remains, so returned full-block states are not norm preserving during training. This absence of a nonexistent orthogonal probability-dropout operation is an explicit architectural change, not a hidden global dropout reduction. No per-head independent views or repeated stochastic inference.

Initialize by constructing fresh seed 101 full LW first in an isolated CPU RNG scope. Copy early/native retained tensors exactly. Late packed Q/K/V keeps selected native rows/biases; rotating Q/K takes the **first 8 weight rows** of original head 6/head 7 Q and K, without their biases. Native Q and K draws are independent; do not copy Q to K or zero both. Initialize rotating V weights **and biases** at .5 times their corresponding native rows, while conventional V rows remain exact. This moderates initial amplitude because rotation preserves V energy where softmax may average it. It is a declared initialization change; no data-based calibration or later gain adjustment. Initialize theta[2] to `-log(2)`, giving alpha=.5. Keep native output weight/bias, EV rows0–5 and State output rows0–5, with their original initialization; native State output starts zero. Late physical heads copy channels0–5, including BN affine/running buffers/counter. No donor weights, zero residual gate, hidden native rotating-head computation or new random draw.

CE differentiates through the complete program: V, Y's identity/correction, theta/alpha, solve M/R, both uses of U in the action, G, factor normalization, centering, tanh and Q/K projections. For `Z=solve(M,R)`, the differential is `dZ=solve(M,dR-dM@Z)`, with dM including dG and d_alpha. It is not a frozen-operator derivative. No LU factor, normalizer, solve or factor is detached. Solver pivots are transient algorithmic metadata, not persistent learned/discrete run state. At zero generators some derivatives legitimately vanish; active nonzero fixtures must test all meaningful routes elsewhere. Raw factor scaling/common Q/K directions can be redundant; no identifiability or physically interpretable heads are promised.

## 7. Precision, numerical health and recomputation

| Operation | Training execution |
| --- | --- |
| All learned projections, including new Q/K and native output/FFNs | Native FP16 autocast, FP32 master parameters |
| New tanh/valid means/count scale, G0/H0/b/U, alpha, G/M/R/solve/Y | Autocast off, FP32; preserve FP64 for mathematical references |
| Conventional physics/EV/State and first four blocks | Actual source-verified native precision paths unchanged |
| Rotating returned value | Cast once after FP32 Y to native attention value dtype |
| Ranger/scaler | Complete reference FP32 states; GradScaler 65536, growth2/backoff.5/interval2000 |
| Validation/final inference | FP32 neural and core computation, no autocast |

New small matrix products are explicitly part of the sensitive solve/normalization core, not new FP32 learned projection GEMMs. Native TF32/cuDNN benchmarking stay off and CUDA FP16 reduced-precision reduction remains True. No BF16, projection FP32 rescue, gradient clipping, altered scaler, solver jitter or changed precision after failure. Nonfinite projections/solve/loss fail; bounded tanh cannot retroactively repair an overflowing learned GEMM. Exact mathematical orthogonality is not exact floating-point orthogonality, and the final FP16 cast loses exact isometry.

Checkpoint only the new **pure rotating core** from graph-connected projected Q/K/V, mask and theta through returned cast Y, non-reentrant, RNG preservation disabled because this core has no random operation. Do not checkpoint BN, trimmer, native attention binding or global pair-cache access. Keep existing State query-chunk checkpointing. Backward uses explicit normalized-pair/state arguments after forward cleanup, not a cleared cache. No optimizer update occurs between forward and recomputation. Publish bounded detached health once outside recomputation; no duplicate counters/BN updates or graph retention. Evaluation disables checkpointing.

Record factor/strength values, valid count, residuals, actual solve/operator dtypes, projection/normalization/solve/output norms and all named gradients. Dense operator probes also record condition, orthogonality, row/column sums, centered energy and signed/off-diagonal mass. Near-identity transport, saturated tanh/strength, redundant factors, small learned value directions or output cancellation are scientific degeneracies to report, not grounds for atom/head reseeding, LR changes or extra training. No conditioning/rank diagnostic silently changes the operator.

## 8. Parameter accounting and decisive controls

| Late-block change versus full LW | Parameter delta |
| --- | ---: |
| Original biased384x128 QKV -> biased320x128 plus bias-free32x128 | -4,160 |
| Ordinary EV8x16x64 ->6x16x64 | -2,048 |
| State output8x16x32 ->6x16x32; feature maps unchanged | -1,024 |
| Physical Conv/BN head 8->6 | -134 |
| Two strength scalars | +2 |
| Per late block / four blocks | **-7,364 / -29,456** |
| Full candidate / reference | **2,298,006 /2,327,462** |

Expected trainable tensor count is 293 versus285: one extra packed rotating-Q/K tensor and one theta tensor per late block; other tensor counts stay fixed despite sliced shapes. Assert actual total/trainable/deployed inventory, names/shapes/aliases and no unused native modules. There remain13 BN modules: particle input, four shared pair-prefix/input BNs and eight final bias BNs (four now width 6). Running buffers are mutable, not fixed constants.

**Primary mechanism control: fixed damped contrast transport.** Keep generator/projections/strength/initialization/heads unchanged and set gamma=.2, fixed, not learned. Let `P=1*1.T/n`, Vc=(I-P)V on the valid subspace. Replace CV by

$$
Y_\gamma=PV+\operatorname{cay}(S-\gamma I) V_c.
$$

The mean remains intact; only contrast is damped. With a=1+gamma/2, beta=(1-gamma/2)/a, evaluate without an NxN solve:

$$
M_\gamma=I-\frac{\alpha}{2a}JG,\quad
Z_\gamma=\operatorname{solve}(M_\gamma,J U^TV_c),\quad
Y_\gamma=PV+\beta V_c+\frac{\alpha}{a^2}UZ_\gamma.
$$

Each contrast-mode eigenvalue i*omega maps to `(1-gamma/2+i*omega/2)/(1+gamma/2-i*omega/2)`, magnitude<1. Damping changes phase/spectral response as well as norm; it does not isolate a universal orthogonality theorem. It also contracts contrast outside the rank-16 generator subspace that the primary leaves unchanged. At S=0 it attenuates contrast by 9/11, so initial output energy differs deliberately. **Do not rescale to conceal that difference:** compensating the zero-generator attenuation can amplify other modes and undermine the intended contraction comparison. This improves the assessment's initial-scale-matching suggestion. Report input/output norm statistics; do not data-calibrate gain. Padding remains an identity extension applied to masked zero values. This control adds no trainable parameters and uses comparable small systems plus extra mean operations.

**Separate signed control:** use `Y_signed=(I+S)V`, evaluated `V+alpha*U@(J@(U.T@V))`, same factor family/strength/value initialization. It preserves the mean but generally expands contrast: `(I+S).T@(I+S)=I-S²`; it is not orthogonal. It is a first-order signed residual-mixing comparison, not every possible signed attention model. Its phase/amplitude, lack of solve and lower cost differ. Both this Euler map and the fixed-gamma=.2 damped control are invertible on the active value space and preserve exact rank; the distinctive question is conservation of singular values/contrast energy, not rank preservation alone. A win over it alone cannot isolate norm preservation from spectral response. No discarded dummy solves count as a scientific compute match.

**Allocation control:** same six interaction heads and two value projections, but identity transport tests whether losing/reallocating interaction heads accounts for differences. Remove rotating Q/K weights and theta, and skip the unused factor/core program: 2,281,614 parameters/285 tensors, a reduction of4*(4096+2) from the primary. Other projections/EV/State/pair heads/norms/initialization remain the hybrid's. This is a cheaper, smaller control, not fake trainable capacity. Untouched full LW is the principal capacity-near reference. Neither fewer parameters nor low-rank asymptotics establishes matched runtime. Any additional width/compute-matched native FFN control needs a measured, separately frozen design and authorization.

All full controls/extra seeds require separate authorization. Initial production contains one candidate only; disposable mathematics/timing uses no production state. Compelling evidence requires matched completed exposure/selection, full rejection vectors and the orthogonal/damped/signed comparison; interesting spectrum plots alone are insufficient.

## 9. Independent mathematical and numerical verification

The oracle must not call production factor normalization, masking, solve-action, packing or attention helpers. Implement CPU FP64 valid-index extraction, explicit centered factors/normalization, dense S and dense `solve(I-S/2,I+S/2)`, then multiply by V. Compare the complete low-rank program and gradients, not only a precomputed frozen C. A separate Woodbury hand derivation checks multiplication side/sign/order. Use identical raw weights/inputs and native FP32 physical features promoted to FP64 for learned-model comparisons; recomputing geometry in FP64 at cancellation/floor boundaries is a different input. Test unchanged native geometry separately.

| Test | Required coverage |
| --- | --- |
| Cayley sign/action | A centered two-dimensional plane inside n=3: with orthonormal q,k and S=omega*(q*k.T-k*q.T), Cq=c*q-s*k, Ck=s*q+c*k, where c=(1-omega²/4)/(1+omega²/4), s=omega/(1+omega²/4). Include independent nonuniform V. |
| Dense/low-rank values | n=1,2,3,7,17,65,97,128; masks/holes, rank 0/1/deficient factors, Q=K, duplicates, all-zero projections, nearly dependent columns; raw normalization and strengths included |
| Gradients | Dense versus low-rank autograd, central/directional differences through raw Q/K/V/weights/theta, centering/count scale/Gram normalization/solve; scalar objective with nonconstant channel weights, not only a norm invariant that has zero generator gradient |
| Structural properties | S.T=-S; active C.T*C=I; constant mode fixed; zero active/padded cross blocks; masked returned values zero on padding; mean, full/centered channel Gram and singular spectra preserved |
| Rank/contrast | Use well-separated singular values for numerical-rank assertions. Compare spectra/Gram for rank-deficient cases, not unstable equality of hard rank thresholds. Do not assert preservation of every particle-pair distance. |
| Permutations/padding | Independent jet permutations/masks on the isolated core; arbitrary padded poison selected away before arithmetic; full model native-wrap/trimmer limitations separately tested; no new batch dependence |
| Extreme domain | Saturated tanh/strength, large finite projections, near-zero normalizer/factors, zero values, maximum count; defined nonfinite/overflow rejection without score clipping or solver repair |
| Integration | Eight early/late physical head offsets, six-head ordinary/EV/State using identical dropped weights, zero removed messages, native output-bias once, preserved post-output head transpose/residual dtype and unchanged class/FFN path |
| Checkpoint/activity | Eager versus checkpoint full backward and exact final RNG/modes/BN counters, active Q/K/value/theta/solve routes, cleanup after exceptions and no backward access to cleared hooks |

For masked tests construct the active dense C and embed it as `diag(C_active,I_pad)` after permutation. The production action also masks V/Y, so feeding a padded identity basis through that masked API does not return the conceptual identity on padded coordinates; test the correct object. Native input/pair BN still uses original finite wrapped data and can couple jets during training. Do not claim whole-model arbitrary-padding independence.

FP64 value limits `rtol=1e-8,atol=1e-10`; gradients `1e-7,1e-9`; gradcheck eps 1e-6 with `1e-3,1e-5`, directional steps `[1e-4,1e-5,1e-6]`. FP32 versus FP64 and eager/checkpoint values `2e-5,2e-6`, gradients `2e-4,2e-5`. Independent raw witnesses additionally require relative solve backward error `||MZ-R||F/(||M||2*||Z||F+||R||F+1e-30)` <=1e-12 in FP64 and 2e-6 in FP32; condition2(M)<=7.001 in FP32 diagnostics. Active orthogonality `||C.T*C-I||F/sqrt(n)` <=1e-10/5e-5 for FP64/FP32; maximum absolute constant-mode error <=1e-10/5e-5. Relative full/centered Gram errors use `max(||V.T*V||F,1e-30)` denominator and limits 1e-10/1e-4; test zero V separately. Check post-FP16-cast relative value-norm error <=2e-3 separately from FP32 core orthogonality. All limits are prospective, not adjusted after failure.

Reproduce conventional six-head arithmetic from the pinned native `need_weights=True` MHA path: Q scaling in its GEMM dtype **before** QK, native additive-mask/canonical-padding semantics, native score/softmax dtype and one native dropout call, ordinary A-V and original EV/State cast points. Do not import the axial proposal's forced-FP32 softmax policy. Compare six heads against selected heads of an independent eight-head native reference with identical injected probability-dropout masks; ordinary full native dropout layouts differ when head count changes. Then test actual production RNG/recomputation separately. Native packed K-bias null slices and n<=2 generator null gradients are analytic exceptions; all meaningful routes must be nonzero somewhere in the bank.

Prospective profile `mixed_cayley_amp_v1`: full-model B=2, N in `[1,2,3,7,17,65,97,128]`, seeds `[2409,4291]`, counts `[N,max(1,N-1)]`. Raw ten-logit L2 error per jet against both FP32/FP64 must be <=`.002+.002*||reference||2`; CE uses scalar `atol=.002,rtol=.002`. Gradient bank `(N,seed)=(3,618),(7,1770),(128,4291)`, B=2, objective `sum(logits*arange(1,11)/10)`, unscaled scale1/dropout off/frozen BN. On tagged diagnostic clones only, set all eight State output tensors to Normal(0,.02), private CPU generator seed `seed+9000`, block order0–7. Require each named gradient tensor, packed conventional Q/K/V weight slice, rotating Q/K slice, retained EV/State output head and each theta scalar to satisfy `L2error<=.001+.01*||reference||2`; FP32/FP64 still obey elementwise limits. All16 forward/three gradient cases and every required unit are mandatory. No centered/rescaled logits, favorable fixture selection or dropping a failing near-zero gradient.

Use the exact synthetic public-tensor generator defined in section8 of the [sparse-code plan](COMPETITIVE_SPARSE_CODE_UPDATES_PLAN.md): private CPU FP64 eps `[B,N,4]`, specified pt/eta/phi/p4, processed17/PID/displacement/error fields, prefix/native wrap, final public FP32 cast. This reuses a fully specified input fixture, not sparse-code model code. Copy/freeze that generator specification and resulting hashes in this candidate's own authority, recording the referenced document hash. Learning: B=20,N=9, counts `7+b%3`, seed 719101, label `b%10`, trim disabled, actual CE/Ranger/native scaler/dropout/BN/checkpoints. Obtain16 successful updates within 64 attempts; require every intended parameter tensor active somewhere, finite evolving state and at least1% lower FP32 fixture CE using trained versus initial parameters with the **same final BN buffers**. Also require nonzero pre-output `CV-V` and generator VJPs on n>=3 nondegenerate fixtures. This tests learnability, not anticipated JetClass improvement.

Raw packets bind inputs/masks/weights/native-geometry identity, names/shapes/aliases, BN buffers, backend/dtype observations, raw logits/CE/all named unscaled gradients and factor/Gram/system/RHS/solution/value witnesses where needed. CPU summary and dispatch independently reconstruct case populations, numerical units, residuals/condition/orthogonality and meaningful active paths. A green GPU JSON or test of identity generators alone is insufficient.

## 10. Repository interfaces and realistic cost

Later create only an independent `part_ev_mixed_orthogonal/` package, submit/run CLIs, `sbatch` wrappers, tests and `checkpoints/part_ev_mixed_orthogonal/<new-id>/`. Current documentation creates none. Suggested modules have fixed responsibilities: torch-free `config/protocol`; `transport` for the pure core/controls; `attention/pairs/model` for projections/head slicing/native hooks; `oracle/fixtures/verification`; `precision/observations/health`; `runtime/engine/restart/retention`; `benchmark/evidence/continuation`; `submission/status/metrics`. Do not modify shared/native implementations or existing campaigns to install this candidate.

`build_model(seed=101,trim=True,checkpointed=True)` creates the one frozen candidate. Public four-tensor forward returns `[B,10]`. `CayleyCore(q0,k0,v,valid,theta)` takes `[B,2,N,8]`, `[B,2,N,8]`, `[B,2,N,16]`, `[B,N]`, `[2]` and returns masked/cast Y. `MixedAttention.forward` accepts native attention arguments and returns `(output,None)`; the native Block uses output only. Do not invent eight normalized probability maps to represent orthogonal heads. An explicit diagnostic API returns separate conventional weights and operator witnesses.

`HybridPairs` retains native PairEmbed geometry/triangular packing/scatter with its learned prefix/eight sliced heads, binds the early native and late mixed attention objects and clears all contexts on success/exceptions. Remove only the old owned trimmer hook and replace it with the new binder; keep other native/cache hooks. The attention-object reference list must not register duplicate parameters. Retain native Transformer/Block forwards and both class blocks. New core checkpoints accept graph-connected projections/masks/theta directly and never consult this binder during backward. Source fingerprints and an old native-only precision auditor are not substitutes for exercising the mixed path.

Reuse [fullscale streams](../part_ev_fullscale/data.py), [optimizer](../part_ev_fullscale/optimizer.py), [checkpoint primitives](../part_ev_fullscale/checkpoint.py), [metrics](../part_ev_fullscale/metrics.py) and [finite validation loading](../part_ev_screen/data.py). The inspected [scalar/vector submission](../part_ev_scalar_vector/submission.py), [runtime](../part_ev_scalar_vector/runtime.py), [restart](../part_ev_scalar_vector/restart.py) and [continuation planner](../part_ev_scalar_vector/continuation.py) supply operational patterns only. Their model names, RMS/fixed-buffer assumptions, precision checks and old write-count bounds cannot be copied blindly. Control `.mod.use_amp` through the actual runtime context: a nested native context can override an outer autocast.

Persist canonical parameter ordering/ID-name bijection and raw retained-initial-tensor mapping before constructing one unmodified Ranger group. Late packed projections, new rotating-Q/K weight, theta, retained output/EV/State and sliced pair-head parameters must have exact inventories; no old MHA is left registered. J/I are validated fixed buffers/configuration, distinct from 13 mutable BN modules. Preserve installed native dependencies and frozen actual versions; no JAX/TensorFlow/author code dependency is introduced.

At B=512,N=128, rotating core executes **4*512*2=4096** batched16x16 systems per full forward; backward and checkpoint replay add work. For one head, two factor Grams, `U.T@V` and `U@Z` cost about `4*N*16²` MACs, H0 costs16³, and LU/multiple-RHS solve about `16³/3+16²*16` MAC equivalents. Centering, tanh, powers, reductions, masks/casts and solver launch/synchronization are extra. This is approximately 1.125M core MACs/jet over all eight rotating-head applications, not a runtime estimate.

Relative to the counted771.195M-MAC full-LW forward at N=128, the candidate removes per late block `7168*N+256*N²+128*N*(N+1)/2` MACs from projections/EV/State weighting and two physical bias channels, then adds the core: approximately **747.65M counted MACs/jet**. Native output projections/FFNs remain fully counted. FP32 small systems can be slower than removed efficient FP16 GEMMs despite this arithmetic reduction. No speedup is promised; unsupported profiler operations must be reported.

| Object at 512x128 | Algebraic size, not peak |
| --- | ---: |
| FP32 parameters / params+moments+slow / plus gradients |8.77 /35.06 /43.83 MiB |
| Rotating raw Q/K together or V, FP16 |4 MiB each per modified block |
| One F/U/value/core-result array, FP32 `[512,2,128,16]` |8 MiB; several coexist |
| One Gram/system/RHS `[512,2,16,16]`, FP32 |1 MiB, plus LU/adjoint/workspace |
| Four rotating-core checkpoint projection inputs |Approximately32 MiB |
| Shared dense stem FP16 / normalized stem FP32 |1 /2 GiB, graph-connected |
| All56 physical-bias channels FP16 |896 MiB |
| Late six-head dense scores FP16 /FP32 |96 /192 MiB |
| Rank32 State query64 tile FP32 |512 MiB plus intermediates |

Include pair BN/activation graphs, eight attention graphs, State recomputation, FP32 factor/value/adjoint storage, solver workspace, allocator retention and host workers in actual peaks. No Gram/solve detach, sequence/head/rank/batch reduction or extra inference iterations to obtain admission. Low-rank asymptotics and smaller parameters do not establish GH200 practicality.

## 11. Complete continuation and transactional validation

Each restart binds science/recipe/precision/tolerances, task, source/environment/data, initial weights, admitted allocation plan and run. Include every parameter/buffer (including theta and sliced BN statistics), modes, native trimmer enabled flag/Python counter, exact optimizer parameter order, RAdam per-parameter steps/moments/groups/ten-entry group cache, all Lookahead slow weights/counter, complete GradScaler, Python/NumPy/CPU/CUDA RNG, both private loader generators and exact stream seeds/file/shard/cursors, attempted/successful/skipped counts, consumed batches, pending/committed validation, first-tie selection/checkpoint hashes and bounded typed last-health. J/I/constants are constructor-validated; BN means/variances/counters are restored mutable values. No stale factor/Gram/LU/pair cache or graph is a continuation state.

Preserve native RAdam `degenerated_to_sgd=True` early arithmetic and full cache triples, not a new warmup. At committed boundaries `attempts=successes+skips=train_batches`, Lookahead counter=successes mod6, validation consumption=2500*committed_checks with a separately marked pending transaction. All13 BN counters advance once per training attempt, including AMP skips, never for replay/validation/recomputation. Last stored LR is `learning_rate(max(attempts-1,0))`; before the next attempt set `learning_rate(attempts)`. Test skips/resumes across 699999/700000,979999/980000 and final attempt.

On genuine GradScaler overflow, parameters, moments/cache and Lookahead slow/counter stay exactly pre-attempt; BN/input/trimmer/RNG advance once and scaler backoff follows native behavior. Witness BN immediately after forward and require backward/recomputation not to advance it. Inject a tagged disposable gradient overflow before `unscale_`; verify actual optimizer calls/state, not a fake skip or scale change alone. No compensating production attempts.

Immediate serialization/restoration is exact for keys/types/dtypes/shapes/values, private/global RNG, modes and all discrete state. Later uninterrupted/restored/repeated-restored float trajectories use elementwise `abs(error)<=min(1e-4,1e-5+1e-4*abs(reference))` for model/moments/slow/BN and loss `min(2e-4,1e-4+1e-5*abs(reference))`. Inputs, cursor/RNG, skip/scaler sequence, LR, BN integer counts and selection/check bookkeeping remain exact. Fresh-from-seed repeatability is separately recorded, not inferred from restored continuation.

Health policy `mixed_cayley_health_v1` is narrowly typed. Retain raw projected Q/K/V, theta, U/M/R/Z and **pre-cast FP32 Y** for the first two jets in each modified block, plus all-jet finite/error flags and complete named gradient-health coverage. Each trajectory independently satisfies residual/conditioning/norm limits. Exact restoration includes every health byte; model/optimizer/BN trajectory limits above remain unchanged. Intermediate activations do not inherit parameter tolerances: a small parameter change can cross an FP16 projection rounding boundary.

For later paired sampled jets, compare each projected Q/K/V tensor with `L2error<=.002+.002*||reference||F`, alpha against the stored-theta sigmoid and its parameter bound, and require identical valid masks/sample identities. Independently reconstruct **every** U/M/R/Z/Y observation from that trajectory's raw projections/theta with the frozen FP32-versus-FP64 limits; do not merely trust recomputed green health scalars. For paired pre-cast outputs require

$$
\|Y_a-Y_b\|_F\le\|V_a-V_b\|_F+
\|S_a-S_b\|_2\|V_b\|_F+
10^{-4}(1+\|V_a\|_F+\|V_b\|_F).
$$

The Cayley resolvent identity gives the first two terms because `||(I-S/2)^(-1)||2<=1` for real skew S; the last term is a predeclared FP32 arithmetic allowance. Summary/dispatch reconstruct the sampled dense skew matrices in CPU FP64 from recorded U/alpha to verify this bound. This tests justified operator sensitivity rather than imposing an unrelated exact match on derived health. It is not a license to omit arrays, alter limits or bypass a failed parameter/optimizer trajectory. Booleans/data counters remain exact. Sign/numerical-rank summaries belong only to dense-probe reporting, reconstructed with recorded tolerances; they are not canonical run counters or stateful branches. Rank assertions use well-separated fixtures. Publish bounded detached observations once outside checkpoint recomputation, without retaining autograd graphs.

Continuation fixture: start from populated 16-success learning state, compare another 12 successes within 64 attempts, split after three, diagnostic validation after four, crossing Lookahead totals18/24. Compare uninterrupted, disk-restored and restored-again paths, then repeat with a true overflow immediately after restore. Full 2500-batch validation transactions/crashes use small deterministic mocked batch sources with real state/selection logic; a short probe cannot forge a production check.

Actual GH200 ROOT probe later uses batch 512/two workers/native trimming: three successful updates within 64 attempts, a tagged diagnostic pending-validation save, one real FP32 validation batch, then three more successes within 64 attempts. Restore/replay the **actual** saved consumed counts including skips and repeat the exact validation/train tail twice. Verify next-batch fingerprints/private generators and populated full states under the declared bounds. A loader-only probe consumes three batches of each split, restores after two and checks the exact third batch/generator. Probe validation has its own counter/authority and cannot pass S4 below.

Recreate epoch-zero train/validation loaders with original worker/rank/file/private seeds and fetch policy; replay consumed batches without model forward/backward or optimizer work. Compare next-batch hashes and `loader.generator.get_state()`, distinguishing consumed from prefetched events, then restore saved model-process RNG/modes/trimmer. Fresh runs construct model seed 101, loaders/iterators in train-then-validation order, then native `seed_everything(101)` before the initial save; private split-derived loader generators are not reseeded. Freeze/test this ordering and keep continuous iterators across checks.

At each scheduled check: durable full `validation_pending` pre-check generation; next 2500 FP32 validation batches; durable metric/check and strictly improving selected weights; atomic post-check pointer binding cursors/RNG/modes/selection; only then owned unreferenced cleanup. A crash before pointer commit retries from pending state and retains no uncommitted metric. First exact ties keep the earlier selection.

Save initially, every 1000 attempts, before/after validation, controlled allocation stops and final completion. Retain two committed generations plus one temporary and selections referenced by either/final deployment/one weights temporary. Fsync payloads and parent directories before pointer commit. Corrupt latest fails by default; reviewed previous-generation rollback records lost/recomputed tail. Unexpected failures halt automatic continuation for reconciliation. Recovery is never selected-weight fine-tuning, a new budget, reset optimizer/LR or best-restart selection.

## 12. Milestones, source authority and automatic production

| Milestone | Definition | What it blocks |
| --- | --- | --- |
| S1: benchmark queue-ready software | Implemented candidate/pipeline; applicable local math/gradient/learning/checkpoint/transaction/source-closure/submission tests pass, remote-only substantive gates encoded and pending | Declaring software ready to queue its benchmark; no prior GH200 run required |
| S2: remote submission preflight | Actual environment/source/storage/account/partition/QoS and feasibility of initial requests verified | Initial pipeline submission, without claiming measured production feasibility |
| S3: production admission | Actual queued preparation/GH200 correctness/numerics/memory/restart/runtime gates pass; summary and prequeued dispatcher independently reconstruct raw evidence | Automatic production submission |
| S4: training completion/evaluation eligibility | Actual 1M attempts/50 committed checks, coherent full continuation and selected checkpoint authenticated | Final evaluation |
| S5: evaluation completion/reporting | Actual complete required population, matching chunks/checkpoint and global metrics authenticated | Completed final reporting; status/diagnostic reports remain allowed |

Later authorized execution initially queues **prepare -> benchmark -> summary/admission -> dispatch**, dependencies `afterok`, `afterany`, `afterok` respectively. Dispatch is part of the initial submission. Its reviewed authority binds one task/seed, `auto_production=true`, `allow_segmented=true`, maximum 8 planned continuations and reviewed resource ceilings. This plan itself grants no execution authority. Missing/failed preparation/benchmark evidence blocks production; dependency-stalled jobs are reported honestly.

Summary and the already-queued dispatcher independently authenticate raw math/gradient/numerical packets, complete case/unit populations, actual memory/I/O/timing/restart evidence, science/source/data/environment and owned Slurm accounting. Verify owner/account/partition/QoS, actual GPU type/count/resources, commands/executable/arguments, frozen source/work/output/log paths, dependencies/job IDs and exit status. Accept canonical Slurm `%x/%j` logs or exact expansion precisely. CPU preparation has no GPU; benchmark has exactly one actual GH200. Editable summary booleans or Slurm COMPLETED alone do not authorize production. Hashes establish owned identity/integrity, not security against an owner rewriting every proof.

After S3 seal one production authority and automatically submit exactly one chain: **fresh candidate train or bounded serial segments -> full-completion gate -> finite full-validation evaluation -> report**. No second manual dispatch command, automatic full reference/control or benchmark warm-start. Evaluation independently repeats S4 before selected-weight loading; report repeats S5. Production starts fresh101/zero cursors/trimmer/empty optimizer, discarding disposable learning origins.

Freeze an allowlisted independent snapshot with every transitive local/dynamic import, wrapper/controller/script and installed native source/version fingerprint. Record actual Python/PyTorch/Weaver/CUDA/cuDNN/NumPy/uproot/awkward/backend identities. Reject dirty relevant executable source, symlinks/path escape, omitted dependencies and imports from live checkout; test closure with that checkout removed from import paths. Preserve existing campaigns and their frozen definitions.

Durably write an exact request/dependency/run/source submission intent **before every sbatch**. Strict acknowledgement parsing; timeout/empty/malformed/ambiguous reply means unknown, never absent. Reconcile exact owned accounting/command identity before retry. Kernel locks prevent concurrent dispatch; complete chains are idempotent, partial chains permit only a verified missing tail after reviewed reconciliation, never a second training root. No automatic cancellation/unbounded retry; test failure after acknowledged train but before completion/evaluation submission.

GPU workers retain actual allocated `CUDA_VISIBLE_DEVICES`, reject/sanitize inherited rank/NCCL/allocator overrides, verify one visible GH200/interpreter and frozen thread/backend policy. CPU controllers hide CUDA. Wrappers forward TERM/USR1, wait for children and propagate real exit status. Read-only plan/status distinguishes planned/submitted/observed/committed/admitted/complete.

## 13. Required GH200 measurements and bounded allocation planning

Use the existing Tigris aarch64 interpreter `/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python`, source repository `/home/ryreu/atlas/Fresh_check`, one GH200/12 CPUs/128 GiB host, two workers/four threads, subject to actual S2 checks. No installation/SPORC port. Initial requests: prepare 120 min/4 CPUs/16 GiB; benchmark 330 min/GPU resources; summary 15 min/4 CPUs/16 GiB; dispatch 30 min/2 CPUs/8 GiB. CPU phases hide CUDA. Later completion 30 min/2 CPUs/8 GiB and report 60 min/4 CPUs/32 GiB must be feasible. Benchmark child limit18000 seconds plus safe-shutdown reserve>=900 seconds; unfinished evidence fails admission.

Required disposable candidate and untouched full-LW probes run separately with matched authentic input fingerprints:

- 20 settling plus 4200 measured complete training attempts, windows `[1000,1000,1000,1000,200]`, including fetch/transfer/forward/CE/backward/solver/State/core recomputation/scaler/Ranger/synchronization/normal health. Settling is not LR warmup. Record success/skip/LR/scaler/Lookahead histories.
- Capacity: frozen synthetic generator, B=512,N=128/all n=128, seed 128512101, labels `b%10`,10 settling+40 measured full optimizer attempts; disable trimming only in this probe. Never relabel wrapped padding as real particles. Authentic-stream timing remains mandatory; small/mixed-count/degenerate numerical probes are separate.
- FP32 continuous validation 128000 authentic events; finite evaluation one authentic100k validation file at batch 256, batch 512 inference capacity and synchronized batch-one latency. No test files/inventory.
- Three populated full-state/selected writes and loads, worst copies/fsync/pointer/reclamation/authentication time; cold process entry through imports/CUDA/loaders/first batch, increasing-prefix replay rates and conservative largest replay projection; prediction write/readback and full 5M global metrics in an isolated CPU process.
- Paired10+40 audited/unaudited complete-step arms from matching state/RNG/inputs: compare losses/all gradients under frozen limits and exact RNG/BN progress, actual functional/core/native/State paths; measure instrumentation overhead/peaks. Main 4200 arms use normal bounded health, not every-step full tensor tracing.

Require full forward/backward/recompute/optimizer/inference CUDA peak allocated/reserved, `allocated<=reserved`, both<90% actual total; process-tree/cgroup transient host peak<90% allocation, no OOM events/missing coverage. Settled live allocation after graph/gradient release may grow at most 64 MiB across four repeated observations. Post-step samples cannot exclude transient peaks. Record unsupported profiler operators and small-solve synchronization overhead; no speed inference from MACs.

Preparation verifies native YAML bytes/no generated auto-YAML override, only train/validation membership/header counts and 4096 train+4096 validation input/physical-arithmetic finite checks. This is quality/domain verification, not tuning or production exposure.

Let tau_a=max(slowest complete real-data window per attempt, max-length stress per attempt+measured fetch), tau_v=128k validation time, tau_r=worst restart write, tau_w=worst selected write, tau_c=cold entry, A=repeated admission audit, m=planned continuations. Conservative projection:

$$
T=1.30[10^6\tau_a+(500+10m)\tau_v+(1120+10m)\tau_r+
(51+m)\tau_w+(m+1)(\tau_c+A)+\sum_{j=1}^{m}T_{replay,j}].
$$

The write bounds cover1000 periodic,100 scheduled pre/post validation, initial/final/segment entry/stop and one interrupted-check retry per continuation. Simulate maximum call counts. For k segments use attempted boundaries `ceil(i*1e6/k)`; checks/periodic writes use global floor differences, never segment-local resets. Replay from a_start costs `a_start*tau_replay_train+2500*floor(a_start/20000)*tau_replay_val`, using slowest measured replay windows; bound/check actual startup. Do not claim a full million-batch replay was measured from a short rate probe.

Prefer one allocation; otherwise smallest feasible frozen chain<=9 segments/8 continuations. Per-segment conservative writes: periodic boundaries+twice its checks+two potential pending retry writes if noninitial+six entry/stop/publication writes. Each request includes 1.30 margin plus max(900 seconds,worst safe commit/shutdown). Both the **sum of requested allocations** and each request must fit reviewed total/live account/partition/QoS/walltime ceilings and `sbatch --test-only`. If none fits, fail admission; no 480h clamp, shorter science, smaller heads/batch or detached solve.

Dispatch queues the whole bounded train/completion/evaluation/report chain once. Successors may use `afterany` only because a controlled checkpoint stop exits75; authenticate that declared stop plus valid restart, or no-op after complete training. Unexpected failures/unknown allocations fail closed. Resume pending validation before more training. Evaluation requests include slower streaming/finite per-event work,50 chunk writes/readbacks, selected load, cold entry/full global metrics/audit,1.30 margin and shutdown reserve; any file-chunk continuation is finite/frozen, never timeout-as-completion. Require AMP skips<5% over admission timing and production checkpoint windows, without compensating attempts.

## 14. Storage, stage gates and completed reporting

For P=2,298,006 bound a populated inference payload by `W=8P+2 MiB`=19.53 MiB and full restart by `R=24P+16 MiB`=68.60 MiB; measure actual complete model/BN/Ranger/scaler/RNG/loader/health serialization. Reserve `4W+3R+5M*48+256 MiB logs+64 MiB reports+8 GiB proofs+256 MiB source+4 GiB free reserve`, approximately **13.06 GiB**. Predictions are ten FP32 logits+int64 label=48 bytes/event in 50 file-sized validation chunks with authenticated file/range/checkpoint sidecars; include temporaries and metric workspaces in actual headroom.

Within 8 GiB proof budget allow at most 96 full-state packets64 MiB each, three gradient packets48 MiB,16 forward packets256 KiB, one128-MiB probe checkpoint and 256 MiB other math/transcripts. Shared input/weight objects are referenced by authenticated hashes; small/sample operator witnesses live in mathematical/full-state allowances, not dense128-operator dumps per training attempt. Every declared trajectory comparison maps to raw states, not endpoint hashes alone. If required proof/populated payload exceeds a cap, revise prospectively and re-admit; never delete necessary proof to pass. Retain required admission proof after dispatch. Reuse shared data in place, no ROOT/hidden-state caches; reclaim only owned unreferenced paths and preserve old campaigns. Check quota/free reserve before large writes.

| Requirement | When checked / blocked action |
| --- | --- |
| Exact science/input/source/model counts, meaningful new/retained routes | S1 local → software readiness; S2/S3 actual identity/queued proofs → initial submission/production |
| Independent dense/low-rank values, complete gradients, masks/permutations, precision/learning | S1 applicable local and S3 actual preparation/GH200 → readiness/production; all cases/units/limits required |
| Exact restore, bounded repeated continuation/overflow, actual ROOT/private streams,13 mutable BN modules | S1 applicable local and S3 actual GPU → readiness/production |
| Validation/selection transactions, bounded retention, source closure, initial dispatch and duplicate/unknown submission software | S1 and authenticated S3 → readiness/production |
| Completion/evaluation gate **software**, rejecting incomplete/forged runs/chunks | S1 and authenticated S3 → readiness/production |
| Actual environment/storage/account/partition/QoS and feasible initial requests | S2 → initial submission, without a production-feasibility claim |
| Actual owned queued benchmark/raw math/numerics/restart evidence; full 512x128 transient memory and measured entire request plan | S3 → automatic production; missing/failed admission blocks it |
| Actual 1M attempts,50 scheduled committed checks/125k validation batches, coherent continuation and selected weights | S4 after production → evaluation |
| Actual complete balanced 5M/file ranges/chunks/checkpoint/source and global metrics | S5 after evaluation → completed reporting |

Every row is mandatory at its indicated stage. Actual S4/S5 completion is not a condition for starting production; testing that their software rejects incomplete/forged records is. Split implementation acceptance records by these timings rather than saying every row blocks production.

Fault injection covers before/after payload/parent fsync, pointer/selection publication/reclamation, interrupted validation, final attempt before completion, evaluation chunk writes, corrupt latest/selected state, missing theta/BN/cache/slow/scaler/RNG/modes/private cursors, altered LR/next-batch hashes, false skip handling, duplicate recomputation health, disk/permission failures and foreign/symlink paths. Forge case coverage, arrays, thresholds, source/environment, resource/peak scope and green summaries, re-sealing outer hashes where possible: independent reconstruction must reject substantive errors. Cover omitted initial dispatch, duplicate locks, partial tails and ambiguous acknowledgements at every submission boundary. Do not weaken gates because a new operator is harder to audit.

After S4, evaluate all balanced 5M validation events in FP32 with one selected checkpoint. Authenticate all 50 matching file/range prediction chunks and complete label counts before S5. Report native accuracy/confusion, explicit macro OVR/OVO AUC, and signal-minus-QCD-logit rejection using `ceil(eff*n_signal)` threshold and inclusive ties: R50 Hbb/Hcc/Hgg/H4q/Zqq/Wqq/Tbqq, R99 Hqql, R99.5 Tbl. Report achieved efficiencies, accepted QCD counts and uncertainty, including whether threshold uncertainty is included. No shard-average ROC, retrospective operating point or combined winner score. Zero survivors are finite-sample censoring, not a precisely measured infinite rejection.

Full validation overlaps checkpoint selection. Independent 20M test remains sealed; later evaluation needs a separately frozen authorization/protocol and disclosure of historical test use. A compatible completed GH200 full-LW reference requires source/data/loader/BN/precision/optimizer/exposure/selection/evaluation audit before a matched claim. The recovered historical reference has missing main Hqql/Tbl points; preserve that absence and do not silently rerun evaluation. No new full reference/control is automatic. Single-seed improvements do not establish reproducibility or identify orthogonality as the cause.

## 15. Implementation sequence and acceptance

1. Freeze exact allocation, factor/normalization/Cayley/control equations, native source/input identities, precision/init, parameter/buffer ordering and independent dense/gradient references.
2. Implement pure masked centered transport and dense parity, rank-deficient/small/zero/extreme tests, solve conditioning and meaningful Q/K/theta gradients. No identity-only proof.
3. Integrate sliced late heads/physical binder, six-head native arithmetic/EV/State, original projection/head-scale/residual casts and class/FFN paths. Assert 2,298,006 parameters/293 tensors/13 mutable BNs and retained initialization.
4. Add core checkpoint/precision/health observations, complete AMP/learning probes, actual Ranger serialization/overflow/continuation, continuous-stream and validation transactions, bounded storage and completion/report rejection tests.
5. Build independent frozen source/authority/evidence/submission/status/wrappers. Test source closure, raw-proof forgery and every duplicate/partial/unknown submission boundary.
6. Declare S1 only when applicable local tests pass, with actual aarch64/Slurm/storage and ROOT/GH200 correctness/restart/memory/runtime gates explicitly pending. S1 does not require a previously executed GH200 benchmark.
7. Under later execution authorization perform S2 and submit the initial four-job chain. S3 evidence is independently reconstructed by summary and the already-queued dispatcher; it automatically submits one admitted measured production chain. Actual S4 gates evaluation; actual S5 gates completed reporting.

Engineering confidence is moderate pending real small-solve/backward/peak/runtime evidence. Performance confidence is lower: contrast may be redundant or unhelpful, bounded low-rank rotation may remain near identity, and lost interaction heads/value scaling can dominate differences. Report completed scientific underperformance separately from numerical/admission/continuation failures. No numerical gain or recipe exception is claimed. This deliverable is the Markdown plan only, not implemented or GH200-admitted software.
