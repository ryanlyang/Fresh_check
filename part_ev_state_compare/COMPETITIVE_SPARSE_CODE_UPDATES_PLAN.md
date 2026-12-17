# Competitive sparse-code updates on full layerwise State-EV

The original 2026-12-16 specification used hard ReLUs and a scale-1 gradient probe. After the failed December 17 benchmark, the revised candidate is `competitive_sparse_code_state_ev_v2` with controller `part_ev_sparse_code_v2` and AMP profile `sparse_code_amp_v2`. This is a new scientific version of `SPARSE_CODE_STATE_EV_LAYERWISE_RANGER`, fresh seed 101. Sections 5 and 8 identify both changes. The [locked comparison contract](LOCKED_JETCLASS_COMPARISON_CONTRACT.md) still applies. Existing snapshots retain their old rules. A new snapshot requires fresh admission.

## 1. Decision, hypothesis and evidence

Retain the **full, noncompact, all-eight LW State-EV communication backbone**. Replace the FFN computation in **all eight particle blocks**, zero-based 0–7, by a two-update, nonnegative, width-512 code with one shared analysis/reconstruction dictionary and a separate synthesis map. Keep both native class-attention blocks and their ordinary FFNs. There is one jointly trained network and one ten-class CE objective.

The hypothesis is that contextual feature directions should revise their activations after accounting for the explanation already provided by other directions. Positively correlated atoms can suppress redundant explanations; negatively correlated atoms can facilitate one another. This is structured reconstruction feedback, not a claim that every interaction is inhibitory. It may help distinguish QCD jets carrying partial signal-like evidence, while the ordinary signed particle residual remains available. Accuracy and rejection-tail improvements are unproven and need not occur together.

The [complete handoff](ARCHITECTURE_RESEARCH_HANDOFF.md) supports retaining physical communication: ordinary EV has positive completed three-seed evidence under an older small-data AdamW/BF16 recipe. Historical full-schedule selection maxima were 86.0943% for ParT and 86.3151% for LW State-EV, but single-GPU/native-BN versus two-A100/SyncBN execution confounds that descriptive difference. Later extension prefixes are small/mixed, often at different cutoffs; missing final results remain unknown. In particular, experts' preliminary approximately +0.0188 pp through check 30 neither establishes nor disproves useful FFN changes; that experiment also added capacity and a balancing objective. Operational completion and admission failures are separate from scientific performance.

The [recent-run metadata note](RECENT_RUNS_AND_STORAGE_AUDIT_20261216.md) contains later supplied operational snapshots, explicitly pending results collection, and no authenticated completed comparison. No collector or cluster query was run, and no campaign checkpoint, prediction payload or test event was opened here.

Material decisions beyond the [research assessment](NEW_TRANSFORMER_DIRECTIONS_RESEARCH_20261216.md):

| Frozen decision | Reason |
| --- | --- |
| Exactly two zero-start updates, K=512, all eight particle FFNs | The second update introduces the mechanism; further iterations add cost without supporting evidence. K matches the native hidden width and is fourfold overcomplete relative to d=128. |
| Preserve native pre-FFN LN128, activation dropout, post-FFN LN512, synthesis bias, output dropout and learned residual scaling | The actual native FFN contains more than two linears/GELU. Keeping this integration avoids an unnecessary second architectural change. |
| Smoothly normalize each reconstruction atom; learn positive atom thresholds and two bounded scalar steps per block | Limits an obvious dictionary-scale instability under zero-WD Ranger without optimizer projection or an auxiliary loss. It does not certify a contractive iteration. |
| Keep reconstruction/code arithmetic before the native hidden dropout/norm | Dropping or normalizing intermediate codes would change the specified feedback program. The final native LN does make the downstream hidden representation dense. |
| Preserve native padded pair packing and all input/pair BatchNorm populations | Unlike the axial proposal, this experiment does not change physical-pair normalization or input representations. |

Calculated parameters are **2,327,478**, only 16 above the **2,327,462** reference. Dense matrix work increases; this is not a speed or sparsity-kernel claim. Engineering confidence is relatively high, but GH200 cost and trainability remain unmeasured; confidence in a performance improvement is substantially lower.

## 2. Prior art and contribution boundaries

[CRATE](https://arxiv.org/html/2311.13110) derives subspace attention and an ISTA-inspired sparsification block. Its [author PyTorch `FeedForward`](https://github.com/Ma-Lab-Berkeley/CRATE/blob/main/model/crate.py) uses a square dictionary and a nonzero incoming-state update, not this zero-start overcomplete program. We retain native State-EV attention rather than importing MSSA's tied query/key/value projections or a whole-model rate-reduction interpretation.

[CRATE-alpha, section 3](https://arxiv.org/html/2405.20299v2) already establishes **two proximal updates, a fourfold overcomplete dictionary, a distinct final synthesis dictionary and an outer residual**. These ingredients are not new. Its [author JAX `OvercompleteISTABlock`](https://github.com/UCSC-VLAA/CRATE-alpha/blob/main/models/crate.py) computes an initial code, reconstructs it, analyzes the reconstruction residual and synthesizes the revised code. The inspected defaults use fixed eta/lambda 0.1 and unconstrained dictionaries. The paper's displayed equation (9) has dimensionally inconsistent operands as rendered; implement the dimensionally correct residual calculation verified in author code and specified below. Its vision scaling also changes data/training, including pretraining, and does not establish a Ranger/JetClass win.

[Gregor and LeCun's LISTA paper](https://icml.cc/2010/papers/449.pdf) predates both: finite learned sparse-code inference and explaining-away interactions are established. Here reconstruction/analysis remain tied rather than learning an arbitrary lateral matrix, and parameters receive CE alone rather than code-target supervision.

Our differences from CRATE-alpha are integration into all-eight State-EV, differentiable atom normalization, CE-learned bounded steps/atom thresholds, and the native post-code dropout/norm/residual conventions. None alone justifies a broad novelty claim. A convincing contribution would require a matched completed jet result, the off-diagonal-feedback control, complete class-wise rejection reporting and credible numerical/cost evidence. A generic deeper FFN can express related computations; no missing-expressivity theorem is claimed.

This is not [expert routing](SPECIALIZED_FFN_EXPERTS_PLAN.md): every dense atom operation executes, with no dispatch, quotas or balancing loss. [Adaptive regression](PER_JET_ADAPTIVE_REGRESSION_PLAN.md) fits within-jet operators; our dictionaries are global model parameters, reset codes are local to a particle/forward. [Class modes](MULTIPLE_LEARNED_MODES_PLAN.md) compare pooled jets with class-associated prototypes; these codes are class-independent throughout depth. [Covariance readout](COVARIANCE_GEOMETRY_READOUT_PLAN.md) computes jet moments, and [many-particle messages](FACTORIZED_MANY_PARTICLE_INTERACTIONS_PLAN.md) combine constituents. Neither is this within-token feedback.

## 3. Locked comparison and retained native behavior

| Item | Required behavior |
| --- | --- |
| Inputs/data | Official 100M training and 5M validation pools, verified membership; only native points/features/vectors/mask, channels 2/17/4/1, maximum 128 |
| Preprocessing | Byte-identical [JetClass_full.yaml](../particle_transformer/data/JetClass/JetClass_full.yaml), constituent retention/order, transformations/clipping, wrap particle padding and constant mask |
| Initialization/exposure | Fresh seed 101; batch 512 on one GH200; exactly 1,000,000 attempted updates, including AMP skips |
| Objective | Unweighted ten-class CE on raw logits only |
| Ranger | Unmodified [complete wrapper](../part_ev_fullscale/optimizer.py): RAdam betas (0.95,0.999), eps 1e-5, WD 0; Lookahead k=6 successful steps, alpha .5 |
| LR | Exact [reference schedule](../part_ev_fullscale/protocol.py): start 1e-3, factors `0.01**(1/15)` at zero-index intervals 35–49, first milestone 700,000, final 1e-5 |
| Validation | Exactly 50 checks every 20k attempts; each 2,500 batches of 512 =1.28M from the separate continuous stream |
| Selection | Highest scheduled validation accuracy, first exact tie; one checkpoint for every final metric |
| Precision | Native FP16 autocast/FP32 masters/GradScaler; declared new sensitive operations below; FP32 evaluation |
| Streams/execution | Native single-GPU BN/trimming, two workers, fetch .01, original file/private seeds, continuous iterators, TF32 and cuDNN benchmarking off |
| Final evaluation | Full balanced 5M validation, overlapping selection; 20M independent test sealed during development |

No optimizer/LR changes, warmup, clipping, extra attempts, pretraining, teacher, augmentation, reconstruction/sparsity/orthogonality/balancing loss, class weighting, ensemble or additional evaluation iterations. No per-jet dictionary fitting, separate optimizer, cross-jet code memory or adaptation across evaluation examples. Codes are forward activations; their two updates are not two parameter updates. Additional full controls/seeds require separate authorization.

Build the exact [full layerwise reference](model.py), including [native EV/ParT](../part_ev_fullscale/model.py), [optimized State-EV](../part_ev_state_speed/model.py) and [layerwise heads](../part_layerwise_screen/model.py). Retain width 128/eight heads, ordinary EV head width 16, contextual rank 32 in every block, query chunk 64, shared graph-connected normalized pair cache and native state-chunk checkpointing. Do not switch to compact, last-four, rank 16, selected relations, valid-only pair BN, detached pair normalization or separate value routing.

Retain native particle embedding, input BN, all four physical features in native order (`log kt, log z, log DeltaR` using rapidity/wrapped phi, `log pair mass²`), native floors/self pairs/no-grad input geometry, shared width 64 stem and eight independent final Conv/BN/GELU heads. Both native class blocks, their FFNs, cls token, final norm and ten-logit classifier remain unchanged. The verified Weaver 0.4.17 ParticleTransformer.py SHA256 is `246be11c969fabf87a94fa2f68522da82a7f002069b370f4e4d7e3030fab1ce2`.

Keep all 17 processed features exactly as supplied; no recovery of unsaturated track values, error covariance interpretation, new missing-data meaning, neutral/soft-track exclusion or observer input. Points remain in the public interface and unused by the native model as before; vectors retain their native physical-pair route. There is no new direct four-vector or angular embedding.

Specialize a deep copy of the reference recipe only with truthful architecture/single-GPU metadata: layerwise physical bias, native local BN, native single-GPU trimmer and routine 5M evaluation. Never inherit historical multi-seed `TASKS`, optional AdamW or SyncBN labels. All architecture, precision, tolerance, fixture and execution rules enter the frozen science digest.

## 4. Exact block insertion, shapes and masks

Let `h[N,B,128]` be the state **after the unchanged native attention sublayer**, including its ordinary EV/State-EV, unusual `c_attn` reshape/transpose, post-attention LN, dropout .1 and residual. Invoke that wrapped attention exactly once. For each particle block retain:

```text
r = h
u = native_pre_fc_norm(r)                     # affine LN128, eps 1e-5
c2 = competitive_code(u, actual_post_trim_valid) # FP32 updates, native dtype return
z = native_activation_dropout(c2)             # p=.1, once, after both updates
z = native_post_fc_norm(z)                    # affine LN512, eps 1e-5
update = native_fc2(z)                        # biased 512 -> 128, separate synthesis
update = where(valid_sequence_first, update, 0)
update = native_final_dropout(update)          # p=.1, original location
scaled_r = native_w_resid * r                 # native scale multiplies residual
update += scaled_r                            # native in-place addition/cast
out = update
```

Remove the particle `fc1` and GELU computation; no parallel native dense FFN survives. Keep native `ffn_dim=512`, both native norm objects, `act_dropout`, `dropout`, `fc2` and `w_resid`. Return the internally FP32 revised code in the first analysis GEMM's output dtype: FP16 in CUDA training, FP32 in evaluation, FP64 in double tests. This preserves native activation-dropout/hidden-LN input and output dtypes. Preserve the native residual multiplication and **in-place add's output dtype**, including FP32-scale/FP16-residual promotion followed by the native FP16 destination cast during AMP. Do not silently create FP32 particle residuals via an out-of-place sum. There is no new outer residual scale/gate, post-output norm or class-token modification. Native attention/output dropout remains separate from the two listed FFN calls. Inference disables all dropout and still performs exactly two code updates.

| Object | Shape / sharing |
| --- | --- |
| Context/residual/pre-LN state | `[N,B,128]`; native sequence-first |
| Actual validity | `[B,N]` bool, true=real; broadcast as `[N,B,1]` |
| Raw atom rows W / effective D | `[512,128]` / `[128,512]`; one per block |
| Threshold raw rho / lambda | `[512]`; shared across the two updates |
| Step raw gamma / eta | `[2]`; two scalar steps per block |
| Analysis/preactivations/codes | `[N,B,512]` |
| Reconstruction/residual | `[N,B,128]` |
| Synthesis weight / bias | Native `[128,512]` / `[128]`, independent of D |

Reject empty jets, nonbinary/nonfinite masks, malformed shapes or labels. Select invalid u to zero **before** new arithmetic; do not multiply poison by zero. Mask codes and returned updates with `where`. The module has no reduction across particles/jets and no added BN. Its invalid inputs/outputs have zero influence and zero input gradient.

Production requires finite values in all public particle tensors, including their native wrapped slots, and finite results from the unchanged native physical-feature function. Arbitrary four-vectors near floating-point limits need not satisfy that domain. Coding-core poison tests do not authorize passing nonfinite padding through native input/pair BN; extreme-domain failures never authorize event dropping, momentum repair, new clamps or silent precision changes.

The **complete retained native network** has input and pair BN over its original padded populations. Changing wrapped padding can therefore change training BN statistics; do not claim end-to-end arbitrary-padding independence or poison immunity. Coding-core tests establish the new module's mask properties. Full-model tests use authentic native wrap padding and preserve/reference-check the original BN populations. This experiment must not repair them by changing normalization.

Without trimming the coding module is particle-equivariant and the masked classifier permutation-invariant, up to stated numerical bounds; duplicate constituents remain distinct and may change predictions. Full-model untrimmed permutations move all tensors and masks together. Enabled native training trimming gives distributional rather than per-index bitwise permutation behavior. Enabled native evaluation count-cropping assumes prefix-valid official masks: test permutations within that prefix and reject non-prefix public evaluation masks if cropping would drop real entries. Singleton/small jets need no new fallback. Native training BN still needs a sufficient population; B=1,N=1 diagnostics use frozen BN, not an invented train-time normalization.

## 5. Concrete finite competitive program

Column-vector equations below apply independently to every valid normalized contextual state x in R^128. Vectorize over `[N,B]` in implementation; no class label enters this computation. Each block has its own parameters, shared over particles/jets and over the two code updates, with no sharing across blocks.

For atom k define the differentiable forward parameterization

$$
d_k=\frac{w_k}{\sqrt{\sum_{a=1}^{128}w_{ka}^2+10^{-6}}},\qquad
D=[d_1,\ldots,d_{512}],\qquad
\lambda_k=10^{-4}+\log(1+\exp\rho_k),\qquad
\eta_t=0.2\,\operatorname{sigmoid}(\gamma_t),\ t=1,2.
$$

The smooth denominator uses epsilon **1e-3 before squaring**, not LN's epsilon. Implement the softplus by stable `logaddexp(rho,0)`. There is no analysis bias, atom gain, sparsity gate, spectral normalization, dictionary QR, optimizer-side projection or auxiliary constraint loss. Atom norms are below one in exact arithmetic; FP16 casts have their recorded rounding. Raw W remains unconstrained. Near-zero raw atoms are permitted by the formula, but their sensitivity and possible deadness must be diagnosed.

Both updates use the same continuously differentiable positive part $p(t)$. For $t\le 0$ it returns zero. For $0<t<w$ it returns $t u(2-u)$ with $u=t/w$. For $t\ge w$ it returns $t$ exactly. Fix $w=0.01$, the initial step times the initial threshold, throughout training and evaluation. Its derivative in the transition is $4u-3u^2$, joining zero and one at the endpoints. The maximum slope is $4/3$. This smooths small active responses while preserving the zero region. It changes the finite program and is no longer the exact nonnegative L1 proximal map. Both mechanism controls use the same function.

Initialize codes at zero and execute exactly two updates.

$$
a=D^T x,\qquad c^0=0,\qquad
t^1=\eta_1(a-\lambda),\qquad c^1=p(t^1),
$$
$$
\hat x=Dc^1,\qquad e=x-\hat x,\qquad f=D^Te,\qquad
t^2=c^1+\eta_2(f-\lambda),\qquad c^2=p(t^2).
$$

Compute the second analysis on the **reconstruction residual e**. Freeze that operation order rather than substituting a differently rounded `a-D.T@(D@c1)` implementation. No intermediate dropout, normalization, detach, clipping or overwrite of x/c1 occurs. After both updates, mask c2 and cast once to the recorded first-analysis GEMM dtype before native hidden dropout/LN. Synthesis is the distinct native fc2 after that boundary, as specified above; it is not D reused as the final map.

With `G=D.T@D`, the exact-arithmetic second update is

$$
c^2_k=p\!\left[c^1_k+\eta_2\left(a_k-G_{kk}c^1_k-\sum_{j\ne k}G_{kj}c^1_j-\lambda_k\right)\right].
$$

This off-diagonal sum is the central mechanism. It changes the next code using what other atoms explain. Correlated atoms are not independent evidence, and code labels are not particle identities, physical motifs or shower assignments. With 512 atoms in 128 dimensions, the Gram matrix cannot be the 512-dimensional identity; no mutually orthogonal overcomplete basis is promised.

The internal expression `E_x(c)=.5*||x-Dc||²+lambda.T*c`, for c>=0, explains the update form. It is **never added to training loss**. Atom normalization bounds Frobenius norm but does not enforce `eta_t<=1/||D||_2²`; even bounded steps can overshoot for a collapsed/coherent dictionary. Do not claim energy descent, convergence, optimal codes or unique explanations. Two finite revisions are the architecture at both training and evaluation, not a solver run to a tolerance.

Two updates are preferable to one because one zero-start thresholded analysis/synthesis is a constrained FFN with a smoothed positive part with the retained hidden norm. More updates would test additional recurrence/depth and require new cost/evidence. K=512 gives native hidden width and near-exact capacity matching; expanding K is not the proposed experiment.

## 6. Initialization, gradients and numerical execution

Construct a fresh seed-101 full layerwise reference first, under an isolated CPU RNG scope, before changing any FFNs. For each block copy the fresh native `fc1.weight` bytes into W; discard its bias and module after adaptation. Keep native fc2, all norms, scales, attention/EV/State weights and BN buffers byte-identical to the corresponding fresh reference. Initialize every rho to `log(expm1(.1-1e-4))`, approximately -2.253219794, and both gamma entries to zero, giving lambda=.1 and eta=.1 before rounding. Constants are constructed in CPU FP64 then stored in the declared FP32 parameters. No new random draw is required. Test caller-RNG preservation and mapped retained-initial-tensor equality explicitly.

The replacement is active immediately; it is not an identity copy of the native GELU FFN. The retained State-EV output tensors keep their **native zero initialization**; do not change them merely to satisfy an initial upstream-gradient test. Use populated learning state or explicitly tagged nonzero cloned diagnostics for all-route verification. No diagnostic/benchmark weights enter production.

Gradients from CE pass through c2, its direct c1 term, both appearances of D in reconstruction/reanalysis, c1's analysis, thresholds, steps, atom normalization and native synthesis/norms. Tied D is one parameterization, not separate detached copies. Its gradient sums every use. Native physical-input geometry alone retains its original no-grad semantics. Differentiate the cubic itself and use zero derivative at zero. Straight-through gradients and leaky activations are prohibited. Radial atom rescaling has almost-null directions, and native packed key-bias slices have analytic null directions; require active parameter tensors/meaningful routes, not an impossible nonzero derivative for every scalar.

| Computation | Training policy |
| --- | --- |
| Parameters, unscaled gradients, Ranger moments/slow weights | FP32; native GradScaler initial 65,536, growth2/backoff.5/interval2,000 |
| D normalization, softplus/sigmoid, new elementwise residual/code/threshold arithmetic | Autocast disabled FP32; preserve FP64 in mathematical tests |
| Four substantial coding/synthesis GEMMs | Native FP16 autocast: x-to-code, code-to-reconstruction, residual-to-feedback, native fc2 |
| Native attention, pair features/stem/BN/State, embedding and class blocks | Preserve their actual source-verified precision paths unchanged |
| Native pre/post FFN LayerNorm | Preserve native module/affine/epsilon and actual AMP input/output behavior; cast final codes to native activation dtype before hidden dropout/LN |
| CE / ordinary validation / final inference | FP32; no autocast during evaluation |

Record the first analysis GEMM dtype before promoting its result to FP32. Promote reconstruction GEMM output to FP32 before `e=x-reconstruction`; promote feedback to FP32 before subtracting lambda and revising c1. Cast only the final masked code back at the native FFN boundary. Ordinary learned GEMMs still cast their operands under AMP; this is not an all-FP32 reconstruction solve. Do not silently switch to BF16, TF32, FP32 learned coding GEMMs, clipping or different scaler settings after a failure. Keep CUDA `allow_fp16_reduced_precision_reduction=True` as native and record it before/after qualification. Any different prospective precision design requires explicit version/review and fresh evidence.

Numerical risks include subtraction cancellation, changed sparse-code active sets, final-code FP16 underflow/overflow, large learned pre-LN gains, coherent dictionaries, raw near-zero atoms and sigmoid/softplus saturation. Monitor raw/effective atom norms, dictionary spectrum/coherence in disposable audits, lambda/eta, c1/c2 density and magnitude, feedback/code-change norms and all named gradients. Report pre-cast code activity separately from activity after the native boundary cast. Nonnegative codes do not lose all signed evidence: D and synthesis directions have both signs, and native residuals carry signed contextual states. They do not guarantee preservation of a rare useful feature. Final hidden LN mixes codes and normally makes the post-norm tensor dense; report sparsity **before** that norm, never call the complete model sparse or interpretable by construction.

There is no target activation density, atom reseeding, orthogonality penalty, code pruning, threshold schedule or production early stopping based on occupancy. A dead/duplicated dictionary is a scientific failure mode, not permission to alter the recipe. Scaling ambiguity is reduced for the effective dictionary, not eliminated: raw W has a near-scale gauge, synthesis/norm parameters can compensate, and dense output cancellation remains possible.

Nonzero FFN output alone does not prove active coding: learned hidden-LN offsets and synthesis bias can supply a constant update even when every code is zero. Qualification must show pre-dropout revised-code differences and CE gradients through reconstruction feedback itself, not just finite logits or a nonzero final bias.

Use non-reentrant activation checkpointing on each particle **FFN map**, from native pre-LN through masked final-dropout update, with RNG preservation. Apply native `w_resid*r` outside that pure map. Preserve the existing separate State-EV chunk checkpoints. Never checkpoint embedding/pair BN, the trimmer, native attention binding or its mutable cache. FFN recomputation uses only explicit state/mask and its module parameters, never a cleared pair hook/cache. Keep one full sequence-first activation-dropout call `[N,B,512]`, then one output-dropout call `[N,B,128]`; no token chunking, intermediate random masks or reordered calls in v2. Evaluation disables checkpointing/dropout. Bounded detached health can be returned from the pure map, but is published/accumulated only once by its caller, never during recomputation.

## 7. Inventory and separately authorized controls

Per replaced FFN, new trainable components are W=65,536, rho=512, gamma=2, native hidden LN=1,024 and native synthesis=65,664: **132,738**, versus native **132,736**. The pre-FFN LN/residual scale are unchanged and outside this comparison. Therefore the full candidate has **2,327,478 parameters and an expected 293 trainable tensors**, versus 285 tensors in full LW. Each block removes two fc1 tensors and adds three coding tensors. Preparation must verify actual names/shapes/aliases/counts; these are algebraic expectations, not a claim that code was instantiated here. No unused fc1/duplicate dictionary/backbone may remain registered.

1. **Decisive full-feedback versus diagonal-feedback control.** Keep the same D/rho/gamma/synthesis, initialization, norms, masks, dropout and all State-EV components. Replace only the second code update by `c2_diag=p(c1+eta2*(a-diag(G)*c1-lambda))`. Compute `diag(G)` from effective D in FP32 with its derivatives; do not replace it by ones or detach it. This removes off-diagonal reconstruction feedback while retaining self correction and two updates, with identical parameter inventory. It does not remove code coupling through final hidden LN/synthesis, common learned parameters or subsequent State-EV. Full feedback uses two additional large GEMMs; the diagonal version uses reductions/elementwise arithmetic and thus is not compute-matched. AMP rounding paths also differ and must be disclosed. Do not burn discarded GEMMs and label that a scientific compute control.
2. **One-step control.** Synthesize c1 through the same native dropout/norm/fc2 and residual. Remove the unused second-step scalar, giving 2,327,470 parameters; retain D/threshold parameterization. It tests whether feedback is needed beyond a constrained threshold FFN, but changes depth/work. A two-step win over it alone does not isolate off-diagonal competition.
3. **Capacity control.** The untouched width 512 full-LW reference is already within 16 parameters. Reuse an authenticated compatible GH200 result if available; otherwise a full new reference needs authorization. Parameter matching is unusually close but says nothing about compute.
4. **FFN-compute control.** A separately frozen full-LW control with particle FFNs widened uniformly to 1024 has the same counted FFN GEMM MACs as four 128×512 maps, but two rather than four GEMMs and different normalization/activation costs. It has 3,388,326 parameters; do not call it simultaneously capacity- or runtime-matched. Actual full-model timing is needed. A learned untied/deeper FFN would be a further experiment, not silently added here.

The initial pipeline contains **one candidate**. Disposable control mathematics/timing is allowed engineering evidence, not an extra full training. All full controls/seeds above require explicit authorization. Compare full-feedback and diagonal results at equal completed scientific exposure and the same selected-checkpoint rule, reporting the complete rejection vector. A null difference weakens this specific reconstruction-feedback explanation, not all nonlinear FFN designs.

## 8. Independent correctness, gradients and learning fixtures

Create CPU FP64 references that do not call candidate normalization, update, mask or attention helpers. Implement atom normalization/parameter transforms explicitly; one reference executes reconstruction-space operations, another builds small `G=D.T@D` and executes the expanded recurrence. Verify the complete finite program, native pre-LN/dropout/post-LN/synthesis/residual integration and every derivative, not only c1. Production never materializes a per-token Gram tensor. Independent full-model comparisons share **identical native FP32 physical-feature tensors promoted to FP64**; separately test native geometry in its own precision. Recomputing FP64 geometry at mass-floor/cancellation boundaries is not an interchangeable learned-model input.

| Test family | Required evidence |
| --- | --- |
| Hand cases | Fixed effective D=[1,1], x=1, lambda=.1, eta=.1 gives c1=(.09,.09), c2=(.162,.162), diagonal c2=(.171,.171). This isolated arithmetic fixture bypasses raw normalization; separate raw-W tests include epsilon. Orthogonal atoms give full=diagonal; negatively correlated non-antipodal atoms test facilitation. |
| Explicit Gram | d in `[1,3,7]`, K in `[2,5,11]`, seeded and hand dictionaries; compare reconstruction versus Gram values/VJPs including D, lambda and both eta. Verify orientations and diagonal derivatives. |
| Off-diagonal influence | With active second-step outputs, independent code-input VJP has off-diagonal `-eta2*G_kj`; perturb one initial code and observe another revised code. This diagnostic treats c1 as a supplied node only to test feedback, not as a production input. |
| Smooth-region gradients | FP64 autograd/central differences and primitive gradcheck through raw W/rho/gamma, x, norms/synthesis. Require threshold margins throughout perturbations; check tied-D paths separately by controlled diagnostic cuts and then the complete sum. |
| Transition boundaries | Test both sides and exact values at zero and .01 in both updates. Check zero derivative at zero, unit derivative at .01, interior slopes, one-sided differences, exact dead codes and the exact identity tail. |
| Masks/sets | Coding-core poisoned padding/holes, n=1,2,3,7,17,65,97,128, duplicates, independent per-jet permutations, no cross-jet dependence in the new map. Full-model tests respect native BN/trimmer limitations in section4. |
| Extremes | Zero states, very small/zero raw atom rows, correlated/collapsed dictionaries, opposite directions, rho/gamma saturation, large finite states. Verify the defined domain, derivatives and explicit nonfinite rejection; no new input clamps. |
| Integration | Exact all-eight attention/class routes and native retained weights/BN populations; scalar/head layouts; 293 tensors; separate synthesis, two real updates, no dense bypass. |
| Recompute/activity | Eager/checkpoint forward/backward with actual dropout, exact final RNG/modes/BN counters; active nonzero feedback and all meaningful parameter routes across a nondegenerate bank. |

Freeze value tolerances FP64 `rtol=1e-8,atol=1e-10`, FP64 gradient `1e-7,1e-9`; gradcheck eps1e-6 with `1e-3,1e-5`, directional steps `[1e-4,1e-5,1e-6]`. FP32 versus FP64 and eager/checkpoint values use `2e-5,2e-6`, gradients `2e-4,2e-5`. Report worst absolute/relative tolerance ratios and full case coverage. Smooth finite-difference fixtures must have preactivation margins from both zero and .01 exceeding ten times the **observed directional perturbation bound** and at least 1e-3; construct those fixtures deterministically before GPU qualification. Boundary tests remain separate.

Freeze the revised `sparse_code_amp_v2` profile before fresh execution. Whole-model forward bank: B=2, lengths `[1,2,3,7,17,65,97,128]`, seeds `[2409,4291]`. Compare raw ten-logit vectors per jet against both FP32 and FP64: `||error||2 <= .002+.002*||reference||2`; CE scalar `atol=.002,rtol=.002`. Full unscaled-gradient cases `(N,seed)=(3,618),(7,1770),(128,4291)`, objective `sum(logits*arange(1,11)/10)`, dropout off, fixed BN eval state. For this all-route bank set the eight State-EV output tensors on explicitly tagged clones to Normal(0,.02), using a private CPU generator seed `seed+9000`; production initialization remains unchanged. Require every named gradient tensor, packed Q/K/V weight slice, State/EV output head and each new step scalar to satisfy `L2error<=.001+.01*||reference||2`. Preserve elementwise FP32/FP64 limits. Retain elementwise AMP errors and code active-set changes as diagnostics; no post hoc centering or fitting of gradient magnitudes, favorable-case selection or post-result tolerance widening. Independent CPU summary/dispatch reconstruct each unit from raw arrays; any failing unit blocks admission.

The v2 synthetic FP16 probe multiplies the objective by a fixed 256 before backward and divides every FP32 master gradient by 256 before comparison. FP32 and FP64 reference backwards remain at scale one. This replaces the original unit-scale FP16 backward because tiny per-edge contributions at N=128 were sensitive to FP16 rounding. Retain both raw scaled and unscaled tensors within each existing 48 MiB packet. Independently verify the fixed scale, full inventory, finiteness and exact division. No scale search, retries, clipping or tolerance changes are allowed. Training and learning probes continue to use the unmodified native GradScaler.

Use a deterministic public-tensor generator shared with the [axial plan](PARTICLE_MEASUREMENT_AXIAL_TRANSFORMER_PLAN.md), with no dependency on its model code. A private CPU float64 torch generator, at the declared seed, draws standard-normal `eps[B,N,4]` in one call. For valid j set `y=b%10`, `u=(j+1)/(n_b+1)`, `pt=20+2*y+u+.01*eps0`, `eta=.15*sin(pi*u+y/10)+.001*eps1`, `phi=.15*cos(2*pi*u-y/10)+.001*eps2`; use `px=pt*cos(phi)`, `py=pt*sin(phi)`, `pz=pt*sinh(eta)`, `E=sqrt(pt²+pz²+1)`. Sum valid constituents only for `jet_pt=hypot(sum(px),sum(py))` and `jet_energy=sum(E)`. Set f0/f1=`.7*(log(pt)-1.7)`/`.7*(log(E)-2)`, f2/f3=`.7*(log(pt/jet_pt)+4.7)`/`.7*(log(E/jet_energy)+4.7)`, f4=`4*(hypot(eta,phi)-.2)`; clip these five to [-5,5]. Type `(y+j)%5` selects the five native PID flags, charge zero for neutral-hadron/photon types and `(-1)**(y+j)` otherwise. Set f11=`tanh(.3*(y-4.5)+.02*sin(j+1)+.005*eps3)`, f12=`.1+.01*(j%3)`, f13=`tanh(.15*(y-4.5)+.03*cos(j+1))`, f14=`.2+.02*(j%2)`, f15/f16=`eta/phi`, points=`[eta,phi]`. Wrap valid entries into padding, retain the prefix mask and cast public arrays to FP32 only at the end. These synthetic angular offsets are bounded computation fixtures, not claims of realistic detector events or changed production preprocessing.

AMP B=2 uses lengths `[N,max(1,N-1)]`. The learning fixture is B=20,N=9, valid counts `7+b%3`, seed 719101, label `b%10`, native trim disabled. Freeze generated input bytes in this candidate's own fixture/source authority.

Learn for 16 successful actual Ranger/CE updates within 64 attempts, with training dropout/BN and FFN/State checkpoints enabled. Require finite evolving populated optimizer state, active gradients in every intended tensor somewhere in the bank, nonzero pre-dropout full-versus-diagonal feedback, and at least 1% lower FP32 fixture CE for trained versus initial parameters **using the same final BN buffers**. This excludes BN drift as the sole learning witness. Freeze hashes/labels/seeds and do not replace an unsuccessful fixture afterward. Basic fixture learnability does not predict a JetClass gain.

Raw proofs bind inputs, initial/nonzero-clone weights, all parameter names/shapes, BN buffers, precision/backend paths, logits/losses/gradients and t1/c1/reconstruction/feedback/t2/c2 where needed. Full 512-channel gradient tensors use declared units, not a selection of convenient coordinates. All 16 forward and three gradient cases are mandatory; CPU software success does not substitute for actual GH200 qualification.

## 9. Independent repository integration

Later implementation creates `part_ev_sparse_code/`, independent submit/run CLIs, corresponding `sbatch` wrappers, tests and `checkpoints/part_ev_sparse_code/<new-id>/`. This plan creates none of them. Preserve every existing campaign, source snapshot, environment and output directory.

| Proposed module group | Exact responsibility |
| --- | --- |
| `config.py`, `protocol.py` | Torch-free science/task/precision/tolerance/fixture/resource schemas, one candidate seed, source manifest and reference-recipe specialization |
| `coding.py`, `block.py`, `model.py` | Pure two-update code, native FFN integration and safe transplantation into the fresh full-LW reference |
| `controls.py` | Diagonal/one-step and future FFN-control definitions for correctness/disposable timing; never extra automatic production tasks |
| `oracle.py`, `fixtures.py`, `verification.py` | Independent reconstruction/Gram FP64 mathematics, gradients/boundaries, synthetic learning and raw proof packets |
| `precision.py`, `health.py`, `observations.py` | Functional/module GEMM tracing, recomputation provenance, bounded detached coding health and native mutable-BN inventory |
| `runtime.py`, `engine.py`, `restart.py`, `retention.py` | Actual native Ranger/scaler/attempt clock, continuous loaders, complete-state restore, validation transactions and bounded owned storage |
| `benchmark.py`, `evidence.py`, `continuation.py` | Actual GH200 probes, raw-evidence reconstruction and measured bounded allocation planning |
| `submission.py`, `status.py`, `metrics.py` | Frozen source, durable submission intents, authenticated scheduler identity, read-only status and finite evaluation/report gates |

`build_model(seed=101,trim=True,checkpointed=True)` returns only the frozen primary candidate; public `forward(points,features,vectors,mask)->logits[B,10]` keeps the native interface. `CompetitiveCode.forward(u[N,B,128],valid[B,N])->c2[N,B,512]` owns W/rho/gamma only. `SparseCodingBlock.from_native(block)` adopts existing native attention/norm/dropout/fc2/scale objects and replaces only the particle FFN program. Its native-shaped `forward(x,x_cls=None,padding_mask=None,attn_mask=None)` requires the actual padding mask, derives `valid=~padding_mask`, rejects class-token use and returns an ordinary tensor. Retain **native `ParticleTransformer.forward` unchanged**; a thin public wrapper validates inputs and delegates through the existing wrapper/hook lifecycle. No `.state` branch, layerwise attention object or pair/cache cleanup hook is lost during transplantation. The block caller publishes explicitly scoped bounded diagnostics once outside its pure FFN checkpoint. A test-only native-FFN integration reference checks full tensors on all-valid fixtures and valid rows/logits on padded fixtures, including the native head transpose and residual dtypes. It must not confuse the new zero invalid-code update with the native block's generally nonzero padded-query output.

Canonical new names are `mod.blocks.l.coding.raw_dictionary`, `.threshold_raw`, `.step_raw`; retain `.pre_fc_norm`, `.post_fc_norm`, `.fc2`, `.w_resid` and native attention names. Validate all aliases/registration order. Delete old fc1 registration rather than leaving an unused parameter optimizer group. Build Ranger only afterward, in the exact declared `model.parameters()` registration order, and bind its ID/name bijection in every restart. No extra dictionary optimizer or LR multiplier.

Reuse [fullscale data](../part_ev_fullscale/data.py), [optimizer](../part_ev_fullscale/optimizer.py), [checkpoint primitives](../part_ev_fullscale/checkpoint.py), [metrics](../part_ev_fullscale/metrics.py) and finite validation loading from [screen/data.py](../part_ev_screen/data.py). The inspected [experts block](../part_ev_ffn_experts/model.py) illustrates preserving actual native attention/residual operations; do not import its specialists/objective/controller. The [scalar/vector submission](../part_ev_scalar_vector/submission.py), [continuation planner](../part_ev_scalar_vector/continuation.py), [runtime](../part_ev_scalar_vector/runtime.py) and [restart](../part_ev_scalar_vector/restart.py) provide operational patterns, not drop-in candidate authorities. Their RMS/fixed-buffer and skip assumptions must not be applied to this model's **13 mutable BN modules**. Correct the conservative timing/write arithmetic explicitly below rather than blindly copying an old planner.

Native `.mod.use_amp` must be controlled by the actual runtime precision context; an outer autocast alone cannot compensate for a nested native context disabling it. Trace each of the four coding GEMMs and unchanged attention/State paths in forward/backward/recomputation. Freeze the actual Weaver/PyTorch source identities, not just imported class names. Source closure includes the model's transitive local imports, including dynamic reference imports, and all scripts needed by CPU summary/dispatch/evaluation.

## 10. Real cost and one-GH200 feasibility

Sparse activations are represented by dense tensors and execute dense GEMMs. Per particle/stage, analysis, reconstruction, reanalysis and synthesis cost `4*d*K=262,144` MACs versus native `2*d*K=131,072`; D normalization adds reductions, not free constraints. At N=128 the eight FFNs cost **268,435,456 MACs/jet**, 134,217,728 above reference, or about 137.44 GFLOPs extra forward work per batch 512 under MAC=2. This excludes all elementwise work and backward.

Counted whole-model learned/body forward is approximately **905,413,120 MACs/jet** versus 771,195,392 for full LW at N=128. The tally includes native embedding, shared pair stem/eight heads, all particle QKV/ordinary and extra output projections, EV/State weighted reductions/maps, FFNs and class blocks. The body term is eight times `364544*N+3072*N²`; physical pair learned work is 103,563,264 MACs/jet, embedding 17,055,744 and class blocks 8,847,872. Norms, dropout, softmax, geometry, casts, masks/scatter, scalar transformations and backend overhead are excluded. Nominal FLOPs do not predict runtime.

| Retained/intermediate object at B=512,N=128 | Algebraic size, not measured peak |
| --- | ---: |
| Candidate FP32 parameters | 8.88 MiB |
| Parameters + two moments + Lookahead slow / plus gradients | 35.51 /44.39 MiB, before metadata/buffers |
| One FP32 particle/residual tensor `[128,512,128]` | 32 MiB |
| One FP32 analysis/code/feedback/preactivation `[128,512,512]` | 128 MiB; multiple arrays/gradients may coexist |
| Native-boundary FP16 code at that shape | 64 MiB, in addition to live FP32 update intermediates |
| Eight FFN checkpoint inputs | Approximately256 MiB; no eight copies of model weights |
| Effective D per stage / all eight | .25 /2 MiB FP32, plus graph/gradient storage |
| Native dense FP16 stem / shared FP32 normalized stem | 1 /2 GiB, graph-connected and shared |
| Eight native FP16 layerwise bias arrays | 1 GiB total |
| One native dense particle attention score tensor, FP16 /FP32 | 128 /256 MiB |
| Rank32 State tile at query64, FP32 | 512 MiB, plus its other intermediates |

Pair-encoder BN/activation graphs, eight attention layers, native EV/State intermediates, dropout masks, code GEMM operands, gradients, cuBLAS/cuDNN workspaces and allocator retention dominate beyond parameter storage. Eager retention can hold several code-sized arrays per FFN. FFN checkpointing recomputes all four GEMMs, norms and dropout; backward adds approximately two forward-equivalent matrix operations per GEMM, and existing State chunk recomputation remains. An indicative FFN training cost is roughly four times its forward work including one replay, not a measured factor. No full attention/pair checkpointing, detach, code pruning, rank/batch reduction or compressed mechanism is silently permitted to fit memory.

One GH200 is plausible because there is no per-jet solve or new quadratic constituent tensor, and the added code arrays are bounded. Admission must still measure **full batch 512/max128 forward, backward, recomputation, optimizer and inference** with transient GPU/host peaks. Training health and input-loading costs are part of throughput. Parameter matching and equal attention scores do not establish feasible walltime.

## 11. Complete restart, overflow and validation transactions

Each committed restart authenticates science/recipe/precision/tolerances, task/source/environment/data, initial-weight identity, production allocation plan and run. Store all parameters including raw W/rho/gamma, every native buffer, modes, native trimmer enabled flag/Python counter, optimizer groups/order, complete per-parameter RAdam step/moments and ten-entry cache, every Lookahead slow tensor/counter, full GradScaler, Python/NumPy/CPU/CUDA RNG, both private loader generators, exact stream seeds/file memberships/cursors, attempted/successful/skipped counts, train/validation consumed-batch counts, pending/committed validation/checkpoint-selection records and bounded typed last-health state. Do not save live graphs/gradients or a stale effective-D cache. Recompute D/lambda/eta from restored parameters; constructor constants are separately validated.

The inspected native RAdam cache lives in each parameter group's `buffer` list and is included by the complete wrapper's inner state dictionary. Validate all ten triples and their populated/unpopulated positions, not just the moments. Preserve the native constructor's `degenerated_to_sgd=True` behavior and exact early-step arithmetic; do not reinterpret it as permission for a new warmup.

There are **13** native BN modules: particle input BN plus four shared pair-prefix/input BNs and eight bias-head BNs. Restore running means/variances/counters as mutable state; do not compare them with fresh constructor defaults as fixed constants. None is inside checkpointed code. In production, each BN counter advances once per **training forward attempt**, including an AMP-skipped attempt, and never for validation, replay or checkpoint recomputation.

At committed training boundaries, `attempts=successes+skips=train_batches`; Lookahead counter equals successes modulo 6 and native RAdam states agree with actual successful calls. `validation_batches=2500*committed_checks`, with at most the separately recorded current pending transaction. The stored LR is the last applied `learning_rate(max(attempts-1,0))`; set `learning_rate(attempts)` immediately before the next attempt. Explicitly cover skips/resumes around indices 699999/700000,979999/980000 and the last attempt. Do not infer optimizer stepping solely from a scaler change.

On a genuine GradScaler skip, parameters, all RAdam moments/cache and Lookahead slow weights/counter remain exact relative to pre-attempt state; BN, inputs, trimmer and RNG advance once, and the scaler follows native skip/backoff behavior. Capture BN immediately after forward and require backward/recompute not to advance it again. Inject gradient overflow before `unscale_` only in a tagged disposable probe; test native detection/skip rather than substituting a fake counter. No extra production attempts compensate for skips.

Immediate save/load must match keys/types/dtypes/shapes and tensor values **exactly**, including every mutable buffer, private generator and discrete cursor. After restoration compare later parameters/moments/slow/BN floats elementwise under

$$
|a-b|\le\min(10^{-4},10^{-5}+10^{-4}|b|),
$$

and loss under `min(2e-4,1e-4+1e-5*abs(reference))`. Inputs, streams/private/global RNG, modes, actual skip sequence/scaler, LR/counters, BN integer counts and validation/selection decisions remain exact. Exact restoration is a different verdict from tolerance-bounded later trajectories. Independently validate each trajectory; fresh-from-seed repeatability is recorded separately, never inferred from restored continuation.

Coding-health boundary policy is prospective and narrowly typed. Qualification records t1/t2 and activity for a bounded sample: the first eight valid constituents in each of the first two jets, for all eight blocks. Save the sample identities/raw arrays, effective-atom norm and step/threshold witnesses and complete named gradient-health inventory. Recompute each observation from its own raw arrays. Later paired sampled preactivations use the same capped elementwise bound above; different sparse-code activity counts are allowed **only** at documented sign crossings of paired bounded preactivations. Reconstruct counts exactly from those arrays and require all differences be accounted for. Floating norm summaries follow their recorded raw witnesses; finite flags and bookkeeping remain exact. This permits threshold-sensitive diagnostics, not missing fields, changed numerical limits or blanket exclusion of last-health state. Initial serialization of the entire last-health object is still exact. Full-batch occupancy summaries are descriptive, do not select checkpoints or trigger corrective training, and cannot replace raw qualification evidence.

Continuation fixtures begin from the populated 16-success learning state, compare another 12 successful updates within 64 attempts, split after three successes, include a diagnostic validation boundary after four and cross Lookahead totals 18/24. Compare uninterrupted, disk-restored and restored-again paths; repeat with a real injected-overflow skip immediately after restoration. Exercise full validation transactions with small deterministic mocked batch sources and crash points, never pretend a short diagnostic is a committed production check.

The later GH200 actual-ROOT probe uses batch 512/two workers/native trimming: obtain three successful updates within 64 attempts, commit a tagged diagnostic pending-validation state, consume one real FP32 validation batch and obtain three more successes within 64 further attempts. Restore/replay exactly the **actual consumed counts including skips**, repeat that same validation/train tail, then restore/repeat again. Compare next-batch hashes, private generators, populated full state and bounded trajectories. A loader-only probe consumes three batches of each split, reconstructs after two and requires the exact third batch/private-generator state. Diagnostic `probe_validation_batches` never increments committed production checks, and authority `probe` cannot satisfy the completion gate.

Reconstruct original epoch-zero loaders and replay consumed batches with **no model/optimizer work**; preserve two workers, original split/rank/file/shard/worker/private seeds and fetch policy. Verify next raw-batch fingerprints and `loader.generator.get_state()` before restoring saved model-process RNG/modes/trimmer state. Distinguish consumed from asynchronously prefetched events. Do not reset iterators each reporting interval or use a mere Python loop index as stream state. Measure increasing replay time rather than ignoring a near-million-batch restart.

For a fresh run, seed model initialization with 101, construct both native epoch-zero loaders/iterators in train-then-validation order, then call the native `seed_everything(101)` before committing the initial training state, as in the inspected single-GH200 engine. Private loader generators retain their native split-derived states; they are not reseeded to 101. On resume, replay/reconstruct these private states first and restore saved model-process RNG afterward. Freeze and test that exact ordering.

At every scheduled validation: durably publish a full `validation_pending` pre-check generation; evaluate the next2500 continuous validation batches; durably write check data and strictly improving selected weights; atomically commit a new generation/pointer binding post-check cursors/RNG/modes, selected identity and check record; only then reclaim owned unreferenced objects. A crash before pointer commit retries the pending check and cannot retain an uncommitted metric. First exact ties keep the earlier selection.

Save full state initially, every 1000 attempts, before/after validation, at controlled allocation stops and final completion. Keep two committed restart generations plus a write temporary, referenced selections, final deployment and one weights temporary. Fsync payloads and parent directories before pointer publication. Corrupt latest state fails by default; a reviewed previous-generation rollback records the lost/recomputed tail. Unexpected failure halts automatic continuation pending reconciliation. Recovery never means selected-weight fine-tuning, reset LR/optimizer, new scientific budget or choosing a better-scoring restart.

## 12. Milestones and authenticated automatic workflow

| Milestone | Meaning | Missing/failing evidence blocks |
| --- | --- | --- |
| S1: benchmark queue-ready software | Candidate/pipeline implemented; applicable local math, gradient, learning, checkpoint, transaction, completion-gate rejection, source-closure and submission tests pass; remote-only substantive gates encoded and pending | Declaring software ready to queue its benchmark; no previous GH200 benchmark required |
| S2: remote submission preflight | Actual environment/source/storage, account/partition/QoS and feasibility of the initial requests checked | Initial pipeline submission; not a claim of benchmark-derived production feasibility |
| S3: production admission | Actual queued preparation/GH200 benchmark pass correctness, numerical, memory, restart and measured-runtime gates; summary and prequeued dispatch independently reconstruct raw evidence | Automatic production submission |
| S4: training completion/evaluation eligibility | Actual 1M attempts, all 50 committed checks, coherent full continuation and selected weights authenticated | Final evaluation |
| S5: evaluation completion/reporting | Complete required population, matching prediction chunks/checkpoint and global metrics authenticated | Publishing completed final results; status/diagnostic reports remain allowed |

Later execution authorization queues the entire initial **prepare -> benchmark -> summary/admission -> dependent dispatch** pipeline. Dependencies are benchmark `afterok:prepare`, summary `afterany:benchmark`, dispatch `afterok:summary`. **Dispatch is in the initial submission** and automatically submits exactly one admitted candidate production chain without a second manual command. Missing/failed preparation or benchmark never permits production; dependency-stalled jobs are reported honestly, not blindly resubmitted.

The initial reviewed authority binds this task/seed, `auto_production=true`, `allow_segmented=true`, maximum 8 planned continuations and a reviewed total resource ceiling. It permits the measured single-allocation-or-bounded-chain decision below, not another model or full control. This document grants no execution authority. Summary authenticates preparation/benchmark accounting and required raw proofs; dispatch independently repeats the reconstruction, not merely a summary hash/boolean.

Require exact owner/account/partition/QoS, allocated GPU model/count, CPUs/host request, actual commands/executable/arguments, working/source/output/log paths, dependency/job IDs and exit status. Validate canonical Slurm `%x/%j` log patterns or their exact expansion. CPU preparation has no GPU and benchmark exactly one actual GH200. Reject missing accounting, stale source/environment, edited arrays/limits, omitted fixture/gradient cases or incomplete restart/capacity/timing scope. Hashes provide owned artifact identity/integrity, not protection against an owner rewriting every authority and proof.

After S3 seal one production authority and submit **one fresh candidate training or its bounded serial continuation chain -> full-completion gate -> finite full-validation evaluation -> report**. Evaluation independently repeats S4 before loading selected weights; report independently repeats S5. Production reconstructs seed 101 fresh state, zero cursors/trimmer count and empty optimizer state; no fixture/probe/benchmark exposure becomes production progress.

Freeze an independent allowlisted snapshot of every transitive local import/script and installed native-source identity. Record actual Python/PyTorch/Weaver/CUDA/cuDNN/NumPy/uproot/awkward/backend/environment identities. Reject dirty relevant executable sources, symlinks/path escapes and imports from live checkout; verify closure with that checkout absent from import paths. Outputs use only the new owned namespace. A broad copy of unrelated campaigns or a manifest omitting dynamic local imports is not closure.

Before **every sbatch**, durably publish an intent with exact phase/request/dependencies/run/source authority. Parse acknowledgements strictly. Timeout, empty/malformed reply or interruption after submission is **unknown**, never proof that no job exists. A kernel lock prevents concurrent dispatch; complete existing chains are idempotent. Reconcile unknown submissions from exact owned accounting/commands before retry. Partial chains permit only the verified missing tail after reviewed reconciliation, never a second training root. No automatic cancellation or unlimited retry. Fault tests include acknowledged training followed by failed completion/evaluation submission.

GPU workers preserve allocated `CUDA_VISIBLE_DEVICES` while rejecting/sanitizing inherited rank/NCCL/allocator overrides, verify one visible GH200 and the declared interpreter, and set the frozen backend/thread policy. CPU controllers hide CUDA. Wrappers forward TERM/USR1, wait for their child and propagate its real exit status. `plan/status` remain read-only and distinguish planned, submitted, observed, committed, admitted and complete.

## 13. Required measurements and allocation calculation

Target the existing Tigris aarch64 interpreter `/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python` and source repository `/home/ryreu/atlas/Fresh_check`, one GH200, 12 CPUs, 128 GiB host allocation, two workers/four compute threads, subject to actual S2 compatibility/limits. No environment installation or SPORC port is included. Initial jobs request preparation 120 minutes/4 CPUs/16 GiB, benchmark 135 minutes/GPU resources above (2 hours 15 minutes, user-requested revision 2026-12-17), summary 15 minutes/4 CPUs/16 GiB and dispatch 30 minutes/2 CPUs/8 GiB. CPU phases hide CUDA. Later completion 30 minutes/2 CPUs/8 GiB and report 60 minutes/4 CPUs/32 GiB must also be feasible. The benchmark child limit of 7,200 seconds leaves at least 900 seconds for safe shutdown. The actual allocation deadline also accounts for startup time. Failure to finish required evidence blocks admission. All required workloads and checks remain mandatory.

Required later disposable candidate and untouched-reference probes use separate fresh states and matched authentic input fingerprints:

- **20 settling plus 4,200 measured complete training attempts**, windows `[1000,1000,1000,1000,200]`; settling is not LR warmup. Include fetch/transfer/forward/CE/backward/checkpoint replay/scaler/Ranger/synchronization and normal production health overhead. Record actual success/skip, LR, scaler and Lookahead histories.
- **Maximum-capacity arm:** the fixed synthetic generator, B=512,N=128, all valid counts 128, seed 128512101 and labels `b%10`, one frozen input batch, trimming disabled only in this probe,10 settling+40 measured full optimizer attempts. Do not promote wrapped padding to real particles. Authentic-stream timing remains mandatory. Include small/mixed-count and boundary numerical probes separately.
- FP32 continuous validation on 128,000 authentic validation events; finite evaluation of one authentic 100k-event validation file at batch 256, batch 512 inference capacity and synchronized batch-one latency. No independent test file or inventory.
- Three populated full-state writes/loads and selected-weight writes, worst time including copies/fsync/pointer/reclamation/authentication; cold process startup through imports/CUDA/loaders/first batch, replay rates over increasing complete prefixes and conservative projection of the largest required replay, prediction write/readback and full 5M global-metric cost in an isolated CPU process. Use the slowest measured replay window for planning and bound/check actual segment startup; do not claim that a complete million-batch replay was benchmarked if only rates were measured.
- A paired10+40 full audited/unaudited arm, from matching state/RNG/inputs: compare losses/all named gradients under frozen limits, exact RNG/BN-counter progression and substantive operator coverage; measure instrumentation overhead and peaks. Main4200 arms use the normal bounded health cadence, not full tensor tracing each attempt.

Measure CUDA peak **allocated and reserved** over full forward/backward/recompute/optimizer and inference paths, `allocated<=reserved`, both below 90% of actual device total. Include process-tree/cgroup host transient peaks and worker/metric processes, below 90% of host allocation, no OOM events or missing coverage. After graph/gradient release, settled live allocated memory may not grow by more than 64 MiB over four repeated observations. Post-step samples do not exclude transient peaks. Profile functional GEMMs and recomputation, reporting unsupported operations; a native-only auditor that never sees competitive coding is inadequate.

Preparation authenticates only train/validation files/entry counts and exact native YAML bytes, rejects generated adjacent auto-YAML overrides, and audits 4096 train plus 4096 validation events for finite native inputs/physical arithmetic. This is quality/domain verification, never model tuning or production optimizer exposure. Independent test stays sealed.

Define tau_a as the larger of slowest complete real-data window per attempt and max-length stress per-attempt time **plus measured fetch time**; tau_v is 128k-validation time, tau_r worst restart write, tau_w worst selected-weight write, tau_c cold entry, A repeated admission-audit cost and m planned continuations. Initial conservative full-training projection:

$$
T=1.30[10^6\tau_a+(500+10m)\tau_v+(1120+10m)\tau_r+
(51+m)\tau_w+(m+1)(\tau_c+A)+\sum_{j=1}^{m}T_{replay,j}].
$$

The bounds cover1000 periodic writes,100 pre/post scheduled-check writes, initial/final and segment entry/stop commits, and one interrupted-check retry per continuation. Verify actual maximum call counts with transaction simulation. For k segments use attempted boundaries `ceil(i*1e6/k)`, actual check counts/floor differences, periodic-write floor differences, and replay cost `a_start*tau_replay_train+2500*floor(a_start/20000)*tau_replay_val`. A conservative per-segment restart count is periodic boundaries plus twice its checks, two possible pending-check retry writes for a noninitial segment, and six entry/stop/publication writes; the global bound above exceeds that sum. Do not reset periodic/check clocks at segment boundaries.

Prefer one allocation if feasible; otherwise select the **smallest feasible finite chain, at most 9 segments/8 continuations**, all boundaries/requests frozen before dispatch. Each request includes the 1.30 margin plus at least 900 seconds or the worst measured safe-commit/shutdown cost, whichever is larger. Validate both sum of full requested times against the reviewed total ceiling and each request against live account/partition/QoS/walltime limits and `sbatch --test-only`. No guessed 480-hour clamp, smaller batch/dictionary, shortened scientific budget or detached route. If no authorized chain fits, fail admission.

Queue the bounded serial chain and its completion/evaluation/report tail exactly once. Successors may use `afterany` because an authenticated controlled checkpoint stop exits 75; they proceed only from that declared stop with valid committed state, or no-op if training is already complete. Unexpected failures/unknown allocations fail closed for reviewed recovery. Resume pending validation before another training attempt. Evaluation requests include the slower measured streaming/finite per-event work,50 chunk writes/readbacks, selected-state load, cold entry, full global metrics/audit and 1.30 margin plus shutdown reserve. Any finite evaluation continuation is separately bounded/frozen by file chunks; a timeout is not completion. Require AMP skip fraction below 5% in admission timing and production checkpoint windows, without extra attempts or scaler changes.

## 14. Bounded disk and immutable evidence

For P=2,327,478 reserve conservative populated limits `W=8P+2 MiB`=19.76 MiB per weights payload and `R=24P+16 MiB`=69.27 MiB per full restart. Measure actual complete serialization, including all 13 BN buffers, populated optimizer/cache/slow state, RNG, loader and bounded last-health. Do not estimate from an empty optimizer or omit atom parameters.

Reserve `4W+3R+5,000,000*48+256 MiB logs+64 MiB reports+8 GiB proofs+256 MiB source+4 GiB free reserve`, approximately **13.07 GiB**. The proof allowance is larger than the axial example to retain full raw states for repeated ordinary/overflow trajectories and actual-ROOT tails. It changes no existing campaign's budget. Two restart generations plus a write temporary and referenced/temporary selections must fit concurrently. Ten FP32 logits plus one int64 label consume48 bytes per event before bounded sidecars, in 50 file-sized validation chunks. Bind file identity/entry range in manifests rather than storing millions of Python event objects. Include chunk temporaries and metric workspaces in measured disk/host headroom.

Within the 8 GiB proof allowance, cap 96 raw full-state packets at 64 MiB each, three gradient packets at 48 MiB,16 forward packets at 256 KiB, one 128-MiB probe checkpoint and 256 MiB for other math/transcripts. Full-state packets include bounded sampled-health witnesses; store small-oracle/sample coding intermediates in the mathematical allowance, not whole-model dense intermediates inside every forward/gradient packet. Reuse authenticated shared weight/input objects instead of needless duplication. A proof schema must map every required trajectory point/comparison to its raw states; endpoint-only hashes cannot substitute for declared per-step bounds. Limits are upper bounds, not required filler. If required proof/populated payloads exceed a cap, revise the prospective budget and re-admit before production; do not delete required raw evidence to obtain a pass. Required evidence survives production dispatch.

Reuse shared official data in place: no ROOT copies, hidden-state caches, per-attempt tensor archives or checkpoint-per-validation-batch retention. Reclaim only authenticated owned unreferenced paths; preserve unrelated files and old campaigns. Check quota/free reserve before large writes. A storage failure cannot trigger destructive cleanup or silent evidence omission.

## 15. Stage-specific gates and fault injection

Each requirement is mandatory **at its stated stage** and blocks the indicated action. Testing completion/report gates belongs before production; actually satisfying final training/evaluation populations belongs afterward.

| Requirement | When / blocked action | Evidence and rejection cases |
| --- | --- | --- |
| Frozen science/input/source | S1 → software readiness; S2/S3 actual identity → submission/production | Exact CE-only recipe/task/seed/YAML, retained native mechanisms, transitive frozen closure; no test inventory/extra full task |
| Architecture/inventory | S1 and S3 → readiness/production | All 8 code FFNs, two real updates, independent synthesis, all 8 EV/State and heads, native class path, 2,327,478 params/293 tensors/13 mutable BNs |
| Finite values/gradients | S1 local and S3 queued preparation/GPU → readiness/production | Independent reconstruction/Gram, off-diagonal derivatives, threshold-boundary separation, all meaningful active routes, exact case/unit coverage |
| Native integration/masks | S1/S3 → readiness/production | Native scale/layout/in-place residual dtype/dropout/BN populations, wrap/trimmer/core permutation claims and zero invalid coding influence |
| Learning/AMP | S1 applicable local, S3 GH200 → readiness/production | Actual Ranger fixture improvement, raw all-route numerical arrays, true FP16 operator paths, finite gradients/scaler/skip policy; no identity-only evidence |
| Serialization/continuation | S1 populated local, S3 GPU/actual ROOT → readiness/production | Exact restore; capped later trajectories; all optimizer/RNG/private streams/BN/trimmer state; repeated restoration/overflow/Lookahead/LR boundaries |
| Transactions/storage software | S1 and authenticated S3 → readiness/production | Validation/selection/fsync/pointers, retention/quota/write failures, owned-path safety and no uncommitted metric |
| Submission/dispatch software | S1 and authenticated S3 → readiness/production | Initial prequeued dispatch, independent raw reconstruction, normal/failed/duplicate/partial/unknown/concurrent submissions, exactly one root |
| Completion/evaluation gate **software** | S1 and authenticated S3 → readiness/production | Reject incomplete/forged million-step/50-check histories, wrong selected identity, missing/duplicate/mixed prediction chunks |
| Actual remote preflight | S2 → initial submission | Actual interpreter/dependencies/source/storage/account/partition/QoS; feasible initial requests, not projected production proof |
| Actual benchmark evidence | S3 → automatic production | Correct owned queued preparation/GH200 accounting; required raw values, gradients, numerics, complete restart/health reconstructions |
| Actual capacity/cost | S3 → automatic production | Full 512×128 backward/recompute, allocated/reserved/host transient peaks, all timing/replay/I/O/metric windows, bounded measured production/evaluation plan within live/reviewed limits |
| Actual full training | S4 after production → evaluation | 1M canonical attempts, 50 committed scheduled checks/125k validation batches, coherent continuation/counters, full optimizer/BN/RNG bookkeeping and first-tie selected weights |
| Actual full evaluation | S5 after evaluation → completed reporting | Balanced 5M file/range coverage, matching chunks/checkpoint/source and global metric/tie definitions |

Inject failures before/after payload and parent fsync, restart/validation/selection pointer publication and reclamation, during validation, at attempt 1M before completion and during prediction-chunk publication. Cover corrupt latest/selected payloads, missing/perturbed mutable BN, rho/gamma/W, missing slow weights/cache/scaler/RNG/modes, altered LR/private stream/replay hashes, ignored true overflows, duplicate recomputation observations, disk-full/permission errors and symlinks/unrelated files.

Forge source/case/unit coverage, arrays/limits, stage accounting/resources, peak scopes and summary booleans; re-seal outer hashes where possible. Independent reconstructions must reject substantive errors, including fabricated feedback activity and missing full-program gradients. Test changed live limits, foreign/wrong allocations, omitted initial dispatch, simultaneous dispatch locks and acknowledgement ambiguity at every initial/production boundary. Slurm COMPLETED alone never passes admission or completion.

## 16. Evaluation, scientific interpretation and implementation acceptance

S4 authenticates the actual terminal restart and complete ordered attempt/continuation/check ledger, selected-checkpoint references and final full state. A short completed allocation or probe authority cannot unlock evaluation. Routine finite-file FP32 evaluation then covers all balanced **5M validation** events, using the same selected weights for accuracy, confusion information, explicit macro OVR/OVO AUC and the full signal/QCD rejection vector. S5 requires matching checkpoint/source/file ranges/labels/chunks before completed reporting; global metrics cannot be replaced by averages of file/shard ROCs.

Use signal-minus-QCD logits and native `ceil(eff*n_signal)` order statistic with inclusive ties. Main points: R50 for Hbb/Hcc/Hgg/H4q/Zqq/Wqq/Tbqq, R99 for Hqql, R99.5 for Tbl. Report achieved signal efficiency, accepted QCD counts, finite-sample uncertainty and whether signal-threshold uncertainty is included. Supplementary operating points must be predeclared identically. Zero survivors are not a precisely measured infinite rejection. Do not select a different checkpoint/channel/presentation after inspecting outcomes.

Full validation overlaps selection and is not independent test. Final 20M test evaluation needs a separately frozen authorized protocol; historical aggregate test use remains disclosed. No new test event, prediction payload or test-set tuning is part of development. Before claiming a matched improvement, audit a compatible completed one-GH200 full-LW reference for architecture/source, inputs/stream/preprocessing, initialization, full Ranger/LR, BN/AMP, attempts/checks and selected/evaluation identity. If unavailable, qualify historical/cross-runtime comparisons; do not automatically launch a new full reference. One seed does not establish reproducibility, and a candidate win alone does not identify off-diagonal competition as its cause.

Implementation order:

1. Freeze the exact primary/control equations, source/input identities, precision/initialization and parameter/buffer schemas. Implement independent small reconstruction/Gram/value/gradient references first.
2. Implement coding and raw transforms; verify threshold boundaries/masks/competition and native FFN insertion/residual dtypes. Assert all-eight/full-LW/class path and actual counts/retained initialization.
3. Add pure FFN checkpoints, bounded typed health/precision tracing, complete numerical banks and actual Ranger learning. Verify nonzero mechanisms, including populated or tagged nonzero State diagnostics.
4. Integrate continuous loaders, exact populated restart/skip/trajectory policy, transactional validation/selection, bounded retention, finite evaluation and completion/report rejection tests.
5. Build frozen source/authority/evidence/submission/status modules and wrappers; exercise raw-proof forgery, closed source imports and duplicate/partial/unknown submissions.
6. Declare **S1 benchmark queue-ready software** only after applicable local checks pass, listing actual aarch64/Slurm/storage, ROOT/GH200 precision/restart/memory/runtime evidence as explicitly pending remote gates.
7. Under later execution authorization perform S2 and submit the initial four-job chain. Preparation/benchmark establish S3; summary and the already-queued dispatcher independently authenticate and automatically queue exactly one measured candidate chain. Actual S4 gates evaluation and actual S5 gates completed reporting.

Report dead/collapsed/redundant codes, nearly unused learned feedback, threshold suppression of rare cues and class-wise tradeoffs as scientific findings. Report numerical/continuation/capacity/admission failures separately from completed model underperformance. No expected numerical gain is asserted. The frozen design requests no scientific-contract exception; inability to qualify under the unchanged recipe is a limitation to report, not permission to improve the training setup. Only this Markdown plan is delivered here.
