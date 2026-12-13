# Coupled scalar/four-vector replacement backbone

Design recorded 2026-12-11. **Planning only:** this document authorizes no implementation, training, submission, environment change or test-data access. It develops direction 1 of the [research overview](GEOMETRIC_FIELD_GRAPH_FOREST_OVERVIEW.md), using the complete [research handoff](ARCHITECTURE_RESEARCH_HANDOFF.md) and [locked comparison contract](LOCKED_JETCLASS_COMPARISON_CONTRACT.md). The contract governs any discrepancy. Repository inspection refers to commit `aa346970fcdc2661eb47effbcc424e6be5d69285`; a later implementation needs its own committed, dependency-complete snapshot.

## 1. Decision and scientific claim

Build one **L-GATr-slim-inspired architectural adaptation**, called `coupled_scalar_vector_observer_v1`. It replaces the entire State-EV backbone with twelve residual scalar/four-vector transformer blocks. Each constituent retains 128 ordinary channels and 32 learned four-vectors. Eight attention heads exchange both streams through shared attention weights. Explicit contractions send vector information into the ordinary-channel FFN, and ordinary-channel gates modulate the vector FFN. One jointly updated jet token supplies classification.

The unchanged reference is [full, noncompact, all-eight layerwise State-EV](model.py): **2,327,462 parameters**, standard relations, shared native pair stem, eight independent layerwise bias heads, rank-32 State-EV in all eight particle blocks, and both native class-attention blocks. The candidate contains none of those backbone modules. Benchmarking that reference briefly is permitted; a new full reference training is a separate authorization.

The hypothesis is that maintaining contextual geometric objects throughout depth makes useful mass, angular and multi-prong relationships easier to learn than repeatedly encoding them into ordinary channels and pair messages. Keeping every detector feature in the ordinary stream is essential: flavor, charge, PID and displacement evidence need not obey the same symmetry as momenta. Possible benefits for geometrically difficult QCD look-alikes do not imply benefits for every flavor or leptonic class. Losing the reference's effective pair-value machinery is a substantial scientific risk.

This is a representation experiment, not a width-only upgrade. The chosen model has **2,472,074 trainable and deployed parameters**, 6.21% more than the reference, but can cost considerably more computation. Twelve blocks provide repeated contextual geometry updates at a parameter scale close to the reference; this is a declared design choice, not a searched optimum. Engineering feasibility is plausible but unproved on GH200. Confidence in performance improvement is lower and remains a hypothesis.

Historical EV wins under the older small-data recipe are positive evidence for those experiments. The favorable historical full-LW comparison has an execution confound. Later prefixes are preliminary, several final outcomes are unknown, and admission failures concern engineering. None proves that State-EV has reached a ceiling or that previous geometric additions failed scientifically. The adaptive-frame experiment adds physical views to late State-EV; this proposal instead changes the latent representation and every backbone block.

## 2. Prior art, adaptations and novelty boundaries

[L-GATr](https://arxiv.org/html/2411.00446) represents features as spacetime multivectors and ordinary channels, with symmetry-breaking references where appropriate. Its JetClass experiment uses Lion and cosine scheduling, rather than this project's Ranger recipe. Its results motivate geometric representations, not a predicted win here.

[L-GATr-slim](https://arxiv.org/html/2512.17011) is the direct architectural precedent: scalar/vector channel mixing, contraction-based vector nonlinearities, scalar-plus-Minkowski attention and residual transformer blocks already exist. Its paper uses an absolute-Minkowski normalization contribution and reference axes. These ingredients are not our invention.

The [authors' implementation](https://raw.githubusercontent.com/heidelberg-hepml/lgatr/main/lgatr/layers/slim_layers.py) also informs the numerical design: shared-component vector dropout, minimum-FP32 vector linear/attention operations and additional head normalization are important implementation details. Its actual normalization and vector activation must be distinguished from the displayed paper equations. The current `main` source is a research reference, not a frozen dependency; record an immutable revision if later reproducing it. This plan specifies its own equations below and does not install or import `lgatr`.

[LorentzNet](https://arxiv.org/abs/2201.08187) supplies earlier Minkowski-attention scalar/vector message-passing precedent. Scalar-controlled vector updates and contraction-based scalar information are established ideas. [Virtues and Vices of Equivariant Transformers](https://arxiv.org/html/2608.02735) further shows that usefulness depends on the task and cost. Its comparisons use AdamW, warmup and cosine scheduling; they do not settle the Ranger comparison.

The strongest defensible contribution would be a controlled empirical finding about a detector-informed geometric replacement beyond full LW State-EV, supported by geometry and coupling controls. The direct bidirectional FFN coupling and observer-conditioned normalization below distinguish this implementation from a faithful slim reproduction, but neither is claimed as a first-ever operator. Running an existing representation with Ranger is not architectural novelty. A single completed seed can establish a promising candidate; it cannot establish reproducibility or isolate every architectural cause.

Material refinements to the overview are deliberate:

1. Use separate, positive observer-conditioned normalization rather than an absolute Minkowski self-product denominator. A large nearly null vector can have a tiny Minkowski norm.
2. Specify direct bidirectional FFN coupling and a vector-consuming final readout, rather than relying entirely on shared attention to couple the streams.
3. Retain all native information, including `pf_points`, and retain the absolute momentum scale after internal numerical conditioning.
4. Fix dimensions, initialization, precision and execution; do not borrow a published optimizer, warmup, pretrained checkpoint or quantization procedure.
5. Refine the Euclidean control to keep normalization fixed. Changing both the metric and its denominator would be a confounded experiment.

## 3. Frozen experiment and input boundary

| Item | Required setting |
| --- | --- |
| Candidate task | `COUPLED_SCALAR_VECTOR_RANGER`, seed 101, exactly one full candidate training |
| Data | Official 100M training pool; unchanged 5M validation release; no new independent-test access |
| Inputs | Native `pf_points [B,2,128]`, `pf_features [B,17,128]`, `pf_vectors [B,4,128]`, `pf_mask [B,1,128]` |
| Preprocessing | Exact [JetClass_full.yaml](../particle_transformer/data/JetClass/JetClass_full.yaml), feature transforms/clips, native retention/order, wrap padding and constant mask |
| Training | Global/local batch 512 on one GH200; 1,000,000 attempted updates; CE only |
| Validation | 50 checks after each 20,000 attempts; 1.28M events/check, 2,500 batches, one continuous validation iterator |
| Optimizer | Existing Weaver RAdam plus complete Lookahead wrapper; betas `(0.95,0.999)`, epsilon `1e-5`, weight decay 0, Lookahead every 6 successful updates with alpha 0.5 |
| LR | Existing `learning_rate(attempt_index, RECIPE)`; start `1e-3`, fifteen interval decays by `0.01**(1/15)` at intervals 35–49, first zero-index milestone 700,000; final `1e-5` |
| Precision | FP16 autocast, FP32 master parameters, GradScaler; declared sensitive reductions below; FP32 evaluation |
| Selection | Highest streaming validation accuracy, first exact tie; same selected checkpoint for every metric |
| Execution | Two loader workers, fetch step 0.01, continuous independent train/validation streams, TF32 off, cuDNN benchmarking off |

An AMP-skipped attempt consumes a training batch, advances the attempted-update schedule and counts toward one million. Lookahead and RAdam successful-step counters advance only when the optimizer actually steps. There is no clipping, warmup, LR multiplier, alternate optimizer, label smoothing, auxiliary loss, extra view, class weighting, pretraining, ensemble or extra optimization exposure. The reference retains its native BatchNorm; the replacement's RMS normalization is an architectural choice. Do not copy historical multi-seed/paired-control task defaults or the misleading inherited `pair_bias='shared'` candidate metadata. Record candidate pair bias as absent and reference bias as layerwise.

Only the four authorized tensors enter `forward(points, features, vectors, mask) -> logits [B,10]`. No observer branches, unprocessed tracking fields, labels, reconstructed truth, additional particles or event memory enter the model. The scalar feature route includes all 17 processed features; displacement and its uncertainties remain ordinary numbers, never momentum coordinates. `pf_points` is concatenated with those features, even where information is redundant. No preprocessing inversion or new standardization is fitted.

Use the pinned native SequenceTrimmer once, on concatenated `[B,19,N]` ordinary inputs, together with vectors and mask. Thus all channels share its exact permutation and truncation. Preserve its enabled flag, train/eval behavior, first-five-call counter and random draws; do not implement a second trimmer. Adding the jet token happens afterward. Production retains native trimming. Tests can disable trimming explicitly. The core supports arbitrary valid-mask positions; wrapped copies never count as real constituents.

## 4. Representation, input conditioning and symmetry

Internally reorder the supplied `(px,py,pz,E)` to `(E,px,py,pz)`. Write

$$
\eta=\mathrm{diag}(1,-1,-1,-1),\qquad
\langle a,b\rangle_\eta=a^T\eta b.
$$

Use fixed laboratory time and beam references `u=(1,0,0,0)` and `z=(0,0,0,1)`. They are constant representation choices, not new measurements. Keep metric and references as validated buffers; they are never learned. For a unit future timelike observer define

$$
\|v\|_u^2=2\langle u,v\rangle_\eta^2-\langle v,v\rangle_\eta.
$$

This is positive definite; in the deployed laboratory frame it is simply `E²+px²+py²+pz²`. Compute that direct sum there, avoiding a subtraction of large Minkowski terms. General-observer expressions are needed only for mathematical transformation tests.

After trimming, for `n` valid constituents, set

$$
t_i=p_i/(20\,\mathrm{GeV}),\quad
a=\sqrt{1+n^{-1}\sum_{i\,\mathrm{valid}}\|t_i\|_u^2},\quad
q_i=t_i/a.
$$

Perform this small `O(BN)` input calculation, including the valid mean of `q_i`, in FP64, then store conditioned sources and `log(a)` in FP32. The scale is smooth, at least one, and gives `mean_i ||q_i||²_u < 1`; each constituent norm is at most `sqrt(n)`. Supplying `log(a)` to the jet token preserves the common absolute scale in the mathematical representation. This is internal model conditioning derived from existing vectors, not a change to the native input pipeline. It avoids overflow for very large finite momenta without clipping or rescaling detector features. Finite-precision input rounding remains unavoidable.

Mask before arithmetic using selection/`where`, not multiplication of NaNs by zero. Reject empty jets and nonfinite valid native inputs; do not silently drop events, repair energies or substitute reference predictions. Inactive padded values must not affect the core, but this does not authorize nonfinite public inputs in production. Zero momenta are legal. Finite negative-energy or spacelike vectors are mathematically defined inputs here; no timelike-composite repair is applied. Learned vector banks can be spacelike, null or negative-energy and are not physical particles or inferred shower ancestors.

The vector initialization, channel mixing, shared-component dropout, Minkowski contractions, scalar gates and normalization are equivariant under **joint** transformations of vectors and references, provided ordinary channels are held fixed as formal trivial representations. The same is true of input `a` under that joint action. This is a conditional algebraic statement. Processed momentum features, angular coordinates and detector measurements do not physically remain invariant under an arbitrary boost. Holding laboratory references fixed further breaks boost symmetry; the references alone preserve rotations about the beam. Consequently the complete deployed detector-informed classifier has **no blanket physical Lorentz-invariance guarantee**. Synthetic joint-action tests must never be presented as proof of invariance for physically transformed detector records.

## 5. Complete model computation

Let `T=n_padded+1 <=129` after trimming, with jet token at index 0. Internal arrays are `S [B,T,128]`, `V [B,T,32,4]`, and boolean validity `M [B,T]`. The jet token is always valid. Vector channel maps act identically on all four components; a vector bias is forbidden. Invalid particle states are zeroed at entry and after every residual update.

### 5.1 Embeddings and initial vector banks

For each retained constituent, concatenate its 17 processed features and two points in YAML order, then apply biased `19 ->128`, exact GELU, biased `128 ->128`. There is no input dropout or additional input normalization.

The ordinary jet state is a learned 128-vector plus bias-free `Linear(2,128)` of `[n/128, log(a)]`; the learned token already provides the constant offset. Its vector sources are `(mean_valid(q_i),u,z)`. Each constituent's vector sources are `(q_i,u,z)`. A single bias-free learned `W_in [32,3]`, shared by constituent and jet tokens, maps the three sources to 32 vector channels:

$$
V_{i,c}^{(0)}=W_{c1}q_i+W_{c2}u+W_{c3}z.
$$

Use the mean in the global source to avoid a magnitude proportional to multiplicity; multiplicity is explicitly available in the ordinary jet state. Global and particle tokens have no positional embedding. Their roles differ through their initialization only.

### 5.2 Separate normalization

For scalar width `d` and vector-channel width `c`, define per-token normalizations

$$
N_s(s)_r=\gamma_{s,r}s_r\big/\sqrt{d^{-1}\sum_r s_r^2+\epsilon},
$$
$$
N_v(V)_c=\gamma_{v,c}V_c\big/\sqrt{(4c)^{-1}\sum_c\|V_c\|_u^2+\epsilon},
\qquad\epsilon=10^{-5}.
$$

Each vector gain is shared across its four components. There is no normalization bias and no componentwise vector nonlinearity. Two independent affine normalization pairs appear per block, before attention and before the FFN. One final affine pair normalizes the classifier token. These denominators cannot vanish for a null vector with large components. They intentionally use the observer and differ from slim's joint indefinite normalization. Gains are unconstrained learned parameters; normalization is not a proof that residual states or gains cannot grow.

### 5.3 Shared scalar/vector attention

From the first normalized states, bias-free maps produce scalar Q/K/values `128 ->384` and vector Q/K/values `32 ->96`. Reshape to eight heads, each with 16 scalar channels and four vector channels: `[B,8,T,16]` and `[B,8,T,4,4]` for each of Q, K and values.

Apply **additional non-affine** `N_s,N_v` separately to Q, K and values within each head, using widths 16 and 4 and the same epsilon. These normalizers have no parameters. In the lab frame each normalized scalar or flattened vector part has squared Euclidean norm at most 16. Thus the following unmasked logit has magnitude at most `sqrt(32)` up to rounding:

$$
\ell_{hij}=\frac{Q^s_{hi}\!\cdot K^s_{hj}
+\sum_{c=1}^{4}\langle Q^v_{hic},K^v_{hjc}\rangle_\eta}{\sqrt{32}}.
$$

There is no learned temperature, relative-position bias or pair stem. Mask invalid keys with negative infinity; every row has the valid jet key, preventing an all-masked softmax. Compute FP32 softmax over keys. Draw attention dropout at probability 0.1 once per `[B,head,query,key]` weight and use **that same realization** for both scalar and vector value sums. Scalar and vector messages are weighted sums of their respective values, not separate attentions. Dropout is off for evaluation.

Concatenate heads; project scalar output by biased `128 ->128`, vector output by bias-free `32 ->32`. Apply output dropout 0.1: independently per scalar channel, and once per vector channel shared over its four components. Add to both residual streams with fixed `alpha=1/sqrt(24)`. No residual branch is initialized to zero, detached, cached across forwards or conditionally bypassed.

### 5.4 Explicitly coupled FFN

Apply the second normalization pair to the post-attention states. Biased `U_s,G_s:128 ->256` produce ordinary hidden activations. Bias-free `A_v,B_v,C_v:32 ->64` act on vector channels. Form 64 contraction channels

$$
t_c=\operatorname{asinh}\!\left(\tfrac12\langle (A_vV)_c,(B_vV)_c\rangle_\eta\right).
$$

With bias-free `P_t:64 ->256` and biased `D_s:128 ->64`, use

$$
H_s=\operatorname{GELU}(U_sS+P_tt)\odot G_sS,
\qquad
(H_v)_c=2\operatorname{sigmoid}((D_sS)_c+t_c)\,(C_vV)_c.
$$

Here map notation includes the declared biases. `P_t` has no bias because `U_s` already supplies the additive offset before GELU. `asinh` compresses large signed contractions without losing their sign; the vector multiplier lies between zero and two. `P_t` is the explicit vector-to-ordinary route, and `D_s` is the ordinary-to-vector route. Neither is an auxiliary objective. Project `256 ->128` with scalar bias and `64 ->32` without vector bias, then output dropout 0.1 with the same component-sharing rule. Add with the same fixed alpha and reapply the particle mask. The two residual sublayers together use the declared depth scale; there is no LayerScale, learned residual gate or optimizer-specific adjustment.

### 5.5 Readout and information flow

After block 12, normalize the jet token with the final affine pair. Concatenate its 128 ordinary channels with 96 vector-derived numbers:

$$
r_c=\left[\operatorname{asinh}\langle u,V_c\rangle_\eta,
\operatorname{asinh}\langle z,V_c\rangle_\eta,
\operatorname{asinh}(\tfrac12\langle V_c,V_c\rangle_\eta)\right].
$$

Apply biased `224 ->128`, exact GELU, biased `128 ->10`; return logits in the contract class order. There is no classifier dropout or separate class-attention stack. Consuming the final vector stream avoids making the last vector FFN a dead tail. CE uses `logits.float()`.

Every block updates the jet and constituent tokens together. Pair relationships enter via learned-vector Q/K contractions, and nonlinear contextual vectors propagate through depth. There are no explicit native pair-value messages, pair-state tensors or additional pair losses. This is a deliberate replacement of that representation, not a claim that those messages were unnecessary in the reference. PID/displacement can influence geometry through gates and attention; geometry can influence the ordinary classification route through contractions and shared attention. A model that ignores either route remains a possible learned outcome, to be investigated rather than ruled out by naming the architecture.

### 5.6 Initialization and exact inventory

Initialize every linear weight with Xavier uniform, gain 1; initialize all scalar biases to zero, all affine norm gains to one, and the learned jet token from `Normal(0,0.02)`. Iterate parameters in lexicographic fully qualified name order with a dedicated CPU generator seeded 101; only random initializers consume it. Use vector-channel fan-in/fan-out, without counting the four shared components. QKV weights are the specified fused maps; the three FFN vector maps are independently initialized maps. Constructor RNG consumption must not silently define a different initializer. Record initial tensor hashes and ordered Ranger parameter inventory. Reseed global training RNG after loader construction as in the existing fresh-run engine; initialization and training RNG policy are separately recorded. No donor weights or zero-output native-identity initializer is used.

| Component | Parameter calculation | Count |
| --- | --- | ---: |
| Particle scalar embedding | `(19*128+128)+(128*128+128)` | 19,072 |
| Jet ordinary initialization | `128+2*128` | 384 |
| Initial vector map | `3*32` | 96 |
| Attention, per block | `128*384+32*96+(128*128+128)+32*32` | 69,760 |
| FFN, per block | `2*(128*256+256)+3*32*64+64*256+(128*64+64)+(256*128+128)+64*32` | 131,776 |
| Norms, per block | `2*(128+32)` | 320 |
| Twelve blocks | `12*201856` | 2,422,272 |
| Final normalization | `128+32` | 160 |
| Classifier | `(224*128+128)+(128*10+10)` | 30,090 |
| **Total** | `19552+2422272+160+30090` | **2,472,074** |

All parameters are trainable and used by deployment. Fixed buffers do not count as parameters. The implementation must derive and assert these totals from its actual inventory, not merely copy the constant. Use one ordered Ranger parameter group with unchanged hyperparameters.

## 6. Precision, finite computation and memory execution

| Operation | Training computation | Evaluation |
| --- | --- | --- |
| Raw input scale and mean-source reduction | FP64; cast conditioned sources to FP32 | Same declared input reduction |
| Scalar linear maps, including `P_t`, `D_s`, embeddings and classifier | FP16 autocast, FP32 masters | FP32 |
| Component-shared vector channel contractions | Explicit FP32 | FP32 |
| Normalization, vector products, `asinh`, gate nonlinearities/products, scalar GLU product | FP32 | FP32 |
| Attention logits, softmax, dropout-weighted scalar/vector sums, residual additions | FP32 | FP32 |
| CE and optimizer state | FP32 CE; native GradScaler/Ranger behavior | No optimizer |

Vector channel contractions are declared sensitive new reductions: their results feed cancellation-prone indefinite products. This minimum-FP32 choice also has author-code precedent. It is a scoped use of the contract's sensitive-reduction allowance, not all-FP32 training. Verify actual scalar GEMMs are FP16 under AMP. Do not silently choose BF16, TF32, FP64 learned-vector banks or whole-model FP32 as a rescue. Double-precision mathematical tests must preserve FP64 inputs/weights rather than unconditionally calling `.float()` inside primitives.

FP32 reduces, but does not eliminate, Minkowski cancellation. Compare contractions of rounded FP32 operands against an independent FP64 product sum, using an absolute forward-error scale based on `sum |a_mu*b_mu|`, not relative error to a nearly zero answer. Do not clamp negative self-products, take an unjustified square root, or replace cancellation-sensitive output with a physical mass. Near-null vectors are valid. Check finiteness before nonlinearities that could conceal infinities. No gradient clipping, `nan_to_num`, silent branch removal or alternate normalization fallback is permitted.

Use ordinary eager PyTorch initially, with no new CUDA extension, `torch.compile`, flash-attention package or environment installation. Calculate manual FP32 attention in query chunks of 32, attending to all `T` keys. Five chunks are needed at maximum length. This limits each temporary score tile; it does not imply autograd retains only one tile across a block. No `[B,T,T,feature]` pair tensor is needed. Draw dropout masks with FP32 uniform draws and inverted keep scaling, in increasing attention-chunk order, then attention-output scalar/vector order, then FFN-output scalar/vector order. Mask draws include padded positions; vector masks have a singleton component dimension. Dense oracles receive those masks explicitly, since a single dense RNG call need not match several chunked calls. A faster kernel would need full output/gradient/RNG and precision evidence before replacing this frozen execution.

Checkpoint each of the twelve complete blocks with non-reentrant activation checkpointing and RNG preservation. Trimming, input construction and the final classifier remain outside checkpoint recomputation. Pass states, validity and references explicitly; no mutable forward cache, module counter or loader action inside a checkpointed block. Record detached diagnostics only on the original forward, never twice during backward recomputation. Checkpoint-enabled and eager versions must agree with fixed explicit dropout masks; checkpoint-enabled uninterrupted/resumed paths must also preserve actual RNG behavior. Two outstanding forwards followed by backward must work without cross-graph state.

Monitor, in bounded detached summaries: norm denominators/gains, observer norms, component maxima, signed self-products, contraction cancellation scales, gate saturation, attention entropy and attention mass assigned to jet/particle tokens, pre-dropout row sums, residual-to-update ratios, per-route gradient norms, scaler/skips and vector/readout contributions. Masked keys have zero probability; normalized head squared norms are at most `16+1e-4`; unmasked logits must satisfy the analytical bound with `1e-4` slack; FP32 pre-dropout row sums agree with one within `1e-5`. Do not apply those row-sum checks after dropout. Production nonfinite forward/state is fatal; nonfinite gradients follow native GradScaler skip accounting, with excessive skips fatal. Encode nonfinite-gradient observations as explicit flags/counts and null magnitudes, never JSON NaNs or a false finite-health claim. Saturation counts and learned gain growth are observations, not an invented efficacy score or a permission to tune LR.

## 7. Correctness and trainability evidence

Create an independent test reference rather than comparing against native ParT logits. It must implement four-component sums, positive norms, normalizations, masked attention and FFN/readout using explicit small loops and dense, unchunked FP64 operations without importing production contraction, normalization or attention helpers. Share only copied parameter values and declared fixtures. Compare both forward values and parameter/input derivatives; autograd against the same production graph alone is insufficient.

Freeze fixtures and tolerance tables before remote benchmarking:

| Comparison | Initial required bound |
| --- | --- |
| FP64 independent forward | `rtol=1e-8, atol=1e-10` |
| FP64 independent gradients | `rtol=1e-7, atol=1e-9` |
| FP32 production vs FP64 reference on well-scaled fixtures | Forward `2e-5/2e-6`; gradients `2e-4/2e-5` for rtol/atol |
| Actual AMP vs FP32 execution on well-scaled fixtures | Forward `2e-3/2e-3`; gradients `1e-2/1e-3` |
| Recomputed short training states | Elementwise `abs(delta) <= min(1e-4,1e-5+1e-4*abs(reference))` |
| Recomputed CE | `abs(delta) <= min(2e-4,1e-4+1e-5*abs(reference))` |

**Approved numerical-admission amendment, December 12, 2026:** the table records
the original componentwise policy. For fresh version-2 scalar/vector campaigns,
only cross-precision AMP **parameter gradients** instead require
`||g_AMP-g_ref||_2 <= 0.001 + 0.01*||g_ref||_2`, separately for every tensor and
packed Q/K/V slice, versus both actual FP32 and independent FP64. Retain the
original failed coordinate witnesses. Bound raw packets, not scalar green
flags, support independent summary/dispatcher reconstruction. All independent
FP32/FP64, AMP-forward, same-precision checkpoint/DDP and continuation bounds
remain blocking and unchanged. The architecture, arithmetic and training recipe
are unchanged. Existing frozen campaigns keep their original rules. See the
[approved scope, evidence and remaining remote gates](../part_ev_scalar_vector_sporc/AMP_GRADIENT_ADMISSION_REVIEW.md).

Near-cancellation fixtures additionally use the contraction-specific absolute product-sum envelope, with the exact evaluated FP32 operands retained in a tiny bounded fixture. They do not grant a looser bound for all model outputs. Publish every failed path and maximum tolerance ratio; do not stop comparison at the first harmless diagnostic difference. Tolerance changes require a documented numerical justification and renewed evidence, never a post-hoc green flag.

Required tests:

1. **Primitive algebra and derivatives.** Sign/order tests for `(E,px,py,pz)`, diagonal and cross contractions, Euclidean-vs-Minkowski distinction, vector channel mixing without bias, observer positivity and norms at zero/null/spacelike inputs. FP64 gradcheck and central directional finite differences through contractions, norms, input scaling, gates, attention and a complete tiny-width block/readout. Gradcheck starts with step `1e-6`, `rtol=1e-3`, `atol=1e-5`; independently computed analytic-gradient comparisons retain the tighter table bounds. Directional checks use steps `1e-4,1e-5,1e-6` and report convergence rather than accepting a single favorable step. Use nonzero parameters, both contraction signs, and values away from finite-difference singular conditioning. Norm epsilon remains the specified epsilon.
2. **Transformation tests.** Generate proper Lorentz matrices and verify `Lambda.T*eta*Lambda=eta`. Apply rotations and moderate boosts, including rapidities up to magnitude 2, jointly to vectors, `u` and `z`, keeping ordinary metadata fixed. Test input scaling, each vector operation and coupled block, and invariant contractions/readout under this formal action with dropout disabled or supplied identical masks. The diagnostic core accepts transformed references and uses the general-observer equation; deployment still enforces the fixed lab buffers. Verify the deployed lab fast norm equals that general-observer formula before transformation. Also show fixed-reference boosts are not asserted invariant. These synthetic tests are not data augmentation.
3. **Set and mask behavior.** Permutations with trimming/dropout disabled; particle-state equivariance and logit invariance; mask holes and wrap copies; batch independence; `n=1,2,17,65,97,128`; zero momentum, duplicate constituents and collinear jets. Duplicates are real separate entries: test permutation consistency, not a false invariance to duplicating the jet. With explicit count/mean definitions, test expected changes when adding a constituent. Masked-core gradients are zero.
4. **Extreme numerical fixtures.** Nearly null large components, exact null/spacelike learned vectors, zero banks, very small momenta, finite raw vectors up to `1e30` before input scaling, both signs of contractions, and unequal multiplicities. This extreme promise concerns vector conditioning, not arbitrary `1e30` ordinary detector features entering FP16 GEMMs. Empty jets and valid NaNs/Infs fail descriptively. Test vector growth and learned gain growth for diagnosed failure rather than silent clipping.
5. **Active whole-model coupling.** On diverse fixtures, record nonzero finite gradients and parameter changes for every intended tensor, including all twelve vector Q/K/value maps, vector FFNs, scalar Q/K maps, `P_t`, `D_s`, norm gains, token, embeddings and readout. Test perturbation/Jacobian paths `detector S -> vector update`, `V -> ordinary update`, and the final vector readout. Compare stopped cross-route diagnostic versions at fixed weights to establish the routes are active; these are correctness probes, not trained controls. Do not require every element to have nonzero gradient on every fixture; require tensor-level coverage over the frozen fixture union. No omitted expected tensors or permanent dead tail is accepted.
6. **Full execution gradients.** Dense independent/eager and query-chunked/checkpointed model comparisons, two outstanding graphs, backward recomputation, padding and mixed lengths. Parameter-gradient checks and input-gradient checks target the already-trimmed core: native trimming performs transformations under `no_grad`, so the public wrapper is not an appropriate general differentiable-input oracle. Separately verify its exact native outputs, counter, mask and RNG behavior.
7. **Actual learning.** A disposable full-depth model with actual Ranger, the locked starting LR, dropout and CE must complete 16 successful updates in at most 64 attempts, crossing two Lookahead synchronizations. Use a frozen small, learnable synthetic ten-class fixture; require finite updates, tensor coverage, and lower mean CE over the last four successful updates than the first four. Also run an actual allocated-GPU FP16/scaler version. No donor state enters production. This is a trainability gate, not generalization evidence or a production hyperparameter search.
8. **Skip accounting.** Deliberately inject an unscaled-gradient overflow in a disposable trial. The attempt/data cursor and scheduler advance; RAdam moments, successful-step count and Lookahead slow weights do not; scaler changes as expected. Separately inject a nonfinite forward and require a fatal error without publishing a selected checkpoint. Evaluate real skips without compensating extra attempts.

Use input hashes for real train/validation continuation probes. CPU stubs and reduced-batch tests establish logic only. They cannot establish GH200 AMP behavior, batch-512 capacity, throughput or scheduler compatibility.

## 8. Repository integration and interfaces

Create a new `part_ev_scalar_vector/` package and independent `checkpoints/part_ev_scalar_vector/<new-run-id>/` namespace. Do not modify existing campaign code, authorities, outputs or environments. Proposed files are a map for later implementation, not files created by this document.

| Proposed files | Responsibility and concrete reuse/adaptation |
| --- | --- |
| `config.py` | Torch-free science/execution schemas, the single candidate task, exact count, recipe specialization, tolerances, bounds and source allowlist. Reuse `RECIPE` and `learning_rate`, not `TASKS`, `SEEDS` or alternate recipes from `part_ev_fullscale/protocol.py`. |
| `geometry.py`, `norm.py`, `attention.py`, `block.py`, `model.py` | Implement the equations, native trimmer wrapper, named inventory and raw-logit interface. Standalone modules; no `__class__` mutation, native MHA subclass or hidden `.mod.use_amp` dependency. |
| `oracle.py`, `fixtures.py`, `verification.py` | Independent dense reference, frozen scalar/vector fixtures, whole-model and learning evidence. No imports from production math in the oracle. |
| `precision.py`, `observations.py`, `diagnostics.py` | Explicit dtype scopes and functional-linear audit; bounded health records, process-tree/cgroup peaks and profiling. Replace native-name exceptions from existing precision audits. |
| `runtime.py` | One-GPU setup, CE/scaler/Ranger step, exact attempt accounting, signal/deadline handling and replay. Reuse `part_ev_fullscale/optimizer.py` unchanged. Reference benchmark uses its native precision adapter separately. |
| `restart.py`, `retention.py`, `engine.py` | Adapt complete snapshots, two-generation retention, continuous-stream training, transactional validation and completion. Base semantics on `part_ev_class_template`, not its model-specific assumptions. |
| `protocol.py`, `evidence.py`, `benchmark.py` | Immutable closure/data/environment authority; actual raw tests and timing; independent summary and raw-evidence admission. Incorporate stronger owned-allocation validation from `part_ev_covariance`. |
| `metrics.py`, `submission.py`, `status.py` | Native metric conventions, duplicate-safe Slurm orchestration, honest read-only status and explicit recovery. |
| `scripts/submit_part_ev_scalar_vector.py`, `scripts/run_part_ev_scalar_vector.py` | Read-only `plan` and phase dispatcher; pipeline/benchmark/status/reconcile/reviewed-resume interfaces modeled on the hardened Tigris scripts. |
| `sbatch/submit_part_ev_scalar_vector.sh`, `sbatch/run_part_ev_scalar_vector.sh` | Pinned interpreter, snapshot verification, CPU/GPU phase separation, signal handling and controlled environment. |
| `tests/test_part_ev_scalar_vector_*.py` | Math, model, precision, restart, engine, metrics, protocol, evidence/admission, benchmark, launcher and failure-injection coverage. |

Reuse [fullscale data streams](../part_ev_fullscale/data.py), seed/capture/atomic-save primitives in [checkpoint.py](../part_ev_fullscale/checkpoint.py), [native metric math](../part_ev_fullscale/metrics.py), and the finite per-file validation loader/fingerprint from [screen/data.py](../part_ev_screen/data.py), with the new run authority. Preparation uses train/validation membership and content checks only, verifies native YAML bytes and file entry counts, and records a bounded real-input quality audit before model arithmetic; unreadable or unexpectedly changed files fail rather than being skipped. Imported helper dependencies belong in the frozen source closure. Do not blindly import a historical engine that imports another campaign's `TASK`, schema, path or precision policy.

`build_model(seed=101, trim=True, checkpointed=True, query_chunk=32)` must expose a deterministic ordered inventory and validated fixed buffers. `forward_core(S_inputs,p,m)` supports differentiation/tests after trimming. `deployment()` records the whole architecture and dtypes. Eager/chunk variants are test interfaces; production cannot silently choose a cheaper variant. Module training flags and trimmer flags/counter are explicit restart fields; replace old `model.mod.use_amp` fields with this model's precision policy.

Audit these existing assumptions explicitly:

| Existing admission assumption | Replacement evidence |
| --- | --- |
| Native-ParT initial-logit identity | Independent complete-model values/gradients and immutable fresh initialization |
| Exact reference parameter-name/order inclusion | Exact replacement inventory and derived 2,472,074 count; separate untouched reference inventory |
| Eight native MHA calls, 32 State-EV tensors, layerwise bias heads | Twelve complete scalar/vector blocks, one shared attention per block, every intended route's gradients |
| Zero output initializer retains native logits | Nonzero active residual computation and actual Ranger learning from fresh initialization |
| Native BN updates and `.mod.use_amp` | Declared RMS model, explicit scalar AMP/vector reduction trace and complete mode manifest |
| Native maximum attention length 128 | Candidate maximum length 129 including the jet token; 128 constituents retained |

These changes remove inappropriate assumptions, not substantive checks. Keep raw numerical checks, exact full state, ownership authentication, resource measurements and independent dispatch review.

## 9. Complete restart and transactional selection

A restart payload contains: schema/science/source/data/environment/run authority; ordered model parameters and every buffer; fixed-buffer values checked against the declared constants; full Ranger inner RAdam state, ten-entry cache, per-parameter moments/steps, all Lookahead slow weights/counter; full GradScaler state; Python, NumPy, CPU and CUDA RNG; every module mode; trimmer enabled flag/counter; loader private generators; split seed/shard/file identity and deterministic cursor; attempted/successful/skipped counts; consumed train/validation batches; validation phase, checks and selected-checkpoint references/hashes. No gradients or autograd graph are serialized. A committed boundary is between attempts with no pending optimizer action.

Enforce `attempts=successful+skipped=train_batches_consumed`, `lookahead_counter=successful % 6`, and `validation_batches_consumed=2500*committed_checks`. At most the current scheduled check can be pending. Check exact parameter-to-optimizer ordering, all populated moments, buffer inventories and scalar types. Never restore production from selected inference weights.

Reconstruct the same two continuous loaders at epoch zero using the unchanged worker-seed construction and file membership. Replay the recorded number of train and validation batches **without model forwards, backward or optimizer steps**. Check private generators and subsequent raw batch fingerprints. Restore saved global RNG and module/trimmer state after construction/replay, so replay cannot consume the training dropout/trimming stream. Do not save only a Python iterator index or assume prefetch buffers survive restart. Record replay time and input reads; do not duplicate ROOT data into a run directory.

At a scheduled validation boundary:

1. Commit the complete post-attempt state as `validation_pending`, with the pre-validation cursor and RNG.
2. Evaluate the next 2,500 continuous validation batches in FP32. No training update or training-loader advancement occurs.
3. Write any strictly improving selected inference weights and a complete check record to owned temporary files, flush/fsync and atomically publish them.
4. Publish a new restart generation referencing those exact objects, the post-validation cursor/RNG/modes, committed check count and first-tie selection state. Only its pointer commit makes the validation/selection visible.
5. Reclaim only unreferenced owned objects. An interruption before the pointer commit retries the validation from the pre-validation snapshot; it never retains a metric from a different cursor or trains through an uncommitted check.

Write periodic full restart state every 1,000 attempts, before/after validation, at initial/final boundaries and at a controlled stop. Keep two committed restart generations with one temporary write. Atomically replace a small index after the payload and referenced objects are durable, then reclaim. Retain selected weights referenced by either generation plus the final selected deployment file; do not archive every interval's full optimizer state. A corrupt latest generation is fatal by default; an explicitly reviewed previous-generation fallback records the rollback. Never silently choose whichever checkpoint loads.

Distinguish two verdicts:

- **Exact serialization/immediate restoration:** types, keys, shapes, dtypes, all tensors, RNG, modes, optimizer, scaler, health records and bookkeeping are exact. Perturbing one stored float fails this test.
- **Recomputed trajectory:** compare full numerical model/moment/slow state and CE under the stated bounds, while data hashes, RNG/private generators, LR, attempts, skips, scaler evolution, trimmer/modes and discrete training state remain exact. Health metrics must independently pass their substantive checks on both paths. Floating health extrema and discontinuous saturation counts are separately typed observations, compared with raw numerical differences and threshold-crossing evidence; no name-based blanket exemption is permitted.

After the 16 successful learning updates, test twelve further updates with a split after three: Lookahead then synchronizes both before and after the disk boundary, at successful updates 18 and 24. Test uninterrupted repeat, disk-restored continuation and restored repeat separately. Include real ROOT next-batch and validation-boundary probes. Report fresh-from-seed repeatability separately from restored continuation. The [covariance correction](../part_ev_readouts_sporc/COVARIANCE_CONTINUATION_POLICY.md) motivates this distinction but is explicitly SPORC-scoped: its historical correction does not automatically amend Tigris authority, and unresolved fresh-run moment differences are not relabeled passing.

After an unexpected hard kill, discard the uncommitted tail and recover the canonical trajectory from the last authoritative generation. Never merge uncommitted metrics or optimizer state into it. Record lost/recomputed work separately; loader replay itself must perform no optimization. Controlled allocation stops should commit the latest boundary to avoid that loss. Schedule indices resume from the committed attempted count with no warmup/reset.

## 10. Tigris pipeline, authority and automatic dispatch

Target `/home/ryreu/atlas/Fresh_check` with `/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python`, Linux aarch64, exactly one GH200. Initial GPU requests use 12 CPUs, 128 GiB host RAM, two workers and four compute threads, subject to verified site syntax/limits. CPU controllers do not request or initialize a GPU; metric reporting uses a separate CPU process with measured memory. SPORC's x86 environment, distributed trimming and SyncBatchNorm semantics are different. No SPORC port or RC environment modification is part of this plan.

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

After S1 software verification and S2 remote submission preflight, the later single `pipeline` submission must freeze source/authority and queue **all four initial jobs**:

`prepare -> benchmark -> summary/admission -> dispatch`

Prepare/benchmark are `afterok`; summary is `afterany` of benchmark so failures are reported, but exits nonzero on incomplete or failed S3 pre-production evidence; dispatch is `afterok` of summary. Dispatch must already be queued alongside this chain. `auto_production` is explicit authority for the one candidate only. No second manual command is needed after successful admission.

Dispatch independently reopens and validates authenticated preparation, data/source/environment manifests, raw benchmark evidence, required case coverage and numeric limits. It verifies the recorded prepare/benchmark allocations through Slurm accounting: owner, account, partition, phase-specific resources (no GPU for preparation, one GH200 for benchmark), commands, paths, dependencies, job identities and completed exit status must match. A Slurm `COMPLETED` label alone or a saved editable green summary never authorizes training. Missing accounting or an unknown submission blocks dispatch.

Only after S3 production admission does it atomically seal production authority and submit exactly one candidate chain:

`train -> completion gate -> full-validation evaluate -> report`

After production, the S4 CPU completion gate audits the authoritative final restart, exactly 1,000,000 attempts, 50 committed checks at the correct boundaries, 125,000 consumed validation batches, coherent optimizer/cursors and selected-checkpoint provenance. Evaluation also repeats that audit. A scheduler-successful shortened run cannot pass. Testing rejection of incomplete/forged fixtures belongs to pre-production software verification; satisfying this gate on the actual run belongs here. At S5, authenticate the complete required evaluation population and prediction chunks against that selected checkpoint before publishing completed final results. Benchmark/learning/control-timing states are never reused for production; production is a new seed-101 initialization.

Before any `sbatch`, persist a durable submission intent with exact request, dependency, run/source authority and phase. Record the acknowledged job ID only after a strictly parsed response. A timeout, empty reply or malformed response creates an **unknown** intent: do not retry automatically or infer absence from `squeue`. Reconcile against `scontrol`/`sacct` and exact ownership/command/log paths. Use a nonblocking dispatch lock. Repeated dispatch after a complete recorded chain is idempotent. A partial chain requires reviewed reconciliation and may submit only a verified missing tail, never another training root. Existing failed/running jobs must be accounted for before recovery; no automatic cancellations.

Freeze a committed allowlisted source archive, including every local transitive import needed by controllers, reference timing, data/metrics and workers. Reject dirty relevant executable files, symlinks, escaping paths, missing dependencies and imports from the live checkout. Record file hashes, actual Weaver 0.4.17/native-source hashes, Python/PyTorch/CUDA/cuDNN/NumPy/uproot/awkward versions and relevant environment settings. Verify the archive after removing the live checkout from import paths in a test. Checksums provide integrity and identity within owned storage, not protection against a malicious owner rewriting every manifest.

Submission sanitizes inherited Slurm/rank/NCCL/allocator override variables. Workers preserve Slurm's allocated `CUDA_VISIBLE_DEVICES`, verify one visible GH200 and the declared interpreter, and use the frozen source only. CPU phases explicitly hide CUDA. Pin TF32/cuDNN and thread settings; record remaining relevant settings. The wrapper must trap TERM/USR1, request a stop, wait for the child and propagate the child's real exit code. Never turn a failed benchmark into success by wrapper cleanup.

## 11. Full-schedule and allocation feasibility

Measure candidate and untouched-reference short timing arms independently from fresh seed 101 with the same first real-data batch fingerprints and execution policy. These are disposable timing controls, not new full scientific controls. Required benchmark evidence is:

- Real-data batch-512 training: 20 initial settling steps and **4,200 measured attempts**, complete windows `[1000,1000,1000,1000,200]`. Include fetch, host/device transfer, forward, CE, scaler/backward, checkpoint recomputation, Ranger, synchronization and normal diagnostic overhead. Do not call the 20 settling steps optimizer warmup. Record LR, skip/scaler and Lookahead histories.
- Maximum length: disable trimming only in a named stress probe, retain 128 valid constituents plus jet token, and run 10 settling plus 40 measured full forward/backward/optimizer attempts. Verify real tensor dimensions rather than changing a metadata flag. Include adversarial near-collinear and mixed-multiplicity fixtures as separate capacity/health cases.
- FP32 streaming validation on 128,000 events, with the actual continuous loader; FP32 finite evaluation on one authentic 100k-event validation file. Measure throughput at batch 256, batch-512 evaluation capacity and latency at batch 1 with synchronization, warm-state distinctions and the whole model.
- Complete populated restart writes and selected-weight writes, three samples each; use the worst, including source/storage checks, CPU copies, fsync, pointer publication and reclamation. Measure exact load/restore. Measure full cold startup from process entry, including imports, CUDA initialization, loader construction and first fetch; the old timer around only model construction does not cover all of this.
- Loader-only replay throughput, representative cursor reconstruction and private-generator checks, largest predicted replay per continuation, 5M-event global metric computation in an isolated CPU process, and bounded storage I/O.

Reset and read CUDA peak **allocated and reserved** counters around full forward/backward/recomputation/optimizer and inference paths. Record actual device memory total. Both peaks must remain below 90% of available device memory and satisfy `allocated <= reserved`. Capture process-tree RSS/high-water marks and the applicable cgroup `memory.peak`, current/max/events, including loader workers and metric child. A sum of per-process high-water marks is conservative and not a simultaneous peak; use cgroup or a continuous process-tree sampler to cover the joint peak. Missing transient-memory evidence fails admission. Require host peak below 90% of the actual allocation and no OOM events. After freeing graphs/gradients, repeated settled live allocation must not grow by more than 64 MiB over four checks; this supplements, not replaces, peak measurements.

For timing use the slowest complete real-data window per attempt `tau_a`, the measured 128k validation time `tau_v`, worst restart and selected-write times `tau_r,tau_w`, and fully measured cold/replay costs. A conservative initial training estimate is

$$
T_{train}=1.30\,[10^6\tau_a+500\tau_v
+(1105+3m)\tau_r+51\tau_w
+(m+1)\tau_{cold}+\sum_{j=1}^{m}\tau_{replay,j}+T_{audit}],
$$

where `m` is the predeclared number of allocation continuations. The write bound covers periodic saves, validation transactions, initial/final publication and additional segment stops; implementation must verify its own maximum call count. Derive evaluation separately from the slower of authentic finite-file/streaming per-event timings, 50 file publications, selected-weight load, full global metrics and startup, with the same 1.30 margin. Do not infer full runtime from parameter count, peak theoretical FLOPs, a single short window or inference speed. Report observed skip fraction separately; require below 5% in admission and at production checkpoints. Do not extend training to compensate.

**Allocation policy:** first prefer one training allocation if the measured complete request fits live account/partition/QoS walltime and resource limits. Never clamp the estimate to a historical 480-hour train or 24-hour evaluation setting. If it does not fit, S3 production admission requires the tested, frozen segmented continuation policy, not a shorter scientific run; S1 benchmark queue readiness does not require benchmark-derived production walltimes.

The permitted segmented form is one finite, serial production chain with at most eight planned continuations, all declared in production authority. Dispatch queues the bounded train segments and final completion gate together. Successor segments use `afterany` only because a deliberate checkpointed stop can exit 75; each successor first authenticates its predecessor's accounting, controlled-stop record and committed restart. It continues only after an accepted controlled stop, or no-ops after fully completed training. An unexpected failure, unresolved job or corrupt restart fails closed for reviewed recovery. The final completion gate must pass before evaluation regardless of Slurm exit labels. This is one continued training trajectory, never multiple candidates or selected restarts.

Determine segment count and walltimes using measured work rates **plus increasing replay costs**, a simulation of expected attempt/check boundaries and the 1.30 full-budget margin. Verify every proposed request with current account/QoS/partition information and `sbatch --test-only`. A segment must have time for replay, useful new work and safe commit. Reserve at least 900 seconds and the measured worst commit/shutdown time, whichever is larger. Avoid starting a validation that cannot finish before that margin; a pending validation can resume transactionally. If even this finite policy does not fit, report infeasibility and stop admission. Do not shrink widths, trim more particles, detach vectors, alter the recipe or claim the requested schedule will finish.

Evaluation can resume its authenticated finite-file chunks under the same bounded allocation logic. A timeout is not completed evaluation. Unplanned recovery remains explicit and reviewed; it must not silently replace failed snapshots or retry unknown submissions.

## 12. Calculated computation and bounded storage

These are algebraic estimates, not measurements:

| Quantity | Estimate for the frozen design |
| --- | --- |
| FP32 parameters | 9.43 MiB |
| Parameters, RAdam first/second moments, Lookahead slow weights | 37.72 MiB before buffers/RNG/metadata; gradients add another 9.43 MiB when allocated |
| One FP32 `[512,129,128]` scalar or flattened-vector state | 32.25 MiB |
| Dense FP32 `[512,8,129,129]` score/probability array | 260.02 MiB each |
| One query-32 score tile | 64.50 MiB; multiple arrays and autograd may coexist |
| Twelve saved scalar/vector block-input pairs | Approximately 774 MiB of values, before other activations/gradients and storage aliasing |
| Vector FFN projection bank, three width-64 outputs | Approximately 193.5 MiB in FP32 at maximum length |
| Body projection MACs per token/block | 237,568, including four-component vector mixing |
| Attention QK/value MACs per block/jet | Approximately `512*T*T` |
| Twelve-block body forward at `T=129` | 469,997,568 MACs/jet, approximately 0.940 GFLOPs/jet under multiply-add = 2; excludes embeddings, norms, gates, masks and other arithmetic |

Backward plus full-block recomputation adds roughly three forward-equivalent bodies beyond forward, before optimizer/loading and non-GEMM work; this is an accounting approximation, not a runtime multiplier guarantee. In particular FP32 vector reductions and FP16 scalar GEMMs have different efficiency. Measure profiler scopes for scalar projections, vector projections, norm/contractions, logits/softmax, value sums, FFN, readout, backward and recomputation. Report unsupported/zero-FLOP profiler operators and do not label partial profiler FLOPs as total model cost.

For `P=2472074`, reserve conservative per-file bounds `W=8P+2 MiB` for selected deployment weights and `R=24P+16 MiB` for full restart payloads, checked against actual populated serialization. Expected raw tensor bytes are smaller; these bounds include slack for metadata and buffers. Peak owned storage budget is

`4W + 3R + 5,000,000*48 + 256 MiB logs + 64 MiB reports + 2 GiB disposable probes + 256 MiB source + 4 GiB free reserve`,

approximately **7.08 GiB**. The factors cover two referenced selections, final deployment and a write temporary; two restart generations and one temporary. Prediction storage is ten FP32 logits plus one int64 label per event, about 229 MiB total, stored in 50 file-sized chunks with small sidecars, not per-event archives. If implementation metadata exceeds a bound, revise the declared budget and rerun admission before production. Do not silently ignore disk accounting.

Use the shared official dataset in place; no copied ROOT files or cached per-event hidden representations. Keep only bounded proof fixtures, scalar histories and required prediction chunks. Reclaim only files matching the new run's authenticated, owned writer namespace; never delete old campaigns or credit arbitrary foreign files toward free space. Check remaining space before each large publication, preserving temporary-write and reserve space. Evaluation retains verified chunks for restart and computes metrics over the globally merged population, not per-shard ROC averages.

## 13. Failure injection and stage-specific admission matrix

Port the substantive scenarios in the existing [class-template tests](../tests/test_part_ev_class_template_restart.py), [launcher tests](../tests/test_part_ev_class_template_launcher.py), [covariance admission tests](../tests/test_part_ev_covariance_admission.py) and [continuation comparison tests](../tests/test_part_ev_covariance_continuation_comparison.py). Replace their native-identity and matrix-specific expected cases with the scalar/vector cases; copying a fixture that merely says `passed=True` is insufficient.

Inject crashes before payload creation, after payload fsync, before/after pointer commit and after reclamation; before/after selected weights and validation record publication; during validation; after attempt one million but before final completion publication; and during prediction chunk publication. Verify authoritative previous/latest selection, exact cursor/RNG recovery, first-tie behavior, bounded files and idempotent completion without replaying a million batches once already complete. Test disk exhaustion/permission failure, corrupt latest payload, missing selected reference, stale temporary files, symlink/path escape and an unrelated file that must survive cleanup.

Launcher failures include ambiguous `sbatch`, partial pipeline/production chains, duplicate/concurrent dispatch, foreign or failed allocations, absent accounting, wrong dependencies, live limit changes, failed CPU summary, maliciously resealed incomplete raw records, stale source/environment, missing frozen imports, and controlled-stop versus unexpected segment exits. Test each required evidence family missing and each numeric bound violated even when outer hashes are recomputed. Status and `plan` are read-only and distinguish observed progress, committed progress, recorded summary and current admission.

Every requirement below is mandatory at its listed stage (S1–S5 above), and blocks the action named in that row. The independent summary and dispatch reconstruct S3 production admission, including required pre-production software proofs, from authenticated raw records; green booleans alone never suffice. Actual S4 training completion and S5 evaluation completeness are checked later, not prerequisites for beginning production.

| Gate | Required substantive evidence | Checked at / action blocked | Blocking examples |
| --- | --- | --- | --- |
| Science/input authority | Exact single task, recipe, four inputs/YAML, train/val-only inventory, source/environment hashes | S1 local specification/closure → benchmark queue readiness; S2 actual runtime/source → initial submission; S3 prepared data authority → production | Extra seed/control, test inventory, changed preprocessing or recipe |
| Architecture/inventory | Actual parameter derivation, buffer constants, twelve-block topology, all intended tensor names/shapes | S1 local inventory → benchmark queue readiness; S3 authenticated prepared inventory → production | Missing route, hidden bypass, dead tail, changed architecture |
| Mathematical correctness | Independent primitive/block/full-model values and derivatives; transformation and cancellation cases | S1 applicable local tests → benchmark queue readiness; S3 required preparation/benchmark evidence → production | Bound or case coverage fails |
| Set/mask behavior | Permutations, padding holes, duplicates, small/max jets, no cross-batch dependence | S1 local tests → benchmark queue readiness; S3 required preparation/benchmark cases → production | Invalid data influences outputs or derivatives |
| Active learning | Full parameter/route gradients and 16 successful real-Ranger updates with learning fixture | S1 local Ranger/route tests → benchmark queue readiness; S3 actual GPU learning → production | Only finite output, disabled mechanism or no meaningful learning |
| Precision/AMP | Observed functional operations, FP16 scalar GEMMs, declared FP32/64 scope, overflow accounting | S1 local precision/skip tests → benchmark queue readiness; S3 actual GH200 AMP evidence → production | Hidden all-FP32/BF16/TF32, dtype gap, unhealthy skips/nonfinite state |
| Exact restart | Fully populated state serialization/restoration, constants and all discrete fields | S1 local populated restore → benchmark queue readiness; S3 required GPU restore → production | Any missing/changed stored state |
| Numerical continuation | Twelve-update split continuation and real-stream continuation, all numerical bounds, independent health | S1 local continuation → benchmark queue readiness; S3 actual GPU/ROOT continuation → production | Tolerance violation, changed inputs/RNG/schedule or unexamined health difference |
| Transactions/failures | Validation, retention, completion/evaluation crash tests and owned cleanup | S1 software/fault tests → benchmark queue readiness; S3 authentication of required test evidence → production | Stale metric/selection/cursor, unsafe fallback or duplicate optimization in loader replay |
| Full-capacity resources | Actual GH200 batch 512, 128 constituents plus token, backward/recomputation, GPU and host transient peaks | S3 actual GH200 benchmark → production | OOM, missing peak evidence, margin violation or graph retention |
| Timing/storage | Complete windows, validation/file/metric/I/O/cold/replay costs, bounded disk and full-budget projection | S3 complete measured cost/storage evidence → production; S2 initial storage/request feasibility is checked separately below | Incomplete probe, underestimated request, insufficient space or untested segmentation |
| Scheduler/dispatch | Live limits, owned successful evidence allocations, prequeued dispatch, durable intents and one production chain | S3 actual owned evidence allocations and reconstructed production requests → automatic production submission | Editable summary alone, missing accounting, unknown/duplicate/partial authority |
| Completion/evaluation gate software | Tests reject incomplete or forged training records, mismatched selected checkpoints, partial/forged prediction chunks and invalid global metrics; completion/evaluation crash and recovery tests | S1 software verification → benchmark queue readiness; S3 authentication of required pre-production test evidence → production | A gate trusts a completion flag, accepts incomplete/forged fixtures or mixes checkpoint identities |
| Remote submission preflight | Actual environment/source compatibility, storage, account/partition/QoS and feasible initial pipeline job requests | S2, before initial submission → initial pipeline submission | Unsupported runtime, insufficient initial storage, invalid account/resources or infeasible initial requests; no benchmark-derived feasibility is inferred |
| Submission software | Local source-closure, initial dependency/dispatch, durable-intent, duplicate/unknown/partial-chain and failure tests | S1 software verification → benchmark queue readiness; S3 required submission-evidence authentication → production | Dispatch omitted from the initial pipeline, unsafe retry, duplicate train root or a green-summary bypass |
| Training completion / evaluation eligibility | Actual authoritative full 1,000,000 attempts, all 50 committed checks, complete optimizer/continuation/cursor bookkeeping and the single selected-checkpoint identity | S4, after production → final evaluation | Short/incomplete/forged run, missing check, incoherent continuation or selected provenance; Slurm success alone |
| Evaluation completion / reporting | Actual complete balanced 5M validation population, matching authenticated prediction chunks and selected checkpoint, global metrics/tie/rejection conventions | S5, after evaluation → publishing completed final results | Partial population, mismatched chunks/checkpoints, shard-average ROC or incomplete results presented as final; diagnostic failure reporting remains allowed |

Passing S3 production admission means the implementation has the required actual correctness, trainability and feasibility evidence to run the frozen experiment. S1 benchmark queue readiness alone does not establish S3 admission, and neither is evidence of better classification.

## 14. Evaluation, controls and interpretation

Use the same accuracy-selected checkpoint for full-5M validation accuracy, macro OVO and macro OVR AUC with explicit definitions, confusion information and the complete rejection vector. For signal `s`, rank by `logit_s-logit_QCD`. Main operating points are R50 for Hbb, Hcc, Hgg, H4q, Zqq, Wqq and Tbqq; R99 for Hqql; R99.5 for Tbl. Predeclare the repository's supplementary R30 for the first seven identically for reference and candidate. Use the native finite-sample threshold (`ceil(eff*n_signal)` sorted signal count), include all score ties at the threshold and report achieved signal efficiency and accepted QCD counts. Do not substitute whichever point looks favorable.

Preserve native metric point estimates. Add count-based acceptance uncertainty and disclose whether signal-threshold uncertainty is included; any resampling operates on the same frozen stored validation scores, never repeated model inference or checkpoint selection. Zero QCD survivors receive finite-sample limits, not a precise infinite rejection. Compare compatible event populations and pairing where available. Do not treat 50 checks as independent seeds. The full 5M evaluation overlaps selection data and is **validation**, never an independent test score. No test payload is opened by this plan or its future admission.

Before claiming a matched architectural improvement, audit an available full single-GH200 reference's source, recipe, streams, precision/BN, attempts/checks and evaluation identity. If no compatible completed reference exists, report historical/cross-runtime comparison only; a new full control needs separate authorization. The older official-test use must remain disclosed; future test evaluation needs its own frozen authorization and cannot resolve development choices now.

The following are meaningful **separately authorized full controls**, not automatic pipeline tasks:

1. **Minkowski versus Euclidean learned geometry, highest mechanism priority.** Keep physical inputs, conditioning scale, positive observer norm, head normalization, widths/depth, parameters, initialization seed, precision, dropout, residuals, readout size and recipe identical. Replace only learned-vector bilinear contractions in attention, FFN `t` and readout self-products by the Euclidean metric `I4`. Keep fixed observer projections `E` and `-pz` unchanged. This avoids changing the normalization geometry at the same time. Record no-update initial contraction RMS, attention entropy, gate saturation and gradient conditioning for both versions on identical bounded fixtures; do not fit per-control temperatures or normalization constants. Even then the metric changes cancellation and activation statistics, so a difference is evidence about this metric choice within a fixed conditioned architecture, not a pure proof that physical symmetry alone caused a gain. A normalization-by-metric factorial study would require further authorized runs.
2. **Direct cross-stream FFN coupling.** Replace `H_s` by `GELU(U_s S)*G_s S` and the vector gate by `2*sigmoid(t)`, retaining shared attention and vector readout. Remove the now-unused `P_t,D_s` maps from the control inventory rather than pretending they train. This removes 295,680 effective parameters across twelve blocks; report that capacity/compute difference. If coupling appears important, an independently specified capacity control is needed before claiming its effect is independent of extra capacity. Fixed-weight route cuts in correctness tests do not substitute for this trained control.
3. **Slim-core reproduction/adaptation control.** A separately frozen control using the paper/author block equations and declared input/output adaptation could test whether observer normalization and direct coupling matter beyond an existing slim core. A faithful published reproduction would additionally require its published recipe and is outside the locked comparison. Do not conflate the two or launch either automatically.
4. **Capacity/cost and repeatability.** An appropriately sized ordinary backbone and matched-seed confirmations can separate representation from capacity and seed variation. Define their models and authorize their full training separately. Parameter count equality alone does not equalize FLOPs or latency.

Main scientific failure modes remain: geometry redundant with processed features; normalized heads discard useful magnitude relationships; fixed references/detector shortcuts dominate; scalar/vector paths fail to cooperate; insufficient expressivity without higher tensor grades or pair-value messages; and gains in some classes accompanied by losses elsewhere. Engineering failure modes include cancellation, growing residual magnitudes, FP16 scalar overflow, checkpoint RNG errors, slow FP32 vector operations and expensive loader replay. Report these categories separately from an underperforming completed scientific run. Do not retrofit extra mechanisms or tune on test data to rescue a disappointing result.

## 15. Implementation sequence and benchmark queue-ready definition

The frozen primary design is the twelve-block, scalar-128/vector-32, eight-head model above, with observer-conditioned separate RMS norms, normalized Q/K/values, explicit bidirectional FFN coupling, jet-token vector readout, nonzero Xavier initialization, fixed residual scaling, declared FP16/FP32/FP64 scopes and query-32 full-block checkpointed execution. No published reproduction or additional State-EV pathway is silently bundled into it.

Later implementation should proceed in this order:

1. Commit the independent science/inventory/input specification and pure FP64 oracle; implement and verify geometry, norms, linear maps and FFN on CPU.
2. Implement attention, block and complete model; establish independent gradients, transformations, masks/permutations, final-vector activity, initialization and the exact parameter count.
3. Add precision tracing, checkpoint execution, actual Ranger learning/skip probes and bounded health observations. Establish CPU results without calling them GPU evidence.
4. Adapt complete restart/retention/transactional engine and finite evaluation; test populated continuation, all crash boundaries and metric populations before Slurm integration.
5. Build the new immutable source/environment/data authority, raw-evidence reviewer, source-closure tests, duplicate-safe launcher, prequeued dispatch and completion gate. Test normal, partial, unknown and failed chains with scheduler fixtures.
6. After the applicable local verification in steps 1–5 establishes S1 benchmark queue-ready software, perform S2 remote submission preflight on Tigris under later execution authorization: verify the actual environment/source, storage, account/partition/QoS and initial job requests. GH200 benchmark results and benchmark-derived production requests are still pending.
7. Submit the reviewed initial single-candidate pipeline, including dependent dispatch. Its queued preparation/benchmark produce S3 evidence; summary and the already-queued dispatcher independently reconstruct admission and automatically submit exactly one candidate production chain when it passes, without another manual command. Missing/failed admission blocks production. After training, S4 full-budget completion gates evaluation; S5 complete matching evaluation artifacts gate completed final reporting.

**S1 benchmark queue-ready software acceptance:** the candidate and pipeline are implemented; applicable local independent math, gradient, route-learning, precision, checkpoint, transaction, source-closure and submission/failure tests pass. Exact restoration and bounded local recomputation are verified separately; completion/evaluation gate software rejects incomplete or forged fixtures; the initial-pipeline definition includes dependent dispatch. Actual environment/preflight, GH200 capacity/health/restart and measured full-cost evidence are explicit pending gates, not claims required to declare S1. No GH200 benchmark has to have run already.

**Later milestones:** S2 verifies actual environment/source/storage/account/partition/QoS and initial requests before submission. S3 requires the queued preparation and GH200 benchmark evidence, maximum-length memory margins, complete measured train/evaluation feasibility directly or through the unchanged verified continuation policy, bounded storage, and independent summary/dispatch authentication before automatic production submission. S4 authenticates actual full training before evaluation; S5 authenticates complete matching prediction artifacts before completed reporting. No extra full control or test access is implied.

Remote-only unresolved checks are the installed aarch64 package/native-source identities, actual GH200 memory/driver behavior, AMP and checkpoint numerical trajectories, ROOT stream reproducibility, transient host/GPU peaks, full measured costs, filesystem durability/quota, Slurm accounting availability, and live account/partition/QoS constraints. None was measured or changed while writing this document. Unresolved scientific questions are whether geometry helps beyond this reference under Ranger, which classes benefit, whether direct coupling is useful, and how much any outcome depends on conditioning, capacity and seed. The authorized first experiment can answer whether this concrete candidate is promising; stronger causal and reproducibility claims require the separately authorized controls.
