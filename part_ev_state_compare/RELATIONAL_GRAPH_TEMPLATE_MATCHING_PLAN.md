# Relational graph-template matching on full LW State-EV

Recorded 2026-12-11. **Implementation specification only.** This document changes no code, jobs, environments, datasets, campaigns or previous plans. It follows the complete [overview](GEOMETRIC_FIELD_GRAPH_FOREST_OVERVIEW.md), [research handoff](ARCHITECTURE_RESEARCH_HANDOFF.md), [locked comparison contract](LOCKED_JETCLASS_COMPARISON_CONTRACT.md), [unary template specification](DISTRIBUTIONAL_CLASS_TEMPLATE_MATCHING_PLAN.md) and inspected implementations. The comparison contract governs discrepancies. Repository inspection refers to `aa346970fcdc2661eb47effbcc424e6be5d69285`; future executable work needs its own committed, dependency-complete snapshot. No independent-test data is needed or opened.

## 1. Primary decision and scientific claim

Add one late **`relational_graph_template_v1`** classifier pathway alongside the unchanged full, noncompact, standard-relations, all-eight layerwise State-EV ParT. Keep its native inputs, embedding, shared pair stem, eight independent final pair-bias heads, ordinary EV, all eight rank-32 State-EV blocks, both class-attention blocks and native classifier. Execute that backbone once. The reference remains **2,327,462 parameters**.

For each of ten classes, match contextual constituents to eight learned foreground atoms and one bounded background destination. **The same fractional coupling pays node mismatch and pair-relation mismatch.** A relation involving two constituents must agree with the edge between the atoms receiving their mass. Relations therefore affect the correspondence itself, not only features scored after unary matching.

The hypothesis is that explicit correspondence consistency helps distinguish a coherent class-like configuration from a jet containing individually attractive but mutually incompatible evidence. This might help multi-prong and heavy-flavor/QCD distinctions under the locked recipe, but no gain or class ordering is promised. Contextual State-EV states already encode relationships and can replicate a clue across constituents; the proposal tests a useful constraint, not a missing representational theorem or independent evidence guarantee.

The selected candidate adds **30,771 parameters**, for **2,358,233 total/trainable/deployed parameters**, 1.32% above the reference. Its computational addition is much larger than that percentage suggests. All-class nonlinear matching and its gradients require actual GH200 evidence. Engineering confidence is moderate; confidence in a performance improvement is low–moderate.

Historical EV has positive completed evidence under a different recipe. The favorable historical full-LW validation comparison has execution confounds. Later partial curves are preliminary; many final outcomes are unknown. Admission failures are engineering findings. None establishes that unary matching, geometric reasoning or previous additions failed scientifically, and the existing unary campaign is not evidence of admission for this new model.

Material refinements to the overview are explicit treatment of **every background relation**, distinct-source-pair normalization, learned within-atom dispersion, a finite proximal inference program, and an ablation distinguishing joint correspondence from unary correspondence with post-hoc relational scoring. These choices resolve one primary experiment; they are not implementation-time options.

## 2. Primary research and novelty limits

[Fused Gromov–Wasserstein](https://arxiv.org/html/1805.09114) already uses one coupling to compare node features and pairwise structure. Its quadratic structural term is nonconvex and admits contracted arithmetic. This is direct prior art, not an analogy. Our descriptor channels, excluded constituent self-pairs, background relation moments, support shrinkage and finite entropy/proximal program make this an **FGW-inspired discriminative head**, not the canonical FGW distance. Do not claim metric, isomorphism or global-optimality properties from the original theory.

[Template-based FGW graph networks](https://arxiv.org/html/2205.15733) already learn graph templates and use their matching comparisons for graph classification, including with learned node representations. Learned nodes, edges and end-to-end template classification are therefore established. The possible contribution is a controlled collider finding beyond full LW State-EV and our unary allocation head, with useful processed detector relations and demonstrated shared-correspondence benefit. A candidate-versus-native win alone would not establish that benefit or a new matching operator.

[GW learning with proximal methods](https://proceedings.mlr.press/v97/xu19b.html) supplies direct algorithmic precedent. [GW factorization](https://arxiv.org/abs/1911.08530) already unrolls iterative graph computations for backpropagation. [Genevay et al.](https://proceedings.mlr.press/v84/genevay18a.html) establishes differentiating finite Sinkhorn iterations. These motivate the numerical approach, not convergence of this particular fixed budget. We differentiate the specified finite program; no optimum-envelope or implicit-gradient substitution is made.

[Energy Mover's Distance](https://arxiv.org/abs/1902.02346) and [linearized transport for collider events](https://arxiv.org/abs/2008.08604) establish collider applications of transport. The present learned costs/masses are not calibrated physical transport energies, likelihoods or an infrared/collinear-safe metric. No first application of transport, graph matching or learned graph templates is claimed.

| Existing repository mechanism | Distinction from this experiment |
| --- | --- |
| [Unary class templates](../part_ev_class_template/head.py) | Jointly allocate node mass, but have no template-edge cost affecting the allocation. Extra descriptors alone would not supply this experiment. |
| [Coordinated transport attention](../part_ev_transport/README.md) | Changes particle-to-particle attention weights inside blocks with sender capacities. This is a late particle-to-class-graph comparison; native attention remains untouched. |
| [Class hypotheses](../part_ev_class_hypothesis/decoder.py) | Role queries retrieve particle/pair evidence; they do not solve this shared node-and-edge allocation with fixed source and target marginals. |
| [Learned class modes](../part_ev_modes/README.md) | Compare pooled representations to directions, rather than matching constituent relations through one correspondence. |
| [Decay combinations](../part_ev_decay_hypotheses/slots.py) | Form competitive soft prongs and explicit physical combinations. These atoms/edges are descriptor patterns, not composite momenta or reconstructed decays. |
| Generic State-EV | Already supplies contextual relation-conditioned messages; this adds explicit correspondence consistency at readout. |

Keep these distinctions separate from unknown final performance. Preserve the unary package and all frozen campaigns unchanged.

## 3. Locked experiment and insertion

| Item | Required setting |
| --- | --- |
| Task | `RELATIONAL_GRAPH_TEMPLATE_STATE_EV_LAYERWISE`, fresh seed 101, exactly one candidate production trajectory |
| Inputs | Native points/features/vectors/mask, channels `2/17/4/1`, length at most 128, unchanged [JetClass YAML](../particle_transformer/data/JetClass/JetClass_full.yaml) and native trimming/wrap mask |
| Data | Official 100M training pool; unchanged continuous selection-validation procedure and full 5M validation; no new test access |
| Exposure | Global/local batch 512 on one GH200; exactly 1,000,000 attempted updates |
| Validation | 50 checks after every 20,000 attempts; 1.28M events and 2,500 batches/check from one separate continuous validation iterator |
| Objective | Unweighted ten-class CE only; matching energies are internal forward computations |
| Optimizer | Existing complete-state Weaver RAdam/Lookahead Ranger; betas `(0.95,0.999)`, epsilon `1e-5`, weight decay 0, Lookahead k=6 successful steps and alpha=0.5 |
| LR | Existing attempted-index schedule: `1e-3`, fifteen factors `0.01**(1/15)` at intervals 35–49, first zero-index milestone 700,000, final `1e-5` |
| Precision | Native FP16 autocast, FP32 master parameters and GradScaler; scoped new FP32/FP64 computations below; FP32 learned evaluation |
| Selection | Highest validation accuracy, retaining first exact tie; one selected checkpoint for every metric |
| Execution | Native single-GPU BatchNorm, two loader workers, fetch 0.01, continuous streams, TF32 off, cuDNN benchmarking off |

A skipped AMP attempt consumes its batch and advances attempted LR position; RAdam/Lookahead successful counters do not advance. Do not add attempts, warmup, clipping, parameter-group LR multipliers, new optimizer, pretraining, teachers, auxiliary objectives, augmentations, ensembling or outcome-driven stopping. Additional full controls/seeds/ablations require separate authorization. Historical multi-seed/paired-control defaults are not this task list.

Use the exact audited native forward, as in [unary model composition](../part_ev_class_template/model.py), with a new separately named head. Retain local references to native **post-trim input features**, final particle states H8, mask, normalized native class representation z and logits. No hook stores a live graph or reruns attention. The native trimmer still sees its original 17 features/vectors/mask once, with its original RNG/counter behavior. The new relations use aligned feature channels already returned by that call; no new permutation mechanism is needed.

The public four-input signature and all native computations remain unchanged. Points are still passed through the original wrapper. The head uses the supplied processed angular features in native channels 15/16; it does not recover unsaturated coordinates from them or reinterpret the YAML's observer list as input. Tracking channels 11/13 are already tanh-transformed d0/dz, not precision vertex coordinates. No raw branch, extra covariance, truth, ancestry or label selects a class path. All ten class comparisons execute on every jet.

## 4. Features, masses, templates and shapes

Let `B` be batch, `N<=128` post-trim length, `C=10`, `K=8`, `J=9` including background index 0, node width `D=32`, relation channels `R=4`.

| Tensor | Shape |
| --- | --- |
| Native H, z, original logits | `[B,N,128]`, `[B,128]`, `[B,10]` |
| Post-trim processed input, validity | `[B,N,17]`, `[B,N]` boolean |
| Projected directions x, class atom directions t | `[B,N,32]`, `[10,8,32]` |
| Source a; foreground proportions bhat; background delta | `[B,N]`, `[10,8]`, `[B]` |
| Complete target b, node cost Cnode | `[B,10,9]`, `[B,10,N,9]` |
| Packed raw foreground edges | `[10,36,4]`, one entry per unordered atom pair including diagonal |
| Relation first/second moments beta, nu | `[10,4,9,9]`, symmetric |
| P, logP, surrogate kernel | `[B,10,N,9]` |
| Atom features, class fusion | `[B,10,8,42]`, `[B,10,108]` |

Sanitize invalid rows by selection before new arithmetic. Empty jets fail. Invalid rows have zero source mass, coupling, node contribution and gradient; wrapped copies never supply extra evidence. Reject nonfinite valid public inputs. Poisoned-padding core tests do not authorize nonfinite public inputs in the native pipeline.

### Node representation and budgets

Use affine LayerNorm(128, epsilon `1e-5`), biased `128 ->64`, exact GELU, biased `64 ->32`, then

$$
d(v)=v/\sqrt{\|v\|_2^2+10^{-8}},\qquad x_i=d(q_i),\quad t_{ck}=d(A_{ck}).
$$

Implement d with attached max-rescaling before squaring, as independently verified against the smooth formula. Zero particle vectors are permitted, with direction zero; no arbitrary unit replacement. Raw atom norm below `1e-3` fails template health rather than triggering projection/reinitialization. These are semantic channels, not physical four-vectors or Lorentz invariants.

For valid rows, one class-independent source distribution is

$$
s_i=2\tanh(w_a^T x_i+b_a),\qquad
a_i=0.5/n+0.5\operatorname{softmax}_{valid}(s)_i.
$$

Every retained constituent gets at least `0.5/n`, including useful soft displaced tracks. The same a is reused for each class. Classes are independent hypotheses; their couplings do **not** share a cross-class allocation budget.

Use bounded learned foreground demands and shared per-jet background:

$$
\widehat b_{ck}=0.5/8+0.5\operatorname{softmax}_k(2\tanh r_c)_k,
\quad\delta=0.10+0.30\sigma(w_\delta^T\bar x+b_\delta),\quad
\bar x=n^{-1}\sum_{valid}x_i,
$$
$$
b_{c0}=\delta,\qquad b_{ck}=(1-\delta)\widehat b_{ck}\ (k>0).
$$

Thus foreground mass exceeds 0.60 and every foreground demand exceeds 0.0375 in real arithmetic. The class-specific proportions are trained parameters, not unconstrained per-jet demands that copy whichever particles are convenient. The background fraction is shared across classes, not tuned to a class label.

Node costs are

$$
C^{node}_{cik}=1-x_i^Tt_{ck}\quad(k>0),\qquad
C^{node}_{ci0}=1+0.5\tanh(w_0^Tx_i+b_0).
$$

Foreground costs lie in `[0,2]` and background costs in `[0.5,1.5]`, up to declared rounding slack. Do not clamp dot products or replace invalid matches with native-only predictions.

## 5. Observed relations and complete background mathematics

All observed relations are symmetric, dimensionless and nominally in `[0,1]`. Use the actual processed native values, with zero diagonal and invalid pairs excluded:

$$
R^1_{ij}=\frac{d_{ij}^2}{0.16+d_{ij}^2},\qquad
d_{ij}^2=(\Delta\eta_i-\Delta\eta_j)^2+4\sin^2((\Delta\phi_i-\Delta\phi_j)/2),
$$
$$
R^2_{ij}=(d0_i-d0_j)^2/4,\qquad
R^3_{ij}=(dz_i-dz_j)^2/4,\qquad
R^4_{ij}=(1-x_i^Tx_j)/2\quad(i\ne j).
$$

The 0.4 angular scale is fixed. The chord is periodic in phi; eta is not wrapped. Channels 2/3 are dissimilarity of supplied processed tracking values, not covariance-normalized vertex residuals; absent/neutral-track conventions remain those of the inputs. Channel 4 is contextual semantic dissimilarity. It can adapt or collapse and does not replace the fixed geometric/tracking channels. The whole detector-informed classifier is not Lorentz invariant. Symmetrize the two explicitly stored dense channels by `(R+R.T)/2` and zero diagonals/masked pairs before use; tracking polynomial operators below represent the same symmetric matrices.

For each class and foreground atom pair, learn `tau_ckl,r=sigmoid(edge_logits_ckl,r)`, mirrored from a packed upper triangle. **Within-atom entries k=l are learned dispersion descriptors**, because multiple constituents can fill an atom; they are not forced to zero as if atoms were point particles. Edges need not form an embeddable geometry, adjacency or metric. No decay topology or physically named role is imposed.

Represent template relations by first and second moments:

$$
\beta^r_{ckl}=\tau^r_{ckl},\quad\nu^r_{ckl}=(\tau^r_{ckl})^2
\quad(k,l>0),
$$
$$
\beta^r_{ckl}=1/2,\qquad\nu^r_{ckl}=1/3
\quad\text{if }k=0\text{ or }l=0.
$$

The latter is the expected squared mismatch against an agnostic `Uniform[0,1]` relation descriptor. It is a fixed broad modeling reference, not a calibrated physical distribution. A background relation pays

$$
(R^r_{ij})^2-R^r_{ij}+1/3=(R^r_{ij}-1/2)^2+1/12.
$$

**Foreground/background and background/background pairs both pay this cost.** None is omitted. Background cannot learn a class-specific edge that copies every awkward observation. Its irreducible variance, positive unary cost, at-most-0.40 budget and positive foreground demands prevent cost-free all-slack explanation. They do not guarantee every difficult foreground relation remains directly constrained; the model can still use slack selectively, particularly on small jets. Report this limitation and actual foreground pair support.

Exclude constituent self-pairs `i=j`, including their background contributions. Keep distinct-constituent pairs assigned to the **same** atom. Ordered `(i,j)` and `(j,i)` terms both occur and are normalized as ordered pair mass. Fractional P does not guarantee distinct constituents per atom, independent clues, a reconstructed decay or true ancestry. Duplicating an observation creates another constituent and changes distinct-pair mass; unlike primitive unary transport, this graph formulation is not claimed invariant under splitting one source row into clones.

## 6. Intended objective and exact contractions

For each jet/class use one coupling

$$
P\ge0,\qquad P\mathbf1=a,\qquad P^T\mathbf1=b.
$$

Let `chi_ij=1` only for distinct valid constituents and `h=s_a+1/16`, where `s_a=(sum_i a_i)^2-sum_i a_i^2`. This is `1-sum a_i^2` for ideal unit mass; evaluate the full expression from actual masses in FP64 rather than discarding its finite total-mass dependence. The pseudocount is fixed, class-independent and differentiated through a; it shrinks unreliable pair evidence without dividing by a potentially tiny foreground support.

$$
\mathcal Q(P)=\frac1{4h}\sum_{r=1}^4\sum_{i\ne j}\sum_{k,l=0}^8
P_{ik}P_{jl}\left[(R^r_{ij})^2-2R^r_{ij}\beta^r_{kl}+\nu^r_{kl}\right].
$$
$$
\mathcal J(P)=\langle C^{node},P\rangle+\mathcal Q(P)
+\varepsilon\operatorname{KL}_g(P\|a\otimes b),\qquad\varepsilon=0.25,
$$
$$
\operatorname{KL}_g(P\|Q)=\sum_{valid\ i,k}
[P_{ik}\log(P_{ik}/Q_{ik})-P_{ik}+Q_{ik}].
$$

Generalized KL is explicit so total-mass terms are retained even in finite arithmetic. For exactly feasible unit masses it equals the usual relative-entropy expression. At feasibility, Q lies between zero and `s_a/h` because each expected squared relation cost is in `[0,1]`. The matching objective is internal inference, **not added to CE**. Model parameters get one Ranger update per attempted batch; finite inference is not an extra training stage or separately optimized parameter loop.

For contractions use actual current row/column sums `u=P*1`, `v=P.T*1`, not substitutions a/b based on approximate feasibility. With symmetric R, beta and nu, define

$$
W^r=(R^r\odot R^r)u\,\mathbf1_J^T
-2R^rP\beta^r+\mathbf1_N(\nu^rv)^T-P\nu^r.
$$
$$
\mathcal Q(P)=\frac1{4h}\sum_r\langle P,W^r\rangle,
\qquad\nabla_P\mathcal Q(P)=\frac2{4h}\sum_r W^r.
$$

Equivalently, the unnormalized channel energy is

$$
u^T(R^r\odot R^r)u-2\langle P,R^rP\beta^r\rangle
+v^T\nu^rv-\sum_iP_i^T\nu^rP_i.
$$

The final subtraction removes **all** constituent-self terms, not just k=l terms. The source-square and target-second-moment terms cannot be discarded: even when fixed-marginal optimization makes a term constant in P, learned a/b/slack/templates still require its scalar value and derivatives. Keep every term in objectives, gradients and summaries. Backpropagate through h, masses, moments and actual finite marginals. Do not replace the objective by only the attractive cross contraction.

For singleton jets Q and its P-gradient are identically zero. Encode that exact input-count identity to avoid subtractive roundoff, while still executing the declared node/entropy inference and complete head. This is a known zero-relation case, not an optimization failure or a unary fallback for other jets. For all larger jets, no relation cost is switched off based on convenience or health.

### Exact structure-aware arithmetic

Store only R1/R4 and their elementwise squares densely, shared across classes. Compute `R @ P` by reshaping P to `[B,N,C*J]`, multiplying `[B,N,N] @ [B,N,90]`, then restoring class axes. Never copy a relation bank per class or create `[B,C,N,N,J,J]` costs.

For a masked tracking coordinate d in `[-1,1]`, use exact polynomial contractions. With `m` the valid-indicator vector and d zero on padding,

$$
R_dP=\tfrac14[d^2(m^TP)+m((d^2)^TP)-2d(d^TP)],
$$
$$
(R_d\odot R_d)u=\tfrac1{16}[d^4(m^Tu)+m((d^4)^Tu)
-4d^3(d^Tu)-4d((d^3)^Tu)+6d^2((d^2)^Tu)].
$$

These compute `(d_i-d_j)^2/4` and `(d_i-d_j)^4/16` exactly in real arithmetic, including zero diagonal. They change neither the scientific objective nor its derivatives. Cache bounded powers, preserve autograd and test against explicit pair sums. Do not omit polynomial terms because their weighted sums appear constant. This reduces dense quadratic work for two channels; the two remaining channels still require dense constituent interactions.

## 7. Frozen finite inference and gradient semantics

Choose **eight composite entropic-proximal outer updates**, each with **32 log-domain row/column sweeps**, proximal parameter `eta=1`, no line search or additional damping. Start from the positive independent plan `P0=a*b`, `logP0=log a+log b`. No unary warm start, previous-event duals, random restarts or learned iterative optimizer is used.

At outer t, compute `G_t=Cnode+grad Q(P_t)`. The convex surrogate subproblem is

$$
\min_{S\in U(a,b)}\langle G_t,S\rangle
+0.25\operatorname{KL}_g(S\|a\otimes b)
+\operatorname{KL}_g(S\|P_t).
$$

Its log kernel is

$$
L_t=[\log P_t+0.25(\log a+\log b)-G_t]/1.25.
$$

The proximal parameter belongs to forward inference, not Ranger's LR. This surrogate linearizes the nonconvex relation term and retains entropy/proximity exactly. For fixed positive inputs its exact minimizer is a unique entropic transport solution. The deployed operator instead performs the following finite scaling, with fresh `log_v=0` at each outer update:

```text
repeat exactly 32 sweeps:
    log_u(valid) = log_a - logsumexp_k(L_t + log_v)
    log_u(invalid) = -infinity
    log_v = log_b - logsumexp_valid_i(L_t + log_u)
    gauge = sum_k(b_k * log_v_k)
    log_v -= gauge
    log_u(valid) += gauge
logP_next = L_t + log_u + log_v
P_next = exp(logP_next), with invalid rows exactly zero
```

Use finite placeholders on invalid rows before arithmetic, then select negative infinity for their log allocation; never evaluate `infinity-infinity` or `0*infinity`. Gauge recentering and every sweep remain attached. G is computed by the explicit contracted formula, not an autograd call with a detached gradient. Its dependence on P, source normalization, node features and edges remains differentiable.

Each projection ends on a column update. At **every outer boundary**, require maximum relative source defect at most `1e-3`, target defect at most `2e-5`, mass sums within `2e-5`, finite valid log plans and strictly positive valid P. Initial outer-product feasibility and subsequent projection feasibility are approximate in floating arithmetic; do not call them exact constraints. No final row renormalization, clipping, detached repair, extra iteration, adaptive temperature, class skipping or fallback plan is allowed. A failed gate stops before backward; it is not a GradScaler skip or permission to use native logits alone.

Finite marginal feasibility, surrogate stationarity, decreasing original objective, convergence of outer updates and global optimality are different claims. Record original/surrogate objectives, marginal errors and fixed-point displacement over the eight updates. Step eta=1 with inexact projections is **not asserted to give monotone original J or a global optimum**. Symmetric/regular graphs can retain ambiguous soft correspondences or a uniform stationary point; asymmetric initial atoms do not prove otherwise. More diagnostic iterations may investigate a small fixture but cannot silently change production.

Differentiate the actual eight-by-32 program, including costs, source/target logits, delta, beta/nu, all contractions, conditional summaries and readout. Neither P alone nor an optimum-envelope derivative is the gradient of these allocation-derived features. A converged reference does not authorize implicit differentiation of the finite implementation.

## 8. Matching summaries and residual classification

Let actual column masses be `v_k=sum_i P_ik`, and `p_i|k=P_ik/v_k`. These conditional normalizations are attached; they do not repair P. For each foreground atom retain the unary head's 36 features:

`[sum_i p_i|k*x_i - t_k (32), conditional node cost, log1p(effective support)/log129, conditional entropy/log(max(n,2)), bhat_k]`.

Here effective support is `1/sum p_i|k^2`. Entropy is zero for a singleton, with safe masking/logs. Budget fulfillment `v/b` is a solver diagnostic, not meaningful evidence coverage.

Add six features:

1. Four channel-specific relation mismatches. With W as above, numerator `e_kr=sum_i P_ik W^r_ik` and distinct-pair support
   `D_k=v_k*sum_i u_i-sum_i P_ik*u_i`, use `e_kr/(D_k+v_k/16)`.
2. Conditional pair availability `D_k/v_k`.
3. Smooth compatible-node coverage `sum_i p_i|k*sigmoid((0.5-Cnode_ik)/0.1)`.

Each relation mismatch includes foreground/background effects through W and uses the same coupling as node summaries. The positive denominator remains stable when foreground support is weak; for a singleton its relation features/pair availability are exactly zero. Coverage measures allocated compatibility, not distinct physical objects. Pair availability and effective support are allocation statistics, not independent-track counts.

Encode the resulting **42-vector** with shared biased `42 ->64 ->32`, GELU after both linears. Pool foreground atoms by bhat-weighted mean and weighted log-mean-exp at fixed temperature one. Concatenate those 64 features, a biased `128 ->32` GELU view of the unchanged native class context, and these **twelve scalars**:

1. Total node cost U.
2. Relation energy Q(P).
3. `0.25*KL_g(P||a*b)`.
4. Unary column-only optimum value Fcol below.
5. Nonnegative deviation from independent retrieval Gcomp below.
6. `Q(P)-Q(Qcol)`; the reference need not obey source budgets, so this is a contrast, not a guaranteed improvement.
7. Delta.
8. `log1p(n)/log129`.
9. `s_a/(s_a+1/16)`.
10. bhat-weighted compatible-node coverage.
11. Foreground node cost divided by `1-delta`.
12. Distinct foreground pair mass `[(sum r_i)^2-sum r_i^2]/h`, where `r_i=sum_{k>0}P_ik`.

For the same Cnode/a/b define

$$
Z_k=\sum_i a_i e^{-C^{node}_{ik}/0.25},\quad
Q^{col}_{ik}=b_k a_i e^{-C^{node}_{ik}/0.25}/Z_k,
$$
$$
F_{col}=-0.25\sum_k b_k\log Z_k
+0.25\left[(\sum_i a_i)(\sum_k b_k)-\sum_k b_k\right],
$$
$$
G_{comp}=0.25\operatorname{KL}_g(P\|Q^{col}).
$$

Compute the reference in log space. The total-mass correction in Fcol vanishes for ideal unit source mass but remains attached in finite evaluation and derivatives. Qcol has target budgets but can overuse source rows. Gcomp is nonnegative without demanding exact finite column equality. The exact generalized-KL identity is

$$
U+0.25\operatorname{KL}_g(P\|a\otimes b)-F_{col}
=G_{comp}-0.25\sum_k(v_k-b_k)\log Z_k.
$$

At exact columns Gcomp equals the unary objective excess. Keep the finite-column correction in numerical verification; do not clamp or claim an inaccurate gap identity. Gcomp measures deviation from independent unary retrieval, not a standalone proof of relational coherence.

The 108-feature fusion goes through shared biased `108 ->64`, GELU, then bias-free `64 ->1`. With raw class scores w,

$$
\ell_c=\ell_c^{native}+\frac{n-1}{n+3}\left(w_c-\frac1{10}\sum_d w_d\right).
$$

This uses one native classifier plus a centered residual. Singletons remain exactly native while the full head still executes. Template permutation, jointly applied to nodes/demands/both edge axes, leaves the correction invariant; no atom-index embedding or flattening fixes arbitrary roles. Background is distinguished and is not permuted with foreground. Class-bank permutation permutes correction columns, not a shared cross-class allocation. The unchanged native BatchNorm remains batch-dependent in training.

## 9. Initialization, precision and pure checkpoints

Build the native seed-101 model first. Append the head under `mod.relational_template` in an isolated CPU RNG scope keyed by architecture/version/seed, restoring caller RNG; do not reseed native trimming/dropout or alter native registration order. LayerNorm starts with ones/zeros. Ordinary new linears use Xavier uniform and zero biases; source/background/delta scorers start at zero, giving uniform a/bhat, delta 0.25 and background node cost one. Foreground atom banks use independently seeded signed reduced FP64 QR of `[32,8]` Gaussian matrices, transposed/cast FP32, with rank/sign/hash verification as in the unary design.

For each relation initialize packed edge logits around the logit of these descriptor values, plus independent `Normal(0,0.2)` logit noise: spatial within/off-diagonal `0.05/0.30`; d0 and dz `0.01/0.05`; semantic `0.10/0.50`. These are modest initial dispersion patterns, not physical decay roles, fitted data or hard constraints. All entries remain sigmoid-parameterized during training. Initial QR/edge diversity is not a collapse guarantee.

Only the final bias-free 64-to-1 output weight starts exactly zero. This gives native-logit identity while computing the real nonzero graph/solver from the first forward. Earlier head gradients initially vanish behind that weight; they must become active after it moves. Do not demand all scalar gradients on update one or allow a permanently disabled graph to pass. No diversity loss, edge reinitialization, projection, temperature annealing or special head LR is introduced.

Analytic parameter inventory, including every stated bias:

| Component | Parameters |
| --- | ---: |
| Particle LayerNorm | 256 |
| Particle `128 ->64 ->32` projection | 10,336 |
| Source/background/delta scorers | 99 |
| Native context `128 ->32` | 4,128 |
| Atom banks / foreground demand logits | 2,560 / 80 |
| Packed symmetric four-channel edges `10*36*4` | 1,440 |
| Atom encoder `(42*64+64)+(64*32+32)` | 4,832 |
| Class scorer `(108*64+64)+64` | 7,040 |
| **Added / complete candidate** | **30,771 / 2,358,233** |

The new head has 24 trainable tensors, all deployed; fixed reconstruction indices/background moments add no trainable capacity. Verify actual constructor counts, aliases, names/shapes/dtypes and shared native registration, rather than trusting this table alone.

| Computation | Training dtype |
| --- | --- |
| Unchanged native path | Existing FP16 autocast/FP32 masters/scaler |
| New particle/context/atom/scorer hidden linears and GELUs | FP16 autocast; FP32 masters |
| New LayerNorm/directions, bounded node costs and mass parameterizations | FP32 |
| Observed relations, polynomial moments, beta/nu, h, W, Q and relation P-gradient | FP64 sensitive reductions; cast gradient to FP32 for the log solver |
| Surrogate kernels, duals, logsumexp sweeps, P/logP | FP32 |
| Conditional objectives/KL/reference identities, support, relational summaries and pooling reductions | FP64; compact neural feature tensors cast FP32 |
| Final 64-to-1 correction projection and centered residual | FP32 explicit exception |
| Evaluation | FP32 learned operators/log solver, same declared FP64 sensitive relation/summary core |

Explicit scopes disable autocast around actual reductions/matmuls, including recomputation; casting operands alone is insufficient. Preserve FP64 in mathematical oracle mode. Audit module and functional operators, native MHA output projections, dense/poly contractions and solver states. Do not silently use BF16, TF32, all-FP32 native training or a detached/different solver. This differs from the old unary head's all-FP32 new-head policy; new scientific controls retain this same declared precision rather than reinterpreting historical unary results as a matched precision control.

FP64 handles cancellation among expanded quadratic terms and repeated-index corrections. No negative-energy clamp is applied to Q or per-atom mismatches; allow only a `1e-10` FP64 rounding slack for nonnegativity and contracted algebraic identities on well-scaled model-generated inputs. Node/direction/relation/mass FP32 descriptor bounds use `2e-5` slack. Upper energy bounds use that actual rounded descriptor range, not an exact `[0,1]` assertion contradicted by FP32 direction rounding: if each elementary expected relation cost is bounded by Lmax, require `Q(P)<=Lmax*((sum u)^2-sum u_i^2)/h` and each atom numerator `e_kr<=Lmax*D_k`, with FP64 slack. This also handles finite marginal defects without substituting a for actual u. Preserve raw values and compare explicit nonnegative sums independently. Invalid/nonfinite matching health is fatal before backward, including when the final head weight is zero. Native nonfinite gradients follow only the unchanged scaler skip policy.

Checkpoint each **complete outer update** as one pure non-reentrant region, including its Q-gradient and 32 sweeps. Eight saved log-plan boundaries avoid retaining all outer graphs. Do not add inner checkpoints or a second whole-head enclosing checkpoint in this primary execution. Separately checkpoint the pure final readout assembly/scoring, including final P/Qcol relational summaries. R1/R4, squares, tracking powers, costs and masses are forward-local explicit arguments shared across regions, not replicated live caches on modules. Head regions contain no RNG, BatchNorm, native forward or logging mutation; `preserve_rng_state=False` is appropriate there. Retain original native checkpoint semantics.

No class tiling in production: batch all ten comparisons together. Smaller tiles/dense eager references are equivalence tests only. Collect bounded detached diagnostics only on original forward execution, not again during checkpoint backward. Test two outstanding forwards and exception cleanup; preserve original pair/state-cache finally/hooks. No couplings, duals, edge examples or per-jet state persist across events.

## 10. Independent correctness and mechanism references

Create references before production math. They may not import its contraction, moment, summary or solver helpers.

1. **Explicit quadratic reference:** tiny FP64 loops over valid `i!=j`, all k/l including background, and all four channels, using moment costs exactly. Independently implement scalar U/Q/KL, W gradient, repeated-index terms, per-atom mismatch/support and readout. Compare autograd derivatives and directional finite differences for P, node/edge inputs, a/b parameterizations, delta and summaries. Include derivatives of source normalization and every apparent marginal-constant term.
2. **Independent same finite program:** direct primal matrix scaling with exactly eight outer/32 inner updates, no production log-gauge/checkpoint code; build gradients from explicit quadratic loops. Compare P, intermediate outer states, costs, allocations and vector-Jacobian products of barycentres/mismatch/coverage/class scores. This verifies the finite operator, not an exact optimum.
3. **Convex surrogate references:** with a fixed outer input, solve its positive entropic subproblem independently to FP64 marginal tolerance `1e-12`, hard ceiling 100,000 sweeps, and on tiny cases by a constrained primal optimizer with nonredundant equalities. Verify feasibility/KKT, not merely a success flag. These convergence fixtures use independently constructed balanced FP64 masses; rounded FP32 source/target totals that differ must instead be checked with identical-input finite programs and their measured residuals, not silently repaired to make an impossible `1e-12` constraint pass. Finite versus converged surrogate errors are reported; selected well-conditioned balanced fixtures require plan L1 error at most `2e-3` and objective error at most `2e-3`.
4. **Continuous nonconvex small problem:** for primitive 2-by-2 plans parameterize the feasible interval by one t. J(t) is a quadratic plus separable generalized-KL terms. Use interval branch-and-bound: exact quadratic interval minima plus independent entropy-term interval minima form lower bounds, feasible midpoints form upper bounds; bisect the smallest lower-bound interval, with outward numerical error allowance, until a global objective bracket width `1e-9` or a hard one-million-interval ceiling. Include endpoints via continuous zero-log limits. Record bounds/certification and fail the reference if unresolved. This is a global reference only for those verified tiny continuous cases, not the production problem. Discrete permutation enumeration verifies discrete matching fixtures, **not** continuous fractional entropic optimization.
5. **Longer local diagnostic:** on small fixtures only, run the same initialized outer scheme with converged inner solves and a bounded larger outer budget, reporting stationarity and objective history. It is a local diagnostic, not a global oracle or a requirement that the finite production P equal a different local optimum.

Use node-identical relational fixtures, including a four-node path versus star with equal node evidence and identical edge-value histogram but different arrangement, against asymmetric templates. Verify explicit energy contrasts and nonzero dependence of the finite correspondence/readout on relations. Include a regular/symmetric case where uniform initialization can remain ambiguous; do not demand discovery of every combinatorial distinction from that initialization. A deliberately permuted isomorphic graph must preserve results.

Required edge cases: n=1/2/7/8/17/65/97/128; n<K; mask holes/wrapped copies; duplicate coordinates with differing PID/displacement; identical observations; zero node vectors; nearly coincident atoms; extreme bounded mass scores/demands/delta; constant/mixed relations; within-atom terms; all background pair types; near-canceling contraction terms; tiny foreground distinct support; and graph/data scales at representational boundaries. For singleton Q/gradient/mismatch/support and final correction obey their exact identities. Do not require source-cloning invariance that self-pair exclusion does not possess.

Predeclare:

| Comparison | Initial bound |
| --- | --- |
| FP64 independent finite values / derivatives | `rtol=1e-8, atol=1e-10` / `rtol=1e-7, atol=1e-9` |
| FP32 log-solver/head values versus FP64 with identical projected inputs | `rtol=2e-4, atol=2e-5` |
| FP32 finite head gradients versus independent finite reference | `rtol=1e-3, atol=2e-4` |
| Active equivalent FP32 whole-model logits / gradients | `2e-4/2e-5` / `1e-3/2e-4` for rtol/atol |
| Active AMP equivalent logits / gradients | `2e-3/2e-3` / `1e-2/1e-3` |
| Zero-correction native logits / native gradients | `1e-5/1e-6` / `1e-4/1e-5` |
| Immediate stored-state restoration | Exact |
| Recomputed model/moment/slow tensors | `abs(delta)<=min(1e-4,1e-5+1e-4*abs(reference))` |
| Recomputed CE | `abs(delta)<=min(2e-4,1e-4+1e-5*abs(reference))` |

Gradcheck uses FP64 step `1e-6`, `rtol=1e-3, atol=1e-5`; directional checks use steps `1e-4,1e-5,1e-6` with convergence evidence. Perturb source/target logits or free simplex coordinates, not a single normalized mass illegally. For cancellation checks retain summand-based absolute error scales and actual rounded operands, never relative error to zero. All missing cases, nonfinite values and out-of-bound errors fail; no retry-until-pass or automatic tolerance widening.

## 11. Full-model trainability, lifetime and failure tests

Prove exact native parameter/buffer initialization and relative registration, no aliases, unchanged trimmer/RNG and one execution of trim/embed/pairs/eight particle blocks/two class blocks/classifier. Compare native outputs/losses/gradients at zero correction. Reuse [typed identity policy](identity.py): initial/copied state exact; only registered FP32 BatchNorm running means/variances may use existing FP32 forward bounds after equivalent execution. Counters/other buffers/RNG remain exact. Follow [the targeted identity correction](../part_ev_transport/INITIAL_IDENTITY_FIXES.md), not suffix-based float exemptions. The optional disposable warmed/restored identity trial must not introduce production warmup or optimizer work.

With nonzero final output and perturbed mass scorers/edges, compare active complete models against independent finite inference and eager/checkpointed execution. Cover native ordinary EV, all eight State-EV branches/32 state tensors and every layerwise bias head, plus all **24 new trainable tensors** and the learned marginal/edge/normalization paths. Nonzero gradients are required over a diverse fixture union after the documented initial zero gate, not every scalar on every batch. Include finite differences/VJPs for allocation-derived summaries, not only matching energy.

Test head particle permutations, foreground-node permutations with both edge axes/demands, class relabeling, batch independence of the new head, eval whole-model permutations with trimming disabled, padding extension and masked gradients. Training native BatchNorm and stochastic trimming retain their original behavior; do not impose false whole-model training batch independence or samplewise permutation equality with positional RNG.

Run actual Ranger for 16 successful disposable updates within at most 64 attempts on a frozen balanced learnable fixture. Require finite state, a moved final output/correction, active new/native gradient families and changed atom/edge/mass parameters; mean CE over the last four successful updates must be below the first four. Repeat actual allocated-GH200 FP16/scaler execution. It is a trainability probe, not classification evidence or a seed/architecture search; no probe weights enter production.

Inject failures in masses, background moments, polynomial terms, self-pair subtraction, solver feasibility, a raw atom norm, dtype/source identity and checkpoint authority. Fail before optimizer work. Test native gradient overflow separately: attempt/data/LR advance, scaler updates, RAdam/Lookahead success state does not. Matching failures must not be relabeled recoverable AMP skips. Exercise two live graphs, exceptions at native/head/outer/readout boundaries and clean subsequent forwards; no cached previous-event P or relations may leak.

## 12. Repository map, complete continuation and corrections

Create **`part_ev_relational_template/`** and independent **`checkpoints/part_ev_relational_template/<run-id>/`**, never modifying `part_ev_class_template` or frozen outputs.

| Proposed files | Responsibility |
| --- | --- |
| `config.py`, `model.py`, `head.py` | Torch-free science/task/counts; source-pinned one-native-forward composition; bounded views, invariant residual |
| `relations.py`, `objective.py`, `matching.py`, `summaries.py` | Structured/dense relation operators, complete moments/gradient, eight-by-32 solver and allocation features |
| `oracle.py`, `fixtures.py`, `verification.py` | Independent quadratic/primal/small-problem/finite references and full-model learning |
| `precision.py`, `observations.py`, `diagnostics.py` | Native functional/operator dtype tracing, pure bounded health, resource/profiler records |
| `runtime.py`, `restart.py`, `retention.py`, `engine.py`, `metrics.py` | Locked step accounting; full-state recovery; transactional selection; finite-file evaluation |
| `protocol.py`, `benchmark.py`, `evidence.py`, `submission.py`, `status.py` | Immutable closure/data/environment authority; measured raw gates; duplicate-safe dispatch and completion |
| `scripts/submit_part_ev_relational_template.py`, `scripts/run_part_ev_relational_template.py` | Read-only plan plus phase worker/controller interfaces |
| `sbatch/submit_part_ev_relational_template.sh`, `sbatch/run_part_ev_relational_template.sh` | Frozen interpreter/source, Slurm request/environment isolation, correct child/signal exit behavior |
| `tests/test_part_ev_relational_template_*.py` | All math/model/precision/learning/restart/engine/metric/admission/benchmark/launcher and failure cases |

Minimal interfaces: four-input complete-logit `build_model(seed=101,trim=True,use_amp=False,checkpointed=True)`; `RelationalTemplateHead(H,z,posttrim_features,valid)`; `make_views_masses`; `make_relation_operators`; `relation_terms(P,relations,beta,nu,a)` returning Q/W/support; `match(...)` returning P/logP and outer-boundary health; `assemble_features`; `inventory()` and `deployment()`. No model/head interface accepts labels. Diagnostic result records are ephemeral, requested only on bounded fixtures.

Reuse [RECIPE/LR](../part_ev_fullscale/protocol.py), [Ranger](../part_ev_fullscale/optimizer.py), [streams](../part_ev_fullscale/data.py), [checkpoint primitives](../part_ev_fullscale/checkpoint.py), [metrics](../part_ev_fullscale/metrics.py) and [finite validation loader/fingerprint](../part_ev_screen/data.py). Adapt hardened [unary engine](../part_ev_class_template/engine.py), [retention](../part_ev_class_template/retention.py), benchmark/submission/evidence and [covariance evidence](../part_ev_covariance/evidence.py). Do not import unary `match` with hardcoded 128 sweeps or mutate its global SCIENCE. Shared pure algorithms may be ported with explicit new arguments; old modules/campaigns remain unchanged.

Retain applicable native-identity/all-eight-gradient admission checks because this is an addition. Replace unary-specific counts (23 new tensors, 128 sweeps, six scalars, 102-wide scoring), profile scopes and all-FP32-head assumptions with new substantive proofs. Do not inherit paired-control/multi-seed task lists or report covariance/Cholesky tests as relational correctness. Account for [AST/source compatibility and GPU-only warning-signal corrections](../part_ev_transport/COMPATIBILITY_RECOVERY.md) without blanket source-fingerprint overrides or RC environment edits.

A complete restart includes raw node/edge/demand parameters and all native buffers; ordered optimizer mapping, full RAdam moments/steps/cache, Lookahead slow weights/counter; scaler; Python/NumPy/CPU/CUDA RNG; module/native AMP/trimmer mode/counters; private loader generators; split/file/shard/seed identities and consumed cursors; attempted/successful/skipped counts; validation phase/committed records/selected hashes; and immutable source/data/environment/run identity. Per-event couplings/duals/relations are regenerated, never serialized as persistent fit state.

Enforce `attempts=successful+skipped=train_batches_consumed`, Lookahead counter `successful %6`, and `validation_batches_consumed=2500*committed_checks`. Rebuild unchanged continuous epoch-zero loaders, replay consumed raw batches **without model/backward/optimizer work**, verify private generators/next-batch hashes, then restore saved global RNG/modes. Resume full state, never selected inference weights or a reset LR clock.

Validation is transactional: commit post-attempt/pre-validation state and cursor first; run the next 2,500 batches; durably publish improving selected weights/check record; atomically commit a new complete restart/index referencing them and advanced cursor. A crash before pointer commit retries from the original cursor and cannot preserve an uncommitted best. Save at attempt zero/every 1,000, before/after checks, controlled stops and finalization. Retain two generations plus one temporary and selections referenced by either plus final deployment; fsync payload/references before pointer, then reclaim only authenticated owned orphans. Corrupt latest state requires explicitly reviewed previous-generation rollback. Unexpected uncommitted tails are discarded/recomputed from canonical committed state, with lost compute reported; replay itself never optimizes.

Immediate restoration of **every stored field**, including health, is exact. Recomputed numerical trajectories use the table bounds; RNG, loader inputs/cursors, LR, skips/scaler, modes/trimmer and discrete training state stay exact. Use versioned `relational_template_trajectory_v1`: input-defined jet/particle/singleton counts and solver iteration inventory exact; floating marginal/energy/support/gradient extrema independently valid on both paths with all raw differences; feature-defined saturation/near-zero counts explicitly observational, bounded by populations with crossing examples. Define saturation on sigmoid probabilities outside `[0.01,0.99]`, near-zero relation energies by `abs(value)<=1e-10`, predicates evaluated on stored values promoted to FP64. These diagnostics never alter inference. No name-based health exemption, optimizer tolerance relaxation or rounding-away discrepancies is permitted.

After 16 successful learning steps compare twelve continuation attempts with a disk split after three. Use a healthy fixture with no skips in this trial, so Lookahead crosses successful steps 18 and 24 on opposite sides of restoration; injected-skip behavior is a separate required test. Separate uninterrupted repeat, restored continuation and restored repeat; include real ROOT train/validation replay and validation-boundary continuation. Report fresh-from-seed repeatability separately. The [SPORC covariance clarification](../part_ev_readouts_sporc/COVARIANCE_CONTINUATION_POLICY.md) is a scoped precedent, not an amendment to this Tigris policy or resolution of its documented fresh-run moment differences.

## 13. Automatic Tigris pipeline and authenticated admission

Target `/home/ryreu/atlas/Fresh_check` using `/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python`, Linux aarch64, exactly one GH200, 12 CPUs/128 GiB host memory, two workers/four compute threads for GPU jobs. Verify actual source/environment compatibility and live account/partition/QoS/resource limits later. No RC environment change or SPORC port is authorized; x86/DDP/SyncBatchNorm is a different execution specialization.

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

After S1 software verification and S2 remote submission preflight, the later initial pipeline must queue **prepare -> benchmark -> summary -> dispatch** together. Prepare/benchmark use afterok dependencies; summary runs afterany benchmark to explain failures but exits nonzero unless every applicable S3 pre-production raw gate passes; dispatch depends afterok on summary and is already queued. Explicit auto-production authority covers **one fresh candidate**, not a full reference/unary control. After successful raw admission no second manual command is needed.

Dispatch independently authenticates preparation, required raw cases/numerics, source/data/environment hashes and live requests, and verifies owned preparation/benchmark accounting: user/account/partition, phase resources (CPU prepare, one GH200 benchmark), command/paths/dependencies/job IDs and successful terminal exit. Slurm COMPLETED or an editable green summary alone is insufficient. Missing accounting blocks admission. It then seals production authority and submits **train -> CPU full-completion gate -> evaluate -> report**. After production, the S4 completion gate authenticates exactly one million attempts, 50 correctly placed committed checks, 125,000 validation batches, coherent optimizer/cursors and selected provenance; evaluation repeats the gate. An incomplete zero-exit run cannot unlock evaluation. Its incomplete/forged-run rejection tests belong before production, not the actual full-run verdict. At S5, authenticate the complete balanced evaluation population and matching prediction chunks/checkpoint identity before publishing completed final results.

Freeze a committed dependency-complete allowlist containing every local transitive import for workers/controllers/reference timing/data/metrics. Reject relevant dirty executable source, links/escaping paths, missing closure and imports from live checkout. Verify actual Weaver 0.4.17/native source, Python/PyTorch/CUDA/cuDNN/NumPy/uproot/awkward identity and supported attention arithmetic before a costly data scan. Record source/content/environment/launch/raw proof hashes. Test import/build without live checkout. Hashes provide owned-artifact integrity, not protection against an owner rewriting every authority.

Write durable unknown submission intent **before** each sbatch; record a strictly parsed acknowledged ID afterward. Ambiguous/empty acknowledgments do not permit retries or absence inferred from squeue; reconcile exact owned scontrol/sacct command/user/path/dependency records. Use nonblocking locks, idempotence for complete chains and reviewed reconciliation for partial/unknown chains. Submit only a verified missing tail, never a second training root. Do not cancel unrelated or existing campaigns. Keep explicit terminal-job full-state recovery bounded.

Submission clears inherited rank/NCCL/foreign Slurm/allocator overrides; workers preserve allocated CUDA_VISIBLE_DEVICES, verify one GH200 and frozen interpreter, use frozen PYTHONPATH/no bytecode, and pin thread/TF32/cuDNN settings. CPU phases hide CUDA and receive no checkpoint-warning GPU signal. GPU TERM/USR1 handlers request a safe stop, wait for the child and propagate its true exit code. Initial phase ceilings: prepare 120 minutes, benchmark 330 with internal work ceiling 300, summary 15, dispatch 30, report 60, checked against live limits. Incomplete benchmark evidence fails rather than becoming success. Report uses 16 GiB RAM and an independently measured metric-child peak below 8 GiB.

## 14. Measured feasibility, arithmetic and bounded storage

The small template bank does not establish cheap execution. Required measurements use fresh disposable native-reference and candidate timing arms with matching first real-batch hashes; those are short controls, not authorized full control trainings. Production starts again from fresh seed 101.

- Real global-512 training: 20 settling plus 4,200 measured attempts, complete windows `[1000,1000,1000,1000,200]`, including fetch/transfer, native work, all outer/inner solves, reductions, CE/backward/recomputation/Ranger and ordinary diagnostics. Settling is not optimizer warmup.
- Full length: 128 valid constituents, batch 512, nonzero active head; 10 settling/40 measured backward updates, including diverse/slack-extreme/near-symmetric relations. Disable trimming only in the named stress probe. Construct raw fixtures outside timed steps; relations/solves still execute each forward.
- FP32 learned evaluation with declared FP64 core: 128k streaming validation, one authentic finite 100k file, max-length batch-256 throughput (10 settling/20 measured), batch-512 capacity (1/3) and synchronized batch-one latency (10/100).
- Three fully populated restart/selected writes each, worst complete copy/hash/storage-check/fsync/pointer/reclaim time; exact load; complete cold startup from process entry including imports/CUDA/first fetch; representative and projected late loader replay; isolated balanced 5M metric fixture; actual prediction chunk I/O/recovery.

Measure transient allocated **and reserved** GPU peaks over complete forward/backward/recomputation/optimizer/inference and adversarial cases; require `allocated<=reserved<=0.90*actual_total`. Capture host process-tree/cgroup high-water peaks including workers/metric child, below 90% allocation and no OOM events. Post-step samples cannot exclude peaks. A sum of per-process high-water marks is not a simultaneous peak; use cgroup peak or continuous tree sampling too. Four settled post-graph-free live-allocation checks may vary by at most 64 MiB; this does not replace peak measurements.

Calculated accounting at B=512/N=128, not measured peaks:

| Object/work | Size/count |
| --- | ---: |
| One all-class FP32 P/logP/kernel array | 22.5 MiB |
| One all-class FP64 promoted coupling/gradient workspace | 45 MiB |
| Two dense observed relation channels FP64 | 128 MiB; their squares add 128 MiB |
| Two tracking power banks, degrees 0–4 | Approximately 5 MiB |
| Eight saved FP32 outer input log plans | 180 MiB, plus final/readout/native graphs |
| Two E-sized arrays per inner sweep over one 32-sweep graph | 1,440 MiB as a rough liveness component, not a peak bound |
| Forbidden `[B,C,N,N,J,J]` FP64 tensor | **50.625 GiB per relation channel**, before backward; never allocate |
| Fixed logsumexp input visits | `2*8*32*B*C*N*J = 3,019,898,880` per forward |

Checkpointing avoids retaining all eight complete inner graphs; one recomputed outer still has substantial liveness. All-class operator intermediates, scalar exponentials, actual backend workspaces, readout recomputation and native allocations matter. Do not claim the final 22.5 MiB plan is the solver's memory footprint.

Dominant dense `R @ P` work is `2*C*N*N*J` MACs per outer for the two dense channels. Including eight outer evaluations and two final P/Qcol relation evaluations gives **29,491,200 MACs/jet** for these products, plus about **8,294,400 MACs/jet** for two small right-products per channel, and further dense squared-relation matvecs, tracking polynomial moments, node projections, summaries/nonlinear reductions. These are partial forward counts, not full-model FLOPs. The native backbone retains its quadratic work. Backward, eight outer checkpoint recomputations and checkpointed readout add substantial cost; report measured scopes rather than a runtime inferred from parameter count or an unsupported profiler total.

Use the larger of slowest real-data window/attempt and full-length stress step plus measured real loader-only fetch as `tau_a`; `tau_v` is measured 128k validation time, `tau_r,tau_w` worst complete restart/weight write times. For m planned continuations:

$$
T_{train}=1.30[10^6\tau_a+500\tau_v+(1105+3m)\tau_r+51\tau_w
+(m+1)\tau_{cold}+\sum_j\tau_{replay,j}+T_{audit}].
$$

Verify actual maximum save calls. Project evaluation from the slower authentic finite/streaming rate plus fifty chunk publications, selected load, startup and global metrics, with the same 1.30 margin. Record exclusions and active/allocation/queue time separately. Require measured skip fraction below 5% during admission and at production checkpoints; no compensating extra exposure.

Prefer one allocation if the full measured request fits current limits. Historical 480/24-hour defaults are not live facts; never clamp a larger projection. If short allocations are necessary, admission needs a tested finite continuation policy, at most eight predeclared continuations in the same serial production chain. Derive segment counts from measured work and growing replay costs. Dispatch queues bounded segments and completion gate together; afterany successors authenticate a controlled-stop exit 75 and committed state, no-op after full completion, and fail after unexpected/unknown failure. Reserve at least 900 seconds or worst measured save/shutdown time, whichever is larger. Do not start validation without time to finish/commit it. Full completion still gates evaluation. If no feasible reviewed policy exists, report infeasibility without fewer atoms/channels/iterations, lower batch, detaches or shorter scientific budget. Unplanned terminal recovery remains reviewed.

For `P=2358233`, reserve `W=8P+2 MiB` per selected payload and `S=24P+16 MiB` per complete restart, validating actual bytes. Peak allowance:

`4W + 3S + 5M*48 bytes predictions + 256 MiB logs + 64 MiB metadata/reports + 2 GiB proofs + 256 MiB source + 4 GiB free reserve`, approximately **7.07 GiB**.

This includes two referenced selections/final copy/temporary, two generations/temporary, fifty file-sized ten-FP32-logit/int64-label chunks and bounded raw proof. Do not persist per-event couplings/relations/embeddings, duplicate JetClass or retain every full optimizer interval. Reclaim only known authenticated owned namespaces; unrelated files cannot be deleted or credited against remaining obligations. Check free space before large writes. Actual category overruns require revised accounting and renewed admission.

## 15. Failure injection and stage-specific admission matrix

Port substantive patterns from [unary restart](../tests/test_part_ev_class_template_restart.py), [engine](../tests/test_part_ev_class_template_engine.py), [launcher](../tests/test_part_ev_class_template_launcher.py), [covariance admission](../tests/test_part_ev_covariance_admission.py) and [continuation comparison](../tests/test_part_ev_covariance_continuation_comparison.py). Keep controller stubs distinct from actual mathematical/GH200 evidence.

Inject crashes before/after payload fsync, before/after pointer commit and reclaim; during validation/selected/check publication; after attempt one million before completion marker; and during prediction chunk publication. Require exact committed references/cursors/RNG, first-tie selection, bounded files, owned-only cleanup and idempotent completion without replaying an already completed million-batch stream. Test corrupt latest, missing selected weights, disk exhaustion, stale temporaries, path/symlink escape and unrelated files surviving cleanup.

Launcher tests include ambiguous acknowledgments, concurrent/duplicate/partial dispatch, failed or foreign jobs, missing accounting, wrong dependencies/live limits, CPU summary failure, wrong source/environment, missing frozen imports, control-task injection and wrapper signal/exit failures. Remove each raw evidence family or violate each numerical limit even after resealing outer hashes. A saved green flag never substitutes for required cases and numeric reconstruction. Read-only plan/status show committed versus observed progress and recorded versus current admission.

| Gate | Required substantive evidence | Checked at / action blocked | Blocking examples |
| --- | --- | --- | --- |
| Science/input authority | Exact one candidate/recipe, four native inputs/YAML, train/val-only identities, immutable closure/environment | S1 local specification/closure → benchmark queue readiness; S2 actual runtime/source → initial submission; S3 prepared data authority → production | Extra controls/seeds, changed preprocessing/test inventory or unsupported source |
| Native preservation | Exact shared inventory/init, typed post-forward state, one native execution and all-eight active gradients | S1 local native identity/routes → benchmark queue readiness; S3 actual GH200 identity/gradients → production | Missing/changed native route, untyped buffer exemption or RNG drift |
| Graph objective | Explicit quadratic/moment/self-pair references and all learned-marginal derivatives | S1 applicable local references → benchmark queue readiness; S3 required preparation/benchmark evidence → production | Dropped constants, free slack relations or incorrect normalization |
| Finite algorithm | Independent eight-by-32 values/VJPs, convex subproblem checks and every outer feasibility gate | S1 local finite-program tests → benchmark queue readiness; S3 actual solver/feasibility evidence → production | Detached/implicit solve, unproved optimum claim, adaptive repair/fallback |
| Mechanism | Identical-unary relational fixtures, permutations, active edges/marginals/summary derivatives | S1 local relational/gradient cases → benchmark queue readiness; S3 required preparation/benchmark cases → production | Extra descriptors only, unused graph or index-dependent readout |
| Learning/precision | Real Ranger updates, nonzero-head full-model gradients, actual AMP/FP64 inventory | S1 local Ranger/precision tests → benchmark queue readiness; S3 actual GH200 learning/AMP → production | Identity-only evidence, hidden dtype change or unhealthy solver/scaler state |
| Restore/continuation | Exact full state, bounded recomputation, exact input/RNG/LR/cursors, complete independent health | S1 local complete-state tests → benchmark queue readiness; S3 actual GPU/ROOT continuation → production | Missing optimizer/slow state, numerical breach or waived bookkeeping |
| Transactions/failures | Validation/retention/completion/evaluation crash matrix | S1 software/fault tests → benchmark queue readiness; S3 authentication of required test evidence → production | Uncommitted best/cursor reused, unsafe fallback or replay optimization |
| Full resources/cost | Actual global-512/max-128 backward/recompute peaks, full timing/I/O/replay and bounded storage | S3 actual GH200 capacity, timing and measured production requests → production; S2 initial storage/request feasibility is checked separately below | OOM/margin failure, missing peaks, understated budget or untested segmentation |
| Dispatch | Prequeued controller, independent raw reconstruction, owned allocations/live limits/durable intents | S3 actual owned evidence allocations and reconstructed production requests → automatic production submission | COMPLETED/green-summary alone, unknown/duplicate/partial authority |
| Completion/evaluation gate software | Tests reject incomplete or forged training records, mismatched selected checkpoints, partial/forged prediction chunks and invalid global metrics; completion/evaluation crash and recovery tests | S1 software verification → benchmark queue readiness; S3 authentication of required pre-production test evidence → production | A gate trusts a completion flag, accepts incomplete/forged fixtures or mixes checkpoint identities |
| Remote submission preflight | Actual environment/source compatibility, storage, account/partition/QoS and feasible initial pipeline job requests | S2, before initial submission → initial pipeline submission | Unsupported runtime, insufficient initial storage, invalid account/resources or infeasible initial requests; no benchmark-derived feasibility is inferred |
| Submission software | Local source-closure, initial dependency/dispatch, durable-intent, duplicate/unknown/partial-chain and failure tests | S1 software verification → benchmark queue readiness; S3 required submission-evidence authentication → production | Dispatch omitted from the initial pipeline, unsafe retry, duplicate train root or a green-summary bypass |
| Training completion / evaluation eligibility | Actual authoritative full 1,000,000 attempts, all 50 committed checks, complete optimizer/continuation/cursor bookkeeping and the single selected-checkpoint identity | S4, after production → final evaluation | Short/incomplete/forged run, missing check, incoherent continuation or selected provenance; Slurm success alone |
| Evaluation completion / reporting | Actual complete balanced 5M validation population, matching authenticated prediction chunks and selected checkpoint, global metrics/tie/rejection conventions | S5, after evaluation → publishing completed final results | Partial population, mismatched chunks/checkpoints, shard-average ROC or incomplete results presented as final; diagnostic failure reporting remains allowed |

Every requirement is mandatory at its listed stage (S1–S5 above). Summary and dispatch reconstruct S3 production admission and required pre-production software proofs; actual S4/S5 completion artifacts are checked after training/evaluation. No benchmark accuracy threshold selects architecture or authorizes a different solver. Passing S3 admission means correct, trainable and feasible enough to run, not a classification gain.

## 16. Separately authorized scientific controls and reporting

**Decisive correspondence control:** set the relation coefficient to zero **only in the outer allocation update**, retaining the same node features, source/target budgets, slack moments, eight-by-32 inference, all relation-derived readout summaries/edges and classifier. Relations can be scored after a unary correspondence but cannot directly steer its inference. Parameter count and active readout capacity are identical. Gradients from post-hoc relation features can still train upstream unary representations; this tests the added explicit forward correspondence constraint, not absence of relational information. If the control omits now-unused per-outer Q-gradient computation, disclose measured compute reduction. Candidate improvement over this control supports joint correspondence; parity/underperformance weakens that claim even if either beats native.

**Strict relational-versus-unary control:** remove Q from inference and remove relation-mismatch/Q/contrast features. Keep nodes, masses, background unary budget, support/coverage features and finite projection program. Prune the 1,440 edge parameters, four atom-encoder relation columns (256 weights), and two scorer Q/contrast columns (128 weights): total **2,356,409 parameters**. Atom input becomes 38 and fusion 106. Disclose 1,824 fewer active parameters and reduced compute. This is a clean node-allocation counterfactual under the new finite/precision policy, not a reproduction of the older 128-sweep all-FP32 unary campaign. Existing unary final performance remains unknown here; do not invent it or launch a replacement control silently.

Additional useful controls, only after separate authorization, are fixed versus learned edges, fixed background/demands, geometry-only versus contextual relation channel, matched capacity/compute and repeat seeds. A post-training inference swap is distribution-shifting diagnostic evidence, not a trained ablation. No control is a hidden production task.

Use the accuracy-selected checkpoint for full-5M validation accuracy, explicit macro OVO/OVR AUC, confusion patterns and all rejection points. Class order is `QCD,Hbb,Hcc,Hgg,H4q,Hqql,Zqq,Wqq,Tbqq,Tbl`. Rank signal against QCD by `logit_s-logit_QCD`; main points R50 for Hbb/Hcc/Hgg/H4q/Zqq/Wqq/Tbqq, R99 Hqql, R99.5 Tbl. Predeclare supplementary native R30 for the first seven identically for reference/candidate. Preserve ceil-based signal threshold, inclusive ties, achieved efficiency and accepted counts. Zero QCD survivors give finite-sample limits, not precise infinite rejection; report uncertainty and whether threshold uncertainty is included.

Evaluate fifty finite 100k validation files, globally verifying five million entries and 500,000/class. Atomic prediction chunks/sidecars bind file/source/data/selected-checkpoint identity, dtype/shape/count and checksum; resume only matching verified chunks, never mix checkpoints. Reduce metrics globally, not shard-average ROC. Full validation overlaps selection and is not independent test. Historical official-test use stays disclosed; future test access needs a separately frozen protocol/authorization. Audit a compatible completed same-GH200 reference before claiming a matched win; otherwise qualify historical/cross-runtime comparison or seek separate control authorization. Fifty checks are not independent seeds.

Main scientific risks are rigid or collapsed templates, symmetric/local-optimum traps, overly soft correspondences, weak use of the relation term, tracking-convention artifacts, misleading repeated/contextualized clues, and slack/multiplicity shortcuts. Main engineering risks are projection defects, FP32 log-state sensitivity, expanded-cost cancellation, checkpoint lifetime errors and reduction/recomputation cost. Record them separately from an underperforming completed experiment. No CE auxiliary, model change or test tuning is an automatic remedy.

## 17. Implementation order and benchmark queue-ready acceptance

Freeze the specified four-channel/eight-atom/full-background objective, learned budgets, eight outer/32 inner composite solver, 42/108 readout, isolated nonzero graph initialization/zero final residual, mixed neural/FP64 reduction policy and all-class checkpoint execution. It requires no optimizer/exposure/information exception. A necessary exception must be flagged as a different experiment before implementation, never silently granted.

Implementation order: (1) independent quadratic/gradient/continuous-small-problem references and frozen schemas; (2) bounded features/moments/masses and exact structure-aware contractions; (3) independent finite solver and intermediate/summary VJPs; (4) invariant readout and active learning; (5) one-native-forward composition/identity/AMP/checkpoint lifetime, with actual remote cases pending; (6) full-state restart/transactional engine/finite metrics and crash/rejection tests; (7) immutable authority, raw-evidence reducer, durable launcher and initial-pipeline dependent dispatch. Applicable local verification through step 7 establishes S1 benchmark queue-ready software. Step (8), under later execution authorization, first performs S2 actual Tigris submission preflight, then submits the initial pipeline whose queued preparation/benchmark produce S3 capacity/numerical/timing/continuation evidence. Summary and the already-queued dispatcher independently reconstruct admission and automatically submit one candidate production chain without another manual command. S4 actual full training gates evaluation; S5 complete matching evaluation artifacts gate completed reporting. Preserve the old unary implementation at every stage.

**S1 benchmark queue-ready software** means the candidate and pipeline are implemented and applicable local mathematical, gradient, native-preservation, active-learning, precision, checkpoint, transaction, source-closure and submission/failure tests pass. Exact restore and bounded local trajectories are separately proven; completion/evaluation software rejects incomplete or forged fixtures. Remote-only checks are substantive encoded gates and explicitly pending; the initial-pipeline definition includes dependent dispatch. No prior GH200 benchmark run or benchmark-derived production feasibility is required for S1.

**S2 remote submission preflight** verifies actual environment/source/storage/account/partition/QoS and initial job feasibility before later authorized initial submission. **S3 production admission** requires actual queued preparation/GH200 correctness, numerical health, batch-512/length-128 backward peaks, restart and measured full-cost/continuation/storage evidence, independently authenticated and reconstructed by summary and the already-queued dispatcher before automatic production submission. **S4** authenticates actual full-training completion and selected provenance before evaluation; **S5** authenticates the complete matching evaluation population/chunks before completed reporting. Their software rejection tests belong before production; their actual completion verdicts belong after the corresponding runs.

Remote-only checks remain actual aarch64/source/package compatibility, GH200 AMP/FP64/logsumexp/checkpoint behavior, ROOT/private-generator replay, transient GPU/host peaks, full measured costs and serialization, filesystem durability/quota, Slurm accounting and live account/partition/QoS limits. None was measured or changed to write this plan. Scientific questions remain whether explicit correspondence improves beyond contextual State-EV/unary allocation, which classes benefit, whether edges reflect useful relations rather than shortcuts, and how results depend on capacity/seed/conditioning. Those are experimental questions, not promised outcomes.
