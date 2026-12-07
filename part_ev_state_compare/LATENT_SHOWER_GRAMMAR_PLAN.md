# Latent shower grammar on full layerwise State-EV

Recorded: 2026-12-06. **Implementation specification only.** This is not an
implemented model, benchmark result, training authorization or submission.
Future execution targets **one GH200 on Tigris**, with independent frozen
source and outputs. Do not change existing campaigns, environments or queues.
Do not open independent test data during implementation or admission.

## 1. Scientific question and limits of the claim

Can globally compatible interpretations of a jet's branching structure add
useful discrimination to the full, noncompact, all-eight layerwise State-EV
representation? Several locally plausible splittings might together be less
consistent with one class than another. The proposed pathway exposes posterior
evidence about the entire scaffold, rather than only a collection of local
splitting descriptors. Better final accuracy and class-wise background
rejection are hypotheses, not promised outcomes.

This document refines the starting proposal in
[the four-direction overview](FOUR_NEXT_STATE_EV_DIRECTIONS.md). The primary
design is a **conditional latent tree model with eight physical-node states
and eight internal-node split modes**, followed by a marginal-based residual
classifier. It marginalizes latent assignments on **one fixed, input-dependent
geometric tree**. It does **not** marginalize tree topologies, infer true shower
ancestry, enforce QCD factorization or define a normalized density over jets.
The word grammar describes compatible branching interpretations, not a claim
that a probabilistic context-free language model has been learned.

### Prior art and the potential contribution

- [JUNIPR](https://arxiv.org/abs/1804.09720) constructs an actual probabilistic
  jet model around a clustering-tree representation. Its normalized
  generative construction is different from our conditional latent energy.
  We must not borrow its likelihood interpretation for this classifier.
- [Binary JUNIPR](https://arxiv.org/abs/1906.10137) already refines tree-based
  probabilistic jet models for discrimination. A probabilistic tree pathway
  for jet classification is therefore not, by itself, new.
- [QCD-aware recursive neural networks](https://arxiv.org/abs/1702.00748)
  establish learned representations over jet clustering trees. A learned
  recursive shower representation is not a new claim either.
- [Structured Attention Networks](https://arxiv.org/abs/1702.00887) place
  differentiable structured inference inside neural networks. Our posterior
  pooling follows that broad principle, rather than inventing it.
- [Factor graphs and the sum-product algorithm](https://doi.org/10.1109/18.910572)
  supplies the inference foundation. Exact tree marginalization and positive
  low-rank compatibility factors are established tools.
- [Miller and Reif's parallel tree contraction](https://www.cs.cmu.edu/~glmiller/Publications/b2hd-MiRe85.html)
  motivates the execution strategy. Rake/compress is an algorithmic precedent,
  not a proposed physics or machine-learning novelty.

The possible research contribution is **context-conditioned, exactly
marginalized branching-consistency evidence that demonstrably improves a
strong State-EV classifier**, with a symmetry-safe scaffold and measured
practical execution. Extra capacity, generic tree features or a nonlinear
readout could explain any observed gain; mechanism controls are necessary.
No assertion of priority over the entire literature is made here.

### Differences from our previous additions

Selected relations turn a tree or cuts into pair descriptors. Multiscale
local-global processing exchanges pooled region features. Decay hypotheses
score a small set of candidate prong combinations. An ordinary TreeRNN sends
deterministic vectors recursively. This proposal instead sums over a joint
assignment of discrete latent states and split modes at **every** scaffold
node, then uses consistent node/edge posteriors. Contextual State-EV inputs
already contain global information: the added factorization is a conditional
inductive bias, not an assumption that physical branches are independent.

The historical 86.3151% at check 49/50 is single-seed training-time validation
from two-A100/SyncBatchNorm execution, not an independent-test result or a
runtime-identical one-GH200 control. Previous preliminary experiments do not
establish that other ideas failed or that this design will beat them.

## 2. Locked primary experiment

Preserve the reference assembled by [`model.py`](model.py): eight width-128
particle blocks, eight heads, ordinary EV and rank-32 State-EV in **all eight**
blocks, shared width-64 physics-pair stem, independent layerwise bias output
heads, two native class-attention blocks and the native classifier. Preserve
17 input features, four-vectors, mask, 128-particle capacity, preprocessing,
dropout and same-math State-EV execution optimizations. Base count: **2,327,462**.

| Decision | Primary specification |
| --- | --- |
| New pathway | Late conditional latent tree readout; no particle-block changes |
| Scaffold | Tie-aware exclusive angular/E-scheme clustering, defined below |
| Observations | Final particle states, subtree momentum/geometry, native class state |
| Node states / split modes | K = 8 / R = 8, shared semantics across nodes |
| Compatibility | Positive, context-conditioned factorized branching potential |
| Inference | Exact log-space elimination and parallel tree contraction |
| Readout | Root state, joint marginals, physical associations and dependence summaries |
| Integration | Zero-initialized logit correction added to native logits |
| Objective | Original classification cross-entropy only |
| Training | Seed 101, batch 512, 1M attempted updates, 50 validation checks |
| Production | One candidate training; no automatically added full control |
| Platform | One Tigris GH200; native BatchNorm, no DDP or SyncBatchNorm |

Three deliberate refinements of the overview are important:

1. **Multiway nodes for geometric ties**, instead of an arbitrary binary
   resolution that can break permutation symmetry or mishandle duplicates.
2. **A shared split-mode variable** factorizing sibling compatibility. This
   handles arbitrary arity without an exponential state table or left/right
   roles, while retaining dependence between sibling interpretations.
3. **Exact parallel contraction**, not only depth-by-depth bottom-up passes.
   A batch containing one long comb can otherwise impose roughly 127 serial
   levels. A simple inside/outside implementation remains the independent
   mathematical oracle; it is not silently substituted in production.

These are reasoned design choices, not empirically selected optima. If measured
cost or correctness fails admission, report that failure and propose a new
version explicitly. Do not reduce latent counts, prune branches, replace joint
inference by local softmaxes or shorten training under the same campaign ID.

## 3. Scaffold: precise geometry, symmetry and exceptional inputs

### 3.1 Inputs and distance

Build the tree **after the native trimmer has run once**, using exactly the
retained raw four-vectors and mask used by the native forward. Padding holes
are legal. Do not sort, drop or reorder the native particle path. The scaffold
builder keeps a mapping back to native retained slots.

The unchanged public wrapper inputs are points [B,2,N], features [B,17,N],
vectors [B,4,N] in **(px,py,pz,E)** channel order, and mask [B,1,N]. The new
geometry binding copies vectors to a contiguous [B,N,4] FP64 CPU buffer without
reinterpreting channels. The lexicographic key below deliberately uses a
different tuple order; that is a key definition, not an input layout change.

Use CPU FP64 for geometry and clustering. Let eps_p = 1e-6 in GeV units:

```text
pt(v)   = sqrt(max(px^2 + py^2, 0))
y(v)    = 0.5 * [log(max(E + pz, eps_p)) - log(max(E - pz, eps_p))]
phi(v)  = atan2(py, px), or 0 when pt^2 <= eps_p^2
wrap(a) = atan2(sin(a), cos(a))
d(a,b)  = (y(a)-y(b))^2 + wrap(phi(a)-phi(b))^2
m(v)    = sqrt(max(E^2 - px^2 - py^2 - pz^2, 0))
```

Require finite valid inputs and nonnegative constituent energies. Do not add
a mass-shell rejection criterion absent from the existing input contract.
Zero momenta, zero energy, spacelike numerical inputs and momentum cancellation
use the declared floors/clipping, not truth-dependent repairs. Reject an empty
jet explicitly; a one-particle jet is supported. Invalid padded values are
sanitized before arithmetic, not multiplied by zero after producing NaNs.

There is no beam distance, radius stopping condition or fixed number of
subjets: cluster to one root. This is **C/A-like exclusive angular clustering**,
not a claim of bit-for-bit FastJet C/A equivalence.

### 3.2 Near-tie connected-component rule

At each round, find the smallest active-pair distance d_min. Define the fixed
near-tie band:

```text
tau = 2^(-40) * max(1, d_min)
```

Construct a graph of active clusters with an edge for every pair satisfying
d <= d_min + tau. Simultaneously merge each nontrivial connected component into
one unordered multiway parent; leave isolated clusters active. Distances for
new clusters are then computed for the next round. At least one component
merges, so the active count strictly decreases.

A component can contain endpoints whose mutual distance is outside the band
because tied edges connect them transitively. That is the **definition**, not
an approximation to averaging all binary histories. Even a two-child node is
unordered. No physical inference depends on a low-index child winning a tie.

Preserve every valid constituent as a separate leaf, including identical
four-vectors. Identical or collinear leaves can join a multiway component;
their contextual particle states are still separate observations. Do not
coalesce duplicate particles or choose a representative state.

### 3.3 Canonical arithmetic and identifiers

Canonical physical keys are lexicographically ordered FP64 (E, px, py, pz)
tuples with signed zero normalized. Internal cluster keys use sorted descendant
physical tuples and constituent count. Keys order serialization and summation,
not a binary tie-breaking physics rule. Identical tuples may retain slot IDs
to distinguish leaves in packed buffers; this must not change the clustering
partition or conditional model up to leaf relabeling.

Recompute each parent four-vector as the FP64 sum of its original member
constituents in canonical physical-key order. This avoids child-reduction order
changing subsequent distances. Store membership as a 128-bit set; do not store
all merge histories or constituent triplets. Equal duplicate momenta have the
same sum whichever duplicate slot appears first.

For padded native length N <= 128:

```text
leaf slots:        0 .. N-1, with explicit valid mask
internal slots:    N .. N+I-1, topological child-before-parent order
node capacity T:   2*N-1
valid node count:  V = n + I
internal nodes:    0 <= I <= n-1
edges:             V-1 <= 2*n-2
root:              explicit slot, possibly a nonzero leaf slot for n=1
```

Return parent indices, child CSR offsets/indices, masks, root, arities,
membership, depth, height, physical descriptors and contraction schedule. Never
gather a sentinel -1. Every valid nonroot node has one parent; every internal
node has at least two children. Multiway nodes reduce I; they do not create
additional fake latent nodes to force binary structure.

### 3.4 What symmetry is and is not guaranteed

The mathematical model is invariant to constituent permutation and child
exchange, given the corresponding relabeled tree. Four-vector conservation,
unordered geometry, shared node/edge networks and commutative pooling provide
that property. Floating-point sums and batched neural kernels need numerical
tolerances, not a promise of bitwise permutation invariance.

The same builder binary, host libraries and raw input must reproduce its
packed scaffold exactly. Cross-platform libm changes can affect an event
arbitrarily close to the tie-band boundary. Test clear-margin examples across
implementations, audit boundary cases explicitly, and pin runtime identity.
Do not claim continuity through hard cluster boundaries or gradients through
topology. The scaffold is detached geometry; contextual neural features remain
differentiable. No Lorentz-equivariance or IRC-safety claim follows from this.

## 4. Contextual observations and neural potentials

Notation below suppresses the batch index. H_i is the final native particle
state, width 128; z is the native class representation, width 128. All learned
networks are shared across physical nodes or edges; no depth-specific grammar,
class-specific tree model or learned left/right role is introduced.

### 4.1 Subtree feature construction

Apply nonaffine LayerNorm(128, eps=1e-5) to sanitized valid H, then a biased
128->64 linear and exact GELU to obtain L_i. With membership M_vi:

```text
mean_v = sum_i M_vi * L_i / n_v
energy_mean_v = sum_i M_vi * q_i * L_i / sum_i M_vi * q_i
q_i = E_i / E_root, or 1/n if E_root == 0
```

If the energy denominator for a node is <= 1e-12, use its unweighted mean.
Make both branches numerically safe before selecting with `where`. H remains
connected to the backbone. Geometry, membership and energy weights are
detached; there is no learning through the clustering decisions.

Use one FP32 membership bank and two batched matrix multiplications. Do not
expand a [B,T,N,64] membership-feature product. Outputs are FP32. Send the
following 16 physical node features from CPU FP64 to GPU FP32:

| Index | Feature |
| --- | --- |
| 0 | log(clamp(pt_v / sum_leaf_pt, exp(-12), 1)); if sum_leaf_pt=0 use n_v/n |
| 1 | log1p(m_v / 1 GeV) |
| 2 | asinh(y_v - y_root) |
| 3,4 | sin and cos of wrapped phi_v - phi_root |
| 5 | log1p(n_v) / log(129) |
| 6 | log1p(depth_v) / log(128) |
| 7 | log1p(height_v) / log(128) |
| 8 | log1p(arity_v) / log(129) |
| 9 | Leaf indicator |
| 10 | E_v/E_root, or n_v/n when E_root=0 |
| 11 | log1p(max child-to-parent angular distance squared); leaf=0 |
| 12 | Child energy-fraction entropy / log(arity); leaf=0 |
| 13 | m_v / (E_v + eps_p) |
| 14 | Sum of squared child energy fractions; leaf=0 |
| 15 | Indicator arity > 2 |

Depth is distance from the root; height is maximum distance to a descendant
leaf. Child energy fractions use child counts/n_v when E_v=0. Evaluate entropy
with the 0 log 0 = 0 convention; do not evaluate log(0) in an unsafe branch.
The all-zero-pt fallback is applied before the log/clamp in feature 0.

Concatenate [mean64, energy_mean64, physical16] into width 144. Encode with
biased Linear144->128, exact GELU, biased Linear128->64 and nonaffine
LayerNorm64(eps=1e-5), giving F_v of width 64.

For parent v and child c, the eight directed edge descriptors are:

```text
E_c/E_v; sum_leaf_pt(c)/sum_leaf_pt(v); n_c/n_v;
asinh(y_c-y_v); sin(wrap(phi_c-phi_v)); cos(wrap(phi_c-phi_v));
log1p(d(c,v)); m_c/(E_v+eps_p)
```

The first two fractions fall back to n_c/n_v on a zero denominator. These are
parent/child directions, not an arbitrary orientation between siblings. Compact
valid node/edge rows across the whole batch before MLPs; use packed indices to
restore tensors. Do not execute a Python MLP call for each node or jet.

### 4.2 Potentials, bounded scales and child symmetry

Let center1 subtract the mean over states. Let center2 subtract both axis means
and add the grand mean, for each matrix independently. Define:

```text
U_v[s]   = center1(tanh(Linear64->8(F_v)))
G_v[s,r] = center2(tanh(reshape_8x8(Linear64->64(F_v))))
E_vc[r,s]= center2(tanh(reshape_8x8(edge_MLP(F_v,F_c,edge8)))) / sqrt(arity_v)
edge_MLP: biased Linear136->64, exact GELU, biased Linear64->64
```

G is used only at internal physical nodes; E only at valid edges. U is bounded
by 2 in absolute value and centered; G is bounded by 4; E by 4/sqrt(arity).
Bounds follow from the specified centering, not from silently clipping
potentials later. The arity scale is part of the model definition: it limits
high-degree energy accumulation but does not remove genuine branching support.
No learned temperature, unbounded gate or auxiliary latent-loss coefficient is
introduced initially. These choices sacrifice some unconstrained energy scale
for stable trainability and interpretable failure diagnostics.

The same edge MLP handles every child. Swapping two children swaps their
edge/state observations, leaving the factor unchanged. It is **not** necessary
to force their edge matrices equal when their observations differ. Never sort
children by a learned score, assign harder/softer binary roles or inject slot IDs.

## 5. Conditional latent model and the reference inference equations

Each physical node v has s_v in {1,...,K}; each internal physical node v also
has t_v in {1,...,R}, where K=R=8. Conditional on H, V and the fixed scaffold T:

```text
S(s,t) = sum_v U_v(s_v)
       + sum_internal_v G_v(s_v,t_v)
       + sum_edges_(v,c) E_vc(t_v,s_c)
P(s,t | H,V,T) = exp(S(s,t)) / Z(H,V,T)
```

All valid assignments are summed; no MAP decoding, sampling, top-k labels,
Viterbi path, EM detachment or class-label-selected interpretation is used.
P is normalized over **latent assignments for the observed jet**, not over
possible observed jets. Z is not a generative likelihood or QCD probability.
The observations are contextual, so branches are not statistically independent
measurements even though the conditional energy has a tree factorization.

After summing the split mode at a node of arity d, its branching factor is:

```text
psi_v(a,b_1,...,b_d)
  = sum_r exp(G_v(a,r)) * product_c exp(E_vc(r,b_c))
```

This is a positive R-component factorization. Siblings become dependent after
the common mode is marginalized. It is not an arbitrary K^(d+1) compatibility
table: finite R, shared edge networks and the lack of direct sibling-pair
factors restrict representable interactions. Contextual features can supply
additional dependence but do not make the factorization unrestricted.

### 5.1 Independent inside/outside oracle

Implement a straightforward FP64, small-batch depth-ordered reference first.
It must not share the contraction bookkeeping of the production algorithm.
Let I_v(s) be subtree log evidence given s_v=s, and O_v(s) the outside log
evidence excluding U_v and the subtree factors:

```text
I_leaf(s) = U_leaf(s)
m_c(r)   = logsumexp_s [E_vc(r,s) + I_c(s)]
I_v(s)   = U_v(s) + logsumexp_r [G_v(s,r) + sum_child_c m_c(r)]
O_root(s)= 0
L_v(r)   = logsumexp_s [O_v(s) + U_v(s) + G_v(s,r)]
O_c(s)   = logsumexp_r [E_vc(r,s) + L_v(r) + sum_other_children m(r)]
log Z    = logsumexp_s I_root(s)
```

Recover node and local joint marginals by normalized local log beliefs. Use
explicit sibling sums or stable prefix/suffix sums in the oracle, not the
subtraction of nonfinite log messages. The production contraction below must
agree in values and gradients, including arbitrary arity and long combs.

## 6. Production inference: exact elimination and parallel contraction

### 6.1 Collapse physical states into a mode-only tree

For an internal node v, t_v is retained. Eliminate the physical state s at
each node locally. For a leaf l with parent v:

```text
leaf_l(t_v) = logsumexp_s [U_l(s) + E_vl(t_v,s)]
```

At the physical root r when it is internal:

```text
root(t_r) = logsumexp_s [U_r(s) + G_r(s,t_r)]
```

For an internal nonroot node v with parent p, define the mode bridge:

```text
W_pv(a,b) = logsumexp_s [E_pv(a,s) + U_v(s) + G_v(s,b)]
```

The mode unary B_v is the sum of direct-leaf messages, plus root(t_v) only at
the root. The remaining graph is the tree of I internal nodes, with R=8 states
per vertex and I-1 pairwise bridges. Summing it has **exactly the same Z** as
the original model. It handles large arity without an 8^(d+1) tensor.

If I=0, the root is a single leaf: q_root=softmax(U_root), there are no modes,
edges or contractions, and the new logit correction is exactly zero. Do not
fabricate a mode or count padded states as latent assignments.

### 6.2 CPU schedule, independent of learned potentials

Use the undirected mode tree, preserving its original root. Precompute this
schedule with the geometry, before neural inference:

1. **Rake:** remove all nonroot degree-one vertices simultaneously.
2. On the remaining tree, select a maximal independent set of nonroot
   degree-two vertices, greedily in canonical geometry-key order.
   **Compress** those vertices simultaneously.
3. Repeat until only the root remains.

Adjacent compressions are forbidden; removed nodes can share a retained
neighbor. Compressing a degree-two vertex adds the unique shortcut between its
retained neighbors. A tree cannot already have that shortcut or produce a
duplicate shortcut without a cycle. Edges carry explicit axis orientation;
transpose a table when its stored orientation differs from the required one.

Rake/compress gives a constant-factor shrink on trees rather than a pass for
each original depth. Allocate **16 rounds** for I<=127 and validate schedule
completion in the CPU builder; exceeding the bound is a correctness failure,
not permission to truncate inference. For a tree of m>=2 mode vertices with L
nonroot leaves, there are at most L-1 nonroot degree>=3 vertices, so at least
m-2L nonroot degree-two vertices. Raking can disqualify at most L of those
from degree-two compression. A maximal independent set in their path forest
has at least a third of its vertices. Thus the full round removes at least
`L + max(0,m-3L)/3 >= m/3` vertices. Repeated integer shrink reaches one
from 127 in fewer than 16 rounds. Test this bound and every schedule invariant
exhaustively on small trees and with the larger adversarial fixtures.
The ordinary chain and comb cases must exercise compression, not evade it.
Empty subphases are skipped from CPU metadata, without GPU `.item()` polling.

Batch the same round/subphase across all jets. GPU loops are over <=16 rounds
and bounded chunks of packed elimination events, **not jets, nodes or leaves**.
The schedule is fixed for the forward/backward and does not depend on learned
energies. Different valid elimination orders give the same distribution in
exact arithmetic; numerical tolerance, not byte equality, applies to that test.

### 6.3 Rake and compress algebra

For a removed leaf b with retained neighbor a:

```text
message(a) = logsumexp_b [W_ab(a,b) + B_b(b)]
B_a <- B_a + message(a)
P(b|a) = softmax_b [W_ab(a,b) + B_b(b)]
```

Several raked leaves can update one neighbor. Pack them in power-of-two arity
buckets, pad with additive **zero** messages and use a fixed pairwise reduction
tree. Bucket capacity is less than twice the actual incoming count. A padded
child must not contribute log(8). Avoid floating atomic scatter-add for these
reductions. Store the removed unary, oriented edge and neighbor identity on
the reverse tape; retaining raw graph-connected operands is sufficient.

For a compressed degree-two node b between retained a and c:

```text
A(a,b,c) = W_ab(a,b) + B_b(b) + W_bc(b,c)
W_new(a,c) = logsumexp_b A(a,b,c)
P(b|a,c)  = softmax_b A(a,b,c)
```

The [8,8,8] labels here refer to **latent states**, not triples of constituents.
Process at most 1,024 elimination events per tensor chunk, preserving operation
order and the exact algebra. No dense constituent-cubic tensor is permitted.

Center each updated unary or bridge by subtracting **one scalar mean for the
whole vector/matrix**, recording that scalar as a differentiable partition
offset. Track all such offsets from initial mode construction onward. They
preserve normalized marginals and reconstruct the true log Z. Do not row-
normalize shortcut bridges or apply center2 to them: that changes the model
unless compensating unary changes are derived and implemented.

Use immutable/versioned value tables and functional gather/index-copy or
concatenation. Never overwrite an autograd-saved potential, use `.data`, or
detach the tape. Every removed vertex has one tape record; shortcut creation
is linear in I. Functional table copies and saved backward tensors can still
increase memory traffic substantially and belong in measurements.

At the last root, q_mode_root=softmax(B_root); log Z is logsumexp(B_root) plus
all saved scalar offsets. Keep log Z for correctness and diagnostics, **not
as a classifier input** that could exploit gauge/count effects.

### 6.4 Reverse the tape to obtain mode marginals

Reverse subphases and rounds. For a raked leaf:

```text
J_ab(a,b) = q_a(a) * P(b|a)
q_b(b)    = sum_a J_ab(a,b)
```

For a compression, the shortcut joint J_new_ac is already available:

```text
J_abc(a,b,c) = J_new_ac(a,c) * P(b|a,c)
J_ab(a,b)   = sum_c J_abc(a,b,c)
J_bc(b,c)   = sum_a J_abc(a,b,c)
q_b(b)      = sum_(a,c) J_abc(a,b,c)
```

This recovers every original mode edge joint and node marginal. Shared retained
endpoints are read-only within a subphase; restored edge/node destinations are
unique. Do not average inconsistent marginals to hide a bookkeeping error.
Compute equivalent normalized log beliefs where needed for dependence features;
avoid taking the log of a rounded, underflowed FP32 probability.

### 6.5 Recover physical states and local joints

Required outputs are q_v(s), mode marginal nu_v(t), same-node joint
eta_v(s,t), and parent-mode/child-state joint xi_vc(t,s). For an internal root:

```text
eta_root(s,t) = q_mode_root(t) * softmax_s [U_root(s)+G_root(s,t)]
q_root(s)    = sum_t eta_root(s,t)
```

For a leaf l:

```text
xi_vl(t,s) = q_mode_v(t) * softmax_s [U_l(s)+E_vl(t,s)]
q_l(s)    = sum_t xi_vl(t,s)
```

For an internal nonroot v whose parent is p:

```text
C(s|a,b) = softmax_s [E_pv(a,s)+U_v(s)+G_v(s,b)]
T(a,s,b) = J_mode_pv(a,b) * C(s|a,b)
q_v(s)   = sum_(a,b) T(a,s,b)
eta_v(s,b) = sum_a T(a,s,b)
xi_pv(a,s)= sum_b T(a,s,b)
```

Use the same 1,024-event chunk limit. Keep all these operations on the normal
autograd graph. Do **not** obtain detached marginals with
`autograd.grad(logZ, ..., create_graph=False)` and then feed those to the
classifier. Classification gradients must differentiate through posterior
inference; the model learns compatibility from how it affects the output.

All valid marginals sum to one. Eta's state/mode marginals equal q/nu; xi's
parent-mode/child-state marginals equal nu_parent/q_child. Additionally, with
the final potentials treated as independent inputs:

```text
d logZ / d U_v(s)   = q_v(s)
d logZ / d G_v(s,t) = eta_v(s,t)
d logZ / d E_vc(t,s)= xi_vc(t,s)
```

These identities do not apply unchanged to raw pre-tanh/centering MLP outputs;
their gradients include the chain rule. They are strong tests of exact
elimination, offsets, masking and reverse reconstruction.

## 7. Marginal readout, initialization and exact parameter budget

### 7.1 Features exposed to the classifier

For I>0, define weights over internal physical nodes:

```text
w_v = 0.5/I + 0.5 * E_v / sum_internal_u E_u
```

If that energy sum is zero, use uniform 1/I. Edge (v,c) has weight w_v/arity_v.
Both node and edge weights sum to one. All weights are detached physical
quantities; the count term prevents a long soft branch from disappearing.
This pooling choice is an explicit inductive bias, not an unbiased estimator
of shower likelihood. An internal constituent contributes to several scales;
that repeated membership is intentional, not independent observations.

Encode the internal-node physical16 descriptor through biased Linear16->32,
exact GELU and nonaffine LayerNorm32(eps=1e-5), giving f_v. Concatenate:

| Readout component | Width |
| --- | --- |
| Native class representation z | 128 |
| Physical root posterior q_root | 8 |
| Sum_v w_v eta_v, flattened | 64 |
| Sum_(v,c) w_v/arity_v xi_vc, flattened | 64 |
| Sum_v w_v q_v(s) f_v, flattened state-by-feature | 256 |
| Sum_v w_v nu_v(t) f_v, flattened mode-by-feature | 256 |
| Weighted local state/mode and mode/child-state mutual information | 2 |
| **Total** | **778** |

The last two scalars are weighted means of **local** mutual information,
divided by log(8). For example:

```text
MI_v = sum_(s,t) eta_v(s,t) * [log eta_v(s,t)-log q_v(s)-log nu_v(t)]
```

Use corresponding local xi marginals for the edge statistic. MI of the pooled
joint is not the same quantity and must not be substituted. Compute the log
beliefs directly during normalized log-space reconstruction. A zero underflowed
probability multiplies a finite log ratio, not log(0). These are readout
features, **not** entropy/diversity auxiliary objectives. Small floating-point
negative MI is diagnosed against a numerical bound, not clamped to hide errors.

Apply biased Linear778->128 and exact GELU, then **bias-free Linear128->10 in
FP32**. Subtract the mean correction over the ten classes and add it to the
native logits in FP32. No extra softmax is applied before cross-entropy.
For singleton jets, set all internal summaries to zero and multiply the final
correction by the exact indicator I>0; native logits are retained exactly.
No raw log Z, topology ID, event ID, true class, cross-jet state or observer
variable reaches the readout.

The native z input can support a generic extra nonlinear classifier; this is
one reason a gain alone would not establish a structured-inference mechanism.
The state-conditioned physical summaries preserve more useful information than
latent frequencies alone, but latent labels are not physically identified.

### 7.2 Initialization and RNG contract

Construct the entire native reference first with seed 101 and preserve its
parameter/buffer names and values. Initialize the new module in an isolated
**CPU generator-state fork** using a documented stable hash seed from
`101:latent-shower-grammar-v1`. Seed the CPU default generator inside that fork;
do not accidentally modify CUDA generators with a process-wide manual-seed
operation. Restore the CPU generator state afterward.

Use Xavier-uniform new linear weights and zero biases, except that the final
128->10 weight is **exactly zero**. All new LayerNorms are nonaffine. There is
no additional dropout or BatchNorm. Initial potentials are nonidentical random
functions of context, avoiding the exactly symmetric all-zero latent solution;
the classifier nevertheless begins at native logits because its output weight
is zero. Do not multiply two zero-initialized gates together.

The first backward is expected to update only the new output projection among
head parameters; earlier head gradients can be zero at that instant. After
the output becomes nonzero, all intended head tensors and native branches
must receive finite, nontrivial gradients on an active fixture. Zero output
initialization is a starting identity, not a guarantee that training remains
close to the baseline or converges to a better solution.

### 7.3 Count to guard in preparation and tests

| New component | Parameters |
| --- | ---: |
| Leaf projection 128->64, biased | 8,256 |
| Node encoder 144->128->64, both biased | 26,816 |
| State unary 64->8, biased | 520 |
| Same-node state/mode 64->64, biased | 4,160 |
| Edge encoder 136->64->64, both biased | 12,928 |
| Physical readout 16->32, biased | 544 |
| Fusion 778->128, biased | 99,712 |
| Output 128->10, bias-free | 1,280 |
| **Added** | **154,216** |
| **Native plus grammar** | **2,481,678** |

There are ten new linear layers, nine with bias: **19 new parameter tensors**.
No trainable latent embeddings, scales, normalization affine parameters,
class-specific copies or topology parameters are omitted from this count.
Assert actual named-parameter inventory, total and unique storage identities.
Attach the head once under `mod.shower_grammar`; do not register aliases of
native modules or copy them into a second backbone.

### 7.4 Explicit tensor and ownership interfaces

Use a versioned `TreeBatch`/`TreeHandle` contract, not undocumented module
attributes. For a padded batch B,N and T=2N-1, the scaffold contains:

```text
valid_node, is_internal: bool [B,T]
parent:                 int32 [B,T], sentinel only at root/invalid slots
child_offsets:          int32 [B,T+1]
child_indices:          int32 [B,2N-2], plus per-jet used count
root, n_leaves, n_internal: int32 [B]
membership:             bool [B,T,N]
node_physical:          float32 [B,T,16]
edge_physical:          float32 [B,2N-2,8], aligned to child CSR entries
packed row maps:        int32 CPU / int64 device, explicit jet and slot IDs
contraction schedules:  <=16 rounds of packed rake/compress records
```

The C ABI uses fixed-width scalar types, explicit B/N/capacities, caller-owned
contiguous buffers and a version/size field; it does not expose Python or C++
object layouts. Index arrays convert to the device indexing dtype once during
bulk transfer. Produce compact valid-node/edge/leaf row maps on the CPU from
already known masks, rather than inducing GPU nonzero/size synchronizations.
All valid indices and used lengths are bounds-checked before device gathers.

Neural tensors are H [B,N,128], z [B,128], F [B,T,64], U [B,T,8], G
[B,N-1,8,8] on packed internal slots, and E [B,2N-2,8,8] on packed valid edges,
each with explicit masks/maps. Q is [B,T,8]; nu [B,N-1,8]; eta
[B,N-1,8,8]; xi [B,2N-2,8,8]. Invalid entries are zeroed for pooling, not
treated as latent variables. Compact evaluation is encouraged but must expose
equivalent logical shapes. Readout returns delta [B,10] and detached small
health summaries; the public model returns only logits [B,10].

For a jet with I internal vertices, preallocate at most 2I-1 mode-unary
versions and 2I-2 mode-edge versions (zero edges for I<=1). Rake creates at
most one updated unary per touched neighbor, bounded by raked vertices;
compression creates one shortcut edge per removed vertex. Tape references
versions explicitly; it never overwrites a prior value needed for gradients.
Use packed batch offsets, not the maximum buffer capacity as a latent count.
No tensor/memory owner survives the batch except ordinary autograd needs,
native state and small detached diagnostic accumulators.

## 8. Numerical contract and collapse monitoring

All master parameters and optimizer state are FP32. Follow the pinned native
FP16 AMP training policy and GradScaler; run evaluation under the existing
FP32 policy. TF32 stays disabled. Native normalization, EV and State-EV
precision/execution behavior is unchanged. Do not convert the whole model to
half or substitute BF16 without a separately reviewed benchmark.

New MLP linear outputs may use training autocast, but the following execute in
autocast-disabled FP32: LayerNorms for new features, membership pooling,
potential tanh/centering/arity scaling, elimination, all logsumexp/softmax,
partition offsets, posterior reconstruction, mutual information, summary
accumulation, final output projection, correction addition and loss input.
Cast outputs explicitly at the precision boundaries; instrument observed
activations and sensitive operations, not only parameter dtypes. Native
post-forward buffer casting/BatchNorm policy must be inherited verbatim and
tested against the source-pinned reference.

Use normalized log messages throughout inference and reverse reconstruction;
probability-domain equations in Sections 6-7 specify the algebra, not a demand
to repeatedly exponentiate and renormalize intermediate joints. Exponentiate
only normalized final beliefs as required by pooling. No exponentiation of
unnormalized total energies, posterior clipping, silent NaN replacement,
ad-hoc epsilon posterior smoothing or detached normalization is allowed.

Compact valid rows before softmax. Dummy padded tensors may hold finite zeros
for safe gather, but masks must remove them before summation and latent
counting. Never softmax an all-minus-infinity row. A padded edge has additive
zero log-message, not an extra latent state sum. Denominators are made safe
before conditional selection; NaN*0 is not masking.

### Monitoring without a new training objective

Record small aggregate diagnostics at validation/benchmark boundaries:

- Occupancy, effective state count and entropy of q/nu; maximum posterior and
  fraction near saturation, separated by node arity/depth and jet size.
- Magnitudes and saturation fractions of raw/bounded U/G/E; coupling norms,
  mutual information, correction/native logit RMS and gradient norms.
- Fraction of multiway merges, tree heights, contraction rounds and zero-energy
  fallbacks; scaffold time, exposed CPU wait and posterior consistency error.
- Each head parameter tensor's finite gradients and early update magnitude;
  all native State-EV branches remain active.

Latent labels are exchangeable. Occupancy imbalance is not automatically
collapse; useful rare modes may be class-dependent. Conversely, uniform states
and negligible coupling can indicate that a generic readout is doing the work.
Inspect both marginal dependence and sensitivity to couplings. Do not force
balanced usage, attach truth shower labels, reseed states during training or
add an entropy penalty after looking at validation without a new experiment.

Forward nonfinite energies, logits or posterior calculations are fatal before
backward/optimizer updates. AMP overflow can skip an update only through the
normal scaler path, with the attempted/successful counters distinguished and
the measured skip ceiling enforced. A low skip rate does not excuse invalid
posterior arithmetic.

## 9. Efficient scaffold backend and asynchronous execution

### 9.1 New owned CPU backend, not the selected-relation backend

Implement a small standalone **C++17 C-ABI shared library**, loaded through
ctypes, with batched contiguous input/output buffers. It must implement this
document's multiway near-tie algorithm, not reuse a binary selected-tree
backend with different tie semantics. Do not import the selected-relations
loader, extra track channels, old compiler manifests or recovery authority.

Use an active-pair priority queue with lazy removal of stale entries. Gather
all live edges within the current tie band before merging components;
recompute only distances involving newly formed clusters. At most O(n^2)
pair candidates are created across a jet's merges, with O(n^2 log n) heap work
and O(n^2) canonical member summation. An O(n^3) full-matrix scan after every
binary merge is not the intended primary backend. Count actual operations
and benchmark degenerate ties rather than relying solely on asymptotics.

One batch call uses four std::thread workers over disjoint jets. No OpenMP,
PyTorch C++ API, pybind dependency, external FastJet installation or per-jet
Python dictionaries are needed. A ctypes CDLL call releases the GIL. Catch C++
exceptions inside the ABI; return explicit status/error codes, required buffer
sizes and ABI version. Validate capacities and index ranges before any write.
No exception or C++ container crosses the C boundary.

Prepare compiles the frozen source once, outside the source inventory, into
`backend/libshower_tree_v1.so` with:

```text
-O3 -std=c++17 -fno-fast-math -fno-associative-math -ffp-contract=off -pthread
```

Do not use `-march=native`, fast-math, compiler auto-downloads or user-global
extension caches. Hash source, header, binary, flags, resolved build compiler
and build banner. Workers load the same admitted binary; they must not rebuild
it or require the current compiler executable/banner to remain unchanged when
that compiler is not used. Verify actual resolved runtime dependency closure,
library hashes, machine/ABI and smoke-test outputs. Do not require a library
solely because an older environment happened to load it: modern glibc may
provide pthread functionality without a separate loaded libpthread. No
hard-coded libomp/libgomp choice is relevant to this std::thread backend.

Compiler provenance alone is not runtime compatibility evidence. Conversely,
changed loaded libraries/binary or failed parity require explicit recovery,
not an automatic waiver. Keep existing environments and selected caches intact.

### 9.2 Overlap with the unchanged native backbone

Primary forward ordering:

```text
native trim once
  -> bulk retained-v/mask D2H into pinned buffers; record copy-stream event
  -> background host worker waits on event, calls batched scaffold backend
GPU concurrently: unchanged embed -> all eight blocks -> native class route
  -> await scaffold result, bulk packed metadata/descriptors H2D
  -> contextual features -> potentials -> exact inference -> correction
```

The copy stream waits on the stream that produced trimmed v/mask; GPU reads
do not race modifications of those tensors. A host worker never reads a pinned
buffer before its event completes. CPU work depends only on detached geometry,
not GPU contextual states. Measure exposed wait at the join point: overlap is
a hypothesis, not free tree construction.

A per-forward TreeHandle owns pinned buffers, future/event, CPU metadata,
device metadata and errors. Device indices/membership remain immutable until
their backward consumers are finished. Do not recycle storage merely because
the forward returned; a second forward before backward must receive distinct
device metadata. Use a bounded two-slot host staging pool and at most one
in-flight geometry future per model. The native pair caches already preclude
arbitrary concurrent forwards on the same module. Join/close failed handles
and pending copies before reusing/freeing buffers or writing a checkpoint.

The correctness reference is synchronous execution of the **same** compiled
scaffold, with an independent small Python geometry oracle for tests. If safe
overlap cannot be implemented or its end-to-end budget fails, record a failed
primary benchmark and propose an execution revision explicitly; do not hide a
slow synchronous production path behind successful parity.

Use 12 allocated CPUs and 128 GiB host RAM: main Torch threads=4, tree workers=4,
two loader workers with Torch threads=1 each, OPENBLAS_NUM_THREADS=1 and
MKL/OMP limits consistent with the main Torch cap. This is a budget, not a
guarantee that libraries obey it: observe threads, CPU utilization and RSS.
No nested per-jet thread pool, process-per-node or dataset-wide tree cache.

## 10. Repository integration and implementation sequence

### 10.1 Read and preserve these contracts at implementation time

- [`part_ev_state_compare/model.py`](model.py): full `state_layerwise` builder,
  bias heads, state branches and base parameter identity.
- [`part_ev_class_hypothesis/model.py`](../part_ev_class_hypothesis/model.py):
  source-pinned native-forward subclassing, initial identity and cache cleanup.
  The grammar does not need that model's special attention capture/readout.
- [`part_ev_class_hypothesis/config.py`](../part_ev_class_hypothesis/config.py),
  [`engine.py`](../part_ev_class_hypothesis/engine.py),
  [`restart.py`](../part_ev_class_hypothesis/restart.py),
  [`precision.py`](../part_ev_class_hypothesis/precision.py): lifecycle, Ranger,
  stream and numerical precedents, **not permission to reuse paired-task or
  hard-coded head inventories unchanged**.
- [`SELECTED_RELATIONS_GUIDE.md`](../part_selected_tigris/SELECTED_RELATIONS_GUIDE.md):
  understand tree-construction bottlenecks and the old extra-feature distinction.
  No selected input/backend dependency belongs in this candidate.
- The installed, frozen ParticleTransformer forward and native attention/state
  implementations: audit actual arithmetic and preserve it. Do not approximate
  a forward from memory or make a brittle signature guard accept unknown math.

### 10.2 Future file ownership

Create an independent `part_ev_shower_grammar/` package containing config,
geometry/backend binding, C-ABI source/header, features, potentials, inference,
readout, model, precision observations, verification, runtime, restart,
benchmark, evidence, protocol, engine, submission and README modules. Add owned
scripts `run_part_ev_shower_grammar.py`, `submit_part_ev_shower_grammar.py`,
matching sbatch wrappers and focused tests. These names are planned files,
not a claim that they exist now.

Use independent outputs under `checkpoints/part_ev_shower_grammar/<tag>/`, run
ID `LATENT_SHOWER_GRAMMAR_STATE_EV_LAYERWISE`, seed directory `seed_101`.
No old package, historical launcher or frozen source file is patched in place.
Import immutable/native helpers where their contracts match; own the
candidate-specific schemas, gates, task list and bounded-retention adapter.

Subclass the pinned native module for a thin forward integration: launch the
TreeHandle after trim, preserve the native embedding, pair view/packing, eight
blocks and two class blocks in exactly their original order, capture H_8 and z,
obtain native logits, then apply the new head. Preserve outer `.architecture`
as the value expected by existing EV/state cleanup dispatch; use a separate
study label. Run pair-stem and State-EV cache cleanup in `finally`, including
head failure. No persistent graph-connected captures live on the module.

New-head activation checkpointing is **off initially**; its irregular
elimination tape is measured directly. Keep all native State-EV checkpointing,
query chunking and pair-normalization reuse. Any later head checkpoint variant
must take immutable tree tensors as explicit inputs and pass forward/backward
parity; it must never rebuild geometry or submit a host future during backward.
No neural `torch.compile`/custom CUDA dependency in the primary design.

Deployment is the complete native-plus-grammar model, with its scientific
config, weights, admitted backend binary/source identity and runtime manifest.
Rebuilding from that bundle must reproduce the FP32 validation path, including
CPU geometry; a head-only export or a GPU-only timing path is not the deployed
classifier. ONNX/TensorRT export is not assumed. Backend thread pools and host
handles are recreated on load, not unpickled as live process objects.

### 10.3 Order of implementation and stop points

1. Lock config, source identities, feature definitions and counts; write
   independent geometry and brute-force latent references.
2. Implement/test the CPU scaffold, ABI, canonical membership, schedule and
   failure handling before using real training streams.
3. Implement features/potentials, depth-ordered FP64 oracle, state elimination,
   contraction/reverse tape and gradient identities. Small-tree exhaustive
   checks precede optimization or full integration.
4. Implement marginal readout, zero-output identity and source-pinned native
   integration. Test active gradients and all native branches.
5. Add safe overlap, batched reductions and bounded label-event chunking;
   compare the optimized path against synchronous/oracle paths.
6. Add complete checkpoint/resume, validation transactions, bounded retention,
   runtime observation, independent frozen submission and gate/dispatch tests.
7. Run CPU tests/local static checks. Only a separately authorized remote
   pipeline performs GH200 benchmark admission and possible production.

Do not start a full training to discover whether the contraction is correct.
Do not call CPU-only tests or a successful Slurm exit a passed GPU benchmark.

## 11. Correctness, symmetry and gradient test matrix

### 11.1 Scaffold and packing

- Empty jet fails clearly; singleton, two-leaf, nonprefix masks, duplicated
  four-vectors, identical directions, all-zero momenta/energies, cancelling
  transverse momentum, angular seam and mass-clipped inputs are covered.
- Known three-way/multiway ties, disconnected simultaneous tie components,
  a transitive component and points clearly just inside/outside the tie band
  match an independent FP64 construction. No arbitrary binary duplicate split.
- Parent uniqueness, root connectivity, acyclicity, child-before-parent IDs,
  arity>=2, exact membership partitions/counts and tolerant FP64 conservation
  hold. Invalid input/padding cannot become a cluster.
- Permuted constituent inputs map to isomorphic trees and descriptors. Compare
  duplicate leaves by mapped membership/isomorphism, not an arbitrary identical
  duplicate serialization. Same raw input/backend is byte-reproducible.
  Full-model permutation comparisons use eval mode and a fixed retained set;
  native random trimming/dropout must not be mistaken for a symmetry failure.
- Heap implementation agrees with a simple full-distance reference. Test stale
  heap records, all-tied components, max size and buffer-capacity errors.
- Exhaust rooted mode-tree shapes through at least eight vertices and fuzz
  127-vertex chains, stars, combs and mixed trees. Each compression set is
  independent and maximal among eligible vertices; all nodes but root are
  eliminated within 16 rounds; every original edge joint is reconstructed.
- No per-jet Python neural calls or GPU host synchronizations per merge. Test
  reversed stored edge orientations and schedule tie-order changes.

### 11.2 Exact inference and numerical oracles

- Parameterize test-only K/R: enumerate every assignment for K=R=2 on small
  trees (including a four-leaf binary tree), plus K=R=8 two-leaf trees. Compare
  log Z, q, nu, eta, xi, readout and derivatives to enumeration.
- Compare contraction to the separately implemented FP64 inside/outside oracle
  on random multiway trees, deep combs, unusual roots and batched masks.
- All-zero U/G/E gives `logZ = V*log(K) + I*log(R)`, uniform node/mode
  posteriors and independent local joints. Padded nodes add **nothing**.
- Constant shifts of potential tables change log Z by the known constant but
  leave normalized beliefs unchanged. Verify every accumulated gauge offset;
  include repeated contractions and gradients through offsets.
- Check all local-marginal consistency identities and dlogZ/dpotential
  identities. Compare gradients through a nonlinear marginal readout, not
  just gradients of log Z. Use FP64 gradcheck away from geometry boundaries.
- Relabel latent states/modes globally, with matching potential/readout axes:
  output is unchanged. Child swaps, constituent permutations and independent
  tree elimination orders agree to their declared tolerances.
- Stable tests include large allowed potentials, deep trees, arity 128, extreme
  unary inputs, zero couplings, separated components in a tie round and mixed
  batches containing one worst-depth jet among 511 ordinary jets.

Baseline float64 value tolerances: rtol=1e-9, atol=1e-10; gradient comparison
rtol=1e-7, atol=1e-9. For FP32 inference versus the FP64 oracle use rtol=2e-4,
atol=2e-5; for log Z specifically require absolute error <=
`5e-6 * max(1,V+I+number_of_edges)`, rather than a large relative allowance
on an extensive partition value. Require posterior normalization/consistency error <=3e-5
and local MI in [-2e-5, log(8)+2e-5]. Failures require investigation before
changing a bound; no max-error statistic without worst tensor/index context.

### 11.3 Integrated forward/backward and resource lifetime

- At zero output, native logits, native BN buffers, RNG consumption and native
  gradients match the unmodified reference under the same precision policy.
  The new CPU-only initialization does not perturb native/CUDA RNG state.
- Activate the output projection to nonzero fixture weights. Check all 19 new
  parameter tensors, all eight State-EV branches and layerwise bias heads have
  finite gradients; verify expected nonzero changes after several updates.
- Compare batched features/pooling to explicit tiny loops and reverse-mode
  derivatives. Native padded states do not contaminate projections or means.
- Synchronous and overlapped trees yield the same packed metadata. Test two
  forwards before backward, buffer-pool backpressure, exceptions, aborted
  copies, worker failures, cache cleanup and module destruction without races.
- FP32 active full-path comparison: rtol=3e-4, atol=1e-4 for values;
  rtol=1e-3, atol=2e-4 for gradients. AMP comparison uses rtol=2e-3,
  atol=2e-3 for values and rtol=1e-2, atol=1e-3 for gradients. Compare against
  the same precision execution oracle; FP32-versus-AMP is a separate report,
  not an exact equality claim. Log losses, scale and worst tensor paths.
- Prove sensitive dtypes by observation. Run inference under no_grad without
  relying on autograd to obtain marginals. Model eval does not start a training
  adaptation process or retain per-jet state between calls.
- Tampered backend/source, ABI mismatch, missing evidence, malformed schedules,
  nonfinite inputs and incomplete validation transactions fail closed.

Exact discrete/serialization checks remain exact. Floating trajectory checks
use fixed, reviewed numerical bounds. Do not relax both together or remove
restart checks to get a benchmark through.

## 12. Computational budget and bottleneck accounting

This addition is not presumed cheap because its parameter count is small.
At B=512, N=128, T=255 and I<=127:

- A FP32 membership [512,255,128] bank is about 64 MiB; its boolean form about
  16 MiB. Reuse the one float bank for both pools and release it when backward
  permits. Pooling costs O(B*T*N*64) multiply-adds, not just O(n) features.
- A [512,255,64] FP32 node bank is about 32 MiB. Same-node joints cost about
  16 MiB; physical edge joints about 32 MiB. Node/edge encoder activations and
  their backward saves are additional.
- Bridges and mode edges have 8x8 labels. State elimination, compression and
  reverse reconstruction use 8x8x8 intermediates. A full unchunked 65k-event
  temporary would be roughly 128 MiB; a 1,024-event temporary is about 2 MiB.
  Chunking bounds a temporary, **not all saved autograd activations**.
- Abstract latent arithmetic is O(V*K*R + I*8^3), with logarithmically many
  contraction phases and linear many elimination events. Implemented table
  versioning, kernel launch count, label chunking and backward saves can cost
  more than this expression suggests. Measure actual peak allocated/reserved
  GPU memory and allocator growth over repeated forward/backward iterations.
- The dominant new neural linears are the node and edge encoders on O(B*n)
  rows, not the one per-jet fusion. Account for both GEMMs and nonlinear/
  normalization/reduction operations. Do not infer FLOPs from walltime or claim
  exact total training FLOPs from 2*parameter_count.
- CPU FP64 clustering, heaps, canonical sums and contraction schedule cost
  roughly O(n^2 log n) per jet; these may dominate. Measure compiler/backend
  throughput, batch-tail latency, D2H/H2D time, exposed join wait and overlap.
  A fast isolated inference kernel does not establish fast end-to-end training.

For a fully binary 128-leaf jet, the specified new linears perform **11,905,536
MACs per jet**, and the two dense membership pools add **4,177,920 MACs**.
At two FLOPs per multiply-add that is about **16.47 GFLOPs per 512-jet forward
batch for those operations alone**. This is an analytic partial count, not a
total-model FLOP ratio: it excludes biases, norms/GELUs, log/exp/reductions,
structured inference, geometry, copies and native computation. Linears with
both input/weight gradients usually require two additional GEMMs in backward;
membership has no gradient with respect to its fixed geometry weights, so its
backward accounting differs. Measure full forward and backward separately and
report unsupported profiler operations rather than treating them as zero.

Admission requires peak GPU allocated and reserved memory each <=90% of the
actual reported GH200 memory, observed under real training and full-128
adversarial forward/backward. Require measured process-tree host RSS <=80% of
128 GiB, with no OOM events, unbounded staging buffers, retained graphs or
growing futures. Report cold/warm backend load time separately. Batch-one
latency and batch throughput are distinct measurements.

Profile ordinary real batches, full-128 random geometry, a long comb, all-tied
arity-128 geometry and mixed batches with one pathological tree. Contraction
must avoid depth-serial behavior; clustering must still be measured on the
worst fixture. No silently capped tree height, maximum merge count, multiplicity
subsampling, cached dataset tree bank or skipping slow jets is an optimization.

## 13. Full training contract and complete restart behavior

### 13.1 Schedule, streams and optimization

Use the official 100M training pool and existing manifest/Weaver preprocessing,
not a selected-relations feature definition. Retain official wrap padding with
a constant mask and the 128 constituent cap. One GPU has local/global batch
512, two training reader workers, fetch_step=0.01, continuous training stream
across validation checks and a separate continuous validation stream.

Use the existing `ranger_full_v1` recipe in
[`part_ev_fullscale/protocol.py`](../part_ev_fullscale/protocol.py), with the
explicit layerwise and single-GPU resource metadata overrides:

```text
Weaver RAdam + Lookahead
betas=(0.95,0.999), eps=1e-5, weight_decay=0
Lookahead k=6, alpha=0.5
no gradient clipping, no early stopping
1,000,000 attempted updates, batch 512
50 checks, each after 20,000 attempted updates, 1,280,000 validation events
for zero-based attempted step j:
  e = floor(j/20000)
  lr = 1e-3 * (0.01^(1/15))^(count of m in {35,...,49} with e>=m)
```

Keep scaler overflow behavior and successful optimizer/Lookahead counting
exactly as in the pinned reference. Attempt count advances on a scaler skip;
do not extend exposure to make up skipped updates. The total attempted input
exposure is 512M jets, not fifty full passes through 100M data. Check numbers
are reporting intervals, not full dataset epochs. No pretraining, teacher,
auxiliary reconstruction loss, latent balancing loss or per-head LR schedule.

Fresh production does not continue a benchmark's partially trained model.
Construct the native model and head, loaders and iterators under the existing
seed ordering; reset the production model RNG to 101 after iterator setup as
required by the reference, with independent loader generators. Record those
states and exact operation order. Do not let geometry threads consume any
Python/NumPy/Torch RNG.

### 13.2 What a restart checkpoint contains

Save complete model parameters and buffers, native trimming counters/state,
RAdam moments/steps, Lookahead slow weights/counter and all optimizer param
group state, AMP scaler, attempted/successful/skipped counts, next LR position,
Python/NumPy/Torch CPU/CUDA RNG states in their native representations,
training and validation stream identities/cursors and loader private generator
state, native model/submodule train/eval flags, selection/validation transaction
state, evidence hashes, backend/runtime identity and schema/source hashes.

CUDA RNG state length is observed from this GH200/runtime, not hard-coded from
an A100. Preserve byte tensors without floating conversion. Keep optimizer
and slow-weight state on the intended device after restore. Validate tensor
shape/dtype/key inventories and all discrete counters exactly.

There are no learned per-jet memories or geometry optimizer states. Tree
buffers, futures, copy events, inference tapes, marginal tables and last-batch
graphs are **not checkpoint payloads**. Drain host work/copies at a safe
completed-update boundary before saving. On resume, regenerate geometry from
the exactly replayed raw batch stream using the same admitted backend.

The continuous raw streams are reconstructed by deterministic replay without
model forward, optimizer updates or validation scoring. Rebuild iterators and
replay consumed raw batches first; restore saved model RNG and trimming state
**after** setup/replay so replay does not perturb the next model update. Log
replay walltime separately. Identical cursors without identical next inputs is
not a successful restart test.

### 13.3 Atomic retention and validation transactions

Save latest complete training state every 1,000 attempted updates, before and
after each validation transaction, and at a safe signal boundary. Use atomic
same-filesystem temporary writes, flush/fsync as supported, checksums and
rename; keep two complete restart generations. A partial temporary is never
selected. All payloads are owned by this campaign and path-validated.

Before validation, freeze its checkpoint identity, stream cursor and intended
check number. Commit accuracy/AUC and selection metadata only with the expected
event count and matching source/campaign/weight hashes. On interruption, resume
the pre-validation state and repeat that check consistently; do not double
advance the validation stream, keep a half-metric or choose a partially scored
model. Commit the post-validation complete restart before retiring its prior
recovery state. Save each check's metrics, not each check's weight file forever.

Weight-only retention is bounded to four possible payloads: best committed,
its newly written replacement/temporary, the pending validation candidate and
final weights. Deduplicate references where appropriate. Retire an obsolete
owned weight only after both retained restart generations and all committed
selection records cease to require it. No 50-check weight archive, per-step
optimizer archive, per-batch tree dump or prediction dump at training checks.

Slurm B:TERM@900 requests a safe checkpoint; the worker coordinates its host
future, finishes a safe update and exits nonzero/incomplete if the full budget
is not achieved. Evaluation cannot run on this incomplete training. Keep
checkpointing bounded in-memory as well as on disk; do not hold several full
GPU copies while saving CPU state.

Production is one long allocation. A genuine failure/preemption/timeout blocks
successors; do not silently convert it into a successful segment or submit an
unbounded chain. An explicit reviewed resume must verify old job termination,
acquire the same run lock, verify provenance and rebuild downstream dependencies
without duplicating a live writer. Resume from latest complete **training**
state, never best weights alone. A later walltime shortage is disclosed, not
hidden by shortening the experiment.

### 13.4 Restart evidence required before admission

Use active nonzero head weights and a settled scaler to compare uninterrupted,
in-memory restored and disk-restored trajectories over at least seven updates,
crossing a Lookahead synchronization and a diagnostic validation transaction.
A shortened diagnostic check interval may exercise transaction logic, but is
not a production recipe change and is never used to initialize production.
Also prove next-batch/cursor replay on actual training/validation streams;
synthetic fixed-batch replay alone is insufficient.

Two immediate serializations/restores of one snapshot require exact tensor
values, bytes where specified, counters, RNG states and metadata. Compare later
floating trajectories separately: each floating-state error must satisfy both
`abs_error <= 1e-4` and `abs_error <= 1e-5 + 1e-4*abs(reference)`; loss must
satisfy both `abs_error <= 2e-4` and `abs_error <= 1e-4 + 1e-5*abs(reference)`.
Require exact update/skip/LR schedules, raw inputs, geometry/schedules,
RNG restoration and discrete state. Report first divergence, worst tensor and
repeat-versus-resume drift. A roundtrip can be exact while a later trajectory
is numerically but not bitwise equal. Do not label those the same property.

## 14. Independent Tigris pipeline and benchmark admission

### 14.1 Resources and frozen authority

Target aarch64, partition `tigris`, **one gres/gpu:gh200**, one node/task,
12 CPUs, 128 GiB host memory, native BatchNorm. The current intended interpreter
is `/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python`; verify its
resolved executable, installed software, native source arithmetic, CUDA device
and live Slurm limits rather than assuming their future contents. No environment
installation or mutation is part of this plan's pipeline. Account
`reu-aisocial` is subject to live authorization/resource validation.

Prepare a clean, owned source snapshot with a complete hashed inventory of
relevant tracked code/config, submodule/vendor identities where applicable and
the new backend source. Exclude datasets, checkpoints, caches, build products,
untracked unrelated files, symlinks escaping the snapshot and bytecode. Dirty
relevant source fails snapshot creation; unrelated user edits are preserved.
Compiled backend outputs live in `backend/`, outside frozen `source/`.

Freeze scientific config, recipe, all feature/geometry definitions, tolerance
policy, precision, resource intent, evaluation contracts and output root in a
content-hashed launch record. Record actual package versions from canonical
environment purelib/platlib locations, not incidental vendored metadata paths.
Keep source and environment identity checks meaningful without inheriting a
foreign campaign's strict environment authority.

Workers execute only the frozen source with explicit interpreter/PYTHONPATH,
PYTHONNOUSERSITE=1 and PYTHONDONTWRITEBYTECODE=1. Sanitize stale inherited
RANK/WORLD_SIZE/MASTER/DDP/submission settings; do not erase Slurm's valid
worker CUDA visibility. Verify one visible GH200. Do not import from a later
`git pull` or update already queued scripts in place.

| Phase | Initial request | Purpose |
| --- | --- | --- |
| Prepare | 2h, CPU 8 / 64 GiB | Pin manifests, compile/smoke backend, CPU tests/spec |
| Benchmark | 5h30m, one GH200, CPU 12 / 128 GiB | All GPU correctness, restart and timing evidence |
| Summary | 15m, CPU 2 / 4 GiB | Recompute admission from raw evidence |
| Dispatch | 30m, CPU 2 / 4 GiB | Revalidate, then submit candidate production chain |
| Train | Measured recommendation, one GH200 | Full fresh 1M/50 run |
| Evaluate | Measured recommendation, one GH200 | Selected checkpoint, full 5M validation |
| Report | 1h, CPU 2 / 8 GiB | Aggregate authenticated metrics and resources |

The benchmark's internal deadline is 18,000 seconds, with 900 seconds for safe
shutdown/final evidence. If mandatory evidence does not fit, leave an explicit
incomplete/fail record. A new reviewed longer diagnostic request may be needed;
do not omit tests and call the original benchmark passed.

### 14.2 Mandatory benchmark contents

All train/validation input access is to their authorized populations only.
Freeze the benchmark sample manifests before viewing results; no independent
test file is listed or opened. Mandatory measurements/tests are:

1. CPU/backend invariants, compiler/runtime load identity, GPU precision audit,
   independent latent/gradient oracles, initial native identity and active
   full-model parity. GPU fixtures include real features and extreme topology.
2. Fresh disposable native and grammar models, sequentially to avoid mutual
   memory/throughput interference, with 20 warmup and **4,200 measured real
   training attempts** each. Use windows [1000,1000,1000,1000,200], the actual
   continuous loader/trimmer and end-to-end forward/backward/Ranger/scaler.
   This baseline timing/probe is not an extra full control training.
3. Active candidate full-128 training stress: 10 warmup/40 measured updates,
   representative and pathological scaffold shapes, then FP32 validation
   stress. Observe peak allocated/reserved GPU memory, process-tree RSS,
   allocator stability, thread counts and copy/worker lifetime.
4. Actual FP32 end-to-end validation on 128,000 events at batch 512; include
   tree building, native backbone, marginal inference, CPU transfer and metrics
   needed at training checks. Preserve its disposable validation stream.
5. FP32 fixed-128 inference batch 256, warmup 10 / measure 20; batch-one latency
   warmup 10 / measure 100. Include geometry/copies in end-to-end results and
   report device-only results separately. Never substitute synthetic timing
   for the real-data training projection.
6. Actual complete-state atomic checkpoint writes and weight-only writes, with
   size/duration/fsync observations; restart tests from Section 13.4, including
   real stream replay, active posterior gradients and exact scaffold replay.
7. At least one real finite 100k-event validation-file evaluation with workers=0,
   prediction/checksum/sidecar writes and authenticated reload. Run the full-5M
   metric-reduction code on a bounded synthetic fixture to measure CPU metric
   cost/RSS without opening independent test data.
8. Profiler ranges for D2H, CPU clustering, schedule, exposed wait, H2D,
   feature pools, MLPs, collapse, rake, compress, reverse, reconstruction,
   readout and backward. Record observed stages per executed path. An
   unexercised tied branch is not a missing-stage failure in an ordinary jet,
   but must be exercised by the dedicated tie stress fixture.

Only lightweight aggregate diagnostics persist. No persistent profiler tensor
dump, memory snapshot spanning the dataset, complete raw batch dump or large
trace archive is required; bound traces by event/time count and byte budget.
Production profiling is off except compact timing/health summaries.

### 14.3 Explicit admission gates

Require complete raw evidence for every mandatory component and independently
recompute the gate, rather than trusting a saved `passed=true`. Verify
scientific/source/runtime/backend/input-manifest identities, full algorithm
and counts, precision, exact serialization, numerical trajectory bounds,
posterior/gradient correctness, finite forward/loss/gradient state and safe
resource lifetime. Require measured AMP skips <=5% over timed attempts, no
settled restart-probe skips and no forward nonfinite values. Initial scaler
adjustments remain recorded, not deleted from timing or counting.

Memory gates are in Section 12. Throughput windows must have positive durations,
matching attempted/global-batch event accounting and no missing/duplicated
updates. Check CPU/backend time against end-to-end timing and asynchronous
joins; an overlap timer cannot exclude required work. Missing real-file I/O,
restart or pathological-tree evidence prevents admission.

Benchmark success establishes numerical/operational feasibility, **not an
accuracy gain**. Do not impose a favorable short-run accuracy threshold or
search the validation set for architecture settings during admission.

### 14.4 Runtime projection and feasibility

Let s be the slowest measured real candidate window's seconds per attempted
update. Let V be measured seconds for a 128k-event training-time validation,
W the worst complete-state write, B_w the worst selected weight write, and C
cold startup/backend/model/stream initialization time. A conservative budget is:

```text
T_train_seconds = 1_000_000*s + 500*V + 1_102*W + 51*B_w + C
requested_train_hours = ceil(1.30 * T_train_seconds / 3600)
```

The 1,102 complete writes budget covers periodic, pre/post-validation,
initial/final and safe-stop allowances even where some writes can coalesce;
51 weight writes conservatively cover repeated best replacement/final saving.
Tree/CPU/copy costs already present in s/V must not be added twice or omitted.
Print training compute, validations, writes, startup and margin separately.
Future raw replay and queue delays are not included and must be disclosed.

Project final evaluation from the slower compatible estimate obtained by
scaling real 128k validation and the real 100k finite-file path to 5M, then
include any I/O, load/checksum and global CPU metric costs not already in that
path. Avoid double-counting the metric pass. Apply 30% margin and round up.
Report GPU-hours separately from walltime; on one GH200 they coincide only for
that GPU allocation, not CPU-only phases or waiting time.

Proposed user-review ceilings are **480h training and 24h evaluation**. These
are ceilings, not requested walltimes or predictions; fetch actual partition,
QoS, account and reservation constraints at submission/dispatch. Admit only
if the measured recommendation is within both live limits and the reviewed
ceiling. Never clamp an over-limit estimate to 480h, request a fictitious short
walltime, shorten exposure, reduce the model or assume a maintenance overrun
will be harmless. Infeasibility is a useful result requiring a new decision.

### 14.5 Automatic production, exactly once within owned authority

The future reviewed `pipeline` request authorizes this candidate's complete
benchmark-gated chain, not unrelated jobs. Queue prepare -> benchmark afterok;
summary runs afterany so it can describe failure, but returns nonzero when
admission fails/incomplete. Dispatch depends afterok on a genuinely admitted
summary, and rechecks raw evidence, current limits, identities, free space and
all admission invariants before doing anything external.

Only then submit **one** fresh candidate train, its afterok evaluate, and its
afterok report. The evaluator also independently requires exactly 1M attempted
updates, 50 committed checks and authenticated selected weights. A zero exit
from a partial trainer is insufficient. No implicit native full control,
combined-idea run, SPORC submission, old-job cancellation or environment edit.

Use per-output process/file locks, canonical absolute owned paths, immutable
intent records, strict parsable Slurm IDs and durable submission journals.
Record intent before each sbatch call and the acknowledged ID immediately.
If acknowledgement is ambiguous, reconcile Slurm by unique output/job token
before retrying; never blindly resubmit a possibly live training. A duplicate
dispatch is read-only/idempotent or fails clearly. Mid-chain submission failure
is recorded with exactly which IDs exist; do not roll back by cancelling other
campaigns. Shared global locks must not serialize unrelated full trainings.

Expose plan/review/status/resume modes with no hidden writes in read-only modes.
Status reads metadata/logs and prints stale-log age, last observed attempted
step, committed checks, and `(step-last_check_boundary)/20000` toward the next
check. At a reached boundary say validation pending/running; do not call this
a live percentage through validation itself. No checkpoint/data payload is
opened for routine status. Queue/replay/stalls remain explicit ETA caveats.

## 15. Bounded persistent storage and failure policy

Do not copy JetClass data, environments or old campaigns. Persist no tree bank,
per-jet latent posteriors, batch activations or training-check predictions.
Retain compact scalar history and at most bounded diagnostic examples generated
from synthetic fixtures. Production retention follows Section 13.3.

For P=2,481,678, conservatively budget:

```text
4 * (8*P + 1 MiB)                  # bounded weight payloads/temporary
3 * (24*P + 16 MiB)                # two full restarts plus atomic temporary
5_000_000 * 48 bytes               # ten FP32 scores + one int64 label
+ 256 MiB                         # bounded logs/traces
+ 64 MiB                          # metrics, cursors, manifests/sidecars
+ 2 GiB                           # disposable benchmark/probe allowance
+ 256 MiB                         # owned frozen source allowance
+ 128 MiB                         # backend binary/build allowance
+ 4 GiB                           # shared free-space reserve
```

This totals approximately **7.20 GiB** from a new empty output root, with the
reserve included. The 24P restart allowance assumes parameter, RAdam moments
and Lookahead/serialization overhead within that measured bound. Benchmark
actual payloads; if they exceed it, recompute the budget and require admission
against the larger value, not a hoped-for parameter-byte estimate.

At dispatch/resume/phase boundaries check remaining **owned** obligations,
subtracting only authenticated already committed bytes. Check free bytes in
GiB, not rounded `df -h` text. Warn about concurrent foreign writers, but do
not resurrect speculative reservations from every historical campaign into a
surprise giant aggregate gate. A malformed foreign campaign record must not
authorize its deletion or silently consume this candidate's authority.

Warn at 4 GiB remaining free and fail safely before a write if it cannot
complete atomically while preserving the last complete state. No automatic
environment/cache/data cleanup, old checkpoint deletion, quota bypass or
deletion outside the canonical owned output. Within the owned run, remove only
retired artifacts whose references have been audited; record cleanup decisions.
An OOM/disk-full/missing hash causes a failed/incomplete phase, not invented
completion. Never discard best weights or both restart generations to squeeze
in one more update.

## 16. Evaluation, useful ablations and scientific interpretation

### 16.1 Selection and final validation

Select the highest training-time validation accuracy, keeping the **first**
checkpoint on an exact tie. All 50 check accuracies, losses, macro AUC and
health summaries retain step/population/campaign/weight identities. Do not
select by test accuracy, favorable class rejection, latent entropy or a
different checkpoint for each class.

Final full validation evaluates that selected checkpoint on all fifty
100k-event files in the official balanced **5M validation population**, with
strict finite-file readers, workers=0, native preprocessing, FP32 inference and
exactly one prediction per expected event. Store per-file ten FP32 logits and
int64 labels with atomic checksummed sidecars; include file identity/event
count/model/weight/source/campaign/backend hashes. Resume only authenticated
completed chunks. Do not retain both a second persistent merged prediction
array and all original chunks. Compute global metrics from the authenticated
chunks using a bounded-memory reducer.

Report accuracy, loss, confusion/per-class efficiencies, the reference macro
AUC definition and all predeclared signal-vs-QCD rejection points. Match
[`part_ev_fullscale/metrics.py`](../part_ev_fullscale/metrics.py): class order
QCD,Hbb,Hcc,Hgg,H4q,Hqql,Zqq,Wqq,Tbqq,Tbl; FP64 softmax for macro OVO AUC
(report OVR separately); pairwise signal-vs-QCD score `logit_signal-logit_QCD`.
The primary rejection targets are 0.30 and **0.50** for ordinary hadronic
classes, 0.99 for Hqql and 0.995 for Tbl. If all-class R50 is desired as an
additional diagnostic, predeclare it separately and do not replace these
native targets. With n_s signal scores sorted ascending and target epsilon_s,
take the threshold at `signal[-ceil(epsilon_s*n_s)]`, accepting scores >= that
threshold including ties. QCD efficiency uses the complete QCD support in the
pairwise population. Compute population metrics, never averages over files.
Rejection is 1/epsilon_QCD, not the ratio of classifier accuracies.

Include passing/total signal and QCD counts, achieved efficiency and uncertainty
or finite-sample bounds. Zero observed QCD survivors is a finite-statistics
limit, not an unqualified infinite rejection. Use paired event-level or
stratified paired bootstrap comparisons where predictions are available, with
a frozen bootstrap seed and a bounded number of replicates; distinguish these
from variation across independent training seeds.

Full-5M validation overlaps the stream used for checkpoint selection; it is
**not independent test performance**. The official 20M independent test pool
remains sealed for a later explicitly approved final evaluation after methods
and selection are frozen. No test manifest access is needed by preparation,
benchmarking, training or this validation report. Final scientific claims
require that later boundary and appropriate repetition/controls.

### 16.2 Default versus optional experiments

The automatic production chain contains **only the grammar candidate**.
Short native benchmarks and fixtures do not authorize a second full run.
Historical controls are informative but their hardware/BN differences remain
visible. The following are **optional separately approved full trainings**,
ranked by how directly they test the proposed explanation:

1. **Same-platform native LW State-EV**, identical schedule/seed/precision.
   A clean primary comparator if a compatible completed GH200 control is not
   already available. Then repeated matched seeds, not only one favorable seed.
2. **Local/unary tree readout without compatibility:** retain physical/contextual
   node features and a comparably sized classifier, but use independent node
   states/no coupled latent distribution. This tests tree features and generic
   extra capacity. Design its actual active parameter inventory explicitly;
   unused dummy matrices are not a fair capacity control.
3. **Deterministic tree network:** same scaffold and contextual observations,
   shared child-symmetric tree aggregation, matched measured parameter/compute
   budget where practical. This tests whether exact latent inference matters
   beyond a learned recursive tree readout.
4. **Compatibility/readout ablations:** remove G or E coupling in a defined
   reduced model; compare marginal physical associations against simple tree
   statistics. Consider depth/energy weighting and the split-mode rank only
   after the primary model is measured. Each setting is a new experiment,
   not automatic benchmark tuning against validation accuracy.
5. **Scaffold robustness:** alternative declared clustering/tie-band rule and
   geometry-only versus contextual potentials, with explicit scientific config
   changes. No topology randomization is introduced halfway through a run.

Read-only validation interventions on a trained checkpoint (zero correction,
zero couplings, mode scrambling with fixed readout, removal of MI features)
are useful dependence diagnostics but distribution-shifted interventions are
not substitutes for training the controls. Zero-initialized output identity
and uniform-potential tests are correctness fixtures, not efficacy ablations.

### 16.3 What would support or weaken the hypothesis

Support would include reproducible held-out gains over an execution-matched
baseline, useful class-wise rejection with uncertainty, nontrivial compatible
posterior structure, improvement over local/tree-network controls, and a
measured runtime/storage cost that is worth that gain. Selected examples can
illustrate behavior but cannot establish physical identification of latent
states or causality of a shower interpretation.

Risks include a wrong hard scaffold, contextual potentials bypassing structure,
latent collapse/saturation, extra-readout capacity explaining the gain,
multiplicity/energy shortcuts, weak or noisy rare-class rejection, and CPU
irregular execution making full training infeasible. Report these outcomes
honestly. A null result still tests a specific structured inductive bias;
borrowed ingredients plus a validation fluctuation do not establish a paper.

## 17. Queue-readiness acceptance checklist for the future implementation

- The primary model is exactly the noncompact all-eight reference plus this
  154,216-parameter head; total 2,481,678; no compact/selected substitution.
- Scaffold/ties, descriptors, state/mode factorization, exact contraction,
  posterior reconstruction and singleton/mask behavior match this specification.
- Independent brute-force, inside/outside, symmetry, gradient, dtype, active
  native identity and resource-lifetime tests pass; no detached inference.
- Backend is frozen, independently loadable, bounded and provenance-checked;
  no user-global cache or compiler-banner-only runtime gate.
- Complete restart, real raw-stream replay, validation transactions and bounded
  retention pass exact and separate numerical checks; no best-weight-only resume.
- Plan/review are read-only; pipeline has genuine evidence-based auto-dispatch,
  owned locks/journals, no duplicate writers and no hidden full controls.
- The GH200 benchmark can collect every required component inside its reviewed
  allocation, and admission derives honest train/evaluate walltimes within live
  limits. A numerical pass with infeasible runtime is not production-ready.
- Peak memory, host RSS, thread budgets, remaining disk obligations and final
  finite-file evaluation path are observed rather than merely estimated.
- Failure/partial results never unlock evaluation or production; routine status
  reads only metadata/logs; existing campaigns and test data remain untouched.

**This document specifies what to build and verify. It does not claim that
those acceptance criteria have already been met, and submits nothing.**
