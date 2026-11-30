# Explicit decay-hypothesis combinations on full LW State-EV

Recorded: 2026-11-29. Implemented 2026-11-30 in
[`part_ev_decay_hypotheses`](../part_ev_decay_hypotheses/README.md), including
the independent one-GH200 benchmark and reviewed automatic-production pipeline.
Local validation is not actual GH200 admission or an accuracy claim. This MD
submits or authorizes no jobs. The linked README supplies actual queue commands;
the specification below preserves the original design decisions.
This develops Candidate D in the [five-direction overview](FIVE_NEXT_STATE_EV_DIRECTIONS.md).

**Tigris only, one GH200 per GPU job.** Implement benchmarks, explicitly
reviewed automatic production dispatch after admission, full training,
evaluation, reporting and recovery for that platform later. No new SPORC/DDP
variant, cross-cluster race or three-day job chain is requested. Current jobs,
frozen source, environments and data remain unchanged.

The goal is improved final accuracy and physics-useful rejection over full
noncompact all-eight LW State-EV. This is a performance-focused first design,
not a prediction of a particular gain or an established optimal decay model.

## 1. Scientific question, prior art and claim boundaries

The existing particle states already contain relational information. Earlier
grouped experiments also formed groups and their four-vectors. Merely naming
new latent slots "prongs" is not a new contribution. The question here is:
**does explicitly evaluating alternative composite structures help beyond an
equally capable generic readout over the same learned groups?**

Examples are a two-prong candidate, a pair nested inside a three-prong
candidate, and two distinct pairs inside a four-prong candidate. These are
generic configurations, not compulsory truth assignments to W, top or Higgs.
Every jet evaluates all three families, and the classifier can ignore them.

[CoReNet](https://arxiv.org/abs/2610.40749) provides an event-level precedent
for shared hierarchical candidate encoding and aggregation of assignment
hypotheses without generator assignment labels. Our proposed within-jet
soft-prong construction is different; its success is not established by that work.
[Slot Attention](https://arxiv.org/abs/2006.15055) motivates competitive latent
object slots, not a finding that our slots will reconstruct physical subjets.

No generator ancestry, truth prong count, known mass window, process/filename,
or label-selected template enters forward. There is no top/W/Higgs mass target,
assignment supervision, reconstruction loss or teacher. Original CE is the
only training objective. The native route remains available for flavor,
displacement, PID, missing/merged prongs and non-template evidence.

This is the most physics-specific of the five proposals and overlaps prior
grouping work. Strong claims require the grouping-only control, classwise
rejection/cost assessment and matched-seed confirmation, not attractive
hypothesis weights or another validation maximum alone.

## 2. Reference and locked architecture

Start with [`build_model('state_layerwise', ...)`](model.py): eight width-128
particle blocks, ordinary EV and width-32 State-EV in **all eight**, standard
relations, shared width-64 pair stem, eight independent layerwise bias heads,
two native class-attention blocks, final norm and classifier. Keep native
preprocessing, 128-particle capacity, trimming, dropout/scales and same-math
State-EV optimizations. Base parameters: **2,327,462**.

Historical 86.3151% was training-time validation on two A100s/SyncBN, not an
independent test or a matched one-GH200/native-BN architectural control.

| Decision | Locked first version |
| --- | --- |
| Integration | Late readout; no feedback into particle blocks |
| Sources | Final particle states H8, native normalized class vector z, matching retained physical vectors/mask |
| Slots | Eight width-128 states: seven foreground candidates plus slot zero as background/unassigned |
| Slot mechanism | Three shared competitive-attention/GRU/FFN updates |
| Initialization | Independent learned slot seeds with RMS one, each added to native z |
| Assignment | Softmax over all eight slots per valid particle, no equal-occupancy constraint |
| Locality | Weak differentiable log-distance preference in rounds 2/3, foreground only |
| Final physical pooling | Authoritative FP64-normalized memberships; weighted four-vector sums, including background |
| Slot embedding | Shared `264 -> 64`, GELU, affine LN64; occupancy shrinkage |
| Pair family | All 21 unordered foreground pairs |
| Nested family | 105 pair-plus-bachelor hypotheses: three inner pairs for each of 35 triplets |
| Two-pair family | 105 disjoint pairings: three matchings for each of 35 four-slot sets |
| Candidate encoders | Independent per family, shared over candidates; width 128 hidden / 64 output |
| Hypothesis pooling | Two context-conditioned queries per family, null alternative and mean-calibrated evidence |
| Combination chunks | 32 candidates; pair embeddings computed once and reused |
| Fusion | Fixed 715 features -> 128 -> ten-logit centered residual correction |
| Identity initialization | Only final bias-free `128 -> 10` correction matrix zero |
| Added losses/dropout | None |
| Expected added / deployed parameters | **460,896 / 2,788,358** |

This is separate from class-hypothesis queries, depth routing, transport,
prototypes, selected relations, workspace, experts, multiscale feedback, masking,
support aggregation, compaction and pair memory. Do not stack them in this arm.

## 3. Input provenance, shapes and physical scope

B is jets, N the one native post-trim length, K=8 slots and F=7 foreground
slots. H8 is `[B,N,128]`, z `[B,128]`, valid `[B,N]`, and p `[B,N,4]` is
`(px,py,pz,E)` in GeV from the original unstandardized `pf_vectors` input.

All sources refer to the **same retained constituents**, after one native
permutation/truncation. Do not retrim, resort, reselect particles or pool vectors
from an independent collection. The unused loader points input and observers
are not extra features for this head.

Define `P_J=sum_valid_i p_i`. It is the momentum of the retained constituents,
not necessarily the full reconstructed/groomed jet. In particular, do not read
`jet_sdmass`, generator quantities or other observers as convenient targets or
inputs. Derived scales below come only from these retained physical vectors.

| Quantity | Shape |
| --- | --- |
| Slot states / seeds | `[B,8,128]` / `[8,128]` |
| Round memberships | `[B,N,8]` |
| Final slot occupancies / four-vectors | `[B,8]` / `[B,8,4]` |
| Assignment Gram matrix | `[B,8,8]` |
| Raw slot feature / final slot embedding | `[B,8,264]` / `[B,8,64]` |
| Pair embeddings | `[B,21,64]` |
| Nested / two-pair embeddings | Each logically `[B,105,64]`, processed in chunks |
| Each family's two pooled values / non-null masses | `[B,2,64]` / `[B,2]` |
| Fusion features | `[B,715]` |
| Corrected logits | `[B,10]` |

Foreground slot indices carry no physical identity. Permuting the seven
foreground seed/state/membership axes consistently must leave predictions
unchanged. Background stays distinguished. No constituent-index position
encoding, hard sorting/top-k, external clustering or truth assignment is used.

## 4. Competitive slots and differentiable weak locality

### Shared iterative module

Use three affine LN128 modules, all epsilon `1e-5`: input LN, slot-query LN and
FFN LN. They and all slot update weights are shared across the three iterations
and across slots, including background. Q/K/V are independent bias-free
`128 -> 128` projections. Keys/values are computed once from input-normalized H8.

```text
x_i = LN_input(safe_H8_i)
k_i = W_K x_i; v_i = W_V x_i
S_s^0 = fp32(z) + E_s

for t=1,2,3:
    q_s = W_Q LN_slot(S_s^(t-1))
    L_is = dot(fp32(k_i), fp32(q_s)) / sqrt(128)
    if t in {2,3} and s is foreground:
        L_is -= 0.5 * log1p(D_is(A_(t-1), p))
    A_t(is) = softmax_over_8_slots(L_is) * valid_i
    u_s = sum_i A_t(is)*fp32(v_i) / (sum_i A_t(is)+1e-6)
    R_s = GRUCell(u_s, S_s^(t-1))
    S_s^t = R_s + FFN(LN_ffn(R_s))
```

FFN is biased `128 -> 256 -> 128`, GELU between linears, no dropout. GRUCell
has input/hidden width 128 and its two standard bias vectors. Run its gate math
in FP32, preserving PyTorch's reset/update/new gate order and new-state equation:

```text
r = sigmoid(W_ir*u+b_ir + W_hr*S+b_hr)
g = sigmoid(W_ig*u+b_ig + W_hg*S+b_hg)
n = tanh(W_in*u+b_in + r*(W_hn*S+b_hn))
R = (1-g)*n + g*S
```

Do not silently use another GRU variant's bias/reset placement. New residuals,
norms, scores, assignment softmax/reductions and GRU math are FP32; Q/K/V and
FFN linears follow FP16 training autocast. There is no extra slot self-attention.

Every valid particle has assignments summing to one **over slots**, not over
particles. All eight slots remain available even at low multiplicity. Background
is an unsupervised destination, not a known radiation class. No capacity quota,
entropy/diversity/occupancy loss or forced foreground fraction is added.

### Locality without hard spatial exclusion

For rounds 2/3, form previous soft slot four-vectors from the preceding
memberships and retained vectors, without detaching memberships. Use the
same valid-row FP64 membership renormalization as section 5 and the
regularized physical functions in section 6. For foreground slot s:

```text
d(P,Q) = (y_mu(P)-y_mu(Q))^2 + 2*(1-cos_phi_mu(P,Q))
R_J^2 = max(0.05^2, sum_i pt_mu(p_i)*d(p_i,P_J)
                       / (sum_i pt_mu(p_i)+mu))
D_is = d(p_i, previous_P_s) / (2*R_J^2)
```

Here `mu=1e-3 GeV`. Background has no locality penalty. The logarithm weakens
far-distance suppression; this is not a hard radius, equal-size clustering or
pT cut. All valid particles, including soft leptons/displaced tracks, remain
eligible, and the native classifier remains available.

Compute this geometry in FP64, then cast finite D to FP32 for the score.
It is differentiable through the previous soft assignments; do not put it
inside `no_grad` as in a fixed hierarchical grouping algorithm. Round one has
no spatial penalty, and final memberships are the **actual third-round A3**
used to update S3, not an unreported fourth assignment pass.

## 5. Final memberships, content, support and momentum conservation

Take A3 in FP32, cast to FP64 and normalize its valid rows over all eight
slots once more in FP64. Invalid rows use finite denominator one and become
zero. Call this authoritative final membership A. Use it consistently for
final occupancy, content, momenta, overlap and entropy calculations.

```text
n_s = sum_i A_is
P_s = sum_i A_is * p_i                       # a sum, NOT a mean
G_st = sum_i A_is * A_it
rho_s = n_s / (n_s + 0.1)
n_eff_s = n_s^2 / (G_ss + 1e-8)
hbar_s = sum_i A_is * H8_i / (n_s + 0.1)
```

These final reductions are FP64 with finite masked inputs. hbar is then cast
to FP32. It is a **reliability-shrunk content mean**, not an unnormalized energy
sum. The 0.1 occupancy scale is a model hyperparameter, distinct from the
1e-6 iterative pooling stabilizer and 1e-8 squared-assignment stabilizer.

Summing P_s over **all eight**, including background, equals P_J up to declared
FP64 reduction tolerance. Never divide P_s by occupancy, renormalize foreground
assignments to one after discarding background, or silently discard low-occupancy
momenta. Such changes alter masses and break the stated conservation.

Soft memberships do not make different slots disjoint in particle content.
For disjoint **slot sets** U,V, define their overlap from the small Gram matrix:

```text
G(U,V) = sum_{s in U, t in V} G_st
overlap(U,V) = G(U,V) / sqrt((G(U,U)+1e-8)*(G(V,V)+1e-8))
```

No candidate-by-constituent tensor is needed. This overlap is supplied to
candidate scoring, not misrepresented as a true physical assignment. Nearly
identical slots are a diagnostic failure mode, not proof of multiple prongs.
Do not multiply by a hard diversity gate that kills all gradients at collapse.

## 6. Regularized physical features and finite derivatives

Use unmodified physical vector sums and FP64 for their geometry. Check finite
valid vectors and nonnegative energy. For raw/slot/composite P, let
`m2=E^2-|p|^2`. Negative values with magnitude above
`2e-6*(E^2+|p|^2+1 GeV^2)` fail the new head's physical contract; count/report
smaller negative roundoff and use `max(m2,0)` only in derived mass features.
Do not alter the underlying four-vector to repair it or widen the tolerance
after seeing results. Validate this contract against actual benchmark inputs.

With mu=1e-3 GeV, define a rationalized regularized root:

```text
root_mu(x) = max(x,0) / (sqrt(max(x,0)+mu^2)+mu)
m_mu(P) = root_mu(E^2-|p|^2)
pt_mu(P) = root_mu(px^2+py^2)
y_mu(P) = 0.5*[log(max(E+pz,0)+mu)-log(max(E-pz,0)+mu)]
cos_phi_mu(P,Q) = (px_P*px_Q+py_P*py_Q)
                 / [sqrt(pt_raw_P^2+mu^2)*sqrt(pt_raw_Q^2+mu^2)]
```

This avoids `sqrt(clamp(x,0))`'s infinite zero derivative, cancellation of
`sqrt(x+mu^2)-mu`, and undefined atan2 gradients at zero transverse momentum.
The angular distance is rapidity plus regularized azimuthal **chord** distance,
not a claim of exact DeltaR. Tiny roundoff in a theoretically bounded cosine
may be clamped to [-1,1] in FP64; this is not score clipping.

All logs/ratios below use explicit units. Let G0=1 GeV; in formulas write
`pt,m,E` for the regularized pt/m and unchanged energy respectively. Slot
descriptor d_s has **eight components**, in this order:

```text
log1p(pt_s/G0), log1p(m_s/G0), log1p(E_s/G0), E_s/(E_J+G0),
log1p(n_s), log1p(n_eff_s), rho_s, m_s/(E_s+G0)
```

For disjoint slot sets U,V, P_U=sum_{s in U}P_s and P_V likewise. Define the
**symmetric 12-feature** descriptor Phi(U,V), with P=P_U+P_V:

```text
1  log1p(pt(P)/G0)
2  log1p(m(P)/G0)
3  log1p(E(P)/G0)
4  E(P)/(E_J+G0)
5  m(P)/(E(P)+G0)
6  [m(P_U)+m(P_V)]/[m(P)+G0]
7  abs[m(P_U)-m(P_V)]/[m(P)+G0]
8  m(P_U)*m(P_V)/[m(P)+G0]^2
9  min[E(P_U),E(P_V)]/[E(P_U)+E(P_V)+G0]
10 log1p([y_mu(P_U)-y_mu(P_V)]^2)
11 1-cos_phi_mu(P_U,P_V)
12 overlap(U,V)
```

No truth-mass window or reference particle mass appears. Absolute scales and
dimensionless ratios both remain available; this is not a Lorentz-equivariant
classifier. atan2/eta branch singularities are not reintroduced elsewhere.
Cast finite physical descriptors to FP32 before learned encoders. Empty/tiny
slots have finite descriptors and shrinkage, not huge conditional averages.

## 7. Slot embedding and bounded hierarchical hypotheses

For each of all eight slots, reuse the core's LN_slot on S3 and concatenate:

```text
raw_s = concat(hbar_s[128], LN_slot(S3_s)[128], d_s[8]) # width 264
f_s = rho_s * LN64(GELU(Linear_264_to_64(raw_s)))
```

The linear has bias, LN64 has affine parameters/epsilon 1e-5. It is one
shared encoder, including background. Reusing LN_slot adds no fourth LN128.
Occupancy shrinkage prevents learned seed/bias content in an unsupported slot
from becoming full-size evidence. No slot index embedding is concatenated.

Every candidate encoder below is a biased `input -> 128`, GELU, biased
`128 -> 64`, then affine LN64 with epsilon 1e-5. Three independent encoders
share weights over candidates within their family. No extra candidate dropout,
residual tower or per-class template network.

### Unordered pair: 21 candidates

Enumerate foreground a<b once:

```text
x_ab = concat(f_a+f_b, abs(f_a-f_b), f_a*f_b, Phi({a},{b})) # 204
e_ab = PairEncoder(x_ab)                                  # 64
```

Cache these 21 embeddings and their lookup indices; higher hypotheses reuse
them rather than rerunning the pair network. The formula is invariant to
interchanging the two members, including unequal masses and flavor evidence.

### Pair nested in triplet: 105 candidates

For each unordered a<b and each c outside the pair:

```text
x_ab_c = concat(e_ab, f_c, e_ab*f_c, Phi({a,b},{c}),
                m(P_a+P_b)/(m(P_a+P_b+P_c)+G0),
                m(P_c)/(m(P_a+P_b+P_c)+G0))                # 206
e_ab_c = NestedEncoder(x_ab_c)
```

The pair and bachelor roles are deliberately distinct. Swapping a/b is a
symmetry; swapping the bachelor with a pair member selects another hypothesis,
not an equivalence to impose. Each of 35 triplets has three possible inner
pairs. No top/W/b assignment is supplied to or required of the network.

### Two disjoint pairs: 105 candidates

For each sorted foreground quadruple a<b<c<d, enumerate exactly:
`(ab|cd)`, `(ac|bd)`, `(ad|bc)`. For pair embeddings e_1,e_2 and their disjoint
slot sets U,V:

```text
x_U_V = concat(e_1+e_2, abs(e_1-e_2), e_1*e_2, Phi(U,V)) # 204
e_U_V = TwoPairEncoder(x_U_V)
```

Internal pair-member swaps and exchange of the two complete pairs are exact
symmetries. Do not enumerate 24 ordered quadruple permutations or reuse one
slot in both pairs. Distinct slot sets still need not have disjoint constituent
content; Phi's overlap explicitly exposes that limitation.

There are **231** final candidates, independent of N: 21+105+105. Registered
fixed index/lookup buffers are versioned and asserted, not learned parameters.
No top-k pruning, dynamic candidate search or constituent quadruplet loop.

## 8. Candidate support and mean-calibrated null pooling

For candidate k with m distinct foreground slots I_k, define:

```text
r_k = 1[n_valid >= m] * product_{s in I_k} rho_s
```

Arity is 2, 3 or 4 for the three families. This prevents a singleton being
declared a supported pair or two constituents a supported four-prong structure.
It does not claim independent prongs whenever n is large. Do not hard-threshold
occupancy or enforce equal prong energies. Each slot appears once in r_k;
do not square its contribution by multiplying pair reliabilities again.
The support mask does not skip candidate encoders or other trainable modules;
fixed-shape work still executes when a whole batch has unsupported arity.

Each family owns two pooling queries, key width 16, value width 64:

```text
q_r = reshape_2x16(W_q*z) + Q_r                  # W_q: 128 -> 32
key_k = reshape_2x16(W_k*LN0_64(e_k))             # W_k: 64 -> 32
value_k = W_v*LN0_64(e_k)                        # W_v: 64 -> 64
score_rk = dot(q_r,key_kr)/sqrt(16)
logit_null = 0; value_null = 0
logit_rk = score_rk + log(r_k) - log(M_family)
alpha = softmax_over_null_and_candidates(logits)
G_r = sum_k alpha_rk*value_k
p_r = sum_k alpha_rk                            # non-null probability
```

All three projections are bias-free; Q has 2*16 learned entries. The two
queries are class-agnostic and conditioned on native z; this is not Candidate
A's ten-class decoder. LN0 is non-affine. Values are shared across the two
queries, each producing its own 64-vector.

M_family is the **fixed nominal count** 21/105/105, not the number of nonzero
supports in this jet/chunk. The subtraction makes evidence a mean, not a
sum that favors families merely because they have more assignments. With all
scores zero and r=1, non-null probability is 1/2 in each family. Duplicating
every candidate while updating M accordingly must not change G or p.

Compute log(r) from the sum of slot log-rho values in FP64, then cast to FP32.
Use finite safe inputs before logarithms for exactly zero rho; mask such
candidates/insufficient-arity candidates to negative infinity afterward. Never
evaluate log(0) in an unused differentiable branch. Do not cast tiny rho to
FP32 before its log and create an infinite derivative times a zero probability.

Null is always present. If no hypothesis is supported, G=0 and p=0 with finite
backward, while generic slot/native context can still classify the jet. There
is no null penalty, forced template selection, extra class loss or hard matching.

## 9. Fusion and identity initialization

Use seven foreground embeddings f and background embedding f_0:

```text
fg_mean = sum_foreground f_s / 7
fg_second = sum_foreground (f_s*f_s) / 7
background = f_0
jet_scales = [log1p(pt(P_J)/G0), log1p(m(P_J)/G0), log1p(E_J/G0)]
bg_share = E_0/(E_J+G0)
assignment_entropy = mean_valid_i[-sum_s A_is*log(A_is)] / log(8)
```

Entropy uses the finite zero-probability convention. The fusion vector, in order:

```text
z[128], fg_mean[64], fg_second[64], background[64],
G_pair[128], G_nested[128], G_twopair[128],
p_pair[2], p_nested[2], p_twopair[2],
jet_scales[3], bg_share[1], assignment_entropy[1]    # total 715
```

Flatten pooling query then channel. Apply biased `715 -> 128`, GELU, then
bias-free `128 -> 10`; center its ten corrections by subtracting their mean
and add to native logits in FP32. A singleton can receive a generic correction
even though all combination families are null. Return logits, not probabilities.

Build/seed the unchanged backbone first. Isolate new RNG by
`(seed, explicit-decay-hypotheses-v1)` so native initialization and later
dropout/trimming RNG are unchanged. Initialize:

- Eight seed vectors independently from Normal(0,1), rescaling each to RMS one
  at initialization only. This breaks symmetry more strongly than tiny nearly
  identical seeds; no deterministic spatial ordering or stochastic slot draw.
- Q/K/V, slot/combination/fusion-hidden and pooling projection weights: Xavier
  uniform gain one, all their present biases zero.
- GRU: Xavier uniform separately for each 128x128 gate block in both input and
  recurrent matrices; both bias vectors zero.
- Affine LayerNorm weights one/biases zero. Pool query offsets Normal(0,0.02).
- **Only the final correction matrix is zero.** No other zero gate/output.

At construction corrected logits equal native logits cast to FP32, while the
entire new branch still executes. The control likewise returns native logits
cast to FP32 for CE. Initially only final correction weights learn through
this branch; later all upstream new paths can learn. No cheap zero-output bypass.

Use actual Ranger/GradScaler for a 16-successful-update learning probe, allowing
at most 32 attempts for calibration and crossing Lookahead boundaries. Varied
multi-particle fixtures must show finite nonzero parameter changes in every
intended component, including slot seeds/GRU, three encoders, all pools and
fusion. Check aggregate changes, not every scalar, a required argmax flip or
an accuracy gain on the probe. Singletons' structural zero combination gradients
are correct and must not be "fixed" with dummy particles.

## 10. Explicit integration, pure checkpoints and bounded memory

Specialize the native forward at the instance level, preserving every original
block/module/name and call order:

```text
one native trim -> native embed/pair stem -> all eight native particle blocks
    -> H8 and matching retained vectors/mask
    -> original two class blocks -> z -> original classifier logits
    -> late slot/core/physical views -> cached 21 pair embeddings
    -> pair / nested / two-pair mean-calibrated set readouts
    -> centered correction + original logits
```

No particle/state message, native attention weighting, physical bias or native
BN is recomputed for the new readout. Do not introduce hidden feedback or
hook-based mutable `last_H8`, memberships or geometry. All readout sources are
explicit local graph-connected tensors. Do not detach H8, z, assignments,
four-vectors or overlap moments to reduce cost.

Register additions once under `mod.decay_hypotheses.*`, without aliasing native
modules or re-registering the shared slot core per iteration. Clear original
pair/state caches on success and exception. New backward computation cannot
consult those cleared caches. Unsupported sparse/selected-pair, feature-only
or alternate inference modes must fail, not silently return a native-only model.

### Default checkpoint boundaries

Keep native State-EV chunk checkpoints. Add non-reentrant pure checkpoints for:

1. The complete three-round slot/core and compact final slot/geometry views.
   Inputs are explicit H8/z/vectors/mask and audited parameter references.
   Returns compact raw/final slot features, momenta/Gram/support/global scalars
   and tensor health, not a live cache/history.
2. The one shared pair-encoding call producing all 21 pair embeddings.
3. Each higher-family encoder plus projection/statistics chunk, at most 32
   candidates, with explicit pair/slot/physical/query/support tensors.

These functions contain no RNG, BN, data I/O, mutable diagnostics or native
forward calls, so `preserve_rng_state=False` is justified there only. Never
reexecute native dropout, trimming or BN during recomputation. Use the frozen
Torch API; do not install another version for an example.

The pair readout consumes the cached pair embeddings too. Higher families
reuse them rather than recomputing all pair features per hypothesis. Forward
call audits distinguish normal work from pure backward recomputation.

### Stable streaming pooling, null included once

For each family/query initialize running `(maximum,mass,numerator,nonnull_mass)`
to `(0,1,zero_vector_width64,0)` in FP32, representing its **single null**.
For each candidate chunk:

```text
new_max = max(old_max, max_supported_chunk_logit)
scale = exp(old_max-new_max)
w_k = exp(logit_k-new_max)                    # invalid logits = -inf
mass = old_mass*scale + sum_k w_k
numerator = old_numerator*scale + sum_k w_k*value_k
nonnull_mass = old_nonnull_mass*scale + sum_k w_k
```

Empty chunks have max negative infinity; the running null keeps new_max finite.
Descriptors/values must be finite even on unsupported candidates, and safe
log-support inputs prevent invalid unused derivatives. Never form an all-empty
`-inf-(-inf)`, add a null per chunk or average chunk-normalized summaries.
After all chunks return G=numerator/mass and p=nonnull_mass/mass.

There are no tensors shaped like constituent triplets/quadruplets or
`[B,candidates,N,...]`. All candidate geometry comes from eight four-vectors
and an 8x8 Gram matrix. At B=512,N=128 an FP64 H8 temporary is 64 MiB; a largest
FP32 32-candidate/206-feature input is about 12.9 MiB. These are individual
sizes, not peak estimates. Native autograd, FP64 temporaries, GRU, encoders,
copies and checkpoint recomputation all count in measured memory/runtime.

## 11. Precision, masks and health contract

Keep FP32 master weights and original native FP16/GradScaler training. Deployed
learned neural operators use FP32, with the explicit FP64 reductions below.
All exceptions must be named and authenticated:

| Operation | Training math |
| --- | --- |
| Native backbone/classifier | Existing native operator/dtype policy |
| New norms, slot/query residuals, scores, softmax, iterative pools | FP32 |
| Slot Q/K/V, FFN, slot/candidate encoders and readout projections | FP16 autocast linears |
| GRU input/recurrent gate math | FP32 |
| Locality and final authoritative memberships/content/momenta/Gram/physical descriptors/log-rho | FP64 |
| Candidate scores, streaming statistics, fusion features/moments | FP32 |
| Fusion hidden linear | FP16 autocast |
| Final ten-logit correction projection/addition | FP32 |

Inference uses FP32 learned operators with the **same FP64 final pooling/geometry**;
do not label it entirely FP32 arithmetic. Component FP64 oracles retain FP64
through the neural calculations too. Geometry stays on the GPU, not hidden CPU
offload. Native raw vectors/features are not globally converted to FP64.

Disable autocast explicitly around sensitive and FP64 operations. A `.float()`
alone does not control GEMM precision. Ensure native `use_amp` contexts are
actually enabled in training and disabled in evaluation; an outer autocast
can be overridden by a nested native context. Keep TF32/cuDNN benchmarking off.
Audit actual operation dtypes, including GRU/final-output/geometry exceptions;
do not disable general precision checks to accommodate these exceptions.

Each jet needs one valid constituent. Head-only tests sanitize masked source
NaN/Inf **before** norms/reductions; full raw inputs still obey finite native
wrap-padding requirements. Native BN is not arbitrary-NaN-padding-aware.
Never independently zero/overwrite original native hidden padding after blocks.

All valid physical/input/state/encoded values must be finite, even when the
final correction is zero or candidates are unsupported. Accumulate tensor
health in pure functions and check before backward/optimizer commit, not with
per-slot host synchronization. No `nan_to_num`, extra clipping, truth mass
cuts, parameter freezing, hidden precision change or candidate pruning to pass.

## 12. Exact parameter inventory and full deployment

| New component | Parameters |
| --- | ---: |
| Eight width-128 seeds | 1,024 |
| Three shared affine LN128 | 768 |
| Bias-free slot Q/K/V, three `128 -> 128` | 49,152 |
| GRUCell128, two 384x128 matrices plus two 384 biases | 99,072 |
| Shared biased slot FFN `128 -> 256 -> 128` | 65,920 |
| **Slot core subtotal** | **215,936** |
| Slot `264 -> 64` with bias plus affine LN64 | 17,088 |
| Pair `204 -> 128 -> 64` with biases plus affine LN64 | 34,624 |
| Nested `206 -> 128 -> 64` with biases plus affine LN64 | 34,880 |
| Two-pair `204 -> 128 -> 64` with biases plus affine LN64 | 34,624 |
| Three family readouts, each `128*32+64*32+64*64+32` | 30,816 |
| Fusion `715 -> 128` biased and `128 -> 10` bias-free | 92,928 |
| **Total added** | **460,896** |
| **Total deployed** | **2,788,358** |

The first five rows compose the core subtotal; do not add them twice. All new
parameters are trained and deployed. Locality, physical constants, index tables,
non-affine readout norms and reliability/statistics add no learned parameters.
Overhead is approximately 19.80%, not a runtime prediction.

Counts are analytic expectations until implementation asserts shapes/names,
single ownership, unchanged original state and ordered optimizer membership.
Mismatch blocks admission rather than silently changing the expected constant.
Export/strictly load the **complete candidate**, including slots/combinations/
fusion and fixed scientific metadata. A native-only export is not this method.

## 13. Independent implementation boundaries

Proposed future package `part_ev_decay_hypotheses`, science ID
`explicit_soft_prong_decay_hypotheses_v1`, schema `part_ev_decay_hypotheses_v1`,
run ID `DECAY_HYPOTHESES_STATE_EV_LAYERWISE`, control ID `LW_STATE_EV_CONTROL`.
Use a fresh owned root under `checkpoints/part_ev_decay_hypotheses/`.

| Proposed location | Responsibility |
| --- | --- |
| `config.py` | Exact architecture/constants/counts, original recipe, Tigris resources and numerics |
| `slots.py` | Shared competitive core, pure GRU/locality update and final membership contract |
| `geometry.py` | FP64 physical functions, conservation, overlap moments and descriptors |
| `hypotheses.py` | Fixed tables, lookup validation and shared pair/nested/two-pair encoders |
| `pooling.py` | Independent null/count oracle and stable streaming statistics |
| `model.py` | Explicit native-forward integration, full classifier, initialization and inventory |
| `verification.py`, `restart.py` | Mathematical/active-gradient/learning/state probes |
| `diagnostics.py`, `benchmark.py`, `evidence.py` | Bounded mechanism checks, real measurements and raw admission |
| `engine.py` | Full CE training, complete atomic checkpoints and resumable evaluation |
| `protocol.py`, `submission.py`, `status.py` | Frozen identities, control policy, safe dispatch/recovery and progress |
| `README.md` | Real implementation status and tested Tigris queue/review/recovery instructions |
| `scripts/run_part_ev_decay_hypotheses.py`, `scripts/submit_part_ev_decay_hypotheses.py` | Frozen phases / controller; no submissions on import |
| `sbatch/run_part_ev_decay_hypotheses.sh`, `sbatch/submit_part_ev_decay_hypotheses.sh` | Tigris-only entry points |
| `tests/test_part_ev_decay_hypotheses_*.py` | Math, integration, runtime, evidence, launcher, recovery and status tests |

These are not existing commands or queue-ready code. Reuse audited stateless
loader/metric/Ranger/checkpoint/controller utilities only. Existing grouped and
multiscale code provides experience, not permission to reuse different slot,
geometry, hard grouping, precision or feedback semantics without matching them.
No installed Weaver edits, global monkey patches, old manifest changes or
foreign frozen trainer imports to bypass provenance checks.

## 14. Independent mathematical tests

Write small FP64 explicit-loop references, not calls to the optimized helpers:

1. **Slot core:** input/slot/FFN norms, competitive slot-axis softmax, masked
   pooling, exact GRU gate/bias ordering and three actual updates; one key/value
   projection per forward. No extra A4. Compare values and all parameter/input
   gradients, including locality through preceding assignments.
2. **Authoritative reduction:** FP64 row renormalization, occupancies, shrunk
   content, all-slot momenta and Gram moments. Conservation error must be
   `<=1e-10*(1+sum_valid abs(input_component))` in FP64. Check gradients to
   memberships and content; occupancy-divided momentum must fail this test.
3. **Geometry:** massive/lightlike/zero/transverse-zero vectors, nearly
   collinear sums, tiny slots and slightly/materially negative m2. Check finite
   zero/lightlike gradients, physical tolerance, scale/units and all feature
   orders against hand calculations. Do not merely assert outputs are finite.
4. **Counts/support:** exactly 21 pairs, 105 nested, 105 two-pair entries;
   distinct foreground indices in each, complete coverage and pair lookup.
   n=1 disables all families, n=2 disables higher two, n=3 disables two-pair.
   Background never appears in hypotheses but remains in momentum conservation.
5. **Symmetries:** pair member swaps; nested inner-pair swap but distinct
   bachelor role; two-pair internal/external swaps; full foreground relabeling
   induces a bijection of hypotheses and unchanged readout. No duplicate
   permutations or slot-index-conditioned network parameters.
6. **Overlap:** identical assignments give overlap near one, distinct hard
   assignments near zero, composite overlaps match explicit per-particle sums.
   Distinct slot indices alone must never be treated as particle disjointness.
7. **Pooling:** all-null, one-supported, unequal reliability, extreme finite
   scores, unsupported high scores, zero/tiny rho and all-empty chunks. Compare
   dense null softmax to chunks 1/21/32/105 and reversed chunk order within
   tolerance. Show duplicating all candidates and M preserves G and p.
8. **Gradients:** score/value/queries, log-rho, assignment/geometry and shared
   pair encoders must receive matching derivatives. Test zeros without an
   unused `log(0)` or `sqrt(0)` backward NaN. A detached geometry view fails.

At plan-writing time, small FP64 calculations checked the counts, all-slot
conservation, duplicated-candidate pooling invariance and tested gradients,
including a regularized lightlike-mass case. They do not constitute candidate
implementation tests, GPU admission or evidence of classification improvement.

## 15. Full-model, optimization and restart tests

- Same-seed native/candidate construction preserves all original parameter/
  buffer/RNG identity and registration order. Assert complete count 2,788,358,
  all-eight State-EV, one new namespace and no shared module aliases.
- With zero final correction, compare native FP32-cast logits, CE, original
  parameter gradients, BN/trimmer/dropout advancement and native dtypes. All
  new work still executes; identity tests may not bypass the head.
- Activate native State-EV and final correction outputs with controlled
  nonzero values in disposable models. Compare full unoptimized tiny reference
  to checkpointed/chunked integration, including pair reuse and all native/new
  gradients. Initial equality cannot validate active combinations.
- Prove correction-only gradients reach H8/z, native class and particle blocks,
  original pair stem/State-EV and all intended new components. No frozen
  grouping or detached physical features masquerading as a trained head.
- Audit exactly one native trim/embed/pair stem, eight original particle
  blocks and two class blocks in their original order; no additional native
  dropout/BN. Backward pure recomputation is audited separately.
- Particle permutation and foreground-seed relabeling tests, eval no-cross-jet
  interaction, identical/symmetric particles, phi seam and tiny/zero momentum
  geometry. Do not demand full-model Lorentz equivariance it was not built for.
- Lengths 1/2/3/4/7/17/65/97/128, irregular masks, near-empty slots, all
  foreground collapsed, all-background-like and empty-input rejection.
- Two forwards before backward, exception then valid forward, cleared pair
  cache before backward and train/eval transitions cannot reuse old jet state.
- Labels/filenames/observers changed with inputs fixed cannot affect forward.
  Diagnostics must restore RNG/modes/buffers and the next actual update.
- Actual AMP observations and FP32-neural/FP64-geometry export match the named
  precision policy. Whole-candidate strict reload reproduces predictions;
  missing head keys, wrong counts/tables or native-only exports are rejected.

Run the actual 16-successful-update Ranger learning probe. Controlled gradient
overflow must skip parameter/Lookahead advancement while preserving attempted
update/scale/skip accounting, then allow the next finite update. A nonfinite
forward or physical-contract failure is not an accepted calibration skip.

Immediate full model/Ranger/GradScaler/native-RNG roundtrip is exact. Starting
from populated actual optimizer state, compare seven-update uninterrupted,
repeat, disk-roundtrip and resume-after-three trajectories across Lookahead
and a small validation boundary. Compare inputs, all counters/BN buffers,
model/slow weights/moments and scale/LR, not just scalar loss. Independently
verify actual ROOT training and validation cursor replay; a synthetic fixture
cursor is not real-stream evidence.

### Predeclared numerical bounds

| Comparison | Required bound |
| --- | --- |
| Independent tiny FP64 math/gradients | `rtol=1e-9`, `atol=1e-10` |
| Equivalent FP32 neural forward | `rtol=1e-5`, `atol=1e-6` |
| Equivalent FP32 neural gradients | `rtol=1e-4`, `atol=1e-5` |
| Equivalent AMP forward | `rtol=2e-3`, `atol=2e-3` |
| Equivalent AMP gradients | `rtol=1e-2`, `atol=1e-3` |
| Rolling floating restart state | elementwise error `<=min(1e-4,1e-5+1e-4*abs(reference))` |
| Rolling loss | error `<=min(2e-4,1e-4+1e-5*abs(reference))` |
| Immediate state, input/RNG/counters/skip/LR restoration | Exact |

Physical tolerance/conservation have their separate frozen bounds above.
Reject nonfinite values, report worst tensor/first divergence and all compared
components. Rolling floating BN differences may be bounded; immediate state
restoration and stochastic decisions stay exact. No tolerance widening,
physical repair policy change or equality removal simply to obtain a pass.

## 16. Diagnostics and how to interpret assignments

Use bounded disposable eval fixtures and low-frequency detached training
summaries, not full production membership/latent/profiler archives:

- Foreground/background occupancy/energy fractions, assignment entropy,
  overlap/collapse and spatial coherence; all-slot conservation/negative-m2 counts.
- Native correction size, per-family non-null mass and which hypotheses dominate;
  these masses are learned readout weights, not calibrated truth probabilities.
- Slot/core/encoder/pool/fusion gradients and parameter changes, train CE,
  validation curves and classwise errors, including unfavorable channels.
- Sensitivity to nulling one family, removing combination evidence, swapping
  inner pair choices, suppressing background or zeroing physical descriptors.
  Distinguish zeroing inputs from dropping and renormalizing hypotheses.

Restore modes/RNG/buffers/temporary parameters. No online diversity penalty,
seed reset, occupancy quota or mass-window tuning based on these plots. A
visually plausible prong map or a concentrated pairing is not generator truth
or evidence of better classification. Uniform/collapsed slots are diagnostic
evidence, not automatic proof the entire classifier has failed.

## 17. Essential grouping-only control and interpretation

The primary native control is still full LW State-EV. A promising gain must
also be tested against the same grouping/readout machinery **without explicit
combinations**, so it cannot be credited merely to grouped four-vectors,
additional jet scales or generic latent capacity.

Predefine a separately approved near-parameter-matched grouping-only arm:

1. Keep the exact same slot core, locality, physical views, raw264/f64 slot
   encoder, generic foreground/background statistics, jet scales and fusion715.
2. Replace all three structured encoders with three independent **generic
   per-slot** encoders: biased `264 -> 105`, GELU, biased `105 -> 64`, affine
   LN64. Each reads one foreground raw264 feature; no pair/triplet/four-vector
   combinations, overlaps between distinct slots or hypothesis tables.
3. Use the same three two-query/null readouts and dimensions, now over seven
   foreground slots per family with M=7 and r=rho_s. All three generic views
   are available for n>=1. Preserve all final feature/fusion sizes.

Each generic encoder has 34,737 parameters; three have 104,211 versus 104,128
for the three structured encoders. Total control: **2,788,441**, only **83 more**
than the 2,788,358 candidate. Report that this is near-parameter-matched, not
identical architecture or FLOPs. It uses fewer candidate evaluations and may
retain more generic information at low multiplicity; measure/report those
differences. No dead/unused structured parameters are retained to fake a match.

This arm is a follow-up requiring review, not automatically a third full run.
Also consider a separately budgeted native-z/retained-jet-scale capacity head
and later physical-feature/combination ablations. They can distinguish direct
access to jet mass/energy from actual structural reasoning. Do not hide those
scales from controls or claim assignments are the unique explanation of a gain.

For a broader paper claim, later ParT / ParT+head / LW State-EV /
LW State-EV+head comparisons can test complementarity. Additional seeds,
controls, templates or combinations with other ideas are not automatic arrays.

## 18. Native-control reuse and comparison identity

Primary comparison: full unchanged LW State-EV under the **same one-GH200,
native-BN runtime/numerical/data recipe**, not just the two-A100 historical score.
Planning/submission must explicitly select:

- **Fresh control:** print two full trainings/evaluations, native and candidate,
  for review. No silent duplicate baseline or automatic grouping-only third arm.
- **Reuse control:** an absolute completed native run, audited for relevant
  model/source initialization, preprocessing/data/loader order, trim/RNG, BN/
  precision, optimizer/exposure/LR, restarts, all fifty checks, selection,
  selected weights/completion and full-5M prediction/metric hashes. Missing or
  incompatible evidence blocks reuse instead of silently retraining it.

Use a scoped, versioned native-control identity: harmless new method/docs can
differ between snapshots, but meaningful native/data/runtime differences cannot
be ignored. Avoid both whole-repository hash rejection of irrelevant additions
and blanket compatibility overrides. Do not import another frozen trainer into
the worker namespace to bypass provenance or environment checks.

Reuse is read-only; new reports reference authenticated old artifacts without
rewriting them. A truly compatible control may serve several of the five methods.
Even with trained-control reuse, benchmark disposable fresh native/candidate
models together for current cost. If a fresh control is needed, require a
new declared/reviewed plan, not an unannounced extra full training.

## 19. Full training, selection and held-out assessment

Fresh seed 101, official 100M training pool, one GH200/native BN, local/global
batch 512. Preserve original 17 features, vectors/masks/wrap, retained-particle
selection/trimming, file ordering, strict I/O/fetch policy and two training/two
validation workers. One continuous train stream and a separate continuous
validation stream; no special prong-enriched event selection.

- Full **1,000,000 attempted updates**, nominally 512M exposures. Record actual
  successful optimizer updates/AMP skips; raw stream replay is not learning.
- Original Ranger: RAdam betas `(0.95,0.999)`, epsilon `1e-5`, weight decay zero;
  Lookahead alpha 0.5 every six successful steps. One ordered optimizer over
  native/new parameters; no separate head LR, EMA or teacher.
- LR `1e-3`; zero-based 20k milestones 35..49 multiply by `0.01**(1/15)` each,
  ending at `1e-5`. First decay applies at one-based attempt **700,001**.
  Use the existing function instead of a differently indexed scheduler.
- No new warmup, clipping, dropout, label smoothing, reconstruction/assignment
  loss, schedule shortening, early stopping or extra exposure.
- Fifty checks every 20,000 attempts, 1.28M events each; not full dataset epochs.
  Do not reconstruct the validation iterator at each check.

Select highest validation accuracy, first tie retained. Report AUC/rejection at
that same checkpoint, not separately selected epochs per signal/metric. Finish
all attempts/checks before evaluation; compare common-cutoff curves and bests,
not unequal progress or only favorable peaks.

Evaluate balanced **full 5M validation**: accuracy, macro OVO/OVR AUC, confusion
patterns and all declared signal-versus-QCD working points. It overlaps selection
validation and is not independent. Keep original discriminator/tie conventions:

```text
D_s = p_s / (p_s+p_QCD)
R50 = 1 / QCD_acceptance at 50% signal efficiency
rejection change (%) = 100*(R_candidate/R_control - 1)
accuracy change (pp) = 100*(accuracy_candidate-accuracy_control)
```

Retain 30%/50% where declared, Hqql 99%, Tbl 99.5%. Save target/achieved
efficiencies, thresholds, total/passing signal and QCD counts. Zero accepted
QCD is not a precise infinite rejection estimate: report empirical status and
uncertainty/limits, including signal-threshold and common-event uncertainty.

Freeze pT/multiplicity slices and tradeoff policy before final assessment.
Report unfavorable channels; higher accuracy does not guarantee better R50.
No post-hoc combined score or a single favorable topology/channel headline.

Keep the independent **20M test set unopened** for architecture, hyperparameter,
checkpoint and candidate selection. Freeze finalists, seeds, metric code and
working-point definitions using validation, then evaluate under an explicitly
reviewed final protocol without retuning afterward. State any standard ROC
fixed-efficiency threshold on the evaluation population as such. The automatic
development pipeline ends with full validation/reporting, not an unrequested
independent-test job. Confirm promising effects with matched additional seeds
and the relevant trained controls before strong reproducibility/mechanism claims.

## 20. Tigris-only environment and resources

| Item | Initial requirement, verified on actual nodes |
| --- | --- |
| Machine / partition | Linux aarch64 / `tigris` |
| Account | `reu-aisocial`, subject to live account/QoS checks |
| GPU | Exactly one visible GH200, at least 80 GiB; record name/memory/capability/driver |
| Batch | Train/evaluate 512; deployed throughput probe 256 |
| Launch / BN | One process/native BN, no DDP/SyncBN/NCCL initialization |
| GPU-job CPU / RAM | 12 CPUs / 128 GiB host |
| Threads | Torch/OMP/MKL four; OpenBLAS one |
| Workers | Two train / two validation |
| Existing Python | `/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python` |
| Existing data | `/home/ryreu/atlas/datasets/JetClass` |
| Repository | `/home/ryreu/atlas/Fresh_check` |

No environment installs/rebuilds/deletions, copied/changed data, alternative GPU,
batch/precision substitution or cross-platform migration to pass admission.
Sanitize inherited submit-time Slurm/distributed/Python-path overrides, preserve
the worker's actual `CUDA_VISIBLE_DEVICES`, disable user-site/bytecode writes
inside frozen source and reject unexpected distributed worlds.

Environment fingerprints use stable interpreter site-package discovery, not
transient `sys.path` additions from lazy optimizer/setuptools-vendor imports.
Preserve genuine dependency/source/runtime drift detection. No new FastJet,
C++ extension or clustering installation is required by this design.

Initial phase requests: prepare 2h CPU/8 CPUs/64 GiB; paired benchmark **5h30m**
on one GH200/12 CPUs/128 GiB with a 5h internal deadline; summary 15m CPU/
2 CPUs/4 GiB; dispatch 30m CPU/2 CPUs/4 GiB; report 1h CPU/2 CPUs/8 GiB.
Production train/evaluate requests come from actual per-arm measurements.

## 21. Actual GH200 benchmark and raw admission evidence

Fresh frozen campaign; disposable native and candidate models on the same
allocation/settings. Record arm order and cold filesystem/startup effects;
do not assume the second model has a cold cache. Benchmark weights never
initialize production, and a successful allocation is not a scientific result.

Minimum evidence per architecture:

1. Relevant actual-device math/parity/active-gradient/mask/symmetry/physical
   tests, 16-successful-update learning and seven-update complete-state restart
   probes. CPU tests do not establish CUDA fit, speed or numerical admission.
2. Twenty warmup plus **4,200 measured real ROOT attempts** in timing windows
   `[1000,1000,1000,1000,200]`. Run all three slot rounds and all 231 candidates,
   including with zero initial correction; no cheap native-only bypass. Measure
   learned nonzero corrections too. Record fingerprints, losses/health, actual
   lengths, successes/skips/scales/Lookahead and component parameter changes.
3. Full-N=128 batch-512 training stress, ten warmup plus forty measured complete
   attempts. Allocated peak below 90% of device memory; record reserved and
   whole-job host/process high-water usage including loader children.
4. **128k-event end-to-end validation at batch 512**, with FP32 neural/FP64
   physical math, real fetch/inference/metric costs, plus full-N=128 eval stress.
5. Strict whole-candidate reload and deployed throughput batch 256, ten warmup
   plus twenty measured forwards; batch-one latency ten plus one hundred.
   Record geometry precision and shapes, not a native-only export projection.
6. Timed latest full-restart transfer/serialization/atomic write and exact
   read/load; separate selected-weight writes; 100k-event NPZ prediction I/O
   and representative file-start cost.
7. Synthetic full-5M CPU merge and actual metric/rejection timing with correct
   class counts. Do not use independent test data for this benchmark.
8. Tiny profiles, at most two jets/32 particles, covering native source, slot
   projections, each update/GRU/locality, physical views, all encoders/pooling
   chunks, fusion, backward/optimizer and export. Positive CPU and/or device
   attribution counts; don't require both for every GPU stage.

Require finite valid math, actual learning/full stage coverage and measured AMP
skip fraction **below 5%**. Calibration cannot hide persistent skipping. Verify
GPU FP64 geometry, FP32 GRU/final projection, intended FP16 linears and original
native math. A blanket "all head linears are half" audit would be incorrect;
turning off general precision checks would be incorrect too.

Evidence binds exact schema/science/source/data/runtime/counts, every window,
precision/memory, symmetry/conservation/gradient and restart results. Summary/
controller recomputes gates from raw records, not a mutable `passed` flag or
Slurm `COMPLETED`. Missing, incompatible, forged, incomplete or timed-out
evidence blocks production.

No auto-reduced slots/rounds/hypotheses/batch/length, detached geometry,
hard prong assignment, new tolerance/physical policy, hidden CPU offload or
alternative precision to get a pass. Diagnose deadline/resource/physical-contract
failures and request an explicit versioned revision; do not filter data events.
Disposable benchmark accuracy is not a required success threshold.

### Measured runtime projections

For each arm, s is the slowest valid measured window's seconds per attempt,
V the end-to-end 128k validation time, W full latest write/transfer, A selected
weight write and C startup/cold overhead:

```text
training_seconds = 1_000_000*s + 50*10*V + 1_102*W + 51*A + C
train_hours = ceil(1.30*training_seconds/3600)
```

Evaluation adds projected full-5M inference, fifty prediction-file I/O/startup
costs, selected load and CPU merge/metrics, with the same 30% margin. Publish
the decomposition and avoid double-counting metrics already included in a
timed phase. Queue and restart replay are additional costs/uncertainties.

Reviewed default ceilings: 480h train / 24h evaluate, or stricter live Slurm
partition/account/QoS limits. A larger measured recommendation fails admission;
never clamp it to the ceiling and call it passed. Production means one long
allocation per arm, not automatic three-day segments or unlimited retries.

## 22. Reviewed automatic dispatch and source isolation

Future modes `plan`, `benchmark`, `pipeline`, `review`, `dispatch`, `status`,
`resume` do not exist yet. Require explicit `control-mode=fresh|reuse`, with
absolute completed control reference for reuse, and reviewed authority for
production mutations.

- `plan`: read-only science/control/source/resource/storage preview. Provisional
  reuse stays labeled unaudited. No files/jobs created or test data opened.
- `benchmark`: CPU prepare -> paired GH200 benchmark -> CPU summary only.
- `pipeline`: that chain plus a previously authorized admission controller.
  Summary may run after any benchmark outcome but exits nonzero unless complete
  admission passes; `afterok` blocks dispatch after failure. A genuine pass
  should not require another manual production queue step.
- `review`: independently authenticate completed evidence and print actual
  per-arm times, control references, GPU counts, budgets and remaining gates.
- `dispatch`: recheck evidence/control/source/runtime identity, live limits,
  storage/ownership; submit only the already reviewed production plan.
- `status`: read-only checks/common-cutoff comparison, scheduler/phase state,
  last logged attempt and percent to the next 20k boundary. Report stale logs;
  boundary reached is not proof validation completed.
- `resume`: approved same-arm/same-platform recovery from complete state after
  terminal-job/artifact reconciliation, never permission for an overlapping copy.

Fresh dispatch submits native/candidate trainings independently, each `afterok`
evaluator and a report after both succeed. Reuse submits candidate training ->
evaluation -> report with authenticated old control artifacts. Print all IDs
and the actual number of full trainings. No concurrency cap, unrelated campaign
dependency, automatic cancellation, cross-cluster winner or test-set job.

Freeze committed source archives with complete inventory/hashes and science/
data/runtime identity. Guard dirty/uncommitted science, paths/symlinks and
foreign-owned outputs. Workers import snapshots, not live checkout; later
pushes/pulls cannot alter queued jobs. No overwriting old snapshots/artifacts.

Use existing producer lock order, native-control ownership and duplicate
checks. Persist unknown intent **before** each `sbatch`, validate returned IDs
and journal them. Ambiguous/partial results require scheduler reconciliation,
not blind retries. Query live Slurm and use `sbatch --test-only` first. No
submissions on import/from tests or changes to current jobs/data/environments.

## 23. Full checkpoints, cooperative stop and recovery

Checkpoint after complete attempted updates only: native/new model and BN,
all seeds/core/encoders/pools/fusion, fixed tables/science identity, full Ranger
inner moments/cache/slow weights/counter and ordered parameter inventory,
GradScaler, native Python/NumPy/Torch/CUDA RNG/trimmer counters, consumed train/
validation batches, attempts/successes/skips, LR, selection hashes and timing.

Do not serialize per-jet assignments, slot states, geometry, candidate features,
partial backward or live pair caches. Reconstruct them on the next batch.
Latest training state and accuracy-selected weights have distinct purposes;
never resume training from selected weights alone.

Write latest atomically every 1,000 attempts, before/after validation and on
cooperative stop with 900 seconds margin. Preserve selected weights atomically
before metadata. A write failure retains the previous complete state and stops.
Interrupted attempts roll back; replay consumed ROOT batches without model/
optimizer work, then restore saved native RNG before forward. Replay consumes
allocation time. Pre-validation state permits exact cursor/check repetition.

Final evaluation chunks bind selected weight/hash and science/data identity.
Before completion require all 1M attempts, fifty checks and consistent selected
checkpoint. Incomplete orderly stops return nonzero, e.g. 75, blocking `afterok`
evaluation. Resume establishes old train/evaluate/report jobs terminal or
reconciled; unknown accounting is not proof another job is safe. No output
reset, old checkpoint deletion, duplicate copy or platform migration implicitly.

## 24. Persistent storage and result artifacts

Use existing data/environment, no dataset copies, persistent memberships,
latent/combinatorial caches, unbounded attention plots or retained production
profiler traces. Separate owned benchmark/production paths; old artifacts
remain read-only.

Conservative initial output allowance for P trainable/deployed parameters:

```text
arm_output(P) = 51*(8*P+1 MiB)
              + 3*(24*P+16 MiB)
              + 5_000_000*48 + 64 MiB + 1 GiB
```

This allows selected/atomic weights, complete restart/temp copies,
ten-float32-logit/int64-label predictions and miscellaneous output. Add a 2-GiB
benchmark budget and one shared 4-GiB reserve. Initial floors rounded upward:
**8.63 GiB reusing native control results**, or **11.06 GiB for a fresh native/
candidate pair**. Calculate exact bytes from frozen counts and subtract already
owned outputs. These do not preauthorize a third grouping-control training.

Honor the user's storage override: hard gate only this campaign's remaining
owned budget plus reserve. Other campaigns' speculative future reservations
are advisory, including stale/corrupt foreign records. Actual low free space
still blocks safely. No automatic file/environment removal or cleanup is authorized.

Artifacts: launch/science/source/data/control manifests, raw benchmark/summary/
admission, submit/recovery journals, exact optimizer inventory, checks/latest/
selected/completion, hashed resumable predictions and JSON/Markdown reports.
Reports include every matched accuracy/AUC/rejection/count/uncertainty and
unfavorable channel, common-cutoff curves, assignment/hypothesis diagnostics,
precision/BN/runtime, parameters, measured inference/training/memory and skips/
restarts. Use scheduler elapsed times times allocated GPUs, including retries,
for allocated GPU-hours when available. Partial operator FLOPs are not complete
full-training FLOPs or a substitute for measured cost.

## 25. Implementation work packages and definition of ready

1. **Pin source/runtime/control:** full all-eight LW State-EV, retained-vector
   units/selection and native initialization/dtypes; explicit control policy.
2. **Implement small independent oracles:** slot/GRU/locality, authoritative
   geometry/conservation, hypothesis enumeration/symmetries and null/count pooling.
3. **Integrate explicit sources:** preserve all native calls, retain H8/z/v/mask,
   no detached geometry or duplicated trimmer/pair stem/BN.
4. **Build the complete active head:** all slots/rounds/families, reused pairs,
   fixed715 fusion, zero-output identity and exact 2,788,358 count.
5. **Optimize only identical math:** compact geometry/Gram views, candidate32
   chunks, pure checkpoints, stable pooled statistics, precision/memory accounting.
6. **Prove runtime integrity:** active/learning/overflow/complete-state probes,
   real ROOT replay, source lifetime, export and resumable full validation.
7. **Implement safe workflow:** fake-Slurm tests for resources/dependencies,
   reviewed authority, source freezing, control reuse/ownership, ambiguous/duplicate
   submits, storage override, stops/recovery and progress. README must supply
   real tested commands; no real submissions during implementation.
8. **Actual GH200 admission:** new raw numerical/physical/memory/restart/runtime
   evidence and measured per-arm walltimes within reviewed/live ceilings.
9. **Approved full run and scientific assessment:** full validation first,
   then separately approved grouping/control/seed studies and frozen test protocol.

Benchmark-ready means actual local implementation/tests/docs and an isolated
one-GH200 dry-run pipeline, not this MD or analytic counts. Production-ready
additionally means the actual controller/trainer/evaluator exists; dispatch
still requires new GPU evidence. Scientific success requires a credible gain
and measured tradeoff over native and relevant grouping controls, not merely
plausible decay pictures, successful engineering or extra capacity.

### Useful existing entry points

- [Full LW State-EV builder/counts](model.py).
- [Official vector/features/mask contract](../particle_transformer/data/JetClass/JetClass_full.yaml).
- [Earlier competitive grouping, for comparison not silent reuse](../part_group_screen/grouping.py).
- [Earlier group geometry and locality](../part_group_screen/geometry.py).
- [Explicit native-forward pattern](../part_ev_workspace/model.py).
- [Native/EV model metadata](../part_ev_fullscale/model.py).
- [State features/checkpointing](../part_ev_message_study/model.py).
- [Optimized pair cache and chunks](../part_ev_state_speed/model.py).
- [Layerwise bias cleanup](../part_layerwise_screen/model.py).
- [Complete-state Ranger](../part_ev_fullscale/optimizer.py).
- [Full recipe/LR arithmetic](../part_ev_fullscale/protocol.py).
- [Strict continuous ROOT streams](../part_ev_fullscale/data.py).
- [Metrics/rejection conventions](../part_ev_fullscale/metrics.py).
- [Paired workflow precedent](../part_ev_workspace/README.md).
- [Recovery/precision/data-state precedent](../part_ev_masked_predictive/README.md).

**End goal:** make alternative low-order composite structures directly usable
by an already strong classifier, without declaring soft slots to be truth
prongs, losing background momentum, multiplying evidence by permutation count
or hiding extra inputs/capacity/compute. Whether that improves final accuracy
and rejection is the experiment, not a conclusion of this specification.


