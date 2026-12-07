# Factorized many-particle messages on full layerwise State-EV

Recorded: 2026-12-06. **Implementation specification only: not implemented,
benchmarked or authorized production.** Future execution targets one GH200 on
Tigris. This document changes no existing code, campaign, snapshot, environment,
dataset or job. It is an independent candidate, not a stack with the other
[four-direction proposals](FOUR_NEXT_STATE_EV_DIRECTIONS.md).

## 1. Scientific question and prior-art boundary

Can explicitly combining evidence from several distinct neighbors improve final
classification and class-wise QCD rejection over full LW State-EV? A receiver
might need a conjunction of energy-sharing, geometry and particle-state patterns
whose components alone are common in background. The hypothesis is that a
structured multiplicative route makes useful conjunctions easier to learn.
Neither a particular gain nor superiority to a well-designed generic aggregator
is established. Native attention and State-EV already learn higher-order
dependencies through contextual states and nonlinearities.

Relevant primary research:

- [MACE](https://arxiv.org/html/2206.07697v2) constructs higher-order messages
  through products of pooled features. Its Section 4 explicitly permits repeated
  neighbor indices in the efficient expansion. Our distinct-index exclusion is
  a deliberate different convention, not a requirement attributed to MACE.
- [G-MACE / the general equivariant framework](https://proceedings.neurips.cc/paper_files/paper/2023/file/ad1f2197941348b1c4373fd6c19ee0b4-Paper-Conference.pdf)
  already demonstrates a related architecture on jet tagging. Transferring
  higher-body messages to jets is not itself a new claim.
- [Energy flow polynomials](https://arxiv.org/abs/1712.07124) and
  [Energy-Energy Flow Networks](https://arxiv.org/abs/2510.06314) establish
  multiparticle energy correlations and learned higher-point jet representations.
  Their structures and symmetry/safety results do not automatically apply to
  our contextual, identity-sensitive, multiplicity-normalized classifier.

The potential contribution is a stable, efficient, State-EV-conditioned,
head-specific distinct-sender interaction pathway, with controlled evidence
that its products/exclusions matter beyond extra parameters and nonlinear
pooling. It is not a complete equivariant basis, an L-GATr replacement, or an
IRC-safe observable by construction. No spherical harmonics, irreducible
representations, Lorentz-equivariance claim or new physical measurements are
introduced. Prior-art scrutiny and substantive reproducible results are still
necessary for a paper.

### Differences from our earlier methods

- **Triangle updates:** compose `i-k` and `k-j` features to update pair `i-j`.
  Here several edges share receiver i, and the result updates i's message, not
  a persistent pair representation. No `r_jk` edge or geometric anchor search.
- **Relation-state multiplication:** changes one pair's conditioning from its
  endpoints. Here factors from different sender indices are explicitly combined.
- **Decay hypotheses:** enumerate selected prong combinations in a late readout.
  Here all eligible retained particles contribute within two particle blocks;
  no slots, hard prong roles, truth ancestry or decay-label routing are used.
- **Ordinary nonlinear aggregation:** an adequately wide pool-and-MLP network
  can represent these statistics too. The proposed shortcut is a structured
  parameterization, not proof of fundamentally greater universal expressivity.
- **Support-aware aggregation:** availability is used to define/shrink an
  interaction, not supplied as a new count-based classifier head.

## 2. Fixed reference and primary design

Build the noncompact standard-relations `state_layerwise` model from
[`model.py`](model.py): eight width-128 particle blocks, eight heads,
rank-32 State-EV and ordinary EV in every block, shared width-64 pair stem,
independent layerwise bias heads, two native class-attention blocks and the
original classifier. Reference parameters: **2,327,462**. Preserve 17 features,
four-vectors, native trimming/wrap masking, dropout, original optimizer and data.

The historical 86.3151% at check 49/50 was single-seed training-time validation
on two A100s/SyncBatchNorm, not independent test performance or a matched
one-GH200/native-BN architectural control. Earlier preliminary curves do not
establish a ceiling or a negative result for every existing method.

| Choice | Locked primary design |
| --- | --- |
| Extra messages | Inside particle blocks 7 and 8, zero-based indices 6 and 7 |
| Sources | Exact current native State-EV pair features r_ij, width 32 |
| Factor basis | Three independent role slices, each width 32, from one biased 32->96 linear then tanh |
| Neighbor weights | Eight head-specific bounded positive scores, biased 32->8, normalized over valid nonself senders |
| Descriptor orders | One sender; two distinct senders; three distinct senders |
| Pair-role families | AB, AC and BC, each width 32 |
| Triple-role family | ABC, width 32 |
| Exclusion | Receiver excluded from all sender sets; all senders mutually distinct within each high-order tuple |
| Normalization | Ordered-tuple probability mass, with explicit availability masks |
| Reliability | High-order mass shrinkage z/(z+0.001), not a tiny-denominator clamp |
| Feature scales | Raw and non-affine RMS-normalized paths, epsilon 1e-4; balanced across role families |
| Readouts | Separate head-wise 2-/3-/4-body projections, initialized to zero |
| Integration | Add new head message to native State-EV head message before the unchanged native output projection |
| Chunking | State query chunks 64 in blocks 1-6, fused chunks 16 in blocks 7-8 |
| Checkpointing | Existing non-reentrant pure state-chunk pattern, including all new operations |
| New losses/dropout | None; unchanged ten-class cross-entropy |
| Full candidate parameters | **2,449,014**, including **121,552** added |
| Default production | One fresh seed-101 candidate on one Tigris GH200 |

Relative to the overview, head-specific bounded weights preserve specialization
without concentrating all mass on one particle; paired raw/normalized paths
support trainable high-order signals without discarding magnitude. The 16-query
fused tiles in the last two blocks bound pair-factor activations and reuse native
r once. This is an explicitly recorded **execution-granularity change**, not a
rank-16 State-EV, reduction to two State-EV blocks, or compact architecture.
Its numerical equivalence must be tested; do not assume bitwise identity to
the query-64 reference.

No regression, workspace, selected relations, pair memory, added class readout,
learned tokens, extra attention softmax, additional BatchNorm or auxiliary
objective is included. These choices are reasoned starting settings, not an
empirically established optimum.

## 3. Index conventions and what body order means

Let B be batch, N the actual post-trim length (1..128), H=8 heads, D_h=16,
R=32 factor channels and C<=16 receiver queries per selected-block tile.
Receiver i and sender j refer to the same native-trimmed constituent ordering.

| Tile quantity | Shape | Production computation dtype |
| --- | --- | --- |
| Native attention weights | `[B,8,C,N]` | Native AMP policy |
| Normalized physical pair slice | `[B,C,N,64]` | FP32, view of shared cache |
| Native receiver / sender projections | `[B,C,32]` / `[B,N,32]` | Native AMP policy |
| Native r | `[B,C,N,32]` | Native normalized/GELU dtype, FP32 |
| Factor / score preactivations | `[B,C,N,96]` / `[B,C,N,8]` | FP16 training; FP32 eval |
| A, B, C roles | each `[B,C,N,32]` | FP32 |
| Eligibility / M | `[B,C,N]` / `[B,C]` | bool / integer |
| Head pi | `[B,8,C,N]` | FP32 |
| Each role/mixed moment | `[B,8,C,32]` | FP32 |
| b1, b2, b3, Z, rho | `[B,8,C]` | FP32 |
| Conditional order-family vectors | `[B,8,C,96]`, `[B,8,C,96]`, `[B,8,C,32]` | FP32 |
| Conceptual concatenated F widths | 192 / 192 / 64 on `[B,8,C,*]` | FP32; stream subviews |
| New / combined native-state heads | `[B,8,C,16]` | FP32 / native state-head dtype |

Transpose score's last/head axis explicitly before normalization; do not confuse
sender N with head H or normalize across receivers. No tensor needs both a head
axis and an expanded 32-channel factor bank over all sender pairs.

```text
m_i           = actual valid-particle mask
eligible_ij   = m_i AND m_j AND (i != j)
M_i           = sum_j eligible_ij
r_ij          = native directed feature for the message j -> i
```

For a valid receiver, M=n_valid-1; invalid receivers have M=0. A descriptor
with q distinct senders is called **construction order q**, or nominal
**(q+1)-body**, counting the receiver: q=1/2/3 corresponds to 2-/3-/4-body.
The receiver is not one of the summed sender indices. Use ordered tuples of
sender assignments in both numerator and denominator; no extra division by
2 or 6 is then applied.

This is not a statement that the complete network depends on at most four raw
particles. r contains contextual states, weights are normalized over the whole
eligible set, and the later channel normalization/FFNs are nonlinear. Even
with raw local inputs, normalized ratios are not finite-degree polynomials in
the full jet. Body-order terminology describes the explicit distinct-index
products at fixed projected features and weights. Do not market the full model
as a strict truncated four-body expansion.

These are **distinct-sender product statistics**, not connected cumulants or
unbiased U-statistics of IID particles. Constant nonzero factors do not produce
zero high-order descriptors. Contextual/data-dependent weighting and correlated
jet constituents preclude an automatic unbiased-estimator interpretation.

## 4. State-conditioned basis and head weights

### 4.1 Exact native source time

Reuse the native FastStateMessage calculation in each selected block:

Here LN is the native non-affine State-EV channel normalization with epsilon
1e-5, not a replacement for the Block's own affine norms; GELU uses its native
exact (`approximate='none'`) definition.

```text
z_ij = LN_64(native_pair_stem_ij)
u_i  = LN_128(native_attention_query_i)
p_i  = native_receiver(u_i)
q_j  = native_sender(u_j)
r_ij = GELU(LN_32(native_edge(z_ij) + p_i + q_j + p_i*q_j))
```

These p/q are native State-EV endpoint projections, not MHA Q/K. The query
already follows the Block's native pre-attention norm; use the actual argument
received by StateMessage, not states after that block's FFN. Preserve the native
addition/normalization/GELU order and masking, including its self-pair behavior.
Do not recompute the physical pair stem or detach its shared normalized cache.

For the new head only, sanitize r at ineligible positions with `where` before
new projections; do not mutate native r. After projection/nonlinearity mask
the factors again. Valid nonfinite source values or pre-tanh logits are fatal;
tanh(infinity) becoming finite must not conceal an overflow.

### 4.2 Factors and weights

Each selected block independently owns `factor: Linear(32,96,bias=True)` and
`score: Linear(32,8,bias=True)`. In mathematical notation:

```text
[A_ij, B_ij, C_ij] = tanh(factor(r_ij))     # three ordered 32-channel slices
s_hij             = score(r_ij)_h
a_hij             = eligible_ij * (1 + 0.5*tanh(s_hij))
S_hi              = sum_j a_hij
pi_hij            = a_hij / where(M_i>0, S_hi, 1)
```

Factors are shared across heads within one block; their learned role slices
are independent, without assigned physical meanings. Weights/readouts are
head-specific. One head distribution is shared by all three roles; separate
role-dependent distributions would require different exclusion/mass formulas.
All factors have absolute value <=1. For M>0, pi sums to one,
and `1/(3M) <= pi_j <= min(1,3/M)` on eligible senders. For M=0 all pi are zero.
Scores/normalization receive gradients. These bounded preferences may upweight
informative particles without an arbitrarily peaked softmax distribution.

**Do not use native attention probabilities here.** Native softmax and its
single dropout realization still govern the original ordinary/EV/State-EV
terms unchanged. A potentially one-hot, post-dropout attention row would not
obey the new support bounds. No columns are jointly balanced across receivers,
so this is also not the transport-attention experiment.

There is no new geometry cut, nearest-neighbor cap or sender truncation. Every
valid nonself retained sender is eligible. The basis uses existing r only,
not new observers or raw truth information. Shared state parameters can learn
from this additional path; no stop-gradient is applied to r or its endpoints.

## 5. Exact repeated-index corrections

Fix one block/head/receiver/channel and suppress those indices below. Products
are channelwise. All sums run over eligible j; compute in FP32, not FP16.

### 5.1 Sufficient statistics

```text
mu_A = sum_j pi_j A_j         mu_B = sum_j pi_j B_j
mu_C = sum_j pi_j C_j
s_AB = sum_j pi_j^2 A_j B_j   s_AC = sum_j pi_j^2 A_j C_j
s_BC = sum_j pi_j^2 B_j C_j   t_ABC = sum_j pi_j^3 A_j B_j C_j
b1   = sum_j pi_j            b2 = sum_j pi_j^2
b3   = sum_j pi_j^3
```

The mixed moments use **squared/cubed weights**, not pi. Using a single pi in
the repeated-index corrections is not the intended factorization.
Compute common powers as `pi2=pi*pi`, `pi3=pi2*pi`; pair products as A*B,
A*C, B*C and the triple as `(A*B)*C`. Reuse these in their moments and support
masses so the formula does not mix differently rounded weight powers.
In exact arithmetic b1=1 on supported rows. Retain the actually accumulated b1
in numerical mass formulas instead of inserting literal one: this makes them
consistent with direct enumeration of the same rounded FP32 weights. Keep its
derivatives. First-order conditional means are `T_A=mu_A/b1` and analogously B/C,
using availability-guarded denominators; unsupported rows are zero.

### 5.2 Two distinct senders

For each pair of roles, e.g. AB:

```text
N_AB = mu_A*mu_B - s_AB
     = sum_{j != k} pi_j*pi_k*A_j*B_k
Z_2  = b1*b1 - b2             # exactly 1-b2 when normalized without roundoff
T_AB = N_AB / Z_2              # only when M>=2
```

Use the corresponding formulas for AC and BC. The role assignments include
both `(j,k)` and `(k,j)` through the ordered sum. Dividing again by two would
incorrectly halve the conditional mean. The distinct numerator is signed;
negative values are valid and must not be clamped as though they were variance.

### 5.3 Three distinct senders

```text
N_ABC = mu_A*mu_B*mu_C
        - s_AB*mu_C - s_AC*mu_B - s_BC*mu_A + 2*t_ABC
      = sum_{j,k,l mutually distinct} pi_j*pi_k*pi_l*A_j*B_k*C_l
Z_3   = b1*b1*b1 - 3*b1*b2 + 2*b3
T_ABC = N_ABC / Z_3             # only when M>=3
```

Each of the three equality events removes its mixed repeated-index term;
their intersections are the all-equal case, requiring the final `+2*t_ABC`.
For three uniformly weighted senders with factors all one, both N_ABC and
Z_3 are 6/27, so the conditional mean is one, not 1/6 or six.

Freeze FP32 parenthesization: use `((mu_A*mu_B)*mu_C - s_AB*mu_C)` then subtract
`s_AC*mu_B`, subtract `s_BC*mu_A`, and add `2*t_ABC` in that order; compute
Z_3 as `((b1*b1)*b1 - (3*b1)*b2)+2*b3`. A fused/compiled implementation is a
separately tested numerical execution variant, not permission to change signs
or terms.

### 5.4 Availability, normalization and bounds

Let `I_q = valid_receiver AND (M>=q)`. Set unsupported numerators and Z_q to
zero using `where`. Construct a safe denominator `where(I_q,Z_q,1)` **before
division**; do not evaluate `0/0` and mask afterward. Z_1=b1 when M>=1, otherwise
zero; the first-order descriptors are the three conditional single-role means.
For supported higher orders, use exact conditional means T, and separately define

```text
rho_1 = I_1
rho_2 = where(I_2, Z_2/(Z_2+0.001), 0)
rho_3 = where(I_3, Z_3/(Z_3+0.001), 0)
```

Implement the rho expressions with guarded positive denominators too. The
fixed 0.001 is a declared reliability shrinkage, not a numerical failure patch.
It softly reduces low distinct-tuple mass; it does not invent tuples or replace
an unsupported order with a product of lower-order means.

For M>=q, pi_j>=1/(3M) gives

```text
Z_2 >= (M-1)/(9*M)                  >= 1/18 when M>=2
Z_3 >= (M-1)*(M-2)/(27*M^2)          >= 2/243 when M>=3
```

The constants are conservative bounds, not expected observed minima. They
make supported denominators nonvanishing without hard thresholds. Each T
channel is a convex weighted average of signed bounded products, hence lies
in [-1,1] in exact arithmetic. Z_q is a probability mass in [0,1]. For one
eligible sender only first order exists; for two, first and second; for three
or more, all exist. A jet with one valid particle has no new message at all,
while all its native behavior remains intact.

Use a guarded positive M when constructing numerical bound checks too; an
unselected `1/M` branch must not evaluate a division by zero. Use FP32 for
powers, sums, cancellations and denominators. Exclusion formulas
can suffer cancellation, especially in unsupported rows; zero those rows by
known availability. For supported rows, enforce finite values and theoretical
bounds with fixed absolute slack `2e-5` (sum-to-one slack `5e-6`). Do not clamp
negative supported Z, clamp signed N/T, renormalize a failed row differently,
turn off an order or change precision silently. Invalid health is a failure.

## 6. Raw/normalized features, scaling and residual integration

For each head/receiver define

```text
V_1 = concat(T_A,T_B,T_C)       # d_1=96, three role families
V_2 = concat(T_AB,T_AC,T_BC)    # d_2=96, three pair-role families
V_3 = T_ABC                    # d_3=32, one triple-role family
f_1=f_2=3; f_3=1

D_q = V_q / sqrt(f_q)
E_q = V_q / sqrt(mean_channels(V_q^2)+1e-4) / sqrt(f_q)
F_q = rho_q * concat(D_q,E_q)   # widths 192,192,64
```

For unsupported orders V/F are exactly zero, including their derivatives.
Use non-affine RMS normalization, not LayerNorm with mean subtraction. Raw
features retain magnitude; the normalized path makes small but informative
high-order patterns accessible early. The 1e-4 epsilon bounds its derivative
at zero and avoids an unstable inverse of a vanishing product. Apply rho to
**both** views after normalization so normalization cannot erase reliability.
The family scaling bounds the raw and normalized view norms by sqrt(32) each,
independently of the number of role families. No learned temperature or extra
normalization parameters are present.

Each selected block owns three bias-free parameter tensors:

```text
readout2: [8,16,192]      readout3: [8,16,192]      readout4: [8,16,64]
new_hio = readout2_h * F_1_hi + readout3_h * F_2_hi + readout4_h * F_3_hi
```

Compute each contraction and their left-to-right sum in FP32, streaming each
order and raw/normalized subview rather than concatenating a large 448-channel
head tensor. Freeze streamed summation order as 2-body raw, 2-body normalized,
3-body raw, 3-body normalized, 4-body raw, 4-body normalized, left-associative.
Let `native_state_heads` be the **unmodified** original state
message. Return

```text
state_heads = native_state_heads + cast_to_its_dtype(new_heads)
```

The existing MessageAttention then performs its original `ev+state_heads`,
head joining, native `out_proj.weight` projection without another bias, valid
receiver masking and addition to ordinary MHA output. Original Block scales,
dropout, normalization and FFN follow unchanged. Do not add another native
output-projection bias or bypass the original State-EV contribution.

Native self-pairs remain where the reference uses them. The **new** branch
alone excludes self and repeated senders. Per-head output directions are
independent; factors are shared within a block, not between blocks 7 and 8.

## 7. Expressivity, limits and gradients

The raw kernels are factorized sums of channel-aligned role products, evaluated
without enumerating tuples. There are 32 channels **per role family**, not a
claim that the combined three pair-family kernel has CP rank exactly 32.
Separate learned factor slices permit conjunctions between different features;
using only powers of one scalar factor would be a narrower first model.

The ABC numerator sums all injective assignments of the three roles. This is
permutation-invariant over the neighbor set even though A/B/C have distinct
learned parameters. It does not assign particular particle indices to fixed
roles. Exchanging roles requires the corresponding feature/readout permutation
where relevant; there is no claim of invariance to changing learned role weights
without changing their interpretation.

This finite factorization cannot represent an arbitrary dense function of
`(i,j,k,l)`: it lacks explicit edges among senders and arbitrary full rank-channel
tensor products. Existing states may encode such information indirectly, but
that is not the same as an explicit `r_jk`/triangle factor. Increasing width can
enrich the basis; this rank is not a completeness theorem. Nonlinear normalized
features preserve the explicit product descriptors but do not preserve a strict
polynomial body-degree interpretation of the final message.

Bounded scores cannot by themselves isolate an arbitrarily tiny sender subset:
this deliberately favors stable distributed evidence. Sharp selection remains
available through the unmodified native attention route. That tradeoff may limit
gains on rare-particle-only decisions; a higher-contrast weighting rule would
be a separately justified design with new support/numerical analysis.

All derivatives flow through role factors, head scores, pi, repeated-index
moments, support masses for supported rows, normalized/raw views, readouts and
the native state/pair source. Availability is a discrete mask from the retained
valid set, with no gradient through trimming/counts; all supported continuous
operations are differentiated. No detached weights, straight-through routing,
cross-jet fit, truth conditioning or auxiliary reconstruction target is used.

Since the descriptors are functions of additive sufficient statistics, a generic
aggregator with those statistics and enough nonlinear capacity could reproduce
them. The explicit products may improve useful inductive bias/trainability;
they may also add little. Gains from first-order role features alone do not
validate a many-particle mechanism. Section 14's controlled ablations matter.

## 8. Initialization and integration into current code

### Construction and parameter registration

Use future package `part_ev_manybody/`. Build native `state_layerwise` on CPU
first with fresh seed 101; do not load trained donor weights. Require the
last two state modules to match the audited FastStateMessage structure. Upgrade
only their implementation to a candidate-owned subclass, retaining existing
receiver/sender/edge/output modules/parameters and the shared cache by identity.
Attach child `many_body` once; do not wrap the old module under a new prefix or
register any native parameter twice. No global monkey-patching of other packages.

Retain the wrapper's original `architecture` value used for pair-cache cleanup;
set a separate `study_architecture='manybody'` label. Deployment metadata records
the full rank-32 scientific reference and execution chunks `[64,64,64,64,64,64,16,16]`
separately; do not mislabel the entire candidate as query-64 execution.

New names are under
`mod.blocks.{6,7}.attn.attention.state.many_body.*`. The head registers direct
parameters `readout2`, `readout3`, `readout4`, followed by child modules `factor`
and `score`. PyTorch traversal visits its direct parameters first, then factor
weight/bias, then score weight/bias: seven new tensors per block, fourteen total.
Native relative parameter order stays intact, but the additions occur inside
the last two block subtrees, not necessarily after all native parameters.
Freeze the full ordered inventory/optimizer mapping; do not guess from counts.

The candidate builder is `build_model('manybody', seed=101, trim=True,
use_amp=False)`; a disposable `control` option constructs the unchanged native
reference. Production tiling/rank are frozen configuration, not CLI tuning flags.
`ManyBodyHead.forward(r, eligible)` returns a head message `[B,8,C,16]` and small
device health flags. Its moment helper takes projected roles/pi/eligibility and
returns the three conditional family vectors, rho and flags without detaching
them. The state-tile adapter encodes failed health in its Tensor result so the
ordinary four-input public model cannot hide it. Optional detached observations
use a scoped collector, not module-global saved tensors or a second forward.

Use separate isolated CPU RNG scopes with seeds derived by SHA256 from
`101:factorized-many-particle-v1:block7` and `...:block8` (first eight bytes,
little-endian, masked to 63 bits). Xavier-uniform for factor weights; factor
bias zero. Score weight/bias and all three readouts start zero. Restore outer
RNG. The native model and all shared tensors start exactly as the reference.
There are no new stochastic forward operations or running normalization buffers.
Within `torch.random.fork_rng(devices=[])`, seed only the CPU default generator
with `torch.random.default_generator.manual_seed(stage_seed)`. Do not call
`torch.manual_seed` there and inadvertently alter CUDA RNG outside that scope.

Uniform weights and zero readouts give an identity extension; execute the whole
branch even at zero output. Only readouts are expected to learn on the first
backward, then factor/score gradients become available. Do not zero all matrices
or certify training from the identity case alone.

### Fused query tiles and lifecycle

Preserve first-six-block FastStateMessage behavior, chunk 64. In the selected
two blocks, the subclass forward keeps native endpoint projections/cache use,
then iterates fused 16-query tiles. For each tile, pass explicitly:

```text
native post-dropout attention weights for this tile
graph-connected normalized pair slice and native receiver/sender projections
native valid-pair mask (self allowed)
new eligible mask using GLOBAL receiver indices (self excluded)
```

Construct the new mask before checkpointing and pass it, not a mutable
`current_offset` or loop closure that later points at a different chunk. A
recomputed tile must use its original global i/j labels, including tails.

Inside one pure tile function, compute r once in its original arithmetic order;
pool/project the native state term exactly as before; compute the new bounded
role/weight moments and readouts; return their combined head message. This
shares native nonlinear pair features without retaining whole-layer factor
banks or nesting checkpoints around many subtiles. The outer native MHA and
pair encoder are never repeated. Only the state-message query tiling changes.

Use the existing non-reentrant `chunk_call` convention, with no RNG preservation
needed for this pure deterministic helper: dropout already happened once
outside and its weights are explicit arguments. Never redraw dropout inside
recomputation. No new BatchNorm or observer side effects in a checkpointed tile.
The helper must not consult a pair cache cleared by the outer forward.

Keep original trimmer hooks, pair binding and successful/exceptional cache
cleanup. Do not copy/specialize the full ParticleTransformer forward or native
attention arithmetic for this feature. Public four-input logits interface and
native class processing remain unchanged. Deploy/reload the whole candidate,
not native-only weights mislabeled as many-body.

The inherited MessageAttention `disable_new` flag disables native State-EV too;
it is **not** a valid many-body-only ablation. Legacy diagnostic collection may
run an extra altered state forward; do not enable it for the new profiler or
production diagnostics. Use scoped, detached candidate observations on the
actual existing forward instead. Do not save graph-connected diagnostics.

## 9. Precision, health, parameters and cost

### Precision and health

Use FP32 master parameters, native FP16 autocast/GradScaler for training, and
full FP32 evaluation. Scope both outer autocast and native `mod.use_amp` with
the existing precision helper. Native p/q/edge projections and native state
pooling retain their existing precision, not a reformulated supposedly safer
path that changes the baseline. r's native normalization/GELU is preserved.

New factor/score linears follow AMP (FP16 training, FP32 evaluation). Convert
their outputs to FP32 for tanh, weights, powers, all reductions/cancellations,
safe divisions, rho, RMS scaling and readout contractions. Direct readout tensors
and contractions stay FP32 under disabled autocast; cast only the final new
head sum to native state-head dtype. Observe direct tensor contractions as well
as Linear/Conv outputs: a generic linear-hook audit alone is insufficient.
TF32 is false and cuDNN benchmark false. No compilation/custom kernel initially.

The pure head/oracle must retain FP64 when explicitly given double inputs and
double parameters for math/gradcheck; do not unconditionally `.float()` its
test path. All constants follow computation device/dtype. FP64 is not a new
production mode. No inference-time adaptive policy, CPU offload or AMP bypass.

Check finite valid source values and **all** new pre-tanh logits (their inputs
have already been sanitized), plus weights, masses, T/F and new message,
distribution sum/bounds and supported denominator/component limits. Accumulate
small device health flags and consume with the existing finite-loss check,
not a Python/GPU synchronization for every product. Unhealthy tile status must
produce nonfinite logits or an explicit fatal runtime result; it cannot be
hidden by zero readouts or finite native output. Forward/normalization failures
are fatal, not scaler skips. Ordinary gradient loss-scale overflow uses the
unchanged scaler policy, with exact skip/optimizer accounting.

### Analytic parameter inventory

| Per selected block | Parameters |
| --- | ---: |
| Factor 32->96 with bias | 3,168 |
| Head score 32->8 with bias | 264 |
| 2-body readout [8,16,192] | 24,576 |
| 3-body readout [8,16,192] | 24,576 |
| 4-body readout [8,16,64] | 8,192 |
| **Per block / two blocks** | **60,776 / 121,552** |
| **Full candidate** | **2,449,014** |

No affine RMS parameters, trainable shrinkage, count embeddings or unused
parameter padding. Preparation must verify the constructed name/shape/dtype
inventory and alias-free registration. These are specification counts, not a
claim that implementation already exists.

### Real arithmetic and activation accounting

At N=128, counting two FLOPs per MAC, two selected blocks add approximately:

- Factor/score projections: 218,103,808 forward FLOPs per jet.
- Seven R-channel head-weighted reductions (three means, three pair mixed
  moments, one triple moment): 117,440,512 FLOPs per jet.
- Raw/normalized readouts: 29,360,128 FLOPs per jet.

The subtotal is **364,904,448**. It excludes pairwise products, scalar moments,
tanh/divisions/RMS, masking, checkpoint recomputation/backward, and the native
model. Native source r is shared, not counted twice. Do not call this total
model FLOPs or infer a walltime ratio to ParT; do not assume training is exactly
three times forward. Factorization removes tuple enumeration, not all cost.

At B=512,C=16,N=128, r in FP32 is 128 MiB; a full FP32 96-channel factor bank
is 384 MiB; one head-weight/probability tensor is 32 MiB; a head-wise width-96
summary is 24 MiB. AMP projection outputs, product scratch, powers and autograd
add to these. These are component sizes, not a peak-memory estimate. Stream
AB/AC/BC/ABC products one at a time, reduce with head weights without expanding
factors to `[B,H,C,N,32]`, and stream raw/normalized readouts without a full
`[B,H,N,448]` bank. Recompute under one pure 16-query checkpoint at a time.

No new constituent-triplet/quadruplet tensor, explicit sender-pair attention,
full-layer role cache, per-jet persistent artifact or dataset-wide cache is
allowed. Already-existing native quadratic pair storage remains. Benchmark
actual forward **and backward** peaks; views held by a graph still count as
live storage. The final two blocks' smaller query tiles may increase launch
overhead, so profile rather than promising free higher-order interactions.
Sequential forward construction does not imply only one product temporary is
live during backward: recomputation/autograd may retain several. Budget and
measure that overlap rather than relying on `del` to free saved tensors.

## 10. Correctness, gradients and numerical policies

Create future focused tests
`test_part_ev_manybody_{moments,model,precision,restart,protocol,benchmark,launcher}.py`.
Pure numerical tests exercise production helpers and an independent direct-tuple
oracle, not two copies of the same inclusion-exclusion formula. Local CPU tests
are not a substitute for actual GH200 evidence.

### Dense tiny oracle and semantic tests

For tiny sets (N<=6), explicitly enumerate eligible ordered j, `(j,k)` and
`(j,k,l)` assignments with all required inequalities. Sum their weighted role
products and masses without using power-sum identities. Compare all raw means,
mixed moments, Z, conditional T, rho, normalized/raw views and projected
messages. Use small generalized math fixtures (e.g. R=3,H=2) plus the actual
R=32,H=8 architecture; fixture generality is not a production tuning flag.

Required cases:

- Zero, one, two and three eligible senders, plus ragged batches and non-prefix
  masks. An empty input jet is rejected before native attention; invalid
  receiver rows inside a nonempty jet return zero new messages.
- Receiver exclusion and global chunk offsets across indices 15/16, 63/64 and
  tail tiles. Native self contributions remain unchanged. Changing a diagonal
  r entry must have zero derivative through the **new** branch, not necessarily
  through native State-EV.
- Constant factors, mixed-sign factors, repeated/identical physical features at
  different **valid indices**, zero factors and near-cancelling products.
  Different valid indices remain distinct even if their features are equal;
  never deduplicate particles by feature equality.
- Uniform weights and saturated positive-score bounds, separately by head.
  Check the supported mass bounds and [-1,1] conditional means; vary all role
  and weight channels so the cross-role corrections are exercised.
- Two-sender example `A=(1,-1)`: B equal to A gives T_AB=-1, whereas B=-A gives
  T_AB=+1 with the same zero first means under uniform weights. This catches
  accidentally replacing the corrected descriptor by a product of means.
- For M=3, factors all one give Z_3=6/27 and T_ABC=1. For fewer senders the
  third-order output is exactly zero, not a small cancellation residue.
- A deliberately wrong single-power weight correction and a missing `+2*t`
  must fail the oracle. No hidden factorial factor in numerator or denominator.
- Ineligible padding with arbitrary values/NaNs is sanitized before the new
  projections. Valid nonfinite values and pre-tanh overflow fail, even when
  readouts are zero. Unsupported division paths must not evaluate 0/0.

Under fixed projected factors and weights, verify equality to the low-rank
direct-tuple expansion. Do not mistake this for a test that the complete
contextual network has strict raw four-body degree or IRC safety.

### Gradients, trainability and symmetries

Use independent FP64 autograd/finite-difference checks through factor scores,
normalization, mixed moments, Z/rho, RMS paths and all readout blocks. Nonzero
readout fixtures must verify finite, nonzero gradient norms for factor/score
weights/biases and native source r. Use nondegenerate losses/cotangents; a sum
that vanishes by symmetry is not a useful gradient-coverage test.

Verify unsupported-order gradients are zero and supported-order derivatives
match direct enumeration. In particular, the normalizer and rho derivatives
must not be detached. Test zeros and tiny products to cover bounded RMS
derivatives, and scalar weight rescaling invariance before the bounded-score
parameterization. No square roots of zero variances without the declared epsilon.

For fixed post-trim r/m, permuting the constituent set and corresponding pair
axes permutes receiver messages equivariantly, within numerical tolerance.
Permuting a head/readout consistently gives the expected head permutation.
Changing unrelated jets cannot change a head's aggregation on a fixed r input.
The full model is tested for permutation/batch-composition invariance in eval
with trimming/dropout disabled for the oracle; native training BN and stochastic
trimming do not imply identical train trajectories under such permutations.

Run a sixteen-successful-update disposable learning probe with varied sets of
at least four valid constituents. Confirm that each order's zero readout moves
and later factor/score learning is available. Report per-order and per-block
gradient/update norms, not a demand that every scalar changes at every step or
that cross-entropy decreases monotonically. Separately activate outputs to
test gradients that are expected to be blocked at identity initialization.

### Whole-model identity, checkpointing and registration

1. Native construction/shared state and immediate copying are exact. With
   many-body outputs zero, compare logits and shared gradients against native
   chunk-64 and disposable native chunk-16 variants. The latter isolates
   source tiling from new computation. Use active native State-EV fixtures,
   not only its zero-initialized value projections.
2. Reuse the typed native identity policy in [`identity.py`](identity.py): only
   registered FP32 BN running mean/variance receive bounded post-forward
   differences. Integer counters, parameter copies, initial/serialized state
   and RNG identities remain exact. Do not allow arbitrary buffers by suffix.
3. Activate all three new readouts in both blocks and all native State-EV
   outputs. Check fourteen new parameter tensors, the thirty-two **native**
   State-EV tensors and all independent layerwise bias heads. The old helper's
   hard-coded count of every name containing `.state.` is no longer valid;
   adapt candidate tests to separate `.many_body.` names without editing it.
4. Compare fused production tiles 16 against tiny direct/tile-64 candidates
   with identical weights in FP32/AMP, and checkpointed against uncheckpointed
   active forward/backward. Keep precision identical during recomputation.
5. Verify native call/RNG order: one trimmer, embedding/pair encode once, eight
   particle blocks/MHAs, two class blocks and classifier once. State helper
   tile counts are `ceil(N/64)` in blocks 1-6 and `ceil(N/16)` in blocks 7-8.
   Actual native dropout is called once per original site, never by the new head.
6. Alternate shapes/model instances, force exceptions mid-forward, and perform
   checkpoint backward after outer pair caches clear. Global-offset masks and
   source arguments must remain correct. No previous-jet binding may survive.
7. Strict whole-candidate checkpoint/deployment reload must reproduce FP32
   predictions. Missing readouts/factors, duplicate native registrations,
   changed rank/block IDs or a native-only export labeled many-body all fail.

### Failure probes and predeclared bounds

Inject bad support counts, a nonpositive supported denominator, signed-numerator
clamping, unsupported nonzero output, wrong power/correction, missing precision
scope, malformed checkpoint, data fetch mismatch and corrupted manifest. They
must produce explicit failure, not a finite fallback that bypasses an order.
Test controlled AMP gradient overflow: exact skip decision, no optimizer/
Lookahead advancement on skip, attempt/data advancement retained, then a finite
next update. Failed forward health is fatal, not counted as a benign skip.

Freeze tolerances before cluster evidence. For standard comparisons use
`abs(actual-reference) <= atol + rtol*abs(reference)`; all nonfinite values fail.

| Comparison | Policy |
| --- | --- |
| Independent FP64 raw/normalized math | rtol=1e-9, atol=1e-10 |
| Independent FP64 gradients | rtol=1e-7, atol=1e-9 |
| FP32 raw distinct means vs same-input FP64 oracle | rtol=1e-4, atol=1e-5 |
| FP32 normalized-view/candidate equivalent outputs | rtol=3e-4, atol=1e-4 |
| FP32 active equivalent gradients | rtol=1e-3, atol=2e-4 |
| Zero-extension native outputs / shared gradients | rtol=1e-5, atol=1e-6 / rtol=1e-4, atol=1e-5 |
| AMP equivalent outputs / gradients | rtol=2e-3, atol=2e-3 / rtol=1e-2, atol=1e-3 |
| Immediate save/restore; inputs, RNG, counters, LR, skips | Exact |
| Rolling model/optimizer/buffer float state | error <= min(1e-4, 1e-5+1e-4*abs(reference)) |
| Rolling loss | error <= min(2e-4, 1e-4+1e-5*abs(reference)) |

Compare FP32 factorization against FP64 using the **same projected factors and
pi**, so projection quantization is not mislabeled as exclusion error. The
larger normalized-view bound accounts for small signed cancellation followed
by an RMS derivative up to 100. It does not waive wrong signs, support handling
or missing gradients. Report worst absolute/normalized errors, tensor paths and
first divergence. Tests must include both near-zero and ordinary-scale results.

Numerical trajectories need not be bitwise equal; immediate serialization may
not change values. A failed bound requires component diagnosis, not automatic
tolerance widening, all-FP32 substitution or removal of equality checks. A
material numerical revision is separately reviewed and frozen as a new version.

## 11. Full training, data and diagnostics

Use the existing full JetClass/Ranger recipe from
[`part_ev_fullscale/protocol.py`](../part_ev_fullscale/protocol.py),
[`optimizer.py`](../part_ev_fullscale/optimizer.py) and
[`data.py`](../part_ev_fullscale/data.py), with accurate layerwise/one-GPU
metadata rather than inherited shared-bias/DDP descriptions:

- Fresh seed 101; official 100M train pool; unchanged 17 features, four-vectors,
  native trimmer and 128-particle capacity. No observers, ancestry or new data.
- Global/local batch **512** on one GH200, native BatchNorm, no DDP/SyncBN.
  Two training and two validation loader workers; continuous independent train
  and validation streams. Never recreate iterators at every check.
- **1,000,000 attempted updates**, nominally 512M exposures, and **50 validations**
  every 20,000 attempts, each with 1,280,000 events. Reporting intervals are
  not full passes through 100M distinct jets. Log successful updates and skips
  separately; do not secretly extend the attempt budget to replace skips.
- Weaver RAdam, betas (0.95,0.999), epsilon 1e-5, weight decay zero, Lookahead
  every six successful steps with alpha 0.5. One native Ranger optimizer over
  all native/new parameters, including the exact ordered slow-weight mapping.
- LR starts at 1e-3. Use the existing zero-based milestone function: decays at
  interval indices 35..49, first applied at one-based attempt 700,001, reaching
  1e-5. No new warmup, module LR scaling, clipping or alternative optimizer.
- Native ten-class CE only. No extra diversity/orthogonality loss, focal/AUC
  objective, smoothing, EMA selection or early stopping. FP16 native AMP/FP32
  masters/GradScaler in training; FP32 evaluation; no added dropout.

Native attention dropout remains unchanged; the new bounded set aggregation
does not consume those dropout weights. It still passes through the original
Block residual dropout. This is part of the proposed architecture, not a claim
that every new path has identical stochastic regularization to State-EV.

Seed all model RNGs with 101 before CPU construction, and, on a fresh training
start, reset model RNGs to 101 after loader/iterator setup as in the existing
single-GH200 engine. Loaders use their own frozen deterministic generators.
On resume use the saved model RNG after raw-stream replay instead of reseeding.
Record this exact startup/replay policy in the runtime identity.

Freeze the official train/val file/entry/content inventory and preprocessing
YAML with the existing strict reader. Never silently skip corrupt files. Class
order is `QCD,Hbb,Hcc,Hgg,H4q,Hqql,Zqq,Wqq,Tbqq,Tbl`; verify against frozen YAML.
Labels enter CE only. No independent test file is inspected during preparation,
benchmarking, development, checkpoint or candidate selection.

Log progress every 100 attempts and detached mechanism summaries every 1,000:
actual attempts/successes/skips, LR/scale, last committed check, throughput,
per-head M/Z/rho ranges, unsupported counts, descriptor RMS, order-specific
correction/native norms and gradient norms. Log only bounded aggregates, not
pair/tuple banks. Use the same forward quantities, not additional stochastic
forwards or legacy diagnostics that rerun state computation. Diagnostics do not
automatically change the model/loss/order coverage.

## 12. Complete restart and transactional state

Save complete **latest** state every 1,000 attempts, before/after validation
and on cooperative stop at a complete attempt boundary. Best weights alone
cannot resume training. Payload includes:

- Whole native/candidate model and BN buffers; all factor/score/readout tensors.
- Ranger inner moments/cache, ordered Lookahead slow weights/counter, scaler,
  attempted/successful/skipped counts and LR position.
- Python/NumPy/Torch CPU/CUDA RNG, native trimmer Python counters, named module
  train/eval flags and scoped native `use_amp` state outside precision contexts.
- Consumed train and **committed** validation batches, completed checks,
  first-best accuracy/check, selected immutable weight path/hash and timers.
- Phase `train`, `validation_pending` or `complete`; frozen source/science/data/
  task/runtime identities, precision/chunk policy and checkpoint schema.

No moments/factors for individual jets or temporary pair caches are serialized.
Strictly check full names/shapes/dtypes and optimizer mapping on restore; native
parameter order differs from a model that lacks the inserted heads. Do not
permissively load a native optimizer or only restore fast Lookahead weights.

Use two complete restart generations plus one atomic temporary. Write, flush,
fsync and verify new files before publishing an atomic latest/previous pointer.
An invalid latest may use previous only through explicit audited fallback.
Never reset a partial run to seed initialization because a file is missing.

Validation uses a small transaction manifest: pre-validation restart/cursor,
pending check JSON/selected weight, then post-validation restart and durable
commit. Only committed checks count. On interruption reconcile owned pending
artifacts and replay validation from its last committed cursor; no guessed
partial cursor or blind overwrite of apparently committed results. Crash-test
each publication step, including a new best and completion marker.

Retain selected weights referenced by either retained restart, one pending
selection and final `best_model_val.pt` (budget four files). Reclaim only owned,
unreferenced generations after durable commit and reference audit. Do not keep
fifty improving checkpoints by default, remove another campaign's files, or
delete a selected checkpoint still referenced by the previous restart.

Recreate unchanged loaders on resume and replay consumed **raw batches** without
model/optimizer work, then restore saved modes/RNG/trimmer state. The next phase
makes its intentional train/eval transition once. Replay counts against the
allocation; do not serialize prefetch queues or dataset caches. Independently
verify real train/val next-batch hashes after replay, not only fixed fixtures.

From a populated optimizer state, run seven-update reference, uninterrupted
repeat, disk-start and resume-after-three probes crossing a Lookahead and small
validation boundary. Immediate complete roundtrips, input hashes, RNG, integer
counters, LR, skip/scale schedules are exact; rolling float state/loss follows
Section 10's limits. Inspect all model/optimizer tensors and record worst paths.

Use a 900-second warning for GPU phases and poll after every complete attempt,
plus bounded validation/replay chunks. Flush safe progress on stop; incomplete
training returns nonzero (e.g. 75), preventing afterok evaluation. No automatic
requeue/retry or three-day segmentation. Explicit reviewed resume first checks
terminal Slurm accounting and reconciles the old owned dependency tail before
creating a replacement; never run overlapping trainers on the same outputs.

Only publish training completion after exactly 1M attempts, fifty committed
checks, finite complete state, consistent skips/successes/Lookahead position,
and the first-max selected checkpoint/hash audit. Invalid or unknown accounting
is not evidence that it is safe to resume.

## 13. One-GH200 benchmark-to-production pipeline

### New package and authority

Future implementation lives in `part_ev_manybody/`: `config.py`, `moments.py`,
`messages.py`, `model.py`, `precision.py`, `observations.py`, `verification.py`,
`runtime.py`, `restart.py`, `benchmark.py`, `evidence.py`, `protocol.py`,
`submission.py`, `engine.py`, `README.md`, `__init__.py`, plus
`scripts/{run,submit}_part_ev_manybody.py`, matching `sbatch/` scripts and
Section 10's tests. Use audited read-only native helpers and the newer
[`part_ev_class_hypothesis`](../part_ev_class_hypothesis/) one-GH200 lifecycle
as a precedent, not its hard-coded paired task/metric/precision globals.
Do not depend on an unimplemented neighboring proposal's future Python code.

Output root: `checkpoints/part_ev_manybody/<unique-tag>/`; frozen `source/`,
launch/source manifests, prepared campaign, raw evidence, benchmark summary,
submission journals and separate production artifacts. Production run ID:
`FACTORIZED_MANYBODY_STATE_EV_LAYERWISE`, seed 101. Default full-production
task list contains **one candidate**. A disposable native benchmark/reference
model is not a second full training authorization.

Planned modes: read-only `plan`, `review`, `status`; benchmark-only `benchmark`;
`pipeline --reviewed` for admission-gated automatic production; authenticated
`dispatch --reviewed`; explicit same-campaign `resume --reviewed`.

```text
CPU prepare --afterok--> GH200 benchmark --afterany--> CPU summary
summary --afterok--> CPU dispatch
dispatch submits: candidate train --afterok--> full-5M validation --afterok--> report
```

Summary runs after failure to explain evidence, but returns nonzero if admission
is incomplete/failed. Dispatch recomputes admission from raw hashed evidence,
not a mutable passed flag or Slurm exit alone, and rechecks resources/storage/
source/runtime before submitting. Benchmark/campaign evidence is not itself
production authority. Only the explicit reviewed pipeline/dispatch authorizes
the frozen candidate task; workers reauthenticate their production plan.

Freeze a clean committed source archive, required tracked files and complete
inventory/hashes. Exclude data, environments, checkpoints, `.git`, mutable
caches, path traversal and symlinks. Worker imports must resolve into frozen
source, not the current checkout; later pushes/pulls cannot alter queued jobs.
Record installed pinned Weaver source identity, canonical interpreter,
scientific/precision/data/metric identities and actual relevant GPU/runtime
properties. Node names are not part of mathematical identity. A library/driver
change requires explicit review, not silent waiver or environment installation.

Compute installed-distribution inventory from explicit interpreter purelib/
platlib roots; optimizer imports adding vendored sys.path entries are not new
installed packages. There is no new C++/Triton build. Use actual installed APIs
and backend capabilities, not a guessed PyTorch minor version or newer online
documentation as a substitute for runtime evidence.

Use owned locks, canonical direct-child outputs and durable unknown submission
intent **before** each sbatch, then strictly parse/record the returned job ID.
Reconcile ambiguous responses or partial chains against Slurm; no blind retry.
Sanitize inherited SBATCH/SLURM submission settings and stale rank/CUDA overrides
before submission, but retain actual allocated CUDA visibility inside workers.
No cancellation, manifest mutation or dependency on unrelated campaigns is
authorized. Optional comparator artifacts are immutable/read-only.

### Resources and isolation

Linux aarch64, `tigris`, one visible `gpu:gh200:1`, native BatchNorm, batch 512,
12 CPUs/128 GiB host RAM for GPU jobs, two data workers, four Torch/OMP/MKL
threads and OPENBLAS_NUM_THREADS=1. No torchrun, NCCL overrides or multi-GPU
batch scaling. Use the existing
`/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python`; do not modify
it. Validate account (existing default `reu-aisocial`) and actual Slurm limits.

Planned initial requests: prepare 2h CPU/8 CPUs/64 GiB; benchmark 5h30m/one
GH200/12 CPUs/128 GiB with a 5h internal work deadline; summary 15m CPU/2 CPUs/
4 GiB; dispatch 30m CPU/2 CPUs/4 GiB; report 1h CPU/2 CPUs/8 GiB. Train/evaluate
walltimes are measured below. CPU phases do not receive GPU-style early-warning
signals. Confirm partition/account/QoS limits and Slurm `--test-only` acceptance
before a real submit. These requests are a plan, not verified current availability.

### Required benchmark evidence

Preparation checks exact inventories/counts, shared initialization, preprocessing,
actual train/val file headers/content and environment. Do not inspect the test
split. Run disposable control and candidate sequentially on the same allocated
GPU, releasing models/allocations between arms for valid peaks. Never initialize
production from trained/timing/perturbed benchmark states.

GPU admission must contain:

1. Independent direct-enumeration math, active forward/gradient and zero-output
   identity, dtype checks, small-jet/masking/permutation tests, failure injection,
   16/64 tile and checkpoint equivalence on the actual device. Include native
   chunk-16 execution-only probes as well as the usual native chunk-64 reference.
2. Populated-optimizer complete-state seven-update restart trials, candidate
   learning probes and independent real ROOT train/val replay fingerprints.
3. Real continuous training: 20 warmup attempts and **4,200 measured**, windows
   `[1000,1000,1000,1000,200]`, batch 512, native trimming, production health/
   logging cadence, actual parameter/scaler/Lookahead changes and cold fetch.
4. Full-128 training stress: ten warmup plus forty measured attempts at batch
   512, with active new orders, backward and optimizer. Restore native trimmer
   policy afterward. Trimmed real batches cannot certify full-capacity memory.
5. FP32 128k-event end-to-end streaming validation at batch 512 with separate
   metric time, plus full-128 FP32 validation stress at batch 512.
6. Whole-model, full-N=128 FP32 inference: batch 256 throughput, ten warmup plus
   twenty measured; batch one latency, ten warmup plus one hundred measured.
7. Complete restart transfer/write/read/strict-restore, selected-weight write/
   load, retention-transaction timing and serialized sizes/hashes.
8. One real finite 100k-event validation-file pass with workers=0, first-fetch,
   prediction write/read and provenance; bounded synthetic 5M CPU merge/metric
   timing. No persistent second full-size prediction copy or test samples.
9. Short active stage profiles: native state features, role projection,
   head-weight normalization, moments, distinct correction, order normalization,
   readouts, backward/recomputation and optimizer. Every required scope must be
   represented. Do not retain full traces or trust zero-readout bypass timings.

Record allocated/reserved GPU peaks and process-tree host memory including
workers. Require both GPU peaks <=90% of actual physical GPU memory, host peak
<=90% of requested host RAM, all correctness/precision checks passing, finite
state and complete evidence. Measured windows require <5% AMP skips, with startup
history separate; settled short restart probes require no skips and identical
skip decisions. Repeated overflow or failed forward health needs diagnosis.
Do not use GH200 unified memory as an unreported paging/offload policy.

Raw evidence identifies schema/source/science/data/runtime, arm/counts and every
window, peak, precision observation, gradient coverage, numerical worst error,
restart/probe hash, stage scope and I/O measurement. Summary rechecks component
evidence rather than accepting a single success bit. Missing, corrupt,
mismatched, timed-out or incomplete phases block production. No automatic batch
reduction, particle truncation, order removal, shorter timing coverage, tolerance
change or CPU fallback to make admission pass.

### Runtime projection and ceilings

For the candidate, s is the slowest valid real-training window seconds/attempt,
V the end-to-end 128k validation time, W complete restart transfer/write/hash/
transaction seconds, B selected-weight write seconds, C startup/cold seconds:

```text
T_train = 1_000_000*s + 50*10*V + 1_102*W + 51*B + C
requested_train_hours = ceil(1.30*T_train/3600)
```

The write counts conservatively cover periodic/pre-post-validation/final
restarts and every check improving. Bounded retention saves space, not write
time. Document any costs already included in s/V; never hide overhead in an
unexplained subtraction. Queue delays and future raw-stream replay are extra.

Full evaluation uses the slower of scaled 128k FP32 processing (metric time
removed) and fifty real finite-file processing times, then adds prediction
write/read, selected-weight load, 5M merge/metrics and 30% margin. Do not count
the same metric pass twice. Report training compute, validation, writes, walltime,
inference latency and allocated GPU-hours distinctly; no promised speed ratio.

Proposed review ceilings are 480h training and 24h evaluation; the reviewed
request freezes the user's chosen limits, additionally bounded by live
partition/account/QoS ceilings. If a measured recommendation exceeds one,
**stop before production**. Never clamp a larger estimate to 20 days or silently
shorten the full schedule, remove an order, change chunk policy, add GPUs or
create segmented chains. A resource/design/recovery revision needs new review.

## 14. Optional controls and ablations

The default pipeline trains only the candidate. An explicitly supplied completed
GH200 LW State-EV comparator is reused read-only after its input/schedule/seed/
BN/precision/selection and relevant execution identities are audited. Missing
matched comparison evidence limits claims; it does not authorize an extra
training or automatically block a healthy candidate. A SPORC historical curve
must be labeled hardware/BN-execution-unmatched.

Additional full trainings below require separate authorization and task identities:

1. A native GH200 control, preferably matching the last-two-block execution
   chunks, if no compatible completed control exists; matched repeated seeds
   for finalists. A disposable chunk-only probe is not a repeated-seed result.
2. **First-order-only:** retain factor/score heads and readout2, remove readout3/
   readout4. Same role/weight preparation, no explicit multi-sender product
   contribution. Analytic count: 2,383,478; disclose lower capacity/compute.
3. **With-replacement product control:** replace conditional pair/triple means
   by `T_A*T_B`, `T_A*T_C`, `T_B*T_C`, `T_A*T_B*T_C`, take supported
   Z=1, and retain the same M>=q availability policy, raw/normalized streams,
   high-order shrinkage rule and readout shapes. Same parameter count, different
   method. This tests corrected distinct-sender products against ordinary
   nonlinear products of means, not an incorrectly normalized numerator.
4. Uniform-weight and raw-only/normalized-only variants, with absent modules
   genuinely removed/counts disclosed rather than unused trainable padding.
5. A real capacity-/compute-matched generic pooled-statistics/MLP and native
   capacity control, designed and counted explicitly before those runs. These
   are not silently appended to primary production.

Other insertion points/rank choices are later separate hypotheses, not a hidden
seed-101 search. Predeclare any pT/multiplicity/soft-radiation slice analysis:
normalized tuple patterns may exploit multiplicity or simulation-specific
details. Better tagging does not automatically establish robustness to detector
or hadronization shifts. Do not quietly change inputs or add datasets to address
that question within this campaign.

On trained validation checkpoints, zero one order or randomize factor/weight
associations within jets as bounded sensitivity diagnostics. Use explicit cloned
probe state and restore it; do not use `disable_new`, which removes native
State-EV. Such interventions are distribution-shifted diagnostics, not matched
training controls, label-preserving particle augmentations or independent proof
that the claimed mechanism caused a gain.

## 15. Persistent storage, selection and evaluation

### Bounded owned storage

Use existing ROOT data/environment and separate owned outputs. No particle,
role, tuple or per-jet moment cache on disk; no dataset copies or full profiler
traces. Keep benchmark probes within 2 GiB and frozen source/manifests within
256 MiB, otherwise revise the reviewed budget explicitly. With P_model the
whole candidate parameter count (not factor rank), budget production bytes as:

```text
production_bytes = 4*(8*P_model + 1 MiB)       # selected/pending/final weights
                 + 3*(24*P_model + 16 MiB)   # two restarts plus temporary write
                 + 5_000_000*48              # ten FP32 logits and int64 label
                 + 256 MiB                  # bounded logs/diagnostics
                 + 64 MiB                   # metadata/chunk scratch
owned_total = production_bytes + 2 GiB + 256 MiB
```

At P_model=2,449,014 this is about 3.074 GiB owned, plus the shared 4-GiB free
reserve: plan approximately **7.08 GiB** before subtracting committed owned
bytes. Measure actual model/optimizer payloads, source and transaction high-water
marks in the benchmark; these are estimates, not observed byte guarantees.
Increase the declared budget/recheck admission if measurements exceed it.

Hard-gate this campaign's remaining budget plus the 4-GiB reserve. Other
campaigns' speculative future reservations are **advisory**, consistent with the
requested storage policy; warn about concurrent writes without letting stale or
malformed foreign manifests block this campaign. Stop safely on low disk/write
errors; never delete environments/data/other campaigns automatically. Section 12
reclaims only audited unreferenced files in this owned campaign.

### Selection, full validation and final reporting

Choose highest training-time validation accuracy with first tie retained,
after all fifty checks. Accuracy, AUC and rejection use that same checkpoint,
not a separately selected best per class/working point. Show curves at equal
attempt cutoffs and disclose successful-update/skip differences.

Final evaluation processes every event in all fifty official 100k validation
files, verifies 5M events and balanced 500k/class totals, uses FP32 whole-model
inference and strict finite readers with workers=0. Freeze selected checkpoint,
source/campaign/data hashes before evaluation. Save resumable per-file logits/
labels with sidecars recording identities, counts and payload hashes; authenticate
existing chunks before skipping. Corrupt or identity-mismatched chunks are not
completed evidence. Do not retain both permanent chunk files and a second merged
prediction dataset; merge/metric scratch is bounded host memory.

Use existing declared metrics and tie policies. For each signal s rank by
`logit_s-logit_QCD`, equivalent to `p_s/(p_s+p_QCD)`, and report R50 where
defined plus all other declared operating points. Save target/achieved signal
efficiency, threshold, total/passing signal and QCD counts. Relative rejection
change is `100*(R_candidate/R_control-1)` only when both are defined.
Zero accepted QCD events do not establish precise infinite rejection.

Report accuracy, macro OVO/OVR AUC, confusion patterns, all class-wise points
including regressions and appropriate counting intervals/limits. State that
conditional binomial intervals omit signal-threshold uncertainty; any paired
bootstrap needs a predeclared policy preserving common-event structure.
Do not treat a few rare-tail count changes as a precisely measured large gain.
Keep metric summaries bounded, not permanent dense ROC tables for every threshold.

The full-5M validation population overlaps checkpoint selection. It is **not
independent test**. Keep the independent 20M test unopened during design,
preparation, benchmarking, training/hyperparameter/checkpoint/candidate selection.
Only a separate explicit final evaluation after freezing finalists, seeds and
metric code may use it. Never label a validation maximum as final test accuracy.

Reports identify the complete architecture/body convention, exact inventory,
source/runtime/BN/precision/chunk policy, complete training/check budget, selected
checkpoint/check, every metric population, timing/allocated GPU-hours, AMP skips
and storage high-water mark. If no authenticated control exists, print candidate
results with comparison unavailable rather than guessing or launching a donor.
Mechanism claims require Section 14's evidence, not just a favorable final number.

## 16. Implementation sequence and acceptance

1. Freeze the body-order/tuple convention, bounded score and raw/normalized
   basis. Derive inclusion-exclusion and direct-enumeration FP64 tests,
   including all availability and derivative failure cases.
2. Implement pure `moments.py`/head operations with precision/health contracts;
   compare every intermediate and gradient to independent tiny enumeration.
3. Integrate fused 16-query state chunks in the last two blocks, preserving
   native objects, cache/offset lifecycle, zero-extension and active 16/64
   equivalence. Verify all fourteen new and thirty-two native state tensors.
4. Add candidate-aware observed precision, learning probes, whole-model export,
   complete restart transactions/retention and real train/val replay checks.
5. Implement independent full training/evaluation/reporting and benchmark/raw
   admission adapters; do not import paired hard-coded task globals unchanged.
6. Implement immutable snapshot launch, reviewed pipeline/dispatch/resume,
   source/runtime/storage/live-Slurm checks, durable journals and read-only
   progress. Ensure the printed full-training count is one by default.
7. Run local math/model/launcher negative tests and shell syntax checks. Fake
   Slurm tests cover failure at every phase, missing/corrupt evidence, timeout,
   memory/over-limit walltime, low disk, ambiguous submission, repeat dispatch,
   interrupted validation/reclamation and overlapping resume attempts.
8. Only after these pass document queue commands and declare benchmark queue
   readiness. Actual passing GH200 evidence and authenticated reviewed authority
   are still necessary before automatic production submission.

Unresolved questions are empirical performance, real throughput/peaks/kernel
behavior and comparator availability. The primary equations, indices, masking,
normalization, scope, lifecycle and failure behavior are specified here rather
than delegated to ad hoc decisions while implementing. A material change is a
new identified design/snapshot, not a silent benchmark retry.
