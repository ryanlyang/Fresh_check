# State-adaptive physical reference frames on full layerwise State-EV

Recorded: 2026-12-06. **Implementation specification only: not implemented,
benchmarked or authorized production.** The future independent experiment
targets **one GH200 on Tigris**. This document changes no model, campaign,
environment, existing snapshot or queue and opens no independent test data.

## 1. Scientific objective, evidence and novelty boundary

Can context-selected physical views expose energy sharing and angular structure
that the full, noncompact, all-eight LW State-EV model finds harder to learn
directly in detector coordinates? A signal and a QCD look-alike can have similar
lab-frame constituents but different patterns in suitable composite rest frames.
The hypothesis is a more useful inductive route to that already available
information, not additional measurements or information-theoretic superiority.
Final independent-test accuracy and class-wise QCD rejection are the goals;
no numerical improvement is predicted or guaranteed.

Start from [the four-direction overview](FOUR_NEXT_STATE_EV_DIRECTIONS.md), but
make three deliberate refinements:

1. Construct **two complementary soft composites**, rather than unconstrained
   independent sums. Each has positive support, their momenta sum to the jet,
   and they cannot both discard all but one hard constituent.
2. Construct frames after block 4, **refresh after block 6**, and reuse each
   pair for two later blocks. This permits a second state/geometry feedback
   step without rebuilding frames at every layer.
3. Specify a smooth timelike fallback before normalizing a four-velocity.
   Positive weights preserve future causality for physical inputs but do not
   make a collinear massless sum strictly timelike. A denominator clamp alone
   would not define a valid rest frame.

These are concrete, defensible starting choices, not measured optima. The
proposal is not necessarily the smallest addition: it supplies both attention
bias and physical value messages, with nonlinear shared frame encoding and
independent late-layer outputs. It leaves the successful native pathways in
place rather than replacing them or constraining all learned features to be
four-vectors.

### Primary prior art and limitations

- [Lorentz Boost Networks, Erdmann et al.](https://arxiv.org/abs/1812.09722)
  already learn positive combinations for composite particles/rest frames,
  perform differentiable boosts and extract discriminative kinematic features.
  Its original combination matrices are trained parameters shared across
  events, not our contextual per-particle scoring functions. Learned boosts,
  positive combinations and rest-frame angular features are not new claims.
- [LorentzNet](https://arxiv.org/abs/2201.08187) already learns Lorentz-equivariant
  scalar/vector message passing using Minkowski products. Adaptive geometric
  representations and using them in learned messages are not new in general.
- [L-GATr](https://arxiv.org/html/2405.14806v3) constructs Lorentz-equivariant
  layers with spacetime geometric algebra and supports explicit symmetry-
  breaking reference inputs. This proposal does not reproduce that
  architecture or inherit its equivariance guarantees.

The possible contribution is **context-conditioned, repeatedly refreshed
physical-frame feedback inside a strong State-EV classifier**, with useful
measured gains beyond static frames, soft partitioning and extra pair capacity.
The numerical fallback and successful engineering are important, but alone do
not establish research novelty. Further literature scrutiny and controlled
results are required before any paper claim.

Unlike selected relations or multiscale pooling, no tree or hard region scaffold
is constructed. Unlike decay-hypothesis combinations, no candidate decay roles
or prong tuples are enumerated. Unlike latent shower grammar, no latent tree
assignment is marginalized. Unlike adaptive regression, this performs no fit
to learned targets. It is an independent addition to LW State-EV, not a stack
with the other three new proposals.

The historical 86.3151% is a seed-101 training-time validation maximum at check
49/50 from two-A100/SyncBatchNorm execution. It is neither independent-test
performance nor an execution-matched GH200 control. Preliminary results from
earlier additions do not establish a performance ceiling.

## 2. Locked backbone and primary design

Use [`build_model('state_layerwise', ...)`](model.py): eight width-128 particle
blocks, eight heads, ordinary EV and rank-32 State-EV in **all eight** blocks,
a shared width-64 native pair stem and eight independent layerwise bias heads,
two native class-attention blocks and the native classifier. Base parameter
count: **2,327,462**. Preserve native preprocessing, 17 features, four-vectors,
128-particle capacity, dropout, pair-normalization sharing, query-chunk-64
State-EV execution and native State-EV checkpointing. No compact or selected
model substitution.

| Decision | Primary value |
| --- | --- |
| Stage A | Construct from completed H4; use in particle blocks 5 and 6 |
| Stage B | Construct from completed H6; use in particle blocks 7 and 8 |
| Learned views | Two complementary positive composites per stage |
| Frame construction | Shared particle scorer with per-jet state context |
| Safety | Smooth composite -> whole-jet observer -> lab-observer fallback |
| Physical operations | FP64 composite/boost core, compact FP32 derived features |
| Pair encoding | Shared across the two frames, independent between stages |
| Frame pooling | Mean of nonlinear per-frame encodings; frame-exchange invariant |
| Feedback | Bounded bias correction and an additional EV-like value source |
| Output initialization | Four bias heads and four frame-value tensors zero |
| Objective | Original cross-entropy only, end-to-end |
| Default production | One fresh seed-101 candidate; no implicit full control |
| Training | Batch 512; 1,000,000 attempted updates; 50 validation checks |
| Platform | One Tigris GH200, native BatchNorm, no DDP |

Block numbers here are one-based: stages attach after `blocks[3]` and
`blocks[5]`; frame feedback modifies `blocks[4:8]`. Stage B observes H6 that
already includes Stage A's learned feedback. Neither stage is detached from
the backbone. Refreshing is a forward calculation, not inference-time SGD or
adaptation across jets.

## 3. Physical input contract and a strictly separate numerical proxy

### 3.1 Unchanged measured inputs

The public input tuple remains points [B,2,N], features [B,17,N], vectors
[B,4,N] in **(px,py,pz,E)** order, and mask [B,1,N]. Run the native trimmer once
and construct everything from its retained vectors/mask, with the corresponding
hidden-state alignment. N<=128; nonprefix valid masks are legal. Reject an
empty jet. A singleton remains a valid native input but has no frame correction.

Do not boost latent feature channels as though they were four-vector components.
Do not boost d0, dz, their significances, PID, charge or detector-frame tracking
features. They retain their original definitions and native route. Particle
states may use them to decide which particles define a physical view; this
does not convert those measurements into Lorentz scalars or rest-frame tracks.
No additional raw track channel, jet observer, truth label or ancestry enters.

Use Minkowski metric (+,-,-,-) and c=1. Mathematical four-vectors below are
written (E,p), despite the unchanged public channel order.

### 3.2 Causal proxy for floating-point roundoff only

Positive combinations are physically safe only if inputs are future causal.
The raw PF four-vectors arrive in finite precision. For the **new geometry
branch only**, promote retained values to FP64 and define:

```text
k_i = ||p_i||_2                         # vector_norm, zero subgradient at zero
deficit_i = max(k_i-E_i, 0)
scale_i = max(E_i, k_i, 1e-9 GeV)
roundoff_ok_i = deficit_i <= 1e-5 * scale_i
Eplus_i = max(E_i, k_i)
pplus_i = (Eplus_i, p_i)
```

Require finite valid inputs and E_i>=0; a negative energy/nonfinite valid input
is fatal, not a padded value to hide. If any retained constituent violates
`roundoff_ok`, mark that jet **unsupported_noncausal** and make its new bias/
value corrections exactly zero. Do not make a large energy repair or reject
only its inconvenient particles. Other jets still use their declared path.
Freeze this rule and log its frequency, maximum deficit and reason.

Tiny accepted energy lifts are an explicit numerical proxy, not a new measured
energy or a particle mass hypothesis. The native vectors/features are never
changed, saved differently or routed into the proxy by mistake. Zero E and
zero p are legal. One can alternatively reject bad inputs in a future reviewed
version; that is not permission to change this rule after observing results.

Let J=sum_i pplus_i over valid retained particles, E_J=J^0. A jet is active for
the new branch iff n>=2, E_J>1e-9 GeV and no unsupported_noncausal flag. All
inactive calculations use safe dummy denominators/observers; their final
corrections are masked to zero. Do not evaluate an unsafe branch and rely on
NaN*0 or a later `where` to clean it up.

For active jets, use dimensionless q_i=pplus_i/E_J in the physical core. This
improves scale conditioning without normalizing or overwriting the native
inputs. Then sum_i q_i^0=1 and the total spatial norm is <=1, up to FP64
roundoff. Geometry is evaluated on GPU; no CPU clustering, event-by-event
transfer or dataset-wide feature cache is required.

For inactive jets set the working q array to zero with a safe energy denominator
already selected before division. Wherever beta/rho requires A^0, use
`where(active,A^0,1)` as the denominator, not an already computed 0/0 value.
Their beta is zero, gamma=1 and S is explicitly replaced by 1 before feature
division/logs. Native inputs remain untouched. These dummy values exist only
to make the tensorized disabled path finite; they are not synthetic particles
or a physical interpretation of an invalid jet.

## 4. State-dependent, complementary composite construction

At stage a in {after4,after6}, let H_a be [B,N,128]. Sanitize invalid states
before normalization. Compute nonaffine FP32 LayerNorm128(eps=1e-5), giving X.
Construct per-jet context:

```text
mean = sum_valid X_i / n
energy_mean = sum_valid q_i^0 X_i
score_input_i = concat(X_i, mean, energy_mean)       # width 384
t_i = Linear64->1(GELU(Linear384->64(score_input_i)))
b_i = 4*tanh(t_i/4)
c_1i = 0.05 + 0.90*sigmoid(b_i)
c_2i = 1-c_1i
C_r = sum_valid_i c_ri * q_i                       # r=1,2
```

The linears are biased; exact GELU is used. Each stage owns its scorer weights;
there are no per-slot parameters, learned sorting, hard argmax assignments or
class-dependent scorers. Form both complementary coefficients first, then mask
both to zero on invalid slots; do not compute masked c_2 as 1-masked_c_1.
With |b|<=4, valid
coefficients are in approximately [0.0662,0.9338], even tighter than the nominal
0.05 floor. They are **participation weights, not softmax over particles**.
Softmax-normalizing coefficients separately would change the frame context
and the complementary interpretation and is not the primary model.

Mathematically c_1i+c_2i=1 and C_1+C_2=sum_i q_i. Compute both positive sums
directly in FP64; do not obtain C_2 by subtracting two nearly equal momenta.
Conservation is tested with FP64 arithmetic tolerance, not asserted bytewise.
Positive weights preserve future causality; strictly timelike behavior still
needs the next section. The floor prevents a learned view from entirely losing
the rest of the jet; it is a deliberate expressivity restriction, not evidence
that two independent or sharper frames cannot perform better.

All state/score/weight dependencies remain on the autograd graph, including
the global context and Stage B feedback. Do not normalize a detached composite,
run this calculation inside the trimmer's no_grad block, or learn only the
downstream projections. No labels are required at inference.

## 5. Stable physical observers and differentiable fallback

### 5.1 Timelikeness and smooth support

For a positive-energy future-causal vector A, define:

```text
beta(A) = A_space / A^0
rho(A)  = (A^0-||A_space||)*(A^0+||A_space||) / (A^0)^2
rho_lo  = 1/1024^2
rho_hi  = 1/512^2
x(rho)  = clamp((rho-rho_lo)/(rho_hi-rho_lo), 0, 1)
w(rho)  = x^2*(3-2*x)
```

All operations are FP64. Values of rho outside [0,1] by more than 1e-12 are
a physical/numerical error after proxy/composite construction; fail with
context. Clip only deviations within that roundoff allowance. This is not
permission to clamp a substantially spacelike vector into a boostable one.

First define a whole-jet base observer:

```text
w_J = w(rho(J))
beta_B = w_J * beta(J)
B = (1, beta_B)
```

For each learned composite:

```text
w_r = w(rho(C_r))
beta_r = w_r*beta(C_r) + (1-w_r)*beta_B
F_r = (1, beta_r)
gamma_r = 1/sqrt(1-||beta_r||^2)
u_r = gamma_r * F_r
```

Use dimensionless sum(q) for J in these expressions; the velocity/rho are
unchanged. At well-conditioned C_r, F_r is proportional to C_r and its rest
frame is the exact composite rest frame. Near a null C_r, the frame transitions
toward the whole-jet base observer. The base itself transitions toward the lab
observer (1,0,0,0) when the whole jet is nearly null. Thus exactly collinear
massless jets and zero spatial momentum have finite, defined behavior.

In the transition these are **regularized observers**, not the exact rest
frames of the unmodified composites. Explicitly report that distinction. The
observer is a positive combination of C_r/C_r^0, J/J^0 and the lab time vector;
its future-timelike status is physical even when a lab anchor is needed.

Writing rho(beta)=1-||beta||^2 for a velocity, a time-normalized mixture satisfies
`rho(lambda*a+(1-lambda)*b) >= lambda*rho(a)+(1-lambda)*rho(b)`.
Whenever w(rho)>0, rho>rho_lo; the base has rho>=rho_lo, and an unblended valid
composite has rho>=rho_hi. It follows that every active F_r has rho>=rho_lo,
so gamma<=1024 in exact arithmetic. Validate this bound before sqrt; a result
outside its small FP64 rounding allowance fails rather than being silently
velocity-clipped.

The smoothstep has zero derivative at its endpoints. Inside the transition,
gradients include both w_r and beta(C_r); outside, the specified constant branch
has its actual derivative. A frame fully falling back loses that composite's
velocity gradient, but its contextual coefficients can still affect the
declared support features below. Do not introduce a straight-through estimator,
detach the fallback weight or force a separating auxiliary loss.

### 5.2 Stable vectorized boost, without arbitrary axes

Boost each q_i into the frame defined by u_r, with the convention that F_r's
spatial momentum becomes zero:

```text
d_ri = beta_r dot q_i_space
e_ri = gamma_r * (q_i^0 - d_ri)
k_ri = q_i_space + [gamma_r^2/(gamma_r+1)*d_ri - gamma_r*q_i^0]*beta_r
```

The coefficient gamma^2/(gamma+1) equals (gamma-1)/beta^2 away from zero and
has a finite 1/2 limit. Use the former form; never divide by beta^2 or construct
an arbitrary boost axis at beta=0. This is a true Lorentz transformation to
the **actual F_r observer**, including in fallback regions. It need not bring
the original C_r to rest when F_r has been blended.

For physical active q, e_ri>=0. A result below -1e-12 is fatal; a value in
[-1e-12,0] may be rounded to zero with a counted numerical diagnostic. Do not
take absolute values of invalid energies. Set S_r=sum_valid e_ri and require
positive finite S_r; the gamma/support bounds keep it away from a singular
whole-jet denominator. Keep raw and checked quantities for a scoped test/audit,
not as large persistent batch dumps.

Only O(B*2*N) quantities use FP64. Do not form an FP64 constituent-pair bank
or a [B,F,N,N,4,4] Lorentz-matrix tensor. Apply the same boost to all particles
of a frame and derive pair geometry from compact boosted quantities. The
ordinary latent V features and tracking channels are never Lorentz-boosted.

## 6. Derived features and frame-exchange-invariant pair encoding

### 6.1 Per-particle and per-frame quantities

In the FP64 core, for active frames define eps_z=1e-8, eps_dir=1e-6:

```text
z_ri = e_ri/S_r
ell(z) = log((z+eps_z)/(1+eps_z)) / log((1+eps_z)/eps_z)
den_ri = ||k_ri||^2 + (eps_dir*S_r)^2
n_ri = k_ri / sqrt(den_ri)
a_ri = ||k_ri||^2 / den_ri
mass2_i = max((q_i^0)^2 - ||q_i_space||^2, 0)
h_ri = mass2_i / [e_ri^2 + (eps_z*S_r)^2]
v_r = C_r^0                         # fraction of total jet energy
support_r = (sum_i c_ri)^2 / [n*sum_i c_ri^2]
g_r = log(gamma_r)/log(1024)
s_r = log(S_r)/log(2048)
```

Here n_ri is a **regularized spatial direction**, not a unit four-velocity;
a_ri is its low-momentum availability. No angle is assigned arbitrary physical
meaning when a particle is at rest in that frame. h lies in [0,1] up to the
declared rounding allowance. Avoid sqrt(mass2) and acos, whose derivatives are
unhelpful at massless/collinear boundaries. Inactive jets use S=1 and finite
dummy values, then their output bank/corrections are exactly masked to zero.

Cast these compact quantities to FP32 after the sensitive calculations. For a
query i and sender j, compute in FP32:

```text
cos_reg = clamp(n_ri dot n_rj, -1, 1)
d_rij = 0.5*(1-cos_reg)*a_ri*a_rj
d_rii = 0
balance_rij = (z_ri-z_rj)/(z_ri+z_rj+eps_z)
```

The clamp handles floating rounding of a mathematically bounded dot product;
record violations >2e-6 before clamping as errors. The explicit self diagonal
has zero angular separation. No self edge is removed. For genuinely resolved
directions d approaches half the opening-angle chord; near zero momentum it
smoothly disappears and the availability channels reveal why.

### 6.2 Exact 18-channel input and encoder

For each ordered pair in each frame, concatenate this fixed feature order:

```text
0,1:   ell(z_i), ell(z_j)
2:     balance_ij
3:     z_i+z_j
4,5:   d_ij, log1p(64*d_ij)/log(65)
6,7:   h_i, h_j
8,9:   a_i, a_j
10,11: c_ri, c_rj
12,13: v_r, support_r
14,15: w_r, w_J
16,17: g_r, s_r
```

All are derived from retained input momenta and contextual weights, not new
measurements. The support/observer-status channels distinguish an actual
composite rest frame from a fallback and protect the meaning of soft evidence.
They also provide a possible non-boost shortcut, which must be tested by
ablations rather than ignored in a novelty claim.

Each stage has one shared encoder for both frames:

```text
f_a(phi) = GELU(LayerNorm32(Linear32->32(GELU(Linear18->32(phi)))))
G_a,ij  = 0.5 * [f_a(phi_1ij) + f_a(phi_2ij)]
```

Both linears are biased, LayerNorm is nonaffine with eps=1e-5, and GELU is
exact. G has width 32, stored FP32, with invalid pairs/inactive jets zeroed
**after** the encoder. This is a nonlinear set-of-frames encoder, not averaging
the two four-velocities before feature extraction. A single averaged velocity
could erase the useful two-view evidence.

Shared encoding and mean pooling make arbitrary exchange of the two frame
labels irrelevant. The method does not require physically identified frame
roles or state-dependent sorting of them. Pair order is different: receiver
and sender features are directed. **Do not triangular-pack or mirror G as a
symmetric pair bank.** Native symmetric four-feature packing remains unchanged.

## 7. Feedback into native attention and value messages

For each late particle layer l, independently learn a biased B_l:32->8 and a
frame-value tensor T_l of shape [8,16,32]. The appropriate stage supplies G.
Define a bounded additive correction:

```text
Delta_l,hij = tanh(B_l(G_ij)[h])       # bound 1 per head
```

Mask it by valid receiver, valid sender and active jet **after** projection/
tanh, including bias intercepts. Cast only the resulting correction to the
native additive-mask dtype and add to that layer's already bound native bias.
Preserve original padding semantics. There is one native MHA call with
need_weights=True/average_attn_weights=False, not a separately reconstructed
softmax, extra QKV projection or second dropout sample.

Let A_l be the returned **post-dropout** attention weights. The ordinary native
attention, native EV and existing State-EV all use the same corrected
attention. Add a new per-head value message:

```text
pool_l,h,i,d = sum_j A_l,hij * G_ij,d
frame_l,h,i,o = sum_d T_l,h,o,d * pool_l,h,i,d
```

Do not renormalize post-dropout rows, reweight values with a different softmax,
or detach A. In autocast-disabled FP32 compute this pool/projection, then cast
the frame message to the existing EV+State message dtype. Preserve the native
addition order `existing = EV + StateEV`, then `joined = existing + frame`.
Merge heads and use the existing native attention output projection without
its bias, just as the original EV/State route does. Apply the original valid-
query mask. Do not add the ordinary output-projection bias again or duplicate
the original EV/State correction.

The original eight rank-32 State-EV branches still run with their original
math. This new value source is **frame-conditioned pair evidence**, not a
physical boost of the learned latent V vector. All native class attention and
classification remains unchanged. There is no separate new logit classifier,
classifier ensemble, class-conditioned frame per hypothesis or extra loss.

## 8. Initialization, parameter inventory and tensor interfaces

### 8.1 Baseline-preserving initialization

Construct the complete native reference before allocating new modules.
Initialize new stage scorers and frame encoders in an isolated CPU RNG fork
with a stable hash seed from `101:state-adaptive-reference-frames-v1`, using
Xavier-uniform weights and zero biases. Both stage scorers have nonzero final
weights: do not make all initial participation coefficients exactly 1/2.
Random nonidentical scores break an otherwise stationary frame-collapse
symmetry without fixed particle-index roles or truth-derived initialization.

Create modules on CPU inside that fork, seed the CPU default generator only,
and restore its prior state. Do not alter CUDA RNG or the native construction
order. Initialize every late-layer B_l weight/bias and T_l to **zero**. No
new dropout, BatchNorm, learned temperature, outer multiplicative gate or
frame-identity embedding is introduced.

At initialization the new heads output zero even though frame construction
and feature encoding run normally. Native logits, native buffers and native
gradients must match the reference under the same precision/RNG policy. Do
not bypass zero heads with a Python parameter-value check: they need their
initial gradients. Only the output heads need nonzero new gradients on the
first update; after they activate, the frame encoders and scorers must also
learn. Two zero-initialized factors in series would be a broken design.

In particular, a zero bias head's intercept can have zero first-step gradient:
its initial derivative is a constant score shift over valid keys, which
softmax removes. Do not demand nonzero intercept gradients at that identity
point. The later active-head fixture must exercise nonuniform tanh derivatives
and cover every declared parameter tensor.

Complementarity does not guarantee distinct physical velocities. A narrow,
single-mode jet can give indistinguishable frames even with different weights.
Do not claim that this initialization solves collapse empirically.

### 8.2 Exact count

| Component | Parameters |
| --- | ---: |
| One scorer, biased 384->64->1 | 24,705 |
| Two independent scorers | 49,410 |
| One shared-within-stage encoder, biased 18->32->32 | 1,664 |
| Two independent stage encoders | 3,328 |
| Four bias outputs, biased 32->8 | 1,056 |
| Four frame-value tensors, 8x16x32 | 16,384 |
| **Added** | **70,178** |
| **Full native plus frames** | **2,397,640** |

All new LayerNorms are nonaffine. There are **28 new parameter tensors**:
eight scorer tensors, eight encoder tensors, eight bias-output tensors and
four value tensors. Assert actual names/counts and unique parameter storage.
No duplicate registration of native modules, four-velocities or momenta as
trainable parameters. Frame width 32 is an additional source width, not a
reduction of any native State-EV rank.

### 8.3 Logical shapes and ownership

```text
Native hidden H:             [N,B,128]; stage view X: [B,N,128]
Raw/proxy/normalized p4:     [B,N,4], FP64 only for the new physical core
Participation c:            [B,2,N], FP64 after FP32 scoring
Composites C:               [B,2,4], FP64
beta, gamma:                [B,2,3], [B,2], FP64
Boosted e,k:                [B,2,N], [B,2,N,3], FP64
Compact frame token fields: [B,2,N,D_token], FP32 after core calculations
Per-frame global fields:    [B,2,D_global], FP32
Pair phi chunk:             [B,Q,N,18], one frame at a time, Q<=64
Stage pair bank G:          [B,N,N,32], FP32 (or channel-first view)
Bias delta:                 [B,8,N,N], then [B*8,N,N] native-mask layout
Frame pooled message:       [B,8,N,32], FP32
Frame head output:          [B,8,N,16], then [N,B,128]
Final public logits:        [B,10], native classification route
```

Use an immutable per-forward `FrameBundle` with named token/global fields,
active/proxy/fallback flags and source-stage identity. Do not rely on numeric
offsets known only to one function. Invalid inputs/pairs are finite and zeroed
before reductions. Physical frame labels are an exchangeable axis, not new
particle tokens. Standard inputs/outputs and class mapping remain unchanged.

The stage modules live once under `mod.reference_frames.after4` and `after6`.
Layer-specific output heads live once inside the corresponding inner particle
attention wrappers, e.g. `mod.blocks.4.attn.attention.frame_bias` and
`frame_output`. Non-owning references to stage tensors do not register modules
a second time. The exact inventory/schema is part of the frozen science hash.

## 9. Precision, gradients and physical interpretation

### 9.1 Precision policy

All production master parameters and optimizer state are FP32. Preserve native
FP16 autocast plus GradScaler for training and native FP32 evaluation, with
TF32 disabled. Scope both the outer autocast and native `mod.use_amp` flag as
in [`part_ev_screen/precision.py`](../part_ev_screen/precision.py); an outer
context alone can be overridden by the native forward.

The **entire particle scorer**, including its two linears, normalization,
context pools, tanh and sigmoid, executes in FP32 with autocast disabled.
Promote coefficients to FP64 before physical sums. Composite/observer/fallback/
boost arithmetic, S, energy/direction normalization, masses and compact derived
fields execute in explicit FP64. Autograd remains connected through dtype casts.

The frame encoder's two linears may use native training autocast; its
LayerNorm/GELU output and stored G are FP32. New bias projections/tanh and
frame-value pooling/output contractions execute in autocast-disabled FP32.
Only the final bias increment/message is cast to the original native dtype
at its insertion point. Native linears, pair encoders, normalization,
attention dropout and EV/State-EV precision behavior are unchanged.

Instrument actual dtypes. The eight named FP32 Linear exceptions are the four
scorer linears and four bias-output linears; the four stage-encoder linears
follow the training/evaluation native autocast policy. Direct tensor value
contractions and FP64 physical operations require separate observed records.
Do not reuse another candidate's single-exception audit or exempt all new
operations from checks. All native parameter/buffer dtypes remain as before.

CPU FP64 oracle clones may use double parameters; that is a test-only path,
not permission for mixed production master parameter types. No BF16 switch,
FP16 observer arithmetic, global default-dtype mutation or full-model `.half()`.

### 9.2 Numeric bounds and failure behavior

For h in Section 6, reject values outside [-1e-6,1+1e-6] before rounding to
[0,1]; the nonnegative mass numerator and Lorentz invariance imply that range
mathematically. Likewise z must be nonnegative and sum to one within 1e-10
in the FP64 core, before the FP32 feature cast. Retain observed worst errors.
These checks are scoped in benchmark/debug and summarized in production
without per-pair host synchronization.

Finite/dimensional validity is checked before denominators and sqrt. Keep safe
dummy inputs for inactive jets, then apply masks to corrections. Do not clamp
gamma to hide an invalid observer, take absolute values of negative invariant
norms, replace NaNs with zeros, detach a troublesome gradient, or widen a bound
automatically after failure. A nonfinite forward is fatal before backward;
normal AMP overflow is handled only by the existing scaler, with skip counts.

Physical-core derivatives flow through c, C, rho, fallback weights, beta/gamma,
boosts, energy/direction features and both downstream heads. Stage B also
backpropagates through its H6 input and Stage A's earlier feedback. Raw inputs
are not trainable data; native trimming/masks remain nondifferentiable. Core
tests can nevertheless check momentum derivatives on valid interior inputs.
Hard unsupported-input flags depend only on raw input validity, not learned
states. Projection/clip boundaries have their specified piecewise derivatives;
gradient checks avoid nondifferentiable raw-input boundaries and separately
test one-sided limits. No straight-through estimator is used.

### 9.3 Symmetry and detector-frame meaning

Scorers/pools/positive sums are permutation equivariant/invariant as appropriate.
Frame exchange leaves G and the classifier unchanged; swapping receiver/sender
need not leave a directed attention bias unchanged. Test permutations with
the retained set fixed in eval mode, not against a different native random
trimming/dropout realization. Floating reductions need numerical tolerance.

Even when no fallback is used, the **whole classifier is not Lorentz
equivariant**: H depends on lab-frame inputs, the weights are not invariant
scalars under an arbitrary external boost, and some declared context fields
explicitly depend on lab energy/gamma. Near-null fallback includes a fixed lab
time direction. Tracking/acceptance information also supplies preferred-frame
structure. Common spatial rotations of fixed-coefficient physical fixtures
preserve their core energy/opening-angle relations, but this is not a claim
of arbitrary full-model rotational or boost invariance.

For well-conditioned composites with fixed scalar weights, normalized rest
energy fractions, rest opening angles and mass/energy ratios can be checked
against Lorentz-scalar formulas. The lab-dependent context features need not
pass that external-boost invariance test. This distinction must survive in the
paper/report; physical feature engineering is not a symmetry theorem.

## 10. Repository integration and efficient execution

### 10.1 Existing contracts to inspect/preserve

- [`part_ev_state_compare/model.py`](model.py): full reference construction,
  eight layerwise bias heads and native State-EV branch resolution.
- [`part_ev_state_speed/model.py`](../part_ev_state_speed/model.py): graph-
  connected shared pair normalization, query chunks and explicit checkpoint
  arguments that remain valid after forward-cache cleanup.
- [`part_layerwise_screen/model.py`](../part_layerwise_screen/model.py):
  `LayerwiseAttention` **ignores the caller's mask in favor of its bound bias**.
  Adding a correction only to the top-level mask will not work.
- [`part_ev_message_study/model.py`](../part_ev_message_study/model.py): one
  native MHA call, post-dropout weights, EV/State messages and output projection.
- [`part_ev_state_bias/model.py`](../part_ev_state_bias/model.py): composing an
  inner attention wrapper to add a bounded bias before the single native call.
  Its particular state-bias model is not imported as the candidate backbone.
- [`part_ev_class_hypothesis/model.py`](../part_ev_class_hypothesis/model.py):
  source-pinned native-forward subclassing, isolated initialization and cleanup;
  no class-hypothesis decoder or special last-attention capture is needed.
- [`engine.py`](../part_ev_class_hypothesis/engine.py),
  [`restart.py`](../part_ev_class_hypothesis/restart.py),
  [`config.py`](../part_ev_class_hypothesis/config.py),
  [`metrics.py`](../part_ev_class_hypothesis/metrics.py): lifecycle precedents,
  not permission to inherit paired tasks, old counts or 50-weight retention.

The native Weaver source is installed/pinned by
[`reference_metadata`](../part_ev_fullscale/model.py), not a guessed local
ParticleTransformer path. Audit actual installed arithmetic before adding a
thin forward subclass. Never approximate the native block or make an unknown
source fingerprint pass by dropping the check.

### 10.2 New owned package and integration points

Future implementation creates `part_ev_reference_frames/` with config,
geometry, features, model, precision, observations, verification, benchmark,
runtime, restart, evidence, protocol, engine, submission and README modules;
owned run/submit scripts, sbatch wrappers and focused tests. No implementation
files are created by this document.

Use independent outputs `checkpoints/part_ev_reference_frames/<tag>/`, run ID
`ADAPTIVE_REFERENCE_FRAMES_STATE_EV_LAYERWISE`, seed directory `seed_101`.
Compose native modules without mutating old packages, campaigns or snapshots.
Keep the wrapper `.architecture` value expected by native EV/cache cleanup;
use a separate study label/config to identify this candidate.

A source-pinned ParticleTransformer subclass preserves native operation order,
trims once, computes the native pair bank as before, and executes all blocks.
After complete H4/H6, **outside** trimmer no_grad, build the corresponding
frame bundle and G. Bind G to the intended two **inner** MessageAttention
wrappers, so the already selected native layerwise bias receives Delta there.
Those wrappers preserve native module paths/parameters and implement Section 7.
All two class blocks, normalization and final classifier are unchanged.

### 10.3 Differentiable reuse and memory ownership

Prepare input-only proxy/base-observer quantities once per forward. Generate
new c/C/u at each stage. Reuse each stage's **one** G bank for its two blocks;
do not recompute frame coefficients from each layer's pre-attention normalized
query or replace Stage A's bank when Stage B is created.

Build G in query chunks Q=64. For each chunk, compute phi and its shared encoder
for one frame at a time, then average the two outputs; never retain a dense
[B,2,N,N,32] bank. Put the whole phi-construction-plus-encoder chunk inside
non-reentrant checkpointing so its large feature/MLP intermediates are
recomputed in backward. Pass compact graph-connected bundle tensors and masks
explicitly; do not read mutable model caches during recomputation. Preserve
autocast behavior and RNG (there is no new stochastic operation).
Bind each chunk's start/stop range as immutable explicit arguments/partials;
a Python loop closure must not replay every chunk with the final loop indices.

Concatenate output chunks into the FP32 G bank. Checkpoint bounded bias-output
chunks similarly if they retain avoidable large tanh/linear intermediates.
Do not checkpoint by rebuilding or rerunning the native trimmer/whole model.
No additional stage-level physical-core recomputation is needed initially.
The native State-EV checkpoint/chunk configuration stays unchanged.

Treat G/bundles as immutable per-forward tensors, not persistent buffers or
parameters. Clear wrapper references and native pair/state caches in `finally`
on success and exceptions. Backward has explicit saved tensor arguments;
clearing a Python cache must not detach its graph. Two forwards before a
backward may not overwrite each other's storage. No tensor with a live graph
is kept as a module's last-diagnostic value. Avoid in-place changes to masks,
G, composites, native hidden states or autograd-saved views.

All batching is on GPU, with fixed loops over two stages, two frames and query
chunks. No Python loops over jets/pairs, CPU kinematics worker pool, custom
compiler/extension, asynchronous host pipeline or persistent frame cache is
needed. Synchronize only at ordinary measurement/health boundaries, not on a
per-frame scalar `.item()` inside a chunk. Expose a pure unchunked tiny-batch
oracle to validate the optimized execution.

## 11. Correctness and gradient tests

### 11.1 Physical core and limiting cases

- Explicit input layout/proxy test: p4 order, unchanged native inputs, raw tiny
  spacelike lift, grossly noncausal inactive flag, negative/nonfinite input
  failure, all-zero momenta/energies, singleton and nonprefix masks.
- Known two-body/multibody systems: positive coefficient sums, complementary
  conservation, observer normalization `u dot u=1`, finite gamma<=1024,
  correct rest-frame energy, and the actual F observer boosted to zero spatial
  momentum. Do not demand that a fallback-blended observer brings C to rest.
- Zero velocity, identical/collinear massless particles, a massive particle
  at rest in the observer frame, extremely small constituent energy, nearly
  null composites/whole jets, and momenta crossing the azimuthal seam. No
  artificial coordinate-axis choice or acos singularity.
- Smoothstep endpoints/interior: compare one-sided limits and gradients;
  geometry remains continuous, with constant fallback behavior where specified.
  Include jets with rho just above/below each fixed threshold.
- FP64 Minkowski mass conservation under the explicit boost; compare to a
  separately written 4x4 boost-matrix oracle. A conservative high-boost squared-
  norm error bound is `128*eps64*max(1,gamma^2)*(q0^2+||qspace||^2)` plus
  1e-12 absolute, reported with the worst component/event. Ordinary core
  comparisons use rtol=1e-9, atol=1e-10.
- On tiny fixtures only, compare the dot-product opening-angle formula
  `(e_i*e_j - q_i dot q_j)/(||k_i||*||k_j||)` and appropriately softened
  denominators to the explicit boosted-vector calculation. Exclude/handle the
  declared self diagonal and availability factors consistently. No FP64 N^2
  production path is justified by this oracle.
- z sums, support, h and bounded feature ranges; zero/low-direction support
  does not turn into a fake informative angle. Check scaling momenta uniformly
  leaves dimensionless features unchanged away from the absolute inactive/
  proxy thresholds.

### 11.2 Symmetry, derivatives and integration

- Constituent permutations with aligned H/p4/mask, including duplicate momenta
  with different contextual states, preserve the result up to mapped indices.
  Frame exchange leaves G/outputs unchanged; directed pairs swap feature roles
  correctly instead of being incorrectly mirrored.
- Core FP64 gradcheck for scoring weights, composite construction, fallback,
  boosts and feature derivatives on valid interior cases; finite one-sided
  gradients at supported degeneracies. Check scorer gradients by independent
  finite differences, not merely that a graph exists.
- Verify gradients reach H4 and H6, including the H6 -> Stage A path, after
  active output weights. Countertests with detached frames must fail coverage.
  Exercise interior fallback gradients rather than testing only w=0/1.
- Dense tiny-loop and chunk/checkpoint implementations agree in values and
  all new/native gradients. Require all 28 new parameter tensors to have
  finite, nontrivial gradients on an active nondegenerate fixture after output
  activation, and all eight native State-EV branches/bias heads remain active.
  Include N=67 across the 64-query boundary, full N=128, variable retained
  lengths, batch-one eval and the incomplete final batch of a finite file.
- Zero-initialized outputs match the native model's logits, buffer updates,
  RNG use and native gradients. New CPU initialization does not alter native
  seeds or CUDA RNG. Inactive-jet corrections are exactly zero even after bias
  intercepts become nonzero; their native path remains unchanged.
- One native MHA call per block, one attention dropout realization, same A for
  native/EV/State/frame messages, no extra normalization and no doubled output
  bias. Use a spy/oracle with nonzero dropout and masks to test these facts.
- Two forwards before backward, exception cleanup, eval/no_grad operation,
  source tampering, missing stage bank, mismatched mask/shape, incorrect layer
  binding and stale cache must be tested. No cross-jet coupling is introduced
  by the new LayerNorm/scoring path; native BatchNorm is an explicit exception
  to whole-model sample independence during training.

For FP64 frame encoder math comparisons use rtol=1e-9, atol=1e-10 and gradient
rtol=1e-7, atol=1e-9. FP32 active dense/chunk comparisons use rtol=1e-5,
atol=1e-6 for values and rtol=1e-4, atol=1e-5 for gradients. AMP matched-path
comparisons use rtol=2e-3, atol=2e-3 and gradient rtol=1e-2, atol=1e-3.
Integration against native identity follows the repository's scoped native
identity policy; report any dtype-cast/zero-add bit difference rather than
blindly requiring or abandoning bitwise equality. A matched AMP execution
comparison is not a requirement that FP16 and FP32 trajectories be identical.

Freeze bounds before remote benchmarking. Exact integer/RNG/serialization
checks stay exact; numerical trajectory checks are separate. Failures require
diagnosis, not removing a check or increasing tolerances until it passes.

## 12. Computational and memory budgets

The parameter increase is modest but the new pathway is quadratic in particle
count. Do not infer its speed from parameter count. At B=512,N=128:

- Compact FP64 vectors, two-frame boosts and stage summaries are O(B*2*N),
  only a few MiB per stage plus their backward saves. There are no FP64 N^2
  pair contractions, sorting/clustering or per-jet host callbacks.
- A materialized FP32 [B,N,384] scorer input is 96 MiB per stage at this
  maximum size, before saved hidden/normalization/MLP activations. Its global
  context broadcasts are not free merely because there are only two scorers.
- One FP32 [B,N,N,32] G bank is **1 GiB**. Two stages can retain **2 GiB** of
  outputs before backward, plus gradients, concatenation copies, references
  held by attention/value operations and checkpoint recomputation temporaries.
  Do not call this a constant-memory addition or budget only its output bank.
- At Q=64, phi18 is about 288 MiB and one width-32 feature chunk is 512 MiB.
  Sequential frame processing avoids a persistent F=2 feature axis, but sums,
  encoder layers and backward can coexist transiently. Measure the actual
  autograd/allocator peak rather than adding only one nominal chunk.
- A FP32 eight-head bias bank is 256 MiB per layer, and native-dtype corrected
  masks can also be retained. Reuse storage only where autograd permits;
  do not mutate the native bias bank in place to save memory.
- Keep query chunk=64 and non-reentrant feature/bias-output checkpointing as
  declared. If real peak memory fails the gate, report it and propose a new
  execution revision; do not silently lower batch/particle limit or remove
  frame feedback. Native State-EV optimizations remain active.

Analytic forward MACs per full-128 jet for the specified new linears and pools:

| Operation | MACs |
| --- | ---: |
| Two particle scorers | 6,307,840 |
| Two stages x two frames of 18->32->32 pair encoding | 104,857,600 |
| Four bias-output projections | 16,777,216 |
| Four eight-head attention/G pools | 16,777,216 |
| Four frame-value output tensors | 2,097,152 |
| **Partial forward total** | **146,817,024** |

At two FLOPs per MAC this is about **150.34 GFLOPs per 512-jet forward batch
for these operations alone**. This excludes native compute, boost/scalar
arithmetic, pair-direction dot products, activation/norm/tanh/reductions,
memory movement and backward. Feature checkpointing adds forward recomputation
during backward, and trainable linears require input/weight gradients. State
actual forward/backward timing, supported profiler FLOPs and excluded
operations separately; this is not a measured total-FLOP ratio versus ParT.

Admission requires peak allocated **and reserved** GPU memory <=90% of the
observed device capacity under real training, full-128 stress and backward.
Require process-tree host RSS <=80% of the 128 GiB request, no OOM events and
no unbounded allocation growth across iterations. The global batch remains
512. Benchmark the one GH200 actually allocated; do not use nominal device
marketing memory or two-A100 timing to authorize one-GH200 production.

Measure stage construction, FP64 observer/boost cost, pair encoder forward/
recompute, G reuse, bias construction, native MHA, new value pooling and full
backward. Compare representative trimmed multiplicities with forced 128.
Repeated transforms or CPU synchronization can dominate despite low FP64
arithmetic volume. Report batch-one latency separately from throughput.

## 13. Full training, restart and bounded retention

### 13.1 Locked full JetClass/Ranger exposure

Train fresh on the official 100M training pool with unchanged manifests,
Weaver 0.4.17 preprocessing, native wrap padding/constant mask, N<=128,
fetch_step=0.01, two reader workers and continuous streams. One GPU has
local/global batch 512 and native BatchNorm. Use a separate continuous
validation stream; do not reset either iterator at each reporting interval.

Use the `ranger_full_v1` optimization/exposure contract in
[`part_ev_fullscale/protocol.py`](../part_ev_fullscale/protocol.py), with
explicit layerwise and single-GPU resource metadata:

```text
Weaver RAdam + Lookahead; betas=(0.95,0.999), eps=1e-5, weight_decay=0
Lookahead k=6, alpha=0.5; no clipping, early stopping or auxiliary loss
1,000,000 attempted updates; global batch 512
50 validations, after each 20,000 attempts, 1,280,000 events per check
For zero-based attempted step j:
  e=floor(j/20000)
  lr=1e-3 * (0.01^(1/15))^(number of m in {35,...,49} with e>=m)
```

Attempted count advances when GradScaler skips an optimizer update; successful
optimizer/Lookahead steps retain their native counting. Do not extend exposure
to replace skipped attempts. This is 512M attempted input jets from a 100M
pool, not 50 full dataset epochs. No contrastive pretraining, frame balancing
loss, teachers, frame-specific LR or different seed search is part of the run.

Fresh production is independent of all benchmark/probe weights. Follow the
pinned reference's model/loaders/iterator seed ordering, with private loader
generators and production model RNG reset to 101 after iterator setup where
the reference requires it. New CPU-fork initialization must not perturb that
ordering. No per-jet inference state carries between batches.

### 13.2 Complete restart payload

Checkpoint model parameters/buffers, RAdam moments/steps, Lookahead slow weights
and counter, all optimizer groups, AMP scaler, attempted/successful/skipped
counts, LR position, Python/NumPy/Torch CPU/CUDA RNG states in their native
formats, loader private generator/continuous training and validation cursor
state, native trimming counters/state, all relevant module train/eval flags,
selection/validation transaction state and scientific/source/runtime hashes.

Observe this GPU/runtime's CUDA RNG tensor length; never copy an A100 byte
length assumption. Shape/dtype/key/discrete metadata checks are exact. Restore
optimizer state and slow weights to the intended device; restoring only
`state_dict` model weights is not continuation of Ranger training.

Frame bundles, G banks, bound wrapper references, last-batch physical views,
gradient graphs and diagnostic examples are **not** serialized. Save only at
a safe completed-update boundary with no outstanding backward. Clear/drain
ephemeral forward references; the next resumed batch reconstructs its own
frames from exactly replayed input and restored weights.

Recreate continuous raw iterators and replay consumed batches **without model
forward or optimizer work**. Restore saved model RNG/trimming state after
iterator construction/replay, so replay cannot alter the next native dropout
or trim. Verify the next input fingerprints, not only cursor integers. Replay
consumes allocation time and is reported separately; no persistent token/tree/
frame dataset cache is used to avoid it.

### 13.3 Atomic writes and interrupted validation

Save latest complete state every 1,000 attempts, before and after validation,
at initialization/final completion and at a safe Slurm warning boundary.
Use checksum-verified same-filesystem temporary -> atomic rename with flush/
fsync as supported; retain two complete restart generations plus at most one
temporary. An unfinished file is never promoted because it has the newest mtime.

Validation is a transaction: freeze its check number, candidate weight identity
and stream cursor; score the full expected 1.28M events; commit metrics and
selection together; then commit the post-validation restart. On interruption,
return to the authenticated pre-validation state and repeat that check without
double-advancing its stream or recording partial accuracy. Keep each check's
compact metrics, not an archive of 50 weight files.

Bound weight-only payloads to four concurrent possibilities: committed best,
its replacement/temporary, pending validation candidate and final weights.
Before retiring an old file, audit references from both retained restart
generations and committed selection records. Do not orphan a recoverable
checkpoint's selected-weight pointer. All retention paths must resolve inside
this owned campaign; no automatic foreign cleanup.

Request B:TERM@900. At a warning safely stop/checkpoint, leaving incomplete
status and a nonzero exit unless the **full** schedule and validation budget
are met. This is one long allocation, not an implicit segment chain. Genuine
failure, timeout or preemption blocks evaluation/reporting. Explicit reviewed
resume verifies old job termination, locks the same owned run, resumes latest
complete **training** state, and constructs valid downstream dependencies
without another live writer. No auto-resubmit loop or best-weights-only resume.

### 13.4 Required restart experiment

With active nonzero output heads and settled scaler, compare uninterrupted,
repeat, in-memory restored and disk-restored runs across at least seven
updates, a Lookahead synchronization and a diagnostic validation transaction.
A shortened diagnostic check interval is allowed only in an isolated probe,
never in the production recipe or its initial state. Include true continuous
training/validation stream replay; synthetic fixed-batch repetition alone
does not prove loader continuation.

Immediate model/optimizer/scaler/RNG serialization roundtrips require exact
values, keys, dtypes and discrete metadata. Later floating trajectories use
fixed bounds separately: each tensor element must satisfy both absolute error
<=1e-4 and error<=1e-5+1e-4*abs(reference); loss must satisfy both <=2e-4 and
<=1e-4+1e-5*abs(reference). Require exact attempted/skip/LR/Lookahead schedule,
raw input sequence, RNG restoration and discrete flags. Report first drift,
worst tensor and repeat-versus-resume errors. Same restored weights do not
imply bit-identical future CUDA trajectories, and numerical closeness does not
excuse missing optimizer/cursor state.

## 14. Independent Tigris preparation, benchmark and automatic production

### 14.1 Resources and immutable authority

Primary resources: aarch64, partition `tigris`, one node/task,
`gres/gpu:gh200:1`, CPU 12 / host memory 128 GiB, Torch threads=4,
OPENBLAS_NUM_THREADS=1 and constrained MKL/OMP threads consistent with the
Torch cap. Reader workers use Torch threads=1. No DDP, SyncBatchNorm,
multi-GPU scaler state, extra tree threads or per-jet processes.

The intended interpreter is
`/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python`, account
`reu-aisocial`, subject to live identity/authorization checks. Verify actual
machine, device memory, Torch/CUDA/Weaver/native source and package versions.
Do not install, update or delete an environment inside the pipeline.

Freeze scientific config, constants/feature order, all tolerances, recipe,
resource intent, input train/validation manifests, source inventory and output
root into a content-hashed launch/spec. Snapshot relevant committed source
and transitive imports, excluding unrelated dirty files, datasets, checkpoints,
caches, bytecode, environment directories and escaping symlinks. Dirty relevant
source blocks snapshot creation; preserve unrelated user work.

Workers use only frozen source, explicit interpreter/PYTHONPATH,
PYTHONNOUSERSITE=1 and PYTHONDONTWRITEBYTECODE=1. Verify inventory before each
phase. Record installed distributions from canonical environment purelib/
platlib paths, not spurious vendored metadata. Sanitize stale inherited DDP/
RANK/MASTER and submission-only Slurm overrides without erasing valid worker
CUDA visibility. No future `git pull` changes a queued worker's science.

| Phase | Initial request | Purpose |
| --- | --- | --- |
| Prepare | 2h CPU, 8 CPUs / 64 GiB | Verify source/data boundaries, CPU tests and frozen spec |
| Benchmark | 5h30m, one GH200, 12 CPUs / 128 GiB | Correctness, restart, numerical health, memory and timing |
| Summary/admission | 15m CPU, 2 CPUs / 4 GiB | Recompute gates from authenticated raw evidence |
| Dispatch | 30m CPU, 2 CPUs / 4 GiB | Recheck authority/resources/storage and submit production |
| Train | Runtime-derived, one GH200 | Fresh full candidate |
| Evaluate | Runtime-derived, one GH200 | Accuracy-selected checkpoint, full 5M validation |
| Report | 1h CPU, 2 CPUs / 8 GiB | Metrics, provenance and resource accounting |

The benchmark internal deadline is 18,000 seconds, with 900 seconds for safe
shutdown/final evidence. Insufficient time produces incomplete/fail evidence,
not dropped tests. A longer diagnostic allocation needs explicit review.

### 14.2 Mandatory benchmark evidence

Prepare enumerates only authorized train/validation inputs; do not call an
all-split inventory helper that opens independent test files/headers. Primary
benchmark fixtures and sample manifests are frozen before reading results.
Collect all of:

1. Physical/feature/gradient/symmetry oracles, zero-output native identity,
   active full-model dense/chunk/checkpoint parity, one-MHA/dropout semantics,
   observed dtype inventory and cache lifetime/exception tests.
2. Disposable native and candidate real-stream timings, run sequentially:
   20 warmup and **4,200 measured attempted updates** each, windows
   [1000,1000,1000,1000,200], full Ranger/AMP/backward and native trimming.
   This short native diagnostic is not an extra full control job.
3. Full-128 active candidate train stress, 10 warmup/40 measured attempts,
   including high-boost valid frames, transition/fallback, collinear/low-energy
   cases and mixed batches. Then FP32 full-128 validation stress. Record peak
   allocated/reserved memory, process-tree RSS and allocation-growth behavior.
4. End-to-end FP32 validation on 128,000 authorized validation events at
   batch 512, including frame creation, pair encoding, native network,
   transfers and training-check metrics. No cached frame features.
5. FP32 fixed-128 inference at batch 256, warmup 10 / measure 20; end-to-end
   batch-one latency warmup 10 / measure 100. Report full preprocessing/frame
   costs as well as any device-only breakdown; do not substitute synthetic
   timing for the real-stream production projection.
6. Real full-state and weight-only atomic write timings/bytes, actual reload,
   complete restart probe and true stream replay from Section 13.4.
7. A real finite 100k-event validation-file evaluation with workers=0,
   authenticated per-file prediction/sidecar writing and reload. Measure the
   final 5M metrics reducer on a bounded synthetic fixture for CPU time/RSS,
   not on the independent test pool.
8. Stage/frame health: coefficient/energy support, causal proxy lifts,
   unsupported rates, fallback weights, gamma/rho extrema, feature ranges,
   frame separation, output/gradient magnitudes and native branch coverage.
   Profile scorer/core/encoder forward/recompute/bias/value costs and end-to-
   end training. Report every unsupported profiler operation explicitly.

Cap profiler traces, diagnostic examples and logs by byte/event limits. Do
not persist every frame, every G bank, per-jet hidden state or dataset-scale
memory trace. Production has compact aggregate health observations, not a
continually running profiler.

### 14.3 Admission is evidence-based, not an exit-code check

Require all mandatory evidence complete, authenticated and consistent with
the frozen science/runtime/source and input manifests. Recompute the summary
from raw records; a saved `passed=true` is not authority by itself. Check:

- All physical, gradient, identity, masking, MHA/dropout, precision, restart and
  cache tests pass with their frozen policies; actual counts are 2,397,640.
- Finite forward/physical quantities/loss/gradients, no silent velocity repair
  or clipping outside declared roundoff allowances. Require attempted AMP skips
  <=5% over measured training, with no settled restart-probe skips. Report
  initial scaler adjustment instead of deleting its time/counts.
- GPU/host memory gates in Section 12 and stable repeated allocations. Timed
  windows have valid duration and exactly their declared attempted/global-batch
  accounting, not just successful optimizer steps.
- Unsupported_noncausal jets are <=0.1% separately in sampled real training
  and validation. Exceeding that predeclared threshold requires a data/physics
  review and new spec, not silently training a substantially disabled branch.
  Singleton/zero-energy/narrow-jet fallback rates are reported separately.
- Correct gradients and independent physical views are demonstrated on
  nondegenerate fixtures. Real learned frame separation/occupancy is monitored,
  **not** used to demand favorable short-run classification or tune penalties.
- Measured write/evaluation/metrics costs, numerical trajectory and real-stream
  restart evidence are present, not inferred from a successful serialization.
- Runtime recommendations fit reviewed and live limits and owned remaining
  storage passes. Successful numerical tests with infeasible runtime do not
  authorize production.

No short-run accuracy threshold, rejection improvement requirement or validation
architecture search is part of admission. It establishes feasibility, not
scientific efficacy.

Production continues those health observations. Enforce the unsupported-input
ceiling at check boundaries on cumulative train/validation counts, not on a
single 512-jet batch; if it is violated, save a safe incomplete state and stop
for review. Normal physical fallback/collapse diagnostics are not transformed
into an undeclared accuracy-based early-stopping rule.

### 14.4 Runtime-derived walltimes

Let s be the **slowest** candidate real-training window's seconds per attempt;
V the measured complete 128k training-check seconds, W the worst full-state
write seconds, B_w the worst weight-only write seconds and C cold startup/
model/loader initialization seconds. Project:

```text
T_train = 1_000_000*s + 500*V + 1_102*W + 51*B_w + C
train_hours = ceil(1.30*T_train/3600)
```

The write allowance covers periodic, pre/post-validation and initial/final/
safe-stop writes even where some can coalesce. Print compute, validation,
write, startup and margin contributions separately. Frame construction and
checkpoint recomputation already inside s must not be omitted or counted twice.
Queue time, stalls and future replay are excluded and disclosed explicitly.

Project final evaluation from the slower compatible scaled estimate of real
128k validation and the real finite-file path, adding only load/checksum,
prediction I/O and global metric-reduction work not already included. Scale
to exactly 5M, apply 30% margin and round up. Do not count a global metric pass
twice or hide it outside the evaluator's request.

Proposed review ceilings: **480h training, 24h evaluation**. They are not
predicted runtimes or default requests. Fetch current partition/QoS/account,
resource and reservation limits at submission and dispatch. The measured
recommendation must fit both live limits and reviewed ceilings. Never clamp
an over-limit estimate, shorten exposure, silently remove a stage, switch
hardware or insert a segment chain to obtain admission. Report infeasibility
and request a separate decision instead.

### 14.5 Automatic, owned and idempotent production submission

A future reviewed `pipeline` command authorizes exactly this benchmark-gated
candidate chain. Queue prepare -> benchmark afterok; summary runs afterany to
explain missing/failure evidence, but returns nonzero on incomplete/failed
admission. Dispatch runs afterok on a genuinely admitted summary, independently
rechecks raw evidence, source/runtime, live resource limits and free space,
then submits **one** fresh candidate train -> afterok evaluate -> afterok report.

No default full control, other new-direction training, SPORC job, cancellation
of an old duplicate or environment operation is authorized. The evaluator
additionally checks a complete 1M-attempt/50-check marker and authenticated
selected weights; a zero Slurm exit from an incomplete trainer is insufficient.

Use canonical owned paths, per-output locks, immutable intents and durable
submission journals. Write intent before sbatch, parse a strict acknowledged
ID, and record it immediately. If acknowledgement is ambiguous, reconcile by
unique output/job token before retrying rather than submitting another writer.
Duplicate dispatch is idempotent/read-only or fails clearly. Record any partial
chain with exact known IDs; do not roll back by cancelling unrelated campaigns.

Plan/review/status modes are read-only. Status reads metadata/logs, not
checkpoint/data payloads, and reports last observed step, committed checks,
staleness and percentage `(step-last_check_boundary)/20000` toward the next
check. At the boundary label validation pending/running; that percentage is
not live progress through validation. ETA caveats include queue/replay/stalls.

## 15. Bounded persistent storage

No dataset copy, persistent boosted features, frame assignments, pair banks,
batch activations or per-check prediction dump. Only native/new parameters and
complete training state persist; dynamic frames are reconstructed per forward.
Use the bounded retention in Section 13 rather than the old paired engine's
50 selected-weight files.

For P=2,397,640, initially budget:

```text
4 * (8*P + 1 MiB)                # bounded selected/pending/final/temporary weights
3 * (24*P + 16 MiB)              # two complete restart generations + temporary
5_000_000 * 48 bytes             # ten FP32 logits and one int64 label
+ 256 MiB                       # bounded logs/diagnostic traces
+ 64 MiB                        # metrics, sidecars, cursors and manifests
+ 2 GiB                         # disposable benchmark/restart allowance
+ 256 MiB                       # owned frozen source allowance
+ 4 GiB                         # shared free-space reserve
```

Total: approximately **7.07 GiB**, including the reserve. Actual checkpoint,
buffers, optimizer serialization and temporary sizes must be measured; if they
exceed the allowance, revise the recorded budget upward before admission.
Do not assume 24P from first principles is a verified file-size guarantee.

Check free bytes and remaining **owned** obligations at submit, dispatch,
resume and phase transitions. Subtract only authenticated already committed
owned bytes. Warn about concurrent writers; do not surprise the user by
adding speculative reservations from every historical campaign to this gate.
Malformed foreign records do not authorize cleanup or broaden this chain.

Warn at 4 GiB free and fail safely before a write that cannot preserve a complete
restart/atomic transition. The pipeline never deletes environments, data,
caches, other campaigns or both restart generations. Retire only canonical
owned artifacts whose references are audited and record that decision. Disk
full, partial predictions or a failed hash is incomplete/failure, not success.

## 16. Selection, full validation and scientific controls

### 16.1 Selection and evaluation boundary

Select by highest training-time validation accuracy, retaining the first
checkpoint on an exact tie. All 50 check records retain step, population,
weight/source/campaign identities, loss, accuracy/AUC and health summaries.
Do not select different checkpoints for accuracy and each class's rejection,
or tune frame constants using independent test results.

Final evaluation uses the selected checkpoint on the official **5M balanced
validation pool**, fifty 100k-event files, strict finite-file readers with
workers=0, FP32 network evaluation and the **same physical core/fallback** as
training. Exactly one prediction per expected event. Store per-file ten FP32
logits plus int64 labels, with atomic checksum sidecars identifying input
file/event count, selected weight, source/science/runtime and campaign. Resume
only authenticated completed chunks. Use bounded CPU metric reduction and
avoid a second persistent merged prediction copy.

Match [`part_ev_fullscale/metrics.py`](../part_ev_fullscale/metrics.py): class
order QCD,Hbb,Hcc,Hgg,H4q,Hqql,Zqq,Wqq,Tbqq,Tbl; FP64 softmax for macro OVO
AUC, with OVR separately identified. Signal-vs-QCD score is
`logit_signal-logit_QCD`. Rejection targets are 0.30/0.50 for ordinary hadronic
classes, 0.99 for Hqql and 0.995 for Tbl. Any additional all-class R50 is a
predeclared supplement, not a silent replacement of native targets.

For target signal efficiency e and n signal events, threshold the sorted scores
at `signal[-ceil(e*n)]`, accepting >= threshold including ties. Use complete
pairwise signal/QCD supports and compute population metrics, not means over
ROOT files. Report accuracy/loss, confusion/per-class efficiency, macro AUC,
rejections, achieved efficiency and passing/total counts at the **same** selected
checkpoint. A rejection percentage change is relative to rejection, not a
change in accuracy percentage points.

Report finite-sample uncertainties, including rare QCD-survivor limitations;
zero observed background is not an unqualified infinite rejection. Binomial
count intervals condition on the fitted threshold and do not include its
uncertainty. Where comparison predictions are available, use a frozen-seed,
bounded paired/stratified event bootstrap that refits thresholds per resample,
and distinguish this uncertainty from independent-training-seed variation.

Full validation overlaps selection and is **not independent test performance**.
The 20M independent test pool remains sealed until a later explicitly approved
final evaluation with frozen methods/selection. Preparation/benchmark/admission
must not list/open those data or headers. Native historical hardware/BN
differences remain visible in every comparison.

### 16.2 Optional additional trainings, never implicit jobs

Default auto-production is one candidate only. Short native diagnostic models
do not authorize a full control. Priority optional experiments, each separately
approved with its own science hash/outputs/budget, are:

1. **Execution-matched native LW State-EV**, same GH200 schedule/seed/precision,
   if no compatible completed control can be reused. Then repeat matched seeds
   before drawing a research conclusion from one best checkpoint.
2. **No-boost soft-partition control:** keep state-dependent coefficients and
   support information, but set both actual observers to the lab observer and
   derive energies/angles there. Set observer-status/gamma/log-S fields to
   match that actual path. This tests whether adaptive partition/context alone
   explains the gain. Report any constant input channels and reduced effective
   active capacity; do not disguise unused columns as matched parameters.
3. **Static whole-jet view:** remove state scorers and use a fixed whole-jet
   observer with the same causal/fallback policy and appropriate encoder.
   This tests state adaptiveness versus useful rest-frame engineering alone.
   Geometry-only scoring is another later variant, not an extra default run.
4. **Bias-only / value-only:** remove the unused output modules from an owned
   ablation builder and report its true count, rather than declaring zeroed
   unused tensors an equal-capacity trainable control. This separates routing
   benefits from new value evidence.
5. **No refresh:** use the after4 pair for all four late blocks, with a defined
   shared encoder/bank and no unused after6 modules. Compare the second update's
   utility/cost; fewer parameters/compute are part of that result. Independently
   selected noncomplementary frames or a different positive floor are later
   scientific revisions, not benchmark autotuning.
6. **Capacity control:** widen only native LW State-EV particle FFNs from 512
   to 546, retaining width-128 attention/State-EV and class FFNs at 512.
   Under the pinned affine FFN normalization each added unit contributes 259
   parameters per particle block, so this gives 2,397,910 parameters, **270
   above** this candidate. Confirm the actual builder count. It is close in
   capacity, not automatically matched in compute or exposure. A compute-
   matched control requires a separate measured design/budget.

Read-only interventions on a trained validation checkpoint (zero frame outputs,
lab observers, exchanged frames, removal of support features) are useful
diagnostics, not causal substitutes for retraining the controls. Exchange
invariance and zero-output identity are correctness requirements, not efficacy
experiments. Any combination with the other new directions waits for separate
evidence and authorization.

### 16.3 Collapse and interpretation diagnostics

At checks/benchmark boundaries collect compact, detached statistics:

- Coefficient entropy/range, frame energy fractions, support and energy-weighted
  effective support; separation of assignment functions versus separation of
  actual physical velocities, stratified by multiplicity/mass/energy.
- Relative observer rapidity or `u1 dot u2-1`, computed only for logging in
  FP64 with numerical-rounding handling; no acosh gradient enters training.
- Causal repair/unsupported rates, w_J/w_r, transition/fallback fractions,
  gamma and feature extrema, gradient norms of scorers/encoders/outputs and
  native branches, bias RMS/saturation and frame/native value-message RMS.
- Optional eval-only attention-change diagnostics at fixed query/key/state,
  clearly separated from full-network interventions and runtime timings.

Similar frames can be appropriate for one-prong/collinear input. Uniform weights
are not automatically pathological, and distinct weights do not guarantee
distinct rest frames. Conversely, permanently identical views on rich jets,
zero useful scorer gradients or dependence only on support channels weakens
the frame-reasoning explanation. Do not add a diversity penalty, orthogonality
constraint, fixed prong assignment, hard frame reseeding or entropy objective
mid-run. Such changes may hurt valid single-mode jets and require new specs.

A useful research result needs reproducible held-out improvement, class-wise
rejection with uncertainty, matched controls, an informative mechanism and a
cost worth paying. It does not follow from a respected physics ingredient or
a favorable validation maximum. A null result, expensive execution or generic
capacity explanation must be reported honestly.

## 17. Implementation order and queue-readiness acceptance

Future implementation should proceed in this order:

1. Lock config/feature order/counts and source contracts. Write independent
   FP64 physical, boost-matrix and direct pair-feature references first.
2. Implement causal proxy, state scoring/complements, safe observers, compact
   features and gradient/symmetry tests. No training launch is needed to debug
   four-vector arithmetic.
3. Implement frame encoder and a dense tiny-batch reference, then query-chunk/
   checkpoint execution and explicit immutable FrameBundle ownership.
4. Integrate the inner attention bias/value outputs and source-pinned native
   stage ordering. Prove initial identity, active gradients, one native
   dropout sample and unchanged eight-branch State-EV behavior.
5. Implement candidate-only engine adapters, complete restart/validation
   transactions, bounded retention, finite-file evaluation and precision/
   health evidence. Do not reuse paired hard-coded task lists unchanged.
6. Implement independent snapshots/plan/review/pipeline/dispatch/status/resume,
   owned locks/journals and negative tests for incomplete evidence, malformed
   jobs, changed source, limits, disk full and duplicate dispatch.
7. CPU/static tests precede a separately authorized GH200 benchmark. Only its
   complete evidence can authorize automatic full production under the
   reviewed pipeline intent. No independent test access is required.

Deployment is the **whole** native-plus-frames model, with its config,
selected weights, class map, physical/proxy/fallback constants, source/runtime
manifest and standard four-input signature. Rebuilding that bundle must
reproduce the FP32 evaluation path, not a head-only or cached-frame substitute.
ONNX/TensorRT/FP16 deployment is not assumed or authorized by these timings.

Queue-ready acceptance requires the following to be demonstrated by the future
code/tests, not merely asserted in a README:

- Full noncompact all-eight reference retained; two stages/two complementary
  frames, exact 18-channel features, both feedback paths and count 2,397,640.
- Valid timelike observers, explicit meaningful fallback, complete connected
  gradients, physical/permutation/frame-exchange tests and no boosted tracking.
- Source-pinned one-MHA integration, observed scoped dtypes, active native/new
  gradient coverage, safe immutable reuse and bounded measured memory.
- Complete Ranger/RNG/cursor restart and separate exact/numerical checks;
  interrupted validation and selected-weight references remain recoverable.
- Evidence-based measured walltime/memory/storage admission, no silent model/
  schedule simplification and no successful-but-incomplete phase unlocking jobs.
- Candidate-only automatic dispatch, owned idempotent submission, frozen source
  and no modifications to other campaigns, environments, queues or test data.

**This MD specifies the implementation target. It does not implement it,
claim empirical gains or submit any benchmark/production jobs.**
