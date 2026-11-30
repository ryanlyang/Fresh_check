# Globally coordinated attention on full layerwise State-EV

Recorded: 2026-11-29. Implemented 2026-11-30 in
[`part_ev_transport`](../part_ev_transport/README.md), including the independent
one-GH200 benchmark and reviewed automatic-production pipeline. Local CPU
validation is not actual GH200 admission or an accuracy claim. No jobs are
submitted or authorized by this MD.
This develops Candidate C in the [five-direction overview](FIVE_NEXT_STATE_EV_DIRECTIONS.md).

**Tigris only, one GH200 per GPU job.** The later implementation should include
benchmarks, explicitly reviewed automatic production dispatch after admission,
full training, evaluation, reporting and recovery. No new SPORC/DDP variant,
cross-cluster race or three-day segmentation is requested. Existing jobs,
environments, data and frozen campaigns remain untouched.

The scientific goal is improved final accuracy and signal-versus-QCD rejection
over full noncompact all-eight LW State-EV. This is a performance-focused first
design, not a claim of an optimal transport configuration or a promised gain.

## 1. Scientific question and research context

Ordinary self-attention decides each receiver's distribution independently
given its score row. All receivers may select the same sender. This can be
correct: a displaced track, lepton or other informative constituent can matter
to many particles. We should not suppress such hubs simply because they are hubs.

The hypothesis is that some heads benefit from **coordinating how much incoming
attention each sender receives**, so complementary evidence is easier to use.
Introduce a row-normalized, column-relaxed transport alternative, with learned
nonuniform sender budgets and a learned mixture with ordinary attention.

Coordination happens separately inside each jet and each attention head. It
does not coordinate jets in a batch, impose a particle ordering, find hard
assignments, or make the whole model globally permutation-dependent.

[Sinkformers](https://arxiv.org/abs/2110.11773) motivates attention with coupled
row/column normalization, including classification experiments. Its doubly
stochastic design does not establish that equal incoming importance is suitable
for particles, or that our current attention is pathologically concentrated.

[Scaling Algorithms for Unbalanced Transport Problems](https://arxiv.org/abs/1607.05816)
provides a foundation for entropic scaling with relaxed marginals. Here only
the column marginal is penalized; the row marginal remains fixed. Our learned
budgets, native mixture and State-EV integration are proposed adaptations,
not demonstrated jet-tagging consequences of either paper.

Risks are real: useful hubs may be weakened, the learned budget may just
reproduce the original attention, gates may close, or normalization cost may
outweigh a small gain. Better coverage is not automatically better classification.

## 2. Reference, isolated change and locked first design

Use [`build_model('state_layerwise', ...)`](model.py) as the base: eight
width-128 particle blocks with eight native heads, standard physical relations,
ordinary EV, width-32 State-EV in **all eight** blocks, shared width-64 pair
stem, independent layerwise bias heads, and the original two class-attention
blocks, final norm and ten-way classifier.

Base parameters: **2,327,462**. Historical 86.3151% was training-time validation
from two A100s/SyncBN, not a matched one-GH200 control or independent test result.
Keep the original data/trimmer/dropout/residual/head scales and State-EV math.

Only the weighting rule in particle blocks **5, 6, 7, 8**, zero-based 4..7,
changes initially. All eight State-EV branches remain present and trainable.
This is **not last-four State-EV**, nor a compact/rank-reduced model.

| Decision | Locked first version |
| --- | --- |
| Transport domain | Valid directed particle pairs, diagonal retained |
| Hard marginal | Unit mass from each valid receiver |
| Soft marginal | Learned positive sender budgets summing to valid receiver count |
| Entropy coefficient epsilon | `1.0`, on native scaled content-plus-physics scores |
| Column KL coefficient tau | `1.0`, finite; no hard column equality |
| Scaling exponent | `tau/(tau+epsilon)=0.5` |
| Solver | Five log-domain column updates, each with row scaling, followed by final row normalization |
| Differentiation | All five steps unrolled; no detached duals or implicit-optimum gradients |
| Budget input | Normalized pre-attention particle state plus masked mean jet context |
| Budget network | Independent per modified block: biased `256 -> 32`, GELU, bias-free `32 -> 8` |
| Budget floor | `eta=0.05` incoming-mass units for each valid sender |
| Mixture | Learned per-block/per-head sigmoid gate, initialized to transport fraction `0.10` |
| Dropout | One original attention-dropout call after mixing, shared by all value paths |
| Native/EV consistency | Native values, ordinary EV and State-EV all consume the same post-dropout matrix |
| Solver head chunk | Two heads; normalization still spans every valid receiver/sender |
| Added objectives / temperature | None; original CE only; no extra learnable score temperature |
| Classifier / first four particle blocks | Native, unchanged |
| Expected added / deployed parameters | **33,952 / 2,361,414** |

Do not combine the first arm with depth routing, class-hypothesis readout,
prototypes, decay assignments, selected relations, workspace, experts,
multiscale groups, masking, compaction, support aggregation or pair memory.

## 3. Indexing, score provenance and shapes

B is jets, N the common post-trim sequence length, H=8 heads, d=16 native
channels/head, and n_b the valid count in jet b. Receiver i is the first pair
axis; sender j is the second. The boolean valid mask V is `[B,N]` from the
same single native trimmer invocation as all particle/vector/pair tensors.

| Tensor | Shape |
| --- | --- |
| Native pre-attention query | `[N,B,128]` |
| Native projected Q/K/V | `[B*8,N,16]` |
| Pre-dropout native scores S | `[B,8,N,N]`, or its original `[B*8,N,N]` view |
| Native pre-dropout probabilities P0 | Same pair shape; actual native dtype |
| Budget input normalized state / mean | `[B,N,128]` / `[B,128]` |
| Budget logits / log budget | `[B,8,N]` |
| Row / column log scalings | `[B,head_chunk,N]` |
| Transport T and mixed probabilities | `[B,8,N,N]` logically; pure solver handles head chunks |
| Gate logits | `[8]` per modified block |
| Shared relation stem | Existing `[B,64,N,N]` |

Obtain scores from the **same single native packed Q/K/V projection** and
head layout used for the value contraction. In the deployment Torch's pinned
`need_weights=True` path, preserve multiplication of q by `sqrt(1/16)` before
the native `baddbmm`/`bmm`, the layerwise physical bias, and merged padding mask.

Do not reconstruct scores from post-dropout weights, take a logarithm of
rounded/zero probabilities, recompute Q/K with a new precision, or introduce
a separate physics-bias scale. S includes the native score rounding in AMP;
transport promotes those existing scores to FP32, not a second QK product.

Compute P0 with the **actual native softmax call/autocast context** before any
dropout. Observe and freeze its dtype on the deployed Torch; don't assume its
dtype from S or force an FP32/FP16 probability path without equivalence evidence.
FP64 component oracles retain FP64 where production math says FP32 below.

## 4. Learned nonuniform sender budgets

For each modified block, use its actual native pre-attention query, not a raw
particle feature, H8, pT alone, or the output of a different layer. Define:

```text
s_j = LN128(safe_query_j, affine=False, epsilon=1e-5)
mu = sum_valid_j s_j / n
z_j = W2 GELU(W1 concat(s_j, mu) + b1)       # eight head-specific logits
pi_hj = masked_softmax_over_valid_senders(z_hj)
c_hj = eta + (1-eta)*n*pi_hj                # valid j only; eta=0.05
```

Invalid senders have budget zero. For valid ones, c>=0.05 and sum_j c=n.
Thus uniform logits give c_j=1, not 1/n. A single sender can still have a
large budget; nothing forces uniformity or imposes a hard cap of one.

Use stable log budgets in the solver:

```text
log_pi = masked_log_softmax(z)
log_c = logaddexp(log(eta), log((1-eta)*n) + log_pi)
```

Assign finite unused placeholders to invalid log-budget slots and carry the
mask separately. Do not evaluate log(0) in branches later multiplied by zero.
Raw logits are not clipped/tanh-bounded. The positive floor and log-domain math
provide numerical safety without forbidding strong nonuniform preferences.

W1 has shape `[32,256]` and bias 32. W2 is `[8,32]` **without bias**: a shared
per-head scalar bias at every sender cancels under its sender softmax. Do not
remove any bias from the existing native attention. Each modified block has
its own budget network; weights are shared over its particles, not across jets.

The global context enters **before GELU**. A purely linear context term added
equally to every sender would cancel and would not implement the intended
conditioning. Gradients through mu and all valid particle states stay attached.
No new BN, labels, filename/process/sample identity, constituent index encoding
or teacher target is used. Both norms and context reduction are FP32; W1/GELU
follow training autocast, W2 is a named FP32 precision exception. Validation
and deployed inference use FP32 throughout.

## 5. Precise relaxed objective and interpretation

For one jet/head, restrict the following to its n valid receivers/senders:

```text
maximize_T  sum_ij T_ij*S_ij + epsilon*H(T) - tau*KL(m || c)
subject to T_ij >= 0, sum_j T_ij = 1

H(T) = -sum_ij T_ij*(log(T_ij)-1)
m_j = sum_i T_ij
KL(m || c) = sum_j [m_j*log(m_j/c_j) - m_j + c_j]
epsilon=1, tau=1
```

This objective motivates the finite computation below; five steps are not a
claim of the exact maximizer. The entropy reference is the counting measure,
not a c-weighted kernel. Do not put c into `exp(S)` as an extra prior and then
also penalize KL to c; that would define a different objective.

The total transported mass is n. Row equality preserves outgoing scale; column
KL encourages, but does not enforce, incoming preferences. A sender may exceed
c when content/physics scores justify it. Column equality, a greedy matching,
one-to-one assignment and uniform Sinkhorn are **not** this method.

At a converged solution its weights can be expressed as a row softmax with a
shared column correction proportional to `-tau*log(m/c)`. That correction
depends on all receiver rows. This explains the coordination and why an
independent row rescaling cannot reproduce it in general.

Adding a constant to a score row changes neither optimum nor the specified
finite algorithm. Adding an arbitrary sender/column offset generally **does**
change this column-relaxed problem. Do not import the balanced doubly-stochastic
method's full row-and-column shift invariance as an incorrect test or shortcut.

No entropy, KL, budget-matching or gate regularizer is added to training loss.
The classifier learns scores, budgets and gate through the original CE. The
internal transport objective is not an extra supervised/auxiliary objective.

## 6. Exact five-step log-domain algorithm

Write L=S/epsilon in FP32 and subtract each receiver row's valid-key maximum
for stability. Mask invalid sender slots to negative infinity. The source is
dense among valid particles, including self; arbitrary sparse/causal masks or
valid-pair negative infinities are unsupported in this first version.

On the valid submatrix, initialize v_j=0 and execute exactly five repetitions:

```text
for t in 1..5:
    u_i = -logsumexp_j(L_ij + v_j)
    d_j =  logsumexp_i(L_ij + u_i)
    v_j = 0.5 * (log_c_j - d_j)

log_T_ij = L_ij + v_j - logsumexp_k(L_ik + v_k)
T_ij = exp(log_T_ij)
```

The final row normalization is mandatory. Ending after a column update and
returning `exp(L+u+v)` with stale u would not give the specified unit rows.
There are five **column updates**, not five alternating individual operations.
Use the complete receiver/sender domain for every reduction. No adaptive
iterations, early stopping, annealing epsilon, warm-start dual state or
implicit-gradient substitution is permitted in the first production model.

Differentiate through all five iterations, final normalization, log budgets
and gate. Do not detach u/v, m, mu or c. The finite unrolled map is the trained
model; applying a converged-optimum derivative to it would be inconsistent.

### Padding-safe vectorized realization

The dense mathematical domain excludes padded rows/columns, but an implementation
must not create all-negative-infinity `logsumexp` rows/columns with NaN gradients:

1. Require n>=1 for each jet before entering attention. Replace the transport
   score view of padded receiver rows by zeros, then mask invalid sender columns
   to negative infinity. Valid rows keep their original scores. Every temporary
   row now has at least one finite key; center those rows as above.
2. Row updates may calculate finite placeholder u for padded receivers. During
   the **column** reduction, exclude padded receivers with negative infinity.
3. For invalid sender columns, replace the entire column-reduction input with
   finite zeros **before** logsumexp; after reduction use a finite zero placeholder.
   Valid columns retain all valid receiver terms. This avoids a backwards NaN
   from an all-infinite unused column. Mask its v update to zero as well.
4. Final row normalization uses finite placeholder rows, then marks padded
   transport receiver rows as zero for transport mass/objective diagnostics.
   No placeholder contributes to a valid row, valid column mass or gradient.

These are unused computational placeholders, not added particles, dummy events
or target mass. Test equivalence to gathering each valid submatrix independently.
Masking a NaN result after a reduction is not sufficient for finite backward.

Finite large scores and probability underflow are valid. Keep log reductions
stable and diagnostics' `0*log(0)=0` convention. Do not clamp scores, replace
NaNs or add epsilon to every probability. Nonfinite valid scores/features,
budgets, scalings or outputs fail before an optimizer commit.

### What finite iteration means

T has unit valid rows within FP32 tolerance, but its columns are neither exactly
c nor required to be. Record column KL, load ratios and, on small fixtures,
objective/KKT residuals against a high-iteration reference. Five-step oracle
agreement is mandatory; exact convergence after five steps is not claimed.
Increasing the iteration count changes this finite model and its backward;
it is a versioned validation experiment, not a hidden same-math fix.

Compute objective/residual diagnostics on valid submatrices or with safe terms:
never form `0*(-inf)` on padding. Obtain very small column masses in log space
from final log_T when needed; don't conceal underflow with a changed objective
or an arbitrary probability floor.

## 7. Native mixture, one dropout and three consistent value paths

Each modified block owns eight gate logits g. Let lambda_h=sigmoid(g_h).
Initialize g=log(0.10/0.90), so transport contributes ten percent in every head.
No jet/label-dependent gate, hard gate threshold or additional gate schedule.

```text
P_mix_valid = fp32(P0) + lambda*(T - fp32(P0))
P_mix_padded_receiver = fp32(P0_padded_receiver)
P_mix_native = P_mix.to(P0.dtype).contiguous()
W = original_attention_dropout(P_mix_native)   # exactly once
```

Keep padded receiver behavior native. Such rows never enter column competition,
but changing their ordinary attention unnecessarily would break full internal
native-parity tests. Invalid senders remain excluded. Do not row-renormalize
after mixing/casting or after dropout; both would change the specified route.

In exact arithmetic P_mix has unit valid rows. In AMP, native P0 and final
rounding may make row sums slightly different from one; quantify this rather
than claiming exact unit sums of rounded weights. Dropout intentionally destroys
row normalization on individual draws; report transport mass before dropout.

Use the same post-dropout W for **all** of:

```text
ordinary heads_i = sum_j W_hij * native_V_hj
EV heads_i       = existing_EV_projection(sum_j W_hij * pair_stem_ij)
State-EV heads_i = existing_state_module(W, pair_stem, native_query, valid)
```

Use native ordinary-head joining/out_proj, including its bias once. Preserve
the existing EV+State-EV joining and their extra `out_proj.weight` with **no
second bias**, and native valid-query masking of that extra path. Preserve
the addition order `ordinary + extra`, not an allegedly equivalent fused
projection that changes AMP accumulation/bias or head ordering. The rest of
the native Block, including c_attn layout, residuals, norms, FFN and dropout,
is not reimplemented.

Calling the old MessageAttention then correcting only ordinary EV, or leaving
native values/State-EV on old W, is a different model. So is calling native MHA
to get already-dropped weights and then drawing transport dropout separately.

Native dropout must receive the original contiguous `[B*H,N,N]` shape/dtype/order
and its original probability/training flag. Head-chunked solvers are combined
**before** this call; never invoke dropout separately for each chunk/head.

## 8. Near-native initialization, not exact identity

Build/seed the untouched backbone first, then create only new budget/gate
parameters in an isolated RNG stream derived from `(seed, relaxed-transport-v1)`.
Do not advance native dropout/trimming RNG by constructing the additions.

- Each budget W1: Xavier uniform, gain one; b1 zero.
- Each budget W2: Normal(0,0.02), nonzero; no bias.
- Gate logits: the fixed ten-percent initialization above.

The initial budget is near, but not identically, uniform. All trainable new
paths are open immediately through native value messages, even while native
State-EV output matrices themselves start at zero. Do not zero the budget
output and close the gate simultaneously.

**A finite sigmoid gate is not zero. Initial candidate predictions/gradients
are not claimed identical to the native control.** Native initialization and
forward RNG advancement are preserved, but the attention function changes.
The candidate still starts fresh, not from trained reference weights.

Tests need two clearly separated cases:

1. A test-only forced lambda=0/native-probability path validates the reassembled
   native QKV, masks, dropout, value/output arithmetic and old-parameter gradients.
2. Actual lambda=0.10 and controlled nonzero State-EV outputs validate the full
   transport/mixture/EV integration against an independent dense reference.

Do not expose the parity bypass as a production science flag or benchmark the
cheaper native path while reporting candidate speed. A separate zero-mixture
limit test should still execute the solver to prove numerical health is not
hidden by multiplication by zero.

Require 16 successful actual Ranger/GradScaler updates, at most 32 attempts
for initial calibration, crossing Lookahead boundaries. With nondegenerate
multi-particle fixtures all budget networks and all gate vectors must receive
finite gradients and exhibit finite nonzero parameter changes. Report gate
movement/route sensitivity, not a demanded tiny-batch accuracy/argmax increase.

## 9. Source-pinned attention integration and lifetime rules

Create an independent `part_ev_transport` package. Specialize only the four
existing MessageAttention instances at zero-based layers 4..7; retain their
original `reference` MHA, `edge_projection`, `state`, layerwise wrapper and
pair/cache bindings by reference. Add `transport.*` parameters under those
instances once; never register a second copy of native MHA or State-EV.

Reproduce the deployment Torch's pinned `need_weights=True` primitive path:
packed self-attention projection once, native q scaling/head reshape/mask
canonicalization, native scores and P0, new coordination, one dropout, native
value bmm and ordinary output projection. Then use the original EV/State-EV
contractions with W as specified above. Private Torch helpers are version/source
pinned and tested, not assumed stable across package updates.

Do not call native MHA once for ordinary output and again for scores: that
duplicates QKV/work and risks different dropout. Do not edit installed Weaver,
monkey-patch global functions or rewrite all particle/class Block forwards.
First four particle attentions and both class attentions stay native.

Support only the pinned dense self-attention configuration: query/key/value
are the same native input, `add_bias_kv=False`, no zero-attention token, no
causal/static/sparse keys or alternate feature-only modes. Clearly reject
unsupported shapes/masks/options instead of silently falling back to another
scientific model. Preserve returned attention shape/averaging API where used.

Use explicit graph-connected tensors in helpers/checkpoints. Do not store live
score/probability/dual/budget matrices as module `last_*` fields or buffers.
Keep scalar summaries detached and bounded. Clear original pair bindings and
State-EV cache on success and exception; backward must never read cleared mutable
fields. Two forwards before backward must be independent. No dual/history state
is carried between batches, jets, train/eval phases or checkpoints.

## 10. Memory-aware implementation and precision contract

### Pure solver head chunks

At B=512, H=8, N=128 one FP32 attention matrix is **256 MiB**, regardless of
the small parameter increase. Naively retaining ten row/column intermediate
matrices per block would be expensive. This must not be treated as a tiny-MLP
memory problem.

The initial implementation solves independent **two-head chunks**. One full
FP32 pair matrix for such a chunk is 64 MiB. Each chunk still normalizes over
all N receivers/senders. Never normalize receiver tiles independently: that
would remove global column coordination. Arbitrary receiver streaming needs
correct global logsumexp merges and is not the first implementation.

Checkpoint each pure head-chunk solver/mixer with non-reentrant checkpointing,
explicit S/P0/log-c/gate/mask tensor inputs and `preserve_rng_state=False`.
Also checkpoint the small pure budget network per modified block. These
functions contain no dropout, RNG, BN, mutable caches or diagnostic updates.
Keep native State-EV chunk checkpointing unchanged.

Combine native-dtype chunk results before the **one non-checkpointed attention
dropout call**. Do not replay that random operation inside a preserve-RNG-false
checkpoint. Do not change native State-EV receiver chunk 64 or replay the
pair stem/BN to obtain solver inputs in backward.

This bounds new solver intermediates, not total memory: S/P0, mixed/dropped
weights, views/copies, budget inputs, native autograd and relation tensors stay
relevant. Source score/probability tensors passed to checkpoints must remain
graph-connected without full clones. Measure actual allocated/reserved/host
peaks and backward recomputation cost; head chunking is not a fit guarantee.

### Locked precision

FP32 master parameters; original native FP16 training/GradScaler and FP32
evaluation/inference. Preserve actual native QKV, score, P0, dropout, value and
EV operator dtypes. New budget LN/context, W2/log budgets, log-domain iterations,
gate sigmoid and mixture math are FP32; budget W1/GELU use training autocast.
Cast mixed probabilities back to **observed native P0 dtype** before dropout.
Component FP64 tests preserve FP64 throughout.

Disable autocast explicitly around sensitive math; `.float()` alone does not
specify GEMM/reduction precision inside autocast. Audit the four budget W2
FP32 exceptions by name, not by disabling general native/candidate precision
checks. Keep TF32 and cuDNN benchmarking disabled for both arms. No hidden
compile/FlashAttention substitution or new all-FP32 native attention path.
The trainer must activate the model's native AMP context deliberately and
disable it for evaluation; an outer autocast alone can be overridden by a
nested native `use_amp=False`. Admit observed math, not a launcher flag.

The added work is repeated O(B*H*N*N) reductions in four blocks, plus a small
budget network. Five iterations and checkpoint recomputation have genuine
cost; parameter overhead cannot predict walltime. No speed percentage is
promised before real GH200 measurements.

## 11. Parameters and deployed classifier

| New component | Count |
| --- | ---: |
| Budget W1/b1 per modified block, `256*32+32` | 8,224 |
| Budget bias-free W2 per block, `32*8` | 256 |
| Eight gate logits per block | 8 |
| Four complete new block additions | **33,952** |
| **Full deployed model** | **2,361,414** |

Non-affine LN, eta, epsilon/tau, masks and iterations add no parameters. The
three per-block rows compose the four-block total; do not add them again.
Overhead is approximately **1.46%** over full LW State-EV, not a compute estimate.
These are analytic expectations until exact names/shapes/counts and unique
native/new ownership are asserted by the implementation.

All new parameters are trained and deployed; no teacher/predictor is discarded.
Export the **whole transport candidate** with architecture/science/iteration
metadata. Dropping budgets/gates and loading native-only weights is not this
classifier. Strict candidate reload, parameter ordering and full optimizer
inventory are admission requirements; count mismatches block rather than
silently updating the expected constant.

## 12. Package boundaries and proposed files

These locations are future implementation work, not existing queue commands:

| Location | Responsibility |
| --- | --- |
| `part_ev_transport/config.py` | Frozen science, constants, counts, precision, recipe and Tigris resources |
| `native_attention.py` | Source-pinned single-pass native QKV/scores/P0/value/output primitives |
| `budget.py` | Masked state/context importance networks and stable log budgets |
| `normalization.py` | Independent tiny oracle and optimized five-step log-domain head chunks |
| `attention.py`, `model.py` | Four instance-local attention specializations, all-three-value-path integration and inventory |
| `verification.py`, `restart.py` | Native parity, active transport/gradients, learning and complete-state probes |
| `diagnostics.py` | Bounded load/budget/gate/concentration and intervention evidence |
| `benchmark.py`, `evidence.py` | Actual GH200 measurements and raw-evidence admission |
| `engine.py` | Original full CE training, complete checkpointing and resumable evaluation |
| `protocol.py`, `submission.py`, `status.py` | Frozen identity, explicit controls, safe dispatch/recovery and read-only progress |
| `README.md` | Actual implementation status and tested Tigris queue/review/recovery instructions |
| `scripts/run_part_ev_transport.py`, `scripts/submit_part_ev_transport.py` | Frozen phases / public controller, no submission on import |
| `sbatch/run_part_ev_transport.sh`, `sbatch/submit_part_ev_transport.sh` | Tigris-only batch/public entry points |
| `tests/test_part_ev_transport_*.py` | Math, attention, runtime, evidence, launcher, recovery and status tests |

Proposed science ID `relaxed_transport_last4_state_layerwise_v1`, schema
`part_ev_transport_v1`, candidate run ID `TRANSPORT_STATE_EV_LAYERWISE`, native
control ID `LW_STATE_EV_CONTROL`. Use a fresh owned root beneath
`checkpoints/part_ev_transport/`.

Reuse audited stateless loader/metric/Ranger/checkpoint/controller utilities,
not another method's mutable protocol globals or incompatible worker identity.
No installed-package edits, old source snapshot changes, global attention
monkey patches, new C++ extension or environment installation is in scope.

## 13. Independent mathematical and coupling tests

### Solver and budget oracles

For tiny moderate-score FP64 fixtures, gather valid submatrices per jet/head.
Use an independent positive-domain scaling oracle:

```text
K = exp(S/epsilon)
b = ones(n)
repeat exactly five times:
    a = 1 / (K @ b)
    b = (c / (K.T @ a))**0.5
T = row_normalize(K * b[None,:])
```

This oracle must not call the optimized padded log helper. Check T, mixture,
and gradients to scores, logit-derived budgets and gates, plus independent
budget-network LN/context/GELU equations. Compare head chunks 1/2/8, uneven
valid counts and padding positions. Moderate scores avoid overflow in this
test oracle; extreme-score tests use separate stable FP64 calculations.

Verify valid row sums, nonnegativity, excluded senders, budgets summing to n,
valid budget floor and no padded contribution to column loads. Use finite
positive budget placeholders only on ignored slots. Unit rows of pre-dropout
T must not be confused with exact column equality or dropped-weight row sums.

Cover n=1,2,3,7 and irregular masks. Singletons have T=P0=1 at their valid pair;
zero gate/budget gradients there are correct. All-empty jets fail explicitly.
Test wide finite scores/logits, probability underflow, masked NaN/Inf input
sanitization and finite backward through unused padded columns. Nonfinite
**valid** scores/features always fail, including at a zero test mixture.

Use tiny high-iteration references and analytically solvable cases to check
the objective interpretation, not just one implementation against itself:

- Uniform S and uniform c give uniform T.
- With tau=0 in a test-only generalized solver, T reduces to FP32 row softmax
  at epsilon=1. Native AMP P0 can differ by its original rounding; report this.
- For identical score rows, the converged row is proportional to
  `exp(S_j/(epsilon+tau)) * c_j**(tau/(epsilon+tau))`.
- Row-offset invariance holds; arbitrary column-offset invariance does not.
- Finite tau can yield column mass above c; a hidden hard-cap/balancing solver
  must fail such a fixture. Report five-step versus converged differences.

At plan-writing time a small FP64 log-domain calculation matched independent
gathered positive-domain scaling, including score/budget gradients, and exposed
nonzero cross-row response. These are design-math checks, not implemented
candidate tests, GPU admission or evidence of improved classification.

### Prove actual row coordination

Hold budgets fixed and vary one valid receiver's score row. On a nondegenerate
fixture, another receiver's transport weights must change. Check the associated
off-row Jacobian entry by autograd and finite differences. Ordinary row softmax
has zero derivative to that other row when scores/budgets are independent inputs.

This test must hold budgets fixed: the budget network's global context alone
can introduce a cross-particle derivative even without column competition.
Also show padded receiver perturbations and another jet's score changes have
no effect. A head perturbation must not alter a different head's solver output.

Do not infer correctness from more uniform attention maps. True coordination,
appropriate masking and fully attached gradients are testable without assuming
that reduced concentration is always desirable.

## 14. Native attention and full-model integration tests

1. Same-seed native/candidate construction preserves every original parameter,
   buffer and native RNG state. Assert exactly 2,361,414 parameters, all eight
   State-EV branches and four new additions at zero-based blocks 4..7 only.
2. Compare the test-only native/zero-mixture path against the actual deployed
   MHA and original MessageAttention, with original layerwise bias, masks,
   dropout and nonzero ordinary-EV/State-EV projections. Compare logits,
   per-block outputs, all original gradients, BN/trimmer/RNG advancement and
   native tensor dtypes. Do not claim this proves actual initialization identity.
3. Audit one packed QKV and one score construction per modified block forward,
   one attention dropout over all eight heads, one ordinary output bias, and
   unchanged original Block/c_attn/residual/FFN arithmetic. Pure checkpoint
   recomputation is counted separately from forward calls.
4. Capture the actual post-dropout W supplied to native value bmm, EV contraction
   and State-EV. Require identity of values/layout, including a known shared
   dropout mask; separate draws or an old State-EV W must fail.
5. At actual lambda=0.10, and controlled active State-EV projections, compare
   the complete candidate against a simple unchunked oracle attention. Check
   gradients to native Q/K/V/out projection, layerwise bias/stem, State-EV,
   budget networks and gates. Native weights are not frozen.
6. Prove transport gradients flow through all unrolled steps and log budgets.
   A detached column correction or stale final row scale must fail gradient
   comparison even if a forward distribution seems plausible.
7. Check particle permutation invariance and no cross-jet coupling in eval.
   Native training BN dependence on batch is not a violation of that test.
   Keep class/label/filename/observer values out of model forward inputs.
8. Exercise 1/2/3/17/65/97/128 particles, irregular masks, singleton mixtures
   and the native 64-query State-EV checkpoint boundary. Do not force two valid
   particles merely to produce a new gradient in every test batch.
9. Two forwards before backward, cache clear before backward, exception followed
   by a valid forward and train/eval transitions must not read stale scores,
   budgets, scalings, pair masks or dropout draws.
10. Strict whole-candidate FP32 export/reload reproduces logits and cost. Wrong
    iteration counts, missing budgets/gates, changed score math, native-only
    exports and unexpected key aliases fail clearly.

Native equivalence is pinned to actual deployment Torch source/behavior, not
guessed from the developer CPU version. If private MHA internals differ, inspect
and adapt the independently tested primitive before admission; no blanket
source/precision bypass or duplicated native call is an acceptable workaround.

## 15. Checkpoint, optimizer and numerical contract tests

Compare active checkpointed/uncheckpointed solver, budget network and full model
with all four modified blocks. Head chunking must not alter which rows enter
column reductions or dropout RNG. Compare native/new parameter gradients and
source query/score gradients, not only output tensors.

Run the 16-successful-update actual Ranger probe. Observe native AMP and the
four FP32 budget-output exceptions, FP32 solver/log-budget/gate math, cast back
to actual native P0 dtype and full FP32 eval. A controlled gradient overflow
skips parameter/Lookahead advancement while preserving the frozen attempt/skip
accounting and scaler state. A forward nonfinite value is an error, not an
accepted AMP calibration skip.

Immediate model/full-Ranger/GradScaler/native-RNG restoration must be exact.
From populated optimizer state, compare seven-update uninterrupted, repeat,
disk-roundtrip and resume-after-three trials, crossing Lookahead and a small
validation boundary. Check actual inputs, attempt/success/skip counts, all
integer/BN buffers, LR/scale, model/slow weights/moments and complete candidate.

Separately verify real ROOT training and validation continuation by raw-batch
replay, then restoration of saved model RNG before any forward. Synthetic
cursor success is not actual stream evidence. No transport duals need saving
because every attention starts its five steps from v=0.

| Comparison | Predeclared bound |
| --- | --- |
| Tiny independent FP64 forward/gradients | `rtol=1e-9`, `atol=1e-10` |
| Equivalent FP32 forward | `rtol=1e-5`, `atol=1e-6` |
| Equivalent FP32 gradients | `rtol=1e-4`, `atol=1e-5` |
| Equivalent AMP forward | `rtol=2e-3`, `atol=2e-3` |
| Equivalent AMP gradients | `rtol=1e-2`, `atol=1e-3` |
| Rolling floating restart state | elementwise error `<= min(1e-4, 1e-5 + 1e-4*abs(reference))` |
| Rolling loss | error `<= min(2e-4, 1e-4 + 1e-5*abs(reference))` |
| Immediate state, input/RNG/counter/skip/LR identities | Exact |

Freeze these before GPU evidence. Always reject nonfinite valid quantities.
Report worst tensor, maximum errors and first divergence across model/optimizer/
buffers, not only loss. Floating rolling BN state may be bounded; immediate
restoration and stochastic decisions stay exact. No tolerance widening or
equality removal to obtain a pass; changes require diagnosis/version/review.

## 16. Mechanism diagnostics and interpretation

Use small disposable eval fixtures and bounded low-frequency detached training
summaries, not production attention dumps or saved 100M-jet latent caches:

- Per-block/head gate fractions, gradients and parameter changes.
- Native/transport/mixed incoming mass, c distribution, column KL, mass/c
  ratios, attention entropy and concentration, before dropout and on valid rows.
- Fraction of budget floors approached/exceeded, and classes/multiplicities
  with concentrated hubs. Exceeding c is allowed, not a failure counter.
- Five-step fixed-fixture residual/objective versus a high-iteration reference;
  finite iteration coverage and full mathematical operator remain recorded.
- Native versus candidate train CE, validation curves and per-class errors.
  Distinguish closed gates, ineffective budgets, optimization trouble, overfit
  and actual lack of benefit rather than diagnosing from concentration alone.

Controlled active-model interventions can force native/transport mixture,
freeze budgets to uniform c=1, use learned sender priors without competition,
or replace one layer/head's budgets. Restore modes, RNG, buffers and parameters,
and show the next real update is unchanged. These are sensitivities, not
independently trained controls or permission to adapt training online.

## 17. Full recipe, checkpoint selection and evaluation

Fresh seed 101, official 100M training pool, one GH200/native BN, local/global
batch 512. Preserve original input features/wrap/masks/trimming, file ordering,
strict I/O/fetch policy, two training and two validation workers, one continuous
training stream and a separate continuous validation stream.

- **1,000,000 attempted updates**, nominal 512M clean exposures; record actual
  optimizer successes and AMP skips separately. Replay is not new learning.
- Original Ranger/RAdam betas `(0.95,0.999)`, epsilon `1e-5`, weight decay zero;
  Lookahead alpha 0.5 every six successful steps. One ordered native/new optimizer.
- LR starts `1e-3`; zero-based 20k milestones 35..49 each multiply by
  `0.01**(1/15)`, ending at `1e-5`. First decay is one-based attempt **700,001**.
  Use the existing function, not a newly indexed scheduler.
- No new clipping, warmup, dropout probability, regularizer, loss, exposure,
  optimizer substitution, early stop or shortened recipe.
- Fifty checks every 20,000 attempts, each 1.28M events. These are not full
  dataset epochs. Do not recreate the validation iterator after every check.

Select highest validation accuracy, retaining the first tie. Report AUC/rejection
at the same checkpoint, not separate best checkpoints for signals/metrics.
Complete the full attempt/check budget before final evaluation; compare curves
and bests at common cutoffs, not unequal progress.

Then evaluate balanced **full 5M validation**: accuracy, macro OVO/OVR AUC,
confusion patterns and all established signal-versus-QCD working points.
This population overlaps selection validation and is not an independent test.

```text
D_s = p_s / (p_s + p_QCD)
R50 = 1 / QCD_acceptance at 50% signal efficiency
rejection change (%) = 100 * (R_candidate/R_control - 1)
accuracy change (pp) = 100 * (accuracy_candidate - accuracy_control)
```

Use original tie/discriminator conventions, 30%/50% where declared, Hqql at
99%, Tbl at 99.5%. Preserve target/achieved efficiencies, thresholds, totals
and signal/QCD pass counts. Zero accepted QCD is not a precise infinite
rejection estimate: report empirical status and uncertainty/limits. Account
for common events and signal-threshold uncertainty when comparing models.

Freeze pT/multiplicity slices and any tradeoff policy before final assessment.
Report unfavorable channels. Better accuracy need not mean better R50; don't
invent a combined score or highlight one selected favorable channel afterward.

The independent **20M test set remains unopened** during architecture,
hyperparameter, checkpoint and candidate selection. Freeze finalists, seeds,
metric code and working-point definitions using validation; evaluate under
an explicitly reviewed final protocol, without subsequent retuning. A standard
fixed-efficiency ROC threshold measured on the evaluation population is reported
as such, not used to select another model. Automatic development production
ends with full validation/reporting, not a surprise independent-test job.

Confirm promising effects with matched additional seeds and appropriate
trained controls. These require approval, not automatic extra arrays or a
hidden validation/test search across iteration/gate/budget variants.

## 18. Matched control reuse and discriminating follow-ups

The main control is unchanged full LW State-EV on the **same one-GH200/native-BN
recipe**, not only the two-GPU/SyncBN historical score. Make the control policy
explicit in plan/submission:

- **Fresh:** reviewed preview prints two full trainings and their evaluations,
  native plus candidate. Do not silently add a control training.
- **Reuse:** an absolute completed native-control run is audited for relevant
  source/initialization/data/loader order, masks/trim, BN/precision, optimizer/
  exposure/LR, restarts, fifty checks, selection, selected weights/completion,
  full-5M prediction chunks/metrics and their hashes. Missing/incompatible
  evidence blocks reuse, rather than silently retraining it.

Use a scoped, versioned native-control identity: irrelevant added method/docs
may differ between snapshots, but real native/runtime/data changes cannot be
ignored. Avoid both rejecting harmless additions via a whole-repo comparison
and blanket source compatibility overrides. Never import a foreign frozen
trainer into the worker's namespace to bypass its identity checks.

Reuse stays read-only. Reports authenticate/reference old artifacts without
rewriting them. One truly compatible control can serve several new methods.
Regardless of trained-control reuse, time disposable fresh native/candidate
models in the paired benchmark for current runtime comparison.

Separately reviewed trained follow-ups for a promising effect:

1. **Equal-parameter learned sender-prior control:** same four budget networks
   and gates, but use `T_prior=row_softmax_fp32(S+log(c))` instead of column
   competition; same mixture/dropout/value-path integration. This uses the same
   33,952 active additions but rows are independent given S and c. It tests
   whether learning sender importance, rather than competition, explains gains.
   It has less compute; report that difference, not an equal-FLOPs claim.
2. **Gate/temperature-only:** tests ordinary score sharpening/softening with
   no learned budget network/column competition. Freeze parameterization and
   acknowledge its different active capacity before training.
3. **Uniform versus learned budgets:** same finite normalization but c=1;
   disclose the unused/reduced budget-network capacity rather than retaining
   dead weights and claiming an exact trainable-capacity match.
4. **Iteration, penalty or coverage choices:** separately versioned 3/5/other
   steps, tau, gate or block-coverage study only if a budgeted validation test
   justifies it. No changing them inside a full admitted run.
5. **Generality:** later ParT / ParT+transport / LW State-EV /
   LW State-EV+transport can establish interaction and scope of a paper claim.

Do not automatically queue these extra full arms. Lower column KL or favorable
interventions do not replace the trained comparisons or prove the mechanism.

## 19. Tigris-only runtime and resource contract

| Setting | Initial requirement, verified on actual nodes |
| --- | --- |
| Host / partition | Linux aarch64 / `tigris` |
| Account | `reu-aisocial`, subject to live account/QoS checks |
| GPU | Exactly one visible GH200, at least 80 GiB; record name/memory/capability/driver |
| Training / validation batch | 512 / 512; deployed throughput probe 256 |
| BN / process policy | Native BN; one process, no SyncBN/DDP/NCCL initialization |
| GPU-job CPU / host RAM | 12 CPUs / 128 GiB |
| Threads | Torch/OMP/MKL four; OpenBLAS one |
| Workers | Two training / two validation |
| Existing interpreter | `/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python` |
| Existing data root | `/home/ryreu/atlas/datasets/JetClass` |
| Repository | `/home/ryreu/atlas/Fresh_check` |

No environment installs/rebuilds/deletions, data edits/copies, alternate GPUs,
batch/precision substitutions or cross-platform migration to obtain admission.
Sanitize inherited submit-time Slurm/distributed/Python-path overrides; preserve
the worker's actual Slurm `CUDA_VISIBLE_DEVICES`. Disable user-site/bytecode
writes in immutable source and reject an unexpected distributed world.

Use stable interpreter site-package distribution discovery, not transient
`sys.path` additions from lazy optimizer/setuptools imports. Preserve genuine
environment, Torch/source and driver mismatch detection. MHA primitive parity
must be proved on this actual deployment, not accepted solely from CPU tests.

Initial queue requests: prepare 2h CPU/8 CPUs/64 GiB; paired benchmark **5h30m**
on one GH200/12 CPUs/128 GiB, with a 5h internal deadline; summary 15m CPU/
2 CPUs/4 GiB; dispatch 30m CPU/2 CPUs/4 GiB; report 1h CPU/2 CPUs/8 GiB.
Production training/evaluation times are measured separately for each arm later.

The full-model raw input contract remains finite native wrap padding. Solver
mask tests with arbitrary invalid NaNs do not mean unchanged native BN/MHA can
ignore arbitrary NaN raw padding. Reject empty jets before attention; don't
inject dummy constituents or silently filter them from the data stream.

## 20. Actual GH200 benchmark and raw-evidence admission

Use disposable freshly initialized native and candidate models on the same
allocation/settings. Document arm order and cold filesystem/startup effects;
do not assume the second arm starts with the same cache state. No benchmark
checkpoint becomes a production warm start.

Minimum required measurements per architecture:

1. Applicable actual-device math/parity/active-gradient/mask/coupling tests,
   precision observations, 16-successful-update learning probe and seven-update
   full-state restart trials. Candidate runs actual gates/solver, not its parity
   bypass. Local CPU correctness is not CUDA numerical admission.
2. Twenty warmup plus **4,200 measured real ROOT training attempts**, timing
   `[1000,1000,1000,1000,200]` windows. Record batch fingerprints, loss/gradient
   health, actual multiplicity, successes/skips/scales/Lookahead, gate/budget
   updates, precision and full path coverage. Measure trained nonzero additions.
3. Full-N=128, batch-512 training stress, ten warmup plus forty measured full
   attempts. Allocated peak below 90% of device capacity; record reserved peak
   and whole-job host/process high-water memory, including loader children.
4. **128k-event FP32 end-to-end streaming validation at batch 512** with real
   fetch, inference and metrics, plus full-N=128 batch-512 evaluation stress.
5. Strict whole-candidate FP32 reload, deployed throughput batch 256 with ten
   warmup plus twenty measured forwards; batch-one latency ten plus one hundred.
   State shape/precision and compare actual native measurements too.
6. Complete latest-restart GPU-to-CPU transfer/serialization/atomic write and
   exact read/load; separate selected-weight writes; 100k-event NPZ prediction
   write/read and representative file-start overhead.
7. Synthetic full-5M CPU merge and actual metric/rejection computation timing,
   with correct class counts. No independent test data for benchmarking.
8. Tiny profiles, at most two jets/32 particles, covering native projection,
   masks/scores/P0, budget context/network, all five scaling steps/final row
   normalization, mixture, dropout, native/EV/State-EV aggregation, backward,
   optimizer and export. Accept positive CPU and/or device attribution; do
   not demand that a GPU stage also report positive CPU self time.

Require finite valid quantities, real successful learning, complete phase
coverage and AMP skip fraction **below 5%** over measured windows. Calibration
cannot conceal persistent skipping. Check all four actual ten-percent initial
gate vectors, independent budgets, five-step coverage and all-eight State-EV.

Raw evidence binds schema/science/source/data/runtime hashes, exact inventory,
all timing windows, memory, observed native/new dtypes, coupling/gradient and
restart comparisons. Summary/controller recomputes admission from required raw
records; a mutable `passed` flag or Slurm `COMPLETED` status is not sufficient.
Missing, incomplete, forged, mismatched or timed-out evidence blocks production.

No automatic batch/particle reduction, fewer iterations/blocks, hard column
balancing, detached duals, new precision, hidden CPU offload or tolerance
widening to make a benchmark pass. Diagnose a resource/deadline issue and
request a separately reviewed revision. Disposable benchmark accuracy is not
a success threshold or scientific result.

### Measured walltime requests

For each architecture let s be the slowest valid measured window's seconds
per attempt; V the 128k validation duration; W the complete latest-checkpoint
write/transfer duration; A selected-weight write time; C startup/cold overhead:

```text
training_seconds = 1_000_000*s + 50*10*V + 1_102*W + 51*A + C
train_hours = ceil(1.30 * training_seconds / 3600)
```

Project evaluation using full-5M FP32 processing, fifty prediction-file I/O/
startup costs, checkpoint load and CPU merge/metrics, with the same 30% margin.
Publish the decomposition and avoid double-counting metrics already included
in a measured phase. Queue time and restart replay remain additional costs.

Reviewed default ceilings: 480h train / 24h evaluation, or stricter live
partition/account/QoS limits. **Do not clamp** a larger measured recommendation
to those ceilings and call it admitted. The plan is one long allocation per
arm, not automatic three-day chains or unbounded retries.

## 21. Reviewed automatic pipeline, control ownership and isolation

Proposed public modes `plan`, `benchmark`, `pipeline`, `review`, `dispatch`,
`status`, `resume` are future code, not working commands. Require explicit
`control-mode=fresh|reuse`, and an absolute completed control reference for
reuse. Production mutating modes require explicit reviewed authority.

- `plan`: read-only science/source/control/resource/storage preview; unaudited
  reuse remains provisional. No files/jobs created or independent test opened.
- `benchmark`: CPU prepare -> paired GH200 benchmark -> CPU summary, no production.
- `pipeline`: same chain plus a previously authorized dispatch controller.
  Summary may run after any benchmark result, but must exit nonzero unless
  complete admission passes. `afterok` then blocks dispatch after failure.
  A genuine pass should not require another user requeue step.
- `review`: independently authenticate completed evidence and print actual
  per-arm times, control source, GPU counts, budgets and remaining gates; read-only.
- `dispatch`: recheck immutable evidence, control audit, source/runtime identity,
  live limits, ownership and free space; submit only the reviewed plan.
- `status`: read-only check-by-check results, common-cutoff comparison, scheduler/
  phase state, last logged attempt and progress to the next 20k boundary.
  Show stale logs and distinguish reaching the boundary from completed validation.
- `resume`: approved same-arm/same-platform complete-state recovery after
  terminal-job/artifact reconciliation, not permission for an overlapping copy.

Fresh-control production submits native/candidate trainings independently,
an `afterok` full-validation evaluator for each and a report after both succeed.
Reuse submits only candidate training -> evaluation -> report referencing the
authenticated control. Print all job IDs and the true number of full trainings.
No concurrency cap, unrelated campaign gate, automatic cancellation, cross-cluster
winner policy or surprise independent-test job.

### Frozen source and submission safety

Archive committed source with complete file inventory/hashes and frozen
science/runtime/data identity. Guard dirty/uncommitted scientific code, path
traversal/symlinks and foreign-owned outputs. Worker imports resolve to the
archive, not live checkout; pushes/pulls must not alter already queued jobs.
Never overwrite another campaign's snapshot or reinterpret its benchmark.

Use the existing producer lock order, native-control ownership checks and
strict duplicate detection. Persist unknown submission intent **before** every
`sbatch`; accept only validated job IDs, then journal them. Ambiguous output or
a partial chain needs scheduler reconciliation, not blind resubmission. Query
live Slurm and use `sbatch --test-only` before real queue writes. No submissions
on import or from tests, and no changes to current jobs/artifacts/environments.

## 22. Complete checkpoints and explicit recovery

Checkpoint only complete attempted updates. Save:

- Full native/new model and BN state, all four budgets/gate vectors and
  architecture/finite-iteration/precision identity.
- Full actual Ranger inner moments/cache, slow weights and Lookahead counter,
  ordered parameter inventory and GradScaler, not just inner RAdam or best weights.
- Native Python/NumPy/Torch/CUDA RNG, trimmer counters, consumed train/validation
  batches, attempts/successes/skips, LR, selection and timing/provenance.
- First-best checkpoint path/hash/check and committed evaluation state.

No score/probability matrices, per-jet budgets, u/v scalings, half-backward
state or mutable pair cache is serialized. Every new attention reconstructs
its budgets and starts v=0. Do not add cross-batch dual warm-start state as a
restart convenience.

Write latest atomically every 1,000 attempts, before/after validation and on
cooperative stop with a 900-second margin. Preserve selected weights atomically
before metadata; write failures retain the previous complete checkpoint and
stop. Selected weights and latest training state serve different purposes.

On partial failure restore the previous complete attempt, replay consumed ROOT
batches without model/optimizer execution, then restore saved native RNG before
forward. Replay time counts against the new allocation. Pre-validation state
allows an interrupted check to repeat from its committed cursor without changing
future selection/order. Full-validation chunk hashes bind selected model and
science/data identity, making evaluation resumable without mixing checkpoints.

Before completion require 1M attempts, fifty checks and consistent selected
checkpoint/hash. Incomplete orderly stops return nonzero, e.g. 75, so downstream
`afterok` evaluation cannot run early. Resume first establishes all old train/
evaluate/report jobs are terminal or reconciled; unknown accounting is not
proof another copy is safe. Never reset outputs, restart from selected-only
weights or migrate platforms implicitly.

## 23. Storage, artifacts and reporting

Existing ROOT data/environment only. No copied dataset, cached pair/transport
features, full production attention histories or retained profiler traces.
Benchmark artifacts and production outputs have distinct owned paths.

Conservative initial owned output allowance for P parameters:

```text
arm_output(P) = 51*(8*P + 1 MiB)
              + 3*(24*P + 16 MiB)
              + 5_000_000*48 + 64 MiB + 1 GiB
```

It covers selected/atomic weights, full restart and temporary copies,
ten-float32-logit/int64-label predictions and miscellaneous files. Add 2 GiB
for the benchmark and one shared 4-GiB reserve. At the analytic counts, initial
floors rounded upward are **8.44 GiB with reused control results**, or **10.87
GiB for a fresh native/candidate pair**. Calculate exact bytes from frozen counts
and subtract already owned output instead of repeatedly reserving it.

Honor the user's override: only this campaign's remaining owned budget plus
shared reserve is a hard free-space gate. Other campaigns' speculative future
reservations are advisory, including stale/corrupt foreign records. Actual
low free space still blocks safely. No automatic data/environment deletion,
old checkpoint cleanup or foreign artifact changes are authorized.

Artifacts include launch/science/source/data/control manifests, raw benchmark,
summary/admission, submission/recovery journals, optimizer inventory, checks/
latest/selected/completion, resumable hashed predictions and JSON/MD reports.
Record control reuse provenance without modifying its artifacts.

Reports include all matched accuracy/common-cutoff curves, AUC/rejection/counts/
uncertainty and unfavorable channels; gates/budgets/coordination diagnostics;
actual normalization/precision/runtime, parameters, train/inference/memory cost,
AMP skips and restarts. Use scheduler elapsed time times allocated GPUs,
including retries, for allocated GPU-hours when accounting exists. Partial
operator profiler FLOPs are not complete full-training FLOPs or a cost forecast.

## 24. Implementation sequence and acceptance criteria

1. **Pin base/deployment:** native source/MHA behavior and dtypes, all-eight
   LW State-EV, explicit control policy, original recipe and Tigris-only resources.
2. **Implement independent tiny oracles:** budgets, finite scaling, padding-safe
   backward, true cross-row coupling and limits/objective interpretation.
3. **Prove native primitive parity:** single QKV, score/mask/softmax/dropout/value/
   output order, nonzero EV/State-EV, native old-parameter gradients and RNG.
4. **Build the full active candidate:** blocks 5..8 only, five updates, all-three
   value paths sharing W, honest nonzero initialization and exact 2,361,414 count.
5. **Optimize identical math:** pure head-chunk/budget checkpoints, explicit
   tensors, no receiver-local normalization, named FP32 exceptions and actual
   memory/runtime evidence. No score reconstruction from dropped weights.
6. **Prove runtime integrity:** actual learning/overflow, complete-state
   roundtrip/trajectories, real ROOT replay, source cleanup and whole-model export.
7. **Implement safe queues/recovery:** fake-Slurm tests for resources/dependencies,
   reviewed authority, controls, immutable snapshots, ownership, ambiguous/duplicate
   submits, storage override, stops/recovery and status. README must contain
   real tested commands; no real submissions during implementation.
8. **Collect actual GH200 admission:** required raw numerical/coupling/memory/
   restart/runtime coverage and measured requests within reviewed/live limits.
9. **Run approved full schedule and assess:** full validation first, then
   separately approved trained controls/seeds and frozen independent testing.

Benchmark-ready means implemented local code/tests/docs and an isolated dry-run
one-GH200 workflow, not this MD. Production-ready additionally means the actual
controller/trainer/evaluator exists; dispatch remains contingent on new GPU
admission. Scientific success requires credible matched accuracy/rejection
benefit at measured cost, not merely successful engineering or less concentrated
attention. A negative result should remain interpretable.

### Relevant existing code and companion plans

- [Full LW State-EV build/counts](model.py).
- [Native MHA metadata and EV integration](../part_ev_fullscale/model.py).
- [MessageAttention/State-EV and previous row-only EV routing](../part_ev_message_study/model.py).
- [Optimized state chunks and pair-cache lifetime](../part_ev_state_speed/model.py).
- [Layerwise bias binding/cleanup](../part_layerwise_screen/model.py).
- [Complete-state Ranger](../part_ev_fullscale/optimizer.py).
- [Original recipe and exact LR arithmetic](../part_ev_fullscale/protocol.py).
- [Strict continuous ROOT loaders](../part_ev_fullscale/data.py).
- [Metric/rejection conventions](../part_ev_fullscale/metrics.py).
- [Paired pipeline/resource precedent](../part_ev_workspace/README.md).
- [Restart/precision/data-state precedent](../part_ev_masked_predictive/README.md).
- [Class-hypothesis reasoning specification](CLASS_HYPOTHESIS_REASONING_PLAN.md).
- [Selective depth routing specification](SELECTIVE_DEPTH_ROUTING_PLAN.md).

**End goal:** let attention heads coordinate use of evidence across receivers
without declaring all senders equally important or discarding useful hubs,
and establish whether that mechanism improves full LW State-EV with honest
controls, numerical behavior, cost and held-out evaluation.


