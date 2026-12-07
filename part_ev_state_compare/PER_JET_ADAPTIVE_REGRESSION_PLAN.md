# Per-jet adaptive regression on full layerwise State-EV

Recorded: 2026-12-06. **Implementation specification, not implemented code or
training authorization.** This document alone changes no model, campaign, job,
environment or dataset. Future benchmarking and production target **one GH200
on Tigris**. Do not alter existing SPORC or Tigris pipelines to implement this.

The starting hypothesis is in
[the four-direction overview](FOUR_NEXT_STATE_EV_DIRECTIONS.md). This plan
chooses one primary design, including its numerical and operational contract.
It does not predict an accuracy/rejection gain or call the proposed settings
empirically optimal. Remote evidence remains required before queue readiness.

## 1. Research question, evidence and scope

Can a small regression fitted separately within each jet expose useful
relationships and signed deviations that improve the full LW State-EV
classifier? The regression is a differentiable forward operation, not an
additional reconstruction objective, inference-time SGD, or cross-jet learner.
The learned network decides which predictable and unpredictable patterns matter;
an outlier is not automatically signal and a predictable pattern is not noise.

[Wang, Shi and Fox, Test-time regression](https://arxiv.org/abs/2501.12352)
provides a framework connecting associative memory and attention to regression.
It does not establish that this particular jet-classification adaptation will
help. Ridge regression and observation-deletion prediction are established
statistics; [Allen's PRESS formulation](https://stat.cmu.edu/technometrics/70-79/VOL-16-01/v1601125.pdf)
is relevant precedent. Neither the solver nor leave-one-out algebra is a novelty
claim. The possible contribution is a useful, numerically controlled,
context-conditioned regression/innovation pathway inside State-EV, supported
by mechanism-specific experiments rather than only extra-parameter gains.

Unlike workspace tokens or fixed FFN experts, each jet supplies its own fitted
operator. Unlike EV variance, it relates learned feature channels, retaining
signed residual structure. Unlike masked predictive training, its targets are
learned current states, there is no teacher or reconstruction loss, and the
operation is deployed at inference. It is not a replacement for native attention.

The historical 86.3151% at check 49/50 is a single-seed training-time validation
maximum from two-A100/SyncBatchNorm execution. It is not independent test
performance or a runtime-identical GH200 control. Early results for previous
methods do not prove that those methods failed or establish a performance ceiling.

## 2. Locked primary design

Retain the full noncompact, standard-relations reference assembled by
[`build_model('state_layerwise', ...)`](model.py): eight width-128 particle
blocks, eight heads, ordinary EV and rank-32 State-EV in all eight blocks,
shared width-64 pair stem and independent layerwise final bias heads, two native
class-attention blocks and native classifier. Base count: **2,327,462**.
Keep native inputs/preprocessing, dropout, pair-normalization sharing,
query-chunk-64 execution and native State-EV checkpointing.

| Decision | Primary value |
| --- | --- |
| Insertion | After complete particle blocks 4 and 6, before the next block |
| Stages | Independent weights; names `after4` and `after6` |
| Key/value views | Separate nonlinear projections of normalized current particle states |
| Key/value channels | 16 / 32; append one fixed intercept to keys: solve dimension 17 |
| Fit | One weighted ridge problem per jet per stage, all valid retained particles |
| Row weight | Bounded positive score divided by the original valid count |
| Ridge | One learned scalar per stage, bounded to [0.05, 0.50], initially 0.10 |
| Exclusion | Exact fixed-design weighted-ridge row deletion, evaluated analytically |
| Fusion | Predicted values, signed innovations, their products and four statistics |
| Output | Residual particle correction; zero-initialized final projection |
| Small-jet support | Smooth count shrinkage; correction exactly zero for one valid particle |
| Precision | Native AMP; new linears AMP except FP32 final output; fit/reductions FP32 |
| Branch checkpoint | Non-reentrant checkpoint of each pure stage during training |
| Objective | Native ten-class cross-entropy only |
| Default production | One fresh seed-101 candidate, no automatic control training |

These refine the overview: value width 32 retains a richer target than key width
16; a penalized intercept permits a shrunken within-jet mean; bounded ridge and
weights make leverage stability explicit. Two insertions leave later attention
available to use the correction, without solves in every block. These are
reasoned initial choices, not a hyperparameter-search result.

No regression-specific dropout, additional BatchNorm, auxiliary loss, stop-gradient,
EMA, diversity penalty, gradient clipping, label smoothing, temperature tuning,
second optimizer or altered LR is enabled initially. Do not quietly substitute
selected relations, a compact model, last-four State-EV, or another new extension.

## 3. Shapes and mask contract

Use batch B, actual native post-trim length N <= 128, feature width D=128,
key width K=16, augmented width P=17 and value width V=32. Per stage:

| Quantity | Shape | Main computation dtype |
| --- | --- | --- |
| Native stage input / output | `[N,B,128]` | Native entering dtype |
| Valid mask m / valid count n | `[B,N]` / `[B,1]` | bool / integer |
| Normalized states u | `[B,N,128]` | FP32 |
| Bounded keys k / augmented design X | `[B,N,16]` / `[B,N,17]` | FP32 |
| Values Y / row weights w | `[B,N,32]` / `[B,N]` | FP32 |
| Weighted design T / values U | `[B,N,17]` / `[B,N,32]` | FP32 |
| Gram A / cross-product C | `[B,17,17]` / `[B,17,32]` | FP32 |
| Cholesky L / coefficients Theta | `[B,17,17]` / `[B,17,32]` | FP32 |
| Solve RHS and result | `[B,17,32+N]` | FP32 |
| Leverage h / denominator d | `[B,N]` | FP32 |
| Deleted prediction p / innovation e | `[B,N,32]` | FP32 |
| Fusion features phi | `[B,N,100]` | FP32 |
| Hidden fusion / correction | `[B,N,128]` | AMP / FP32 |

Every input jet must have 1..128 valid particles. Reject empty/malformed jets;
do not repair them by selecting a padded token. Derive m from the **one native
trimmer call** and use it at both stages. Never assume a prefix mask, reconstruct
the mask from zero features, or treat official wrap-padding copies as particles.

Before new arithmetic, replace invalid H positions with zeros using `where`,
not multiplication of possibly nonfinite padding by zero. After projection,
mask k, Y, weights and final corrections explicitly. Valid nonfinite inputs
are fatal. Synthetic tests may place garbage/NaNs in invalid positions to prove
the branch ignores them; the actual loader still enforces its strict contract.

Do not zero or otherwise rewrite native invalid particle states as a side effect:
only the **new correction** must be zero there. This preserves the native path.
All following equations are per jet; valid row sums never mix different jets.

## 4. Views, weights and ridge objective

### 4.1 Views

Let `LN_d` mean non-affine layer normalization over d channels with epsilon
`1e-5`, and GELU be the exact native `approximate='none'` activation. Each
stage owns the following biased linears unless stated otherwise:

```text
u_i     = LN_128(H_i)
a_i     = key_out(GELU(key_hidden(u_i)))        # 128 -> 64 -> 16
k_i     = tanh(float(a_i)) / 4                 # squared norm <= 1
v_raw_i = value_out(GELU(value_hidden(u_i)))    # 128 -> 64 -> 32
Y_i     = LN_32(float(v_raw_i))
s_i     = float(weight_score(u_i))             # 128 -> 1
w_i     = m_i * (1 + 0.5*tanh(s_i)) / n
X_i     = m_i * concat(1, k_i)                 # width 17
lambda  = 0.05 + 0.45*sigmoid(rho)
```

Take floating masks/counts in the computation dtype; broadcast deliberately.
In this document `float(...)` denotes the sensitive computation dtype: FP32 in
production, or FP64 for an explicitly double-precision stage/oracle. The helper
must preserve FP64 in that test path rather than unconditionally calling
`.float()` and invalidating gradcheck. Constants, identity matrices and casts
follow that dtype; this does not authorize FP64 production training.
Set invalid k and Y to zero after their normalization/nonlinearity. For valid
rows, `0.5/n <= w_i <= 1.5/n` and `||X_i||^2 <= 2`. Normalization prevents an
unbounded key rescaling from effectively removing the ridge penalty. Value
normalization keeps fit targets in a controlled scale without erasing their
signed channel pattern; retain original H in the native residual path.

The key and value networks are independent. They are not forced to be independent
random variables: both read current contextual H and train under classification.
Nonlinear projections and direct row exclusion make copying less trivial, but
cannot guarantee distinct views. Do not claim otherwise or add an unreviewed
orthogonality/reconstruction objective in response to view similarity.

Weights are bounded reliability preferences, not learned softmax probabilities;
their sum need not be one. Boundedness stops one particle from arbitrarily
dominating the fit. Count normalization makes ridge scale comparable across
multiplicities. Learn rho independently per stage, initially `-log(8)`, giving
lambda=0.10. This is a trained shared parameter, **not** a per-jet tuned
hyperparameter or a quantity selected using validation labels.

### 4.2 Objective and fit

For fixed projected rows in the current forward, solve

```text
Theta = argmin_Q sum_j w_j * ||X_j Q - Y_j||_2^2 + lambda * ||Q||_F^2
A     = X^T diag(w) X + lambda I_17
C     = X^T diag(w) Y
Theta = solve(A, C)
```

**Penalize the intercept as well as the 16 key channels.** An unpenalized
intercept is a different design and invalidates the stability proof below.
Use `T=sqrt(w)*X`, `U=sqrt(w)*Y`, `A=T^T T+lambda I`, `C=T^T U` for the
FP32 implementation. Do not materialize `diag(w)` or an N-by-N hat matrix.
Every solve, including evaluation, is regenerated from that jet's current states.

For autograd, compute the square root of the **strictly positive unmasked**
quantity `(1+0.5*tanh(s))/n`, then apply `where(m, root, 0)`. Do not take
`sqrt` of an already-masked zero weight: its infinite derivative at zero can
produce NaN gradients on padding despite a finite forward. The weighted rows
are zero for invalid particles; no invalid square-root singularity is evaluated.

### 4.3 Direct leave-one-out exclusion

The intended deleted fit is exactly

```text
Theta_minus_i = solve(A - w_i X_i^T X_i, C - w_i X_i^T Y_i)
p_i           = X_i Theta_minus_i
e_i           = Y_i - p_i
```

Keep the original projected rows, original n, every w_j and lambda fixed during
this row deletion. Do not divide remaining weights by `n-1`, renormalize their
sum, recompute neural views, or retune lambda. Those define different fits and
are not represented by the fast formula. The tiny reference oracle must use
this exact convention.

Let `f=X Theta`, `h_i=w_i X_i solve(A,X_i^T)` and `d_i=1-h_i`. The production
calculation is

```text
e_i = (Y_i - f_i) / d_i
p_i = Y_i - e_i
```

The equivalent `(f_i-h_i*Y_i)/d_i` is an independent algebra check, not a second
production pathway. Derive the formula by the Sherman-Morrison row deletion;
there is no per-particle refactorization in production. A direct derivative
check holds X, w and lambda fixed and verifies `partial p_i / partial Y_i=0`.

This excludes the row's direct target association. It does **not** remove i from
earlier attention, native training BatchNorm, other contextual states, its query
X_i, or learned row scores. It is neither statistically independent prediction
nor a faithful forward of an N-1-particle input jet. The target receives gradients
through the innovation and through other particles' fits; it is not detached.

### 4.4 One factorization and a quantitative stability bound

Factor A once with `torch.linalg.cholesky_ex(check_errors=False)`. Solve the
stacked RHS `concat(C, T.transpose(-1,-2))` with `torch.cholesky_solve` to obtain
Theta and `Z=solve(A,T^T)`. Then `h_i=sum_a T_ia*Z_ai`. This avoids an explicit
inverse, an N-by-N matrix, and separate factorizations for coefficients/leverage.
Inspect factorization status; failed factors must not be treated as valid output.

In exact arithmetic, `sum w_i ||X_i||^2 <= 3`, so

```text
lambda_min(A) >= lambda >= 0.05
lambda_max(A) <= lambda + 3
condition_2(A) <= 61
d_i >= lambda / (lambda + w_i*||X_i||^2)
    >= lambda / (lambda + 3/n)
```

Thus d >= 1/31 for active jets with n>=2, and >=1/61 even for n=1. The first
inequality follows by writing A as the deleted positive-definite Gram plus its
one positive row update. These are bounds for this **specific** normalized,
penalized design, not for arbitrary ridge layers. Cholesky and leverage must
still be checked in finite precision.

Never clamp d to an arbitrary epsilon, increase lambda after a solver failure,
switch to pseudoinverse, detach failed rows, skip the correction, or shrink the
batch to pass admission. Such behavior would silently change the method.
Use a fixed `2e-5` absolute slack for finite-precision checks of the theoretical
key/weight/trace/leverage bounds; require positive finite d regardless. Invalid
rows have h=0, d=1, p=e=0. Mathematical checks also cover the actual learned
lambda and the sharper per-row bound, not only the global minimum.

Value normalization also gives `||Y_i|| <= sqrt(32)`. For a deleted fit,
`||U_minus_i||_F^2 <= 48` and the singular-value gain of the ridge map is at
most `1/(2*sqrt(lambda))`. Hence `||p_i|| <= sqrt(24/lambda)`, below 22 at the
minimum lambda, in exact arithmetic. This motivates bounded target normalization
and FP32 product/reduction arithmetic; it is not a reason to clamp predictions
or a guarantee against overflow in arbitrarily grown learned fusion weights.

## 5. Fusion and small jets

For valid rows define the following scalars, all in FP32:

```text
t       = n - 1
g(n)    = t / (t + 4)
c(n)    = log(1+t) / log(128)
error_i = log1p(mean_channels(e_i^2))
fit_i   = log1p(mean_channels(p_i^2))
phi_i   = concat(p_i, e_i, p_i*e_i, h_i, c(n), error_i, fit_i)   # 100
z_i     = GELU(fusion(phi_i))                                  # 100 -> 128
delta_i = m_i * g(n) * output(z_i)                             # 128 -> 128
H'_i    = H_i + cast_to_entering_dtype(delta_i)
```

`fusion` is biased; `output` is bias-free. Do not separately normalize p/e to
unit norm: their amplitudes and signed patterns are part of the evidence.
The explicit log-energy scalars preserve usable error/fit scale information.
Use no additional attention, gate, learned jet token or class-logit correction.
Subsequent native particle/class processing learns how to use H'.

For n=1 the fit algebra remains defined but g=0, so **the correction is exactly
zero**; no meaningful neighbor evidence is asserted. For n=2 it is smoothly
shrunk, not discarded. Small/collinear/repeated keys are handled by ridge rather
than rank-dependent branches. Zero target variance gives a zero normalized
target, not an exception. Padding corrections are exactly zero.

The combination (p,e) can reconstruct Y. Therefore this fusion can behave as a
local feature branch even without benefiting from regression; it is not proof
of relational reasoning. Fit-disabled/local controls in Section 14 are needed
before making a mechanistic claim. Preserve the flexible primary design for
classification rather than forcing a residual-only anomaly score.

## 6. Initialization, gradients and execution lifecycle

Build every native weight/buffer first from fresh seed 101; do not initialize
from a trained donor. Add both stages on CPU inside an isolated RNG scope,
using stage-specific seeds derived by SHA256 from `101:adaptive-regression-v1:after4`
and `...:after6` (first eight bytes little-endian, masked to 63 bits). Restore the
outer CPU RNG afterward. Do not move modules to CUDA during construction.

Use Xavier-uniform for all new matrix weights and zero biases, with two
exceptions: initialize `weight_score.weight/bias` to zero (uniform 1/n fit
weights) and `output.weight` to zero. Set rho to `-log(8)`. Earlier key/value/
fusion weights must be nonzero. No new stochastic draws occur during forward.

At initialization, corrections are zero but the **complete branch still runs**.
Native RNG, trimming and BN-call order must match the reference. Only output
matrices are expected to learn on the first backward; other new gradients are
initially blocked by the zero output and become available after it changes.
Do not make a zero-output shortcut the only correctness/benchmark test.

Gradients flow through p, e, weights, normalized keys/values, the Cholesky solve,
lambda/rho and source H. No stop-gradient is permitted in the primary path.
Partial-derivative exclusion tests do not authorize detaching Y during training.
Use nonzero output fixtures to check every new parameter's gradient coverage.

Non-reentrant checkpoint each stage as a pure function of H and m, preserving
RNG state. Its parameters are registered once; all graph-connected tensors
needed for recomputation are explicit inputs or stage parameters, not mutable
captured caches. Stage normalization has no running buffers. No fitted matrices,
per-jet states, statistics graphs or replay history are persistent model state.
Native BN buffers remain as in the reference; 'no cross-jet adaptation' refers
to the new regression, not removing ordinary native training BatchNorm.

## 7. Repository integration and forward semantics

Create an independent future package `part_ev_regression/`, using these files:

- `config.py`: locked science, counts, tolerances, resource and recipe contracts.
- `regression.py`: pure views, weighted fit, leave-one-out and fusion stage.
- `model.py`: native builder plus two explicit post-block insertions, inventory
  and whole-model deployment metadata.
- `precision.py`, `observations.py`: typed precision checks and bounded,
  explicitly scoped diagnostics; no blanket autocast exceptions.
- `runtime.py`, `restart.py`, `verification.py`: candidate-aware training and
  correctness checks; strict complete-state restore and replay.
- `benchmark.py`, `evidence.py`, `protocol.py`, `submission.py`, `engine.py`:
  independent evidence, lifecycle, training, evaluation and submission policy.
- `README.md`, `__init__.py`, matching `scripts/run_part_ev_regression.py`,
  `scripts/submit_part_ev_regression.py`, `sbatch/run_part_ev_regression.sh`,
  `sbatch/submit_part_ev_regression.sh` and focused tests under `tests/`.

Reuse read-only definitions from
[`part_ev_fullscale`](../part_ev_fullscale/),
[`part_ev_state_speed/model.py`](../part_ev_state_speed/model.py),
[`part_layerwise_screen/model.py`](../part_layerwise_screen/model.py),
[`part_ev_screen/precision.py`](../part_ev_screen/precision.py), and
[`part_ev_state_compare/identity.py`](identity.py) where their contracts match.
Use [`part_ev_class_hypothesis`](../part_ev_class_hypothesis/) as the closest
single-GH200 operational precedent, **not** an engine imported unchanged with
hard-coded hypothesis tasks/counts/precision names. Give candidate-specific
adapters their own package; never patch another package's globals at runtime.

The future builder supports `regression` and a disposable native `control`.
Preserve native state-dict names; add only
`mod.adaptive_regression.after4.*` / `after6.*`. Do not wrap native blocks under
new child prefixes or register old modules twice. Check alias-free inventory.
Each stage owns fourteen parameter tensors, twenty-eight new tensors total.
Respect actual PyTorch traversal: stage-owned rho comes first, followed by
child modules registered in order key_hidden, key_out, value_hidden, value_out,
weight_score, fusion, output (weight then bias for each biased linear). Native
parameters retain their original relative ordering, followed by after4 and
after6. Store the full ordered name/shape/dtype inventory and optimizer
parameter-name mapping; do not rely on a scalar count to authenticate a checkpoint.

Use a source-pinned ParticleTransformer subclass with the original forward
sequence and explicit insertions after zero-based block indices 3 and 5:

1. Native trimmer exactly once under its original no-grad semantics; capture
   its mask once. Preserve native order/selection, not a regression-specific trim.
2. Native embedding and pair encoder exactly once, with existing mask hooks,
   layerwise bias bindings, and native pair normalization/cache behavior.
3. Execute the original eight Block objects unchanged; insert H' after blocks
   4 and 6. State-EV's later state projections naturally consume updated H,
   while the physical pair stem remains shared and unchanged.
4. Original two class blocks, final norm and classifier once. Return ten logits,
   not softmax probabilities. Reject sparse/selected extra-pair interfaces.
5. In `finally`, clear layerwise pair binding and existing state pair cache on
   success and exception. Never consult cleared caches in checkpoint backward.

The installed pinned Weaver forward and
[`reference_metadata()`](../part_ev_fullscale/model.py) are the authority;
do not blindly copy an obsolete local approximation of attention arithmetic.
No native MHA/Block specialization or new forward-capture hook is required.

Public inference keeps `(points, features, vectors, mask) -> logits` and never
uses points as an extra feature. A candidate-owned optional `return_evidence`
keyword may return `(logits, small_detached_evidence)` for the one-GPU runtime;
both modes must execute the same core forward, not a second model evaluation.
Do not append observers or labels to forward inputs. Default outputs must include
both regression stages in deployment/reload, never silently export native-only.

## 8. Precision, health checks and cost inventory

### Precision and error policy

FP32 master parameters and the existing native GradScaler are mandatory.
Use the native scoped AMP helper for **both** outer autocast and `mod.use_amp`.
During training, key/value hidden/output linears, weight scorer and fusion
linear follow FP16 autocast. Nonlinear hidden GELUs follow their entering dtype;
all tanh bounds, norms, weights, lambda, sufficient statistics, fit, leverage,
innovations and fusion-feature construction run with autocast disabled in FP32.
The final bias-free `output` linears and correction/support multiplication run
in FP32, followed by the explicit native-dtype cast before residual addition.
FP32 evaluation disables AMP everywhere. Tiny math oracles use FP64, without
changing the scientific constants. TF32 is disabled; cuDNN benchmark is false.

Name the two FP32 linear exceptions explicitly in the precision inventory.
Their names are `mod.adaptive_regression.after4.output` and
`mod.adaptive_regression.after6.output`; all other new linears follow scoped AMP.
Audit actual operator outputs, including Gram/Cholesky/RHS/solves, and test
checkpoint recomputation under the same precision. Do not accept an all-FP32
training run as an AMP benchmark or a broad allow-any-dtype waiver.

Carry finite/bound/status health flags as small tensors. Consume them together
at the runtime's existing finite-loss synchronization before backward/optimizer
work, rather than a Python `.item()` after each solver operation. In the normal
Tensor-only API, invalid health must make logits nonfinite; never hide an error
behind finite native logits. Forward/solver failures are fatal, not AMP skips.
Use a fixed-size diagnostic record identifying stage and failed bound, not a
dump of all particle tensors. Nonfinite gradients from genuine loss-scale
overflow follow the unchanged scaler policy; nonfinite weights/state are fatal.

### Parameters

All normalizations are non-affine; the intercept is a constant, not a parameter.

| Per-stage component | Parameters |
| --- | ---: |
| Key 128->64->16, biased | 9,296 |
| Value 128->64->32, biased | 10,336 |
| Weight scorer 128->1, biased | 129 |
| Ridge rho | 1 |
| Fusion 100->128, biased | 12,928 |
| Output 128->128, bias-free | 16,384 |
| **Per stage / two stages** | **49,074 / 98,148** |
| **Full candidate** | **2,425,610** |

These are analytic counts for this specification. Preparation must construct
the model and verify exact tensor inventory/counts before freezing admission.
No 'close enough' count matching or unused padding parameters is allowed.

### Arithmetic and memory

Each stage uses 48,768 linear-layer multiply-accumulates per particle. At 128
particles, two stages contribute **24,969,216 linear forward FLOPs per jet**
under a two-FLOPs-per-MAC convention. This excludes nonlinearities, reductions,
fit/solve/backward and the entire native model; it is not the total model FLOPs
or a FLOP ratio to ParT. Report analytical solver costs alongside profiler gaps.

The fit costs scale as `O(N*17^2 + N*17*32 + 17^3)` per stage, including linear
in-N RHS/leverage work, rather than cubic in particle count. At B=512,N=128,
one FP32 phi is 25 MiB, normalized H is 32 MiB, and stacked solve RHS is about
5.31 MiB. Backward and other stages/native activations add to peak memory.
No new `[B,N,N,*]` expansion, per-receiver factorization, saved per-jet cache,
CPU solver offload or dataset-derived persistent artifact is intended.

Checkpointing recomputes the stage during backward. Benchmark real throughput,
solver-kernel latency and all live allocations; do not infer negligible overhead
from small matrices or estimate training as exactly three times forward FLOPs.

## 9. Correctness, gradients and numerical admission

Create focused future tests `test_part_ev_regression_{math,model,precision,
restart,protocol,benchmark,launcher}.py`. They must exercise actual production
helpers, with an independently coded tiny oracle, not duplicate the same faulty
formula on both sides. Local CPU evidence is not GH200 admission.

### Mathematical oracles

1. For N=1,2,3,7 and 17, compare analytic deleted predictions against explicit
   per-row refits in FP64 using a general solve and fixed full-fit weights/n/
   lambda. Compare Theta, leverage, p/e, fusion and all derivatives. Include
   distinct keys, identical keys, almost-collinear keys, extreme bounded scores,
   zero targets, non-prefix padding and both ridge endpoints.
2. Prove in fixtures that renormalizing after deletion gives a different answer;
   the oracle must not accidentally implement that alternative. Check the
   penalized intercept and the weighted square-root construction separately.
3. Verify the bound on Gram eigenvalues, condition, h and d, including saturated
   keys and low lambda. Check normalized solve residuals and Cholesky
   reconstruction against an independent FP64 calculation.
4. Use `gradcheck`/directional finite differences on tiny FP64 fixtures with
   nonzero output weights, including rho, scores, both view networks and source
   H. Check the partial derivative excluding the direct Y_i association while
   holding X/w/lambda fixed; separately prove total source-H gradients remain.
5. Include mixed padded/singleton batches in backward. Every new gradient must
   be finite, with invalid-position derivatives zero. This catches the masked
   square-root singularity. Losses must not rely only on sums of normalized
   features, which can vanish by construction.

### Integration and symmetry

- At zero output, compare candidate/native logits, shared gradients, RNG and
  trimmer advancement, initial state and BN state using real module ownership.
  Use [`identity.py`](identity.py): initial/restored tensors are exact; only
  registered FP32 BN running mean/variance receive the typed post-forward
  floating tolerance. Counts and other buffers are exact. No suffix-based waiver.
- Activate both output matrices and all eight native state outputs in fixtures.
  Verify gradients reach each regression stage, both view networks, row weights,
  rho, all native State-EV branches and independent layerwise bias heads.
- For fixed post-trim states/masks, branch outputs are permutation-equivariant
  to numerical tolerance and padded outputs are zero. Test full-model invariance
  in eval with trimming/dropout appropriately disabled for the oracle. Do not
  demand identical stochastic training paths under arbitrary input permutations.
- A branch's jet cannot change when unrelated jets are added/reordered in its
  batch. Test whole-model batch-composition invariance only in evaluation;
  native training BN intentionally couples examples. Changing N by zero padding
  must not change valid branch outputs beyond reduction tolerance.
- Test N=1,2,16,17,65,97,128 and ragged masks. Reject N=0 or >128. Cross native
  query-chunk boundaries; only the branch has linear-in-N fit storage.
- Compare checkpointed/uncheckpointed values and all active gradients in FP32
  and actual FP16 AMP. Alternate jet shapes and model instances, inject an
  exception after either insertion, and verify no previous-jet cache survives.
- Instrument exact native call counts: trimmer, embedding, pair encoder, each
  particle block, two class blocks and classifier. Regression must not repeat
  native BN, MHA or dropout. Check new FP32 exceptions and every sensitive dtype.

### Learning, failure and restart tests

Run a sixteen-successful-update learning probe on disposable weights with mixed
multiplicities. Check that initially zero output matrices move, key/value/fusion
updates become possible, gradients are finite and loss depends on the active
branch. Report each parameter's gradient/delta, including rho; a tiny rounded
scalar update is not proof of a dead branch if its gradient is demonstrably
nonzero in active probes. Do not require monotonic cross-entropy improvement.

Inject failed factorization status, wrong masks/counts, nonfinite valid states,
nonfinite coefficients, a false leverage denominator, missing candidate keys,
changed science hashes and failed data fetches. They must fail closed, not
produce 'passed' with native logits. Test that an AMP overflow skips parameter
and Lookahead advancement while attempt/input counters advance consistently;
then verify a finite next update. No invalid solver forward may be classified
as a harmless scaler overflow.

After the optimizer is populated, run reference/repeat/disk/resume-after-three
trials for seven updates crossing a Lookahead boundary and a small validation
boundary. Use identical stored raw batches and exact input fingerprints; restore
native RNG/trimmer before resumed model work. Compare complete model/optimizer/
scaler state, not just losses. Independently prove real ROOT train and validation
stream continuation by recreating loaders, replaying raw batches and checking
the next batch's hash. The fixture trial alone is not real-stream evidence.

### Predeclared tolerances

Use the elementwise rule `abs(a-b) <= atol + rtol*abs(b)` except where a stricter
absolute cap is stated. Nonfinite values always fail.

| Comparison | Bounds |
| --- | --- |
| Independent FP64 math outputs / gradients | rtol=1e-8, atol=1e-10 / rtol=1e-7, atol=1e-9 |
| FP32 deleted-fit outputs vs FP64 oracle | rtol=2e-4, atol=2e-5 |
| FP32 active equivalent model outputs / gradients | rtol=2e-4, atol=2e-5 / rtol=1e-3, atol=2e-4 |
| Zero-extension native identity outputs / gradients | rtol=1e-5, atol=1e-6 / rtol=1e-4, atol=1e-5 |
| AMP equivalent outputs / gradients | rtol=2e-3, atol=2e-3 / rtol=1e-2, atol=1e-3 |
| FP32 normalized solve/reconstruction residual | <=2e-5 |
| Immediate serialization, input/RNG/counters/skip/LR identities | Exact |
| Rolling floating model/optimizer/buffer state | error <= min(1e-4, 1e-5+1e-4*abs(reference)) |
| Rolling loss | error <= min(2e-4, 1e-4+1e-5*abs(reference)) |

For the solve residual use `||A*Theta-C||_F / (||A||_F*||Theta||_F+||C||_F+1e-12)`;
for Cholesky reconstruction use
`||L*L^T-A||_F / (||L||_F^2+||A||_F+1e-12)`.
Compare the FP32 solver to the oracle with **identical
projected inputs**, rather than conflating FP16 projection rounding with solve
error. For differentiating an independently refitted FP32 path, use the active
FP32 gradient bounds. Report absolute and normalized worst errors and tensor
paths, including low-magnitude gradients, not only aggregate cosine similarity.

These are conservative starting limits for a condition-bounded FP32 fit with
possible deleted-residual cancellation, not a promise of GPU determinism. Freeze
them before cluster measurements. Numerical trajectory differences may fit
their limits even when not bitwise equal; immediate restoration may not differ.
If a gate fails, collect component evidence. Do not remove equality checks
wholesale, widen tolerances automatically or silently enable a different kernel.
A revised numerical/scientific policy requires a new reviewed snapshot.

## 10. Full training and data contract

Use fresh seed 101 and the official 100M training pool, unchanged native 17
features, raw four-vectors, official wrap/mask preprocessing and 128-particle
capacity. True labels enter cross-entropy only. No observers, truth ancestry,
external data, pretraining or fitted per-class regression targets are added.

Preserve [`part_ev_fullscale/protocol.py`](../part_ev_fullscale/protocol.py),
[`optimizer.py`](../part_ev_fullscale/optimizer.py) and
[`data.py`](../part_ev_fullscale/data.py), with explicit layerwise/one-GPU
metadata overrides rather than inherited shared-bias/DDP descriptions:

- Global/local batch 512; one GH200, native BatchNorm, no DDP/SyncBatchNorm.
- 1,000,000 attempted updates, nominally 512M exposures. Count successful
  optimizer steps and AMP skips separately; do not silently add replacement
  attempts beyond the agreed budget.
- Native Ranger: Weaver RAdam, betas (0.95,0.999), epsilon 1e-5, zero weight
  decay; Lookahead k=6 successful steps and alpha=0.5. All new parameters,
  including rho, use that one optimizer and unchanged parameter ordering rules.
- LR starts at 1e-3; use the native zero-based `learning_rate` function. Decay
  milestones are reporting intervals 35..49; the first decay is one-based
  attempt 700,001, ending at 1e-5. No new warmup or per-module LR multiplier.
- Fifty checks, each after 20,000 attempted updates, on 1,280,000 validation
  events. Native continuous train and separate continuous validation streams;
  two workers per stream. Rebuilding iterators each check would change exposure.
- Actual FP16 native autocast/FP32 masters/GradScaler during training and full
  FP32 validation. No early stopping, EMA selection, smoothing, clipping or
  precision substitution. Startup AMP skips are logged, not hidden.

Use the existing strict ROOT reader and frozen train/val file inventory,
headers, content/preprocessing hashes. Do not call test-set inspection or open
test payloads even for benchmark sizing. Labels/class order are
`QCD,Hbb,Hcc,Hgg,H4q,Hqql,Zqq,Wqq,Tbqq,Tbl`; confirm against frozen YAML.

Training instrumentation logs a heartbeat every 100 attempts: attempted and
successful updates, loss, throughput, cumulative skips and last committed
check. Every 1,000 attempts report detached, bounded regression diagnostics:
lambda, score/weight ranges, leverage and denominator extrema, prediction and
innovation energies, correction/native norm ratios and stage gradient norms.
Use the existing forward's quantities, not a second stochastic forward. Detailed
spectra/view similarities may be collected on bounded probe samples only.
No adaptive training decisions or automatic penalties follow those diagnostics.

## 11. Restart, transactional validation and bounded retention

Save complete **latest training state**, not best weights, every 1,000 attempts,
before/after validation and on cooperative stop at a complete attempt boundary.
The payload includes:

- Whole native/candidate state dict, including native BN and both rho values.
- Full Ranger inner moments/cache, ordered slow weights and Lookahead counter;
  GradScaler state, attempted/successful/skipped counts and LR position.
- Python, NumPy, CPU/CUDA Torch RNG and native trimmer Python `_counter` state;
  declared precision/kernel/runtime policy, named module training flags and the
  scoped native `use_amp` setting outside any active precision context.
- Consumed train and **committed** validation batch counts; validated checks,
  first-best check/accuracy, selected immutable weight path/hash and timers.
- Campaign/science/source/data/runtime/task identities and checkpoint schema.

There is no regression fit or per-jet history to serialize. Reject missing/
extra stage keys, changed layer placement/dimensions and mismatched recipe or
runtime instead of loading native tensors permissively. Actual serialization
roundtrips include slow weights and all counters, not only model weights.
Record phase explicitly as `train`, `validation_pending` or `complete`.
Validate the complete mode-name inventory on restore; do not infer all modes
from one parent flag. Restore modes/RNG after loader reconstruction/replay, then
make the next phase's intentional train/eval transition exactly once.

Retain two complete restart generations plus one temporary write. A durable
atomic pointer identifies latest and previous; write/fsync/verify a new payload
before switching the pointer. On recovery validate latest, and use previous
only through an explicit audited fallback if latest is corrupt. Never reset a
partial run to step zero. No automatic training resubmission is authorized.

Validation is transactional: the pre-validation restart records its starting
cursor. Write a new selected checkpoint and check metadata as owned pending
artifacts; commit them with the post-validation restart/pointer and a small
transaction manifest. Only committed checks count. Resume reconciles any
pending transaction against hashes; an interrupted check replays from its last
committed validation cursor, not a guessed partial cursor. Do not append a
different check result over an apparently committed one without reconciliation.

Keep selected weights referenced by either retained restart plus a pending
selection and final `best_model_val.pt`: budget four weight files. Reclaim only
owned, unreferenced generations after a durable commit and reference audit.
Do not keep fifty copies by default or delete a selected file still needed by
the previous restart. Test crashes at every publication/reclamation boundary.
This is a candidate-owned retention adaptation; do not change older engines.

On restart, reconstruct unchanged loaders and replay consumed raw train/val
batches without forward, backward or optimizer calls; then restore saved model
RNG/trimmer state. Count replay against the new allocation. Do not serialize
ROOT batches or loader prefetch queues as a persistent dataset cache. Prove the
next-batch identity with the real stream before admitting this restart strategy.

Use a 900-second cooperative warning for GPU phases; poll a stop flag at least
once per complete attempt and during bounded validation/replay chunks. Flush
safe state before exit. Incomplete orderly stops return nonzero (e.g. 75), so
`afterok` evaluation cannot start. A one-long-allocation request is the default;
there are no implicit three-day chains or unlimited retries. Explicit resume
first reconciles terminal accounting for old train/evaluate/report jobs and
creates a new dependent tail without an overlapping training copy.

Completion requires exactly 1M attempted updates and fifty committed checks,
finite complete state, successful/skipped accounting, native Lookahead position,
and a consistent first-best checkpoint/hash before writing `training_complete`.

## 12. Tigris workflow and immutable authority

Future output root: `checkpoints/part_ev_regression/<unique-tag>/` with a frozen
`source/`, `source_manifest.json`, `launch.json`, prepared `campaign.json`, raw
evidence, benchmark summary, submission journals and separate `production/`.
Use candidate run ID `ADAPTIVE_REGRESSION_STATE_EV_LAYERWISE`, seed 101.
Default full-production task inventory contains **only that candidate**.
The disposable native model used to verify/measure the benchmark is not
permission to train a full control.

Planned public modes:

- `plan`: read-only science/data-path/source/resource/storage preview, expected
  number of full trainings and current source-dirty status; no files/jobs.
- `benchmark`: snapshot -> CPU prepare -> GPU evidence -> CPU summary only.
- `pipeline --reviewed`: the same chain plus an authorized admission/dispatch
  controller that automatically submits production after a genuine pass.
- `review` / `status`: read-only evidence/Slurm/check/cursor/progress views.
- `dispatch --reviewed`: authenticate existing admitted evidence and submit
  exactly the already authorized production task inventory.
- `resume --reviewed`: explicit same-campaign terminal-job recovery, not a new
  experiment, control request, reset or permission for an overlapping copy.

Status reads committed metadata and bounded logs, not checkpoint payloads or
datasets. Show the last logged attempt, stale-log age and progress through the
next 20k training interval. A reached training boundary with an uncommitted
check means validation pending/running, not a completed validation. Do not
invent a live validation percentage; any throughput-based ETA excludes queue,
replay and stalls and is labeled accordingly.

The intended dependencies are:

```text
prepare --afterok--> benchmark --afterany--> summary
summary --afterok--> dispatch
dispatch submits: candidate train --afterok--> full-5M validation --afterok--> report
```

Summary may run after failure to explain missing evidence but must return
nonzero when admission fails. Dispatch rederives the decision from raw hashed
records; a `passed: true` JSON field or Slurm completion by itself is insufficient.
Persist benchmark/campaign identities and `authorizes_training` separately.
All production workers recheck the frozen plan before model/data work.

Resource baseline: Linux aarch64, partition `tigris`, account explicitly
validated (existing default `reu-aisocial`), one visible `gh200`, 12 CPUs,
128 GiB host RAM, two loader workers, four Torch/OMP/MKL threads and
OPENBLAS_NUM_THREADS=1. No distributed launch, inherited NCCL overrides or
multi-GPU local-batch scaling. Use the existing interpreter
`/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python`; never install
or update it automatically. Authenticate its resolved path, package inventory,
pinned Weaver source and actual GPU/driver/CUDA/matmul policy during admission.

Preparation: 2h CPU/8 CPUs/64 GiB. Benchmark: 5h30m/one GH200/12 CPUs/128 GiB,
with a 5h internal work deadline. Summary: 15m CPU/2 CPUs/4 GiB. Dispatch: 30m
CPU/2 CPUs/4 GiB. Report: 1h CPU/2 CPUs/8 GiB. Train/evaluate walltimes are
measured, not fixed here. CPU phases receive no inappropriate GPU stop signal.
These are planned requests; query live partition/account/QoS limits and validate
requests with Slurm before submission rather than treating them as guaranteed.

Archive a clean committed source tree; reject uncommitted relevant executable
changes, symlinks/path traversal and missing required tracked files. Exclude
`.git`, environments, data, checkpoints and mutable caches. Inventory every
frozen source file; write no bytecode into it. Launch workers with snapshot-only
imports, verifying `__file__` ownership, canonical output location and recorded
interpreter rather than the live checkout. Later pushes/pulls must not affect
already queued workers. Candidate scientific identity covers model/math/config/
precision/optimizer/data/metrics and runtime adapters, not arbitrary unrelated
documentation edits in another checkout.

Stabilize distribution inventory using explicit interpreter purelib/platlib
roots, as in the newer single-GH200 protocol; optimizer imports adding vendored
paths must not masquerade as installed-package changes. Do not waive a real
library/source/environment change. No selected C++ backend is needed here.

Use owned submission locks and durable **unknown intent before sbatch** journals,
then record only a strictly parsed job ID. Reconcile ambiguous/partial submissions
against Slurm; never blindly retry. Sanitize inherited submission options and
stale rank/CUDA overrides before submission, while retaining the actual allocated
CUDA visibility inside the worker. No cancellation, mutation or cross-model
dependency involving older campaigns is authorized. An optional comparison path
is read-only and cannot add a full training without a new explicit task choice.

## 13. Benchmark coverage, admission and measured walltimes

### Evidence phases

Preparation authenticates train/val data, reference/runtime identity, complete
parameter inventory and exact shared initialization. It checks solver/autograd
API capability in the actual installed interpreter, not a guessed PyTorch minor
version or an API page from a different release. No GPU speed claim is made on
the login node. CPU mathematical/unit tests may precede queued benchmarking.

The one-GH200 benchmark runs candidate and disposable native reference
sequentially, never both resident while recording peaks. Use independent fresh
models for correctness, timing and perturbation probes; benchmark training never
becomes a production initialization. Collect:

1. All Section 9 identities, active correctness/gradient coverage, failure
   injection, FP32/AMP precision and pure-stage checkpoint equivalence on the
   actual GPU. Include both solved stages, not only zero-initialized outputs.
2. Complete seven-update restart trials plus real ROOT train/val replay hashes.
   Run candidate learning probes from fresh state; record exact tested policies.
3. Real continuous-stream training: 20 warmup attempts, **4,200 measured**,
   windows `[1000,1000,1000,1000,200]`, batch 512, native trimming, logging and
   the same health/diagnostic cadence as production. Record cold fetch and
   per-window host/GPU timing, actual attempts, skips and scaler/Lookahead state.
4. Full-128, batch-512 training stress: ten warmup and forty measured attempts,
   including optimizer/backward and activated stages. Do not use trimmed lengths
   to certify worst-case memory. Restore native trimmer policy afterward.
5. FP32 end-to-end 128k-event streaming validation, batch 512, with metric time
   separated; full-128 FP32 validation stress at batch 512.
6. Whole-model FP32 inference at full N=128: batch 256 throughput, ten warmup
   plus twenty measured forwards; batch-one latency, ten warmup plus one hundred
   forwards. Include the fit, native backbone and classification head.
7. Complete restart CPU-transfer/write/read/strict-restore and selected-weight
   write/load timings, file sizes/hashes and actual retention-transaction probes.
8. One real finite 100k-event validation-file pass with workers=0, including first
   fetch, prediction write/read costs and identity. Time CPU merge/metrics on a
   bounded synthetic 5M-logit fixture, not independent test data.
9. Short profiler samples for native, views, statistics, Cholesky/solve,
   leverage/exclusion, fusion, backward and optimizer. Retain summarized stage
   times only. Profile an active candidate and label recomputation costs; missing
   mandatory scopes fail evidence validation.

Measure allocated and reserved GPU peaks after resets/synchronization, plus
process-tree host peak and available allocation memory. GPU requirement: both
allocated and reserved peaks <=90% of reported physical memory; host peak <=90%
of the job's requested host memory. Unified GH200 memory is not permission for
unreported offload/paging. Admission also requires finite state, passing tests,
complete coverage, nonzero settled learning, and <5% skips over measured windows;
settled short restart trials must have identical skip decisions and no skips.
Log startup skips separately. Sustained repeated overflow requires diagnosis.

Evidence includes schema/science/source/data/runtime hashes, both architecture
counts, observation coverage, all measured windows, precision traces, worst
tensor errors, restart identities, memory, I/O and raw records. CPU summary
recomputes gates and projections. Missing, timed-out, corrupted or mismatched
records block production. Correctness diagnostics cannot authorize their own
tolerance revision. No automatic smaller batch, shorter stream sample, rank
reduction, extra truncation, CPU solve or disabled branch to obtain a pass.

### Walltime calculation

For the candidate, let s be the slowest valid measured window seconds per
attempt, V the 128k validation end-to-end seconds, W the complete restart write
time including transfer/hash/transaction, B the selected-weight write cost,
and C the measured cold startup. Initial conservative projection:

```text
T_train = 1_000_000*s + 50*10*V + 1_102*W + 51*B + C
hours_train = ceil(1.30*T_train/3600)
```

The restart count allows periodic, pre/post-check and final writes; the weight
count allows every check to improve. Record any diagnostic/I/O work already
included in s/V and use the conservative decomposition without hiding or
subtracting unspecified overhead. Production retention reduces accumulated
space, not these write-time allowances. Queue wait and future replay are not
included; report those exclusions.

For final evaluation use the slower of scaled 128k forward/read timing (metric
time removed) and fifty real finite-file processing timings, then add measured
prediction write/read, selected-weight load, 5M merge/metrics and the 30% margin.
Do not count the same metric pass twice. Print training-only, validation, write,
evaluation, walltime and allocated-GPU-hour estimates separately.

Proposed review ceilings are 480h training and 24h evaluation; the future
reviewed pipeline request freezes the user's actual ceilings, additionally
bounded by live Tigris/account/QoS limits. If the measured
recommendation exceeds a ceiling, **stop before production** and request a
separately reviewed resource/design/recovery decision. Do not clamp a larger
estimate to 20 days, substitute a shorter schedule or automatically segment it.
Dispatch reruns live-resource, source, evidence, runtime and owned-storage checks.

## 14. Comparisons and ablations: optional additional training

Default pipeline submits one full candidate only. A reference built for
disposable correctness/timing is not a production task. Reports may show an
explicitly supplied completed GH200 LW State-EV reference after auditing its
input/schedule/seed/precision/BN/selection identities. A historical SPORC curve
may be contextual but must be labeled execution-unmatched. Missing matched
control evidence limits the scientific claim; it need not block an otherwise
admitted candidate or trigger an unrequested control training.

The following are proposed **separately authorized** experiments, not automatic
arrays or gates silently multiplying production usage:

1. Native full LW State-EV on the same GH200 regime if a compatible completed
   reference cannot be authenticated; then repeated matched seeds for finalists.
2. In-fit rather than deleted prediction: replace p by f and e by Y-f, retaining
   the rest of the architecture/fit/features. Same parameter count; isolates
   the contribution of direct row exclusion without changing labels or exposure.
3. Intercept-only weighted deleted ridge mean: remove the 16-dimensional key
   network/design channels. Tests learned cross-feature relationships against
   a simpler within-jet statistic; disclose its lower capacity/cost.
4. A genuine parameter-/compute-matched local residual MLP control and a native
   capacity control, designed and counted explicitly before those runs. All
   parameters must participate; no unused tensors to manufacture equal counts.
5. Uniform row weights, fixed lambda, one insertion, or alternate fit dimension
   as individually identified ablations, not an undeclared search within seed 101.

On already trained validation checkpoints, disable corrections or permute key/
value associations within jets as bounded sensitivity diagnostics. These are
distribution-shifted interventions, not replacement matched training controls
or evidence of preserved physical labels under particle corruption. Document
which tensors are changed, keep labels unchanged and do not tune a deployment
intervention from the independent test set.

Better accuracy alone does not establish that deleted regression is responsible.
Report whether the advantage survives simpler-statistic/local-capacity controls,
which classes benefit/regress, and the extra compute/exposure. Do not select the
most favorable ablation, working point or reference after inspecting test results.

## 15. Storage, evaluation and reporting

### Owned persistent storage

Use existing data and environment; create no ROOT copy, event embedding bank,
particle-fit cache, teacher targets or retained full profiler trace. Bound
benchmark probes to 2 GiB and frozen source/manifests to 256 MiB (otherwise
recompute the reviewed budget). Budget one candidate's production bytes as:

```text
owned_production(P_model) = 4*(8*P_model + 1 MiB)     # selected/pending/final weights
                          + 3*(24*P_model + 16 MiB) # two restarts + atomic temporary
                          + 5_000_000*48            # FP32 ten logits + int64 label
                          + 256 MiB                 # bounded logs/diagnostics
                          + 64 MiB                  # metadata / chunk write scratch
owned_total = owned_production(2_425_610) + 2 GiB + 256 MiB
```

Initial total is approximately **3.07 GiB**, plus the existing shared 4-GiB
free-space reserve: about **7.07 GiB** before subtracting owned committed bytes.
These are conservative planning estimates, not observed serialization sizes;
benchmark actual full-state sizes, source size and transaction high-water mark.
Increase the declared budget and recheck admission if measurements exceed it.
Do not grow a metadata/profiler log without a bound or claim byte-level guarantees
for compressed predictions before measuring worst-case files.

Hard-gate this campaign's remaining owned budget plus the 4-GiB reserve. Treat
other campaigns' speculative future reservations as advisory, consistent with
the requested storage policy; warn about concurrent writers. A malformed foreign
reservation cannot change this candidate's science or authorize deleting it.
Check space before writes and stop safely on disk errors; never delete old
campaigns, environments or data automatically. Reclamation is limited to proven
unreferenced artifacts in this new campaign under Section 11's rules.

### Selection and full validation

Select the highest training-time validation accuracy, retaining the first tie;
all fifty checks must finish. AUC and rejection accompany that same checkpoint,
not independently selected per metric or signal. Compare curves at identical
attempt cutoffs and report both attempted and successful progress.

Final full validation uses all fifty 100k-event files in the official balanced
5M validation population, strict finite readers with workers=0, FP32 inference,
and frozen selected checkpoint/campaign hashes. Write resumable per-file ten-logit
predictions and labels with sidecars recording file/data/model/source identities,
counts and payload hashes. Authenticate existing chunks before skipping them;
changed identity or corrupt content is not a completed chunk. Retain chunk
files once, not both permanent chunks and another merged copy. CPU merge scratch
is transient host memory accounted for in the benchmark, not a second dataset.

Use existing declared working points and tie conventions. For each signal s,
rank by `logit_s-logit_QCD`, equivalent to `p_s/(p_s+p_QCD)`, and report R50
where defined plus the other declared operating points. Save target/achieved
efficiencies, thresholds, signal/QCD totals and passing counts. Relative rejection
change is `100*(R_candidate/R_reference-1)`, with undefined cases explicit.
Zero passing backgrounds do not establish a precise infinite rejection.

Report accuracy, macro OVO/OVR AUC, confusion patterns, all class-wise working
points including regressions, and appropriate counting intervals/limits. Explain
that conditional binomial intervals omit signal-threshold uncertainty; any paired
bootstrap must preserve common-event structure and have a frozen analysis policy.
Do not present a few rare-tail passing-count changes as a precise large gain.

Full-5M validation overlaps checkpoint selection and is **not independent test**.
The independent 20M test set remains unopened during preparation, benchmarking,
architecture, hyperparameter, checkpoint and finalist selection. Only a separate
explicitly authorized evaluation after freezing finalists, seeds and metric code
may use it. Never report validation maxima as final test accuracy.

The report is candidate-only if no authenticated comparator was supplied; print
'comparison unavailable' rather than guessing a donor. Include exact architecture,
parameter inventory, complete step/check budget, hashes, platform/BN/precision,
selected check, full metric population, runtime and skip accounting, storage
high-water mark and all caveats. GPU-hours from allocated elapsed time are distinct
from training timer hours, and warmup/queue/replay must not be silently conflated.

## 16. Implementation order and acceptance checklist

1. Freeze the math/config/counts and independently derive/test row deletion,
   condition bounds, mask handling and square-root gradients on CPU FP64.
2. Implement the pure stage, failure flags and independent refit oracle; prove
   active gradients, singleton behavior and permutation/padding contracts.
3. Integrate two post-block stages using native objects, preserving shared
   identity, state keys, call/RNG order, AMP and exception/cache cleanup.
4. Add exact inventory, deployment reload, pure-stage checkpoints, learning
   probes, complete restart transactions/retention and real-stream replay tests.
5. Implement the independent runtime, benchmark/evidence and bounded evaluation
   adaptations. Do not reuse a hard-coded paired engine as a candidate-only one.
6. Implement frozen-source launch, read-only planning/status, durable journals,
   reviewed pipeline/dispatch/resume, storage/resource gates and negative tests.
7. Run focused local tests and shell syntax checks. Exercise fake-Slurm tests
   for failed preparation, failed/missing benchmark evidence, timeout, ambiguous
   submit response, over-limit walltime, low disk, repeated dispatch, interrupted
   validation and concurrent resume. Verify no unintended extra full training.
8. Only then document real queue commands and declare the benchmark launcher
   queue-ready. A passing GH200 benchmark, freshly authenticated admission and
   explicit pipeline authority are still required before automatic production.

Outstanding uncertainties are empirical: useful learned representations,
classification/rejection gains, solver/kernel behavior in the installed Tigris
runtime, measured time/memory/I/O and control availability. They are not permission
to leave the primary mathematics, lifecycle or failure policy ambiguous. Any
material scientific change creates a new version/snapshot and is disclosed.
