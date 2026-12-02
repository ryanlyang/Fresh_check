# Multiple learned modes per class on full LW State-EV

Recorded: 2026-11-29. **Full implementation specification. Implemented 2026-11-30
in [part_ev_modes](../part_ev_modes/README.md), with isolated SPORC benchmark and
benchmark-gated production launchers. Actual two-A100 admission remains pending.
This document submits or authorizes no jobs.**
This develops Candidate E in the [five-direction overview](FIVE_NEXT_STATE_EV_DIRECTIONS.md).

**Platform revision, 2026-11-30: target SPORC (`sporcsubmit`), partition `tier3`.**
Use two same-node A100s for benchmark/training and one A100 for final evaluation.
The later implementation should provide benchmarks, explicitly reviewed automatic
production dispatch after admission, full training, evaluation, reporting and
explicit recovery. The classifier equations, parameter count and global training
schedule below are unchanged; the runtime must now support DDP/SyncBatchNorm.
No cross-cluster race or three-day job chain is requested. Current jobs and
frozen campaigns, including the separate Tigris methods, stay intact.

The objective is better final accuracy and signal-versus-QCD rejection over
full noncompact all-eight LW State-EV, with a small measured inference cost.
This is a performance-focused first experiment, not a guaranteed improvement
or an established optimum for prototype count/normalization/temperature.

## 1. Scientific question and prior-art boundaries

One physical class can contain jets with different visible structures, momenta
and constituent composition. Our current network can already represent several
such modes: ordinary CE with an affine classifier does **not** force every class
to be unimodal in its learned feature distribution.

The question is whether making several class representatives explicit in the
decision rule helps the backbone organize/use that variation. A jet can support
one class through different representatives rather than through one final
weight direction alone. These are learned discriminative modes, not known
decay categories, physical latent labels or separately trained classifiers.

[SoftTriple](https://arxiv.org/abs/1909.05235) motivates multiple learned class
centres in fine-grained recognition. We do **not** copy its full loss: our
log-mean-exp scorer, ordinary multiclass CE, bounded scale and no margin/centre
regularizer are a different proposed jet-classification experiment. Its results
do not establish JetClass gains or the novelty of this application.

This is the lowest-cost classifier-focused proposal among the five, and the
off-the-shelf multi-prototype concept has a weaker novelty claim. Research
value must come from controlled, reproducible accuracy/rejection improvements,
evidence that multiple modes matter, and measured tradeoffs on a strong base.
Interesting clusters or a new name for a standard head are not sufficient.

## 2. Unchanged reference and locked first design

Use [`build_model('state_layerwise', ...)`](model.py): eight width-128 particle
blocks and native eight-head attention, ordinary EV and width-32 State-EV in
**all eight**, standard relations/shared width-64 pair stem, independent
layerwise bias heads, and both original class-attention blocks/final norm.
Preserve native preprocessing, 128-particle capacity, trimming, dropout,
residual/head scales and same-math State-EV optimizations.

Replace **only** the final affine `128 -> 10` classifier. Do not retain it as
a parallel residual route or append a projection/MLP to the feature body.
No early particle/state computation is compacted, bypassed or replaced.

The complete reference has **2,327,462 parameters**, including 1,290 in that
affine head. Its unchanged feature body therefore has **2,326,172** parameters.
Historical 86.3151% was training-time validation using two A100s/SyncBN, not
an independent test or an automatically authenticated matched control. Reuse
requires the complete source/data/runtime/selection audit in Section 17.

| Decision | Locked first version |
| --- | --- |
| Representation | Original normalized native class vector z, width 128 |
| Classes / class order | Ten, pinned to official label order |
| Modes per class | Four, forty prototypes total, width 128 |
| Input/prototype directions | Guarded L2 normalization with epsilon `1e-6` |
| Similarity | Cosine, no extra embedding/projector or mode-specific bias |
| Scale | One learned global `1 + 63*sigmoid(raw_scale)`, initialized to 16 |
| Class aggregation | `logsumexp(mode_scores)-log(4)` |
| Class biases | Ten free biases, initialized zero, added after aggregation |
| Loss | One ordinary ten-class CE |
| Initialization | Distinct within-class orthonormal directions from isolated CPU RNG/QR |
| Forward precision | Whole new head FP32 in AMP training and inference |
| New dropout/margin/regularizer | None |
| Prototype updates | Original Ranger; normalize in forward only, no post-step projection |
| Auxiliary teacher/cache | None |
| New head / complete candidate | **5,131 / 2,331,303 parameters** |
| Net addition versus reference | **3,841 parameters**, about 0.165% |

This is separate from class-hypothesis queries, selective depth routing,
coordinated transport, decay combinations, selected relations, workspace,
experts, multiscale processing, masking, compaction, support aggregation and
pair memory. Do not stack these first arms or silently add an affine fallback.

## 3. Exact representation, shapes and class semantics

Let B be jets, C=10, K=4, D=128. Obtain
`z = native_final_norm(native_class_token).squeeze(0)` after the original two
class-attention blocks, exactly where the native affine fc receives its input.
It is not H8 mean pooling, an earlier class token or a new LN/projection.

| Tensor | Shape |
| --- | --- |
| Native class representation z | `[B,128]` |
| Raw learned prototype bank P | `[10,4,128]` |
| Normalized u / v | `[B,128]` / `[10,4,128]` |
| Raw scale | Scalar |
| Class biases | `[10]` |
| Prototype similarities/scores/responsibilities | `[B,10,4]` |
| Class logits/probabilities | `[B,10]` |

Pin label order:
`QCD, Hbb, Hcc, Hgg, H4q, Hqql, Zqq, Wqq, Tbqq, Tbl`.
Flatten prototypes as `class*K+mode`, then reshape the forty dot products
back to `[B,C,K]`. Never interchange mode and class axes or normalize all
forty scores and report them as forty supervised classes.

Every jet evaluates all ten classes and all four modes of each class. True
labels, sample IDs, filenames/process names, observers, prong labels and
training iteration never choose a forward mode. Labels enter CE only. Mode
indices are arbitrary within a class and receive no assigned physical meaning.

## 4. Guarded, differentiable direction normalization

Mathematically define `N_eps(x)=x/max(norm2(x),eps)`, eps=1e-6. This is ordinary
unit-direction normalization above the guard, and finite below it. Preserve
FP64 for component math oracles; use FP32 for actual head computation.

Use a max-rescaled realization to avoid avoidable squared-norm overflow and
the undefined backward of a raw square root at zero:

```text
a = max(max_d(abs(x_d)), eps)                 # per vector, keep dimension
t = x/a
q = sum_d t_d^2
d = sqrt(max(q, (eps/a)^2))                   # floor BEFORE sqrt
N_eps(x) = t/d
```

This is the same mathematical normalization, not a new learned norm. For x=0,
a=eps and d=1, so output zero and its derivative are finite. For very large
finite x the rescaled t is bounded; when `(eps/a)^2` underflows, q is already
at least one. No `sqrt(0)` in an unused differentiable branch.

Gradients through a/t/d stay attached. Don't detach norms, normalize prototypes
under `no_grad`, use `.data` copies or replace the guarded formula with additive
sqrt epsilon without identifying a different model. Positive scaling invariance
holds above the guard, not within its deliberately linear small-norm region.

Allow zero/near-zero feature vectors through this finite definition; count
guard activity and diagnose collapse. Production prototype vectors, by contrast,
must remain finite and strictly above the epsilon norm guard. A degenerate
learned prototype fails health/admission or stops at a complete-state boundary;
it is not silently reinitialized, clipped or accepted as a meaningless zero
centre. Unit tests can still exercise the primitive at zero independently.
Determine guard activity from the rescaled quantities, not a second unstable
squared norm. Use a max-rescaled log-radius for extreme-range norm diagnostics
if an ordinary recorded radius would overflow.

## 5. Exact four-mode scoring and ten-class loss

Let a be the learned scalar and b the ten class biases:

```text
u_b = N_eps(fp32(z_b))
v_ck = N_eps(P_ck)
scale = 1 + 63*sigmoid(a)
similarity_bck = dot(u_b, v_ck)
s_bck = scale * similarity_bck
logit_bc = logsumexp_k(s_bck) - log(4) + b_c
loss = original_ten_class_cross_entropy(logits, labels)
```

Initialize a to `log(15/48)`, giving scale 16 up to FP32 rounding. Sigmoid
gives a positive bounded scale, nominally between 1 and 64; finite precision
can reach those endpoints. Do not use a clipped free scalar, hard temperature
schedule, per-class scale or second within-class temperature in the first arm.
The shared scale controls both mode selectivity and class confidence; this
coupling is a deliberate limitation to monitor, not an extra hidden parameter.

Compute the small cosine GEMM, scale, logsumexp and biases in FP32 with
autocast explicitly disabled. Return ten logits, not probabilities. No angular
margin, contrastive/triplet loss, centre loss, label smoothing, prototype
separation, equal-use penalty, mode prior learning or distillation is added.

Class biases are added **after** mode aggregation and are not multiplied by
scale. Their common shift is unidentifiable under CE, as with the native
affine biases; retain the conventional ten-bias layout and count it honestly.
No per-mode bias silently changes the equal prior over four alternatives.

### Why the aggregation matters

Log-mean-exp is a smooth alternative-evidence rule. It is not a mean of cosine
scores, a hard winner, an average of four separately normalized classifiers,
or SoftTriple's responsibility-weighted mean similarity. Those define different
functions/gradients. For equal four-mode counts, subtracting log(4) is just a
common offset across classes: it **does not itself improve CE or predictions**.
It records the mean-mixture convention and makes mode-duplication tests clear.

Equal mixture prior does not impose equal empirical mode occupancy. Data can
favor some modes much more often. No batch-balanced assignments or mode-count
adaptation is used. Treating responsibilities as truth labels would be wrong.

## 6. Responsibilities, gradients and useful analytic limits

For diagnostics, define `r_bck=softmax_k(s_bck)`. It is conditional on the class
hypothesis, independent of its additive bias. Class probability remains
`p_bc=softmax_c(logit_bc)`.

For one example, CE gives:

```text
dL/ds_ck = (p_c - 1[y=c]) * r_ck
```

Thus a supported mode gets a stronger update without hard assignment. Negative
classes also update in proportion to their responsibilities. Rare modes can
starve or collapse; orthogonal initialization does not prevent that during
training. No guarantee of one semantically distinct cluster per prototype.

Analytic tests must include:

- K=1 exactly reduces to the corresponding single-prototype cosine head.
- Four identical prototypes within each class give the same class logits as
  one, not an extra log(4) advantage.
- Duplicating every prototype and changing K accordingly leaves logits and
  class probabilities unchanged; gradients to duplicate copies sum correctly.
- `max_k(s_ck)-log(K) <= logit_c-b_c <= max_k(s_ck)`.
- Averaging s before aggregation collapses to a linear mean direction and
  must not pass as this model.
- Mode permutation within any class leaves logits unchanged; joint class/
  bias/label reindexing permutes output semantics correctly.
- Above the guard, loss is invariant to positive raw-prototype/feature scaling,
  and head gradients are tangential to those raw vector directions.

An equivalent joint diagnostic distribution over forty latent alternatives
uses weights `exp(s_ck+b_c-log(K))`; summing its probabilities over modes gives
the ten-class probabilities. This equivalence never authorizes a forty-way
CE label, label-selected prototype, or mode-target sampling during training.

## 7. What changes relative to the affine classifier

This is a **replacement**, not an identity-initialized additive branch. Initial
logits/CE/classification gradients need not match native. Test the unchanged
feature path separately instead of weakening head-parity tests until they pass.

Native z is already after affine LayerNorm, but its length need not be constant
once norm weights/biases learn. L2 normalization discards that magnitude. Unit
prototype directions with one global scale also remove independent affine-row
norms. Multiple directions add flexibility in one way while imposing restrictions
in others; this head is not a strict superset of the original affine classifier.

The essential single-prototype control separates normalization/scale/scoring
precision from actual multimode benefit. If magnitude removal is harmful, a
magnitude-preserving or affine-residual variant is a **separate reviewed design**,
not a silent repair to this first classifier. No extra norm feature is appended.

## 8. Reproducible distinct initialization and raw optimizer state

Build the entire native model **including its original fc first**, so all
native initialization draws remain unchanged. In the pinned transformer the
class token is initialized after fc construction; skipping the old fc during
construction would shift supposedly unchanged initialization. Only afterward
replace that head using isolated new initialization.

For each class c, use a versioned semantic CPU RNG seed from
`(seed, four-mode-cosine-v1, class_index)`. Draw a float64 Gaussian matrix
`A_c[128,4]`. Compute reduced CPU QR, `A_c=Q_c R_c`, choose signs so each R
diagonal is positive, and set the four raw prototype rows to those columns
transposed and cast to FP32. Reject nonfinite/rank-deficient initialization,
not an arbitrary number of hidden resampling attempts.
Require absolute R diagonals above `1e-8`, FP64 Gram error below `1e-10` before
casting, and maximum Gram error below `1e-6` after the FP32 cast.

This gives unit, mutually orthogonal within-class directions at initialization,
with independent classes and no data/labels used for fitting. Save protocol,
seed/hash and expected initial Gram error. Orthogonality is **initialization
only**, not a constraint or regularizer after training starts. Biases are zero;
raw scale uses the formula above. Do not initialize four identical modes or
copy a trained model/centroid bank from another campaign.

Use local generators or an isolated CPU RNG scope and verify native global
Python/NumPy/Torch/CUDA RNG states are untouched. QR is CPU float64 preparation,
not an FP64 forward/CPU offload path in deployment. Record the actual frozen
Torch/runtime source and initialization hash. Normalization/forward remain FP32.

For the two-rank runtime, use the common model-construction seed 101 and make
rank zero's initialized model/buffers/raw prototype bank authoritative through
broadcast **before Ranger construction**. Do not independently accept different
CPU QR results as matched initialization. Preserve the native initialization RNG
contract, then reset stochastic streams to `101+rank` after loader setup.

Ranger optimizes **raw** prototype vectors, class biases and raw scale with all
backbone parameters. Normalize only in forward. No post-step in-place unit
projection, whitening, reseeding, orthogonalization or modified Lookahead/moments.
Raw radii can drift even though directions determine predictions, affecting
angular update sizes; report them rather than pretending optimization is
Riemannian or altering learning rate automatically. Save fast and slow raw
vectors, not only their normalized directions.

## 9. Minimal native integration, precision and graph lifetime

Create an independent `part_ev_modes` package and a classifier module replacing
the asserted single biased native `128 -> 10` affine head at `model.mod.fc`.
Use the native full forward; no particle/class Block rewrite or live feature
capture is required. Keep `for_inference=False` and the original logits API.

The native forward calls fc inside its AMP context. The new head explicitly
disables autocast and converts z to FP32 before scoring; all prototype/norm/
scale/logsumexp/bias operations are FP32. Original feature-body AMP stays
untouched. The native control keeps its original affine GEMM policy; casting
its resulting logits to FP32 does not turn that GEMM into FP32. Disclose this
head-precision difference and use the single-mode/optional FP32-affine control
when attributing a tiny gain.

Preserve the four-input loader interface and the matching trimmer/pair bindings.
Reject empty jets and unsupported alternate feature-only/selected/sparse or
probability-export modes; no hidden softmax, native-only fallback or teacher.
No sample metadata beyond z enters the head.
Preserve the wrapper attributes that select native pair-cache cleanup. A new
study/run tag is separate from native `architecture` strings used by its
`finally` path; don't rename those strings and accidentally disable cleanup.

Keep the three new parameter names/order explicit, e.g.
`mod.fc.prototypes`, `mod.fc.class_bias`, `mod.fc.raw_scale`. Remove the old
fc weights/bias entirely from active modules, state_dict and optimizer; do
not retain a dead classifier to inflate the parameter count. Preserve the
relative ordering of all unchanged body parameters and audit full membership.

No detached normalized-bank buffer, per-example responsibilities or feature
history is stored in the module. Return bounded detached diagnostics through
an explicit opt-in interface, never mutable live `last_*` fields. Existing
pair/state cache cleanup still occurs on success and exception; head backward
depends only on explicit tensors/parameters, not cleared caches.

TF32 and cuDNN benchmarking stay disabled. Native `use_amp` must actually be
enabled for training and disabled for evaluation; do not infer that from an
outer autocast flag that a nested context can override. FP64 component tests
preserve FP64 throughout; they are not evidence of actual GPU precision.

## 10. Parameters, cost and deployed export

| Component | Count |
| --- | ---: |
| Unchanged feature body, reference minus 1,290 affine-head parameters | 2,326,172 |
| Forty raw prototype vectors, `10*4*128` | 5,120 |
| Ten class biases | 10 |
| One raw scale | 1 |
| **Replacement head** | **5,131** |
| **Complete candidate** | **2,331,303** |
| **Net increase versus full LW State-EV** | **3,841** |

The body row excludes only the original head, not class blocks/norm or State-EV.
No projector, margin, mode bias or auxiliary parameter is hidden in the count.
Counts are analytic until implementation asserts shapes/names and unique
ownership; mismatch blocks admission rather than changing an expected constant.

At local B=256 per rank the forty score values per jet occupy 40 KiB in FP32
(80 KiB across the global batch of 512); the 20-KiB prototype bank is replicated
on each rank, not split. Forty width-128 dot products are 5,120 multiply-accumulates
per jet, versus 1,280 for the original affine head, excluding normalization/LSE.
Four times this **small classifier GEMM** is not four times ParT compute.
No particle-pair/history/candidate tensor, extra backbone or masked forward.

Do not add new head checkpointing or an inference normalized-prototype cache
by default: the tensors are tiny and invalidation/autograd risk outweighs a
speculative saving. Keep existing native State-EV checkpoints. Actual latency/
throughput and full train/eval costs still require a new two-A100 benchmark;
no speed ratio is promised from the small parameter difference.

Training and deployed counts agree. Export/strictly reload the **whole candidate**
with K, class order, normalization/scale/math metadata and raw parameters.
Do not export only normalized centres, discard scale/bias, substitute the
removed native affine head or hard-select one prototype. A cosine-mode head
cannot be collapsed exactly to one fixed affine classifier in general.

## 11. Essential controls and interpretation

The first production comparison is native LW State-EV versus this replacement
head, with a compatible existing native control reused if authenticated.
The following trained controls are essential to interpreting a promising gain,
but are **separately approved follow-ups**, not automatic extra full arrays.

### One-prototype cosine head

Use K=1 with the exact same guarded feature/prototype normalization, class
biases, bounded scale/initial value, FP32 scoring, CE and recipe. For paired
initialization, generate the same per-class `[128,4]` QR matrix and take its
first column; do not switch to a different random stream simply because K=1.

This head has `10*128+10+1=1,291` parameters, complete model **2,327,463**.
It isolates adding modes beyond a normalized, temperature-scaled classifier.
It is not the native affine head: direction normalization, shared scale and
head precision differ. All three results should be distinguished in reports.

### Near-parameter-matched normalized nonlinear head

Use the same u=N_eps(z), bounded scale, class biases and FP32 head math, but:

```text
h = GELU(W1*u+b1)               # 128 -> 37, biased
logits = scale*(W2*h) + b       # 37 -> 10, bias-free; separate class bias
```

This has `128*37+37+37*10+10+1=5,154` head parameters, complete model
**2,331,326**, only **23 more** than the multi-mode model. W1/W2 use isolated
Xavier initialization, present biases zero, scale initialized to 16. It tests
extra nonlinear classifier capacity without prototype aggregation.

Report that it is near-parameter-matched, not the same function class or FLOPs:
its pre-scale outputs are not constrained cosines. No dead prototypes are
retained to make a fake count match. A raw-z nonlinear head would answer a
different question about magnitude access and must be identified separately.
Forward-normalized prototypes have redundant radial degrees of freedom, so
matching stored parameter counts is not a claim of equal functional capacity.

### Other follow-ups, only if justified

- A native affine head with **only its GEMM changed to FP32**, same parameters,
  can separate scoring precision if the measured gain is extremely small.
- K/mode-prior/scale studies or a magnitude-preserving/residual version are
  separately frozen validation experiments, not toggles changed mid-production.
- Later ParT / ParT+head / LW State-EV / LW State-EV+head comparisons test scope
  and interaction. No assumption that gains with a stronger body prove
  generality or complementarity with the other four ideas.

If K=4 beats native but not K=1 or the nonlinear control, do not attribute the
effect specifically to multiple learned modes. If the modes specialize only
by nuisance scale or fail to improve rejection, report that too. Standard
multi-centre literature means novelty must be argued carefully, not assumed.

## 12. Independent math and full-model tests

### Head-level oracle and edge cases

Use an independent FP64 implementation with explicit loops over jets/classes/
modes, not the optimized flattened GEMM. Compare normalization, bounded scale,
score ordering, biases, LME and gradients to z/P/b/raw scale. Include:

1. The analytic limits/equivalences in section 6, exact K=1 and collapsed-mode
   cases, duplicate-mode invariance and summed copy gradients.
2. Direct CE score gradients versus `(p-onehot)*responsibility`; true/negative
   classes, nonuniform responsibilities and no label-selected forward path.
3. Zero/tiny/normal/large finite vectors, norm-guard boundaries away from
   undefined finite-difference kinks, and extreme finite raw scale values.
   Verify finite primitive backward at zero rather than masking a NaN afterward.
4. Above-guard positive scaling and joint orthogonal-coordinate invariance;
   raw prototype/feature radial loss derivatives are zero within tolerance.
   Do not impose above-guard invariance inside the epsilon linear region.
5. Within-class mode permutation, joint class/bias/label permutation, independent
   batch rows and B=1. Mean-score, hard-winner, forty-class CE, wrong-axis LSE,
   per-mode bias or missing scale/bias errors must be detectable.
6. Unit directions/cosine bounds within numerical roundoff, the score/LME
   inequalities and raw-prototype health policy. A primitive zero-vector test
   is different from accepting a degenerate production prototype bank.
7. Zero feature produces bias-only logits with finite backward; nonfinite
   valid features/prototypes/scale/bias fail, not `nan_to_num` or clipping.
8. QR initialization: exact shapes, signs, within-class Gram matrix near I,
   norm near one, reproducibility in the frozen environment, correct mode1
   shared initialization, no changes to native/global RNG.

At plan-writing time, small FP64 calculations checked max-rescaled normalization
and gradients, finite zero/tiny/huge cases, identical/duplicated-mode reductions
and CE responsibility gradients. These are design-math checks, not an implemented
candidate test suite, GPU admission or classification-performance evidence.

### Unchanged feature path and active integration

The approved [fixed-warmup identity correction](../part_ev_modes/README.md#fixed-warmup-and-exact-restored-feature-identity)
adds one disposable common-z forward/backward per model, exact complete state/RNG/
trimmer restoration and cleared gradients, then native/native, modes/modes and
both native/modes repeated comparisons. All feature/gradient bounds are unchanged;
cold errors are descriptive, no retry loop is permitted, and production has no
added warmup. This versioned admission policy requires a fresh full benchmark.

The approved [typed BatchNorm identity correction](NATIVE_IDENTITY_CORRECTION.md)
uses existing FP32 forward bounds only for post-forward registered BN running
means/variances, even in AMP probes. Initialization/copy/restoration, shared body
parameters, other buffers, integer counters and RNG stay exact. This versioned
admission change requires a fresh full benchmark, not an in-place job patch.

- Build same-seed native/candidate. Every original **non-fc** parameter/buffer
  and native RNG state must match exactly. The removed fc keys are absent;
  the new head/count/order are exact. No `fc_params=None` shortcut before
  original initialization is complete.
- Compare H8, both class-block outputs and native z under identical data/dropout/
  trimming RNG. A common scalar probe on z has matching feature-body gradients.
  Comparing classification gradients for two different heads is not a parity
  requirement and must not be mislabeled as failure.
- Audit one trim/embed/pair stem, eight particle and two class blocks, original
  BN/dropout/cache behavior. No second backbone/extra augmentation/normalizer.
- Actual classification loss must yield finite, nonzero new-head and body
  gradients on suitable fixtures, including all original State-EV branches
  with their outputs activated in disposable test models.
- In the 16-successful-update actual Ranger probe, all forty prototype directions
  should move on varied nondegenerate fixtures, as should scale/bias as applicable.
  Use a normalized-direction difference, not only raw norms or cosine rounded
  to one. Do not demand a particular cluster occupancy, argmax flip or accuracy.
  Allow at most 32 attempts for initial AMP calibration, cross Lookahead
  boundaries, and fail with evidence rather than running until a pass appears.
- Exercise lengths 1/2/3/17/65/97/128 and irregular masks through the full model,
  particle permutations, empty rejection, eval no-cross-jet coupling, two
  forwards before backward, cache clear, exceptions and train/eval transitions.
- Labels/filenames/observers changed while inputs remain fixed do not change
  forward. Production holds no mutable mode assignments or feature caches.
- Observe native feature AMP and the **whole FP32 new head**, not only FP32
  output tensors after hidden FP16 GEMMs. Evaluate/deploy FP32 and strictly
  reload the full head; reject native-only, normalized-only or hard-mode exports.

## 13. Optimizer, numerical and recovery probes

Use the actual complete-state Ranger, no substitute SGD/Adam or prototype-only
training. Test controlled AMP gradient overflow: no parameter/Lookahead step,
but correct attempt/skip/scaler accounting; a subsequent finite update succeeds.
New-head raw prototypes/slow state must not be reprojected to unit length during
this check. Forward nonfinite/degenerate prototypes are errors, not accepted
calibration skips. Check post-update state before committing a checkpoint too.

Save/load immediate model, raw prototypes/bias/raw scale, full Ranger moments/
cache/slow weights/counter, GradScaler and native RNG exactly. From populated
actual state compare seven-update reference/repeat/disk/resume-after-three
trials across Lookahead and a small validation boundary. Compare full state,
inputs, counts, BN, LR/scale/skips, not only scalar losses or normalized vectors.

Independently verify real ROOT train/validation cursor continuation: replay
consumed raw batches without model/optimizer work, then restore saved model
RNG before forward. Synthetic cursor evidence alone is not stream evidence.

| Comparison | Frozen bound |
| --- | --- |
| Tiny independent FP64 math/gradients | `rtol=1e-9`, `atol=1e-10` |
| Equivalent FP32 head/full forward | `rtol=1e-5`, `atol=1e-6` |
| Equivalent FP32 gradients | `rtol=1e-4`, `atol=1e-5` |
| Equivalent full AMP forward | `rtol=2e-3`, `atol=2e-3` |
| Equivalent full AMP gradients | `rtol=1e-2`, `atol=1e-3` |
| Two-rank FP32 versus global-batch reference, dropout/trimming off and common N | Forward `rtol=5e-4`, `atol=2e-5`; gradients `rtol=2e-3`, `atol=2e-5` |
| Rolling floating restart state | elementwise error `<=min(1e-4,1e-5+1e-4*abs(reference))` |
| Rolling loss | error `<=min(2e-4,1e-4+1e-5*abs(reference))` |
| Immediate state, input/RNG/counters/skip/LR restoration | Exact |

These equivalences compare the same candidate function, not candidate logits
against a different affine model. Freeze bounds before GPU evidence, reject
nonfinite values and report worst tensor/maximum error/first divergence across
model/optimizer/buffers. Rolling floating BN may be bounded; immediate state
and stochastic decisions remain exact. No widening/removal merely to pass.

## 14. Mode diagnostics without adaptive training

Collect small bounded eval fixtures and detached low-frequency training
summaries; no per-jet embedding/assignment archive over the training population.

- Per-class prototype cosine/angle matrix, raw radii, direction updates and
  gradients; one may not infer distinct functions from raw-vector norm differences.
- Actual scale/raw scale, saturation proximity, class bias magnitudes, feature
  norms and guard activity; head confidence and mode sharpness are coupled.
- For each true class, compute average responsibilities over its validation
  examples, their entropy H(mean r), mean per-example H(r), and their difference.
  Uniform responsibilities on every example have high apparent effective mode
  count but **zero input-dependent specialization**. Report both entropies,
  not just `exp(H(mean r))` as a success metric.
- Mode usage versus prespecified pT/multiplicity/composition summaries and
  errors, using labels/observers only in detached evaluation diagnostics. A
  learned mode is not automatically a physical decay subtype or causal feature.
- Train CE, validation curves, classwise rejection and optional diagnostic NLL
  from stable logits; overconfident rare QCD mistakes can outweigh good average
  accuracy. No separate calibration-selected checkpoint or temperature fitting.

Controlled active-model interventions can collapse a class's modes to one,
remove a mode, replace a class's bank with its mean direction, or vary scale
on a fixed fixture. State how counts/normalization change; these are sensitivity
checks, not independently trained K=1/MLP controls or permission to pick a new
test-time model. Restore all weights/modes/RNG/buffers and the next update.

No automatic reseeding, merging, orthogonalization, occupancy balancing or new
separation loss in response to collapse plots. Unequal use can be appropriate;
identical/nonresponsive centres can also mean the proposed mechanism is unused.
Diagnose before proposing a separately versioned validation follow-up.

## 15. Independent package and implementation boundaries

Implemented package `part_ev_modes`, science ID `four_mode_cosine_state_layerwise_v1`,
schema `part_ev_modes_v1`, candidate run ID `MULTIMODE_STATE_EV_LAYERWISE`, native
control ID `LW_STATE_EV_CONTROL`; new owned root `checkpoints/part_ev_modes/`.
The following contracts are implemented; tested queue commands are in the package README:

| Location | Responsibility |
| --- | --- |
| `config.py` | Exact classifier/counts/math/numerics, original recipe and SPORC two-A100 resources |
| `head.py` | Stable normalization, bounded scale, four-mode LME and explicit diagnostics |
| `model.py` | Full native construction then fc replacement, isolated QR initialization, ownership/export |
| `verification.py`, `restart.py` | Independent math, feature parity, active learning and complete-state probes |
| `diagnostics.py`, `benchmark.py`, `evidence.py` | Bounded mode evidence, actual two-A100 costs and independent per-rank raw admission |
| `engine.py` | Full CE training, complete checkpoints and resumable full validation |
| `protocol.py`, `submission.py`, `status.py` | Frozen identities, explicit controls, reviewed queues/recovery and progress |
| `README.md` | Actual implementation status and tested SPORC tier3 queue/review/recovery instructions |
| `scripts/run_part_ev_modes.py`, `scripts/submit_part_ev_modes.py` | Frozen phases / controller, no submission on import |
| `sbatch/run_part_ev_modes.sh`, `sbatch/submit_part_ev_modes.sh` | SPORC tier3 entry points |
| `tests/test_part_ev_modes_*.py` | Head, feature integration, optimizer, evidence, launcher, recovery and status tests |

Reuse audited stateless loader/Ranger/metric/checkpoint/controller utilities,
not another method's scientific globals or incompatible native-head export
assumptions. No installed Weaver edits, global monkey patches, source changes
inside old campaigns or foreign frozen worker imports to bypass provenance.

## 16. Full training and metric-selection contract

Fresh seed 101, official 100M training pool, **global batch 512**: local batch
256 per A100 across two same-node DDP ranks, with backbone SyncBatchNorm.
Keep original 17 features/vectors/wrap/masks/trimming, strict I/O/fetch policy
and the established rank-sharded continuous stream: one training worker per
rank, disjoint rank/worker file shards, native per-rank trimming and rank seeds.
Validation uses rank zero's separate continuous stream, batch 512/two workers.
Do not double the global batch, LR, updates or exposure when using two GPUs.
No label-specific mode sampler, offline fitting or prototype centroid cache.

- **1,000,000 attempted updates**, nominally 512M exposures. Track actual
  optimizer successes/AMP skips separately; data replay is not learning.
- Original Ranger: RAdam betas `(0.95,0.999)`, epsilon `1e-5`, weight decay zero;
  Lookahead alpha 0.5 every six successful updates. One ordered optimizer over
  the body/new head, no prototype LR group, warmup or sphere optimizer.
- LR starts `1e-3`; zero-based 20k milestones 35..49 multiply by
  `0.01**(1/15)` each, ending at `1e-5`. First decay is one-based attempt
  **700,001**. Use the existing function, not a differently indexed scheduler.
- No new clipping, angular/centre/contrastive objective, mode regularizer,
  dropout, label smoothing, early stopping or schedule shortening.
- Fifty checks every 20,000 attempts, 1.28M events each. They are not full
  dataset epochs. Do not recreate validation iterators at each check.

Select highest validation accuracy, retaining the first tie. Report AUC/rejection
at the same selected checkpoint, not separately maximizing scale, mode count,
signal class or operating point. Finish the full attempt/check budget before
final evaluation. Compare curves/bests at equal cutoffs, not unequal progress.

Then evaluate balanced **full 5M validation**, preserving accuracy, macro
OVO/OVR AUC, confusion patterns and all established QCD rejection points.
It overlaps selection validation and is not an independent test population.

```text
D_s = p_s/(p_s+p_QCD)
ranking score = logit_s-logit_QCD             # stable existing metric implementation
R50 = 1/QCD_acceptance at 50% signal efficiency
rejection change (%) = 100*(R_candidate/R_control-1)
accuracy change (pp) = 100*(accuracy_candidate-accuracy_control)
```

Keep the existing log-odds tie/threshold conventions, 30%/50% where declared,
Hqql 99%, Tbl 99.5%. Compute full-population metrics, not averages of batch
metrics. Preserve efficiencies, thresholds, totals/pass counts and uncertainty.
Zero accepted QCD is not a precise infinite rejection; include empirical status/
limits, common-event pairing and signal-threshold uncertainty in comparisons.

Use stable logsumexp/log-odds/FP64 metric probabilities rather than forming
signal/QCD odds from already-underflowed FP32 probabilities. This preserves the
existing metric, not a new discriminator selected to favor the prototype head.

Freeze slices/tradeoff policy before final assessment and report unfavorable
channels. Better accuracy or attractive mode structure does not imply improved
ROC tails. No post-hoc combined score or one favorable-channel headline.

Keep the independent **20M test set unopened** during architecture/hyperparameter/
checkpoint/candidate selection. Freeze finalists/seeds/metrics/working-point
protocol using validation, then run an explicitly reviewed final evaluation
without retuning. State standard fixed-efficiency ROC thresholds on the final
population as such. Automatic development ends with full validation/reporting,
not an unrequested test job. Additional matched seeds and controls need review.

## 17. Matched native-control reuse and provenance

Primary comparison requires the unchanged full LW State-EV on the **same
two-A100, DDP/SyncBN, local-batch-256 training/numerical/data recipe**, not only
a historical score. A one-GH200/native-BN control is not interchangeable.
Declare control policy explicitly when planning/submitting:

- **Fresh:** print two full trainings/evaluations, native and multi-mode, for
  review. No silent extra K=1/nonlinear arm or duplicate native training.
- **Reuse:** supply an absolute completed native-control run, authenticated for
  relevant native/head source and initialization, data/preprocessing/loader
  order, masks/trim/RNG, BN/precision, optimizer/exposure/LR, restarts, fifty
  checks/selection, selected weights/completion and full-5M prediction/metric
  hashes. Missing/incompatible evidence blocks reuse rather than silently
  submitting a new control.

Use a scoped versioned native-control identity. Unrelated added method/docs may
differ; genuine native/data/runtime changes cannot be ignored. Avoid both a
whole-repository comparison that rejects harmless additions and blanket
compatibility overrides. Don't import foreign frozen trainers into the worker
namespace to bypass provenance/environment checks.

Reuse stays read-only. Reports authenticate and reference old artifacts without
rewriting them. The two SPORC methods (this head and selective depth routing)
may share one genuinely compatible completed two-A100 control; do not silently
train a duplicate control per idea. Separate Tigris methods retain their own
platform-matched control requirements. Benchmark disposable fresh native/candidate
models on the same two-A100 allocation regardless of trained-control reuse to
measure present runtime. A failed reuse audit needs an explicitly declared/
reviewed fresh-control plan, not a hidden duplicate.

## 18. SPORC tier3 resource and distributed runtime contract

| Setting | Initial requirement, verified on actual nodes |
| --- | --- |
| Machine / partition | Linux x86_64 on `sporcsubmit` / `tier3` |
| Account | `reu-aisocial`, subject to live account/QoS checks |
| GPU | Two visible same-node A100s for benchmark/train; one A100 for evaluation/inference; record actual variant/memory/capability/driver |
| Batch | Train global 512 / local 256; rank-zero validation and final evaluation 512; deployed throughput probe 256 |
| Process / normalization | Convert backbone BN to SyncBN before same-node two-rank DDP; one process per GPU, NCCL backend |
| GPU-job CPU / host RAM | 8 CPUs / 128 GiB per allocation, not per rank |
| Threads | Torch/OMP/MKL two per rank; OpenBLAS one |
| Workers | One training worker per rank; two validation workers on rank zero |
| Existing Python | `/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python` |
| Existing dataset | `/home/ryreu/atlas/datasets/JetClass` |
| Repository | `/home/ryreu/atlas/Fresh_check` |

No environment installs/rebuilds/deletions, copied/edited data, alternative GPU,
changed batch/precision or cross-platform migration to pass admission. Sanitize
inherited submit-time Slurm/distributed/Python-path overrides, preserve actual
worker `CUDA_VISIBLE_DEVICES`. Launch benchmark/train with
`torchrun --standalone --nproc_per_node=2 --max_restarts=0`, bind local ranks
0/1 to their GPUs, and require world size two on one host. Evaluation uses one
process/GPU and no process group. Disable user-site/bytecode writes in source.
Expect 40-GB-class A100s, not an 80-GiB GH200 memory floor: admit each rank below
90% of its actual reported capacity and use the measured GPU/memory cohort in
production. Do not assume two A100s are faster than one GH200; rebenchmark.

Environment fingerprints use stable interpreter site-package distributions,
not transient `sys.path` additions from lazy optimizer/setuptools-vendor imports.
Retain genuine dependency/source/runtime drift detection. No new package is
needed for CPU QR; if the frozen Torch cannot satisfy its contract, fail for
review rather than installing/upgrading packages.

Initial queue requests: prepare 2h CPU/8 CPUs/64 GiB; paired benchmark **5h30m**
on two A100s/8 CPUs/128 GiB with a 5h internal deadline; summary 15m CPU/
2 CPUs/4 GiB; dispatch 30m CPU/2 CPUs/4 GiB; report 1h CPU/2 CPUs/8 GiB.
Full training/evaluation requests are measured later for each arm.

### Distributed obligations; no architectural redesign

Reuse audited SPORC DDP utilities from the workspace/state-production pipelines,
not the Tigris-only class-hypothesis launcher. Initialize identical native/head
weights and buffers on both ranks before Ranger, including the authoritative
raw prototype bank in Section 8. Preserve native per-rank trimming, disjoint
rank/worker shards and `101+rank` stochastic streams after loader setup. Never
broadcast one rank's data or force a common training length for convenience.

Use all trainable parameters with `find_unused_parameters=False`. Add actual
two-rank tests for unchanged feature-path parity, all-mode gradients, global-batch
CE/gradient equivalence with dropout/trimming disabled and common N, singleton/
unequal-length ranks, native checkpoint recomputation and complete restart.
Do not claim padded unequal-length native/SyncBN runs are exact concatenated
global-batch equivalents. The new head itself remains local FP32 math: no
cross-jet normalization, mode balancing or feature/score all-gather is added.
Coordinate bad input/loss/health and stop decisions; require identical scaler,
overflow-skip, successful-update and Lookahead schedules across ranks. An
overflow on either rank skips both; a failed rank aborts the job and blocks
downstream evaluation rather than continuing with a different world size.

Training-time validation is rank zero's **unwrapped** model in eval mode, using
saved SyncBN running statistics and no training collectives. Peers wait with
bounded coordination heartbeats, not a timeout-prone long blocking collective.
Keep separate full validation and inference probes single-A100/non-DDP.
Checkpoint shared model/optimizer state only after replica agreement, plus
every rank's RNG, trimmer, scaler and consumed train cursor and rank zero's
validation cursor. Replay each rank's own stream before restoring its RNG;
do not resume a one-GH200 checkpoint or silently change world size.

## 19. Actual two-A100 benchmark and admission

Fresh frozen campaign, disposable native/candidate models on the same allocation
and settings. Record arm order and cold filesystem/startup effects; do not assume
equal cache state for the second model. Benchmark weights never become production
initialization. No numerical or runtime pass is an accuracy claim.

Minimum evidence per timed architecture:

1. Relevant actual-device oracle/feature-parity/active-gradient/precision tests,
   16-successful-update Ranger learning and seven-update complete-state restart
   probes. K=1/duplication math fixtures are not extra full training arms.
2. Twenty warmup plus **4,200 measured real ROOT attempts**, with timing windows
   `[1000,1000,1000,1000,200]`. Record batch fingerprints, losses/health, actual
   lengths, skips/successes/scales/Lookahead, raw/directional parameter changes
   and native/new precision. All forty modes execute; no hard-winner shortcut.
3. Full-N=128, global-batch-512/local-batch-256 training stress on both ranks,
   ten warmup plus forty measured synchronized attempts. Allocated peak below
   90% on **each** device; record per-rank reserved peaks and whole-job process/
   host high-water memory including both processes and loader children.
4. **128k-event end-to-end FP32 validation at batch 512** with real fetch/
   inference/metrics, plus full-N=128 batch-512 evaluation stress.
5. Strict whole-candidate FP32 reload; throughput batch 256 ten warmup plus
   twenty measured forwards, batch-one latency ten plus one hundred. State
   shape/precision and compare actual native costs, not only head micro-GEMMs.
6. Complete latest-state GPU-to-CPU transfer/serialization/atomic write and
   exact read/load; separate selected-weight writes; 100k-event NPZ prediction
   I/O and representative per-file startup cost.
7. Synthetic full-5M CPU merge/actual metric/rejection timing with proper class
   counts. No independent test data are opened for benchmarking.
8. Tiny profiles, at most two jets/32 particles: native source, head guard/
   normalization, score GEMM, scale/LME/bias, backward/optimizer and export.
   Accept positive CPU and/or device attribution; don't require both for every
   GPU operation or report partial operator FLOPs as whole-model totals.

Require evidence from both ranks, actual DDP/SyncBN and rank-sharded ROOT replay.
Measure global jets/s as `512*attempts / slowest_rank_seconds`, not the sum of
two already-global rates. Validation timing includes rank-zero work and peer
waiting/coordination. No one-GH200 timing or single-rank probe admits this job.

Require finite state, valid raw prototype norms, real learning, full coverage
and measured AMP skip fraction **below 5%**. Initial calibration cannot hide
sustained skips. Observe the **entire FP32 head** and native feature AMP instead
of trusting a launcher enum. Independent raw records must bind schema/science/
source/data/runtime, initialization/counts, windows/memory/dtypes, mathematical
and restart comparisons. Controller/summary recompute gates from them, not a
mutable `passed` flag or Slurm's `COMPLETED` status.

Missing, incompatible, forged, incomplete or timed-out evidence blocks dispatch.
Do not auto-reduce K/batch/length, freeze/reseed/merge modes, change normalization/
scale bounds, switch precision or widen tolerances to get a pass. Diagnose and
request an explicit versioned revision. Disposable benchmark accuracy is not
a required success threshold or a candidate-selection procedure.

### Measured walltime requests

For each arm, s is slowest valid measured window's seconds per attempt,
V the end-to-end 128k validation time, W latest full-state write/transfer,
A selected-weight write and C startup/cold overhead:

```text
training_seconds = 1_000_000*s + 50*10*V + 1_102*W + 51*A + C
train_hours = ceil(1.30*training_seconds/3600)
```

Project evaluation from full-5M FP32 inference, fifty prediction-file I/O/startup
costs, selected load and CPU merge/metrics, with 30% margin. Publish decomposition
and don't count metrics twice if already included in a measured phase. Queue
and restart replay remain additional costs/uncertainties. Training-allocation
GPU-hours are **two times the entire allocated walltime**, including validation/
peer waiting; separate single-A100 evaluation allocations count once. Report
benchmark/retry cost too.

Reviewed default ceilings: 480h train / 24h evaluation, or stricter live Slurm
partition/account/QoS limits. A larger measured recommendation fails admission;
never clamp it to a ceiling and call it passed. One long allocation per arm,
not implicit three-day chains or unlimited auto-retries.

## 20. Reviewed pipeline and immutable source

Implemented modes `plan`, `benchmark`, `pipeline`, `review`, `dispatch`,
`status`, `resume` require explicit
`control-mode=fresh|reuse`, absolute completed control reference for reuse and
reviewed authority for production mutations. K=4 is locked, not a tuning CLI.

- `plan`: read-only science/source/control/resource/storage preview; unaudited
  reuse remains provisional. No files/jobs created or independent test opened.
- `benchmark`: CPU prepare -> paired two-A100 DDP benchmark -> CPU summary, no training.
- `pipeline`: same chain plus a previously authorized admission controller.
  Summary may run after any benchmark outcome but exits nonzero unless complete
  admission passes; `afterok` blocks dispatch on failure. A real pass should
  not require another manual production queue step.
- `review`: independently authenticate evidence and print actual per-arm times,
  head/native control identities, GPUs, budgets and remaining gates; read-only.
- `dispatch`: recheck evidence/control/source/runtime identity, live limits,
  storage and ownership; submit only the reviewed production plan.
- `status`: read-only checks/common-cutoff comparisons, scheduler/phase state,
  last logged attempt and percent to next 20k boundary. Show stale logs and
  distinguish reaching a boundary from finished validation.
- `resume`: approved same-arm/same-platform complete-state recovery after old
  job/artifact reconciliation, not permission for an overlapping copy.

Fresh-control dispatch submits native/candidate training independently,
`afterok` evaluation for each, report after both succeed. Reuse submits only
candidate training -> full validation -> report with authenticated old native
results. Print all IDs and true number of full trainings. No concurrency cap,
unrelated campaign gate, automatic cancellation, cross-cluster winner or test job.

Archive committed source with complete file inventory/hashes and frozen science/
runtime/data/initialization identity. Guard dirty/uncommitted scientific code,
path traversal/symlinks and foreign outputs. Worker imports resolve to snapshots,
not live checkout; later pushes/pulls must not change queued/running workers.
Never overwrite another campaign's source or reinterpret its benchmark.

Use existing producer lock order, control ownership and duplicate checks.
Persist unknown intent **before** every `sbatch`, validate IDs, then journal.
Ambiguous/partial results require scheduler reconciliation, not blind retries.
Query live Slurm and use `sbatch --test-only` before real submissions. Nothing
submits on import/from tests or mutates current jobs/data/environments.

## 21. Full checkpoints, cooperative stop and recovery

Checkpoint complete attempted updates only. Save full native-body/new-head/BN
state, **raw** prototype vectors/bias/raw scale, full actual Ranger inner
moments/cache/slow weights/counter and parameter ordering. Verify replica
agreement before saving shared model/optimizer state once. Save each rank's
GradScaler, Python/NumPy/Torch/CUDA RNG, native trimmer and consumed train
cursor, plus rank zero's validation cursor; include attempts/successes/skips,
LR, selection hash, world size/rank-shard/SyncBN identity and timing/provenance.

Normalized centres or actual transformed scale alone are not sufficient to
resume optimization. Do not rerun QR over loaded prototypes, enforce the initial
orthogonality constraint, normalize slow weights or overwrite later head state
with initialization. Initialization hashes describe construction, not a claim
that trained directions remain equal to initial ones.

No per-jet mode responsibilities, normalized-bank cache, partial backward or
pair context is serialized. Recompute them on the next batch. Latest training
state and selected weights are different; never train from selected-only files.

Atomically save latest every 1,000 attempts, before/after validation and on
cooperative stop with 900 seconds margin. Save selected weights atomically
before metadata; failed writes preserve previous complete state and stop.
Coordinate that stop/save across both ranks; no rank exits while its peer still
expects training collectives. Incomplete attempts roll back. Replay each rank's
consumed raw ROOT batches without model/optimizer work, then restore that rank's
saved model RNG before forward. Replay time counts against allocation.
Pre-validation state permits exact cursor/check repetition. Recovery keeps
world size two, rank sharding and SyncBN fixed; a one-GH200 training checkpoint
is not an interchangeable restart.

Hash-bind resumable full-validation chunks to selected model and science/data
identity. Completion requires all 1M attempts, fifty checks and consistent
selected hash. An orderly incomplete stop returns nonzero, e.g. 75, blocking
`afterok` evaluation. Recovery first establishes old train/evaluate/report jobs
terminal or reconciled; unknown accounting isn't proof another copy is safe.
No output reset, checkpoint deletion, duplicate run or platform migration implicitly.

## 22. Storage, artifacts and honest reports

Existing data/environment only. No dataset copies, training feature/centroid
cache, growing mode-assignment dump or retained production profiler traces.
Benchmark and production outputs have separate owned paths; old artifacts
remain read-only.

Conservative initial allowance for P trainable/deployed parameters:

```text
arm_output(P) = 51*(8*P+1 MiB)
              + 3*(24*P+16 MiB)
              + 5_000_000*48 + 64 MiB + 1 GiB
```

It allows selected/atomic weights, full restart/temp copies,
ten-float32-logit/int64-label predictions and miscellaneous output. Add 2 GiB
for benchmark and one shared 4-GiB reserve. At the analytic counts, initial
floors rounded upward are **8.43 GiB reusing control results**, or **10.85 GiB
for a fresh native/candidate pair**. Calculate exact bytes from frozen counts,
subtract owned outputs and don't reserve the same bytes repeatedly. These
budgets don't authorize extra K=1/MLP controls.

Two GPUs do not require two persistent copies of shared model/Ranger state:
save it once after replica agreement, with both ranks' restart records in the
same atomic checkpoint. Count those records and any actual duplicate artifacts
in measured byte budgets; do not double the model-output allowance merely
because the training world has two ranks.

Honor the user's storage override: only this campaign's remaining owned
budget plus reserve is a hard free-space gate. Other campaigns' speculative
future reservations are advisory, including stale/corrupt foreign records.
Actual low free space still blocks safely. No automatic environment/file
deletion or old checkpoint cleanup is authorized.

Artifacts bind launch/science/source/data/control/initialization manifests,
raw benchmark/summary/admission, submission/recovery journals, exact optimizer
inventory, checks/latest/selected/completion, hashed resumable predictions and
JSON/MD reports. Reports show all matched accuracy/common-cutoff/AUC/rejection/
count/uncertainty results including unfavorable channels, responsibilities/
collapse and norm/scale diagnostics, parameter/precision/BN identities, actual
train/inference/memory costs and skips/restarts. Use scheduler elapsed times
times allocated GPUs including retries for allocated GPU-hours when available.
Missing accounting is not filled by a training-throughput guess. Head-only or
partial profiler FLOPs are not whole-training FLOPs.

## 23. Implementation order and definition of ready

1. **Pin base and replacement contract:** complete native build before swap,
   exact feature point, original data/recipe/runtime and explicit control choice.
2. **Implement independent math/initialization oracles:** robust normalization,
   bounded scale, LME/CE gradients, limits/permutations and isolated QR hashes.
3. **Build the active full classifier:** remove native fc, preserve its body,
   all forty trainable modes, complete FP32 head and exact 2,331,303 count.
4. **Prove feature parity and new learning:** common z-probe gradients, native
   RNG/BN/State-EV, active CE, every prototype direction and honest precision.
5. **Prove runtime integrity:** actual Ranger/overflow/full-state trajectories,
   real ROOT replay, source cleanup, complete raw-parameter export/evaluation.
6. **Implement safe workflow:** fake-Slurm tests for resources/dependencies,
   reviewed authority, source freezing, native-control reuse/ownership, duplicate/
   ambiguous submissions, storage override, stops/recovery and progress. README
   supplies actual tested commands; no real submissions during implementation.
7. **Collect new actual two-A100 admission:** raw numerical/learning/memory/restart/
   runtime evidence and measured per-arm requests within reviewed/live ceilings.
8. **Run approved full schedule and assess:** full validation first, then
   separately approved single-mode/capacity/seed studies and frozen test protocol.

Benchmark-ready means real local code/tests/docs and an isolated two-A100 DDP
tier3 dry-run pipeline, not this MD or analytic arithmetic. Production-ready
additionally means a real controller/trainer/evaluator; dispatch still needs new GPU evidence.
Scientific success means a reproducible accuracy/rejection effect at measured
cost and appropriate controls, not merely four distinct vectors or successful
engineering. A negative result must remain interpretable.

### Useful existing entry points and companion plans

- [Full LW State-EV builder/counts](model.py).
- [Native architecture/source identity](../part_ev_fullscale/model.py).
- [State feature construction](../part_ev_message_study/model.py).
- [Optimized state chunks/cache lifetime](../part_ev_state_speed/model.py).
- [Layerwise bias cleanup](../part_layerwise_screen/model.py).
- [Complete-state Ranger](../part_ev_fullscale/optimizer.py).
- [Original recipe and exact LR arithmetic](../part_ev_fullscale/protocol.py).
- [Strict continuous ROOT streams](../part_ev_fullscale/data.py).
- [Stable full-population metrics](../part_ev_fullscale/metrics.py).
- [Paired runtime/workflow precedent](../part_ev_workspace/README.md).
- [Recovery/precision/data-state precedent](../part_ev_masked_predictive/README.md).
- [Class-hypothesis reasoning](CLASS_HYPOTHESIS_REASONING_PLAN.md).
- [Selective depth routing](SELECTIVE_DEPTH_ROUTING_PLAN.md).
- [Globally coordinated attention](GLOBALLY_COORDINATED_ATTENTION_PLAN.md).
- [Explicit decay combinations](DECAY_HYPOTHESIS_COMBINATIONS_PLAN.md).

**End goal:** test whether several learned decision directions per class improve
an already strong State-EV classifier at almost unchanged backbone cost, without
mistaking normalization, scale, numerical precision, extra capacity, artificial
mode balance or a favorable validation tail for a multi-mode research finding.


