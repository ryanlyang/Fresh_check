# Selective information routing across depth on full LW State-EV

Recorded: 2026-11-29. **Full implementation specification.**
Implementation added 2026-11-30 in `part_ev_depth_routing/`; see the
[queue, verification and recovery guide](../part_ev_depth_routing/README.md).
Local correctness/coordinator/fake-Slurm tests are available; actual two-A100
benchmark admission and classification gains remain unverified. This document
does not submit or authorize jobs. The specification below remains the design
contract; use the README for actual commands and implementation status.
This develops Candidate B in the [five-direction overview](FIVE_NEXT_STATE_EV_DIRECTIONS.md).

**Platform revision, 2026-11-30: target SPORC (`sporcsubmit`), partition `tier3`.**
Use two same-node A100s for benchmark/training and one A100 for final evaluation.
The later implementation should include benchmark-gated, explicitly reviewed
automatic production dispatch, the original full schedule, evaluation, reporting
and explicit recovery. Model equations, parameter counts and the global training
schedule below are unchanged; the runtime must now support DDP/SyncBatchNorm.
No cross-cluster race or three-day job chain is requested. Existing jobs and
frozen campaigns, including the separate Tigris methods, stay intact.

The goal is better final classification and signal-versus-QCD rejection over
full all-eight layerwise State-EV, with defensible cost and evidence. This is a
performance-focused hypothesis, not an established optimum or a promised gain.

## 1. Scientific question and intended benefit

Each native particle block already receives an accumulated representation and
has residual connections. We are **not** assuming those connections destroy
earlier information. The question is whether later blocks benefit from direct,
content-dependent access to particular earlier changes, rather than requiring
all useful evidence to remain equally accessible in one running representation.

For one particle, an early update might encode a precise local distinction;
another update may express contextual information gathered through State-EV.
A later block can retrieve different mixtures for different particles and
different feature heads. It can also decline to retrieve anything. The remaining
native attention and State-EV computations then reason over the enriched states.

This is **attention over depth at a fixed particle**, not another attention
matrix over pairs of particles, a method for skipping blocks, or a new class
readout. No extra supervised task, teacher or physical decay assignment exists.

### Research context and limits of the analogy

[Attention Residuals](https://arxiv.org/abs/2603.15031) studies learned retrieval
across depth and grouped sources in language models. That motivates selective
access, not a finding that our eight-block classifier has the same bottleneck.

[Delta Attention Residuals](https://arxiv.org/abs/2605.18855) motivates routing
changes rather than overlapping cumulative states, using additive integration.
Our current-state-conditioned, four-head, null-enabled jet design is a proposed
adaptation, not that paper's exact method or evidence of a JetClass improvement.
In particular, uniform averaging of nonzero deltas is **not** an identity map;
the exact identity here comes from zero output projections, not uniform weights.

Eight blocks may simply be too shallow for this to help. A convincing result
must distinguish useful selective retrieval from extra capacity, static skip
connections, repeated copies of the same information and seed fluctuation.

## 2. Reference, scope and locked first version

Build the unchanged base using [`build_model('state_layerwise', ...)`](model.py):
eight width-128 particle blocks, native eight-head attention, ordinary EV,
width-32 State-EV in **all eight** blocks, standard physics relations, shared
width-64 pair stem, eight independent layerwise bias heads, and the original
two class-attention blocks, final norm and ten-class classifier.

Preserve native trimming, preprocessing, dropout, residual/head scales and
same-math State-EV optimizations. Base parameters: **2,327,462**. The historical
86.3151% training-time validation result used two A100s/SyncBN; it is not an
independent test result, an admission threshold or automatically an authenticated
matched control. Reuse still requires the complete provenance audit below.

| Choice | Locked first version |
| --- | --- |
| Routed information | Three two-block groups of native block changes |
| Definition of a block change | Block output minus its actual, already-routed input |
| Retrieval sites | Immediately before particle blocks 3, 4, 5, 6, 7 and 8 |
| Available groups | One at sites 3/4; two at 5/6; three at 7/8 |
| Selection | Particle-wise, current-state-conditioned soft attention over depth |
| Routing heads | Four; 16 key/query and 32 value channels per head |
| Source encoder | One shared bias-free key/value encoder across groups and sites |
| Source key view | Non-affine LN128, epsilon `1e-5`; learned group key identities |
| Source value view | Signed, unnormalized native block changes |
| Query | Independent affine LN128 and bias-free `128 -> 64` at each site |
| Null source | Fixed zero key score/reference and zero value; always available |
| Depth priors | Learned non-null logits per site/head/group; null logit fixed zero |
| Integration | Independent bias-free `128 -> 128` output per site, additive before the native block |
| Initialization | All six output matrices zero; other matrices nonzero |
| Added dropout, losses, FFNs | None |
| Precision | FP32 sensitive math/output projection, FP16 Q/K/V linears in training, native hidden dtype retained |
| Checkpointing | Pure source encoders and pure consumers; native State-EV checkpoints retained |
| Classifier | Entirely native; no new class queries or multi-depth classifier |
| Expected added / deployed count | **173,808 / 2,501,270 parameters** |

Keep this separate from class-hypothesis reasoning, transport, decay hypotheses,
prototypes, workspace tokens, experts, multiscale groups, masking, selected
relations, compaction and pair memory. Do not stack methods in the first arm.

Two refinements of the overview are deliberate: exclude direct earlier router
copies from the stored changes, and use four head-specific depth mixtures.
The exact equations in this document supersede the overview's source shorthand.

## 3. Indexing, shapes and causal availability

Let B be jets, N the native post-trim length, D=128, A=4 routing heads,
K=16 key channels/head and V=32 value channels/head. Native attention still
has eight heads; routing heads are a separate set of feature views.

Use one-based particle block numbers l=1..8. Let H0 be the native embedded
particle stream, R_l the actual input passed to block l and H_l its output.
The native tensors are `[N,B,128]`; a routing view is `[B,N,128]`.
The boolean valid mask is `[B,N]` from the **same single native trim call**.
Below, `bn(H)=H.transpose(0,1)` converts the native layout to the routing view.
`fp32` denotes the production reduction dtype; component oracles preserve FP64
when their inputs are FP64 rather than literally downcasting them.

| Quantity | Shape |
| --- | --- |
| Native current state / routed input | `[N,B,128]` |
| One masked FP32 block/group change | `[B,N,128]` |
| Shared source key projection | `[B,N,4,16]` |
| Shared source value projection | `[B,N,4,32]` |
| Group identity E | `[3,4,16]` |
| Query at a site | `[B,N,4,16]` |
| Non-null depth priors at that site | `[4,J_l]` |
| Depth probabilities, null first | `[B,N,4,J_l+1]` |
| Head-wise weighted values | `[B,N,4,32]` |
| Correction before native-dtype cast | `[B,N,128]` |

| Before block | Available completed native-update groups |
| --- | --- |
| 1, 2 | None; no router is evaluated |
| 3, 4 | Group 1: blocks 1+2 |
| 5, 6 | Groups 1 and 2: blocks 1+2 and 3+4 |
| 7, 8 | Groups 1, 2 and 3: blocks 1+2, 3+4 and 5+6 |

Do not expose the first half of the current group or any future block. There
is no group 4: changes from blocks 7/8 have no subsequent particle consumer and
are not computed solely for diagnostics. No routing is added to class blocks.
All particles use the same available-depth count, independently of their label.

Depth source identity means block group, not particle array position. No
constituent index encoding, filename, process name, true class, jet identity,
sample number or batch index is passed to the router.

## 4. Exact history: native changes, not shortcut echoes

For l=1,2, R_l=H_(l-1). For l>=3, calculate the routing correction C_l from
available groups and the current H_(l-1), then pass **R_l** to the native block:

```text
R_l = native_dtype(fp32(H_(l-1)) + C_l.transpose(0,1)) # C_l=0 for l=1,2
H_l = native_block_l(R_l, original masks and layerwise bias)
epsilon_l = fp32(mask_valid(bn(H_l))) - fp32(mask_valid(bn(R_l))) # l <= 6

Delta_1 = epsilon_1 + epsilon_2
Delta_2 = epsilon_3 + epsilon_4
Delta_3 = epsilon_5 + epsilon_6
```

For the first two blocks, do not insert an unnecessary conversion/addition;
pass the original native input object to its block. At routed sites the cast
means the actual incoming hidden dtype, including FP16 under native AMP when
observed. Preserve FP64 for component math oracles.

The group sums are FP32, signed, graph-connected, out-of-place and masked to
zero at padding. Compute subtraction after converting both actual endpoints
to FP32; subtracting in FP16 and only then converting can erase small changes.
The group stores the observed net block change, including native residual
scales and rounding, not a guessed sum of unscaled attention and FFN outputs.

### Why H4-H2 is not the stored second group

Once routing is active, a raw boundary difference also contains previous
router injections. On valid particle slots, in exact arithmetic, with effective injections
`I_l = fp32(bn(R_l)) - fp32(bn(H_(l-1)))`:

```text
fp32(bn(H4)) - fp32(bn(H2)) = Delta_2 + I_3 + I_4
```

Reusing that difference as a fresh native contribution would directly feed
copies of earlier routes back into the history. Subtracting block input from
output avoids this explicit echo. Use the **actual cast input** R_l, not the
ideal C_l: native-dtype rounding means I_l need not equal C_l exactly.

This does not decorrelate sources or sever their dependencies. Blocks 3/4
still respond to enriched inputs; their changes legitimately depend on prior
routing and its parameters. All those gradients are retained. Do not detach
R_l when forming epsilon_l, stop gradients through Delta, or claim statistically
independent sources.

The native block must not mutate its input storage; verify this against the
pinned implementation. No in-place accumulation into a tensor already retained
by autograd, saved views, or earlier routing consumers is allowed.

## 5. Exact source encoding

For a completed group g, compute once in the forward and reuse at every later
site. Let LN0 be non-affine channel LayerNorm with epsilon `1e-5`:

```text
d_g = Delta_g masked to zero at invalid particle slots
k_g = reshape_4x16(W_K LN0(d_g))
v_g = reshape_4x32(W_V d_g)
```

W_K is bias-free `128 -> 64`; W_V is bias-free `128 -> 128`. Their weights are
shared across all three source groups and six consumers. Do not construct six
copies of the source encoder or register one module repeatedly under consumers.

Keys use a normalized view for content comparisons. Values retain **signed raw
change magnitude**; they are not normalized, squared, absolutized, pooled over
particles or multiplied by a newly learned reliability statistic. Thus a tiny
or zero native change cannot acquire a large value merely through normalization.
The bias-free value and output projections make zero-source values exactly zero.

Group identities E_g have shape `[4,16]` and enter keys in the consumer's FP32
score calculation. Cache the projected k_g and v_g, not an independently
normalized/projected version per consumer. During AMP these projections are
FP16; their use in scores/reductions is explicitly promoted to FP32.

If every available Delta is zero, retrieved values and C_l are zero even if
depth identities, query offsets or depth priors are nonzero. A null-dominated
mixture can reduce evidence magnitude, but does not invent evidence.

## 6. Exact particle-wise, head-specific router

Each site l=3..8 owns an affine LN_l(128), W_Q_l `128 -> 64`, W_O_l
`128 -> 128`, and non-null depth priors beta_l `[4,J_l]`. Both linears have
**no bias**. Parameters at different consumer sites are independent.

Sanitize the router's view of invalid current states before LN/projection;
do not overwrite padded states in the native stream. Define:

```text
q_l[b,i,a,:] = reshape_4x16(W_Q_l LN_l(safe_current[b,i,:]))
s_l[b,i,a,0] = 0                                      # null reference
s_l[b,i,a,g] = dot(fp32(q_l[b,i,a]),
                  fp32(k_g[b,i,a]) + E[g,a]) / sqrt(16)
               + beta_l[a,g]                         # g=1..J_l
alpha_l = softmax(s_l, dimension=available_depth_including_null)
y_l[b,i,a,:] = sum_g alpha_l[b,i,a,g] * fp32(v_g[b,i,a,:])
C_l = mask_valid(W_O_l concat_heads(y_l))
R_l = (fp32(H_(l-1)) + transpose_to_native(C_l)).to(H_(l-1).dtype)
```

W_O executes in FP32 in training as a **named precision exception**. Norms,
scores, softmax, weighted sums and correction addition are FP32 too. No new
temperature, clipping, route dropout, post-mixture normalization or FFN exists.

The softmax dimension is **depth**, separately for each `(jet,particle,head)`.
Never normalize across particles, jets, channels or heads. Null has exactly
zero score/value, no learned key and no learned bias. Fixed-null score removes
the otherwise unidentifiable common shift of all depth priors.

With one real source this is a content-dependent soft gate between that source
and null, not a softmax that is always one. With multiple sources it can both
choose among sources and reduce total retrieval. Do not renormalize real-source
probabilities to sum to one after discarding null: that removes the abstention.
Null is always available, so even empty/zero real evidence has a finite row.

Four heads choose mixtures independently and preserve their separate 32-channel
value views until concatenation. An average of their probabilities followed by
one value mixture is a different architecture. The raw linear output can change
sign/channel combinations; there is no claim of a convex bound after W_O.

### Effect on the existing backbone

The injection is **before** each native block, so both its attention query and
its skip/residual path see R_l. Do not send the correction only to attention
while retaining H_(l-1) as the skip, or inject it after the block. Those variants
would be different models.

Native self-attention, physical pair bias, EV and State-EV equations remain
unchanged; their numerical attention/message values may change because their
particle inputs change. No pair stem is recomputed per route, and no new
pairwise features, attention-dropout draw or State-EV branch is introduced.

## 7. Initialization and a reachable learning path

Initialize the unchanged backbone first from seed 101 with its existing native
and mechanism-specific RNG policy. Create new parameters in an isolated,
versioned stream derived from `(seed, selective-delta-depth-routing-v1)`.
Constructing the addition must not consume later native trimmer/dropout RNG.

- W_K, W_V and every W_Q: Xavier uniform, gain one.
- Group identities E: independent Normal(0,0.02).
- Six query LayerNorms: weight one, bias zero.
- Each non-null beta_l entry: `-log(J_l)`; null score remains exactly zero.
- Each of the six W_O matrices: **exactly zero**. There are no output biases.

The prior initialization gives a nominal half-null mixture when content scores
are zero, independent of the number of groups. Actual random content scores
need not produce exactly half null. Do not describe the initial router as a
uniform source average or rely on that average for identity.

Zero outputs give C_l=0 at every site and the same native stream/logits at
construction, regardless of nonzero routing features. The entire new route
still executes: no zero-weight shortcut, disabled branch or warm-start baseline
substitution is permitted in benchmarks or production.

On the first successful loss update, W_O can learn while the new upstream
parameters initially receive zero gradients through it. Subsequently Q/K/V,
identities, norms and priors learn. Do not zero both an output and an additional
multiplicative gate, freeze the history, remove zero-valued gradients from the
optimizer, or use a substitute optimizer to claim the path is trainable.

Require a probe of **16 successful actual Ranger/GradScaler updates**, with at
most 32 attempts for AMP calibration, crossing Lookahead boundaries. On varied,
nondegenerate fixtures all six output matrices and all intended new parameter
groups, including each available prior/group-identity row, must exhibit finite
nonzero change. Check aggregates, not every scalar coordinate. Demonstrate
changed logits and active routing sensitivity, not necessarily an argmax change
on an arbitrary tiny batch or a particular accuracy increase in this probe.

## 8. Precision, masking and failure policy

Keep FP32 master weights, original FP16 autocast/GradScaler training and full
FP32 validation/deployed inference. Explicitly disable autocast around sensitive
operations; a `.float()` alone does not control GEMM precision inside autocast.

| Operation | Training math |
| --- | --- |
| Native embed, pair stem, blocks, class route and classifier | Original operator/dtype policy, unchanged |
| Block-input/output subtraction and group addition | FP32, masked source view |
| Source/query LayerNorm | FP32, epsilon `1e-5` |
| W_K, W_V, W_Q | FP16 autocast linears |
| Key identity addition, score dot products, softmax | FP32 |
| Weighted value sum, concatenation, W_O, residual addition | FP32 |
| Input sent to the next native block | Cast back to the incoming native hidden dtype |
| FP64 component oracle | FP64 throughout, including casts/projections |

That final cast is intentional: upcasting the native stream just because a
zero correction was added can change the baseline's subsequent AMP arithmetic.
FP32 W_O avoids premature correction rounding; the final native-dtype rounding
is still real and must be measured in learning/precision probes. Do not silently
retain an all-FP32 native stream, or dynamically change the policy when a
correction is small. TF32 and cuDNN benchmarking remain disabled for both arms.

Mask/failure requirements:

- Every jet must contain at least one valid particle; empty jets fail clearly.
  Singletons and irregular multiplicities are valid: depth retrieval does not
  need a distinct partner or an off-diagonal pair.
- Source deltas, routing views and corrections are zero at invalid slots.
  Preserve the original padded native hidden states; don't zero them after
  each native block under a claim of exact identity.
- Head-only mask tests sanitize invalid NaN/Inf entries **before** subtraction,
  norms and projections. Full raw model inputs obey native finite wrap-padding
  requirements; unchanged backbone BN/SyncBN is not arbitrary-NaN-padding-aware.
- No label-dependent or particle-dependent Python branch skips trainable
  router modules. Small fixed loops over available depth are structural.
- Valid nonfinite state, delta, source projection, score, mixture, correction
  or logits fails the worker before backward/optimizer commit. Accumulate
  tensor health across the forward and synchronize at controlled boundaries,
  not per particle or source. Zero output initialization cannot hide bad values.
- Do not clip route scores, replace NaNs, fabricate particles, increase LN
  epsilon, change batch/precision, or detach history to turn a failure into a pass.

## 9. Explicit integration and tensor lifetimes

Create an independent `part_ev_depth_routing` package and instance-local forward
specialization over the pinned full LW State-EV model. Preserve original block
objects, parameters, names and call order. Unlike direct pair readout, this
method does not need to reimplement any native attention/block internals.

```text
one native trim -> native embed -> one shared pair stem / layerwise bias binding
    -> block 1 -> block 2 -> encode completed Delta_1
    -> route before 3 -> block 3 -> route before 4 -> block 4 -> encode Delta_2
    -> route before 5 -> block 5 -> route before 6 -> block 6 -> encode Delta_3
    -> route before 7 -> block 7 -> route before 8 -> block 8
    -> unchanged two native class blocks -> native norm -> native classifier
```

The forward owns an immutable tuple of available source entries and, while
needed, a local unfinished two-block sum. Append by constructing a new tuple
after a group completes. Reuse group encodings thereafter; never append a
routed cumulative state in place of a native update.

Proposed interfaces, not existing APIs:

```text
native_change(actual_block_input, native_block_output, valid) -> masked FP32 epsilon
encode_group(delta, group_index, valid) -> SourceEntry(key, value), health
route(site, current, valid, *available_source_tensors) -> routed_current, health
forward_with_routes(native_inputs) -> native_classifier_logits
```

Register the new shared encoder, identities and six consumers exactly once
under `mod.depth_routing.*`. Do not duplicate native modules or register the
shared encoder under each consumer. Audit unique object ownership, ordered
optimizer membership and preservation of all original state-dict keys.

No live `history`, `last_delta`, route probabilities or current-jet tensors may
remain in module fields, buffers or hooks. No mutable closure may fetch a bank
that the outer forward later grows/clears. Keep source tensors graph-connected;
do not clone full histories, wrap existing tensors in `torch.tensor`, use `.data`
or detach anything to reduce memory.

Clear original pair bias/context and State-EV caches on success **and exception**.
Use explicit source tensors for backward so native cache cleanup is safe. Two
forwards before backward must not overwrite each other's routing history.
Reject unsupported sparse-pair, feature-only or alternate export paths instead
of silently returning native-only results under the candidate name.

## 10. Same-math implementation, checkpointing and cost

### 10.1 Bound the history and reuse its projections

There are at most three source entries, not eight cumulative snapshots or
sixteen sublayer histories. Encode a completed group once, share its key/value
tensors among consumers, and do not recreate a pairwise representation for
each history source. No new tensor has two particle axes.

For each consumer, calculate its small score tensor, softmax over depth, and
sum values in increasing group order. A fixed loop over at most three groups
is acceptable. Do not repeatedly stack/copy all `[B,N,J,4,32]` source values
just to express a tiny weighted sum. A small `[B,N,4,J+1]` score stack is fine.
Use the explicit head/channel layout; do not let a broadcast silently mix the
jet, particle or head axes.

Per rank at local B=256, N=128, the three raw FP32 group changes occupy 48 MiB;
projected FP16 keys occupy 12 MiB and FP16 values 24 MiB. One FP32
`[B,N,128]` mixture or correction is 16 MiB. GPU memories are separate, not
a pooled two-device allocation. These are **not a peak-memory estimate**:
unfinished deltas, FP32 norms, casts, contiguous copies, autograd references,
checkpoint workspaces and the native State-EV computation add to the peak.
Do not claim all earlier native activations become free because the bank is small.

### 10.2 Pure checkpoint boundaries

Retain existing native State-EV chunk checkpointing. In the first version,
also checkpoint each of the three source encoder calls and each of the six
consumer calls when training with gradients. Use non-reentrant checkpointing,
with explicit graph-connected inputs and no randomness in these functions.
`preserve_rng_state=False` is appropriate only for these pure new functions.

The encoder returns key, value and small tensor health evidence. A consumer
receives current hidden, valid mask and explicit key/value tensors for each
available group, plus its parameters/group identities through an audited pure
callable. Prefer a flattened tensor argument list with a fixed site-specific J
over a closure referring to a changing source list. Do not detach sources or
recompute them from a module's current mutable bank in backward.

Group encoding recomputes its norms/projections, not native blocks. Consumer
recomputation repeats only query, depth scores, mixing and output/addition.
It never reexecutes native dropout, trimmer, pair stem or BN, never appends a
source and never updates diagnostic counters. Keep the delta extraction outside
these checkpoints. Test cache clear and two forwards before backward explicitly.

Use the API supported by the frozen environment; see the official
[PyTorch checkpoint documentation](https://docs.pytorch.org/docs/stable/checkpoint.html).
Do not upgrade Torch or change numerical settings to accommodate an example.
Disabling only these new pure checkpoints may be tested as same-math execution
after equivalence/memory checks, but not as an unrecorded runtime substitution.

### 10.3 What compute can and cannot be predicted

At N=128, source and consumer linears add **28,311,552 multiply-accumulates per
jet** for their forward projections, counting every zero-initialized output
matrix as executed. Under a two-FLOPs-per-multiply-add convention that is about
56.6 MFLOPs. This excludes norms, score/mixing work, casts, backward, native
work and checkpoint recomputation. It is not total inference/training FLOPs.

The method is O(B*N*number_of_depth_sources), in addition to its fixed-width
projections, rather than a new O(B*N*N) relational path. That is a reason to
test it as a compute-conscious idea, not a walltime forecast. FP32 output
GEMMs, small kernels, bandwidth, retained graphs and data loading can dominate
simple arithmetic estimates. Measure real training, latency and throughput.

## 11. Exact parameter inventory and deployment

| Added component | Count |
| --- | ---: |
| Shared bias-free W_K, `128 -> 64` | 8,192 |
| Shared bias-free W_V, `128 -> 128` | 16,384 |
| Three group key identities, `3*4*16` | 192 |
| Six affine query LN128, `6*256` | 1,536 |
| Six bias-free W_Q, `6*128*64` | 49,152 |
| Six bias-free W_O, `6*128*128` | 98,304 |
| Non-null priors, `4*(1+1+2+2+3+3)` | 48 |
| **Total added** | **173,808** |
| **Full deployed candidate** | **2,501,270** |

Source LN, fixed null and masks add no parameters. Overhead is approximately
7.47% over the 2,327,462-parameter base. The implementation asserts the expected
count, parameter names/shapes and unique ownership; local tests check them.
A mismatch blocks admission; do not just revise the expected constant.

No auxiliary-only modules exist: training/deployed trainable counts are the
same. Strictly reload the **whole routing candidate** for FP32 inference. It
cannot be exported to an unchanged native model by dropping routers and still
be called the same classifier. Include architecture/science metadata with
selected weights; reject native-only or partially loaded candidate checkpoints.

## 12. Independent package and implementation boundaries

Implemented package/entry-point boundaries; tested commands are in the README:

| Location | Responsibility |
| --- | --- |
| `part_ev_depth_routing/config.py` | Exact science, shapes, counts, recipe, numerics and SPORC two-A100 resources |
| `routing.py` | Shared source encoder, six consumers, masks and pure checkpoints |
| `oracles.py` | Independent small source/consumer loops and active integration oracle |
| `native.py` | Candidate-independent native-control factory for scoped provenance |
| `model.py` | Explicit native forward, actual-input deltas, history scheduling and inventory |
| `verification.py`, `restart.py` | Native identity, active-path, learning, numerical and state probes |
| `diagnostics.py` | Detached route/null/source and intervention summaries |
| `benchmark.py`, `evidence.py` | Actual two-A100 measurements and independent per-rank raw-evidence admission |
| `engine.py` | Full CE training, complete restarts, checkpoint selection and full-validation evaluation |
| `protocol.py`, `submission.py`, `status.py` | Frozen identities, reviewed control policy, safe queues/recovery and progress |
| `README.md` | Actual status and tested SPORC tier3 plan/queue/review/recovery commands |
| `scripts/run_part_ev_depth_routing.py` | Frozen worker phases, no submission on import |
| `scripts/submit_part_ev_depth_routing.py` | Controller CLI and explicit authority |
| `sbatch/run_part_ev_depth_routing.sh`, `sbatch/submit_part_ev_depth_routing.sh` | SPORC tier3 workers/public entry points |
| `tests/test_part_ev_depth_routing_*.py` | Math, model, runtime, evidence, launcher, recovery and status tests |

Locked science ID `selective_delta_depth_routing_v1`, schema
`part_ev_depth_routing_v1`, candidate run ID `DEPTH_ROUTING_STATE_EV_LAYERWISE`,
control ID `LW_STATE_EV_CONTROL`. Use a fresh owned campaign subdirectory under
`checkpoints/part_ev_depth_routing/`.

Reuse audited stateless native loader, metric, Ranger, checkpoint and controller
utilities. Do not alter installed Weaver, another method's globals, current
launchers, old source manifests or existing campaign artifacts. An instance-local
forward specialization is acceptable; process-global monkey patches are not.
Do not import a different frozen trainer into the same module namespace merely
to bypass source/environment checks.

## 13. Mathematical and full-model correctness tests

### 13.1 Independent router oracle

Write a small FP64 reference with explicit loops over jets, particles, heads
and depth. It must not call the optimized score/mixing helper. Check source LN,
raw signed values, identities, priors, null, all shapes, head concatenation,
output projection and native-dtype-preserving residual addition.

Compare outputs and gradients with respect to current inputs, every source,
Q/K/V/O, group identities, norms and priors. Cover J=1/2/3, asymmetric heads,
mixed masks, zero/tiny/large finite deltas, constant-channel deltas, nearly
one-hot source/null choices and logits with a wide finite dynamic range.

Catch specifically:

- Softmax over particles/batch instead of depth; dropped null renormalization.
- Head-averaged routes replacing four separate value mixtures.
- Normalizing raw values, adding projection biases or changing source magnitude.
- Wrong group identity, source ordering, future source or half-complete group.
- Padding contributions and masking NaNs only after arithmetic.
- Current-state-independent weights accidentally produced by a cached query.
- A nonzero correction when all value sources are zero.

At plan-writing time a small FP64 calculation matched a vectorized four-head
mixture and all tested gradients to explicit loops. A toy recurrence also
checked direct routing-copy exclusion. These are design sanity checks, not
an implemented candidate's test suite or GPU admission evidence.

### 13.2 Test the history, not just the softmax

Use distinguishable tiny deterministic blocks with known native changes and
known nonzero routing injections. Record actual inputs/outputs and verify every
epsilon, completed group and site's availability against an independent trace.
Explicitly show that H4-H2 contains earlier injections whereas Delta_2 does not.
Repeat with a quantized/native-FP16 input so subtracting ideal C instead of the
effective actual-input change is detected.

For an identity native block its epsilon is zero even with nonzero routing;
the direct input-gradient contribution through `block(R)-R` cancels. For an
active differentiable block, check the full chain-rule gradient through both
terms and prior routers. Reject `detach` on either endpoint. This should catch
a gradient shortcut even when its forward deltas look correct.

Assert no source-encoding call for blocks 7/8, one forward encoding per group,
and exactly six forward consumers. Backward checkpoint recomputation is counted
separately and must never execute native blocks, BN or history append operations.

### 13.3 Native identity and active integration

The approved [typed BatchNorm identity correction](NATIVE_IDENTITY_CORRECTION.md)
uses existing FP32 forward bounds only for post-forward registered BN running
means/variances, even in AMP probes. Initialization/copy/restoration, parameters,
other buffers, integer counters and RNG stay exact. This versioned admission
change requires a fresh full benchmark; it never patches frozen jobs in place.

1. Build control/candidate from the same seed. All original parameters, buffers,
   registration order and native RNG state must be identical; total candidate
   count is exactly 2,501,270. No duplicated source or native modules.
2. With zero W_O, match logits, CE, original-parameter gradients, BN buffers,
   trimmer/dropout RNG advancement and original hidden dtypes against the native
   model. Check incoming/outgoing dtype and original input storage at each block.
3. In disposable models set all native State-EV output matrices and all six
   routing outputs to controlled nonzero values. Compare an uncheckpointed,
   simple history/oracle forward against optimized integration and gradients.
   Zero-output tests alone cannot validate source choice or integration timing.
4. All eight original particle blocks, both class blocks, one trimmer, embed,
   pair stem and native layerwise bias binding execute in original forward order.
   Routed R_l enters both attention and the native skip path. The State-EV
   receiver/sender functions must see those enriched block queries.
5. Isolate a route-dependent scalar loss; show gradients reach early native
   blocks, their State-EV branches and pair stem, plus later consumers. Native
   learning and source gradients must not be frozen by history caching.
6. At fixed current state, change one source and verify content-sensitive
   routing/output; at fixed sources, change current state and verify routing.
   Perturb another jet in eval and show no cross-jet interaction in the addition.
7. Apply the same particle permutation to features/vectors/mask and compare
   predictions. Depth identity stays fixed; particle array position carries no
   learned embedding. Native training BN dependence on batch is not this test.
8. Test valid lengths 1/2/3/17/65/97/128, mixed masks, empty rejection and
   singleton gradients. The new router needs no off-diagonal pair.
9. Two forwards before backward, exception then successful forward, cache clear
   before backward and train/eval transitions must not reuse stale source state.
10. Vary labels/filenames/observers with model inputs fixed; forward is unchanged.
    Labels are used only by CE. No optional diagnostic may affect the next update.

## 14. Optimization, precision, restart and export tests

Run checkpointed versus uncheckpointed active math with all source groups and
all six sites. Compare new/native parameter gradients and source-input gradients,
not only logits. Verify new pure recomputation leaves native dropout/BN/RNG and
State-EV cache lifetimes unchanged. Exercise the native 64-receiver chunk boundary.

Observe actual dtypes in native operations, Q/K/V, source/current LN, every
depth softmax and all six FP32 output projections. Observe restoration to the
native hidden dtype at every site and all-FP32 validation/export. A blanket
"every new linear is FP16" audit is wrong; identify the six W_O exceptions by
name without disabling native or other candidate precision checks.

Run the 16-successful-update actual Ranger probe and prove each intended new
component learns. Test a controlled AMP gradient overflow: no parameter or
Lookahead advancement, attempted-update/skip counters advance under the frozen
policy, scaler state is saved, and the next finite update succeeds. A forward
nonfinite source or correction is an error, not an accepted calibration skip.

Immediate model/full-Ranger/GradScaler/RNG save/load must be exact. From a
populated actual optimizer state, compare seven-update uninterrupted, repeated,
disk-roundtrip and resume-after-three trials. Cross a Lookahead boundary and a
small validation boundary. Check inputs, attempts/successes/skips, LR/scale,
all counters, backbone SyncBN, slow weights, moments and full candidate state.

Separately test actual ROOT train/validation iterator continuation by replaying
consumed raw batches and restoring native model RNG **after** replay. Synthetic
fixture cursor success alone is not real-stream evidence. There is no saved
per-jet depth bank: each forward reconstructs it from current inputs.

Strict full-candidate FP32 export/reload must reproduce logits. Missing/extra
router keys, wrong source policy, changed head ordering, native-only exports
or incompatible architecture identities must fail clearly.

### Predeclared numerical contract

| Comparison | Required bound |
| --- | --- |
| Tiny independent FP64 math / gradients | `rtol=1e-9`, `atol=1e-10` |
| Equivalent FP32 forward | `rtol=1e-5`, `atol=1e-6` |
| Equivalent FP32 gradients | `rtol=1e-4`, `atol=1e-5` |
| Equivalent AMP forward | `rtol=2e-3`, `atol=2e-3` |
| Equivalent AMP gradients | `rtol=1e-2`, `atol=1e-3` |
| Two-rank versus global-batch FP32 reference, dropout/trimming disabled and common length | Forward `rtol=5e-4`, `atol=2e-5`; gradients `rtol=2e-3`, `atol=2e-5` |
| Rolling floating restart state | elementwise error `<= min(1e-4, 1e-5 + 1e-4*abs(reference))` |
| Rolling loss | error `<= min(2e-4, 1e-4 + 1e-5*abs(reference))` |
| Immediate state, input/RNG/counters/skip/LR restoration | Exact |

Nonfinite values always fail. Freeze these bounds before the GPU benchmark.
Report first divergence, worst tensor path, maximum errors and all compared
components. Later floating BN/moment trajectory error may be bounded; immediate
restoration and stochastic decisions remain exact. No equality removal or
tolerance expansion solely to obtain a pass. A numerical-policy change requires
explicit diagnosis, a new version and review.

## 15. Mechanism diagnostics and what they establish

Use bounded disposable eval fixtures and low-frequency detached train summaries,
not activation archives over 100M jets. Report:

- Per-site/head depth and null probabilities, entropy, source preference and
  variation across particles/jets/classes/multiplicity slices. Entropy must use
  the finite `0*log(0)=0` convention for underflowed zero probabilities.
- RMS/norm of each native group and routing correction relative to the incoming
  stream, and the fraction of corrections lost at native-dtype rounding.
- Per-site output/query and shared key/value/identity/prior update/gradient
  norms, plus native block gradient distribution.
- Source cosine similarities and direct-copy-exclusion checks; distinct
  source formulas do not guarantee empirically diverse information.
- Selected-checkpoint train CE, validation curves and all classwise errors,
  distinguishing underuse, unstable optimization, overfit and redundant routes.

On a common active-model fixture, separately intervene by forcing null; using
prior-only/static routes; zeroing one source's **value while preserving its
key**; dropping a source and renormalizing including null; or swapping group
identities. These are different interventions and must be labeled accurately.

Restore modes, RNG, buffers and any temporary weights. The next actual training
update must match a run without diagnostics. Do not adapt penalties, reset
heads, change history groups or add diversity losses in response to these plots.
High route contrast is not a classification gain; uniform routes are not proof
of failure. Sensitivity interventions are not substitutes for trained ablations.

## 16. Full training, selection and evaluation contract

Fresh seed 101, official 100M training pool, global clean batch 512 split as
256 per A100 across two same-node DDP ranks, with backbone SyncBatchNorm.
One training loader worker per rank (two total), and two validation workers on
rank zero; continuous rank-sharded training streams and a separate continuous
validation stream. Keep original feature selection, mask/wrap/trimming, strict
I/O and fetch policy, using the established two-rank file-order/sharding policy.
Do not double the global batch, LR, updates or exposure when using two GPUs.

- Full **1,000,000 attempted updates**, nominally 512M exposures. Record actual
  successful optimizer updates and AMP skips separately; do not label attempts
  as guaranteed successful updates or count data replay as new learning.
- Original Ranger: RAdam betas `(0.95,0.999)`, epsilon `1e-5`, weight decay zero;
  Lookahead alpha 0.5 every six successful steps. One ordered optimizer over
  all native and new parameters; no extra LR group, teacher or EMA.
- LR `1e-3`, zero-based 20k-step milestones 35..49; multiply by
  `0.01**(1/15)` at each of fifteen decays, ending at `1e-5`. The first decay
  applies to one-based attempt **700,001**. Use the existing LR function.
- No new warmup, clipping, label smoothing, dropout, loss, exposure, optimizer
  substitution, early stopping or schedule shortening.
- Fifty checks after every 20,000 attempts, 1.28M events each. They are not
  full-dataset epochs. Do not recreate the validation iterator at every check.

Select highest validation accuracy, retaining the first tie. Report AUC and
rejection at that same checkpoint; do not choose a different checkpoint for
each signal/operating point. Finish the full step/check budget before final
evaluation. Compare equal-cutoff curves and final results, not unequal maxima.

Evaluate balanced **full-5M validation**, preserving all established metrics:
accuracy, macro OVO/OVR AUC, confusion matrices and signal-versus-QCD rejection.
This population overlaps checkpoint-selection validation and is not independent.

```text
D_s = p_s / (p_s + p_QCD)
R50 = 1 / QCD_acceptance at 50% signal efficiency
relative rejection change (%) = 100 * (R_candidate / R_control - 1)
accuracy difference (pp) = 100 * (accuracy_candidate - accuracy_control)
```

Use the existing tie/discriminator conventions, 30%/50% points where declared,
Hqql at 99% and Tbl at 99.5%. Preserve thresholds, target/achieved efficiencies,
signal/background totals and pass counts. Zero accepted QCD does not define a
precise finite rejection: report empirical status and uncertainty/limits.
Account for signal-threshold uncertainty and common events in comparisons.

Freeze pT/multiplicity slices and any tradeoff policy before final assessment.
Report unfavorable channels too. Higher accuracy does not imply higher R50;
do not invent a combined score or choose only a favorable working point afterward.

Keep the independent **20M test population unopened** during architecture,
checkpoint, hyperparameter and candidate selection. Freeze finalists, seeds,
metric code and operating-point definitions using validation, then evaluate
under an explicitly reviewed final protocol. A standard fixed-efficiency ROC
threshold on the evaluation population must be stated as such and never used
to retune the model. Automatic development production ends at full validation
and reporting, not an unrequested independent-test job.

Confirm promising effects with matched additional seeds and appropriate trained
controls before strong generalization/mechanism claims. Follow-ups are separately
approved, not automatic extra arrays or a hidden validation/test search.

## 17. Matched control reuse and later trained ablations

The primary control is the full unchanged LW State-EV under the **same two-A100,
DDP/SyncBN, local-batch-256 training/numerical/data recipe**, not a cross-platform
historical score. A one-GH200/native-BN control is not interchangeable.
Planning must explicitly choose one of:

- **Fresh control:** reviewed plan prints that it will submit two full trainings,
  native and candidate, with independent evaluation jobs. No silent extra arm.
- **Reuse control:** an absolute completed control reference, authenticated before
  admission. Verify native initialization/relevant source, data/loader ordering,
  masks/trim, RNG, BN/precision, optimizer/exposure/LR, all fifty checks, selection,
  restart history, completion, selected weights and full-5M prediction/metric
  hashes. Missing or incompatible evidence blocks reuse.

Use a scoped, versioned native-control identity. Irrelevant new method/docs can
differ between source snapshots; meaningful native/loader/optimizer/runtime
changes cannot be ignored. Avoid both a whole-repository hash requirement that
rejects harmless additions and a blanket compatibility override that ignores
scientific differences. Never import an old frozen worker into this process
to resolve a namespace/provenance mismatch.

Reuse is read-only; the new report references authenticated artifacts and does
not rewrite old manifests, results or checkpoints. A compatible control can
serve several of the five new methods. If reuse fails, require a declared,
reviewed fresh-control plan rather than silently retraining it. Regardless of
scientific control reuse, benchmark fresh disposable native and candidate models
on the same two-A100 allocation to measure current costs. The two SPORC methods
may share one completed control only if their relevant execution identities
match; do not silently train a separate control for each method.

For a promising effect, prioritize separately approved trained comparisons:

1. **Static depth mixture:** same completed native-update sources and null,
   but input-independent learned depth weights. This asks whether generic
   learned skip connections suffice. If Q/K/identity pathways are unused,
   disclose reduced active parameters/compute; retaining dead weights does
   not make it an exact capacity control.
2. **Current-state adapter/capacity:** a residual adapter with reported capacity
   and compute, no old-state retrieval. Match meaningful trainable capacity
   and exposure where feasible, rather than calling any wider network equal.
3. **Cumulative versus native-update sources:** tests the source hypothesis;
   fully identify the changed history recurrence, especially routed copies.
   Do not switch source definitions inside an admitted run.
4. **Head/source granularity:** one route versus four, or other grouping/site
   choices, only under an explicitly budgeted validation study. Eight-block
   per-sublayer history is not a free same-math speed optimization.
5. **Generality/interaction:** later ParT / ParT+route / LW State-EV /
   LW State-EV+route comparisons, if needed for a broader paper claim.

None are automatic extra production arms. Dynamic route plots or source-zeroing
interventions alone cannot establish the corresponding trained contrast.

## 18. SPORC tier3 resource and distributed runtime contract

| Item | Initial requirement, verified on actual nodes before submission |
| --- | --- |
| Platform / partition | Linux x86_64 on `sporcsubmit` / `tier3` |
| Account | `reu-aisocial`, subject to live account/QoS permission checks |
| GPU | Two visible same-node A100s for benchmark/train; one A100 for evaluation/inference; record actual variant/memory/capability/driver |
| Batch | Train global 512 / local 256; rank-zero validation and final evaluation 512; deployed throughput probe 256 |
| Normalization / launch | Convert backbone BN to SyncBN before same-node two-rank DDP; one process per GPU, NCCL backend |
| GPU-job CPU / host RAM | 8 CPUs / 128 GiB per allocation, not per rank |
| Threads | Torch/OMP/MKL two per rank; OpenBLAS one |
| Loader workers | One training worker per rank; two validation workers on rank zero |
| Existing Python | `/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python` |
| Existing dataset | `/home/ryreu/atlas/datasets/JetClass` |
| Repo / campaign root | `/home/ryreu/atlas/Fresh_check` / new owned checkpoints subdirectory |

Do not install packages, rebuild/delete environments, change data files, copy
datasets, change precision/batch or substitute another GPU to pass admission.
Sanitize inherited submit-time Slurm/distributed/Python-path overrides; preserve
the worker's actual Slurm-provided `CUDA_VISIBLE_DEVICES`. Launch benchmark/train
with `torchrun --standalone --nproc_per_node=2 --max_restarts=0`, bind local ranks
0/1 to their GPUs, and require world size two on one host. Evaluation uses one
process/GPU and no process group. Disable user-site and bytecode writes in source.
Expect 40-GB-class A100s, not an 80-GiB GH200 memory floor: admit each rank below
90% of its actual reported capacity and use the measured GPU/memory cohort in
production. Do not assume two A100s are faster than one GH200; rebenchmark.

Environment identity must use stable interpreter site-package distribution
discovery, not transient `sys.path` additions after optimizer construction.
Reject genuine dependency, runtime and imported-source drift without reintroducing
the old false mismatch from lazily visible setuptools-vendored packages.

Initial phase requests: prepare 2h CPU/8 CPUs/64 GiB; paired benchmark **5h30m**
with two A100s/8 CPUs/128 GiB and a 5h internal deadline; summary 15m CPU/
2 CPUs/4 GiB; dispatch 30m CPU/2 CPUs/4 GiB; report 1h CPU/2 CPUs/8 GiB.
Training/evaluation times are derived later from actual measurements for each arm.

### Distributed obligations; no architectural redesign

Reuse audited SPORC DDP utilities from the workspace/state-production pipelines,
not the Tigris-only class-hypothesis launcher. Use common construction seed 101
and broadcast rank zero's model/new parameters and buffers before optimizer
construction; reset stochastic streams using the established `101+rank` policy
after loader setup. Keep native per-rank trimming and disjoint rank/worker file
shards; never broadcast one rank's batch or pad both ranks to a new common
training length for convenience.

Use all trainable parameters with `find_unused_parameters=False`. Add actual
two-rank tests for zero-output identity and active gradients, global-batch CE/
gradient equivalence with dropout/trimming disabled and common N, singleton/
unequal-length ranks, checkpoint recomputation and complete restart. Do not
claim padded unequal-length native/SyncBN runs are exact concatenated global-
batch equivalents. The added router itself uses only local LN/math: no new
cross-jet normalization or attention all-gather.
Coordinate bad input/loss/health and stop decisions; require identical scaler,
overflow-skip, successful-update and Lookahead schedules across ranks. A skip
must not update either replica. A failed rank aborts the job and blocks dispatch.

Training-time validation is rank zero's **unwrapped** model in eval mode, using
saved SyncBN running statistics and no training collectives. Peers wait with
bounded coordination heartbeats, not a timeout-prone long blocking collective.
Keep the separate full-validation job and inference probes single-A100/non-DDP.
Checkpoint shared model/optimizer state only after replica agreement, plus
every rank's RNG, trimmer, scaler and consumed train cursor and rank zero's
validation cursor. Replay each rank's own stream before restoring its RNG;
do not resume a one-GH200 checkpoint or silently change world size.

## 19. Benchmark evidence and admission

Benchmark a fresh frozen campaign. Native and candidate benchmark models are
disposable; none become production initial weights. Time both on the same
allocation/settings and document execution order and cold filesystem/startup
effects. Do not pretend the second arm necessarily sees the first arm's cache state.

Minimum evidence for each architecture:

1. Device versions of the applicable math, identity, active-gradient, source
   scheduling and precision tests, 16-successful-update learning probe and
   seven-update full-state restart comparisons. CPU tests are not CUDA admission.
2. Twenty warmup and **4,200 measured real ROOT training attempts**, with
   `[1000,1000,1000,1000,200]` timing windows. All native/route paths execute,
   including zero-initialized outputs. Measure trained nonzero routes too.
   Record raw batch fingerprints, loss, scale/skips/successes, parameter changes,
   valid multiplicities and phase timing. No synthetic-only throughput claim.
3. Full-N=128, global-batch-512/local-batch-256 training stress on both ranks,
   ten warmup plus forty measured synchronized attempts. Peak allocated memory
   below 90% on **each** device; record per-rank reserved peaks and whole-job
   process/host high-water memory including both processes and loader children.
4. **128k-event end-to-end FP32 streaming validation at batch 512**, including
   real fetch/inference/metric costs, plus full-N=128 batch-512 validation stress.
5. Strict full-candidate FP32 reload; inference throughput batch 256 with ten
   warmup plus twenty measured forwards, and batch-one latency with ten plus
   one hundred. Record multiplicity/precision and compare fresh native too.
6. Timed complete restart transfer/serialization/atomic write and read/load;
   separate selected-weight writes; 100k-event prediction NPZ write/read and
   representative per-file startup cost.
7. Synthetic full-5M CPU merge and actual metric/rejection code timing with
   correct class counts. No independent test set is opened for benchmarking.
8. Tiny profiles, at most two jets and 32 particles, for native backbone,
   delta extraction, source encoding, each consumer's query/score/mix/output,
   backward, optimizer and strict export. Positive CPU and/or device attribution
   counts; do not require both for every GPU stage.

Require evidence from both ranks, actual DDP/SyncBN and rank-sharded ROOT replay.
Measure global jets/s as `512*attempts / slowest_rank_seconds`, not the sum of
two already-global rates. Validation timing includes rank-zero work and peer
waiting/coordination. No one-GH200 timing or single-rank probe admits this job.

Require finite values, real learning, all expected stage coverage and AMP skips
**below 5%** over measured windows. Calibration cannot hide sustained skipping.
Authenticate the six FP32 output-projection exceptions and preservation of
native hidden dtype; don't trust an enum claiming AMP is enabled.

Raw records must include schema/science/source/data/runtime identity, exact
inventory, per-window evidence, precision, numerical comparisons and restart
results. Summary/controller recomputes gates from required raw evidence instead
of trusting a top-level `passed` boolean or Slurm's `COMPLETED` state. Missing,
forged, incompatible, incomplete or timed-out records block production.

Do not auto-reduce batch/length, detach source history, drop checkpoint/state
coverage, remove a route, weaken tolerances or switch precision to obtain a pass.
If the benchmark does not fit its deadline or resources, diagnose and request
a versioned resource/design revision. No trained checkpoint accuracy threshold
is imposed on a disposable benchmark.

### Measured runtime requests

For each architecture, let s be the slowest valid measured window's seconds
per attempt, V the end-to-end 128k validation time, W the latest full-restart
write/transfer time, S the selected-weight write time and C cold/startup overhead:

```text
train_seconds = 1_000_000*s + 50*10*V + 1_102*W + 51*S + C
train_hours = ceil(1.30 * train_seconds / 3600)
```

The restart allowance covers periodic and validation-boundary writes plus
initial/final overhead. Project evaluation from full-5M FP32 processing,
fifty prediction-file I/O/startup costs, checkpoint load and CPU merge/metrics,
with the same 30% margin. Do not count metric work twice if a measured phase
already included it; publish the decomposition. Queue and replay costs remain
additional uncertainties. Training-allocation GPU-hours are **two times the
entire allocated walltime**, including validation/peer waiting; separate
single-A100 evaluation allocations count once. Report benchmark/retry cost too.

Reviewed default ceilings: 480h training, 24h evaluation, or stricter current
Slurm partition/account/QoS limits. A larger measured recommendation **fails**;
never clamp it to the ceiling and label it admitted. The intended production
is one long allocation per arm, not automatic three-day segments/retries.

## 20. Reviewed benchmark-to-production pipeline

Implemented public modes: `plan`, `benchmark`, `pipeline`, `review`, `dispatch`,
`status`, `resume`. See the README for actual tested flag combinations.
Require explicit `control-mode=fresh|reuse`; reuse takes an absolute completed
control reference. Mutating production modes require reviewed authority.

- `plan`: read-only scientific/control/source/resource/storage preview. Mark
  unaudited reuse as provisional; do not create files or submit anything.
- `benchmark`: CPU prepare -> paired two-A100 DDP benchmark -> CPU summary only.
- `pipeline`: the same chain plus a previously authorized CPU dispatch controller.
  Summary can run after any benchmark outcome, but returns nonzero unless
  admission is complete; `afterok` blocks dispatch after failure. A real pass
  should not require the user to queue production manually again.
- `review`: independently verify completed evidence and print actual per-arm
  walltimes, controls, GPU counts and storage. Read-only, no new admission writes.
- `dispatch`: recheck immutable evidence/control/runtime/source identity, live
  limits, storage and ownership; submit only the already reviewed production.
- `status`: read-only check-by-check results, common-cutoff comparison, phase/
  scheduler state, last logged attempt and percentage to the next 20k boundary.
  Reaching a boundary is not proof validation has finished; show stale logs.
- `resume`: explicitly approved same-arm/same-platform recovery from a complete
  checkpoint after terminal-job/artifact reconciliation; never an overlapping copy.

Fresh-control dispatch submits native and routing training independently,
`afterok` full-validation evaluation for each, then a report after both succeed.
Reuse dispatch submits only candidate training -> evaluation -> report with
authenticated old control artifacts. Print every job ID and the total number
of full trainings. No concurrency cap, unrelated campaign dependency, cross-cluster
winner selection, automatic cancellation or independent-test job is introduced.

### Frozen source and idempotent submission

Use committed source archives, complete file inventory/hash verification and
frozen science/runtime/data identities. Guard dirty/uncommitted scientific code,
path traversal, symlinks and foreign-owned outputs. Worker imports must resolve
to that snapshot, never the live checkout; later pushes/pulls must not alter
queued or running jobs. Do not overwrite another campaign's frozen source.

Use existing submission-lock order to avoid producer races, and check native
science ownership so an unnoticed duplicate control is not launched. Persist
an unknown submission intent **before** each `sbatch`; record only validated
Slurm job IDs afterward. Ambiguous/partial output requires scheduler accounting
reconciliation, not a blind retry. Use live queries and `sbatch --test-only`
before real dispatch. Nothing submits jobs on import or during local tests.

Test-only/plan paths must not mutate source/campaign/environment/data or read
the independent test set. No current jobs or artifacts are canceled or edited
by implementing this new pipeline.

## 21. Complete checkpoints, stop and explicit recovery

Save complete state only after an attempt has fully completed:

- All original/candidate parameters and backbone SyncBN buffers; all six routing
  outputs/queries/norms/priors, shared K/V and group identities.
- Full actual Ranger inner moments/cache, slow weights, Lookahead counter,
  optimizer ordering and GradScaler; not only best weights or inner RAdam.
- Per-rank Python/NumPy/Torch/CUDA RNG, trimmer/scaler state and consumed training
  batches; rank-zero validation cursor; synchronized attempts/successes/skips,
  LR/selection history and world-size/sharding/normalization/timing provenance.
- First-best checkpoint path/hash/check and current committed evaluation status.

Do **not** serialize a jet's depth history, projected source tensors, half-built
group, partially completed forward/backward or native pair cache. History is
derived model computation and must be reconstructed on the next batch.

Atomic latest checkpoint every 1,000 attempts, before/after validation and on
cooperative stop with a 900-second margin. Preserve selected weights atomically
before committing their metadata. Checkpoint write failure stops without
deleting the previous complete state. Latest state and selected model serve
different purposes; never restart training from selected weights alone.

Coordinate that stop/save across both ranks; no rank exits while its peer still
expects training collectives. Recover only with the same two-rank shard and
normalization policy.

A partial failure rolls back to the previous complete attempt. Replay each
rank's consumed ROOT batches without forward/backward/optimizer work, then
restore that rank's saved native RNG before model execution. Replay time consumes
the new allocation. A
pre-validation committed cursor allows an interrupted check to be repeated
without changing future validation selection/order. Resumable final-evaluation
chunk hashes must bind the selected model and exact science/data identities.

Before training completion require all 1M attempts, all fifty validation checks,
valid selection/hash and complete state. An orderly but incomplete stop returns
nonzero, e.g. 75, blocking downstream `afterok` evaluation. Explicit recovery
must establish old training/evaluation/report jobs are terminal or reconciled;
unknown accounting is not permission to submit another copy. Do not silently
reset an output, reuse a failed partial state or migrate across platforms.

## 22. Storage, outputs and scientific reporting

Reuse the existing data and environment. No new dataset copies, persistent
depth/latent features, growing attention logs or retained production profiler
traces. Give disposable benchmark artifacts and production separate owned paths.

Conservative initial output budget for P deployed/trainable parameters:

```text
arm_output(P) = 51*(8*P + 1 MiB)
              + 3*(24*P + 16 MiB)
              + 5_000_000*48 + 64 MiB + 1 GiB
```

This allows selected/atomic weights, full latest restart plus temporary copies,
ten-float32-logit/int64-label predictions and miscellaneous output. Add a 2-GiB
benchmark budget and one shared 4-GiB reserve. At the analytic counts, initial
floors rounded upward are **8.51 GiB with reused control results**, or **10.93 GiB
for a fresh native/candidate pair**. Compute exact bytes from frozen counts and
subtract already owned outputs rather than reserving the same bytes repeatedly.
Two training GPUs do not mean two persistent model/optimizer copies: verify
replica agreement, write shared state once and include both rank states. Account
for any genuinely duplicated output in the measured budget rather than hiding it.

Honor the user's storage override: hard gate only this campaign's remaining
owned output budget plus shared reserve. Other campaigns' speculative future
reservations are advisory, including stale/corrupt foreign reservation records.
Real low free space still stops safely. No automatic file/environment deletion,
old checkpoint cleanup or data mutation is authorized.

Artifacts include launch/science/source/control/data manifests, raw benchmark,
summary/admission, submission/recovery journals, exact inventory, checks/latest
restart/selected weights/completion, hashed resumable predictions and JSON/MD
reports. Record reuse provenance without copying/mutating foreign artifacts.

Report accuracy/common-cutoff curves, AUC, all rejection points and underlying
counts/uncertainty; all unfavorable channels; actual precision/BN/runtime;
source/null diagnostics; parameters; inference latency/throughput; native versus
candidate training/memory cost and restart/skip history. Use scheduler elapsed
times times allocated GPUs, including retries, for allocated GPU-hours when
accounting exists. Partial profiler FLOPs and analytic projection MACs are not
complete full-training FLOPs or a substitute for measured cost.

## 23. Implementation order and definition of ready

1. **Pin source/control/runtime:** all-eight LW State-EV, native dtype/initial
   identity, data/recipe, selected control mode and SPORC two-A100 resources.
2. **Implement independent small oracles:** block-delta recurrence, causal
   availability, head-specific null-enabled router and gradients.
3. **Build explicit integration:** preserve native blocks/calls, record actual
   inputs, create immutable completed groups and reuse source encodings.
4. **Complete the active candidate:** all six independent consumers and shared
   encoder, identity initialization, gradient paths and exact 2,501,270 count.
5. **Optimize only identical math:** pure checkpoints, no redundant history
   copies, native hidden dtype, audited FP32 exceptions, memory/cost accounting.
6. **Prove integrity:** learning, overflow, full-state roundtrip/trajectories,
   real ROOT replay, source lifetime, complete FP32 export/evaluation.
7. **Build operational workflow:** fake-Slurm tests for resources/dependencies,
   explicit controls, authority, source freezing, duplicate/ambiguous submits,
   storage override, cooperative stop, terminal-state recovery and status.
   Publish actual tested queue/review/recovery commands; do not submit during
   implementation. Reuse only utilities whose contracts genuinely match.
8. **Collect actual two-A100 admission:** run the approved benchmark, verify all
   raw numerical/memory/runtime evidence and per-arm walltime ceilings.
9. **Run approved full production, assess and confirm:** full validation first,
   then separately authorized trained controls/seeds/frozen independent testing.

Benchmark-ready means real local code/tests/docs and a dry-run isolated
two-A100 DDP tier3 pipeline, not this MD or a parameter arithmetic check.
Production-ready means the actual reviewed controller/trainer/evaluator exists; dispatch still
requires new GPU admission. Scientific success means credible matched accuracy/
rejection benefit at measured cost, not merely successful engineering.

### Relevant existing entry points

- [LW State-EV build and counts](model.py).
- [Native dtype/source metadata and EV wrapper](../part_ev_fullscale/model.py).
- [Original State-EV math and pure chunk checkpointing](../part_ev_message_study/model.py).
- [Optimized full state messages and cache lifetime](../part_ev_state_speed/model.py).
- [Layerwise bias binding/cleanup](../part_layerwise_screen/model.py).
- [Explicit native-forward integration precedent](../part_ev_workspace/model.py).
- [Ranger complete state](../part_ev_fullscale/optimizer.py).
- [Full recipe and exact LR arithmetic](../part_ev_fullscale/protocol.py).
- [Strict continuous ROOT loaders](../part_ev_fullscale/data.py).
- [Declared metric/rejection conventions](../part_ev_fullscale/metrics.py).
- [Existing paired workflow/resource precedent](../part_ev_workspace/README.md).
- [Recovery/precision/data-state precedent](../part_ev_masked_predictive/README.md).
- [Separate class-hypothesis plan](CLASS_HYPOTHESIS_REASONING_PLAN.md).

**End goal:** let later native State-EV reasoning retrieve useful earlier native
changes selectively, without replacing the working backbone or hiding shortcut
copies, numerical changes, training exposure, extra capacity or evaluation bias.
Whether it actually helps is the experiment, not a conclusion of this plan.


