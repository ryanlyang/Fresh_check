# Class-hypothesis-conditioned relational reasoning on full LW State-EV

Recorded: 2026-11-29. **Implementation added 2026-11-30:** model, local tests,
Tigris paired benchmark, reviewed automatic production/evaluation/reporting and
explicit recovery are in [the implementation package](../part_ev_class_hypothesis/README.md).
Actual-GH200 numerical/fit/speed admission remains pending; this document does
not authorize or submit jobs. This refines Candidate A in the
[five-direction overview](FIVE_NEXT_STATE_EV_DIRECTIONS.md).

**Deployment decision from the user: target Tigris only, using one GH200.**
Implement its benchmark, reviewed automatic production dispatch, full training,
evaluation, reporting and explicit recovery for that platform. Do not build a
new SPORC/two-A100 implementation, cross-cluster race, or multi-GPU variant for
this method. Existing SPORC and Tigris jobs/campaigns remain unchanged.

The design below is a performance-focused first experiment, not an established
optimum or a prediction of a particular accuracy/rejection gain. Architecture,
correctness, actual GPU admission and scientific benefit are separate milestones.

## 1. Objective and scientific hypothesis

Improve held-out accuracy and physics-relevant signal-versus-QCD rejection over
the **complete, noncompact, standard-relations, all-eight LW State-EV** reference.
Keep its particle reasoning and its native classifier route. Add a shared,
late-stage decoder whose queries represent competing class hypotheses and whose
readout can collect relationships relevant to those hypotheses.

Examples of the questions the model can learn are: which evidence distinguishes
Hbb from Hcc, which particle configurations support Tbqq, and which instead
support QCD? These are examples, not physical definitions assigned to the queries.
Every jet evaluates every class; its true label never selects the forward path.

The hypothesis is **decision-dependent access to contextual relational evidence**.
It is not a claim that ordinary class attention is blind to classes or that the
reference cannot represent these functions. A useful result must exceed what
extra generic readout capacity and node-only class queries explain.

The new path should help classification gradients shape both final particle
representations and the existing final-block pair features. It is a trained
part of the deployed classifier, not an auxiliary task discarded at inference.
There is no ten-backbone ensemble or externally trained teacher.

### Prior work and distinction from existing experiments

[Query2Label](https://arxiv.org/abs/2107.10834) motivates label-associated
cross-attention queries. Its multi-label vision setting, losses and reported
improvements do not establish a result for our single-label jet problem.
The decisions here are our proposed adaptation, not that paper's exact method.

This differs from:

- [Generic direct pair readout](DIRECT_PAIR_CLASSIFIER_READOUT_PLAN.md): that
  model uses two class-agnostic queries over pairs. Here class-associated
  particle roles determine which directed pair evidence is read.
- [Persistent workspace](PERSISTENT_GLOBAL_WORKSPACE_PLAN.md): these queries
  are tied to output hypotheses and do not communicate back into particle
  blocks or persist across depth.
- Learned groups/multiscale processing: no constituent partition, prong slots,
  new hierarchy, or coordinate-based assignment is introduced.
- State-conditioned bias, transport attention and EV-only routing: native
  particle attention weights and all original messages remain unchanged.

Do not combine this first arm with depth routing, transport, decay combinatorics,
prototypes, selected relations, pair memory, masking, experts or compaction.

## 2. Unchanged reference and locked first design

Construct the base with [`build_model('state_layerwise', ...)`](model.py).
Retain all eight width-128 particle blocks, all eight width-32 State-EV branches,
ordinary EV, the shared width-64 physics stem, eight independent final bias
heads, both original class-attention blocks, final class LayerNorm and classifier.
Keep native feature preprocessing, particle capacity 128, trimming, dropout,
residual/head scales and same-math state-message optimizations.

Base parameters: **2,327,462**. The historical 86.3151% at check 49/50 is
training-time validation from two A100s/SyncBatchNorm, not a matched Tigris test
result or a threshold proving a new architectural gain.

| Decision | Locked first version |
| --- | --- |
| Class order | `QCD, Hbb, Hcc, Hgg, H4q, Hqql, Zqq, Wqq, Tbqq, Tbl` |
| Learned queries | Two roles per class; twenty queries total, width 128 |
| Query seed | Native normalized jet representation plus learned class and role embeddings |
| Decoder | Two independent shared cross-attention/FFN blocks |
| Decoder attention | Eight heads, head width 16; source is final particle state H8 |
| Decoder norms | Three affine LayerNorms per block, epsilon `1e-5` |
| Decoder projections | Separate Q/K/V/O; Q/V/O biased, K bias-free |
| Decoder FFN | `128 -> 512 -> 128`, GELU; both linears biased |
| Query-to-query attention | None; hypotheses compete through final ten-class CE |
| Additional decoder dropout | None |
| Final query norm | One shared affine LayerNorm(128), epsilon `1e-5` |
| Pair source | Exact directed State-EV features entering the eighth particle block's message |
| Pair value view | Non-affine LN32, epsilon `1e-5`, then bias-free `32 -> 32` |
| Pair selections | Corresponding-head products of the two roles' second-stage attentions |
| Pair domain | Valid ordered off-diagonal pairs; both directions retained |
| Pair normalization | Per-class, per-head global off-diagonal mass, with fixed shrinkage `zeta=1e-3` |
| Relational outputs | Eight distinct 32-channel summaries and eight masses per class |
| Scorer | Shared `776 -> 128 -> 1`, GELU; first bias yes, final bias no |
| Logit integration | Centered class-specific residual correction to native logits |
| Identity initialization | Final scorer matrix zero; other new matrices nonzero |
| Receiver chunk / head group | 64 particles / two readout heads |
| New losses / LR groups | None; original CE and original Ranger recipe |
| New state at inference | Full trained decoder/readout; no teacher or target generator |
| Expected deployed total | **2,826,662 parameters** |

Two refinements of the overview are intentional: retain head-specific pair
evidence rather than prematurely averaging heads; shrink unreliable
low-off-diagonal-mass summaries rather than divide by a tiny mass. Their exact
math below, not the overview's schematic shorthand, defines this first model.
The 512-wide FFN preserves a substantial decoder capacity without adding a new
particle-processing stack. These choices are hypotheses to test, not optima.

## 3. Inputs, shapes and index conventions

Use `B` jets, post-trim sequence length `N <= 128`, `C=10` classes, `R=2` roles,
`H=8` decoder heads, `d=16` channels/head and state/readout width `D=32`.
Receiver index `i` is first and sender index `j` second throughout.

| Tensor | Shape |
| --- | --- |
| Post-trim valid mask V | `[B,N]` boolean |
| Final particle representation H8 | `[B,N,128]` |
| Native normalized class vector z | `[B,128]` |
| Native logits | `[B,10]` |
| Class / role embeddings | `[10,128]` / `[2,128]` |
| Decoder query states | `[B,10,2,128]` |
| Each stage's attention probabilities | `[B,10,2,8,N]` |
| Source normalized pair features | `[B,N,N,64]`, existing graph-connected source |
| Source endpoint projections p, q | Each `[B,N,32]` |
| One readout feature/value tile | `[B,M,N,32]`, `M <= 64` |
| Pair numerator U / summary G | Each `[B,10,8,32]` |
| Pair mass Z | `[B,10,8]` |
| Per-class scorer input | `[B,10,776]` |

All particle axes refer to the **same one native trimmer invocation**, including
its permutation and truncation. Do not independently trim/sort the readout or
recover indices from a different collection. No class label, file/process name,
sample index, event identity or batch position is a model input.

No positional encoding by constituent array index. Permuting real particles,
mask, vectors and the two axes of the corresponding pair representation must
leave the classifier invariant up to numerical tolerance. Class and role axes
are fixed semantic indices, not exchangeable particle indices.

## 4. Exact class-query decoder

### 4.1 Query initialization

Let E and T denote learned class and role embeddings. Define:

```text
Q0[b,c,r,:] = fp32(z[b,:]) + E[c,:] + T[r,:]
```

There is no extra context projection, learned temperature, class-gating network
or conditional branch. Flatten only the `(class,role)` axes when useful; never
flatten them into the batch in a way that changes normalization statistics.
The decoder has no BatchNorm or cross-jet normalization.

### 4.2 Each decoder block

The two blocks have independent weights but share their weights across all
classes and roles. For block t, with input Q and source X=H8:

```text
q = Wq LN_q(Q) + bq
k = Wk LN_src(X)                  # intentionally no key bias
v = Wv LN_src(X) + bv
S[c,r,h,j] = dot(q[c,r,h], k[h,j]) / sqrt(16)
A[c,r,h,:] = masked_softmax_j(S[c,r,h,:])
Y = concat_h sum_j A[c,r,h,j] * v[h,j]
Q_attn = Q + Wo(Y) + bo
Q_out = Q_attn + W2 GELU(W1 LN_ffn(Q_attn) + b1) + b2
```

Each LN has independent affine parameters; `LN_src(X)` is computed once per
block for both K and V. Mask invalid source states to zero before source LN
and projections, and exclude them from every softmax. No attention dropout,
activation dropout, self-attention among queries, or new particle FFN exists.

Q/K/V/O widths are 128. Residual additions, norms, scaled dot products, softmaxes
and weighted-value reductions are FP32, preserving FP64 for component oracles.
The new bias-free key projection avoids a key-constant logit offset that would
cancel under softmax. Do not remove any existing native key bias.

Run both stages, then apply the shared final query LN to obtain `u[c,r]`.
Retain **second-stage, pre-dropout/pre-FFN attention probabilities** A2 from
the actual cross-attention used to update the queries. Do not recompute them
with final normalized queries, average their heads, or substitute first-stage
weights. There is no decoder dropout, so these are also its pooling weights.

Define `a[b,c,h,i]=A2[b,c,0,h,i]` and `b[b,c,h,j]=A2[b,c,1,h,j]`.
Their gradients stay attached. No `detach`, top-k selection, hard assignment,
label-selected query, or teacher-forced hypothesis is permitted.

### 4.3 Semantics and deliberate limits

Role zero selects receivers and role one selects senders of directed evidence.
Do not label them as true quarks, leptons, subjets or decay assignments.
Two roles can attend to the same particle; no diversity penalty forces them
apart. Separate node-query features remain available for single-salient-particle
classes. The model must not fabricate a distinct partner to classify a lepton.

There is no explicit communication between class queries in the first version.
Their scores compete under the one ten-way softmax loss and share the same
backbone/decoder. Query-to-query attention would be a separately declared arm.

## 5. Exact source features and source time

Use the current final particle block, zero-based block 7. Let `x_pre` be its
input and `query = block.pre_attn_norm(x_pre)` its **native attention query**.
The final State-EV module additionally normalizes this query, as it does today:

```text
zbar_ij = LN64(shared_pair_stem_ij, affine=False)
s_i     = LN128(query_i, affine=False)
p_i     = state.receiver(s_i)
q_j     = state.sender(s_j)
g_ij    = state.edge(zbar_ij)
r_ij    = GELU(LN32(g_ij + p_i + q_j + p_i*q_j, affine=False))
```

Preserve the actual reference operator order, including its two distinct
normalizations of particle states, FP16 linear/elementwise arithmetic before
the state normalization in training, and FP32 normalization. The source is not
a hypothetical new feature computed from H8. The decoder reads H8; the pair
features reflect states entering that final block, precisely as defined above.

Do not change the original State-EV output projection or contraction. The new
readout accesses r before that projection, so it has a direct gradient path to
the existing `receiver`, `sender`, `edge`, shared pair stem and entering particle
states. It does not multiply by the final State-EV output matrix a second time.

Keep `zbar`, p, q and V as explicit graph-connected forward return values from
the final-block helper. Holding tensor references is allowed; cloning the full
pair tensor, detaching it, registering it as a buffer, or saving it to disk is
not. The native cache's later `clear()` must not invalidate these local values.

## 6. Pair selection, confidence and value pooling

### 6.1 Keep matched-head role combinations

The readout mask is:

```text
M_ij = V_i AND V_j AND (i != j)
v_ij = W_pair LN32(r_ij, affine=False)     # 32 -> 32, no bias
w_chij = a_chi * b_chj * M_ij
U_ch = sum_ij w_chij * v_ij
Z_ch = sum_ij w_chij
G_ch = U_ch / (Z_ch + 0.001)
```

Maintain separate summaries for all eight heads until the scorer. In
particular, `mean_h(a_h) * mean_h(b_h)` is **not** this method: it creates
cross-head pairings. A global average of G also loses which view supplied the
evidence. Both would be different, separately tested architectures.

Use both directed off-diagonal pairs, not triangular packing. Only the new
readout excludes the diagonal; the backbone retains all of its original pairs.
Mask values before pooling, and keep the value projection bias-free so that
an invalid feature cannot acquire a constant value through its projection.

### 6.2 Why the denominator is deliberately not a numerical epsilon

For normalized a and b, Z is the probability that the two role selections
choose different valid particles. The fixed `zeta=0.001` defines a **reliability
shrinkage**, not a machine-precision guard:

```text
G = [Z / (Z + zeta)] * conditional_pair_mean
```

This avoids greatly amplifying a conditional relationship that receives almost
no role probability. The scorer receives Z separately and can use support
information. Changing zeta changes the scientific model and requires a new
version; it is not an acceptable numerical-recovery override.

Never compute Z as `1 - sum_i(a_i*b_i)`: cancellation is worst when both roles
focus on one particle. Sum off-diagonal nonnegative products explicitly. Do
not add epsilon to every probability, normalize each receiver separately,
average independently normalized receiver-chunk summaries, or divide by the
number of pairs/heads again.

The formula remains finite with Z=0: U=0 and G=0. The per-head bound
`abs(G_coordinate) <= Z/(Z+zeta) * max_abs_valid_value` is a useful oracle.
FP32 probability underflow in negligible tails is allowed; nonfinite valid
scores or features are not. Do not conceal them using clipping or `nan_to_num`.

## 7. Shared scorer and output logits

For each class concatenate, in this order:

```text
f_c = concat(
    z,                         # 128: native normalized class context
    u[c,0], u[c,1],             # 256: two final normalized role queries
    u[c,0] * u[c,1],            # 128: explicit role interaction
    flatten_head_then_channel(G[c]),  # 256
    Z[c]                       # 8
)                              # total width 776
hidden_c = GELU(Linear_776_to_128(f_c))
d_c = bias_free_Linear_128_to_1(hidden_c)
delta_c = d_c - mean_classes(d)
logits_c = fp32(native_logits_c) + delta_c
```

The first linear has a bias; the scalar output does not. A shared final scalar
bias would shift every class equally and be unidentifiable under CE. Centering
removes a common-mode correction without changing softmax probabilities in
exact arithmetic. Do not subtract any per-class running mean across jets.

Keep all f components, their product and the final output/addition in FP32.
The scorer's first linear follows training autocast; its final 128-to-1 linear
is an explicit FP32 exception so small class corrections are not lost by adding
them to rounded FP16 logits. The control likewise returns native logits cast
to FP32, without extra learned parameters. Component FP64 tests retain FP64.

Return logits `[B,10]`, not probabilities. There is one ordinary multiclass CE,
no BCE, classwise auxiliary loss, margin, temperature, distillation, additional
LR group or correction penalty. All original backbone parameters are trainable.

## 8. Initialization and learning behavior

Build and initialize the untouched backbone first. Initialize new parameters
inside an isolated, versioned RNG stream based on `(seed, class-hypothesis-v1)`:

- Class and role embeddings: independent Normal(0,0.02).
- All new non-output linear matrices: Xavier uniform, gain 1; biases zero.
- All seven new affine LayerNorms: weights one, biases zero.
- Final scorer matrix: **zero**; it has no bias.

No other matrix or scalar gate is zero-initialized. At construction, delta=0
and logits equal the native logits cast to FP32, while the complete new route
still executes. Its zero initialization must never select a cheaper bypass.

Initially only the final scorer can receive a nonzero loss gradient through
the new route. Once it updates, earlier decoder/embedding/pair parameters can
learn. That transition is intentional. Preserve new gradient tensors even when
their values are zero; do not remove them from the optimizer or add dummy jets.

Use actual Ranger/GradScaler for learning probes. Require sixteen successful
updates, allowing at most thirty-two attempts for initial AMP calibration, and
cross Lookahead boundaries. On varied, nondegenerate examples, every new matrix,
class embedding row, role embedding row and affine norm must show a finite
nonzero parameter change; explicitly diagnose failures instead of loosening the
test or demanding that every individual scalar coordinate change.

Also prove the correction changes predictions, its upstream gradients reach
the backbone, and source/pair/query interventions change active outputs.
Nonzero parameter norms alone do not establish that the learned route is useful.

## 9. Source-pinned integration with explicit tensor lifetimes

Create an independent package, provisionally `part_ev_class_hypothesis`, and
an instance-local forward specialization. Do not patch installed Weaver,
monkey-patch global methods, mutate an older scientific module, or instantiate
the old pair-readout model and silently change its semantics.

Prefer an explicit final-block helper over storing live features in mutable
`last_*` module fields or readout hooks. The existing
[pair-readout final-block implementation](../part_ev_pair_readout/model.py)
is a source-order precedent, not code whose generic pooling should be imported
as this new method.

```text
one native trim -> embed and shared pair stem -> native particle blocks 1..7
    -> final particle block helper -> H8 and explicit PairSource(zbar,p,q,V)
    -> original two class-attention blocks -> z and native logits
    -> shared class-query decoder(H8,z,V) -> u, second-stage role attentions
    -> pure streamed pair readout(PairSource, role attentions) -> G,Z
    -> shared scorer -> centered logit correction
```

The helper must perform final native MHA once, use its original layerwise bias
and one attention-dropout realization, and compute ordinary EV and State-EV in
their original order. Compute the existing endpoint projections once and return
references to them along with zbar and V. Complete the block's native FFN and
residuals exactly. The pinned `c_attn` reshape/einsum layout is nontrivial; do
not simplify it or apply an output projection bias twice.

This method necessarily reads final states before it knows its class-specific
pair weights. Therefore it performs **one extra final-layer pair-feature pass**
after the decoder, reusing zbar/p/q and the existing final `state.edge` weight.
Do not rerun the pair stem, BatchNorm, trimmer, native MHA, dropout or final FFN.
This extra pass is counted in benchmarking and is distinct from the old generic
pair readout's joint message/summary calculation.

Proposed interfaces, not existing APIs:

```text
final_block_with_source(block, x, padding_mask, bias)
    -> H8, PairSource(zbar, receiver_projection, sender_projection, valid), health
decoder(H8, z, valid) -> final_queries, role_a, role_b, health
pair_pool(source, a, b, edge_weight, pair_value_weight)
    -> G[B,10,8,32], Z[B,10,8], health
head.score(z, final_queries, G, Z) -> delta[B,10], health
```

Register new parameters once under a namespace such as `mod.class_hypothesis.*`.
Keep all original names/objects. Pass the existing final State-EV parameters to
helpers by reference; do not register that state module a second time as a child
of the readout. Audit `state_dict`, named parameters and optimizer membership.

Clear all original pair bindings/cache on success and exception, with no live
readout state left on the module. Backward uses explicit saved graph tensors,
not cache lookups. Reject unsupported export/feature-only modes clearly rather
than returning a native-only prediction under the candidate's name.

## 10. Factorized, checkpointed pooling without class-expanded pairs

### 10.1 Exact contraction

For a receiver tile I of at most 64 entries, compute its native r and projected
v exactly as specified. Mask v with the off-diagonal valid-pair mask. For a
group of two decoder heads, contract senders first:

```text
T[b,i,c,h,d] = sum_j v[b,i,j,d] * b[b,c,h,j]
U_tile[b,c,h,d] = sum_i a[b,c,h,i] * T[b,i,c,h,d]
D[b,i,c,h] = sum_j M[b,i,j] * b[b,c,h,j]
Z_tile[b,c,h] = sum_i a[b,c,h,i] * D[b,i,c,h]
```

Merge **unnormalized** U and Z by addition in increasing receiver order. Only
after all tiles and head groups are merged compute G=U/(Z+zeta). A head group
changes execution/storage only, not an attention normalization domain.

The first contraction can be implemented as batched matrix multiplication:
reshape/transposition of v to `[B,M*32,N]` times sender probabilities
`[B,N,10*head_group]`, followed by the documented inverse reshape. Count any
necessary contiguous copies. Do not rely on a three-input einsum optimizer to
avoid a hidden class/head-expanded pair tensor.

Never allocate a real-production tensor shaped like
`[B,10,8,N,N,32]`. Do not materialize `[B,10,8,N,N]` weights as an intermediate
either: the factorization above avoids them. Do not select only top-k pairs or
detach a/b as an undocumented speed optimization.

### 10.2 Memory scale and checkpoint boundaries

At B=512, M=64, N=128, a FP32 value tile is 512 MiB. A two-head T contraction is
80 MiB; all role-attention probabilities are about 40 MiB per decoder stage.
These are individual tensor sizes, not a measured peak or a fit guarantee:
norm/linear workspaces, contiguous copies, autograd and native pair tensors add
to them. Reuse source tensor references and profile the actual live allocation.

Keep the native State-EV checkpoints. For the new readout use pure,
non-reentrant checkpointing at receiver-tile granularity, processing four
two-head groups inside that pure function. Return only U_tile, Z_tile and
health; collect their small returned tensors in the outer forward.

Explicit checkpoint inputs include the source pair slice, endpoint projections,
masks, a/b, `state.edge.weight` and the readout value weight. Do not fetch them
from a cleared cache, make copies with `torch.tensor(existing_tensor)`, detach
them, or re-register them. If a parameter is read through a pure callable
instead, prove the same lifetime/gradient contract; explicit tensors are the
preferred implementation. There is no randomness or BatchNorm inside the
recomputed function, so `preserve_rng_state=False` is justified there only.

The decoder is not additionally checkpointed initially: twenty queries are
small, and the actual second-stage probabilities are needed downstream. Never
resample native dropout or replay BatchNorm during recomputation. Test cached
state cleanup before backward and before a second forward.

See [PyTorch checkpoint documentation](https://docs.pytorch.org/docs/stable/checkpoint.html),
checking the API supported by the frozen deployment environment rather than
installing a newer Torch to follow a documentation example.

## 11. Precision, masks and numerical health

Keep FP32 master parameters, original FP16 native training and GradScaler.
New Q/K/V/O, FFN, pair-value and scorer-hidden linears train under explicit
FP16 autocast. New norms, query residuals, role products, attention scores,
softmaxes, contractions, U/Z/G and logit operations are FP32. The final scorer
linear is FP32 even during AMP. Validation and deployed inference are FP32.
Use the actual source State-EV arithmetic for r before taking its readout view;
do not inadvertently move its FP16 pre-normalization operations into FP32.

Precision admission must authenticate actual module/tensor observations,
including the named final-scorer exception. A blanket audit demanding FP16 for
every candidate linear would be wrong; turning off the native audit to avoid
that failure would also be wrong. Do not accept a self-reported precision flag.
Keep TF32 and cuDNN benchmarking disabled, with the same policy for the control.

Component math tests support FP64 throughout. Disable autocast around sensitive
reductions explicitly; a `.float()` inside enabled autocast is insufficient to
specify matrix-multiply precision. Avoid host synchronization per class/chunk.

Edge policies:

- A completely empty jet is invalid. Valid singleton jets have normal node
  queries, U=Z=G=0, and can still receive a node-based correction. Do not mask
  the entire correction just because there is no pair.
- Padding never enters a query softmax or pair numerator/mass. Head-only tests
  sanitize masked source tensors before norms/projections, including NaN padding.
  Full-model raw padding still obeys native finite wrap-input requirements;
  do not claim the unchanged native BatchNorm can ignore arbitrary NaN inputs.
- All-pairs-empty tiles execute graph-connected zero statistics. Never evaluate
  an all-minus-infinity softmax, inject a dummy constituent, or skip trainable
  submodules based on a jet-dependent Python branch.
- Valid nonfinite input, source state, score, value, normalizer or correction
  fails admission/training. Structural zero mass is normal; nonfinite state is
  not. Health failures must not be made finite with clipping or `nan_to_num`.
- One-GPU training has no hidden NCCL/DDP initialization. FP32 validation has
  no dropout, extra augmentation, labels in model inputs, or state-changing
  readout diagnostics.

## 12. Parameter inventory and deployed model

| New component | Count |
| --- | ---: |
| Ten class plus two role embeddings, each width 128 | 1,536 |
| Q/K/V/O per decoder block, only K bias-free | 65,920 |
| Three affine LN128 per decoder block | 768 |
| Biased `128 -> 512 -> 128` FFN per block | 131,712 |
| Two decoder blocks combined | 396,800 |
| Shared final affine query LN128 | 256 |
| Bias-free pair value `32 -> 32` | 1,024 |
| Scorer `776 -> 128` with bias, then `128 -> 1` without bias | 99,584 |
| **Total new parameters** | **499,200** |
| **Total deployed parameters** | **2,826,662** |

The three per-block rows are components of the combined two-block row, not
additional terms to add again. Non-affine norms, zeta and logit centering add
no parameters. Assert exact shapes/names/counts, unique ownership, all original
backbone parameters/buffers, and original registration order followed by the
new namespace. Training optimizer parameters and deployed parameters agree.

These are analytic expectations; the later implementation must confirm them
programmatically. A count mismatch blocks admission, not an automatic update
to the expected constant. Parameter overhead is about 21.45%; training and
inference overhead must be measured, not inferred from that percentage.

Export and evaluate the **whole candidate**, including the decoder and pair
readout. Unlike masked-training export, strict loading into an unmodified
native-only State-EV model is not appropriate here. A native-only export must
never be reported as this candidate's result. Architecture metadata, input
contract and full candidate checkpoint keys must travel with deployed weights.

## 13. Independent implementation boundaries and file map

Implemented file responsibilities (the specification alone never submits jobs):

| Location | Responsibility |
| --- | --- |
| `part_ev_class_hypothesis/config.py` | Frozen science, class order, counts, numerics, recipe, Tigris resources |
| `attention.py`, `decoder.py` | Explicit shared two-stage decoder; returned second-stage probabilities |
| `pooling.py` | Dense small-shape oracle and optimized factorized U/Z/G kernels |
| `model.py` | Source-pinned final-block adapter, explicit forward, scorer and exact inventory |
| `verification.py`, `restart.py` | Source/gradient/learning/failure and complete-state trajectory probes |
| `diagnostics.py`, `benchmark.py`, `evidence.py` | Small profiles, real GH200 measurements, raw-evidence admission |
| `engine.py` | CE training, complete checkpoints, accuracy selection and resumable evaluation |
| `protocol.py`, `submission.py`, `status.py` | Immutable identities, reviewed chains, recovery and read-only progress |
| `README.md` | Actual implementation status, tested queue/review/recovery commands and caveats |
| `scripts/run_part_ev_class_hypothesis.py` | Frozen worker phases; no submission on import |
| `scripts/submit_part_ev_class_hypothesis.py` | Stdlib/controller CLI and explicit authority |
| `sbatch/run_part_ev_class_hypothesis.sh`, `sbatch/submit_part_ev_class_hypothesis.sh` | Tigris-only batch and public entry points |
| `tests/test_part_ev_class_hypothesis_*.py` | Component, model, runtime, evidence, launcher and status tests |

Proposed science ID: `class_hypothesis_relational_readout_v1`; schema
`part_ev_class_hypothesis_v1`; candidate run ID
`CLASS_HYPOTHESIS_STATE_EV_LAYERWISE`; control ID `LW_STATE_EV_CONTROL`.
Use a fresh owned root under `checkpoints/part_ev_class_hypothesis/`.
These identities are implemented; use the package README for the actual CLI.

Reuse read-only/stateless utilities from existing loader, Ranger, precision,
checkpoint and metric modules after auditing their contracts. Do not monkey-patch
another package's protocol globals, reinterpret an old benchmark artifact, or
import a different frozen campaign into the worker's module namespace. Existing
workspace/experts/multiscale launch patterns are operational precedents, not
permission to inherit an incompatible model, optimizer count or precision gate.

## 14. Correctness tests required before a GPU benchmark

### 14.1 Independent mathematical oracles

Implement an independent FP64 decoder oracle with explicit loops over classes,
roles and heads, rather than calling the optimized attention helper. Check
norms, masked scores, second-stage probabilities, both residual/FFN stages,
final query normalization, scorer layout and centered corrections.

Build a small dense directed-pair oracle using explicit a*b*M weights, the
source r equations and U/(Z+zeta). It may allocate the dense class/head pair
weights only for tiny test shapes. Compare values and gradients with respect
to a/b logits, pair values, endpoint projections, edge weight, value projection,
decoder parameters and entering particle states. Test unequal valid counts,
receiver chunks 1/3/64, head groups 1/2/8, and reversed tile order as a bounded
floating-point comparison rather than an exact identity.

Include cases that would expose plausible wrong implementations:

- Matched-head products versus outer products of averaged heads.
- Both directions of an asymmetric pair feature and explicit diagonal removal.
- Chunked U/Z merging versus an incorrect average of normalized chunks.
- Direct mass accumulation versus cancellation-prone `1-dot(a,b)`.
- Different per-head masses; no hidden per-head averaging or pair-count scale.
- The reliability bound, zeta sensitivity, singleton masks and empty tiles.
- Extreme finite role scores with both roles concentrating on the same particle;
  zero/underflowed off-diagonal mass must have finite forward/backward values.
- Invalid head-only source entries containing NaN/Inf, masked before arithmetic;
  nonfinite **valid** entries must be rejected, not ignored.

At plan-writing time, a small FP64 tensor calculation confirmed the stated
dense-versus-factorized contraction and gradients. That is a design sanity
check, not a replacement for implementation tests or actual-GPU admission.

### 14.2 Full-model identity and active-path tests

1. Build native and candidate from the same seed. Prove bitwise identity of
   unchanged initialization and RNG state, exact parameter/buffer subsets and
   expected total count. Reject duplicate aliases, missing base keys, wrong
   class order, or a silently changed architecture.
2. With zero scorer output, compare native logits, CE, every backbone gradient,
   BN buffers/counters and native RNG/trimmer advancement with the candidate.
   The reference remains unchanged; exercise the full new path, not a bypass.
3. Set native State-EV output matrices and the final scorer to controlled
   nonzero values in disposable test models. Verify active candidate outputs,
   source features and gradients against an unoptimized/dense tiny reference.
   Identity initialization alone cannot validate the new mechanism.
4. Match first-seven and both class-block native calls. The last block uses
   its explicitly audited helper, so a literal native last-block forward hook
   need not fire; compare its component arithmetic. Native trimming, embedding,
   pair-stem BN and final native MHA/dropout run once. The new source pass has
   no additional BN/dropout/trimming calls.
5. Verify capture of H8, native z and pre-final-block PairSource independently
   against hooks on a disposable reference; r must not accidentally use H8.
6. Isolate the active correction loss and show nonzero gradients to H8/native
   class context, the final state's existing endpoint/edge matrices and the
   original pair stem. No detached feature copy is acceptable.
7. Check input-particle permutation and independent changes to another jet in
   eval mode. Query/readout operations must not mix batches; native training BN
   batch dependence is not a violation of that test.
8. Prove forward label blindness: vary labels, filenames and observers while
   keeping model inputs fixed. Jointly permuting the class embedding rows,
   native output rows and output interpretation must permute candidate logits.
9. Test valid 1/2/3/17/65/97/128-particle shapes, irregular masks, mixed
   multiplicities, all-empty failure and exact overlap of role selections.
10. Run two forwards before backward, exceptions followed by a new forward,
    train/eval transitions and cache clear before backward. All explicit source
    references must remain correct; no old-jet capture may be reused.

### 14.3 Checkpoint, precision, optimization and export

- Compare checkpointed and uncheckpointed active readout values and all
  gradients, crossing the 64-receiver boundary. The existing native State-EV
  checkpoints remain enabled. Repeat with the final scorer nonzero and on
  actual FP16 autocast, not only an FP32 identity case.
- Observe native FP16, all intended new FP16 linears, FP32 scorer output and
  sensitive reductions; observe full FP32 evaluation. A CPU autocast emulation
  is a local test, never substitute GH200 evidence.
- Perform the sixteen-successful-update Ranger learning probe defined above.
  Test controlled scaler overflow: no parameter/Lookahead advancement on a
  skipped update, saved attempt counter advances according to policy, and a
  subsequent finite update succeeds. No EMA state exists in this method.
- Save/load the complete model, actual Ranger moments/cache/slow weights,
  scaler and native RNG/trimmer state. Immediate roundtrip must be exact.
- Run seven-update reference/repeat/disk/resume-after-three trials from a
  populated optimizer state, crossing a Lookahead and a small validation
  boundary. Compare actual inputs, scale/skip/LR schedules, all counters and
  integer buffers exactly; use fixed float bounds for rolling numerical state.
- Independently verify real ROOT train and validation stream continuation via
  raw-batch replay, then restore saved native RNG before model work. There are
  no query-specific random draws or per-event routing histories to replay.
- Strict candidate checkpoint reload must reproduce deployed FP32 predictions.
  Reject missing decoder/pair/scorer keys and native-only mislabeled exports.

### 14.4 Predeclared numerical bounds

Freeze these before collecting GPU evidence; reject nonfinite values always:

| Comparison | Tolerance policy |
| --- | --- |
| Tiny independent FP64 math values/gradients | `rtol=1e-9`, `atol=1e-10` |
| FP32 equivalent forward/logits | `rtol=1e-5`, `atol=1e-6` |
| FP32 equivalent gradients | `rtol=1e-4`, `atol=1e-5` |
| AMP equivalent forward/logits | `rtol=2e-3`, `atol=2e-3` |
| AMP equivalent gradients | `rtol=1e-2`, `atol=1e-3` |
| Rolling floating restart state | elementwise error `<= min(1e-4, 1e-5 + 1e-4*abs(reference))` |
| Rolling loss | error `<= min(2e-4, 1e-4 + 1e-5*abs(reference))` |
| Immediate saved state, input/RNG/counters/skip/LR identities | Exact |

For rolling float state report worst tensor path, maximum error and first
divergence; compare model, optimizer and buffers, not only the scalar loss.
Native stochastic decisions are exact. Subsequent floating BN running-stat
differences may be bounded under this policy; do not weaken exact restoration
or mislabel finite trajectory tolerance as bitwise deterministic training.
If a test fails, diagnose it. No blanket equality removal or tolerance change
to obtain a pass; a revised numerical contract is an explicit new review.

## 15. Mechanism diagnostics without changing training

Report a small, bounded, disposable eval sample and low-frequency detached
training summaries. Do not retain an activation history, full attention dump,
per-jet target cache or profiler trace for the 100M population.

Useful diagnostics include:

- Correction RMS/max and centered classwise scale versus native logits;
  gradients and parameter-change norms for each new component.
- Per-class/head role entropy, Z distribution and the fraction of masses below
  zeta; the two-role overlap is diagnostic, not a new regularization loss.
- Class-query/role similarity and node/pair evidence diversity, with per-class
  errors and correct-versus-incorrect example summaries. Different maps alone
  do not prove a successful mechanism.
- Active-model interventions: zero pair summaries/support; uniform role
  attentions; swapped role assignments; permuted class embeddings; or erased
  class-specific embedding differences. Preserve a common eval fixture/RNG.
- Distinguish a negligible correction, a node-only correction and a genuinely
  relation-sensitive correction. Interventions are sensitivity evidence, not
  independently trained architectural controls.

Diagnostics must restore RNG/modes/buffers and leave model/optimizer state and
the next training update unchanged. No adaptive loss, head reset, diversity
penalty or input filtering is enabled in response to diagnostic statistics.

## 16. Training contract and accuracy/rejection assessment

Use fresh seed 101, official 100M training pool, global/local batch 512, one
continuous training stream and a separate continuous validation stream. Keep
two training loader workers, two validation workers and the native trimmer.
All original data selection, ordering, strict I/O and wrap/mask preprocessing
remain unchanged. Model and label/observer inputs are separate.

The original full Ranger schedule is fixed:

- **1,000,000 attempted updates**, nominally 512M clean exposures; distinguish
  successful optimizer updates and AMP skips in logs and completion records.
- RAdam betas `(0.95,0.999)`, epsilon `1e-5`, weight decay zero; Lookahead
  every six successful steps with alpha 0.5; one optimizer over all parameters.
- Start LR `1e-3`; zero-based 20k-step milestones 35 through 49. The first
  decay applies at one-based attempt **700,001**, not at 700,000. Each of the
  fifteen decays multiplies LR by `0.01**(1/15)`, reaching `1e-5`; call the
  existing zero-based LR function rather than a differently indexed scheduler.
- No new warmup, LR multiplier, clipping, dropout, label smoothing or early
  stopping. No optimizer substitution or unreported extra training exposure.
- Fifty validation checks every 20,000 attempted updates, 1.28M events each.
  They are not full dataset epochs. Do not reconstruct the validation iterator
  at each check or use the training data as a cheap validation substitute.

Select highest validation accuracy with the first tie retained. Report AUC and
rejection at that same checkpoint, not separately optimized checkpoints for
each signal or operating point. Complete all fifty checks before final
evaluation is admitted. Compare curves at equal cutoffs, not unequal maxima.

Then evaluate the balanced **full 5M validation**, including all declared
classwise QCD rejection points. This population overlaps selection validation
and is not an independent test. Use the existing metric/tie conventions:

```text
discriminator_s = p_s / (p_s + p_QCD)
ranking score  = logit_s - logit_QCD       # numerically stable equivalent
R50 = 1 / QCD_acceptance at 50% signal efficiency
relative rejection change (%) = 100 * (R_candidate / R_control - 1)
```

Retain 30% and 50% points where declared, Hqql at 99%, and Tbl at 99.5%.
Preserve target/achieved signal efficiencies, thresholds, signal/background
totals and passing counts. Zero accepted QCD events mean no finite empirical
rejection estimate, not a precise infinity. Include uncertainty/limits and,
for comparisons, the common-event nature and signal-threshold uncertainty.

Report accuracy, macro OVO/OVR AUC, confusion patterns and every working point,
including regressions. Predeclare any pT/multiplicity slices and tradeoff policy.
Do not turn a selected favorable channel into the headline after inspecting
many alternatives. Better average accuracy does not imply better R50, or vice
versa; no universal combined score is invented after training.

The independent **20M test set remains unopened** during development, benchmark,
checkpoint, hyperparameter and candidate selection. Freeze finalists, metric
code, seeds and operating-point definitions using validation first. Evaluate
frozen models and controls on test data under an explicitly reviewed protocol;
never retune after seeing those results. A standard fixed-signal-efficiency ROC
threshold measured on the final evaluation population is reported as such,
not used to pick a different model. The automatic development pipeline ends
with full validation and reporting, not a surprise independent-test job.

Confirm promising effects with matched additional seeds and appropriate
capacity/compute controls before a strong reproducibility or mechanism claim.
Those follow-ups require approval; they are not automatic extra arrays.

## 17. Matched control policy and later ablations

The primary comparison is unchanged full LW State-EV on the **same one-GH200,
native-BN recipe**, not only the historical two-GPU/SyncBN result. The candidate
has one fresh full training per approved seed; the control policy must be an
explicit choice in planning/submission:

- **Fresh:** the reviewed queue plan explicitly includes a new native control
  training/evaluation. Print that this produces two full trainings, not one.
- **Reuse:** supply an absolute completed control run and authenticate its
  source/provenance, initialization, relevant model/loader/optimizer code,
  preprocessing, data streams, exposure, precision, BN, trimming, selection,
  restart history and runtime/numerical policy. Audit the selected checkpoint,
  fifty checks, completion metadata, full-5M metrics and prediction chunk hashes.
  Report missing required evidence rather than assuming compatibility.

Unrelated new method/document files may differ between snapshots; a scoped,
versioned native-control identity is needed instead of requiring identical
whole-repository hashes or ignoring all source differences. Meaningful changes
require explicit compatibility evidence or a fresh reviewed control. Never
import another frozen trainer into this worker's module namespace to bypass
an environment or source mismatch.

Reuse is read-only: do not change old manifests, markers, checkpoints or reports.
The new report records source reference hashes and recomputes comparisons from
authenticated artifacts. If reuse cannot be established, stop for a declared
fresh-control plan; do not silently submit a duplicate. One genuinely compatible
control can later serve several of the five ideas without being retrained five
times. A benchmark always times fresh disposable native and candidate models,
even when the scientific control's trained results are reused.

For a promising effect, separately reviewed trained ablations should include:

1. **Node-only class queries:** same hypothesis decoder/scorer structure but
   no pair evidence. A zeroed-input variant can share stored layout/compute,
   but its unused pair/scorer columns reduce effective capacity. Disclose that;
   do not call it an exact active-parameter match.
2. **Generic readout versus class-associated selection:** provide a genuinely
   global pooling/readout control if needed. Renaming a query "generic" while
   still mapping its fixed pair directly to one class is not a different model.
3. **Head pairing and mass handling:** only if justified, compare averaged-head
   pair selection or unshrunk conditional pooling under separately frozen
   versions. They are not runtime toggles inside the admitted first arm.
4. **Classifier capacity:** a native-z-only head with reported parameter and
   compute differences. A wider head is not automatically an equal-FLOPs control.
5. **Generality:** later ParT / ParT+method / LW State-EV / LW State-EV+method
   comparisons can determine complementarity, not merely overall model quality.

Do not automatically queue these ablations or merge in the other four ideas.

## 18. Tigris-only runtime and resource contract

**All new benchmark and production jobs for this method target Tigris, one
GH200 per GPU job. There is no new SPORC implementation in scope.**

| Setting | Required initial configuration |
| --- | --- |
| Host / partition | Linux aarch64 / `tigris`, with live partition/QoS checks |
| Account | `reu-aisocial`, verified by Slurm before real submissions |
| GPU | Exactly one visible GH200, at least 80 GiB; record actual name/memory/capability/driver |
| Training / eval batch | 512 / 512; deployed throughput probe batch 256 |
| CPU / host memory | 12 CPUs / 128 GiB for GPU jobs |
| Torch / OMP / MKL threads | Four; OpenBLAS one |
| Training / validation workers | Two / two |
| Normalization | Native BatchNorm; no SyncBN conversion or DDP launch |
| Existing interpreter | `/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python` |
| Existing data root | `/home/ryreu/atlas/datasets/JetClass` |
| Source/checkpoint root | `/home/ryreu/atlas/Fresh_check` and its owned new campaign subdirectory |

Verify these on actual nodes. Do not install packages, recreate/delete an
environment, change dataset files, switch GPU type, enlarge batch size or fall
back to multiple GPUs as an admission shortcut. Sanitize inherited Slurm,
Python-path and distributed/NCCL overrides; preserve Slurm's actual
`CUDA_VISIBLE_DEVICES` in GPU workers. Reject unexpected distributed worlds.
No usersite/bytecode writes inside immutable snapshots.

Use stable environment distribution discovery rooted in the interpreter's
actual site-package directories, not transient additions to `sys.path` after
optimizer construction. Preserve genuine mismatch detection; no blanket ignore
for changed packages, drivers or imported model sources.

Initial queue requests: prepare 2h CPU/8 CPUs/64 GiB; benchmark **5h30m** on one
GH200/12 CPUs/128 GiB with a 5h internal deadline; summary 15m CPU/2 CPUs/4 GiB;
reviewed dispatch 30m CPU/2 CPUs/4 GiB; report 1h CPU/2 CPUs/8 GiB. All GPU
training/evaluation walltimes are measured later, not assumed here.

## 19. Actual-GH200 benchmark and raw-evidence admission

Use a fresh frozen campaign. Benchmark models are disposable and never become
production initialization. Measure both control and candidate on the same
allocation with the same inputs/settings; record arm order and cold-start/cache
effects rather than pretending the second arm had a cold filesystem cache.

Minimum required evidence per timed architecture:

1. All relevant local mathematical tests, active source/gradient tests,
   sixteen-successful-update probe and seven-update restart trials repeated on
   the actual device. CPU evidence is not CUDA admission.
2. Twenty warmup plus **4,200 measured real ROOT training attempts**, with
   windows `[1000,1000,1000,1000,200]`. Execute the entire candidate at zero and
   learned nonzero correction; no zero-head cheaper path. Record input
   fingerprints, precision observations, loss/gradient health, successful and
   skipped updates, scale and Lookahead counters, and parameter changes.
3. Full-128-particle, global-batch-512 training stress: ten warmup plus forty
   measured complete updates. Actual allocated peak below 90% of device memory;
   record reserved peak and process/available whole-job host high-water memory.
4. End-to-end **128k-event FP32 streaming validation at batch 512** and full-128,
   batch-512 eval memory/health. Preserve actual metric and data-fetch costs.
5. Strict full candidate reload, deployed FP32 throughput at batch 256:
   ten warmup plus twenty measured forwards; batch-one latency: ten plus one
   hundred. Report shape/precision, not a training-only inference projection.
6. Complete restart serialization including GPU-to-CPU transfer and atomic
   write, exact read/load; separate selected full-model weight writes; timed
   100k-event prediction NPZ write/read and representative file-start overhead.
7. A timed synthetic full-5M CPU merge and the actual metric/rejection code,
   including class counts. No independent test data are opened for this probe.
8. A tiny profile, at most two jets and 32 particles, for native/capture,
   decoder stages, pair projection, each contraction/merge, scorer, backward,
   optimizer and export. Accept positive CPU and/or device attribution; require
   expected stage coverage rather than assuming a GPU operation has CPU time.

Finite values, real successful updates and an AMP skip fraction **below 5%**
are required in measured windows. Initial calibration cannot hide persistent
skipping. Observe the FP32 scorer exception and native FP16 paths explicitly.
An allocated job completing is not sufficient evidence of admission.

Raw output must identify schema/source/data/science hashes, exact parameters,
runtime, phase coverage, every window, memory, precision, restart comparisons
and failure/health probes. The summary/controller recomputes admission from
these records rather than trusting one mutable `passed: true` flag. Missing,
incomplete, forged, mismatched or timed-out evidence blocks production.

No automatic batch reduction, particle truncation change, smaller measured
coverage, loss replacement, tolerance widening or unreported CPU offload to
make a benchmark pass. If a proposal exceeds resources, diagnose and identify
a separately reviewed design or queue revision.

### Walltime projections

For each architecture separately let s be the slowest valid measured training
window's seconds per attempted update, V the end-to-end 128k validation time,
W the complete latest-restart write/transfer time, B the selected-weight write
time and C the measured startup/cold overhead. A conservative initial estimate:

```text
training_seconds = 1_000_000*s + 50*10*V + 1_102*W + 51*B + C
requested_train_hours = ceil(1.30 * training_seconds / 3600)
```

Evaluation adds projected full-5M FP32 processing, fifty prediction-file
write/read/startup costs, checkpoint load, CPU merge/metrics and the same 30%
margin. Do not double-count metric work already included in a timed phase;
record the decomposition. Queue wait and restart replay remain additional
uncertainties. Report model throughput and allocated GPU-hours separately.

Reviewed initial ceilings: 480h training and 24h evaluation, subject to stricter
current partition/account/QoS constraints. **Never clamp** a larger measured
recommendation to the ceiling and call it admitted. One long allocation is the
production intent, not chained three-day segments or unlimited auto-retries.

## 20. Automatic dispatch, complete recovery and isolation

Implemented public modes are `plan`, `benchmark`, `pipeline`, `review`,
`dispatch`, `status`, `resume`. Fresh planning explicitly
declares `control-mode=fresh|reuse`; reuse requires a canonical absolute control
reference. `pipeline`, `dispatch` and `resume` require explicit reviewed authority.

- `plan`: read-only source/provenance/resource/storage/control preview. Mark any
  unaudited reuse claim as provisional; do not read test data or submit jobs.
- `benchmark`: prepare -> paired GPU benchmark -> summary, no production.
- `pipeline`: same chain plus an authorized admission controller; summary may
  run after any benchmark outcome but fails on incomplete admission, blocking
  dispatch. No human requeue step is needed after a genuine benchmark pass.
- `dispatch`: authenticate completed evidence/control audit, live limits,
  storage and source identity again; submit only the already reviewed plan.
- `status`: read-only recorded checks, last logged update, next-20k-boundary
  percentage, scheduler/phase state, control availability and accounting.
- `resume`: explicit same-campaign, same-platform, same-arm recovery from the
  latest complete state after terminal-accounting and artifact checks. It is
  never permission to spawn an overlapping copy or reset a partial run.

Fresh-control dispatch submits independent candidate/control trainings, an
`afterok` full-validation evaluator for each, and one report after both succeed.
Reuse dispatch submits candidate training -> candidate full validation -> report
using immutable authenticated control artifacts. No unrelated campaign gates
either chain. Print every job ID and the actual number of full trainings.

Use a committed source archive with complete file inventory/hash checks and a
science/runtime identity containing all locked choices above. Snapshot imports
must not resolve to the live checkout; later pushes/pulls cannot alter queued
workers. Guard dirty source, path traversal/symlinks, duplicate native science
owners and concurrent submission. Shared submission locks must be acquired in
the existing producer order without modifying their scientific manifests.

Persist an unknown intent **before** each `sbatch`, then record only a strict
recognized job ID. An ambiguous response or partial chain requires scheduler
reconciliation, not a blind retry. Test account/resources with `sbatch --test-only`
and live Slurm queries first. No automatic cancellation or deletion of old jobs.

Checkpoint after complete attempts only: model/BN state, full Ranger inner
moments/cache/slow weights/counter, GradScaler, native Python/NumPy/Torch/CUDA
RNG and trimmer counters, consumed train/validation batches, attempted/successful
updates and AMP skips, first-best selection/path/hash and timing/provenance.
Do not serialize per-jet query attention, captured sources, partial backward
state or caches. Save atomically every 1,000 attempts, before/after validation
and on cooperative stop with a 900-second margin.

A partial failure restores the previous complete attempt and replays consumed
ROOT batches without forward/backward/optimizer work, then restores native RNG.
Replay counts against the new walltime. Pre-validation state allows interrupted
validation to be repeated from its previous committed cursor. Preserve selected
weights atomically before committing their metadata. Verify full 1M attempts,
fifty checks and selected-checkpoint consistency before a completion marker.

An orderly incomplete stop returns nonzero (for example 75), so evaluation does
not run on unfinished training. Recovery must first establish that old training,
evaluation and report jobs are terminal or explicitly reconciled. Unknown
accounting is uncertainty, not proof that it is safe to submit another job.

## 21. Storage, artifacts and reports

Use existing ROOT files and existing environment, with no extra dataset copy,
persistent pair/latent cache or retained profiler trace. Use separate owned
benchmark and production artifacts; old campaigns remain read-only.

For a new trained architecture with P parameters, use the conservative owned
output estimate (bytes):

```text
arm_output(P) = 51*(8*P + 1 MiB)
              + 3*(24*P + 16 MiB)
              + 5_000_000*48 + 64 MiB + 1 GiB
```

It allows selected/best weights and atomic overhead, latest full restart and
temporary writes, float32 ten-logit/int64-label predictions and miscellaneous
space. Add a 2-GiB benchmark budget and one shared 4-GiB reserve. At the locked
counts, rough initial floors are **8.65 GiB with reused control results**, or
**11.07 GiB for a fresh control/candidate pair**. Recompute exact byte budgets
from frozen counts and subtract already owned outputs; don't treat them as
promises of quota or independent reservations from other jobs.

Honor the user's storage override: only this campaign's remaining owned budget
plus shared reserve is a hard free-space gate. Other campaigns' speculative
future reservations are advisory, including stale/corrupt foreign reservation
records. Actual low free space still blocks safely. No automatic cleanup,
environment removal or deletion of old restart/selected files.

Artifact contract should include launch/source manifests, authenticated science
and native-control identity, data inventory/content evidence, raw benchmark and
summary, immutable production admission, submission/recovery journals, per-arm
optimizer inventory, validation checks, latest restart, safe selected weights,
completion metadata, resumable hashed full-validation chunks and JSON/Markdown
reports. Current experiment registration must use independent new filenames.

Reports show actual source/control reuse, all selected metrics and working
points/counts, common-cutoff curves, parameters, precision, measured inference
and training/memory costs, skips, restart history, and scheduler elapsed-times-
GPU-count including retries when available. Explain missing accounting instead
of inferring total allocated GPU-hours from training throughput. Small profiler
operator FLOPs are partial measurements, not complete full-training FLOPs.

## 22. Implementation work packages and acceptance criteria

1. **Pin and audit the reference:** current source/vendor/runtime/data/recipe,
   native numerical and initialization identity, expected parameter inventory,
   user-declared control policy and Tigris-only resources.
2. **Implement independent small oracles:** decoder, source arithmetic,
   head-aligned dense U/Z/G, scorer, masks, empty cases and gradients.
3. **Integrate native source capture:** explicit final-block/forward adapter,
   unchanged native paths, source time, single ownership and exact initialization.
4. **Build the complete active classifier:** twenty queries, two 512-FFN stages,
   eight head-specific summaries, support, centered residual logits and exact
   2,826,662-parameter deployment inventory.
5. **Optimize without changing science:** factorized sender-first contractions,
   receiver/head grouping, pure checkpointing, precision exception audits,
   memory accounting and dense/chunk/checkpoint gradient equivalence.
6. **Prove runtime integrity:** actual Ranger learning/overflow/restart probes,
   source/data and control audit, cooperative stop, raw ROOT replay, complete
   candidate reload and resumable hashed evaluation.
7. **Implement operational pipeline:** fake-Slurm tests for dependency/resource
   requests, snapshot isolation, reviewed authority, ambiguous/duplicate submits,
   reuse/fresh controls, storage override and terminal-state recovery; README
   with actual tested Tigris commands. No real submissions during implementation.
8. **Actual GPU benchmark admission:** run the queued evidence suite on a GH200;
   recompute numerical/memory/runtime gates. Queue-ready code is not a pass.
9. **Reviewed full production and scientific assessment:** full schedule,
   accuracy-selected full validation, honest accuracy/rejection/cost comparison,
   then approved confirmation and independent testing for frozen finalists.

The later implementation is benchmark-ready only when the complete local test
matrix passes, all future filenames/CLI semantics are real and documented, and
dry runs show an isolated one-GH200 pipeline with no old-campaign mutation.
Production-ready additionally means the reviewed controller/engine/evaluator
exists; actual dispatch remains conditional on new raw GPU evidence and limits.
Scientific success additionally requires credible matched gains and measured
tradeoffs, not merely reaching either engineering milestone.

### Useful existing entry points

- [LW State-EV assembly and counts](model.py).
- [Exact optimized pair normalization and state chunks](../part_ev_state_speed/model.py).
- [State feature construction and native/EV integration](../part_ev_message_study/model.py).
- [Layerwise bias binding and cleanup](../part_layerwise_screen/model.py).
- [Final-block forward-order precedent](../part_ev_pair_readout/model.py).
- [Complete-state Ranger](../part_ev_fullscale/optimizer.py).
- [Original recipe and one-based/zero-based LR arithmetic](../part_ev_fullscale/protocol.py).
- [Continuous strict ROOT loaders](../part_ev_fullscale/data.py).
- [Existing metrics and rejection conventions](../part_ev_fullscale/metrics.py).
- [Isolated native-GH200 paired pipeline precedent](../part_ev_workspace/README.md).
- [Precision/cursor/source/recovery precedent, not a masked-training dependency](../part_ev_masked_predictive/README.md).

**End goal:** a reproducible classifier that uses class-specific relational
evidence to improve on full LW State-EV at a defensible inference/training cost,
with a method and evaluation clear enough to distinguish a useful research
finding from extra capacity, a seed fluctuation or a favorable validation tail.
