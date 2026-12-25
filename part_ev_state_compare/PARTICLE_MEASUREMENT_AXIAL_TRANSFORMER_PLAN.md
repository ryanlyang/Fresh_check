**Particle/measurement axial transformer: implementation-ready research plan**

Recorded 2026-12-16. Scientific identifier: `measurement_axial_state_ev_v1`; task: `PARTICLE_MEASUREMENT_AXIAL_RANGER`, fresh seed 101. This document specifies one candidate and its verification/pipeline. It implements nothing and authorizes no jobs, environment changes, campaign changes or independent-test access. The current user request authorizes this plan, superseding the earlier research-only prohibition on implementation plans in the [locked contract](LOCKED_JETCLASS_COMPARISON_CONTRACT.md); its scientific rules still govern. No applicable ancestor or target-directory `AGENTS.md` was found. Inspection used checkout `cf2f3f8d0d3f4c9b789215228d3a6bca9f172af6`.

**1. Scientific decision and evidence**

Replace the reference particle encoder by **eight stages of persistent four-family, width-64 constituent states**. Every stage performs within-particle family attention, across-particle same-family attention with physical bias/ordinary EV/contextual State-EV, then family-specific FFNs. Fuse families only after stage eight into 128-channel particle representations and retain the two native class-attention blocks. There is one backbone forward and one ten-class CE objective.

The hypothesis is that maintaining measurement-addressable comparisons while context develops helps the classifier combine kinematics, PID and displacement evidence. An ordinary 17-to-128 embedding does not necessarily lose information, and the contextual reference already represents rich many-particle functions. This is an inductive-bias experiment, not a missing-expressivity theorem. Potential gains concern both accuracy and QCD look-alikes with partly convincing flavour, lepton or multi-prong evidence; no class ordering or numerical improvement is predicted.

The [complete handoff](ARCHITECTURE_RESEARCH_HANDOFF.md) distinguishes positive completed EV evidence under an older small-data/AdamW/BF16 recipe; historical full-schedule streaming-validation maxima of 86.0943% for ParT and 86.3151% for LW State-EV with single-GPU versus two-A100/SyncBN confounds; small/mixed later validation prefixes; missing final outcomes; and implementation/admission failures. These categories remain separate. Scheduler completion is not a numerical result, and none of the four current geometric/field/template/forest setups has an authenticated completed scientific comparison in the supplied evidence. This plan makes no live queue claim.

A concurrently available [recent-run audit](RECENT_RUNS_AND_STORAGE_AUDIT_20261216.md) records later supplied admission/queue snapshots and explicitly pending results collection. It still supplies no completed scientific comparison. Different later variants or their numerical policies do not amend this axial design's precision or admission rules. No collector or remote query was run for this plan.

Material refinements to the [research assessment](NEW_TRANSFORMER_DIRECTIONS_RESEARCH_20261216.md):

| Decision | Reason |
| --- | --- |
| Retain ordinary EV and rank-32 contextual messages in all eight new stages | Pair content has substantive historical support; changing tokenization need not also remove this useful physical route. |
| One shared contextual pair feature per stage, conditioned on the concatenated four family states | Allows all families to influence pair interpretation without four separate expensive pair-feature banks. Family attention and particle states remain distinct throughout depth. |
| Native physical pair features and native learned stem/head operations, with **valid-only pair packing** | Explicitly exclude padding from the candidate's pair BatchNorm population. This changes normalization population relative to native LW and must be disclosed and shared by mechanism controls. |
| Fixed, information-preserving internal channel conditioning; no raw-family LayerNorm | A two-number displacement family must retain its absolute level and error, not just their normalized difference. |
| Eight stages, one FFN per stage, fixed residual scale | Avoid automatically doubling FFN depth merely because there are two attention axes. |
| Explicit count contribution to the class-token initialization | Preserve multiplicity from the authorized mask even when repeated constituents otherwise look identical. |

Component accounting is explicit: native particle embedding, eight particle `Block`s and their 128-channel attention are **replaced**; native physical-feature formulas and learned pair operations are **retained with modified valid-only packing/BN population**; eight layerwise bias heads and ordinary/contextual pair content are **retained in adapted dimensions**; the trimmer and two width-128 native class blocks/final norm/classifier are **retained**. The candidate is not the unchanged full-LW backbone with extra input embeddings.

The calculated candidate has **2,539,618 trainable/deployed parameters**, 9.12% above the 2,327,462-parameter reference. Its particle state has 256 total channels versus 128. These differences are real confounders for a candidate-versus-reference attribution; the matched grouping control below is central. Engineering feasibility is plausible but unmeasured; performance improvement is uncertain.

**2. Primary research and novelty boundaries**

[Ho et al., Axial Attention](https://arxiv.org/abs/1912.12180) establishes axis-factorized attention. The [authors' TensorFlow implementation](https://github.com/google-research/google-research/blob/master/axial/transformers.py) explicitly chooses attention axes and alternates row/column blocks. We borrow that factorization principle, not image positions, causality or its training recipe.

[FT-Transformer](https://arxiv.org/abs/2106.11959) establishes feature tokens and feature identities; its [author implementation](https://github.com/yandex-research/rtdl-revisiting-models/blob/main/bin/ft_transformer.py) uses feature-dependent numerical embeddings/biases. [SAINT](https://arxiv.org/abs/2106.01342) combines feature and intersample attention. Its [author implementation](https://github.com/somepago/saint/blob/main/models/model.py) reshapes the sample axis into an attention sequence. We do not copy that operation across jets, its learned missing-data masks, or pretraining. Paper and code normalization/FFN choices are not assumed interchangeable.

[OmniX](https://arxiv.org/html/2611.31403) is direct collider feature-tokenization precedent: split-and-delay feature embeddings are combined into sequence vectors, with joint generation/classification and different data/training. Its [author repository](https://github.com/uhh-pd-ml/OmniX) documents those two passes. Here measurements remain continuous and family-addressable through eight stages under CE only. None of these papers demonstrates a win under our Ranger recipe. Author branches are research references, not installed or frozen dependencies.

The potential contribution is a controlled finding about persistent detector-family processing with physical pair messages beyond strong LW State-EV. Feature tokenization, axial attention, EV and State-EV are not inventions here. Workspace tokens are free global latent slots; our tokens remain attached to each observed constituent. Specialized FFNs alone have no new attention axis. The scalar/vector replacement has physical vector banks and contraction-based coupling; this model has ordinary semantic channels, no Lorentz algebra or physical-vector interpretation. Region hierarchies, spatial fields and template/forest inference are absent.

**3. Frozen scientific comparison**

| Item | Required value/behavior |
| --- | --- |
| Reference | Full noncompact all-eight `state_layerwise` from [model.py](model.py), 2,327,462 parameters; no reference edits |
| Data/input | Official 100M training pool; native points/features/vectors/mask, channels 2/17/4/1, at most 128 constituents |
| Preprocessing | Exact [JetClass_full.yaml](../particle_transformer/data/JetClass/JetClass_full.yaml), clipping, order/retention, wrap padding and constant mask |
| Candidate | Exactly one fresh seed-101 production trajectory; disposable benchmark weights never enter production |
| Training | One GH200, local/global batch 512, 1,000,000 **attempted** updates, no early stopping |
| Objective | Unweighted ten-class CE on raw logits only |
| Validation | 50 checks after each 20,000 attempts, 2,500 batches/check = 1.28M events from a separate continuous iterator |
| Ranger | Unmodified [complete wrapper](../part_ev_fullscale/optimizer.py): RAdam betas (0.95,0.999), eps 1e-5, WD 0; Lookahead k=6 successful steps, alpha=0.5 |
| LR | Unmodified [learning_rate](../part_ev_fullscale/protocol.py), start 1e-3, fifteen factors `0.01**(1/15)` at reporting intervals 35–49, first zero-index milestone 700,000, final 1e-5 |
| Execution | Two loader workers, fetch 0.01, native stream/private-seed rules, TF32 off, cuDNN benchmarking off, no distributed execution |
| Precision | Native FP16 autocast, FP32 masters and GradScaler; scoped sensitive computations below; FP32 validation/inference |
| Selection | Maximum scheduled validation accuracy, first exact tie; same selected checkpoint for all metrics |
| Final population | Routine full 5M validation; official 20M independent test sealed during development |

No optimizer/LR changes, warmup, gradient clipping, class weighting, label smoothing, extra optimization attempts, pretraining, teacher, auxiliary objective, augmentation, ensemble, test-time adaptation or expanded evaluation computation. A skipped AMP attempt consumes its batch and LR position; RAdam/Lookahead successful counters do not advance. Additional full controls/seeds require separate authorization.

The new controller schema is `part_ev_measurement_axial_v1`. Deep-copy the reference recipe and specialize only truthful architecture/single-GPU metadata: layerwise family-mapped pair bias, candidate valid-pair BatchNorm/family LayerNorm, single-GPU native trimming and routine evaluation population 5M. Do not retain misleading SyncBatchNorm/shared-bias labels. Scientific, fixture, tolerance, dtype, execution and source-closure records all enter the frozen authority digest. GradScaler keeps native initial scale 65,536, growth factor 2, backoff .5 and growth interval 2,000; CPU-only tests explicitly record its disabled execution instead of claiming CUDA qualification.

**4. Exact input map and family initialization**

Let B be jets, N the native post-trim padded length, `m[B,N]` the bool mask and `n=sum(m)` per jet. Reject empty jets and malformed labels/shapes; a public mask is bool or finite binary 0/1, not an arbitrary nonzero-valued quality score. Production receives batch 512; mathematical tests may use smaller batches. Use one pinned native `SequenceTrimmer` call on `concat(features,points)` of shape `[B,19,N]`, with vectors/mask passed normally. Its permutation, quantile truncation, first-five-call counter, training/evaluation behavior and RNG consumption remain native. Split the returned 19 channels back into 17+2; all other tensors use that same returned alignment. No second trimmer, sorting, family-specific crop or constituent selection.

Define canonical raw ordinary coordinates in this exact order:

`a_i = [f_i[0:17], points_i[0:2], px_i,py_i,pz_i,E_i]`, width 23.

Before arithmetic, select invalid rows to zero with `where`; do not multiply NaNs by zero. Internal conditioning is

$$
c_{ij}=\operatorname{asinh}(a_{ij}/s_j),\qquad
s_j=1\ (j<19),\quad s_j=20\,\mathrm{GeV}\ (19\le j<23).
$$

Compute this small operation in FP64 from the supplied values; apply the fixed identity/control mixing described below in FP64, then cast to FP32. Preserve FP64 in the learned-math oracle path. This is a fixed model transformation of already processed observations, not a changed YAML or fitted preprocessing. It is invertible in real arithmetic for those supplied values; it cannot recover information removed by the original clipping/tanh transforms. There is no new input BatchNorm, per-family raw standardization or learned input-scale parameter.

| Family g | Canonical indices, in embedding order | Observations | Input width |
| --- | --- | --- | ---: |
| 0, kinematics | 0,1,2,3,4,15,16,17,18,19,20,21,22 | Five native processed momentum/radius features; native feature deta/dphi; both supplied angular points; all four supplied momentum components | 13 |
| 1, identity | 5,6,7,8,9,10 | Charge; charged hadron, neutral hadron, photon, electron, muon flags | 6 |
| 2, transverse tracking | 11,12 | Supplied tanh(d0), clipped d0 error | 2 |
| 3, longitudinal tracking | 13,14 | Supplied tanh(dz), clipped dz error | 2 |

Each coordinate occurs exactly once in this partition. Angular redundancy in the public inputs is retained and disclosed, not interpreted as independent evidence. Do not recompute the jet axis from observer fields. Zeros/neutral-track conventions mean only what the native inputs supply: no invented missingness mask, raw track recovery, error inversion, covariance interpretation or neutral/soft-particle exclusion.

Each family owns independent biased maps `L1_g:k_g->64`, `L2_g:64->64`. Initialize

$$
H^0_{ig}=m_i\,[L2_g\,\operatorname{GELU}(L1_g c_{i,I_g})+e_g],
\quad e\in\mathbb R^{4\times64}.
$$

Map notation includes declared biases; GELU is exact `approximate='none'`. There is no embedding dropout. Family identities are semantic channel identities, never particle positions. They are added once, not reset each stage. Tracking families may initially contain little information; later family attention can supply context, and the model may learn to ignore an unhelpful route. No forced quality gate is introduced.

Directly embedding the four supplied momentum components is an additional representation choice: native LW uses them through pair features rather than a direct component embedding. It introduces no new measurements but can expose lab-frame/kinematic shortcuts; the mixed-group control retains that route. These are ordinary learned channels, not physical vector representations. The complete detector-informed model has no Lorentz or global angular-shift/reflection guarantee. Native physical azimuth wrapping is retained; the ordinary supplied-coordinate route still has its supplied boundary behavior and must not be relabeled periodic or invariant.

The internal core supports arbitrary valid-mask positions. With trimming disabled it is particle permutation equivariant through the encoder and invariant at classification. Enabled native training trimming selects a stochastic subset; permutation behavior is distributional, not bitwise under unchanged per-index random draws. Native evaluation trimming crops to a count and assumes the official prefix-valid mask: test wrapper permutations within that real prefix. Test arbitrary mask holes/permutations at the core and with trimming disabled. Reject a non-prefix public evaluation mask when native count-cropping could drop real entries; never silently lose a valid constituent to satisfy a permutation test.

**5. Physical relations, packing and normalization**

Retain the native four relations in their actual order, using supplied `(px,py,pz,E)`:

$$
[\log k_T,\ \log z,\ \log\Delta R_{y\phi},\ \log m_{ij}^2].
$$

They use **rapidity** and wrapped azimuth from native `pairwise_lv_fts`, not the supplied pseudorapidity points. Preserve all native floors (`eps=1e-8`, the rapidity denominator floor and other native arithmetic), self pairs, component ordering and no-grad input-geometry semantics. Use the source-verified Weaver 0.4.17 implementation: ParticleTransformer.py SHA256 `246be11c969fabf87a94fa2f68522da82a7f002069b370f4e4d7e3030fab1ce2`, verified locally. Geometry stays in native FP32 with autocast disabled; do not silently replace it by a different FP64 physical feature definition.

Construct a deterministic packed list `(b,i,j)` with `i>=j`, **both endpoints valid**, ordered by batch then increasing native lower-triangle ordinal. Gather only those raw vectors and call the native pair-feature function. M is `sum_b n_b*(n_b+1)/2`. Feed `[1,4,M]` to the native input BatchNorm and shared prefix, retaining Conv1d widths `4->64->64->64`, bias, BN and GELU after each convolution. Retain eight independent final heads, each `Conv1d(64,8,1)+BN8+GELU`; all are initialized as copies of the fresh native final head. The prefix is shared, not eight encoders.

Return symmetric `Z[B,N,N,64]` and `b[l,B,8,N,N]`; invalid entries are exactly zero. Scatter diagonal entries once, off-diagonal entries to both directions with correct summed backward contributions. No diagonal doubling, independent resampling or detached learned stem. Every BN sees valid packed pairs only; no wrapped values or padded zeros enter its statistics. Preserve native BN eps 1e-5, momentum 0.1, affine parameters, running means/variances and tracking counters. BN train statistics couple jets as usual; this is not cross-jet attention. Evaluation uses frozen running statistics.

**This population differs from native LW's padded triangular packing.** The candidate modifies packing/population while retaining physical features and learned per-pair operations. All grouping/axis controls use this same candidate pair path. A baseline win alone cannot isolate tokenization from that normalization change. Do not retrofit the reference. Production M>=512 even for all-singleton batches; training diagnostics require M>=2 for native BN. B=1 singleton inference and BN-frozen mathematical tests are supported; a training diagnostic with M=1 fails explicitly rather than selecting a different normalization.

Compute the pair encoder and all eight heads once per forward, **outside activation checkpointing**, so backward recomputation never updates BN a second time. All learned pair weights receive CE gradients. Native geometry is fixed input computation; no newly learned geometry is detached.

**6. Eight exact axial stages**

All stages have independent weights. State layout is `H[B,N,4,64]`. Define `LN_d` as affine per-token LayerNorm over d channels with eps 1e-5; where stated non-affine, it has no learned scale/bias. Each stage has three independent sets of four affine LN64s: family-axis input, particle-axis input and FFN input. Normalization never runs across particles or raw two-number families. Reapply m after each residual and to normalized invalid rows. Fixed residual scale is `alpha=1/sqrt(24)` for all 24 body sublayers.

| Array | Exact logical shape |
| --- | --- |
| H, U, V / validity | `[B,N,4,64]` / `[B,N]` |
| Family Q/K/V | `[B,N,4 families,4 heads,16]` |
| Family probabilities | `[B,N,4 heads,4 receivers,4 senders]` |
| Particle Q/K/V | `[B,4 families,2 heads,N,32]` |
| Per-stage physical bias / query-tile probabilities | `[B,8,N,N]` / `[B,8,Q,N]`, Q<=32 |
| Shared stem / contextual tile | `[B,N,N,64]` / `[B,Q,N,32]` |
| EV pooled / contextual pooled | `[B,8,Q,64]` / `[B,8,Q,32]` |
| Final fused particles / native class token / logits | `[B,N,128]` / `[1,B,128]` / `[B,10]` |

**6.1 Within-particle family attention, then residual.** For each i, normalize the four family states with their own `LN^F_lg`. One **shared across-family** bias-free `64->192` QKV map and biased `64->64` output map process them. Reshape into four heads, 16 channels/head:

$$
A^F_{bihgf}=\operatorname{softmax}_{f=0..3}
[(Q^F_{bigh}\cdot K^F_{bifh})/4],
\qquad D^F=\operatorname{Dropout}_{.1}(A^F).
$$
$$
U_{ig}=m_i[H_{ig}+\alpha\operatorname{Dropout}_{.1}
(O^F_l\operatorname{concat}_h\sum_f D^F_{ihgf}V^F_{ifh})].
$$

There is no causal/family-presence mask: every real particle has four semantic routes even if a measurement is zero. For padded particles evaluate a finite four-token softmax of zeroed normalized states and mask the output, avoiding an all-masked softmax. There are no learned relative-family biases or particle-index embeddings. QKV is bias-free to avoid adding a mathematically redundant key bias; O has a bias. No FFN intervenes between attention axes.

**6.2 Across-particle same-family attention and messages.** Let `u_ig=LN^P_lg(U_ig)` and set normalized invalid rows to zero. Each g owns bias-free `64->192` QKV and biased `64->64` output maps. Two heads per family have 32 channels/head. Flatten physical head index `t=2*g+h`, h=0,1:

$$
A^P_{btij}=\operatorname{softmax}_{j:m_j=1}
[(Q^P_{bigh}\cdot K^P_{bjgh})/\sqrt{32}+b_{lbtij}],
\quad D^P=\operatorname{Dropout}_{.1}(A^P).
$$

Use one dropout realization per particle head/query/key, shared by **all three** value routes below. Diagonal/self attention is retained. Invalid keys have negative-infinite logits; invalid query rows may compute against the nonempty valid key set but are masked out of every returned message. No row can have zero valid keys.

Ordinary values and ordinary EV are

$$
v_{t i}=\sum_jD^P_{tij}V^P_{jgh},\quad
q^{EV}_{ti}=E_{lt}\sum_jD^P_{tij}Z_{ij},
\qquad E_l\in\mathbb R^{8\times32\times64}.
$$

For contextual State-EV concatenate the **current post-family-attention** normalized states, without replacing their persistent storage:

$$
x_i=\operatorname{LN}^{nonaffine}_{256}
(\operatorname{concat}_{g=0}^3 u_{ig}),\quad
p_i=W^r_lx_i,\ s_j=W^s_lx_j,\quad
g_{ij}=W^e_l\operatorname{LN}^{nonaffine}_{64}(Z_{ij}),
$$
$$
r_{ij}=m_i m_j\operatorname{GELU}
[\operatorname{LN}^{nonaffine}_{32}(g_{ij}+p_i+s_j+p_i\odot s_j)],
\quad q^{state}_{ti}=T_{lt}\sum_jD^P_{tij}r_{ij}.
$$

Receiver/sender maps are bias-free `256->32`, edge map bias-free `64->32`; `T_l[8,32,32]` is independent of E. There is **one** rank-32 r per directed pair/stage, shared across the eight weighting heads, not one bank per family. It is generally directed despite symmetric raw geometry. Mask invalid pairs after normalization/activation. Do not detach any of x, p, s, g, r, Z or learned biases.

$$
V_{ig}=m_i[U_{ig}+\alpha\operatorname{Dropout}_{.1}
(O^P_{lg}\operatorname{concat}_{h=0}^1(v_{ti}+q^{EV}_{ti}+q^{state}_{ti}))].
$$

Add the three head contributions in FP32, then apply the standard output projection once to the sum, adding its bias once. There is no separate output normalization, message gate, extra attention distribution or hidden native backbone. Contextual rank stays 32 in **all eight** stages. Shared contextual pair features limit cost; family-specific Q/K and weights still make distinct comparisons.

**6.3 Family-specific FFN, then residual.** Each g owns biased `64->256->64` maps with exact GELU, activation dropout .1 and output dropout .1:

$$
H^{l+1}_{ig}=m_i[V_{ig}+\alpha\operatorname{Dropout}_{.1}
(W^{out}_{lg}\operatorname{Dropout}_{.1}
[\operatorname{GELU}(W^{in}_{lg}\operatorname{LN}^{FF}_{lg}(V_{ig})+b^{in}_{lg})]
+b^{out}_{lg})].
$$

No expert routing, load balancing, gating loss or parameter sharing across stages/family FFNs. Family-axis attention maps are shared across the four families within a stage; their input LNs remain family-specific. Particle maps, FFNs and output routes remain family-specific.

For exact production RNG layout use native `torch.nn.functional.dropout`, with inverted scaling 1/.9, on these contiguous tensors in execution order: family probabilities `[B,N,4,4,4]`, family output `[B,N,4,64]`, particle probabilities `[B,8,Q,N]` once for each query tile in ascending order, particle output `[B,N,4,64]`, FFN activation `[B,N,4,256]`, then FFN output `[B,N,4,64]`. Group-specific maps are evaluated in g=0..3 order and stacked before the corresponding whole-tensor dropout. No separate per-family dropout-call schedule is substituted. All dropout is disabled for ordinary evaluation. Test-injected masks multiply by the same inverted scaling and are not a production input.

Thus changing PID/tracking at particle i can alter its kinematic Q/K **in the same stage after family exchange**, changing comparisons with particle j. Other particles' information then returns through particle attention, and later stages reconsider all family routes. The joint State-EV route supplies additional cross-family context; it does not collapse the encoder into an ordinary single particle-token sequence.

**7. Final fusion, initialization and exact inventory**

After stage eight, apply four independent affine LN64s, concatenate in family order and compute

$$
F_i=m_i\operatorname{GELU}(W^{fuse}_{256\to128}\operatorname{concat}_g\operatorname{LN}^{final}_g(H^8_{ig})+b^{fuse}),
\quad z_0=cls\_token+W^{count}_{1\to128}(n/128).
$$

Count map is bias-free; no count token/extra constituent is appended. Run **the exact two native `Block` class-attention modules**, width 128, eight heads, hidden 512, all three dropout rates zero, with `x=F`, `x_cls=z`, `padding_mask=~m` and no pair/class bias. Preserve their native head/residual scales, pre/post norms and actual query-normalization behavior; do not silently replace them by a cleaned-up approximation. Apply the native final affine LN128 and native `128->10` linear classifier, returning raw logits in contract class order. Fusion and classifier have no extra dropout or temperature. CE uses `logits.float()`.

For reproducible fresh initialization, construct the source-verified native ParT CPU initialization scaffold under an isolated `torch.random.fork_rng` seeded 101. Extract its trimmer, pair prefix/final head, two class blocks, cls token, final norm and classifier; clone its final pair head to eight independent identical heads. Discard the scaffold's particle embedding/blocks before registration/device transfer. No trained donor state is loaded. Retained native modules preserve the corresponding **fresh native** tensors, not trained baseline weights.

Initialize new parameters in lexicographic fully qualified name order with a private CPU generator seeded by the first eight bytes, little-endian, of SHA256(`101:measurement-axial-v1`), modulo `2**63`. New linear weights use Xavier-uniform gain 1, biases zero; LN gains/biases one/zero; family identities Normal(0,.02). Initialize each ordinary-EV head separately as a `32x64` Xavier matrix; each State-EV output head as Normal(0,.02). All other State-EV maps use Xavier. These nonzero outputs make both message routes active immediately. Packed QKV matrices are initialized as their declared fused matrices, not three differently drawn maps. There are no zero residual gates or identity-initialized bypasses.

Build new modules inside the isolated initialization scope; restore caller RNG afterward and use the native fresh-run reseeding after loader construction. Persist initialization hashes, canonical module/parameter registration order and Ranger parameter ordering. Keep one unmodified Ranger group in `model.parameters()` registration order; do not add LR groups or reorder it at resume.

| Component | Parameter derivation | Count |
| --- | --- | ---: |
| Four embeddings | `23*64 + 4*(64 + 64*64 + 64)` | 18,368 |
| Family identities | `4*64` | 256 |
| Three sets of family LNs/stage | `3*4*2*64` | 1,536 |
| Family-axis QKV/output/stage | `64*192 + (64*64+64)` | 16,448 |
| Four particle QKV/output maps/stage | `4*[64*192+(64*64+64)]` | 65,792 |
| Four FFNs/stage | `4*[64*256+256+256*64+64]` | 132,352 |
| Ordinary EV/stage | `8*32*64` | 16,384 |
| Contextual State-EV/stage | `2*256*32+64*32+8*32*32` | 26,624 |
| **Stage / eight stages** | Sum above | **259,136 / 2,073,088** |
| Pair prefix/eight heads | Native input BN and three width-64 layers; eight final heads | 13,320 |
| Final family LNs / fusion / count | `512 + (256*128+128) +128` | 33,536 |
| Two native class blocks | `2*199688` | 399,376 |
| Native cls token/final norm/classifier | `128+256+(128*10+10)` | 1,674 |
| **Total/trainable/deployed** | No hidden native particle modules | **2,539,618** |

Expected trainable tensor count is **595**, with new QKV biases absent and retained native MHA biases present. Assert actual inventories/counts, no aliases/unused modules and exact head topology during preparation. Native packed key-bias slices have known softmax-translation null directions: report that analytic fact rather than demand impossible nonzero gradients in every scalar. Require every intended parameter tensor and Q/K/V **weight** route to have active gradients across the nondegenerate fixture bank. Constants and the optional control mixing matrix are validated buffers, not trainable parameters. BN running statistics are mutable buffers, never fixed-constant checks.

**8. Mask, precision, numerical domain and checkpoint program**

2026-12-23 diagnostic amendment, explicitly authorized by the user: the separate
[SPORC execution diagnostic](../part_ev_axial_speed/README.md) may compare the
unchanged nested checkpoint program below with stage-only and tile-only programs,
and compare legacy finite-state checks with device-batched equivalent checks.
This changes no architecture, recipe, precision, tolerance or existing campaign.
It authorizes disposable diagnostic work only, not production adoption or jobs.
Query-32 execution, RNG/BN/gradient/restart gates and the prohibition on a cached
full FP32 normalized stem remain. Production keeps its frozen execution until a
new descriptor and complete benchmark independently qualify an alternative.

2026-12-25 diagnostic amendment, authorized after review of job 22258542:
the separate [memory/recomputation diagnostic](../part_ev_axial_memory/README.md)
may compare fixed all/alternating/last-two/no tile-checkpoint schedules with
outer checkpoints off, retaining query32 and original health checks. This is
disposable execution research only. It caps new raw evidence at 1 GiB, measures
all memory-eligible schedules and fully qualifies only the fixed timing-selected
target. An OOM is recorded as an execution-capacity exclusion; unexplained errors
and numerical failures are not converted into passes or automatic fallbacks.
No production adoption, full normalized-stem cache, dtype/tolerance/recipe
change, dataset copy, existing-checkpoint copy or job submission is authorized
by the diagnostic implementation. Full production admission remains separate.

Every real particle has four valid family states; m is the only observational-validity mask. Invalid rows/pairs contribute no learned BN statistics, attention, pooling or gradients. Wrapped copies are not constituents. Test padding-value changes at fixed valid inputs and arbitrary holes at the core. Evaluation with frozen BN has no dependence on other jets. Training has the declared valid-pair BatchNorm dependence; do not claim batch independence there.

Singletons retain family attention, diagonal physical/messages, FFNs and class readout. Particle Q/K gradients can correctly vanish for one valid key; nondegenerate cases establish activity. Two- and small-particle jets need no fallback. Duplicate constituents remain distinct and may change multiplicity/prediction; only permutation invariance, not clone/splitting invariance, is required. Physical soft tracks have no energy cut or weight suppression; the model can nevertheless learn to ignore them.

Only finite valid input values enter arithmetic. The native FP32 physical-feature function must also produce finite results. Test zero momentum, coincident/near-collinear inputs, azimuth-boundary cases, mass-floor boundaries, imbalanced momenta, saturated processed inputs and large finite ordinary coordinates. Native physical arithmetic is not guaranteed finite for every arbitrary four-vector near floating-point limits. A valid-data incompatibility fails preparation/admission; it never authorizes event dropping, momentum repair, new clamps, tolerance relaxation or silent FP64 physics. Invalid rows may contain poison values in core tests and must be ignored safely.

| Computation | Production dtype/execution |
| --- | --- |
| Parameters/gradients/Ranger slow/moments | FP32 masters; native GradScaler |
| Internal 23-channel asinh and fixed identity/control mixing | FP64, then FP32; small fixed input operations only |
| Native physical relations | Native FP32, no-grad, autocast off |
| Learned Conv1d/Linear, QK and ordinary A-V GEMMs | Native FP16 autocast; evaluation FP32 |
| Pair BN | Native module arithmetic/FP32 buffers; do not cast whole pair encoder to a new precision |
| LN, State-EV sum/product/LN/GELU, softmax, residual additions | FP32 sensitive arithmetic; preserve FP64 when explicitly testing the oracle |
| EV/State-EV weighted pair reductions | FP32 accumulation; learned edge/output maps remain autocast GEMMs |
| Final CE | FP32 from raw logits |

Before each new QK GEMM, multiply Q in its FP16 dtype by the fixed host scalar `1/sqrt(head_width)`, as in native attention; do not move this scaling after the GEMM. Softmax uses FP32 pre-normalization after that FP16 QK result, with the pair bias promoted before addition. In the ordinary A-V GEMM cast the shared dropped probability tensor to FP16; EV/State-EV reductions use its FP32 version. There is one conceptual dropout mask shared by all routes, not three independent dropout calls. Audit these cast points explicitly. No BF16, TF32, global FP32 rescue, clipping, changed loss scaling policy or altered `allow_fp16_reduced_precision_reduction` setting. Native CUDA FP16 reduced-precision reduction remains True and is recorded before/after probes. These scopes are a prospective new-model policy, not permission to change frozen older campaigns.

Use query tiles of **32** for the particle axis, all eight heads together, complete sender axis N. Calculate rank-32 contextual features once per tile and reuse for all heads. Never create `[B,N,N,4,64]` or `[B,8,N,N,32]` pair-message tensors. Normalize the 64-channel pair stem per tile; do not cache a full FP32 normalized dense stem. The pair encoder/BN graph is computed once and passed explicitly into stage/tile functions.

Training uses non-reentrant checkpoints on each pure stage and its particle-query tiles, with RNG preservation for every region containing dropout. BN and the trimmer are outside both checkpoint levels. Explicitly pass graph-connected states, stem, biases and masks; never consult a cleared hook/cache or hold graphs across forwards. Evaluation disables checkpointing/dropout. Dense/chunked oracle tests inject identical dropout tensors because dense and tiled random-draw layouts otherwise differ; production fixes query-32 execution and its RNG order. Full recomputation tests compare actual unfixed-dropout executions and final RNG/buffer state. Checkpoint backward must leave all twelve BN counters unchanged from immediately after forward.

**9. Scientific controls, separately authorized**

No control below is an automatic full-training task. The initial pipeline contains one candidate only; short untouched-reference timing is disposable engineering evidence.

1. **Semantic grouping versus information-preserving mixed grouping, highest priority.** After the common 23-channel asinh conditioning and before partition/embeddings, apply one fixed orthogonal real DCT-II matrix:
   $$
   u_{ik}=\sum_{j=0}^{22}C_{kj}c_{ij},\quad
   C_{0j}=1/\sqrt{23},\quad
   C_{kj}=\sqrt{2/23}\cos[\pi(j+1/2)k/23]\ (k>0).
   $$
   The primary uses `C=I23`; the control uses exactly this matrix. Store/validate constants in FP64, multiply in FP64, then cast the result to FP32 in both versions. Keep family index sets/sizes, embeddings, widths, stage parameters, native initializer, RNG, count map, physical messages, optimizer and all normalization rules identical. There is **no post-mixing whitening, per-channel refitting, family-wise normalization, temperature adjustment or distribution-matching calibration**. Global norm and total information are preserved mathematically; group-wise distributions and subsequent nonlinear conditioning are not. Verify `C*C.T=I` and inverse reconstruction in FP64 to `atol=rtol=1e-12`. Conditioning scales are applied **before** mixing, so GeV-valued coordinates cannot dominate merely through units. Physical pair features still use unchanged raw vectors: this control retains the geometric prior and is not a kinematics-removal experiment. Contextual State-EV also still sees all banks. A difference tests measurement-aligned grouping within this common architecture, not every possible feature factorization; a null weakens that explanation but does not prove axial computation useless.
2. **Content-selective family exchange.** In all eight family-axis attentions replace A by the identity across families, retaining self-value/output maps, norms, stage count, FFNs, particle attention and all messages. Remove the now-unused Q/K weights, keeping the original V initialization slice; do not count dead Q/K parameters as capacity. Apply dropout to the four diagonal per-head weights only, then the same output dropout. This removes 65,536 parameters (`8*2*64*64`), giving 2,474,082. It tests selective family-axis exchange; joint State-EV remains an explicitly acknowledged alternative cross-family route. A fixed-weight causality test with EV/State-EV disabled additionally verifies that the family-axis path itself carries cross-family influence. Neither control should be misrepresented as removing every cross-family operation.
3. **Parameter capacity.** A full native LW State-EV with only its eight particle FFN hidden widths changed from 512 to **614**, retaining native post-FFN norms and all other components, has `2,327,462 +8*(614-512)*259 = 2,538,806` parameters, 812 below this candidate. This is a parameter control, not a compute or input-conditioning match. It retains native padding/BN behavior; report that difference. A compute-matched control needs a separately frozen model chosen from measured full-step costs before outcome inspection; neither equal parameter counts nor equal score-array counts establish that match.
4. **Other attribution/repeatability.** A same-family-axis candidate with native-style padded pair normalization could isolate the packing/BN change, and matched-seed confirmations could test reproducibility. These are further full experiments requiring their own exact specification/authorization; do not run an open-ended architecture search as admission.

The main grouping control has identical parameter shapes and total dimensions, so it addresses generic multiple-token capacity directly. Tests alone cannot establish that the grouping improves generalization; trained controls are needed for causal claims.

**10. Independent implementation and repository interfaces**

Create a new `part_ev_measurement_axial/` package, `scripts/submit_part_ev_measurement_axial.py`, `scripts/run_part_ev_measurement_axial.py`, corresponding `sbatch` wrappers and `tests/test_part_ev_measurement_axial_*.py`. Use independent `checkpoints/part_ev_measurement_axial/<new-id>/` outputs. This document creates none of those files. Preserve all existing packages, scripts, campaigns, authorities and environments.

| Proposed module group | Responsibility / inspected reuse |
| --- | --- |
| `config.py`, `protocol.py` | Torch-free exact science/task/precision/gate schemas, recipe specialization, counts and frozen closure. Import `RECIPE`/`learning_rate`, never historical multi-seed `TASKS`, optional AdamW or another campaign's authority. |
| `inputs.py`, `pairs.py` | Native trimmer wrapper, canonical 23-channel map, fixed conditioner/control matrix, valid-only native pair packing/scattering and mutable BN registry. |
| `attention.py`, `block.py`, `model.py` | Pure family and particle axes, shared contextual pair messages, eight stages and native class readout. No MHA monkey-patching or mutable bound pair hooks. |
| `oracle.py`, `fixtures.py`, `verification.py` | Independent dense FP64 mathematics, autograd/finite-difference references, structural/learning fixtures and raw witnesses; oracle imports no production computation. |
| `precision.py`, `observations.py`, `health.py` | Trace module and functional GEMMs, scopes, named buffer classes, bounded detached health summaries, all parameter/QKV-unit evidence. |
| `runtime.py`, `engine.py`, `restart.py`, `retention.py` | Native Ranger/scaler, attempted clock, complete continuous streams, mutable BN-aware restart/skip rules, atomic generations and validation transactions. |
| `benchmark.py`, `evidence.py`, `continuation.py` | Disposable actual GH200 probes, measured-cost planning and independent raw-evidence reconstruction. |
| `submission.py`, `status.py`, `metrics.py` | Immutable snapshot, source/accounting authentication, duplicate/unknown-intent handling, read-only status, complete finite validation evaluation/reporting. |

Use [fullscale data.py](../part_ev_fullscale/data.py), [optimizer.py](../part_ev_fullscale/optimizer.py), [checkpoint.py](../part_ev_fullscale/checkpoint.py), [metrics.py](../part_ev_fullscale/metrics.py) and finite per-file validation handling in [screen/data.py](../part_ev_screen/data.py). Inspect the hardened [scalar/vector submission](../part_ev_scalar_vector/submission.py), [continuation planner](../part_ev_scalar_vector/continuation.py), [restart](../part_ev_scalar_vector/restart.py) and [runtime](../part_ev_scalar_vector/runtime.py) as semantic examples, not importable axial controllers. Their fixed-buffer assumptions and RMS-model skip rules are inappropriate for mutable pair BN. Native-source log paths may be canonical Slurm `%x/%j` patterns or their exact expansion; validate either precisely rather than inventing provenance failure from one accepted representation.

`build_model(seed=101,trim=True,checkpointed=True,query_chunk=32)` returns the single primary architecture with validated inventories. Public `forward(points,features,vectors,mask)->logits[B,10]` accepts the authorized inputs only. A post-trim `forward_core` takes aligned tensors for mathematical tests; `PairEncoder.forward(vectors,valid)` returns Z, eight bias arrays and a bounded packing/BN witness; `AxialStage.forward(H,Z,bias,valid)` is pure except its explicit RNG. Test-only eager/dense/control entry points cannot silently select cheaper production mechanisms. Training precision is owned by one explicit runtime context; do not inherit a stale `.mod.use_amp` dependency from an old wrapper.

Define canonical registration/naming (`family_embed.g`, `family_identity`, `pair.prefix/heads`, `stages.l.family/particle/ffn/state/ev`, `final_family_norm`, `fusion`, `count_map`, native readout) and persist every name/shape/dtype, alias relation, parameter count and initialization digest. The frozen source closure includes transitive local imports and installed native-source fingerprints; model-family names in old auditors are not evidence of correctness.

**11. Mathematical, gradient and trainability verification**

Independent CPU FP64 references must implement both softmax axes with explicit loops/einsums, valid-only symmetric packing, BN train/eval equations (including unbiased running-variance update), ordinary EV, shared contextual messages, all three residual sublayers, fusion and native class-block equations. They may read copied constants/weight tensors, not call candidate attention/normalization/packing routines. Include a dense all-pair reference that gathers exactly the valid lower triangle for BN; equality to native padded BN is not the expected oracle. For whole learned-model precision/gradient comparisons, generate the native physical features once in FP32 and promote that identical fixed tensor for every precision role. Test native physical arithmetic separately with an independent FP32 expression and well-conditioned FP64 diagnostics. Near mass-floor/cancellation boundaries, a recomputed FP64 geometry is not the same input as native FP32 geometry and cannot silently replace it in the learned-model oracle. Geometry remains no-grad in every production/oracle role; all learned pair-network derivatives remain active.

| Test family | Required evidence |
| --- | --- |
| Input map | Every supplied coordinate reaches its declared family; exact index/shape checks; asinh/control inversion witnesses; no raw/error/observer access; redundant coordinates remain distinct authorized entries |
| Both attention axes | Independently verify query/key orientation, head/family mapping, scaling, sender softmax and family softmax; one-axis hand-computable nonuniform examples, not only uniform/identity states |
| Pair encoder | Valid-only M/count/order, native feature order, self/off-diagonal scatter values/gradients, running-stat equations, no invalid data contribution, all eight independent head buffers |
| Coupling/activity | Nonzero family off-diagonal weights; perturb tracking/PID and observe a later kinematic QK change with message routes diagnostically cut; restore full routes and verify learned stem/state/EV parameter VJPs |
| Masks/set behavior | n=1,2,3,7,17,65,97,128; mixed counts, holes, padded poison, duplicates, independent jet permutations; core/evaluation and native-trimmer claims tested separately |
| Gradients | FP64 autograd and central/directional differences, primitive gradcheck, all intended parameter tensors and packed Q/K/V weight slices, EV and State output heads; explicitly identify native key-bias null slices |
| Checkpointing | Dense/tiled values and all parameter gradients with injected identical dropout; stage/tile recomputation with actual RNG and no retained graph/cache, exact modes/RNG and BN update counts |
| Whole model | Actual dimensions/counts/595 tensors, class order, one count map, native-readout parity, no stale/scaffold particle modules or registered dead routes |
| Learning | Frozen synthetic separable ten-class fixture, actual Ranger/CE/scaler, meaningful loss reduction and all routes active; no identity-only proof |

FP64 math limits: values `rtol=1e-8, atol=1e-10`; analytical gradients `1e-7,1e-9`. Gradcheck uses `eps=1e-6, rtol=1e-3, atol=1e-5`; directional checks use steps `[1e-4,1e-5,1e-6]`, reporting convergence and cancellation. Compare FP32 to FP64 with values `2e-5,2e-6` and gradients `2e-4,2e-5`. Checkpoint/eager FP32 comparisons use these same value/gradient limits. Report absolute errors and worst tolerance ratios, not only a pass flag.

Prospective **AMP v1** qualification is frozen before any candidate GPU result. Forward fixtures use batch 2, lengths `[1,2,3,7,17,65,97,128]`, seeds `[2409,4291]`; raw-logit unit is each complete ten-logit jet, limit `||error||2 <= .002 + .002*||reference||2`. CE uses the ordinary scalar `atol=.002, rtol=.002` criterion; no logit centering/rescaling. Full gradient fixtures are `(n,seed)=(3,618),(7,1770),(128,4291)`, scalar objective `sum(logits*arange(1,11)/10)`, loss scale 1, dropout off and fixed BN evaluation state. Compare AMP to both FP32 and FP64. Each named gradient tensor and each packed Q/K/V weight slice/EV-output head has limit `||error||2 <= .001 + .01*||reference||2`; FP32-to-FP64 remains elementwise as above. Keep legacy elementwise AMP errors as diagnostic witnesses, not a substitute for these predeclared norm units. No favourable-fixture selection after seeing failures.

Raw packets contain input/weight identity, BN buffers, precision/backend observations, logits, losses and all named unscaled gradients, including packed-unit boundaries. CPU summary and dispatch independently recompute norms, CE, active routes, required cases and finite/limit checks from arrays. A single failing jet/unit blocks admission. Numerical failures require localization and a new explicitly reviewed version where necessary; do not enlarge tolerances, change probes, suppress fields or use all-FP32 training to turn them green. Norm criteria do not prove tail-ranking stability; final metrics remain empirical.

The fixture generator is fixed as follows. Use a private CPU float64 torch generator, seed as specified, and draw `eps[B,N,4]` from the standard normal in one call. Set `y_b=b%10`, valid length `n_b`, and, for valid j, `u=(j+1)/(n_b+1)`. Define `pt=20+2*y+u+.01*eps0`, `eta=.15*sin(pi*u+y/10)+.001*eps1`, `phi=.15*cos(2*pi*u-y/10)+.001*eps2`; use `px=pt*cos(phi)`, `py=pt*sin(phi)`, `pz=pt*sinh(eta)`, `E=sqrt(pt**2+pz**2+1)`. Form f0/f1 from `.7*(log(pt)-1.7)` and `.7*(log(E)-2)`, f2/f3 from `.7*(log(pt/jet_pt)+4.7)` and `.7*(log(E/sum(E))+4.7)`, with `jet_pt=hypot(sum(px),sum(py))`; f4 is `4*(hypot(eta,phi)-.2)`. Clip only those five channels to the YAML bounds [-5,5]. Let type `(y+j)%5` select one of the five native PID flags, charge zero for neutral-hadron/photon types and `(-1)**(y+j)` otherwise. Set f11=`tanh(.3*(y-4.5)+.02*sin(j+1)+.005*eps3)`, f12=`.1+.01*(j%3)`, f13=`tanh(.15*(y-4.5)+.03*cos(j+1))`, f14=`.2+.02*(j%2)`, f15/f16=`eta/phi`, and points=`[eta,phi]`. These synthetic angular offsets need not describe a fully realistic detector event; they are bounded computation/learning fixtures, not production preprocessing. Populate invalid particle slots by wrapping the valid entries, then apply the actual prefix mask. Cast public arrays to FP32 only after constructing them. Freeze the resulting raw hashes in the prepared fixture manifest.

For AMP batch-2 fixtures, `n_0=N`, `n_1=max(1,N-1)` and y is unused except for deterministic feature variation; use the predeclared lengths/seeds above. The learning fixture uses B=20,N=9, `n_b=7+(b%3)`, seed 719101 and labels y (two jets/class), with native trimming disabled so its retained observations remain fixed. Enable the actual training dropout/checkpoint/BN path. Run 16 successful actual Ranger updates within at most 64 attempted fixture updates. Require every intended parameter tensor to receive a finite nonzero gradient somewhere in the bank and finite evolving optimizer state. Compare initial versus trained parameters in FP32 evaluation using the **same final learned BN buffers** for both, requiring trained fixture CE at least 1% lower; changing running statistics alone is not learning evidence. This tests basic learnability, not anticipated JetClass accuracy; implementation cannot choose a new fixture after an unsuccessful qualification. No fixture, probe or benchmark becomes production exposure/state.

At each numerical gate validate the substantive raw input/mask/parameter inventories, not a fixture declaration containing `passed=True`. CPU-only success is local software evidence; actual GH200 execution remains required at production admission.

**12. Complete continuation, AMP skips and validation transactions**

Use immutable authorities for science, exact recipe/precision/tolerances, source, data, environment, task, initial parameters, admitted production plan and run. Each restart payload includes all model parameters and buffers; every one of the twelve BN running mean/variance/counters; family/control constants; complete RAdam per-parameter step/first/second moments, ten-entry cache and groups; all Lookahead slow weights/counter; full GradScaler; Python/NumPy/CPU/CUDA RNG; every module mode; native trimmer enabled flag/counter; both private loader generators and stream descriptors/cursors; attempted/successful/skipped counters; consumed train/validation batches; pending/committed validation, first-tie selection and referenced checkpoint hashes; and bounded last-health records. Serialize no live graph or gradients.

Fixed and mutable buffers are separate explicit inventories. Validate constants against the constructor; restore BN from the snapshot. Never compare saved BN means with a fresh constructor as if they were constants, or omit them because they are not optimizer parameters. Store the optimizer parameter-ID/name/order bijection and reject incomplete or differently ordered state.

At a committed boundary the optimizer group contains the **last applied attempted LR**, `learning_rate(max(attempts-1,0))`; immediately before the next attempt set `learning_rate(attempts)`. Explicitly test interrupted/resumed skips around indices 699,999/700,000, 979,999/980,000 and the final attempt. Do not infer successful stepping from scaler scale alone: reconcile observed native Ranger calls, per-parameter successful-step state and Lookahead with the scale/growth transcript.

Required invariants include `attempts=successes+skips=train_batches_consumed`, Lookahead counter `successes % 6`, valid RAdam successful-step bookkeeping, `validation_batches_consumed=2500*committed_checks`, at most the current scheduled check pending, and every committed check at its correct 20k boundary. In the canonical production trajectory each pair BN `num_batches_tracked` equals attempted training forwards, including skipped updates; ordinary validation/evaluation and checkpoint backward add none. Do not run extra train-mode diagnostic forwards on production state. Source/data changes, extra seeds or resets fail continuation authority.

**Skip semantics:** when native GradScaler skips an optimizer step, parameters, RAdam cache/moments/steps and Lookahead state must remain exactly at the pre-attempt values. BN buffers have already advanced once during forward, and data/RNG/trimmer state advance normally. Record a post-forward/pre-backward BN witness; after backward/skip it must be unchanged, proving checkpoint recomputation did not update it again. Scaler backoff/growth and attempted LR advance according to the native implementation. A scalar/vector RMS-model proof requiring the entire model `state_dict` to remain unchanged on a skip is wrong for this candidate.

After the 16-success fixture learning state, run a native CUDA continuation probe of 12 further successful updates, at most 64 attempts, splitting after three successes and inserting a test-only validation transaction after four. This straddles Lookahead synchronizations at successes 18 and 24. Produce uninterrupted, repeated, disk-restored and restored-repeat transcripts. Native incidental skips remain recorded; an all-overflow/exhausted probe fails. In a separately tagged overflow trial, inject a real nonfinite scaled gradient **before native unscale/step**, after restoring from disk, and authenticate genuine scaler recovery and the exact skip invariants above. Injection is never enabled in production. The short fixture's transaction trigger is a test, not a changed production validation schedule.

Exact serialization/immediate restoration compares all keys/types/shapes/dtypes, tensor values, buffers, RNG, optimizer, scaler, health state and counters exactly. Recomputed trajectories compare floating parameters, moments, slow weights and BN floats elementwise under

$$
|a-b|\le\min(10^{-4},10^{-5}+10^{-4}|b|),
$$

and CE under `min(2e-4,1e-4+1e-5*abs(reference))`. Inputs, cursors, RNG/private generators, modes, scaler histories, skip sequence, LR, integer BN counts, validation phase and selection decisions remain exact. Independently validate health on both paths; typed floating health summaries have predeclared numerical witnesses and discrete threshold-crossing evidence, not a blanket exemption. Exact restore and later bounded trajectories are different verdicts. Fresh-from-seed repeatability is reported separately; failure is not excused by a passing restored comparison.

Recreate both continuous loaders with original epoch-zero split/rank/worker/private-generator seeds and original file membership. Replay the committed batch counts with **no model forward/backward or optimizer work**, verify next raw-batch hashes and reconstructed private generator states (`loader.generator.get_state()`), then restore saved model/global RNG/modes/trimmer state. Preserve consumed versus prefetched semantics; a Python iterator index alone is insufficient. Measure increasing replay costs and test real train/validation ROOT streams on GH200 later. No dataset copies or per-event hidden-state caches.

The mandatory actual-ROOT model probe uses batch 512/two workers and a fresh candidate with trimming **enabled**: obtain three successful real Ranger updates within at most 64 attempted updates, commit a separately tagged diagnostic pending-validation state, evaluate one real FP32 validation batch and obtain three more successful updates within at most 64 further attempts. Save actual consumed-batch/attempt counts, including all skips; reconstruct from disk by replaying exactly the saved training count and original validation cursor, then repeat the same validation/train tail, including its skip sequence. Compare next-input hashes, private generators, full populated optimizer state and the declared trajectory limits. Repeat after restoring again. A second loader-only probe consumes three batches of each split, reconstructs after two, and requires exact third-batch/private-generator matches. Diagnostic validation uses a distinct `probe_validation_batches` field and **never increments production committed checks**. Its authority explicitly says `probe`, so S4 rejects it. This exercises actual stream/BN/trimmer/mode continuation without forging an early production check or changing the 20k schedule; software failure tests separately cover the full 2,500-batch transaction.

At each scheduled check: (1) commit a full `validation_pending` pre-check generation; (2) evaluate the next 2,500 continuous validation batches in FP32 without training-loader advancement; (3) durably publish check data and strictly improving selected weights; (4) atomically commit a new generation/pointer binding post-check cursors, RNG/modes, check record and selection; (5) reclaim only owned unreferenced objects. A crash before the pointer commits retries from the pending state, never retaining a metric from an uncommitted cursor. First exact ties preserve the earlier checkpoint.

Save full state initially, every 1,000 attempts, before/after validation, at controlled allocation stops and final completion. Keep two committed generations plus one write temporary; retain selections referenced by either generation plus final deployment and one temporary. Files and their parent-directory entries must be durable before pointer commit. A corrupt latest generation fails by default; previous-generation rollback requires reviewed recovery and a recorded lost/recomputed tail. Unexpected hard failures stop the automatic chain pending reconciliation; no selection among restarts for better scores, fine-tuning from selected weights, warmup reset or extra canonical update budget.

**13. Stages, source authority and automatic production workflow**

| Milestone | Meaning | What missing/failing evidence blocks |
| --- | --- | --- |
| S1, benchmark queue-ready software | Implemented candidate/pipeline; applicable local math, gradients, learning, precision, checkpoint, transaction, completion-gate rejection, source-closure and submission tests pass; remote-only gates encoded and pending | Declaring software ready to queue its benchmark; no prior GH200 benchmark required |
| S2, remote submission preflight | Actual installed environment/source, storage, account/partition/QoS and feasible **initial** requests verified before submission | Initial pipeline submission; no benchmark-derived production feasibility inferred |
| S3, production admission | Actual queued preparation/GH200 benchmark pass correctness, numerical, memory, restart and measured-cost gates; summary and prequeued dispatch independently reconstruct raw evidence | Automatic candidate production submission |
| S4, training completion/evaluation eligibility | Actual full million attempted updates, 50 committed checks, coherent continuation and selected-checkpoint provenance | Final evaluation |
| S5, evaluation completion/reporting | Actual complete required population, matching prediction chunks/checkpoint and global metrics | Publishing completed final results; diagnostic/status reports remain allowed |

After later S1/S2 success and execution authorization, the single initial pipeline queues **prepare -> benchmark -> summary/admission -> dispatch**. Benchmark depends `afterok` on prepare; summary depends `afterany` on benchmark and reports failures with a nonzero verdict; dispatch depends `afterok` on summary. Dispatch is part of the **initial submission**, not a second manual command. A failed preparation/dependency may leave downstream jobs unable to run; read-only status must report that honestly, with no production bypass or blind duplicate pipeline.

Dispatch independently reopens the prepared authority, actual raw proofs, measured windows, memory/I/O evidence, source/environment/data identities and owned Slurm accounting. Verify owner, account, partition/QoS, phase resources, exact executable/arguments, snapshot, working/output/log paths, dependencies, job IDs and exit status. CPU preparation has no GPU; benchmark has exactly one actual GH200. Missing accounting, omitted cases, altered arrays, failed benchmark or an editable green summary blocks production.

The later reviewed initial pipeline authority explicitly binds `auto_production=true`, the one task/seed, `allow_segmented=true` and `max_continuations=8`; it authorizes the measured single-allocation-or-bounded-chain decision below without another post-benchmark manual command. This document itself grants no execution authority. A controller must not silently inherit a different model's `single_training_allocation` default or an unreviewed resource ceiling.

After admission, atomically seal a single-candidate production authority and submit exactly one chain: **train or bounded serial train segments -> full-completion gate -> finite full-validation evaluation -> report**. Independent evaluation repeats S4 before loading selected weights. Report repeats S5 before publishing completed results. Disposable learning/reference-timing states are discarded as training origins; production initializes fresh seed 101 with zero cursors/trimmer counter and no populated optimizer state.

Freeze an independent allowlisted source snapshot including every local transitive dependency needed by model, controls for short timing, streams, optimizer, metrics and controllers. Record file hashes, actual Weaver/native source and Python/PyTorch/CUDA/cuDNN/NumPy/uproot/awkward identities and relevant backend/environment settings. Reject dirty relevant executable sources, symlinks/path escape, missing imports and imports from the live checkout. Test closure after removing live checkout from import paths. Hashes establish identity/integrity in owned storage, not protection against an owner rewriting every authority and proof.

Before **every** Slurm submission, durably write an intent binding run/source/phase, exact request and dependencies. Strictly parse an acknowledged ID. Timeout, malformed/empty reply or uncertain acknowledgement means **unknown**, not absent: reconcile through exact owned accounting/commands before any retry. A kernel lock prevents concurrent dispatch; an existing complete chain is idempotent. Partial chains permit only a verified missing tail after reviewed reconciliation; never a second training root. No automatic cancellation or retry of unexpected/foreign/unknown jobs. Test ambiguity at every pipeline and production boundary, including failure after training is acknowledged but before evaluation is queued.

Sanitize inherited rank/NCCL/Slurm/allocator overrides while preserving Slurm's actual allocated `CUDA_VISIBLE_DEVICES`. GPU workers verify one visible GH200 and the declared interpreter; CPU controllers hide CUDA. Use frozen imports, disabled TF32/cuDNN benchmarking and declared thread counts. Shell wrappers forward TERM/USR1, wait for the child and propagate its true exit status. `plan/status` are read-only and distinguish submitted, observed, committed and admitted state.

**14. One-GH200 measurements and allocation planning**

Target the existing Tigris aarch64 interpreter `/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python`, repository source location `/home/ryreu/atlas/Fresh_check`, one GH200, 12 CPUs, 128 GiB host RAM, two loader workers and four compute threads, subject to S2 actual compatibility/limits. No environment install or SPORC port. Initial phase walltimes are prepare 120 minutes, benchmark 180, summary 15, dispatch 30. Prepare/summary request 4 CPUs/16 GiB each; dispatch requests 2 CPUs/8 GiB; all three hide CUDA. Later completion requests 2 CPUs/8 GiB/30 minutes and reporting 4 CPUs/32 GiB/60 minutes, subject to measured feasibility. GPU evaluation uses the declared one-GH200 resources. Production/evaluation walltimes are derived at S3, not guessed from these initial times or old campaigns. The benchmark child limit is 9,900 seconds with at least 900 seconds reserved for safe termination within its request. Admission requires every probe and timing window to finish.

Required later disposable measurements use candidate and untouched full-LW reference separately. Match their initial real-data batch fingerprints for the authentic-stream arms and their synthetic hashes for the explicitly marked capacity arm; preserve the exact execution recipe:

- 20 settling attempts plus **4,200 measured full training attempts** in complete windows `[1000,1000,1000,1000,200]`; settling is not optimizer LR warmup. Include fetch, transfer, forward, CE, scaler/backward, recomputation, Ranger, synchronization and normal health overhead. Record actual LR, success/skip, scaler and Lookahead histories.
- Maximum-capacity stress: use the fixed synthetic generator above with B=512,N=128, every `n_b=128`, seed 128512101 and labels `b%10`; retain its single frozen input batch across 10 settling plus 40 measured full optimizer attempts. Disable trimming in this named probe only and verify `[512,128,4,64]` and all 128 valid particles. Do not relabel wrapped padding as real constituents. This gives a reproducible dense worst-capacity workload without changing production sampling; authentic-stream timing remains separately required. Include separate mixed-count/singleton and near-collinear numerical cases. Production trimming remains native.
- FP32 continuous validation on 128,000 authentic validation events; finite per-file evaluation on one authentic 100k-event validation file at batch 256, plus batch-512 capacity and synchronized batch-one latency. No test files.
- Three populated restart writes/loads and selected-weight writes, taking the worst; include device copies, fsync, pointer commit/reclamation and authentication. Measure cold process entry through imports/CUDA/loaders/first batch, real-stream replay rates and the largest projected replay, file publication/readback and full-5M global metrics in an isolated CPU process.

Record CUDA peak **allocated and reserved** memory over complete forward/backward/recompute/optimizer and inference paths, with `allocated<=reserved` and both below 90% of actual device total. Include process-tree/cgroup transient peaks, loader workers and metric process; require host peak below 90% of allocation, no OOM events and no missing peak coverage. Settled live allocated memory after releasing graphs/gradients may not grow by more than 64 MiB over four repeated checks. Post-step samples alone are not peak evidence. Run audited and unaudited complete-step timing arms so instrumentation cannot conceal memory/cost; identify scope coverage through actual execution, not a name substring.

The 4,200-attempt arms use normal production health cadence, not a full tensor trace on every attempt. Pair a separate fixed-length 10+40 audited probe with an otherwise identical unaudited probe: verify loss/all named gradients within the frozen numerical limits, exact RNG and BN-counter progression, and the same substantive operator paths before comparing their measured peaks/timing. Record functional-linear and checkpoint-recompute provenance as well as module names. Preparation binds only train/validation files and entry counts, verifies the native YAML bytes, rejects adjacent generated auto-YAML overrides, and audits 4,096 train plus 4,096 validation events for finite supplied features/native physical arithmetic; these are input checks, not selection/tuning or production optimizer exposure.

Algebraic estimates at B=512,N=128, not measured peaks:

| Object/cost | Estimate |
| --- | ---: |
| FP32 parameters / parameters+moments+slow / plus gradients | 9.69 / 38.75 / 48.44 MiB, before buffers/metadata |
| One FP32 family state `[512,128,4,64]` | 64 MiB; eight stage checkpoint inputs approximately 512 MiB |
| One dense particle-score tensor, FP16 / FP32 | 128 / 256 MiB |
| One query-32 FP32 particle-score tile | 64 MiB |
| One FP32 family-axis score tensor `[512,128,4,4,4]` | 16 MiB |
| Dense FP16 pair stem / all eight FP16 bias arrays | 1,024 / 1,024 MiB |
| One packed width-64 FP16 pair hidden activation, M=4,227,072 | 516 MiB; several BN/activation/gradient arrays may coexist |
| One FP32 rank-32 query tile `[512,32,128,32]` | 256 MiB; multiple intermediate tensors may coexist |
| Body forward MACs per stage/jet | `305152*N + 3328*N*N` = 93,585,408 at N=128 |
| Eight-stage body forward | 748,683,264 MACs/jet |
| Physical pair encoder/head learned forward | 103,563,264 MACs/jet at full length |
| Embedding + fusion + class blocks | Approximately 15,327,744 MACs/jet |
| Total counted learned/body forward | Approximately 867.6M MACs/jet, 1.74 GFLOPs with MAC=2; excludes norms, softmax, geometry, dropout/scatter and other elementwise work |

Equal score counts to native eight-head attention do **not** equalize cost: value width doubles, a second attention axis is present, contextual projections read 256 channels, EV outputs widen and valid-pair packing/scattering has its own cost. Body backward plus full recomputation is roughly three additional forward-equivalent bodies; nested tile recomputation, normalization, pair-encoder backward and allocator overhead require actual profiling. Report unsupported profiler operators and retained autograd storage; never convert nominal FLOPs or parameter count directly into hours.

Let `tau_a` be the larger of the slowest complete real-data window per attempt and the maximum-length stress per-attempt time **plus measured fetch time**. Let `tau_v` be the measured 128k validation time, `tau_r` worst complete-restart write, `tau_w` worst selected-write, `tau_c` cold startup, and `m` the number of planned continuations. A conservative initial projection is

$$
T=1.30[10^6\tau_a+(500+10m)\tau_v+
(1120+10m)\tau_r+(51+m)\tau_w+(m+1)(\tau_c+T_{audit})+
\sum_{j=1}^{m}T_{replay,j}].
$$

The extra validation allowance covers one interrupted check per continuation. The restart-write bound deliberately exceeds 1,000 global periodic writes, 100 scheduled validation writes, initial/final publications, segment entry/stop commits and those retries; the selected-write bound also allows a retry publication at each continuation. Enforce the specified cadence and verify its maximum call count with transaction simulations. Estimate evaluation separately from the slower finite/streaming per-event cost, all 50 file writes/readbacks, selected-weight load, cold startup, global metrics and audit, with the same 1.30 margin. Record actual skip fraction and require below 5% over admission timing and production checkpoint windows; no compensating attempts.

S2 freezes live account/partition/QoS limits and a reviewed total resource ceiling for this new run. S3 rechecks them against measured requests. Prefer one full training allocation if it fits. Otherwise the initially authorized policy selects the **smallest feasible finite serial chain of at most nine segments/eight planned continuations**; this is one trajectory, never a set of candidates. Production authority freezes all boundaries and requests before dispatch. For k segments, use attempted-work boundaries `ceil(i*1e6/k)` and include each segment's actual scheduled checks/writes and increasing replay cost `a_start*tau_replay_train +2500*floor(a_start/20000)*tau_replay_val`. Count periodic boundaries by floor differences, not a reset segment-local counter. A conservative segment restart-write count is periodic boundaries plus twice its scheduled checks, two writes for a possible pending-check retry on a noninitial segment, and six entry/stop/publication writes; the global bound above exceeds the summed bound. Each segment request uses the same 1.30 margin plus safe shutdown reserve, and their full sum must fit the reviewed total resource ceiling. Every request must also fit current live allocation limits and `sbatch --test-only`. Reserve at least 900 seconds or worst measured safe commit/shutdown time, whichever is larger. If no permitted chain fits, admission fails; do not clamp to an old 480-hour setting, shorten training, reduce batch/width/rank or detach a route.

Dispatch queues the entire bounded production chain and completion/evaluation/report tail once. Successors may use `afterany` because an authenticated controlled checkpoint stop exits 75; they proceed only after that declared stop plus a valid committed restart, or no-op after complete training. Unexpected exits/unknown allocations fail closed for reviewed recovery. Resume pending validation before any further optimizer attempt. Finite evaluation may similarly continue authenticated file chunks under a frozen bounded request plan; timeouts are not completion. No automatic unlimited retry chain.

**15. Bounded storage and evidence**

For P=2,539,618 use conservative populated-payload limits `W=8P+2 MiB` for inference weights (21.38 MiB) and `R=24P+16 MiB` for full restart (74.13 MiB). Actual serialization must be measured, including mutable BN/RNG/optimizer metadata. Reserve

`4W +3R +5,000,000*48 +256 MiB logs +64 MiB reports +4 GiB disposable proof evidence +256 MiB source +4 GiB free reserve`,

approximately **9.09 GiB**. The larger proof allowance than older 2-GiB examples is deliberate for retained raw gradient/continuation packets; it is not a dataset cache. Enforce a combined 4-GiB proof cap: at most 52 raw full-state packets of 64 MiB, three gradient packets of 48 MiB, sixteen forward packets of 256 KiB, one 128-MiB probe checkpoint and 128 MiB of other mathematical/transcript evidence. These are upper bounds, not required padding/files; record actual populated sizes. Fail preparation if required raw evidence exceeds a bound rather than deleting proof required by dispatch. Retain authenticated required proof after production begins. Never estimate disk use from empty optimizer state.

The 4W/3R terms cover referenced selections, final deployment, two restart generations and write temporaries. Predictions use ten FP32 logits and one int64 label per validation event: 48 bytes/event before bounded sidecars, in 50 file-sized chunks. Use native file identity and entry ranges in manifests to prove population coverage without a large per-event object archive. Include chunk temporaries/sidecars in observed headroom; if the implementation exceeds declared slack, revise and re-admit the budget before production.

Reuse shared official train/validation files in place. No copied ROOT files, hidden-state caches or per-attempt tensor logs. Only authenticated owned paths may be reclaimed; preserve unrelated files, previous campaigns and temporary publication space. Recheck quota/free reserve before every large write. Evaluation reuses only validated chunks bound to the selected checkpoint and exact input file/range; it computes global metrics, not shard-averaged ROC.

**16. Stage-specific admission matrix and fault tests**

Every row is mandatory **at its indicated stage**, blocking the indicated action. Summary and dispatch reconstruct S3 from required raw records, including authenticated S1 proofs. Actual S4/S5 population requirements are not preconditions for starting production; testing their gate software is a pre-production requirement.

| Requirement | When checked / action blocked | Required evidence and failure cases |
| --- | --- | --- |
| Science/input/source definition | S1 → queue-ready software; S2/S3 actual identities → submission/production | Exact task/seed/recipe/YAML, only authorized tensors, committed transitive closure; reject test inventories, changed source or extra full tasks |
| Exact architecture/inventory | S1 and S3 → software readiness/production | Four persistent families, eight stages, all message routes, native readout, 2,539,618 parameters/595 tensors and correct mutable/fixed buffers; no hidden ordinary-particle bypass |
| Independent math/gradients | S1 local, S3 required preparation/GPU cases → readiness/production | Both axes, pair packing/BN, rank sharing, derivatives, actual nonzero routes; missing cases or any violated limit blocks |
| Masks/permutations/domain | S1/S3 → readiness/production | Padding/holes, duplicates, singleton/max jets, wrapper/core distinctions, physical domain and no invalid BN contribution |
| Trainability/AMP health | S1 applicable local, S3 actual GH200 → readiness/production | Real Ranger fixture learning, complete raw numerical units, actual precision/operator inventory, native skip accounting and memory/backend settings |
| Exact serialization | S1 populated local, S3 GPU → readiness/production | Full model/BN/optimizer/scaler/RNG/private-stream state exact on restore; reject any missing or perturbed state |
| Numerical continuation/skip | S1 local, S3 GPU and real ROOT → readiness/production | Bounded uninterrupted/restored/repeated trajectories, sync/overflow boundaries, exact discrete state and correct once-per-attempt BN updates |
| Transaction/retention software | S1 and authenticated at S3 → readiness/production | Crashes across restart/validation/selection pointers, owned cleanup and bounded disk; no stale metrics or unrecorded fallback |
| Submission/prequeued dispatch software | S1 and authenticated at S3 → readiness/production | Normal/failed/partial/unknown/concurrent pipeline and production chains; independently rejected resealed forged evidence; exactly one root |
| Completion/evaluation gate **software** | S1 and authenticated at S3 → readiness/production | Reject incomplete/forged million-step/50-check records, wrong selected identity, missing/duplicate/mixed prediction chunks; no green-flag trust |
| Actual remote preflight | S2 → initial submission | Actual environment/source/storage, account/partition/QoS and feasible prepare/benchmark/summary/dispatch requests; no claim of production feasibility yet |
| Actual correctness/restart/precision | S3 → automatic production | Required owned queued preparation/GH200 results, independently reconstructed values/limits/packet populations, valid accounting |
| Actual capacity/transient peaks | S3 → automatic production | Batch 512/max 128, full backward/recompute, GPU allocated/reserved and host/cgroup peaks with margins; samples or small-N-only proof insufficient |
| Actual timing/storage/requests | S3 → automatic production | Complete windows, validation/evaluation/replay/I/O/metric costs, durable bounded storage and entire measured serial plan within live/reviewed limits |
| Full training completion | S4, after production → evaluation | Actual canonical 1M attempts, 50 committed scheduled checks/125k validation batches, coherent BN/optimizer/continuation/cursors, maximum-accuracy first-tie selection and matching weights |
| Final evaluation completeness | S5, after evaluation → completed reporting | Actual balanced 5M population, exact file/range coverage, all chunks bound to one selected checkpoint, native global metric/tie conventions |

Inject failures before/after payload and directory fsync, pointer publication and reclamation; while publishing improving weights; during validation; at attempt one million before completion; during evaluation chunk writes; and after every acknowledged Slurm stage. Cover corrupt latest/selected state, malformed modes/RNG/BN buffers/counters, reset LR/cache/slow weights, incomplete replay and changed next-batch fingerprints, incorrect overflow state, disk full/permission errors, symlinks/path escapes and unrelated files that must survive cleanup.

Forge case coverage, numerical arrays/limits, resource scopes, source/environment identities and summary booleans, recomputing outer hashes where possible: independent reconstruction must still reject substantive violations. Test missing accounting, foreign/wrong allocations, live-limit changes, omitted dispatch, duplicate lock acquisition, partial train/evaluate tails and ambiguous acknowledgements. Gates must inspect their actual execution path; a fabricated success JSON or a native-only auditor that never observes axial operators is not verification.

**17. Completion, evaluation and interpretation**

S4 authenticates actual final restart and the whole ordered continuation/check ledger, not just a terminal job. Require precisely the full attempted/check schedule, every selected reference, complete per-parameter Ranger state and the single selected deployment checkpoint. Evaluate only after that gate; a successful short allocation cannot unlock it. Test gate rejection locally before production, but satisfy it on actual production only afterward.

Routine evaluation covers all balanced **5M validation** events with the native finite-file loader, FP32 policy and one selected checkpoint. Authenticate every prediction chunk/file range, metadata/entry/label counts and checkpoint/source identity before S5. Compute native accuracy, confusion information, explicit macro OVR/OVO AUC and the full signal-versus-QCD rejection vector from `logit_s-logit_QCD`: R50 for Hbb/Hcc/Hgg/H4q/Zqq/Wqq/Tbqq, R99 for Hqql and R99.5 for Tbl. Preserve `ceil(eff*n_signal)` order-statistic threshold and inclusive ties, reporting achieved signal efficiencies and accepted QCD counts. Supplementary R30, if retained, is predeclared and applied identically. Preserve point estimates; report finite-sample acceptance uncertainty and whether signal-threshold uncertainty is included. Zero QCD survivors are not a precisely measured infinite rejection.

The full validation population overlaps checkpoint selection. No independent-test score is produced by this plan/pipeline. Test evaluation later requires a separately frozen authorized protocol, and historical aggregate test use must remain disclosed. Never tune grouping, checkpoint, seed, operating point or architecture from test outcomes.

Before claiming a matched improvement, audit an existing completed one-GH200 reference for science/source, inputs/streams, initialization, full Ranger/LR, precision/BN, attempts/checks and selection/evaluation identity. If none is compatible, qualify historical/cross-runtime comparisons; no automatic full reference training is authorized. Single-seed results do not establish reproducibility, and a candidate win alone does not identify semantic grouping as its cause.

Main scientific risks are redundant measurement specialization, weak tracking families, extra capacity doing the work, context/State-EV bypassing the intended family-axis route, valid-pair BN changes or count shortcuts explaining gains, loss of useful scaling after normalization, and class-wise tradeoffs. Engineering risks include large pair graphs/BN activations, slower FP32 pair reductions, nested-checkpoint RNG errors, extra BN updates, FP16 overflow/cancellation and expensive stream replay. Report admission failures separately from a completed scientific underperformance. Do not rescue either by modifying the locked recipe or existing campaigns.

**18. Implementation sequence and acceptance**

1. Freeze the primary equations, input/family indices, native-source identities, exact parameter/buffer inventory, dtype/initialization rules and independent FP64 references. No architecture menu remains for implementation.
2. Implement and verify input conditioning/valid-pair encoder/BN, family and particle axes, EV/State sharing, complete stages and native readout. Assert counts and every intended active route before optimizing execution.
3. Add fixed query-32/nested checkpoint execution, precision tracing, raw numerical packets, actual Ranger learning and BN-aware native-skip/continuation verification. Eager parity is necessary; identity initialization is not a proof.
4. Adapt continuous streams, complete restart/retention, validation transactions, finite evaluation and completion/report gates. Fault-test populated state and incomplete/forged completion before scheduler integration.
5. Build isolated source/authority/evidence/submission/status modules and wrappers. Verify transitive closure, initial prequeued dispatch, independent raw reconstruction and duplicate/unknown/partial-chain handling. No old campaign-specific schemas or RMS/fixed-buffer assumptions may survive unnoticed.
6. Declare **S1 benchmark queue-ready software** only when applicable local steps 1–5 pass. Explicitly list actual aarch64 environment, Slurm/filesystem, ROOT/GH200 precision/restart/peak-memory and runtime proofs as pending remote gates. S1 does not require a previously executed GH200 benchmark.
7. Under later execution authorization, perform S2 actual preflight and submit the initial four-job chain. Its queued preparation/benchmark establish S3; summary and the already-queued dispatcher independently admit and submit one measured candidate production chain without another manual command. Missing/failed evidence blocks that submission. Actual S4 full training gates evaluation; actual S5 complete evaluation gates completed reporting.

The plan is concrete enough to implement, but no candidate code, tests, remote checks, benchmark admission, production or scientific gain is claimed here. The frozen design fits the locked comparison without a requested recipe exception. If it cannot meet substantive numerical/resource requirements on one GH200, report that limitation and seek an explicitly revised experiment rather than silently changing its mechanism or comparison.
