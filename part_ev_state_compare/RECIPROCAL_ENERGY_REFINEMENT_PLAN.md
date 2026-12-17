# Reciprocal, observation-anchored contextual refinement

Recorded 2026-12-16. **Implementation specification, not implemented software or production admission.** This document authorizes no execution. The only artifact produced for this request is this Markdown file. Existing campaigns, environments, data and other plans remain untouched; independent test data stays sealed.

## 1. Decision and scientific question

Freeze one candidate, `reciprocal_refinement_s101_v1`: the native particle embedding, **two early full State-EV particle blocks**, then **three independent energy-refinement macroblocks, each applied twice with shared parameters**, then the unchanged two native class-attention blocks and ten-logit readout. Particle width is 128 throughout. There are eight particle-update applications, but only the first two are ordinary ParT blocks. This is a deliberately changed backbone, not an all-eight State-EV addition.

The hypothesis is that a constituent should be revised both because of the constituents it consults and because of how other constituents consult it. A persistent embedding of that constituent's observations limits drift. Separating interactions and attraction toward learned feature directions compete inside each update; neither increased diversity nor lower internal energy is assumed to improve classification. CE trains the complete finite program.

The [research assessment](NEW_TRANSFORMER_DIRECTIONS_RESEARCH_20261216.md), [complete handoff](ARCHITECTURE_RESEARCH_HANDOFF.md) and [locked contract](LOCKED_JETCLASS_COMPARISON_CONTRACT.md) were read. Material refinements to the starting hypothesis are:

- Retain two early physical/contextual pair-value blocks rather than replace every interaction immediately. Six subsequent updates make reciprocity central while protecting an initial route for successful pair content. Later EV/State capability is nevertheless lost.
- Use three feature bases with two steps each, rather than one long recurrence. Each macroblock has its own potential, projections and positive step/anchor scalars. No iteration-conditioned network or equilibrium solver is introduced.
- Differentiate the declared RMS normalizations, use a fixed null alternative and exclude self interactions in the separating potential. This gives a defined singleton and avoids interpreting a self-dominated score as constituent separation.
- Use a smooth, centered modern-Hopfield direction potential for attraction. Centering removes the random dictionary-mean force at zero; it is not a new loss. This replaces a literal transplant of Hyper-SET's practical ReLU/GELU feedforward update and makes the scalar/force relationship unambiguous.
- Use deterministic refinement without internal dropout. Retained native blocks keep their actual dropout. The real-arithmetic force is an exact energy gradient; the trained classifier is a fixed finite, mixed-precision architecture, without a descent guarantee.

Engineering confidence is **moderate**; confidence in beating full LW State-EV is **uncertain**. Fewer parameters do not establish cheaper training or better accuracy. No expected numerical gain is asserted.

## 2. Evidence and prior-art boundaries

The handoff's historical small-data gains support investigating richer interaction mechanisms, not a predicted full-scale win. The subsequent [metadata results assessment](RECENT_EXPERIMENT_RESULTS_20261216.md) records modest/mixed completed differences and class tradeoffs. Its full-5M historical reference accuracy is 86.27508%, whereas 86.31508% is its selection maximum; these are different measurements. Stored completion consistency is not a fresh authentication of tensor payloads. Historical two-A100/SyncBN results are not a matched single-GH200 control. Missing reference Hqql@99% and Tbl@99.5% rejection must remain missing. Unfinished curves, failed evaluations and engineering/admission failures retain distinct scientific statuses. None settles this mechanism.

[Energy Transformer, §2 and appendices](https://arxiv.org/html/2302.07253) derives recurrent attention with receiver and sender terms, learned memories and a normalization/Lagrangian formulation. Its negative attention log-sum-exp is attractive. Our positive pair potential is separating. The [author JAX implementation](https://github.com/bhoov/energy-transformer-jax/blob/main/architecture.py) defines scalar attention and squared-ReLU memory energies; the repository distinguishes its cleaned Equinox version from the original Flax implementation. Its normalization geometry cannot be replaced by an ordinary Euclidean gradient claim without deriving that change.

[Hyper-SET, §§4.1–4.3 and Appendix C](https://arxiv.org/html/2502.11646) supplies close prior art for normalized separating attention, attraction to semantic bases and recurrent stages. Its [author attention implementation](https://github.com/huyunzhe/hyper-set/blob/main/layers/components/attention.py) uses a tied projection, three separate affine RMSNorm modules and row-plus-column softmax. That practical map is not automatically the Euclidean derivative of one potential composed with all those normalizations. The [author layer](https://github.com/huyunzhe/hyper-set/blob/main/layers/hyperset.py) also uses GELU in its update while its diagnostic energy uses a ReLU expression. These observations motivate an independent derivation here, not a claim that the published framework lacks a valid interpretation.

Attractive log-sum-exp pattern retrieval is established [modern Hopfield prior art](https://arxiv.org/abs/2008.02217). Reciprocity, tied analysis/return maps, energy interpretations and recurrence are therefore **not inventions here**. A defensible contribution would be evidence that observation-anchored, physically conditioned reciprocal refinement improves a strong jet classifier under the locked recipe, supported by a reciprocal control. Published image/graph results, different schedules and auxiliary objectives establish no JetClass win under this recipe. Author sources were inspected on 2026-12-16; later implementation must record their precise revisions/bytes for attribution, not silently import changing `main` code into production.

This is not persistent workspace: no global latent slots read/write particle states. It is not selective depth routing: no bank selects earlier block changes. It is not competitive sparse coding: different constituents interact through a shared potential; no reconstruction residual or code threshold is optimized. It imposes no Sinkhorn marginals, sender budget, template correspondence, class-conditioned allocation or grammar/ancestry. Ordinary recurrent attention may backpropagate through senders, but that does not put the sender force into its **forward** update. The scalar derivation and the one-sided control distinguish that question from recurrence alone.

## 3. Locked experiment and repository basis

One fresh seed **101**, one Tigris GH200, global/local batch **512**, **1,000,000 attempted updates**, exactly **50 checks** after each 20,000 attempts. Each check consumes the next 2,500 validation batches, 1,280,000 events, from the native continuous validation stream. Production has 125,000 such batches in total. AMP skips count toward attempts and LR position; never compensate with extra attempts.

Keep official 100M train/5M validation membership, native `JetClass_full.yaml` bytes, transformations, clipping, order/retention, wrap padding, mask and maximum 128 constituents. Inputs remain points `[B,2,128]`, features `[B,17,128]`, four-vectors `[B,4,128]`, mask `[B,1,128]`. No observer branches, unsaturated features, truth, new augmentations or extra supervision. Native points retain their wrapper/interface role; no new unapproved information is fed to the model.

Use the exact reference Ranger: Weaver RAdam betas (.95,.999), epsilon 1e-5, weight decay zero, native early arithmetic/`degenerated_to_sgd=True`; Lookahead k=6 **successful** calls, alpha .5. LR is 1e-3 with 15 reference drops at attempted indices 700000 through 980000, ending 1e-5. No warmup, clipping, parameter-group multipliers, alternative optimizer or balancing loss. CE on ten logits is the only parameter-training loss. Energies are forward definitions, never added to CE or separately optimized.

Keep FP16 autocast/FP32 masters/native GradScaler (initial 65536, growth 2, backoff .5, interval 2000); FP32 validation/inference; TF32 off, cuDNN benchmarking off, native reduced-precision FP16 GEMM reduction policy recorded. Preserve single-GPU native BN, SequenceTrimmer, two workers, fetch_step .01 and private stream initialization. No more refinement at inference, adaptation across jets, ensembles or test-time augmentation.

Inspected checkout HEAD: `cf2f3f8d0d3f4c9b789215228d3a6bca9f172af6`. No applicable ancestor `AGENTS.md` was found. Native attention/normalization, full State-EV, layerwise pair packing, workspace/depth routing and complete Ranger state were inspected. Primary integration anchors:

| Source | SHA256 of inspected bytes |
| --- | --- |
| `part_ev_state_compare/model.py` | `DDAB6997BDFC080714FAD20357856C8595B3FFF3B9239FE0F21870E8450A63BE` |
| `part_ev_state_speed/model.py` | `17CFBC77C029F863F03F1C901DA6130FBBDACA9B315AB21D62525FC948AF39EB` |
| `part_ev_message_study/model.py` | `9576DCC1FA91232C94658E8E7CD36FB6B114A9EC557DE8BBA1C09F372B16F4F8` |
| `part_layerwise_screen/model.py` | `DF062B4998ED7584CEB14FAA0EF3769B2F90B24E81B2D523871700E505F0E43C` |
| installed Weaver `nn/model/ParticleTransformer.py` | `246BE11C969FABF87A94FA2F68522DA82A7F002069B370F4E4D7E3030FAB1CE2` |
| `part_ev_fullscale/optimizer.py` | `0B47CD7D4798EA1879CCF69C551C80EA630290AD0500B03C346EC70E11443DCD` |
| `part_ev_fullscale/protocol.py` | `84E2FE6D068575725B586C30ECB8D67F2A9F1C18036AAE72C0DB8C944832DAA4` |
| `part_ev_fullscale/data.py` | `670DEF204AA2E4B4F632B679121B18BFA918B053AD943048BDE5571C734307FD` |

These are audit anchors, not permission to omit transitive/dynamic imports from a future frozen closure. Existing [scalar/vector](COUPLED_SCALAR_VECTOR_BACKBONE_PLAN.md), [field](PARTICLE_FIELD_NEURAL_OPERATOR_PLAN.md), [graph-template](RELATIONAL_GRAPH_TEMPLATE_MATCHING_PLAN.md), [forest](LATENT_FOREST_CONNECTIVITY_PLAN.md), [axial](PARTICLE_MEASUREMENT_AXIAL_TRANSFORMER_PLAN.md), [sparse-code](COMPETITIVE_SPARSE_CODE_UPDATES_PLAN.md) and [mixed orthogonal](MIXED_ORTHOGONAL_INTERACTION_ATTENTION_PLAN.md) directions remain separate experiments.

## 4. Exact architecture and native boundary

Let `valid[B,N]` be the mask **after native trimming**; require at least one valid constituent per jet. Write new tensors batch-first. Native modules remain sequence-first at their actual boundaries.

1. Native embedding produces `e[N,B,128]`. Set `A=mask(e.transpose(0,1)).float()`; this original observation embedding is persistent, graph-connected and recomputed afresh for each jet batch. It is not the contextual output of a later block, a raw four-vector or a Lorentz invariant. Native processed PID/charge/impact-parameter/error/kinematic channels all remain available.
2. Apply native full LW State-EV particle blocks 0 and 1. Their final masked output, promoted to FP32, is `X0[B,N,128]`. A separate masked embedding tensor must prevent native in-place residual operations from changing `A`; test storage aliasing and the actual anchor values.
3. For macroblocks k=0,1,2, apply `X <- X - eta_k * G_k(X;A,B_k)` **twice**, masking invalid states to zero after each step. The second step recomputes every state-dependent projection, normalization, score and force. No reuse of stale attention or detached first-step states. Parameters and input-derived `B_k` are shared only within the two steps; successive macroblocks have independent parameters.
4. Feed the final particle sequence through the exact two native class blocks, native final norm and ten-logit head. There is one classification output, no energy readout, second classifier, class-specific iteration count or refinement of the class token.

The pair encoder retains the native symmetric four-feature geometry: log kt, log z, log rapidity–wrapped-phi distance and log mass-squared with native floors/packing/self handling. Its **one shared 4→64→64→64 prefix** feeds **five independent 64→8 Conv/BN/GELU heads**: two for retained particle blocks, three for macroblocks. Copy head initialization/buffers from the freshly initialized native head as the layerwise builder does; no donor checkpoint. The geometry and all five heads run **once** per full forward, before checkpointed refinement. Native raw geometry remains no-grad; learned prefix/head parameters receive CE gradients through both refinement steps and both early State-EV paths. Biases are input-derived, independent of X, and held fixed during differentiation with respect to X. They are refreshed next forward, not next internal step.

Do not claim unchanged all-eight layerwise bias/value capacity. Six ordinary Q/K/V/output/FFN blocks, six EV projections, six rank-32 State paths and three bias heads are removed. The new scores use physical pair conditioning, but their returned values are tied projected states, **not** learned 64-channel physical edge values or rank-32 contextual edge messages. This loss could outweigh reciprocity. Retaining two early blocks is a scientific choice to test, not an equivalence claim.

Retained native code preserves post-dropout attention weights for EV/State, actual ordinary output plus its separate bias-free O application to extra values, query chunks64, shared graph-connected normalized pair cache and native scaled-head layout. Preserve its pre/post norms, affine scales, FFNs512, .1 dropouts and in-place residual destination dtypes. In particular, do not replace the native `tbhd,h->tbdh` head scaling with a tidier layout or promote its FP16 softmax by accident. Class attention uses its native unnormalized class query and normalized concatenated keys/values. New refinement has no LayerNorm on the stored residual state, arbitrary output projection, learned residual gate or internal dropout.

There are **10 native BN modules**: one input embedding BN, four prefix/input pair BNs and five bias-head BNs. Preserve native packing/BN populations, including padded packed entries. Masking new reductions must not silently change this population. Neither BN nor trimmer/cache mutation is checkpointed.

## 5. Scalar potential, reciprocal force and finite update

All following equations describe one jet, one macroblock and real arithmetic. Sum only over valid constituents. Scalars do not include a batch/token-count average: the scalar oracle sums independent jet energies, avoiding an accidental force rescaling. CE retains its ordinary batch reduction.

Use `d=128`, `H=8`, `p=16`, `M=512`, epsilon `1e-5`. For any last-axis length q define smooth nonaffine RMS normalization and its symmetric Jacobian action:

\[
R_q(z)=z/s_z,\quad s_z=\sqrt{q^{-1}\sum_a z_a^2+\epsilon},\qquad
J_q(z)v=\frac{v-R_q(z)\,q^{-1}\sum_aR_q(z)_av_a}{s_z}.
\]

The epsilon term is retained in this derivative, including radial derivatives. Do not replace the bracket by a unit-sphere tangent projector with epsilon discarded. There is no learned RMS affine scale/bias in the new operator.

Each macroblock owns P `[8,16,128]` and raw T `[512,128]`, both without biases, plus two scalar raw parameters. Let

\[
z_{hi}=P_hX_i,\quad u_{hi}=R_{16}(z_{hi}),\quad
y_i=R_{128}(X_i),\quad D_m=R_{128}(T_m),\quad \mu=M^{-1}\sum_mD_m.
\]

The pair logits, with beta=1/4, are

\[
s_{hij}=\beta u_{hi}^{\mathsf T}u_{hj}+B_{hij},\quad j\ne i,
\qquad L_{hi}=\log\left(1+\sum_{j\ne i}\exp s_{hij}\right),\quad
a_{hij}=\exp(s_{hij}-L_{hi}).
\]

Invalid endpoints and the diagonal have **exactly zero** a. The extra 1 is a fixed null alternative of logit zero, not an observed particle or learned slot. Implement stable log-sum-exp with that alternative; never compute `exp(large)` then log. A singleton has L=0 and pair force zero. Native physical diagonal values still serve early native blocks but do not enter this new potential. Do not detach denominators or symmetrize/re-normalize the resulting a. Symmetric logits generally produce a nonsymmetric row-normalized a; row sums are at most one and transpose row sums are not sender budgets.

Attraction uses beta_d=`1/sqrt(128)`:

\[
r_{im}=\beta_d D_m^{\mathsf T}y_i,\quad \pi_{im}=\operatorname{softmax}_m(r_i),\qquad
E_{\rm dir}=-\beta_d^{-1}\sum_i\left[\log\left(M^{-1}\sum_m e^{r_{im}}\right)-\beta_d\mu^{\mathsf T}y_i\right].
\]

The linear mean subtraction is equivalent to centering the effective directions in the potential. Its derivative is essential. At zero y the weights are uniform and the direction force is zero. It does not mean all learned patterns are zero-centered individually or orthogonal. Compute `pi - 1/M` explicitly for the force. This is smooth dense pattern competition, not sparse coding, class hypotheses or an associative memory carried across jets.

Freeze the full energy:

\[
E_k(X;A,B)=\frac1{2\beta}\sum_{h,i}L_{hi}
+E_{\rm dir}+\frac{\kappa_k}{2}\sum_i\|X_i-A_i\|_2^2.
\]

The exact force components are

\[
v_{hi}=\tfrac12\sum_j(a_{hij}+a_{hji})u_{hj},\quad
G^{\rm sep}_i=\sum_h P_h^{\mathsf T}J_{16}(z_{hi})v_{hi},
\]

\[
G^{\rm dir}_i=-J_{128}(X_i)\sum_m(\pi_{im}-1/M)D_m,
\qquad G_i=G^{\rm sep}_i+G^{\rm dir}_i+\kappa_k(X_i-A_i).
\]

Derivation: differentiating each row's positive log-sum-exp gives the receiver term `.5*a@u`; appearing in other rows gives `.5*a.transpose@u`. Beta cancels its energy prefactor. Both terms then pass through the **same** head RMS Jacobian and tied P transpose. The attraction derivative gives `-sum((pi-uniform)*D)`, then passes through the state RMS Jacobian. B has no X derivative because it depends only on input geometry; its parameter derivatives remain in the outer CE graph. An untied value/output map, distinct query/key RMS affines, stale state-dependent bias, independent probability dropout or omission of either RMS Jacobian would invalidate this scalar derivative.

All forces are evaluated from the same pre-step X, followed by one combined update; this is not a sequential separation/attraction split. Before any new projection or reduction, use `masked_fill` to zero invalid X/A entries and exclude invalid bias endpoints. Multiplication by zero is insufficient for poisoned NaN padding. Require finite parameters and valid input entries; masked invalid entries supply no evidence or gradient.

Set

\[
\eta_k=.5\,\operatorname{sigmoid}(t_k),\qquad
\kappa_k=.05+.95\,\operatorname{sigmoid}(q_k),\qquad
X^{r+1}=\operatorname{mask}(X^r-\eta_kG_k(X^r)),\ r=0,1.
\]

Initialize eta=.25 (`t=0`) and kappa=.25 (`q=log(4/15)`). Both scalars are shared across the two steps, independent between macros and learned only by CE. The isolated anchor update has contraction factor .9375 initially; this motivates a nonzero but modest pull and proves nothing about the coupled update's stability. Pair and direction coefficients are fixed at one; no time schedule or per-token/channel step network. The 1/2 pair factor avoids double counting the two endpoint derivatives; do not divide additionally by H or multiplicity.

The positive pair term tends to separate strong similarities under descent; the negative direction term tends to align states with preferred learned directions. Neither gives equal-and-opposite physical forces. For fixed finite parameters/input, RMS bounds directions, the attraction is bounded below, and positive anchoring makes this scalar coercive in X. This does **not** prove uniqueness, convergence, class separation or recovery of a shower. Continuous Euclidean flow `dX/dt=-G` decreases this particular energy by `-||G||²`. Two learned Euler steps have no certified global step bound; energies change between macros, and retained native blocks follow other computations. Mixed-precision arithmetic further approximates the force. Call the complete model **energy-inspired finite refinement**, with an exact real-arithmetic force specification, not a physical energy model, likelihood, equilibrium solver or guaranteed descending classifier. Rising finite-step energy is recorded; it is not corrected with line search, more steps or an extra loss.

## 6. Initialization, derivatives, precision and health

Construct the fresh full LW model with seed101 first, retain embedding/blocks0–1/readout/prefix and the first five copied bias heads, and remove all unused modules/hooks. Native retained parameter/buffer bytes must match the fresh reference, independent of new initialization. Build new parameters using isolated CPU generators, leaving global native RNG unchanged: `int.from_bytes(SHA256('reciprocal-refinement-v1:101:<k>:<name>')[:8],'little') mod 2**63`. For P use `nn.init.orthogonal_` on its flattened `[128,128]` matrix, then view into heads; for T use iid normal(0,1). Record actual framework/init bytes. No donor weights, zero output gate, identity-only admission or parameters registered twice. T is normalized on every call with gradients; no cached detached effective dictionary. Raw projection/direction norms can still become ill-conditioned.

Production uses analytic force expressions only after equivalence is demonstrated. Differentiate through both steps, a, pi, denominators, RMS Jacobians, tied return weights, normalized T, eta/kappa, anchor and all three macros. The anchor is held constant **with respect to the internal X derivative**, but is not detached from CE or the embedding parameters. The same applies to input-derived B. Detaching either suppresses legitimate outer gradients. No `no_grad` state update or stop-gradient normalization is permitted.

The scalar-autograd oracle uses `grad(E,X,create_graph=True)` and differentiates its two-step result again for outer parameter/input gradients. This is a mixed/second derivative of E, not merely the ordinary derivative of an attention output. The analytic differentiable program evaluates those derivatives without invoking nested autograd in production; it still incurs the Jacobian/Hessian-vector work mathematically. No implicit backward, truncated gradient or straight-through substitute is authorized.

| Scope | Frozen precision |
| --- | --- |
| Retained native embedding/pairs/attention/State/class modules | Actual native AMP paths unchanged, including ordinary FP16 attention softmax and native FP32 State normalization |
| New learned P projection, tied P return, direction analysis and tied direction return GEMMs | FP16 autocast in training; convert each result to FP32 for subsequent force arithmetic; FP32 in evaluation |
| RMS statistics/Jacobian products, normalized direction construction/mean, pair dot products, reciprocal a reductions, scores/null LSE/softmax, pi centering, anchor, step and residual accumulation | Autocast disabled, FP32; retain FP64 for independent mathematical tests |
| Stored new X/A and force accumulation | FP32; learned masters remain FP32 |
| CE and final validation/inference | FP32, no alternative evaluation precision |

Pair dot products and `a@u`, `a.T@u` are sensitive new reductions, **not** the retained native MHA path; their FP32 policy is explicit. Do not form a dense `a+a.T` copy. Learned contractions above remain AMP rather than declaring the whole candidate FP32. RMS VJP is applied before the tied P return and after the direction return, as derived; changing order changes the operator. Promotion after a GEMM cannot recover its rounded operands/output. Accordingly FP32/FP64 establish scalar equivalence; AMP must separately pass bounded force/full-program comparisons, including a scalar-autograd AMP oracle. Do not claim exact equality to the gradient of a rounded floating-point energy. Failure is failed admission, not permission to switch BF16/TF32/FP32 learned GEMMs or loosen limits.

Checkpoint **each two-step pure macroblock**, non-reentrant, `preserve_rng_state=False` because it contains no random operation. Pass X,A,B,mask explicitly; retain their gradients. Keep existing pure State query-chunk checkpoints separately. Never checkpoint BN, pair binding/cache, trimmer or native dropout blocks. No mutation, cached live graphs or health-counter increments inside recomputation. Evaluation disables checkpointing.

Publish detached health once per macro call using a logical forward/attempt identity, never again during backward replay. Record both internal steps: finite flags; RMS denominator minima; raw/effective P/T norms; null mass, a row/column mass and entropy; pi entropy; receiver/sender/separating/direction/anchor norms; update/state and anchor-distance ratios; energy before/after; all named gradient health; scaler/actual skips. Qualification includes operator dtypes and actual backward/recompute coverage. Routine production reductions use a bounded cadence at checkpoints, with lightweight finite/skip guards each attempt. No full dense tensor archive each step.

For raw health witnesses retain both first jets' complete valid-state sequences, A and all three physical bias tensors, step outputs and the **pre-forward raw P/T/t/q snapshots** for all three macros, capped at8 MiB. Bind the current forward's parameter/source identity; a post-optimizer restart or initial-weight hash alone cannot reconstruct an earlier force. This is enough to reconstruct sender contributions from **all** constituent rows, unlike saving only eight receiver rows. Sample reporting may use the first eight valid constituents. Saved health is exact on serialization; later paired continuous observations use the trajectory bounds in section10 and independent recomputation from their own witnesses. Finite flags, logical IDs/counts/masks and scope coverage remain exact. Avoid thresholded activity counters that could be excused without raw crossing evidence.

## 7. Information preservation, risks and controls

No soft-particle pruning, pT weighting, top-k routing or new multiplicity normalization is added. A constituent retains its own observation anchor and a 128-channel residual; only force subspaces are normalized. Existing PID, charge, displacement/errors and processed kinematic scale remain available. Physical four-vectors remain in pair conditioning. Masks preserve actual retained multiplicity; null mass and native pair/class computations may encode count, but guaranteed recoverability of count/scale is **not** claimed. Clipped information cannot be recovered. Duplicate/soft-track probes must distinguish preserving supplied evidence from fabricating identities.

Main failure modes are excessive repulsion of legitimately similar prongs/tracks; alignment of minority leptonic/displaced evidence with majority directions; anchor domination making refinement inert; under-anchored drift; near-zero normalization denominators; saturated learned scalars; projection/direction collapse; poor expressivity from tied returns; loss of late State-EV content; and costly FP32 reductions. Identical full observations should remain indistinguishable in deterministic inference. RMS derivatives suppress some radial force, so low energy/effective-rank changes alone do not demonstrate useful contextual reasoning. Monitor class-wise outcomes without changing training, checkpoints or iteration counts in response.

**Decisive control: reciprocal versus one-sided.** Replace only `v=.5*(a@u+a.T@u)` by `v_one=a@u`. Keep the same anchor, attraction, P/T, masks, null/self policy, two steps, three stages, eta/kappa, readout and initialization. Differentiate through the complete one-sided map; ordinary backprop through its keys is still present. It is not called the same energy gradient.

To avoid a simple initial force-magnitude explanation, freeze one positive scalar c per macroblock before any ROOT/validation probe. Evaluate both separating forces at the **same six primary initial-state snapshots** from the fixed synthetic learning fixture in section8, FP64, dropout disabled/native BN frozen. For each macro pool its two steps' valid elements and set `c=sqrt(sum(G_rec²)/sum(G_one²))`; both sums must exceed1e-8. Multiply only the control separating force by this constant throughout its training; no per-batch renormalization, fitting on JetClass or subsequent recalibration. Report c, raw/matched norms, force cosine, receiver/sender norms and Jacobian spectra on small fixtures. Also show the unscaled one-sided disposable comparison. This separates initial scale, directional change and the common normalization chain; a norm match cannot make trajectories or compute identical.

Separate controls are (a) kappa=0 with otherwise identical finite updates, testing anchoring, and (b) two independent parameter copies initialized identically within each macro, testing sharing rather than reciprocity. A one-step variant tests update count but changes compute; an ordinary recurrent-attention comparator also changes its map. None substitutes for the reciprocal control. Capacity-/runtime-matched reference designs require separately frozen specifications. **All additional full trainings/seeds require explicit authorization; initial automatic dispatch contains only this candidate.** Disposable correctness/timing controls are not full scientific comparisons.

## 8. Independent mathematical and learning verification

Implement three independent routes later: production analytic force; a literal scalar potential with automatic differentiation and no imported force helper; and tiny loop-based FP64 scalar/directional finite differences. The oracle must independently construct masking, RMS and null normalization, not call production softmax/VJP wrappers. Compare values, X forces, A/B derivatives, P/T/scalar derivatives and outer derivatives through the two-step composition. Include all three macroblocks on small tensors. A one-step force match alone does not validate CE gradients through forces.

Freeze CPU FP64 cases at B=2: `(d,H,p,M)=(4,1,2,5)` for each N=1,2,3,7, and `(128,8,16,512)` for each N=1,3,7; run every tuple with private seeds101,1770,4291. Toy cases use the same equations with beta=`1/sqrt(p)`, beta_d=`1/sqrt(d)` and the corresponding RMS dimensions; they do not alter production dimensions. Dense Gaussian states/anchors/projections/directions/biases use one generator in tensor order X,A,P,T,B. For each tuple run both `B=(B_raw+B_raw.transpose(-1,-2))/2` and the original asymmetric B to test the general derivative. Explicit projected rows `[1,0],[.7,.2],[-.3,.8]` with unequal row normalizers isolate the sender term separately. Treat projected receiver and sender arrays as separate leaves: row-energy derivatives must equal `.5*a@u` and `.5*a.transpose(-1,-2)@u` before tying. All transposes in batched attention apply only to the last two axes. Recombine through the actual RMS/P chain and show omitting the sender term fails the oracle. Verify directional derivatives when changing a constituent that contributes primarily through other rows.

| Gate | Required independent evidence |
| --- | --- |
| Values/forces | FP64 `rtol=1e-8,atol=1e-10` values and `1e-7,1e-9` forces; FP32 `2e-5,2e-6` values and `2e-4,2e-5` forces, componentwise |
| Outer gradients | Analytic versus scalar-autograd, FP64 `1e-7,1e-9`, FP32 `2e-4,2e-5`, over all meaningful named parameters and inputs; explicitly include T normalization/centering, anchor/B and second-step attention dependence |
| Finite difference | Gradcheck epsilon1e-6, rtol1e-3/atol1e-5; independent directions at1e-4,1e-5,1e-6; verify convergence rather than accepting one lucky epsilon |
| Sets/masks | New core: poisoned invalid states/biases, nonprefix holes, exact zero invalid outputs/forces/gradients; independent per-jet permutations, duplicates, singleton, mixed counts and no cross-jet coupling |
| Normalization/extremes | Zero and tiny states/T/P, identical/opposite/correlated states, very unequal similarities/biases, finite magnitudes through1e3; epsilon retained, null correct, no NaN from masked -infinity arithmetic; nonfinite input/parameters rejected |
| Finite dynamics | Both force signs, persistent A unchanged, exact two-step schedule at train/eval, no stale a/pi; demonstrate both descending and possible rising finite-step energies without altering steps |
| Recompute | Eager versus checkpoint values/gradients, exact RNG/modes/BN counts; one health publication per forward; backward remains active through A/B and each step |
| Native boundary | Retained-weight bytes, native padding/packing/BN/dropout/head layout/class-query semantics; 147 trainable tensors,10 BN modules, no unused blocks or aliases |

Full-model permutation/padding tests use evaluation/frozen BN with trimming disabled or native-valid prefix cases. Native training BN population and stochastic trimmer are not arbitrary-padding invariant; never promise this because the pure new core is invariant. Test the trimmer's initial counter behavior, stochastic training permutation/quantile retention and evaluation cropping rather than replacing them. Wrap copies are never promoted to real constituents for capacity testing.

For reproducible full-model AMP and learning fixtures, freeze this **public synthetic generator**, not real JetClass optimization data. CPU FP64 private generator seed S makes one normal tensor eps `[B,N,4]`; y=b mod10, valid prefix n_b, u=(j+1)/(n_b+1). Set pt=20+2y+u+.01eps0, eta=.15sin(pi*u+y/10)+.001eps1, phi=.15cos(2pi*u-y/10)+.001eps2; px=pt*cos(phi), py=pt*sin(phi), pz=pt*sinh(eta), E=sqrt(pt²+pz²+1). Native vector order is px,py,pz,E; points are eta,phi. For valid particles set features0–4 to `.7*(log(pt)-1.7)`, `.7*(log(E)-2)`, `.7*(log(pt/jet_pt)+4.7)`, `.7*(log(E/sumE)+4.7)`, `4*(hypot(eta,phi)-.2)`, clipped to[-5,5]; jet_pt=hypot(sum px,sum py), with all jet sums over valid constituents. Let type=`(y+j)%5`, with 0 charged hadron,1 neutral hadron,2 photon,3 electron,4 muon. **Feature5 is charge**, zero for types1/2 and otherwise `(-1)^(y+j)`; **features6–10** are one-hot type in that exact native order. Features11–14 are `tanh(.3*(y-4.5)+.02sin(j+1)+.005eps3)`, `.1+.01*(j%3)`, `tanh(.15*(y-4.5)+.03cos(j+1))`, `.2+.02*(j%2)`;15–16 are eta,phi. Wrap invalid particle tensors from the valid prefix, with mask zero; cast final tensors to FP32. This specifies already processed fixture inputs, not an alternative preprocessing of real events.

AMP force/forward bank: B=2, N=1,2,3,7,17,65,97,128, counts `[N,max(1,N-1)]`, S=2409,4291. Compare FP32 and actual FP16 paths using the same state/weights: each force tensor and ten-logit vector L2 error <=`.002+.002*norm(reference)`; CE atol/rtol .002. Also compare analytic/scalar-autograd AMP forces and outer gradients within `.001+.01*norm(reference)` per named tensor. Record small-denominator cases separately, including zero and state scales1e-3,1e-2,1,1e3; no silent exemption for a failed case. Mathematical large-domain tests may expose instability; finite output alone is insufficient if equivalence fails.

Full-gradient bank uses B=2 and `(N,S)=(3,618),(7,1770),(128,4291)`, objective `sum(logits*arange(1,11)/10)`, dropout off/frozen BN, no scaler. Compare raw all-named gradients, including inputs and tied routes: FP32/FP64 componentwise atol2e-4/rtol2e-5 and AMP/FP32 tensor L2 bound above. Nonzero State diagnostic clones initialize the two retained zero-output State branches normal(std .02) with isolated seed S+9000+block; production initialization stays zero. Require each meaningful new macro/step, force component, physical bias, early State route, anchor and readout to carry finite nonzero gradients on at least one nondegenerate bank case (FP64 norm>1e-12; FP32>1e-9). Do not require mathematically null directions, padded entries or singleton separating paths to be nonzero. Save complete named inventories, not a few selected gradient norms.

Learning fixture: B20,N9,n_b=7+b%3,S719101, two jets/class, actual training BN/dropout/Ranger/scaler/checkpoint graph,16 successful updates within64 attempts. Compare initial versus trained parameters in evaluation with **the same final BN buffers**; CE must fall by at least1%. This verifies learning under the locked optimizer, not JetClass performance. Then exercise continuation as section10 specifies. No LR rescue, extra fixture tuning, borrowed warmup or false pass from BN adaptation alone. All cases, units, tensor names and tolerances are prospective schema entries; missing cases fail.

## 9. Inventory, computation and one-GH200 feasibility

| Component | Trainable parameters |
| --- | ---: |
| Native embedding | 135,364 |
| Two retained State-EV blocks, excluding pair heads | 444,432 |
| Shared pair prefix + five bias heads | 9,032+5×536=11,712 |
| Two native class blocks, class token, final norm and classifier | 401,050 |
| One macro: P + T + eta/kappa raw scalars | 16,384+65,536+2=81,922 |
| Three macros | 245,766 |
| **Candidate total/trainable/deployed** | **1,238,324** |
| Full all-eight LW State-EV reference | 2,327,462 |

Expected **147 trainable tensors**, versus285 reference: remove six23-tensor particle blocks and three4-tensor heads, add three4-tensor macros. Tied transposes register no additional parameters. Actual named-shape/alias inventory must verify these algebraic counts before queue-readiness; do not retain discarded scaffold modules in the optimizer or deployment.

At B512,N128, one refinement application has two P contractions, two direction contractions, a score product and two reciprocal reductions: approximately **13.96 billion MACs**, before elementwise/reduction work. Six applications contribute83.75 billion MACs, approximately167.5 GFLOPs if a multiply-add counts as two. This excludes early State-EV, pair stem, embedding/class blocks and their backward. Sharing parameters saves parameter storage, not six applications. Macro checkpointing recomputes another six applications in backward; differentiating softmax and normalization forces adds substantial work. Do not quote a two-times-forward training estimate or the cost of a single attention call as total training cost.

| Maximum-length object | Algebraic memory, not measured peak |
| --- | ---: |
| One FP32 `[B,N,128]` state/anchor |32 MiB each |
| Three macro checkpoint inputs |96 MiB, plus shared32-MiB anchor and graph bookkeeping |
| One FP32 `[B,8,N,N]` score or a |256 MiB; multiple arrays/internal steps may coexist |
| One direction logits/probability `[B,N,512]` |64 MiB FP16 /128 MiB FP32 |
| Five native FP16 bias arrays |640 MiB total |
| Native dense64-channel stem / shared normalized stem |1 GiB FP16 /2 GiB FP32 |
| Retained State query64/rank32 tile |512 MiB FP32 before other intermediates |
| FP32 parameter storage / params+moments+slow+grad |4.72 /23.62 MiB before metadata/buffers |

Transpose views must not allocate another256-MiB matrix; two reductions compute sender/receiver terms. During checkpoint recomputation saved tensors, parameter gradients and early State graphs can overlap. FP32 small-head matmuls with TF32 disabled may have modest throughput even on GH200. Fewer parameters do not imply baseline-like latency or lower peak. No measured runtime, peak, numerical admission or GH200 feasibility claim exists yet. Actual maximum-capacity forward/backward/recompute/optimizer plus authentic-stream measurement decides admission; batch, N, steps, gradients and precision cannot shrink to obtain a pass.

## 10. Complete-state restart and transactional progress

Later implementation must use the complete [Ranger wrapper](../part_ev_fullscale/optimizer.py), not Weaver's incomplete historical Lookahead serialization. Every committed restart binds run/task/science/recipe/input/source/environment/precision/tolerances, initialization, measured allocation authority and:

- All raw parameters P/T/t/q and native parameters, fixed constructor constants, mutable10-BN buffers and counters, module modes, native trimmer enabled flag/Python counter, and bounded last-health/raw-witness references. Recompute effective D/eta/kappa; never restore a stale graph cache.
- Stable optimizer group/parameter order, every RAdam step/moment and all ten cache triples including unpopulated entries in each group's `buffer`, all Lookahead slow tensors/counter, full scaler state. Preserve actual `degenerated_to_sgd` behavior and native arithmetic.
- Python/NumPy/CPU/all CUDA RNG, both private loader generators, original continuous stream seeds/file/shard/worker membership and exact consumed train/validation cursors; distinguish asynchronous prefetch from consumption.
- Attempts/successes/skips, train/validation batches, pending/committed validation records, first-tie selection/checkpoint identities, current modes/phase and continuation ledger. No live gradients/graphs are restart payloads.

At committed training boundaries `attempts=successes+skips=train_batches`, Lookahead=successes mod6, and RAdam steps agree with actual successful calls. Each native BN count advances once per training forward attempt, including skips, not during validation, replay or backward recomputation. `validation_batches=2500*committed_checks`, with any pending check separately represented. Store last-applied LR=`learning_rate(max(attempts-1,0))`; set next LR=`learning_rate(attempts)` before the next attempt. Test resume/overflow around699999/700000,979999/980000 and the final attempt.

A genuine scaler skip preserves parameters, RAdam moments/cache and Lookahead state exactly; forward/input/BN/trimmer/RNG advance once and scaler backoff follows native behavior. A tagged disposable overflow is injected before `unscale_`, exercising native detection. Do not infer successful stepping solely from a scaler value. Capture BN after forward and require backward/recompute not to advance it.

Immediate serialization/restoration is **exact** for keys/types/shapes/dtypes/values, including RNG/private cursors/health. Subsequent floating trajectories compare parameters, moments, slow weights, BN floats and raw state/force witnesses componentwise under

\[
|a-b|\le\min(10^{-4},10^{-5}+10^{-4}|b|),
\]

and CE under `min(2e-4,1e-4+1e-5*abs(reference))`. Discrete counters, inputs/hashes, RNG/private generators, modes, actual skip/scaler sequence, LR/check/selection decisions and finite flags remain exact. Recompute each health observation from its own raw witnesses; no blanket exclusion of method health or loosening after failure. Fresh-seed repeatability and restored continuation are separate verdicts.

From the populated16-success fixture, compare another12 successes within64 attempts, split after three successes, tagged diagnostic validation after four, crossing Lookahead totals18/24. Compare uninterrupted, restored and restored-again paths; repeat with real overflow just after restoration. Exercise crash/selection transactions with small mocked deterministic streams, without calling these production checks.

The actual GH200 ROOT probe uses batch512/two workers/native trimming: three successful updates within64 attempts, a durable tagged diagnostic pending-validation state, one real FP32 validation batch, then three more successes within64 attempts. Restore/replay actual consumed counts **including skips**, repeat the same tail, then restore/repeat again. Compare complete states and next-input/private-generator fingerprints. A loader-only probe consumes three batches of each split, reconstructs after two and verifies the exact third. `probe` authority and diagnostic counters cannot satisfy production completion.

Fresh initialization order is seed101/model construction; train then validation epoch-zero native loaders/iterators; native `seed_everything(101)` for model-process RNG before initial commit. Split-derived private generators retain their native states. On resume reconstruct original epoch-zero streams and replay consumed batches **without model/optimizer work**, preserving seeds/workers/shards/fetch; verify next batch/private generator, then restore saved model-process RNG/modes/trimmer. No per-interval iterator reset, optimizer replay or budget reset. Measure growing replay prefixes and bound the largest prospective restart; never claim a million-batch replay was executed merely from short rate probes.

Validation transaction: full durable `validation_pending` pre-check generation -> next2500 continuous FP32 batches -> durable metric record and strictly improving selected weights -> atomic committed generation/pointer binding post-check cursor/RNG/modes/selection -> reclaim only owned unreferenced objects. A crash before pointer commit retries the pending check and discards its uncommitted selection/metric. Exact ties keep the earlier selected checkpoint. Resume pending validation before another train attempt, including at1M attempts.

Save full state initially, every1000 attempts, pre/post validation, controlled stops and final completion. Keep two committed generations plus a write temporary, referenced selections, deployment weights and one weights temporary. Fsync payloads and parent directories before pointer publication. Corrupt latest state fails closed; a reviewed previous-generation rollback records lost/recomputed tail. Unexpected failures halt automatic continuation for reconciliation. Recovery preserves optimizer/LR/exposure, never selected-weight fine-tuning.

## 11. Integration and implementation order

Use a new package `part_ev_reciprocal_refinement/`, script/sbatch names and owned `checkpoints/part_ev_reciprocal_refinement/<run_id>` outputs. Reuse audited functions by frozen import rather than patching shared modules, monkeypatching other campaigns or copying entire unrelated campaign trees.

| Proposed files | Responsibility |
| --- | --- |
| `config.py`, `protocol.py`, `precision.py` | Torch-free frozen science/task/resource/case schemas; exact recipe specialization and operator dtype policy |
| `energy.py`, `refinement.py`, `model.py` | Independent scalar definition; pure analytic two-step map; safe native transplantation/pair binding and retained readout |
| `oracle.py`, `fixtures.py`, `verification.py`, `controls.py` | Independent math/outer-gradient/sender tests, fixed fixtures, learning and separately gated controls |
| `health.py`, `observations.py` | Logical-forward provenance, bounded raw witnesses and independent health reconstruction, functional/module/backward dtype coverage |
| `runtime.py`, `engine.py`, `restart.py`, `retention.py` | Actual Ranger/scaler/attempt clock, continuous data and complete restart/transaction/storage semantics |
| `benchmark.py`, `evidence.py`, `continuation.py` | Measured GH200 proof bank and allocation planning; independent raw reconstruction by summary/dispatch |
| `submission.py`, `status.py`, `metrics.py` | Frozen source and durable scheduler intents, idempotent pipeline/status, S4/S5 gates and full-population metrics |

Implement in this order later: freeze scalar/force tests and exact inventory; implement independent scalar/autograd oracle; implement analytic core and outer derivatives; transplant native components and prove information/mask/precision/checkpoint boundaries; add learning/restart/transaction verification; implement frozen closure/submission/evidence rejection and completion/report gates; only then declare S1. S2 is a separate actual remote preflight. The actual queued preparation/GH200 benchmark then supplies S3 evidence. No implementation phase may declare production admission using only a local fixture or a mocked green summary.

## 12. Stage definitions and automatic pipeline

| Milestone | Required state | What missing evidence blocks |
| --- | --- | --- |
| **S1 benchmark queue-ready software** | Implemented candidate/pipeline; applicable local math, gradient, learning, restart, transaction, source-closure, submission and gate-rejection tests pass; remote-only gates encoded and explicitly pending | Declaring software ready to queue benchmark; a previous GH200 run is not required |
| **S2 remote submission preflight** | Actual interpreter/env/source/storage/account/partition/QoS and feasibility of initial job requests verified | Initial pipeline submission; not benchmark-derived production feasibility |
| **S3 production admission** | Actual queued preparation/GH200 benchmark pass correctness, numerical health, memory, restart and measured runtime; summary and prequeued dispatcher independently reconstruct raw evidence | Automatic production submission |
| **S4 training completion/evaluation eligibility** | Actual1M attempts,50 committed checks,125k validation batches, complete continuation ledger and selected checkpoint authenticated | Final evaluation |
| **S5 evaluation completion/reporting** | Complete required population and matching prediction chunks/checkpoint/source/global metrics authenticated | Publishing completed final results; incomplete status reports remain allowed |

The initially submitted dependency chain is **prepare -> benchmark (`afterok`) -> summary/admission (`afterany` benchmark) -> dispatch (`afterok` summary)**. Dispatch is part of the initial submission, with later reviewed authority `auto_production=true`, `allow_segmented=true`, at most8 planned continuations and a reviewed total resource ceiling for one candidate seed101. **After S3 it automatically submits exactly one fresh candidate production chain without a second manual command.** Missing or failed preparation/benchmark cannot permit production. Dependency-stalled jobs are reported, not blindly replaced. This plan itself grants no execution authority.

Summary verifies actual owned scheduler accounting and reconstructs raw proofs. Dispatch independently repeats those calculations, checking values/gradients/case coverage, restarted state, memory peaks and runtime/resource feasibility. Neither Slurm COMPLETED, a summary boolean, hashes alone nor signed-looking metadata is substantive admission. Bind exact owner/account/partition/QoS, allocated GPU model/count, host/CPU request, commands/executable/arguments, working/source/output/log paths, dependency IDs/status and canonical `%x/%j` logs or exact expansions. Hashes establish artifact identity, not protection against the owner rewriting every authority/proof.

After admission the tail is **fresh production training or its frozen serial continuation chain -> full-completion gate -> finite full-5M validation evaluation -> report**. Evaluation independently rechecks S4; reporting independently rechecks S5. Production constructs fresh seed101 with zero counters/cursors and empty optimizer, never benchmark weights/exposure.

Before every `sbatch`, durably publish an exact run/phase/request/dependency/source intent. Strictly parse acknowledgements. Timeout, malformed/empty reply or interrupted submission means **unknown**, not absent. A kernel lock excludes concurrent dispatch. Complete existing chains are idempotent. Reconcile unknowns using exact owned accounting/commands before retry; a partial chain permits only a verified missing tail after reviewed reconciliation, never a second training root. No automatic cancellation or unbounded retries. Test acknowledged training followed by failed completion/evaluation submission.

Freeze an allowlisted dependency-complete snapshot, including dynamic local imports and installed native-source identities. Verify imports with the live checkout absent; reject relevant dirty executable sources, symlinks/path escapes and live-checkout imports. Record actual Python/PyTorch/Weaver0.4.17/CUDA/cuDNN/NumPy/uproot/awkward/backend identities. New executable files must be reviewed/frozen before execution. CPU controllers hide CUDA; GPU workers preserve allocated `CUDA_VISIBLE_DEVICES`, sanitize/reject inherited rank/NCCL/allocator overrides, verify exactly one actual GH200 and set frozen threads/backend policy. Wrappers forward TERM/USR1, wait for real child exit and propagate it. `plan/status` remain read-only and distinguish planned/submitted/observed/committed/admitted/complete.

## 13. Measured admission, walltimes and storage

Target existing Tigris aarch64 Python `/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python`, repository `/home/ryreu/atlas/Fresh_check`, one GH200,12 CPUs,128 GiB host, two workers/four compute threads, subject to actual S2 verification. No environment installation or SPORC port. Initial requests: preparation120min/4CPU/16GiB; benchmark330min/GPU resources above; summary15min/4CPU/16GiB; dispatch30min/2CPU/8GiB. Later completion30min/2CPU/8GiB and report60min/4CPU/32GiB must fit too. Benchmark child limit18000s leaves at least900s safe shutdown. If required evidence cannot finish, admission fails; do not shorten evidence/science.

Later disposable candidate and untouched full-LW reference probes start independently and use matching authentic input fingerprints. Timing a reference is not a full reference training. Required evidence:

- 20 settling + **4200 measured complete attempts**, windows `[1000,1000,1000,1000,200]`, including fetch/transfer/CE/backward/checkpoint recomputation/scaler/Ranger/synchronization and ordinary bounded health overhead. Settling is not LR warmup. Preserve actual skips/successes/LR/scaler/Lookahead histories.
- Full-capacity B512,N128, all128 real valid synthetic constituents, fixed fixture seed128512101, labels b%10, one input batch, trimmer disabled **only here**:10 settling+40 measured complete attempts. Include small/mixed-count numerical cases separately. Authentic-stream timing remains mandatory.
- FP32 continuous validation on128000 authentic events; one authentic100k validation file in finite evaluation mode at batch256, batch512 inference capacity and synchronized batch-one latency. No independent test inventory/file.
- Three populated full-restart and selected-weight write/load measurements including copies/fsync/pointer/reclamation/authentication; cold process entry through imports/CUDA/loaders/first batch; replay rates across increasing prefixes with conservative largest-planned-replay projection; prediction writes/readbacks and full5M global metrics in an isolated CPU process.
- A paired10+40 fully audited/unaudited arm with matching weights/RNG/inputs: compare loss/all named gradients under frozen bounds, exact RNG/BN counters and coverage of the actual new functional contractions/force derivatives/recompute. Main4200 timing uses normal production instrumentation, not continuous full-tensor tracing.

Measure GPU **peak allocated and reserved** across full forward/backward/recompute/optimizer and inference, both below90% of actual total, allocated<=reserved. Process-tree/cgroup transient host peak including workers/metrics must be below90% of host request; no OOM/missing peak scope. Settled live allocation after graph/gradient release may grow at most64MiB over four observations. Post-step samples alone are not transient-peak evidence. Finite values/gradients are mandatory; AMP skips must stay below5% in admission timing and production checkpoint windows. No compensating attempts or rescue precision/scaler changes.

Preparation verifies train/validation metadata/hashes/entry counts and exact YAML, rejects adjacent generated auto-YAML overrides, and audits4096 train+4096 validation events for finite native inputs/geometry. It performs no production optimization or test access.

Let tau_a=max(slowest real-data complete-attempt window, maximum-length stress attempt **plus measured fetch**), tau_v=128k validation time, tau_r=worst full restart write, tau_w=worst selected weights write, tau_c=cold startup, A_a=a repeated admission audit, m=planned continuations. Conservative training projection:

\[
T=1.30[10^6\tau_a+(500+10m)\tau_v+(1120+10m)\tau_r
+(51+m)\tau_w+(m+1)(\tau_c+A_a)+\sum_jT_{\rm replay,j}].
\]

Counts cover periodic writes, pre/post checks, initial/final/segment commits and one interrupted-check retry per continuation. Validate maximum call counts by transaction simulation. Prefer one allocation; otherwise choose the smallest feasible k<=9, boundaries `ceil(i*1e6/k)`, retaining global periodic/check clocks. Each segment counts its actual check/floor differences, periodic boundaries, two pending-check retry writes when noninitial and six entry/stop/publication writes, bounded by the global allowance. Replay at start a costs at least measured `a*tau_replay_train+2500*floor(a/20000)*tau_replay_val`, adjusted upward for pending validation and observed worst rates.

Each request uses1.30 margin **plus** max(900s,worst safe commit/shutdown). Validate individual live account/partition/QoS limits and `sbatch --test-only`, and the sum of **requested** times against the reviewed total ceiling. No guessed480-hour clamp. If no authorized chain fits, fail admission without shrinking batch/steps/gradients/exposure. Serial successors may use `afterany` only to accept authenticated controlled exit75 with committed state, or no-op if already complete; unexpected/unknown failure blocks automatic continuation for reviewed recovery. Evaluation time includes slower finite/streaming per-event work,50 chunk writes/readbacks, weight load/cold entry/global metrics/audit, margin and reserve; any evaluation continuation is finite, file-bounded and frozen before dispatch. Timeout is never completion.

For P=1,238,324 reserve populated payload bounds `W=8P+2MiB`=11.45MiB per weights object, `R=24P+16MiB`=44.34MiB per restart, **including** bounded health, populated optimizer,10 BN buffers/RNG/streams. Measure actual populated serialization; empty optimizer estimates do not pass. Disk reservation:

`4W+3R+5,000,000*48+256MiB logs+64MiB reports+8GiB proofs+256MiB source+4GiB free reserve`, approximately **12.96GiB**. Ten FP32 logits plus one int64 label are48 bytes/event; use50 file-sized chunks and compact file/range manifests. Include chunk temporaries and metric workspace in measured headroom.

Within8GiB proofs, cap96 raw full-state packets at64MiB, three gradient packets at48MiB,16 forward/force packets at8MiB, one128MiB probe restart and256MiB other mathematics/transcripts: at most6.65GiB, leaving headroom. Share authenticated parameter/input objects instead of duplicating them. Map every required trajectory comparison to raw states; endpoint hashes cannot establish per-step bounds. If full payloads/proofs exceed bounds, prospectively revise/review storage and re-admit before production; do not drop evidence. Required admission proofs survive dispatch.

Only reclaim authenticated owned unreferenced objects. No ROOT copies, hidden-state cache, checkpoint-per-validation-batch, unrelated deletion or environment cleanup. Quota/write failure fails safely; it does not authorize touching another campaign.

## 14. Stage-specific acceptance and fault cases

Every row applies at its stated stage. Testing a gate's rejection logic precedes production; actually completing training/evaluation occurs later.

| Requirement | When checked / blocked action | Substantive evidence |
| --- | --- | --- |
| Science/data/source | S1 readiness; S2 initial identity; S3 production | Locked task/recipe/seed/YAML/closure, no extra training task/test access |
| Architecture | S1 and actual S3 -> readiness/production | Two native blocks,3×2 real reciprocal updates, persistent original A, exact force/precision,1,238,324 params/147 tensors/10 BN, no stale/detached routes |
| Mathematics/gradients | S1 applicable local and queued S3 -> readiness/production | Independent scalar/analytic/finite-difference forces and outer gradients, sender isolation, exact case/unit coverage and nonzero paths |
| Integration/learning/AMP | S1 applicable local, S3 GH200 -> readiness/production | Native arithmetic/BN/masks/dropout, actual Ranger CE improvement, bounded all-route numeric arrays, functional/recompute dtype audit and skip health |
| Restart/overflow/streams | S1 populated local, S3 actual GPU/ROOT -> readiness/production | Exact restoration versus bounded trajectories; all optimizer/BN/RNG/private streams/health; repeated tails, genuine skip, LR/Lookahead boundaries |
| Transactions/storage software | S1 and S3 reconstruction -> readiness/production | Crash-safe validation/selection/pointers/fsync/retention/quota and owned-path protection |
| Submission/dispatcher software | S1 and S3 -> readiness/production | Initial queued dispatch, independent evidence reconstruction, idempotent/partial/unknown/concurrent cases, exactly one root |
| Completion/report gate software | S1 and S3 -> readiness/production | Correct rejection of incomplete/forged1M/50-check histories, wrong selection and missing/duplicate/mixed prediction chunks |
| Actual remote preflight | S2 -> initial submission | Actual interpreter/env/source/storage/account/partition/QoS and feasible initial requests |
| Actual preparation/benchmark | S3 -> production | Correct owned allocations/accounting and raw math/gradient/numerical/restart witnesses; missing/failed benchmark blocks production |
| Actual measured capacity/runtime | S3 -> production | Full512×128 backward/recompute, transient GPU/host peaks, real timing/replay/I/O/metric work and feasible bounded allocation authority |
| Actual full training | S4 after production -> evaluation | Canonical1M attempts/50 committed checks/125k validation batches, complete continuation state, selected identity/first-tie rule |
| Actual full evaluation | S5 after evaluation -> completed reporting | Complete balanced5M population, matching checkpoint/source/file ranges/chunks, global metrics |

Inject crashes before/after payload/parent fsync and restart/validation/selection pointers, mid-check, at1M before final check/commit and during prediction publication. Corrupt latest/selected parameters, raw P/T/scalars, BN, cache/slow/scaler/RNG/modes/private cursors; alter LR, ignore overflow, detach anchors, omit transpose/Jacobian/mean derivative, reuse stale attention or duplicate recompute health. Include disk-full/permission/symlink/foreign-file cases.

Forge limits/case lists/units/arrays, accounting/resources/peak scopes and green summaries; re-seal outer hashes. Independent reconstruction must still reject wrong mathematics, missing routes and scope. Test actual changed scheduler limits, foreign/wrong GPU resources, omitted initial dispatch, lock races and ambiguous acknowledgements at every boundary, including a submitted training root with missing tail. No fail-open behavior from Slurm COMPLETED.

## 15. Evaluation, interpretation and completion of implementation

S4 authenticates terminal restart plus ordered attempt/check/continuation ledger and selected checkpoint before evaluation. A successful short allocation, probe,50 fabricated rows or training exit at1M with pending validation cannot pass. Routine evaluation is FP32 on the balanced full **5M validation** population, using the maximum training-time validation-accuracy checkpoint, **first exact tie**, for every metric. It overlaps selection data and is not independent-test evidence.

S5 binds all50 file/range chunks to matching selected weights/source and population, exact label/class counts, no duplicate/gap, and authenticated logits before global metrics. No averaging shard ROCs. Report accuracy, confusion, explicit macro OVR/OVO AUC, and all nine signal/QCD operating points. Scores are logit_signal-logit_QCD; use the reference finite-sample threshold with `ceil(efficiency*n_signal)` and inclusive ties, passing counts/achieved efficiency and counting/threshold uncertainty. Hbb/Hcc/Hgg/H4q/Zqq/Wqq/Tbqq use50%; Hqql99%; Tbl99.5%. Zero accepted QCD is finite-sample censoring, not precise infinite rejection. Preserve missing historical points and seed/platform qualifications.

Independent20M test evaluation requires a separately frozen protocol and authorization. It remains sealed throughout implementation/admission/development. Disclose historical aggregate test use; do not claim globally pristine independence. Reuse a compatible authenticated completed GH200 reference if available. Otherwise qualify historical/cross-runtime comparisons and request separate authorization for a full matched reference; never launch it automatically.

A future implementation is S1 queue-ready only when applicable local gates, rejection tests and frozen source closure pass and remote-only gates remain substantively encoded/pending. It becomes S3 admitted only after the actual queued GH200 evidence and independent dispatch reconstruction pass. Its scientific result exists only after S4/S5. A gain without a reciprocal control would support this combined architecture, not isolate reciprocity. A null result could reflect loss of late State-EV content, constrained force expressivity, finite-step trainability or an unhelpful separating bias; failed engineering remains a separate outcome. Preserve full curves and the complete rejection vector rather than selecting a favorable channel or inventing a combined score.
