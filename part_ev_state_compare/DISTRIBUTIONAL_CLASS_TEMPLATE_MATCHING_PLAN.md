# Distributional class-template matching on full layerwise State-EV

Recorded: 2026-12-07. **Scientific and implementation contract.** The primary
design is now implemented in
[part_ev_class_template](../part_ev_class_template/README.md), with local CPU
verification. Actual GH200 benchmark admission, production and performance
evidence remain uncollected. The independent experiment targets one GH200 on
Tigris. Existing campaigns, environments and queues are unchanged; no jobs
have been submitted or independent test data opened.

## 1. Scientific question and limits

Can a class be recognized more reliably by matching the complete distribution
of contextual constituent features to a structured class template, with finite
evidence budgets, than by retrieving independently attractive pieces of
evidence? The goal is better final independent-test accuracy and class-wise
QCD rejection than full, noncompact, all-eight LW State-EV. No numerical gain
is predicted.

The hypothesis concerns **joint allocation**, not the number of queries or
the mere presence of prototypes. Two atoms cannot each demand unlimited mass
from the same suggestive particle. Each class comparison must explain the same
unit source mass, while allowing a bounded fraction to enter a background bin.
This could distinguish a complete class-like configuration from a QCD jet
with only some individually persuasive cues.

Important limitations:

- Allocation is fractional, not injective. One particle can supply several
  atoms up to its available mass; atoms are learned feature components, not
  necessarily distinct particles, prongs, tracks or physical objects.
- The empirical distribution is over learned 32-channel contextual features.
  It is not the full joint probability distribution of the physical jet.
  Upstream attention can broadcast one clue into many constituent states;
  source budgeting does not establish independent evidence or causal ancestry.
- There is no explicit atom-to-atom geometric graph or topology constraint.
  The branch can exploit structure already represented by State-EV, but this
  is not Gromov-Wasserstein matching of physical decay graphs.
- Costs are learned discriminative quantities, not calibrated likelihoods,
  physical transport energies or guaranteed mathematical distances.
- Earlier preliminary curves, unfinished runs and implementation failures do
  not establish that previous scientific hypotheses failed. This plan has
  no classification evidence of its own.

Start from the [four-candidate overview](CONFIGURATION_TRACKING_RADIATION_COVARIANCE_OVERVIEW.md),
but make these decisions explicit:

1. Use **eight atoms plus one background bin per class**, not a bank of whole-jet
   templates or multiple backbone passes.
2. Keep source masses and the background fraction class-independent. Allow
   bounded class-specific atom proportions, not label-selected or unrestricted
   per-jet target distributions.
3. Add an explicit **allocation-competition gap** relative to independent
   retrieval. This provides a measurable signature of the proposed mechanism.
4. Use a permutation-invariant atom readout and retain native logits.
5. Differentiate the actual finite numerical program. Do not substitute an
   exact-optimizer derivative without checking its assumptions.
6. Batch all ten small comparisons together and checkpoint iteration segments,
   rather than repeatedly replaying a whole head for many class tiles. This
   targets kernel-launch overhead without changing the allocation mathematics.

## 2. Prior art and defensible contribution

[DeepEMD](https://arxiv.org/abs/2003.06777) already matches dense local feature
sets and uses structured classifiers. Its matching-based image classification
is close prior art, not merely a distant analogy. We are not inventing
classification through structured feature matching.

[OT-GNN](https://arxiv.org/abs/2006.04804) already constructs representations
from optimal-transport comparisons between node embeddings and learned
prototype point clouds. It also identifies collapse as an optimization issue.
This further limits a generic claim of a new distributional prototype readout.

[Linearized Optimal Transport for Collider Events](https://arxiv.org/abs/2008.08604)
establishes collider classification with transport-derived representations.
Neither optimal transport nor its application to jets is new.

More recent [vMFProto](https://arxiv.org/abs/2606.27582), a 2026 preprint,
uses spherical distributional part prototypes and entropic transport during
prototype discovery, followed by distribution fitting. Its published description
uses frozen vision features and a different fitting/scoring pipeline. This
plan instead recomputes an input-to-class allocation during every training
and inference forward. Do not claim distributional part prototypes or reduced
prototype redundancy as new concepts.

[Cuturi's entropic transport](https://proceedings.neurips.cc/paper/2013/hash/af21d0c97db2e27e13572cbf59eb343d-Abstract.html)
supports efficient matrix scaling.
[Genevay et al.](https://proceedings.mlr.press/v84/genevay18a.html)
demonstrate algorithmic differentiation through Sinkhorn iterations.
[Eisenberger et al.](https://arxiv.org/abs/2205.06688) develop implicit Sinkhorn
differentiation including capacities and costs. These are numerical precedents,
not evidence that this architecture improves JetClass.

The potential contribution is narrower: a measured, controlled test of
class-conditional evidence allocation, bounded background and explicit
competition information beyond a strong particle-transformer backbone. A
positive candidate-versus-native comparison alone cannot establish that joint
allocation caused the improvement.

Repository distinctions:

| Existing method | What is different here |
| --- | --- |
| [Transport attention](../part_ev_transport/README.md) | Coordinates particle-to-particle weighting inside blocks; this is a late particle-to-template classifier branch. |
| [Class hypotheses](../part_ev_class_hypothesis/README.md) | Two roles per class retrieve pair evidence; their separate retrieval does not impose this complete source-mass budget. |
| [Learned modes](../part_ev_modes/README.md) | Compares a single pooled jet vector with prototype directions; here constituents are jointly allocated. |
| [Decay combinations](../part_ev_decay_hypotheses/README.md) | Builds soft prongs and explicit combinations; this branch has no composite four-vector hypotheses. |
| [Adaptive regression](../part_ev_regression/README.md) | Fits within-jet predictive relationships and deleted residuals; templates here are trained parameters, not per-jet regressors. |
| [Many-particle messages](../part_ev_manybody/README.md) | Computes distinct-sender products; this branch imposes allocation constraints, not a body-order expansion. |
| [Support aggregation](../part_ev_support/README.md) | Pools means and support; this readout's summaries must be consequences of a coupled allocation rather than generic extra pooling. |

## 3. Locked primary experiment

The following is one design, not a hyperparameter sweep. Constants become
immutable science metadata before a GPU benchmark. Changing them creates a
new reviewed source/configuration snapshot.

| Quantity | Primary value |
| --- | --- |
| Backbone | Full standard-relations, noncompact all-eight LW State-EV |
| Insertion | One late readout after particle block 8; native class route unchanged |
| Particle projection | LayerNorm(128), affine 128→64, GELU, affine 64→32 |
| Classes / foreground atoms / background bins | 10 / 8 per class / 1 per class |
| Direction normalization | Smooth guarded norm, epsilon \(10^{-4}\) |
| Source floor | Half uniform mass plus half bounded learned softmax |
| Foreground target floor | Half uniform proportions plus half bounded learned softmax |
| Background fraction | Shared per jet, strictly between 0.10 and 0.40; initial 0.25 |
| Foreground cost | \(1-x_i^\top t_{ck}\) |
| Background cost | Shared bounded learned cost between 0.5 and 1.5; initial 1 |
| Entropic coefficient | Fixed \(\varepsilon=0.25\), not learned or annealed |
| Solver | 128 log-domain row/column sweeps, attached autograd |
| Execution | All ten classes batched together; pure checkpointed eight-sweep segments |
| Atom encoder | Shared 36→64→32, GELU after both linears |
| Atom pooling | Target-weighted mean and weighted log-mean-exp, each width 32 |
| Native context view | Affine 128→32, GELU |
| Class scorer | Shared 102→64, GELU, bias-free 64→1; last weight initially zero |
| Objective | Ordinary ten-class cross-entropy only |
| Production task | One fresh seed-101 candidate; no automatic full control run |

No compact rank, selected relations, extra attention pass, token, dropout,
auxiliary loss, pretrained donor, extra data exposure or inter-jet adaptation
is introduced. All ten class comparisons run on every jet.

## 4. Shapes, sources and masks

Let \(B\) be batch size, \(N\le128\) the aligned post-trim padded length,
\(C=10\), \(K=8\), and \(D=32\). Each jet must have at least one valid particle.
The primary class_tile is 10; smaller tiles below denote equivalence-test
shapes, not an automatic production choice.

| Object | Shape | Source |
| --- | --- | --- |
| \(H\) | [B,N,128] | Final native particle states |
| \(m,n\) | [B,N], [B] | Post-trim Boolean mask, valid count |
| \(z,\ell^0\) | [B,128], [B,10] | Original normalized class representation and original classifier |
| \(q,x\) | [B,N,32] | New projection and normalized directions |
| \(A,t\) | [10,8,32] | Raw trainable atoms and normalized directions |
| \(a\) | [B,N] | Class-independent source mass |
| \(\widehat b\) | [10,8] | Foreground proportions |
| \(\delta,b\) | [B], [B,10,9] | Background fraction and complete target masses |
| \(C^{cost},L,P,Q\) | [B,class_tile,N,9] | Cost, log kernel, coupled and independent allocations |
| Atom features / embeddings | [B,class_tile,8,36/32] | Transported summaries |
| Class features / correction | [B,10,102], [B,10] | Pooled evidence, context and scalar summaries |

Use the same post-trim hidden states and mask as native class attention.
Never reconstruct them from the untrimmed inputs or cache a previous forward's
states. The external inputs remain points/features/vectors/mask with channel
counts 2/17/4/1 and no new observers.

Sanitize invalid hidden rows with a selection operation before new projections
and reductions. Invalid rows carry exactly zero source mass, allocation,
feature contribution and input gradient. Avoid multiplying NaN padding by zero.
Head component tests may poison invalid padding; the whole model still obeys
the unchanged native public input contract, which requires finite inputs.

An empty jet is a malformed input, not an all-background example. Reject it
before constructing a logsumexp over an empty set.

## 5. Features, masses and background

### 5.1 Smooth directions and bounded costs

For a vector \(v\), use

\[
d(v)=v/\sqrt{\|v\|_2^2+10^{-8}}.
\]

Evaluate this by attached max-rescaling:
\(s=\max(1,\max_j|v_j|)\), then normalize \(v/s\) using
\((10^{-4}/s)^2\) inside the square root. Do not detach \(s\), construct an
overflowing squared norm first, or replace zero vectors with arbitrary unit
directions. The represented mathematical function is smooth, including zero;
rescaling is an implementation of that function.

\[
q_i=W_2\,\mathrm{GELU}(W_1\mathrm{LN}(H_i)+b_1)+b_2,\quad
x_i=d(q_i),\quad t_{ck}=d(A_{ck}).
\]

Normalized lengths are at most one, so foreground costs lie in [0,2] up to
roundoff. Do not clamp dot products as a hidden gradient modification.
Material bound violations fail health checks. Atom raw norms below \(10^{-3}\)
fail template health; zero particle features are permitted and diagnosed.

These are contextual semantic features, not physical four-vectors. No Lorentz
equivariance, physical metric or independent-particle assumption is implied.

### 5.2 One source distribution, reused in every class comparison

For valid rows,

\[
s_i=2\tanh(w_a^\top x_i+\beta_a),\qquad
\pi_i=\operatorname{softmax}_{i:m_i=1}(s)_i,\qquad
a_i=\frac{0.5}{n}+0.5\pi_i.
\]

Invalid rows have \(a_i=0\). Thus \(\sum_i a_i=1\) and every valid
constituent receives at least \(0.5/n\). There is no hard particle rejection,
pure-pT weighting, class-dependent source scorer or truth-conditioned mass.
Native states already contain energy, tracking and identity information;
the learned half can emphasize useful soft tracks without giving them no mass.

Every class gets an independent comparison using this same \(a\). This does
**not** mean \(\sum_c P_{cik}\) is constrained: classes are hypotheses, not
simultaneous consumers of one cross-class allocation.

### 5.3 Foreground demands and bounded background slack

Let raw target logits \(r\) have shape [10,8]:

\[
\widehat b_{ck}=\frac{0.5}{8}
 +0.5\operatorname{softmax}_k(2\tanh r_c)_k.
\]

Let \(\bar x=n^{-1}\sum_{i:m_i=1}x_i\), and define

\[
\delta=0.10+0.30\,\sigma(w_\delta^\top\bar x+\beta_\delta),\qquad
b_{ck}=(1-\delta)\widehat b_{ck},\quad b_{c0}=\delta.
\]

The foreground consumes more than 60% of source mass, and each foreground
atom demands more than 0.0375. Targets cannot disappear to avoid explaining
an inconvenient atom. Foreground proportions are class-specific trained
parameters, not arbitrary per-jet predictions that can copy a free retrieval.
Only the shared bounded background fraction adapts to the jet.

Use one background cost per source row, shared across classes:

\[
C^{cost}_{ci0}=1+0.5\tanh(w_0^\top x_i+\beta_0).
\]

Foreground costs are \(C^{cost}_{cik}=1-x_i^\top t_{ck}\).
Background is an assignment destination with a cost, not ignored mass,
additional source mass or an unconstrained dustbin. Its fixed total demand
\(\delta\) is the slack budget. No learned background atom can copy class
features. The independent-allocation ablation retains exactly this mechanism.

## 6. Transport objective and actual numerical program

### 6.1 Intended constrained problem

For each jet/class, the intended entropic problem is

\[
\min_{P\ge0}\quad
J(P)=\sum_{ik}P_{ik}C^{cost}_{ik}
 +\varepsilon\sum_{ik}P_{ik}\log\frac{P_{ik}}{a_i b_k},
\quad P\mathbf1=a,\quad P^\top\mathbf1=b,
\qquad \varepsilon=0.25.
\]

Here \(k=0,\ldots,8\), including background, and only valid rows enter the
objective. Zero-times-log-zero terms use their continuous extension.
Using KL relative to \(a\otimes b\), rather than an unqualified entropy score,
makes the reference measure explicit when masses are learned. It changes
reported scalar values/gradients with respect to masses, though the converged
allocation for fixed marginals is the same as standard entropic scaling.
Do not silently interchange the two objectives in scoring.

This is not a debiased Sinkhorn divergence. No extra source-source or
template-template solves are performed or required by the claim.

### 6.2 Locked finite solver

The deployed operator is explicitly the following finite program, not a claim
that 128 sweeps solve every possible input exactly:

~~~text
L = -C_cost / 0.25
log_v = zeros_like(log_b)
repeat exactly 128 times:
    log_u(valid) = log_a - logsumexp_k(L + log_v)
    log_u(invalid) = -infinity
    log_v = log_b - logsumexp_valid_i(L + log_u)
    g = sum_k(b_k * log_v_k)
    log_v = log_v - g
    log_u(valid) = log_u(valid) + g
log_P = L + log_u + log_v
P = exp(log_P) on valid rows, zero otherwise
~~~

All operations, including gauge recentering, remain attached to autograd.
The gauge does not alter the represented allocation. Keep invalid entries of
L finite, set their log_u by selection, and use finite placeholders for invalid
log terms before multiplying by P. Do not produce infinity-minus-infinity in
the masked row update.

The final update balances target columns; there is **no final row-only
normalization**, clamp, detached repair or switch to independent matching.
Record both marginal defects:

\[
e_a=\max_{i:m_i=1}\frac{|\sum_kP_{ik}-a_i|}{a_i},\quad
e_b=\max_k\frac{|\sum_iP_{ik}-b_k|}{b_k}.
\]

Require \(e_a\le10^{-3}\), \(e_b\le2\,10^{-5}\) in production and mandatory
benchmark fixtures. These are finite-solver admission limits, not theoretical
convergence guarantees. The positive mass floors, bounded costs, background
bridge and fixed temperature help conditioning but do not prove the limits.
Also compare against a converged FP64 oracle as specified below.

If the fixed budget cannot meet the limits, fail admission. Investigate
components and explicitly review a new solver/configuration if needed.
Never increase temperature, loosen constraints, lower particle capacity or
silently shorten the method to force a runtime pass.

### 6.3 Gradients: finite program versus exact optimum

Primary gradients are ordinary reverse-mode derivatives through all 128
sweeps, the masses, costs, normalization and readout. No detached assignments,
envelope shortcut or implicit gradient is used. The head consumes the plan
and its barycentres, not only an optimal scalar value, and masses are learned;
using P as the complete derivative would be incorrect.

Checkpointing recomputes the same pure numerical program. It must preserve
outputs and gradients within predeclared bounds. A later implicit 8-variable
target-dual solve could be an engineering follow-up, but would require its
own derivation, convergence/error tests and new admission. It is not an
unreviewed runtime fallback.

## 7. Competition information and invariant residual classifier

### 7.1 Independent retrieval reference

For the same costs and masses, define

\[
Z_k=\sum_{i:m_i=1}a_i e^{-C^{cost}_{ik}/\varepsilon},\qquad
Q_{ik}=b_k\,a_i e^{-C^{cost}_{ik}/\varepsilon}/Z_k.
\]

Q satisfies the target demands but not source budgets: its row sums can
reuse a persuasive constituent across many atoms. It minimizes J over the
column constraints alone. Its objective is

\[
J_Q=-\varepsilon\sum_k b_k\log Z_k.
\]

Compute the coupled objective using the actual finite P:

\[
J_P=\langle P,C^{cost}\rangle
 +\varepsilon\sum P(\log P-\log a-\log b),\qquad
D_{comp}=J_P-J_Q.
\]

For an exactly column-balanced P,
\(D_{comp}=\varepsilon\,\mathrm{KL}(P\|Q)\ge0\).
This identity does not require exact row convergence, but usefulness as a
source-budget penalty additionally requires the row gate. With finite
roundoff, allow only \(D_{comp}\ge-2\,10^{-5}\) and test the KL identity.
Do not clamp the feature to zero. A large value means joint allocation is
costlier than independent retrieval, not that a jet is necessarily background.

Compute Q/logZ analytically in log space. It is a comparison within this
forward, not an extra pretrained model or persistent per-jet memory.

### 7.2 Foreground atom summaries

For numerical conditional summaries only, set
\(c_k=\sum_iP_{ik}\), \(p_{i|k}=P_{ik}/c_k\).
The positive demand floor and column gate keep c away from zero.
Do not renormalize P itself or confuse c/b, which is a solver diagnostic,
with meaningful learned coverage.

For each foreground atom, construct:

\[
\mu_k=\sum_i p_{i|k}x_i,\quad
e_k=\sum_i p_{i|k}C^{cost}_{ik},\quad
n^{eff}_k=(\sum_i p_{i|k}^2)^{-1},\quad
h_k=-\sum_i p_{i|k}\log p_{i|k}.
\]

The 36-vector is

\[
f_k=[\,\mu_k-t_k\ (32),\ e_k,
\log(1+n^{eff}_k)/\log129,\ h_k/\log(\max(n,2)),\ \widehat b_k\,].
\]

Use the same safe-log masking as the objective. Entropy is zero for a
singleton. Effective support, entropy and residuals are assignment summaries,
not independent track counts or reconstructed physical parts.

A shared 36→64→32 GELU encoder gives \(y_k\). Pool foreground atoms with

\[
y^{mean}=\sum_k\widehat b_k y_k,\qquad
y^{lme}_d=\log\sum_k\widehat b_k\exp(y_{kd}).
\]

Use stable logsumexp. The log-mean-exp temperature is one; it introduces no
new query or learned pooling weights. This readout is invariant to atom
relabeling when atoms and their demands are permuted together.

### 7.3 Native-preserving class correction

Concatenate the two 32-wide pooled summaries, a shared
\(\mathrm{GELU}(W_z z+b_z)\) of width 32, and six scalars:

1. total matched cost \(\langle P,C^{cost}\rangle\);
2. \(J_Q\);
3. \(D_{comp}\);
4. foreground cost \(\sum_{i,k>0}P_{ik}C^{cost}_{ik}/(1-\delta)\);
5. \(\delta\);
6. \(\log(1+n)/\log129\).

The total width is 102. Use the shared 102→64→1 scorer with GELU and no
final bias, giving \(u_c\). Then

\[
\ell_c=\ell^0_c+\gamma(n)\left(u_c-\frac1{10}\sum_d u_d\right),
\qquad \gamma(n)=\frac{n-1}{n+3}.
\]

This suppresses unreliable tiny-support corrections and makes the singleton
exactly native. It is a fixed support policy, not learned early stopping.
Two-particle jets still execute a feasible fractional allocation; eight atoms
do not require eight distinct particles. There is no padding-count leakage.

One class-shared scorer limits class-specific extra capacity. The native
context is identical across comparisons; atoms and demands supply the
class-conditioned structure. Centering removes a class-common logit shift.
There is no imposed monotonic relation between competition cost and class
probability: some true classes legitimately have varied configurations.

Use total cost rather than J_P as the first scalar so that J_P, J_Q and
their exact difference are not three algebraically redundant scorer inputs.
J_P is still computed for the gap and numerical evidence.

## 8. Initialization, collapse and trainability

Build the complete native model first with seed 101. Initialize new parameters
in an isolated CPU RNG scope keyed by architecture/version/seed, restoring
the caller's RNG afterward. Do not reset native dropout, trimming or CUDA RNG.
No data-derived initialization, labels at inference or probe-weight warm start.

- LayerNorm: affine ones/zeros, epsilon \(10^{-5}\).
- New ordinary linears: Xavier-uniform weights and zero biases.
- Source, background-cost and background-fraction linears: weights/biases zero.
  Initial a is uniform, delta is 0.25, and background cost is one.
- Foreground raw mass logits: zero, initially uniform demands.
- Per-class atoms: independent signed reduced QR of a seeded CPU FP64 [32,8]
  Gaussian matrix, transposed and cast to FP32. Verify rank/sign conventions
  and record the resulting initialization hash. Orthogonal initialization is
  not a continuing orthogonality constraint.
- Final 64→1 weight: exactly zero. All head computation still executes.

At initialization, candidate logits equal native logits (with FP32 output
casting), but there is not yet an accuracy improvement. The zero final weight
initially blocks gradients into earlier head layers; it receives a gradient
first. After it moves, active head parameters and the original backbone must
receive gradients. A test demanding nonzero gradients everywhere on the first
update would be incorrect. Softmax gauge directions and centered-logit null
directions also need not have nonzero derivatives.

Use the unchanged Ranger optimizer for all parameters. There is no diversity
loss, contrastive regularizer, prototype projection, custom LR or mass
annealing in this primary experiment. Positive target floors prevent unused
zero-demand atoms but do not prevent coincident directions. Orthogonal seeds
and informative residuals are reasonable starting choices, not a collapse
proof.

Log bounded diagnostics every 1,000 attempts: atom cosine/rank summaries,
raw norm range, target demand range, source effective support, background
fraction and routed cost, both marginal defects, competition gap, plan versus
independent-plan discrepancy, conditional entropy/support, correction/native
norm ratio and parameter-group gradient norms. Compute them from the same
forward, not another stochastic call. No persistent allocation maps, automatic
reinitialization, new loss or outcome-dependent training switch follows.
Collapse or an ignored branch is a scientific outcome to investigate, not a
reason to silently change an admitted experiment.

## 9. Integration, interfaces and source isolation

Create a new package, proposed name **part_ev_class_template**, with no edits
to existing model operators, campaign payloads or launcher semantics.

| New module group | Responsibility |
| --- | --- |
| config / model / head | Frozen science, native composition, complete classifier |
| matching / oracle / verification | Finite log solver, independent references, component contracts |
| precision / observations | Observed dtypes and scoped detached diagnostics |
| runtime / benchmark / evidence | Disposable probes and independent admission arithmetic |
| restart / retention / engine / metrics | Full continuation, validation transactions, evaluation |
| protocol / submission / status | Immutable authority, journaled Slurm, read-only status |
| scripts and sbatch wrappers | Explicit inspect, prepare, benchmark, summary, dispatch, train, evaluate, report phases |

Minimal interfaces, with typed result records rather than positional mystery
tuples:

~~~text
build_model(arm='template', seed=101, trim=True, use_amp=False,
            checkpointed=True) -> complete native-compatible model
TemplateHead.forward(H_BN128, z_B128, valid_BN) -> correction_B10, health
make_masses(x_BN32, valid_BN) -> source_BN, delta_B, target_BC9
match(cost_BtN9, source_BN, target_Bt9, valid_BN) -> PlanResult
independent_reference(cost, source, target, valid) -> ReferenceResult
assemble_features(x, atoms, masses, PlanResult, ReferenceResult,
                  z_B128, valid_BN) -> features_Bt102
deployment() / inventory(model) -> immutable metadata / ordered tensor records
~~~

The template head contains no label argument. PlanResult contains P, log_P,
marginal extrema and scalar health; ReferenceResult contains the log-space
independent allocation/objective needed by tests and summaries. These are
ephemeral tensors, not module attributes or serialized state. Production
returns only correction/health, freeing plans after backward. Diagnostic
collection is scoped, detached and bounded. No Python item/CPU synchronization
inside the 128-sweep loop; aggregate health once before the optimizer path.
Pure math helpers support FP64 for oracles, while deployed model construction
asserts the FP32-head contract.

Model build composes
[state_compare.model.build_model](model.py) with architecture state_layerwise.
The public wrapper remains the four-input complete-logit model. Add a
source-pinned ParticleTransformer specialization analogous to
[regression/model.py](../part_ev_regression/model.py), but with no post-block
particle stages: execute native trimming, embed, pair stem, eight particle
blocks, two class-attention blocks, normalization and classifier once; pass
the aligned final hidden states/mask and original z/logits to the new head.
Return native FP32 logits plus the matching correction.

Preserve native parameter names, object identities, relative registration
order and complete original State-EV cache semantics. Append the head before
building Ranger. Clear pair/state caches in exception-safe finally blocks;
no graph-bearing source captured in mutable hooks or saved on the model.
Reject sparse relation inputs, selected-relation modes or unsupported
inference-softmax modes rather than ignoring them. Whole-model deployment
returns ten logits and includes the head and configuration.

Inspect/hash the actual installed Weaver forward and imported dependencies.
Support the audited API/arithmetic, not merely a version string. Do not
globally monkeypatch attention or change a live environment to pass a check.
Avoid reproducing class-hypothesis final-attention specialization: this head
needs H8, not native pair-source internals.

Reuse public [fullscale optimizer](../part_ev_fullscale/optimizer.py),
[data](../part_ev_fullscale/data.py), checkpoint and metric utilities where
appropriate. Independently adapt the explicit engine/controller contracts in
[part_ev_regression](../part_ev_regression/README.md); never inherit its
architecture names, parameter counts, Cholesky tests or hard-coded task
authority. Use package-specific schemas, run IDs, env markers and output roots.
Do not modify imported modules' globals to select another candidate.

Freeze a committed dependency-closed allowlist into a fresh output under
checkpoints/part_ev_class_template. Record commit, file inventory/content
hashes, science hash, constructor/deployment inventories, exact environment,
preprocessing and train/val inventory. Workers import only frozen packages,
with bytecode disabled; runtime outputs go outside source. Subsequent pulls
must not change queued workers. Resolve Python executable aliases consistently.

## 10. Precision, health and computational budget

### Precision

Keep original native FP16 autocast, FP32 parameters and GradScaler in training,
and full FP32 native validation. **Run the entire new head in FP32 with autocast
disabled**, including projections, normalization, masses, costs, iterations,
summaries, objective and final correction. Casting H/z retains their gradients.
TF32 is disabled. FP64 is reserved for CPU numerical oracles, not an
unmeasured production substitution.

Observe actual operator dtypes, including functional native linears. The
new-head FP32 exceptions must be enumerated by module ownership, not a
blanket exemption from precision auditing. No BF16 substitution or modified
native attention path.

Check per-batch finite inputs, parameters, costs, masses, log-domain updates,
allocations, objectives and summaries; all marginal gates apply to every
jet/class, not only an average. Batch diagnostics can aggregate failures
without copying allocations to CPU.

A failed matching health flag makes the training step fail **before backward
or optimizer update**. It is not an AMP skip, a hidden zero correction or
permission to use Q. Nonfinite native gradients use only the existing scaler
policy; log attempts, actual successful steps and skips separately.

### Analytic parameter inventory

For the exact modules above, including all stated biases:

| Component | Parameters |
| --- | ---: |
| Particle LayerNorm | 256 |
| Particle projection 128→64→32 | 10,336 |
| Source, background and delta linears, each 32→1 | 99 |
| Native context projection 128→32 | 4,128 |
| Ten banks of eight width-32 atoms | 2,560 |
| Foreground raw mass logits | 80 |
| Shared atom encoder 36→64→32 | 4,448 |
| Shared scorer 102→64→1, no final bias | 6,656 |
| Added total | **28,563** |
| Native / candidate total | **2,327,462 / 2,356,025** |

This algebraic design count is also confirmed by the implemented local CPU
constructor. Remote preparation must independently enumerate names/shapes/
aliases and confirm it. The small parameter addition does **not** imply a small
runtime addition.

### Arithmetic, activation memory and execution

With E=B*C*N*9, scaling performs 2*T*E logsumexp input visits, T=128.
At B=512,N=128 this is **1,509,949,440 visits per forward**, involving
exponentials/reductions, not ordinary matrix-multiply FLOPs. Backward and
checkpoint recomputation add substantial work. Report this separately from
profiler FLOPs; unsupported reductions must not disappear from the cost claim.

The foreground cost GEMM is about 0.336 GFLOP at full size; transported means
add a similar amount. The particle-view linears add about 1.342 GFLOP.
These are partial forward arithmetic, not total model/training cost.
Native attention and State-EV retain their existing quadratic work.

One FP32 all-class [512,10,128,9] array is 22.5 MiB; a two-class tile is
4.5 MiB. Naively retaining two E-sized arrays per sweep already reaches
5.625 GiB, excluding other intermediates, native activations and backward.
Do not infer memory feasibility from the size of the final plan alone.

Batch all ten classes into the GPU reduction batch. Five separate two-class
loops would multiply the number of small solver launches; that is not the
primary execution policy. Checkpoint eight-sweep solver segments using
non-reentrant checkpointing, not a second enclosing whole-head checkpoint that
would unnecessarily replay those sweeps again. Keep source features, costs
and kernel tensors as shared references, not per-sweep expanded copies.
Two E-sized arrays per sweep within one eight-sweep all-class segment amount
to about 360 MiB as one rough liveness component, **not** a peak-memory
guarantee. Saved tensors, gradient buffers and native allocations must be
measured. Do not put native BatchNorm, trimming, dropout, logging or mutable
counters inside these pure recomputation boundaries.

Two-class and unchunked reference execution must still agree in component
tests. If all-class batching exceeds measured memory, a smaller class tile is
a possible explicitly reviewed execution revision, not an automatic runtime
fallback or a change to the eight-atom hypothesis. Record and re-admit the
actual chosen batch shapes, checkpointing and numerical behavior.

Return only compact class evidence and scalar health; no module-retained
all-class plan, per-jet cache, independent-particle N-by-N matching bank, persistent
prototype assignments or cross-batch memory. Component tests can request
plans explicitly on tiny fixtures.

Profile named scopes for native, views/masses, costs, independent reference,
solver row/column reductions, atom summaries, pooling/scoring, backward,
optimizer and data wait. Include batched-class/segment checkpoint recomputation.
Measure full-128 active forward/backward, real length-distributed training,
FP32 validation and inference, allocated/reserved GPU memory and whole-cgroup
host memory. No runtime ratio or production walltime is claimed in this plan.

## 11. Correctness, gradients and predeclared numerical gates

Tests must exercise active nonzero output weights as well as the initial
zero correction. A forward-only smoke test or identity test cannot establish
matching correctness.

### 11.1 Independent mathematical oracles

Implement these references independently of the production log-domain loop:

1. A tiny FP64 constrained primal optimizer over P with nonredundant equality
   constraints, positive entries and analytic objective derivatives. For 2-by-2
   fixtures, reduce the feasible plan to one scalar interval and independently
   minimize the strictly convex entropic objective. Validate simplex constraints
   and stationarity, not only a solver's success flag.
2. A straightforward FP64 primal matrix-scaling reference with exactly the
   same 128 row/column sweeps but no production tiling, log-gauge or checkpoint
   helpers. Compare the finite program's values and derivatives. Bounded costs
   make this reference usable on small fixtures; it is not the production path.
3. A separately converged FP64 reference, iterating until relative marginal
   defects are at most \(10^{-12}\), with a hard iteration ceiling and explicit
   failure. Compare against the primal optimizer on tiny cases. A reference
   that hits its ceiling is missing evidence, not an accepted approximate truth.
4. Explicit loops over source rows/atoms for masses, KL, J_Q, competition gap,
   conditional barycentres, entropy/support and invariant readout. These must
   not call the optimized pooling/summary helpers.

Required fixtures include nonuniform learned masses, asymmetric costs, near
duplicate atoms, opposite directions, near-extreme background fractions and
target proportions, zero features, small source budgets, N=1/2/7/8/127/128,
identical constituents, poisoned invalid padding and a single valid row in
a long padded tensor.

Use valid model-generated costs as well as arbitrary bounded transport costs.
Distinguish primitive matching tests from constraints specific to the complete
model. Additional 2-by-2 primitive fixtures need not instantiate eight atoms.

Construct an explicit evidence-collision test: two foreground atoms each
independently prefer the same one of two equal-mass particles. Q must overuse
that row; P must respect its mass and incur a positive competition gap. Compare
with complementary preferences, for which the allocation is less costly.
Use equal global feature means where possible so a mean-only explanation
cannot pass this mechanism test. Include a constant-cost fixture where P=Q=a*b
and the competition gap is zero.

Verify:

- Total/source/target mass, actual column coverage, nonnegativity and all
  admitted cost/mass bounds.
- J_Q is the column-only minimum; the KL-gap identity holds; background is
  included in both objectives, not counted twice or dropped.
- Each class independently receives the same a. No accidental cross-class
  normalization, label selection or batchwise mass sharing.
- Singleton P=a*b, native-only correction and finite derivatives; feasible
  behavior when N<K, without requiring distinct-particle occupancy.
- Splitting a primitive source row into identical features with half its
  original mass preserves aggregate matching/objectives. The complete
  classifier's support features and contextual backbone need not be
  duplication-invariant; this is not an infrared/collinear-safety claim.
- Atom relabeling with its demand leaves logits unchanged; consistent class
  bank relabeling permutes correction columns, before combining with similarly
  relabeled native logits.

### 11.2 Derivative oracles

Use FP64 gradcheck/central finite differences on projection inputs, atoms,
source logits, target logits, background fraction/cost and scorer parameters.
For primitive mass tests perturb free simplex coordinates or logits, not one
mass while illegally leaving the total changed. Use non-symmetric fixtures
away from intentional raw-atom rejection boundaries.

Compare vector-Jacobian products of P, transported means, J_P, J_Q and the
competition gap against the independent **same finite-program** reference.
Cost-only envelope derivatives are not sufficient. Verify the smooth
normalization at zero and near-zero particle features, while checking that
zero-norm atoms are explicitly rejected by template health.

Converged primal/dual checks establish the intended optimization problem.
Same-iteration derivatives establish the implemented finite operator.
Do not assert that these gradients are exactly equal. Report discrepancies
to the converged reference separately, including how they change with
reference iteration refinement; no production iteration adaptation follows.

### 11.3 Integration, symmetry and lifetime tests

- Exact original parameter/buffer equality at construction. Compare native
  registration order and verify no aliases or omitted parameters.
- Zero-correction FP32/AMP logits, losses and native gradients against a native
  build with the same initial state and captured RNG. Validate original
  BatchNorm counters and running-state semantics.
- Active full-model parity against a small explicit uncheckpointed head
  using the independent finite matching implementation and identical projected
  inputs. Confirm ordinary EV, all eight State-EV branches and native
  class-attention gradients remain present.
- Head particle permutation and padding-extension invariance; corresponding
  gradient permutation. Whole-model permutation checks use eval mode with
  trimming disabled and native-compatible bounds. Native stochastic trimming
  or positional RNG under training is not an exact permutation guarantee.
- Full-head versus two-class reference tiling, checkpointed versus uncheckpointed values
  and gradients, and repeated eval calls.
- Exception injection in every tile/segment and native/head boundary. Verify
  caches and observations are cleared and a later valid forward agrees with
  a clean instance. No allocations from a prior jet may be reused.
- Training-mode same-jet behavior must not acquire any new cross-jet state.
  Native BatchNorm remains batch-dependent; do not advertise whole-model
  cross-jet independence that the unchanged backbone does not have.
- Complete deployment save/reload produces the same logits from the same
  inputs. Deployment must not require labels, dataset paths or a training
  loader to construct atoms or masses.

### 11.4 Learning and fault tests

Run at least 16 successful disposable learning updates on a fixed balanced
training fixture. Verify finite loss/state, nonzero correction after initial
updates, changes to atoms and projection/scorer parameters, and active
gradients through costs and masses. Check group-level nonzero directions,
not every scalar; allow the documented initial zero gate and gauge nulls.
Record fixture loss change without treating it as a validation gain.

Deliberately break mass normalization, row convergence, an atom norm, a cost
bound, precision and checkpoint authority. Every break must block admission.
Test an AMP overflow separately: attempted count advances, successful Ranger
and Lookahead counts do not, and no extra attempt is appended to the schedule.
Solver health failures must not be reclassified as scaler-recoverable overflow.

### 11.5 Predeclared comparison policy

Use elementwise \(|a-b|\le atol+rtol|b|\), except explicit caps below.
All nonfinite values fail.

| Check | Initial required bounds |
| --- | --- |
| FP64 same-program math outputs | rtol \(10^{-8}\), atol \(10^{-10}\) |
| FP64 independent gradient comparisons | rtol \(10^{-7}\), atol \(10^{-9}\); gradcheck perturbation \(10^{-6}\) |
| FP32 head values versus FP64 with identical projected inputs | rtol \(2\,10^{-4}\), atol \(2\,10^{-5}\) |
| FP32 head gradients versus independent finite reference | rtol \(10^{-3}\), atol \(2\,10^{-4}\) |
| Finite plan versus converged FP64 plan | Per-entry absolute error \(\le5\,10^{-4}\), total L1 error \(\le2\,10^{-3}\) |
| Finite objective versus converged primal objective | Absolute error \(\le2\,10^{-3}\); report infeasibility separately |
| Source / target relative marginal defects | \(\le10^{-3}\) / \(\le2\,10^{-5}\) |
| KL-gap identity | rtol \(2\,10^{-4}\), atol \(2\,10^{-5}\) |
| Zero-correction native logits / gradients | rtol \(10^{-5}\), atol \(10^{-6}\) / rtol \(10^{-4}\), atol \(10^{-5}\) |
| Active equivalent FP32 model logits / gradients | rtol \(2\,10^{-4}\), atol \(2\,10^{-5}\) / rtol \(10^{-3}\), atol \(2\,10^{-4}\) |
| AMP equivalent whole-model logits / gradients | rtol \(2\,10^{-3}\), atol \(2\,10^{-3}\) / rtol \(10^{-2}\), atol \(10^{-3}\) |
| Immediate serialization, copied state, RNG and discrete state | Exact |
| Later floating model/optimizer/buffer trajectories | \(|e|\le\min(10^{-4},10^{-5}+10^{-4}|reference|)\) |
| Later losses | \(|e|\le\min(2\,10^{-4},10^{-4}+10^{-5}|reference|)\) |

For active native identity, reuse the typed policy in
[state_compare/identity.py](identity.py): initial/copied state exact; only
registered FP32 BatchNorm running statistics may use the declared forward
bounds after equivalent calls. Do not exempt arbitrary floating buffers.

Near-zero negative cost/entropy/gap values have a \(2\,10^{-5}\)
roundoff allowance for health, not permission to alter the primary forward.
Mass normalization sum error must be at most \(2\,10^{-5}\).
Report absolute and normalized worst error, tensor path and fixture, not
only mean error or gradient cosine.

These limits are proposed acceptance requirements, not tests already passed
or a convergence theorem. They must be frozen before remote measurements.
A failure leads to component diagnosis and a reviewed new numerical policy,
not automatic tolerance widening or removal of equality checks.

## 12. Full schedule, data and evaluation boundaries

Use [the native recipe](../part_ev_fullscale/protocol.py) with explicit
layerwise/one-GPU metadata overrides:

- Fresh seed 101; original 100M JetClass training pool, 17 features,
  four-vectors, official preprocessing, native trimming and 128-particle
  capacity. No external data, teacher, raw tracking additions or truth ancestry.
- Global/local batch 512; one GH200, native BatchNorm, no distributed launcher
  or SyncBatchNorm conversion. Two workers for each continuous stream.
- Exactly 1,000,000 attempted updates, nominally 512M training exposures.
  Successful optimizer updates and skips are separately recorded; skipped
  attempts are not replaced beyond the budget.
- Native Weaver RAdam with betas (0.95,0.999), epsilon \(10^{-5}\), zero weight
  decay; Lookahead k=6 successful optimizer steps, alpha=0.5. Preserve the
  [complete Ranger wrapper](../part_ev_fullscale/optimizer.py), not an upstream
  incomplete optimizer state_dict.
- LR starts at \(10^{-3}\); call the native zero-based learning_rate function.
  Milestones correspond to checks 35..49; first decay at one-based attempt
  700,001, ending at \(10^{-5}\). No extra warmup, clipping or head LR.
- Fifty validations, each 1,280,000 events after 20,000 attempts. Continuous
  train and separate continuous validation iterators survive across checks.
  Do not rebuild data order at each reporting interval.
- Native FP16 training/FP32 masters/scaler, with the explicit FP32 head;
  full FP32 validation. No extra objective, early stopping or different
  checkpoint-selection criterion.

Labels enter cross-entropy and metric calculation only, never the model's
features, transport marginals, template selection or inference. The class
order is QCD,Hbb,Hcc,Hgg,H4q,Hqql,Zqq,Wqq,Tbqq,Tbl; freeze it from YAML/recipe.

Preparation may inventory/hash train/validation files and headers using the
strict existing reader; include_test remains false. No independent-test
directory scan, content hash, header or payload access is needed for
preparation, benchmarking, admission or production validation.

Each validation commits loss, accuracy, macro OVO/OVR AUC, confusion, support
and provenance. Select the first highest accuracy over all 50 checks, not
separate best checkpoints for accuracy and rejection. No benchmark accuracy
threshold is used to choose solver settings or authorize a scientifically
different model.

Final evaluation uses all fifty finite 100k validation files, not an endless
training loader. Preserve native class-versus-QCD log-odds and efficiency
conventions in [fullscale/metrics.py](../part_ev_fullscale/metrics.py):
0.3/0.5 for ordinary signal classes, 0.99 for Hqql and 0.995 for Tbl.
If reporting additional R50 for the latter classes, label it supplementary
rather than replacing the native working points.

Compute global-population metrics, not averages of per-file AUC or rejection.
Report thresholds, achieved signal efficiency and accepted/total signal/QCD
counts, with conditional counting intervals. Zero background survivors do
not give a precise infinite rejection. Validation includes selection data:
neither training checks nor full-5M validation are independent test results.

Test accuracy and rejection remain future evaluation goals. Open independent
test data only under a separately frozen, authorized final evaluation protocol
after method selection; never use it to tune templates or ablations.

## 13. Complete continuation and transactional publication

The matching head is a pure function of this forward and registered parameters.
There is no persistent optimizer-internal per-jet fit, transport warm-start,
cached dual, prototype discovery dataset, online centroid or cross-jet memory.
Save raw atoms and raw logits, not only their normalized/transformed versions.

Every complete restart must include:

- Ordered model state, parameters/buffers and inventory, including every head
  tensor and original BatchNorm state.
- Complete Ranger inner moments/steps/cache, Lookahead slow weights and counter,
  parameter-group registration/order and current LR.
- GradScaler state; attempted/successful/skipped counts and health history.
- Python, NumPy, CPU and visible CUDA RNG; native trimmer counters; module
  training modes, native AMP mode and private loader generator states.
- Committed train/validation batch cursors, exact data/preprocessing identities
  and continuous-stream configuration.
- Validation transaction phase, committed check inventory/hashes, first-best
  selection and its referenced whole-model weights/provenance.
- Frozen science/source/environment/runtime identities and accumulated
  training/validation/replay timing.

Publish complete restart state at attempt zero, every 1,000 attempts,
before/after validation commits, on cooperative stop and at completion.
Use two retained complete generations plus one temporary write, checksum,
fsync, atomic replacement and an authenticated index.

Validation is a transaction. Persist the pending boundary and pre-validation
cursor first. Write any new selected weights and check record, then atomically
commit the restart/index that references them and the advanced validation
cursor. A crash before that commit reruns the same check from its original
cursor; it must not skip validation, advance twice, or retain an uncommitted
best model. Reclaim only authenticated unreferenced owned artifacts.

### Exact restoration versus later numerical agreement

Immediately after a disk roundtrip, every serialized tensor, integer, RNG
array, schema, registration identity and reference must restore exactly.
This is not a tolerance-based trajectory test. File SHA proves the payload
used was the committed file; do not require independently reserialized files
to have byte-identical container encodings.

For later execution, compare uninterrupted, repeated and restored trajectories
using the predeclared floating-state/loss bounds, with exact input hashes,
LR, skip schedule, scaler decisions and discrete optimizer counters.
Populate Ranger with at least eight successful updates; from that state run
seven continuation updates, disk-checkpointing after the third. This crosses
a populated Lookahead boundary immediately after the saved midpoint.
Capture the earliest divergent component and worst tensor path.

Include actual ROOT stream replay, not only synthetic fixed batches. Recreate
the same loaders, replay consumed raw batches **without model/optimizer work**,
verify batch fingerprints and private loader generator state, then restore
model RNG/modes immediately before the next model operation. Test train and
validation streams and a short actual-stream model continuation.
Replay may be expensive late in training and consumes allocation time;
short probes cannot establish a cheap million-step seek.

Exercise crash injection around every publication boundary, checkpoint
cleanup, selected-weight write, validation commit and final marker. Include
incomplete writes, corrupt latest state, valid previous generation and a
crash after all step/check budgets but before completion publication.
Finishing a fully committed budget must not replay data merely to publish
a marker.

Corrupt latest state fails closed. Only an explicit reviewed previous-generation
recovery may abandon it; never silently start from best weights, reset a
partial run or resume training with missing slow weights.

## 14. Independent Tigris pipeline and automatic dispatch

Implemented independent launcher:
sbatch/submit_part_ev_class_template.sh, backed by package-specific Python
driver/submission code and a frozen sbatch/run_part_ev_class_template.sh.
The files now exist; commit/push/pull them before queueing. See the package
README for operational commands and verification boundaries.

~~~text
prepare --afterok--> benchmark --afterany--> summary --afterok--> dispatch
                                                              |
                                                 admitted candidate only
                                                              |
                                                            train
                                                              | afterok
                                                  full-5M evaluation
                                                              | afterok
                                                            report
~~~

The pipeline initially queues four jobs, including the dependent dispatch.
No further user action is needed after passing evidence admission. Summary
runs even after benchmark failure so it can explain missing evidence, but
must exit nonzero unless all raw gates pass. Dispatch independently recomputes
admission, checks authority/live limits/storage, and automatically submits
exactly one candidate train/evaluate/report chain.

A benchmark job reporting COMPLETED is necessary evidence of process exit,
not scientific or operational admission. A hand-edited summary passed field
must not authorize training. Infeasible measured runtime, incomplete restart
checks or invalid source hashes block dispatch.

Suggested resources, inherited only after verifying live platform capability:

| Phase | Allocation |
| --- | --- |
| Prepare | CPU, 8 CPUs, 64 GiB, 2h |
| Benchmark | One GH200, 12 CPUs, 128 GiB, 5h30m; internal work ceiling 5h |
| Summary | CPU, 2 CPUs, 4 GiB, 15m |
| Dispatch | CPU, 2 CPUs, 4 GiB, 30m |
| Candidate train / evaluate | One GH200, 12 CPUs, 128 GiB, evidence-derived walltime |
| Report | CPU, 2 CPUs, 8 GiB, 1h |

Use the existing interpreter
/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python.
Record resolved identity and canonical installed-distribution inventory;
verify CPU capability and actual GPU arithmetic rather than inferring it from
a login-node import. Do not install packages or alter shared environments.

GPU jobs request one node/task and one gh200 GRES, not torchrun or two GPUs.
Clear inherited DDP/NCCL, foreign submission/runtime overrides and live-checkout
PYTHONPATH. Record actual GH200 identity, memory, driver, Torch/CUDA and
numerical flags. Preserve the exact admitted environment on every worker.
CPU summary/dispatch jobs must not inherit inappropriate warning signals
from GPU requests.

Submission must check current partition/account/QoS constraints, use
sbatch test-only validation, and refuse an unknown or exceeded walltime
ceiling. Default reviewed ceilings are 480h train and 24h evaluation, further
limited by live policy. Never clamp a larger projection to those limits.
A maintenance conflict may leave a long job pending; do not silently convert
it into an unreviewed segmented or shortened run.

Queue one long allocation initially. Request cooperative warning
TERM/USR1 about 900 seconds before its limit and an internal monotonic
deadline with that shutdown margin. Stop at a complete attempted-update
boundary; if validation/replay is interrupted, retain its last committed
cursor. Exit nonzero for an incomplete budget so dependent evaluation cannot
mistake a safe stop for training completion. Hard kill can lose work since
the latest durable generation.

Manual resume is reviewed, uses the same output/snapshot and refuses a
live or unknown prior chain. It must restore latest complete training state,
not selected inference weights, and queue only the missing tail. Bound
reviewed recovery tails, initially at eight; no infinite retry/requeue loop.

### Durable submission and duplicate prevention

Use a kernel controller lock and write a hashed **unknown intent before**
every sbatch call. Record cluster, exact request, output/error paths, account,
launch/science/production hashes and phase. A parsable acknowledgment records
the returned job ID. An ambiguous acknowledgment stops submission; it is not
permission to repeat the request or create another campaign.

Dispatch is idempotent over authenticated known submissions. If train was
accepted but evaluation submission failed, a later reviewed dispatch submits
only the missing dependent tail. Unknown intents require explicit adoption
of a verified matching Slurm job; if scheduler records cannot establish it,
do not guess. Never automatically cancel unrelated jobs.

Require --reviewed with pipeline to record prospective auto-production
authority. Benchmark-only mode queues no dispatch. A manual dispatch/resume
also requires review. Do not register optional controls as hidden tasks.
Do not impose a concurrency cap across unrelated experiments.

Implemented interface, **queue only after committing/pushing/pulling source**:

~~~bash
TEMPLATE_ROOT="/home/ryreu/atlas/Fresh_check/checkpoints/part_ev_class_template/template_$(date -u +%Y%m%dT%H%M%SZ)"

bash sbatch/submit_part_ev_class_template.sh \
  --mode plan --platform tigris --output "$TEMPLATE_ROOT"

bash sbatch/submit_part_ev_class_template.sh \
  --mode pipeline --platform tigris --output "$TEMPLATE_ROOT" --reviewed

bash sbatch/submit_part_ev_class_template.sh \
  --mode review --output "$TEMPLATE_ROOT"

bash sbatch/submit_part_ev_class_template.sh \
  --mode status --output "$TEMPLATE_ROOT"
~~~

Plan/review/status are read-only. Review reports missing evidence rather than
inventing a recommendation before benchmarking. Status shows committed
validation rows and progress to the next 20k attempted-update boundary;
validation itself has no live completion percentage.

## 15. Benchmark, admission and runtime-derived walltimes

### 15.1 Preparation and disposable GPU evidence

Preparation freezes identities, performs CPU oracles/capability checks,
validates parameter inventories and initialization, and hashes only permitted
train/val inputs. Do not read a former benchmark's weights or launch production.

The GPU benchmark profiles native LW State-EV and the candidate sequentially,
freshly seeded, in one allocation. The native arm is a disposable short
correctness/runtime reference, **not an additional full control training**.
Release its model/optimizer/loaders before constructing the candidate.
Production always starts afresh from its recorded initialization.

Mandatory coverage:

1. CPU/GPU component, numerical and gradient oracles; zero-output identity;
   active model parity; precision and full-capacity boundary cases.
2. At least 16 successful learning updates and the populated seven-update
   restart trials, with validation-boundary transaction/crash tests.
3. Real train/validation ROOT cursor replay and model continuation, private
   loader generator checks and authenticated checkpoint-size/write timings.
4. For each arm, 20 real-stream warmup attempts plus 4,200 measured attempts,
   in four 1,000-attempt windows plus 200. Include data fetching, forward,
   loss, backward, optimizer and diagnostics; synchronize window timing.
   Record skip counts and particle-length distribution.
5. Full-128, batch-512 active stress: 10 warmup plus 40 measured updates using
   physically admissible fixed inputs and an activated head, not the zero
   correction alone. No reduced-batch extrapolation substitutes.
6. 128k-event continuous-stream FP32 validation at batch 512, including
   metric timing; full-128 FP32 throughput at batch 256 and latency at batch
   one, with warmup. Include a full-128 validation batch-512 memory check.
7. One complete real finite 100k validation file through the actual prediction,
   sidecar/hash, disk write/read and recovery path.
8. Full-5M-sized metric reduction on balanced synthetic logits in an isolated
   CPU process to size report memory/time. Clearly label it synthetic;
   it never substitutes for real inference or classification evidence.
9. Tiny active profiles with complete required scope coverage, including
   log reductions, checkpoint recomputation and operations without profiler
   FLOP support. Profile evidence is not a replacement for wall-clock timing.

Bound oracles/profiles/disposable payloads so the 5h internal benchmark ceiling
can stop safely. If complete evidence does not fit, fail with explicit missing
coverage; do not call partial timing admission. A separate reviewed benchmark
resource revision may be necessary.

### 15.2 Independent evidence admission

Authenticate raw evidence, source/config/environment/data/runtime identities
and full test inventories. A torch-free reducer should reject absent,
truncated, nonfinite or contradictory records, not trust a single passed flag.
Summary and dispatch both derive their result from the same raw evidence.

Require:

- All mandatory mathematical, gradient, integration, physical-input and failure
  tests, with the frozen tolerances and per-fixture extrema.
- Source/target marginal health, finite state and correct dtypes throughout
  all measured attempts, including active full-128 stress.
- Full serialization exactness plus bounded continuation trajectories;
  exact discrete schedules and real input continuation.
- Actual forward/backward GPU allocated and reserved peaks below 90% of
  measured visible capacity. Whole-job cgroup host peak, including workers
  and metric subprocesses, below 90% of allocated RAM.
- Measured-phase AMP skipped fraction below 5%, no silent health failures,
  populated optimizer state and correct successful-step accounting.
- Complete timing windows, validation/inference/finite-file evidence, measured
  serialization/I/O, bounded storage, scope coverage and feasible walltimes.

Do not require a benchmark accuracy gain for admission: this is a feasibility
and correctness gate, not a short-run method-selection search. Diagnose
collapse/use of competition information in evidence, but do not silently
introduce a regularizer or mutate science when the model is unpromising.

### 15.3 Conservative walltime arithmetic

Let s be the slowest candidate real-stream measured seconds per attempted
update, V the end-to-end 128k validation time, W the complete restart
transfer/write/hash/commit time, B_w selected-weight write time, and C_0 cold
startup. Use

~~~text
T_train = 1_000_000*s + 500*V + 1_102*W + 51*B_w + C_0
train_hours = ceil(1.30*T_train/3600)
~~~

The write allowance covers periodic, pre/post-validation and final
transactions; selection may improve on every check. Bounded retention
reduces accumulated space, not write overhead. State what work is already
inside s/V and retain a conservative decomposition.

For evaluation, take the slower of scaled 128k read/forward time excluding
its metric reduction, and fifty times measured real finite-file processing.
Add fifty prediction write/read costs, selected-weight load, full-population
metric reduction and cold startup, then 30% margin and upward hour rounding.
Do not double-count the same reduction or use fixed-128 latency as a
real-data throughput replacement.

Report compute, validation, writes and margin separately. Queue delay, future
resume replay and unmeasured long-run stalls remain exclusions. One GH200
does not imply a particular duration. If a projection exceeds reviewed/live
limits, dispatch refuses production and requests a new explicit decision;
it neither understates walltime nor changes the schedule/model.

## 16. Bounded storage and reporting

Retain:

- Latest and previous complete restart generations, plus one temporary
  publication slot.
- At most two selected-weight payloads referenced by those generations, one
  pending selection and one final selected byte-copy.
- Fifty small committed validation metric rows.
- One set of final-validation prediction chunks with hashes/sidecars, written
  atomically; no second permanent merged prediction array.
- Frozen source, raw compact evidence, manifests and bounded logs.

No allocation maps, particle embeddings, prototype examples, datasets or new
environments are persisted. Disposable profiles/checkpoints live only under
this output's bounded diagnostic directory.

For P=2,356,025 parameters, start with conservative serialization allowances
\(S=24P+16\,MiB\) for a complete restart and \(W_s=8P+2\,MiB\) for a weight
payload; validate with actual serialization. Initial peak obligation:

~~~text
3*S + 4*W_s
+ 5_000_000*48 bytes for FP32 ten-logit / int64-label chunks
+ 256 MiB logs + 64 MiB metadata/scratch
+ 256 MiB frozen source
+ 2 GiB disposable benchmark artifacts
+ 4 GiB filesystem reserve
~~~

This is approximately 7.1 GiB, not a request for tens of GiB or an exact
measured disk footprint. Fail/review if measured payload categories exceed
their allowances. Track true remaining owned obligations as authenticated
artifacts complete. Other campaigns' speculative reservations are advisory;
do not automatically block on the sum of every historical reservation or
count unrelated files as paying down this run's future writes.

Recheck free space before training/checkpoint/evaluation publication. Never
delete user data, environments, old campaigns or another output to make room.
Reclaim only known unreferenced files inside the canonical, symlink-checked
owned root. Full-metric reduction must fit report RAM without creating
unbounded temporary disk copies.

Reports include selected-check provenance, whole-model/source/config hashes,
all check curves, training/validation/evaluation/replay times, attempt/skip
counts, parameter inventory, FLOP omissions and measured throughput/memory.
Include native working-point rejection counts and uncertainty caveats.
Comparators must have authenticated compatible provenance; absent results
are unavailable, not reconstructed from remembered chat numbers.

## 17. Mechanism experiments: optional, separately authorized training

Only the candidate production task is in this pipeline. The following are
predeclared scientific comparisons, not hidden training jobs:

1. **Decisive independent-allocation control:** use Q instead of P everywhere
   in exactly the same summaries/readout; the objective equals J_Q,
   total/foreground costs use Q and competition gap is zero. Keep atoms,
   masses, background, parameter count, native path and schedule.
   This removes source competition without removing the
   template machinery. A trained comparison, not only an inference swap,
   is needed to attribute gains to allocation.
2. **Coupled matching without explicit objective evidence:** retain P but zero
   J_Q and the gap input together, preserving input width. This tests the
   scalar objective pathway, not allocation itself. Matched cost and other
   P-dependent summaries still contain competition effects; do not interpret
   it as complete removal of the mechanism.
3. **Uniform source mass:** keep all other architecture and exposure fixed.
   Tests learned emphasis versus the no-soft-track-discard uniform baseline.
4. **Fixed uniform atom proportions / fixed background:** separate changes
   test demand adaptation or slack, not both at once.
5. **Single foreground atom:** tests whether multi-component configuration
   matters. This changes capacity/constraints and is not by itself a clean
   joint-allocation control.
6. **Capacity/compute controls and repeats:** compatible same-platform native
   LW State-EV, parameter-matched readout and repeated seeds, separately
   authorized. Do not pretend the historical two-A100/SyncBatchNorm reference
   isolates architecture relative to one-GH200/native-BN execution.

Label-free diagnostic interventions can compare P/Q features or permute atoms
on a fixed allowed validation subset without selecting checkpoints. A
post-training swap is distribution-shifting evidence, not a substitute for
the trained ablation. Avoid hunting arbitrary subgroups after seeing test
results.

Interpretation criteria: a useful candidate should improve final authorized
evaluation with uncertainty and seed/platform caveats. A specific allocation
claim additionally needs the decisive control, healthy nontrivial allocation
and evidence against extra capacity, multiplicity/background shortcuts or
contextual replication explaining the effect. A negative comparison is still
informative; do not rename an ignored branch a successful mechanism.

## 18. Implementation order and acceptance checklist

1. Freeze the above science/configuration and analytic parameter inventory.
   Build tiny primal, independent finite and converged references first.
2. Implement bounded views/masses/costs and finite log solver. Pass collision,
   constant-cost, masking, value and derivative tests before model integration.
3. Implement invariant summaries/readout and prove label-free, atom-permutation,
   singleton and active-gradient contracts.
4. Compose the native model without changing its registration or stochastic
   route. Pass zero-output identity and active complete-model parity.
5. Add pure iteration-segment checkpointing and class-batching equivalence
   checks. Pass memory-lifetime, exception, gradient and precision tests with
   checkpointing both on and off.
6. Implement complete restart, transactional validation and bounded retention;
   pass populated Ranger/scaler/RNG/cursor and crash-injection tests.
7. Add full schedule, finite-file evaluation and global reporting. Verify
   class order, native working points, first-tie selection and sealed test access.
8. Build package-specific snapshot, evidence and durable submission/controller
   logic. Use fake Slurm to test dependency failures, unknown acknowledgments,
   duplicate dispatch, missing-tail continuation and live-limit rejection.
9. Run all local CPU tests and document their actual runtime/dependency context.
   Local CPU success is not GH200 numerical, memory or runtime admission.
10. Deliver future Tigris plan/benchmark/pipeline/review/status/resume commands,
    evidence schemas and a README distinguishing implemented code from
    unperformed remote tests. Do not submit jobs during implementation unless
    separately instructed.

Queue-ready implementation means complete model, independent oracles, active
backward tests, full training/evaluation/resume and a fail-closed automatic
dispatch path—not just a successful head forward or a launcher skeleton.
Production admission still requires actual GH200 evidence.

This document remains the scientific contract. The package README separates
implemented/local CPU verification from unperformed remote admission.
No GH200 memory fit, measured production runtime or classification improvement
has been established by the local verification.
