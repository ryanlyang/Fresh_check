# Latent-forest connectivity pathway: implementation-ready research plan

Design date: 2026-12-11. Scientific identifier: `latent_forest_dependence_v1`. This document specifies one candidate and its future verification system; it does not authorize implementation, submission, environment changes or test access. The [locked comparison contract](LOCKED_JETCLASS_COMPARISON_CONTRACT.md) governs the experiment. The user's present request supersedes that document's earlier research-only prohibition on writing implementation plans, without changing its scientific comparison rules.

## 1. Decision, hypothesis and evidence

Add one late, differentiable distribution over rooted constituent forests alongside the **complete full, noncompact, all-eight layerwise State-EV ParT**. Preserve its inputs, ordinary EV, eight State-EV branches, shared pair stem, eight layerwise bias heads, eight particle blocks, two class blocks, normalization and native classifier. There is one native forward and one class-independent forest graph per jet. The forest pathway adds a centered residual to the native ten logits.

The hypothesis is specific: explicitly computing selected dependencies and ambiguity under globally compatible connectivity graphs may help distinguish coherent constituent arrangements from QCD look-alikes. Ordinary contextual messages can already encode rich interactions. This proposal tests whether forest entropy, root-count fluctuations and feature-weighted joint root inclusion make useful evidence easier to learn under the fixed recipe. Marginal graph mixing alone would not test that hypothesis.

For example, several locally convincing particle associations may compete for a compatible global organization. Joint root-feature statistics can describe which kinds of contextual constituents can simultaneously represent components; entropy and count variance describe how sharply that organization is determined. This could help multi-prong H4q/Tbqq or heavy-flavour Hbb/Hcc discrimination when angular, PID and processed displacement evidence agree. It could also damage rejection by imposing an irrelevant prior. High-efficiency leptonic channels remain part of the full declared comparison, with no presumed benefit. These are motivations for the experiment, not physical interpretations of individual roots or published evidence under our recipe.

The [handoff](ARCHITECTURE_RESEARCH_HANDOFF.md) supports historical ordinary-EV improvements under a different small-data/AdamW/BF16 protocol. Its historical full-data LW validation comparison, 86.3151% versus 86.0943%, has two-A100/SyncBN versus single-GPU confounds. Later prefixes are preliminary or mixed, and many final outcomes are unknown. Grammar packing/runtime and covariance continuation failures are engineering evidence, not negative forest or structured-inference results. Do not update this ledger from assumptions about jobs, or treat validation as independent test evidence.

Material decisions beyond the [overview](GEOMETRIC_FIELD_GRAPH_FOREST_OVERVIEW.md): one graph rather than a bank; nonuniform positive root weights with an explicit scale gauge; bounded multiplicity-aware edge weights; exact FP64 Cholesky inference; precisely defined root-assignment messages; and a dependence readout that survives scrutiny beyond diffusion. No forest sampling, hard clustering, geometry backend, fitted physical origins, iterative inference approximation or extra training objective is required.

Engineering feasibility is plausible but unmeasured on GH200. Performance confidence is low: the reference may already supply the relevant evidence, and the acyclicity bias may be inappropriate. There is no expected numerical gain.

## 2. Established work and the contribution boundary

The mathematical ingredients are established. Chebotarev and Shamis give weighted matrix-forest identities and an interpretation of inverse shifted Laplacians in terms of rooted-forest accessibility. Their theorem is a starting point, not a new operator invented here. [Primary paper](https://arxiv.org/abs/math/0602070).

Avena and Gaudillière explicitly allow vertex-dependent killing/root rates. Their Theorem 3.1 establishes the weighted partition function; Lemma 3.3 and Theorem 3.4 establish the resolvent and determinantal root process. Their generator uses the opposite sign to our positive-semidefinite Laplacian. The symmetric kernel below is a diagonal similarity transform of their root kernel. [Primary paper, Sections 3 and 7](https://arxiv.org/abs/1310.1723).

Differentiable latent-structure attention also predates this proposal. Kim et al.'s *Structured Attention Networks* embeds graphical inference in neural networks. Liu and Lapata's *Learning Structured Text Representations* uses differentiable matrix-tree inference for nonprojective dependency structures. The requested arXiv:1705.09207 is the latter paper, not the former. [Kim et al.](https://arxiv.org/abs/1702.00887), [Liu and Lapata](https://arxiv.org/abs/1705.09207).

SHAKE-GNN uses Kirchhoff-forest sampling to construct a hierarchy of coarsened graphs and then performs graph classification. It is direct forest-network precedent. Our proposed learned dense potentials, exact differentiable statistics and late dependence readout differ from its sampled hierarchical preprocessing; that difference does not establish first use of forest uncertainty or novelty across the wider literature. [Cui and Lutzeyer, version 2](https://arxiv.org/html/2509.22100v2).

The defensible potential contribution is an evaluated architectural finding: whether these explicit forest-dependence summaries help a strong constituent classifier beyond the same marginal-message pathway and ordinary diffusion, under the locked JetClass recipe. The distribution, determinant, DPP identities and structured attention are not novel. Published performance on other tasks does not establish a win here. Any eventual first-of-kind claim needs a further literature audit.

| Existing mechanism | Concrete distinction |
| --- | --- |
| [Shower grammar](../part_ev_shower_grammar/README.md) | Marginalizes node/mode assignments on one fixed geometric scaffold. Here the constituent connectivity itself varies; there are no unobserved branching nodes or grammar states. |
| [Transport attention](../part_ev_transport/README.md), unary and [relational templates](RELATIONAL_GRAPH_TEMPLATE_MATCHING_PLAN.md) | Coordinate sender use or correspond particles to learned class atoms. This pathway has no target atoms, transport marginals or class-specific correspondence; roots are retained constituents. |
| [Common-origin tracking](../part_ev_origin_tracking/README.md) | Fits a declared processed-space origin observation model. Forest roots are latent representatives, never reconstructed vertices or physical origins. |
| [Adaptive regression](../part_ev_regression/regression.py) | Fits feature relationships and exposes self-excluded innovations. Here a Laplacian defines a connectivity distribution, not a regression fit. |
| [Covariance readout](../part_ev_covariance/moments.py) | Summarizes feature cross-channel covariance. Our feature-pair matrix weights distinct root events; it is generally indefinite and is not a covariance or an SPD geometry. |
| Diffusion / independent edge weighting | Resolvent messages are diffusion-like; joint root inclusion, forest entropy and root-count variance impose distribution-level compatibility. The prescribed controls test their added value. |

## 3. Exact conditional distribution and weighted-root identities

For a jet with valid retained constituents \(V=\{1,\ldots,n\}\), \(1\le n\le128\), define undirected allowed edges \(E\), symmetric \(w_{ij}\ge0\), \(w_{ii}=0\), and root weights \(q_i>0\). Every valid constituent is a distinct node, including duplicates and soft particles. A rooted spanning forest \((F,R)\) covers all nodes, has an acyclic edge set \(F\subseteq E\), and selects **exactly one observed constituent root per connected component of \(F\)**. Isolated constituents are one-node rooted components.

\[
 p(F,R\mid x)=Z^{-1}\prod_{\{i,j\}\in F}w_{ij}\prod_{r\in R}q_r,
 \qquad
 Z=\sum_{(F,R)}\prod_{e\in F}w_e\prod_{r\in R}q_r.
\]

For an unrooted forest, summing its root choices contributes \(\prod_{C\in F}\sum_{i\in C}q_i\). This factor must not be omitted. The general primitive permits fixed zero-weight edges and disconnected affinity graphs. Positive roots still give a valid distribution. The primary learned model uses a complete positive graph for \(n>1\); it permits weak connections but never an exact learned edge deletion.

This is a conditional distribution over artificial latent graphs. It is not a generative jet likelihood, calibrated physical posterior, shower ancestry, binary shower tree or vertex reconstruction. Its roots have no truth labels. Individual forests are acyclic; the graph of positive marginal edge probabilities may have triangles and other cycles.

Use the PSD convention

\[
 L=\operatorname{diag}(W\mathbf1)-W,\quad Q=\operatorname{diag}(q),\quad A=L+Q,
 \qquad Z=\det A.
\]

**Verification for nonuniform roots.** Add one auxiliary vertex 0, with an edge of weight \(q_i\) to each constituent \(i\). Rooted forests correspond bijectively to spanning trees of the augmented graph: add the auxiliary edge at each selected root; removing vertex 0 recovers the forest and its roots. The reduced weighted Laplacian is \(A\). The weighted matrix-tree theorem therefore gives \(\det A\) for arbitrary positive \(q_i\), not only uniform roots. Vertex 0 is an algebraic device, never a learned particle or classifier input.

Define

\[
 T=I+Q^{-1/2}LQ^{-1/2},\quad A=Q^{1/2}TQ^{1/2},\quad
 K=T^{-1}=Q^{1/2}A^{-1}Q^{1/2}.
\]

Writing \(G=A^{-1}\) for derivation only, the required quantities are

\[
 p_i=\Pr(i\in R)=q_iG_{ii}=K_{ii},
\]

\[
 e_{ij}=\Pr(\{i,j\}\in F)
 =w_{ij}(G_{ii}+G_{jj}-2G_{ij})
 =w_{ij}\left(\frac{K_{ii}}{q_i}+\frac{K_{jj}}{q_j}
 -\frac{2K_{ij}}{\sqrt{q_iq_j}}\right).
\]

These follow from derivatives of \(\log Z\) with respect to log weights. In particular, \(\partial\log Z/\partial\log w_{ij}=e_{ij}\) and \(\partial\log Z/\partial\log q_i=p_i\). A fixed forbidden edge has zero marginal; differentiation at a zero-weight support boundary is not a log-weight derivative.

The root set is determinantal:

\[
 \Pr(S\subseteq R)=\det K_{SS},\qquad
 J_{ij}=\Pr(i,j\in R)=p_ip_j-K_{ij}^{2}\quad(i\ne j).
\]

Thus \(\operatorname{Cov}(1_{i\in R},1_{j\in R})=-K_{ij}^2\) for distinct nodes. Actual diagonal joint inclusion is \(p_i\); we explicitly set the diagonal of the **distinct-pair readout matrix** \(J\) to zero. Simultaneous roots must belong to different components, but \(J_{ij}\) is **not** the probability that arbitrary constituents \(i,j\) belong to different components: either constituent may be a nonroot.

The root-assignment kernel is

\[
 U=A^{-1}Q=Q^{-1/2}KQ^{1/2},\qquad
 U_{ij}=\Pr(\operatorname{root}(\operatorname{component}(i))=j).
\]

Its interpretation follows from weighted forest cofactors, equivalently a loop-erased walk killed at vertex-dependent rates \(q\): the terminal vertex is the root reached from \(i\). It is row-stochastic since \(A\mathbf1=Q\mathbf1\), and \(U_{ii}=p_i\). It is not symmetric for nonuniform roots and is not a same-component probability matrix. Products of its rows do not give exact joint component membership. Enumeration must verify this precise meaning.

Let \(k=|R|\). Its generating function is

\[
 \mathbb E[z^k]=\frac{\det(L+zQ)}{\det(L+Q)}
 =\det[I+(z-1)K].
\]

Consequently

\[
 m=\mathbb E k=\operatorname{tr}K,\quad
 V_k=\operatorname{Var}k=\operatorname{tr}K-\operatorname{tr}(K^2),\quad
 D=\mathbb E[k(k-1)]=m^2-\operatorname{tr}(K^2).
\]

For an affinity graph with \(c\) connected components, \(c\le m\le n\), \(0\le V_k\le(n-c)/4\), and \(\sum_{i<j}e_{ij}=n-m\). There are \(c\) unit eigenvalues of \(K\); all other eigenvalues are in \((0,1]\). Eigenvalues explain these identities, but production never differentiates eigenvectors.

## 4. Frozen learned graph

Notation: batch \(B\), native post-trim padded length \(N\le128\), validity \(M\in\{0,1\}^{B\times N}\), post-eighth-block states \(H\in\mathbb R^{B\times N\times128}\), native normalized class context \(z\in\mathbb R^{B\times128}\), native logits \(\ell^0\in\mathbb R^{B\times10}\), post-trim processed features \(x\in\mathbb R^{B\times N\times17}\). All reductions below are over valid constituents only.

Obtain these from one audited native forward, capturing the feature tensor returned by the **same** native trimmer. Do not trim a second time or separately reorder geometry. The public four inputs remain points 2, features 17, vectors 4 and mask 1. Use ordinary native vectors in \((p_x,p_y,p_z,E)\) order. No observer fields, raw unsaturated branches, track covariance or truth are inputs.

Node features are

\[
 h_i=W_2\operatorname{GELU}(W_1\operatorname{LN}_{128}(H_i)+b_1)+b_2,
 \quad128\to64\to32,\quad v_i=\tanh h_i.
\]

LN has affine parameters and epsilon \(10^{-5}\); GELU uses the exact formulation. The affinity projection is \(a_i=W_a h_i+b_a\in\mathbb R^{16}\), with smooth direction
\(d_i=a_i/\sqrt{\|a_i\|^2+0.1^2}\). It is bounded, defined at zero and has derivative norm at most 10. There is no minimum-norm rejection. For numerical evaluation, attached max-rescaling may evaluate the same formula without changing derivatives.

Use only three symmetric pair descriptors from existing processed channels: \(\eta=x_{15}\), \(\phi=x_{16}\), \(b=x_{11}=\tanh(d_0)\), \(t=x_{13}=\tanh(d_z)\), with zero-based indices checked against the exact YAML:

\[
 \delta_{ij}^2=(\eta_i-\eta_j)^2+4\sin^2[(\phi_i-\phi_j)/2],
 \quad r^1_{ij}=\frac{\delta_{ij}^2}{0.16+\delta_{ij}^2},
 \quad r^2_{ij}=\frac{(b_i-b_j)^2}{4},
 \quad r^3_{ij}=\frac{(t_i-t_j)^2}{4}.
\]

The angular chord is periodic across the azimuth boundary. Impact differences are bounded processed-feature contrasts, not distances between fitted origins or calibrated displacement significances. PID, supplied errors and remaining information remain available through contextual \(H\). The angular scale 0.4 and all constants are fixed architecture choices, not fitted on validation.

Set \(\beta_r=4\sigma(\theta_r)\), initially 1, and

\[
 s_{ij}=8\tanh\left(d_i^Td_j-\sum_{r=1}^3\beta_r r^r_{ij}\right),
 \quad a_{ij}^{\rm edge}=10^{-4}+(1-10^{-4})\sigma(s_{ij}),
 \quad w_{ij}=\frac{\alpha\,a_{ij}^{\rm edge}}{\max(n-1,1)}
\]

on valid distinct pairs, zero elsewhere. There is no learned edge bias, top-k graph, energy multiplier or hard charged-particle cut. Symmetrize the computed off-diagonal weights before forming their degree. At most four receiver chunks of 32 construct geometry at \(N=128\); never materialize an \(N\times N\times\)feature pair MLP.

Predict \(r_i=0.5+\sigma(w_q^Th_i)\), with no bias, and normalize \(q_i=r_i/\overline r\). Valid mean \(q\) is 1 and \(1/3\le q_i\le3\). A biased \(128\to1\) projection of \(z\) gives \(u\), with

\[
 \alpha=2^{-3+11\sigma(u)},\qquad 1/8\le\alpha\le256.
\]

Initially \(w_q=0\), so roots are uniform; the alpha projection has zero weight and bias \(\log(8/3)\), giving \(\alpha=32\). Initialize \(\theta_r=-\log3\). Learned root allocation can emphasize relevant soft displaced particles without requiring energy support. The floor does not guarantee semantic usefulness; the native and unweighted readout routes remain essential.

**Scaling semantics.** Multiplying all edge weights alone by \(a\) rewards each forest by \(a^{n-k}\), favoring fewer components as \(a\) increases. Multiplying all roots alone by \(b\) rewards \(b^k\). Multiplying both by a common \(c\) multiplies every weight by \(c^n\), leaving probabilities unchanged. Mean-normalizing \(q\) fixes that common scale while retaining alpha as meaningful edge-versus-root competition. Dividing edges by \(n-1\) bounds degree by alpha and avoids an automatic degree increase with multiplicity; it does not make forest statistics multiplicity invariant.

One graph is the primary choice: its selected statistics already summarize many compatible forests. A bank would multiply factorization/backward cost and complicate the mechanism claim. Neither a bank nor an increased width is a default recovery from a failed benchmark.

## 5. What reaches classification beyond diffusion

Compute forest entropy over **rooted forests**, including root-choice ambiguity:

\[
 H_F=\log Z-\sum_{i<j}e_{ij}\log w_{ij}-\sum_i p_i\log q_i.
\]

For implementation use the equivalent, slightly better centered expression

\[
 H_F=\log\det T+\sum_i(1-p_i)\log q_i-\sum_{i<j}e_{ij}\log w_{ij}.
\]

This still has cancellation and requires FP64 and oracle tests. A complete \(n\)-node graph has \((n+1)^{n-1}\) rooted forests by the augmented-tree correspondence. Normalize by \(H_{\max}=(n-1)\log(n+1)\) for \(n>1\); define normalized entropy zero for \(n=1\). This is an upper bound even for a restricted support. Entropy measures ambiguity under the learned artificial distribution, not classification uncertainty or epistemic uncertainty.

Project \(f_i=\tanh(W_fh_i+b_f)\in[-1,1]^{16}\), independently of the affinity projection. Feed the symmetric matrix

\[
 C_f=\frac{\sum_{i\ne j}J_{ij} f_i f_j^T}{D+1}
 =\frac{f^T J f}{D+1}
\]

to classification. It is the feature-pair moment of simultaneously selected **distinct roots**, with a fixed pseudocount 1. It is not an ordinary feature covariance, nor a complete component partition representation. The denominator suppresses this summary when almost every forest has only one root; \(D/(D+1)\) separately preserves support. Each matrix entry has magnitude at most \(D/(D+1)\). Use 136 upper-triangle entries, multiplying off-diagonals by \(\sqrt2\) to preserve the full symmetric matrix's Frobenius norm. Do not apply an SPD square root.

Two marginal contextual routes accompany these summaries:

\[
 v_i^{\rm root}=(Uv)_i
 =q_i^{-1/2}[K(Q^{1/2}v)]_i,
\]

\[
 d_i^{\rm edge}=\sum_{j\ne i}e_{ij},\qquad
 v_i^{\rm local}=\frac{p_iv_i+\sum_{j\ne i}e_{ij}v_j}{1+p_i+d_i^{\rm edge}}.
\]

The first route is ordinary resolvent/root-assignment mixing. The second divides an expected unnormalized root/neighbor numerator by expected support plus 1; it is **not** the expectation of a separately normalized message in each forest. The 1 prevents a small-support amplification. No sampled forest is needed.

Concatenate \([v_i,v_i^{\rm root},v_i^{\rm local},p_i,d_i^{\rm edge}/(1+d_i^{\rm edge})]\), width 98. Apply biased \(98\to64\to32\) linears, GELU after each, then pool an unweighted mean and a root-weighted mean \(\sum_i p_i g_i/m\), yielding 64 values. Mask after biased operations. Separately map native \(z\) through biased \(128\to32\) plus GELU.

The six global scalars, in fixed order, are

\[
 \left[\frac{\log(1+n)}{\log129},\ \frac{m}{n},\ \frac{V_k}{n},\
 \frac{H_F}{H_{\max}},\ \frac{D}{D+1},\
 \frac{m^2}{n\sum_i p_i^2}\right].
\]

The last is effective root support divided by multiplicity. Multiplicity lets the classifier recover expected absolute root count from \(m/n\). Expected edge count is redundant with \(n-m\) and is not an extra input. \(D=m^2-m+V_k\), so its support scalar is also redundant information; it makes shrinkage interpretable to the readout. Neither count variance nor entropy reconstructs all dependencies. \(C_f\) retains only projected second-order root events, omitting higher root determinants, edge-pair joints, component-size laws and nonlinear computations separately evaluated on each forest. All features are deterministic functions of the learned weighted graph; the hypothesis concerns useful structured computation, not new input information.

Final fusion is width \(64+136+32+6=238\), biased \(238\to128\), GELU, then bias-free \(128\to10\). For its output \(a\), define

\[
 \ell=\ell^0+\frac{n-1}{n+3}\left(a-\frac1{10}\sum_{c=1}^{10}a_c\right).
\]

Evaluate class centering, the multiplicity gate (cast to FP32) and logit addition in FP32. This preserves exactly native singleton predictions and reduces reliance on tiny jets without discarding them. It does not force the whole head off near a one-root distribution: marginal evidence can remain useful while the distinct-root moment is support-limited. At an exactly edgeless diagnostic graph, entropy and root-count variance vanish, but ordinary learned pooling can still contribute for \(n>1\); this behavior is explicit, not a hidden change of inference mechanism.

All new linears use Xavier-uniform gain 1 and zero biases except the declared root/alpha initialization; the final output matrix starts at zero. LN starts at weight 1, bias 0. Initialize the head after native construction with an isolated seed: the first eight bytes of SHA256(`101:latent-forest-head-v1`), interpreted little-endian, modulo \(2^{63}-1\). Restore caller RNG. There is no new runtime stochasticity, dropout or BN. At initialization native weights, RNG and logits are preserved; earlier head routes initially have zero gradient through the zero output, then become active as it learns. Test learning rather than demanding all weights move on the first step.

| New module | Parameters |
| --- | ---: |
| Affine LN128 | 256 |
| Particle projections 128→64→32 | 10,336 |
| Affinity projection 32→16 | 528 |
| Bias-free root score 32→1 | 32 |
| Alpha score 128→1 | 129 |
| Three geometry coefficients | 3 |
| Joint-feature projection 32→16 | 528 |
| Marginal encoder 98→64→32 | 8,416 |
| Native context 128→32 | 4,128 |
| Fusion 238→128 | 30,592 |
| Bias-free output 128→10 | 1,280 |
| **Added / total** | **56,228 / 2,383,690** |

There are 23 new parameter tensors. All parameters are trainable and deployed; fixed masks/identity constants are buffers. The approximately 2.42% parameter increase is an algebraic estimate, not a runtime or capacity-matched performance result.

## 6. Numerical program, precision, masks and gradients

### Factorization and finite computation

Construct \(T\) in FP64, explicitly symmetrize it, and run one batched `cholesky_ex`: \(T=CC^T\). Compute \(\log\det T=2\sum\log C_{ii}\) and solve against the identity using the Cholesky factor. Symmetrize the solve result to obtain \(K\). This deliberately obtains dense inverse **information** because all off-diagonal \(K_{ij}\) are needed. Avoid `linalg.inv`, separately forming \(G\), refactorizing \(A\), eigendecomposition and an edge-pair transfer-current tensor. A Cholesky solve is not a claim that no inverse information is materialized.

The model has \(q_{\min}\ge1/3\) and degree at most alpha. Thus \(1\le\lambda(T)\le1+2\alpha/q_{\min}\le1537\). Root normalization improves conditioning without changing the distribution. There is no adaptive jitter, detached solve, clipped inverse spectrum or fixed-tree fallback. If the factorization fails, terminate before the optimizer; never return apparently healthy native-only logits.

The full batch is processed in batched dense linear algebra, not a Python loop over jets. Materialize at most \(N\times N\) root joints: form \(J=pp^T-K\odot K\), zero its diagonal and padding, then contract \(f^TJf\). Do not materialize \(N^2\times16^2\), all edge-pair statistics, sampled forests or component-membership tables. Compute entropy over one triangle only.

During training checkpoint **one pure forest core**, nonreentrant, with early stopping disabled so its numerical checks execute on recomputation. Inputs are projected affinity vectors, values \(v\), joint features \(f\), raw root/alpha scores, geometry coefficients, processed pair coordinates and mask. Inside are smooth direction/potential construction, pair descriptors, Laplacian, factorization/solve, all matrix statistics and marginal messages. Outputs are compact node message features, 136 joint features, six scalars and detached health records. The native model and learned linears remain outside this checkpoint; there are no nested head checkpoint regions. Core recomputation has no RNG, logging mutation, BN, buffer updates or retained matrix cache. Record health once from the original forward; recomputation independently must remain healthy. Inference uses the identical core without checkpointing.

Autograd differentiates every learned route through geometry penalties, affinity/root/alpha transforms, root normalization, matrix construction, Cholesky, solves, entropy, joint moments, pooling and the final logits. Health diagnostics alone are detached. Gradients of these explicit finite numerical operations approximate derivatives of the exact identities; exact distribution formulas do not imply exact floating-point evaluation.

### Precision contract

Keep native FP16 autocast, FP32 masters and GradScaler unchanged. New ordinary hidden linears use the same eligible FP16 autocast in training and FP32 in evaluation. Explicit exceptions are FP32 LN, root and alpha scalar linears, bounded \(v/f\) tanh, final output projection and logit addition. Smooth affinity directions, potentials, all pair geometry, degree/normalization, log weights, matrix construction, factor/solve, probabilities, entropy, count moments, joint-feature contractions, marginal reductions and pooling reductions use FP64. Cast the compact readout to FP32 before eligible learned linears. A reference helper preserves FP64 inputs for gradient/oracle tests.

Evaluation is the native FP32 policy with the same declared sensitive FP64 core, not all-FP64 inference or a different approximate solver. Audit actual operation/output dtypes, including backward and recomputation; a context-manager flag is insufficient. Do not enable BF16, TF32, different native kernels or an all-FP32 backbone as a rescue.

### Masking and small graphs

Before any new arithmetic, use selection/`where` to replace invalid rows with zero; multiplication by a mask does not safely remove NaNs. Valid nonfinite data fail. Construct zero incident weights for invalid nodes and dummy \(q_i=1\). The padded matrix is \(T_{\rm valid}\oplus I_{\rm dummy}\), up to the current particle ordering. Dummy log determinants and log-root contributions are zero. The solve contains identity dummy entries: explicitly mask **both indices of K** before extracting roots or statistics. Otherwise padding would invent certain roots.

All counts use valid masks; masked roots, features, messages, biased encoder outputs and their gradients are zero. Do not sort or merge duplicates, assume valid nodes form a prefix, or reuse wrapped padded coordinates as real constituents. Native preprocessing, wrapped padding and stochastic trimming remain unchanged. Permutation tests operate with synchronized native RNG/trimmer state or in evaluation so native randomness is not mistaken for a symmetry failure.

For \(n=1\): \(q=1,T=K=1,p=1,m=1,V_k=D=H_F=0\), \(Uv=v\), local message \(v/2\), and the final correction is exactly zero. Execute the normal head and checks rather than skipping native work.

For \(n=2\), the three rooted forests have weights \(q_1q_2,wq_1,wq_2\), so

\[
 Z=q_1q_2+w(q_1+q_2),\quad
 e=\frac{w(q_1+q_2)}Z,\quad
 p_1=\frac{q_1(q_2+w)}Z,\quad
 J_{12}=\frac{q_1q_2}Z,\quad V_k=e(1-e),\quad U_{12}=\frac{wq_2}Z.
\]

These are required independent closed-form tests. With no valid edges, every node is a certain root, \(U=I\), \(V_k=H_F=0\). For disconnected graphs each affinity component contributes at least one root and factors independently. In a connected strong-edge limit, \(m\to1\), \(V_k,D\to0\); root-choice and spanning-tree entropy need not vanish. In the weak-edge limit, \(m\to n\), variance and entropy vanish but distinct-root pair support remains large. The primary bounds restrict how closely these limits can be approached; stronger limits are primitive-only diagnostics.

### Health rules

Compute per-jet diagnostics under `no_grad` on **every forward**, including a full \(TK-I\) residual; do not silently sample jets. Require finite core values, zero Cholesky status, positive Cholesky diagonals, and finite logits/gradients. Check the following fixed FP64 tolerances:

| Quantity | Requirement |
| --- | --- |
| Relative infinity-norm solve residual \(\|TK-I\|_\infty/(\|T\|_\infty\|K\|_\infty+1)\) | ≤ \(10^{-10}\) |
| Pre-symmetrization relative skew of T and solved K | ≤ \(10^{-12}\), denominator \(\max(1,\|\cdot\|_\infty)\) |
| Valid U row sums | Absolute error ≤ \(10^{-10}\) |
| Root, edge, root-joint and U probabilities | Within \([-10^{-10},1+10^{-10}]\) |
| Expected edges + roots − n | Absolute error ≤ \(10^{-9}\max(n,1)\) |
| Entropy bounds; nonnegative variance and D | Slack \(10^{-10}\max(n,1)\); entropy ≤ \(H_{\max}\) plus that slack |
| Root mean, q/alpha bounds, invalid-row evidence | Relative/absolute slack \(10^{-12}\); invalid contributions exactly zero |

Also enforce \(1\le m\le n\), \(V_k\le(n-1)/4\) for the primary connected graph, root effective support in \([1,n]\), the stated feature-moment bounds, and complete detached health coverage. Generic disconnected tests use their known component count. Ratios are evaluated with mathematically nonzero denominators; padding uses explicit safe identities, never a zero divided by zero and subsequent mask.

Roundoff-sized negative \(V_k,D,H_F,J\) is recorded and passed unchanged to the classifier within these bounds; **no arbitrary clipping or variance repair**. Entropy does not take logarithms of probabilities. Use finite positive learned log weights directly; fixed zero edges are excluded from log terms with the explicit convention \(0\log0=0\). A materially invalid probability, excessive skew/residual, nonfinite loss or broken factor is fatal. Scaler overflow is separately accounted for under native AMP and must not hide a forest-health failure. These thresholds are proposed admission requirements, not remotely demonstrated accuracy guarantees; a required change needs a reviewed numerical-policy revision and new evidence.

## 7. Independent correctness, gradient and learning evidence

Build a standalone CPU FP64 oracle for \(n\le5\). Enumerate all edge subsets, independently reject cycles using component bookkeeping, enumerate one constituent root per component, multiply edge/root weights, normalize by log-sum-exp, and compute statistics directly from the resulting rooted forests. The oracle must not call the production determinant, inverse, marginals or readout helper. Ten possible edges at \(n=5\) give 1,024 subsets before root enumeration, which is sufficient for exhaustive fixtures.

Compare log partition, every edge/root marginal, distinct root joint, root-assignment event, root-count first/second moments, entropy, expected edge support, both marginal messages and feature-weighted joint summaries. Independently sum the final readout features. Include a three-node counterexample distinguishing simultaneous roots from different components. Explicitly demonstrate that every enumerated forest is acyclic while its edge-marginal graph has a triangle.

Require all of the following:

1. Closed forms for one/two nodes; random nonuniform roots; fixed forbidden edges; disconnected and nearly disconnected graphs; identical/duplicate rows; unequal PID-like features at identical coordinates; wrapped azimuth; masks with holes and arbitrary padded poison in the new primitive; exact zero padding gradients.
2. Partition derivatives equal marginals; root Hessian equals the DPP covariance; PGF derivatives agree with count moments; edge-root conservation; symmetry; independent joint summation agrees with \(D\); the \(c\)-component bounds. Test common scaling \((w,q)\mapsto c(w,q)\), including primitive scales \(10^{\pm80}\) using log determinants, and separate edge/root scaling. Never exponentiate a huge partition to test it.
3. Independent enumeration gradients through log weights and the readout, plus parameter VJPs through normalized roots, alpha, geometry coefficients and all learned projections. Use positive-weight fixtures for entropy derivatives; fixed zero support has no claimed differentiable boundary. Require FP64 forward rtol/atol \(10^{-8}/10^{-10}\), gradient \(10^{-7}/10^{-9}\), gradcheck epsilon \(10^{-6}\), rtol/atol \(10^{-3}/10^{-5}\), and directional checks at \(10^{-4},10^{-5},10^{-6}\). Repeated Laplacian eigenvalues must be harmless because no eigenvectors are differentiated.
4. At lengths 1/2/3/7/17/63/64/65/97/128, test permutations, duplicates, maximum/minimum legal alpha and nonuniform roots, uniform graphs, root collapse limits and high multiplicity. Compare eager/checkpointed values, gradients, health and two outstanding forward graphs before backward; verify exception cleanup and no matrix/state leakage.
5. Fresh zero-head native identity in FP32 and actual CUDA AMP: exact native initialization, RNG/trimmer/call counts and other buffers; one trim/embed/pair/native-fc call, eight particle and two class calls. Candidate logits intentionally remain FP32 when native AMP logits are FP16; validate this dtype distinction before comparing FP32 copies. Use existing forward rtol/atol \(10^{-5}/10^{-6}\), gradient \(10^{-4}/10^{-5}\). Only registered post-forward BN running statistics receive the [existing typed FP32 exception](NATIVE_IDENTITY_CORRECTION.md): \(10^{-6}+10^{-5}|\mathrm{reference}|\); all initial state and other buffers remain exact.
6. Set the residual output and all native State-EV outputs nonzero in **disposable probes**. Compare an independent head reference and complete-model FP32/AMP gradients. Require all 23 new tensors, all 32 native State-EV parameter tensors, all eight layerwise bias heads and retained native blocks/classifier to receive finite nonzero route gradients on deliberately asymmetric fixtures. FP32 active forward rtol/atol \(2\times10^{-4}/2\times10^{-5}\), gradients \(10^{-3}/2\times10^{-4}\); AMP forward \(2\times10^{-3}/2\times10^{-3}\), gradients \(10^{-2}/10^{-3}\). Primitive FP64 tests remain much stricter. Compare mixed-core calculations on the same rounded projected inputs; do not confuse AMP rounding with a matrix-identity error.
7. Run actual fresh Ranger and native scaler on a fixed separable synthetic batch, beginning with the zero head. Require 16 successful steps within 64 attempts, lower mean CE over the final four successes than the first four, and a recorded nonzero update to every intended new tensor and retained State-EV branch across the probe. This is a wiring/trainability test, not a performance estimate or warm start. Explicit injected AMP overflow must skip optimizer/Lookahead, advance the attempted clock and update the scaler correctly.

Fault injection must reject negative/NaN weights, bad masks, empty jets, altered dimensions, invalid roots, non-SPD matrices, corrupted symmetry, deliberately wrong root joints, double-counted entropy edges, forgotten dummy-root masking and label-dependent routing. Require proof that no bad forest result reaches an optimizer or healthy classification output. Negative tests are part of admission, not merely diagnostics printed after a failure.

## 8. Decisive controls and interpretation

These are **separately authorized full trainings**, not queued by the primary pipeline. Cheap oracle comparisons may run during preparation.

**Dependence-off control.** Keep the same trainable parameters, learned W/q/alpha, exact factorization, edge/root marginals, root-assignment and local messages, node encoder, pooling, native context, residual gate and readout widths. Replace only the explicitly dependent statistics by the independent Bernoulli family with those same edge/root marginals:

\[
 J^{\rm ind}_{ij}=p_ip_j\ (i\ne j),\quad
 V^{\rm ind}=\sum_i p_i(1-p_i),\quad
 D^{\rm ind}=m^2-\sum_i p_i^2,
\]

\[
 C_f^{\rm ind}=f^TJ^{\rm ind}f/(D^{\rm ind}+1),\quad
 H^{\rm ind}=\sum_{i<j}h(e_{ij})+\sum_i h(p_i),
\]

where \(h(p)=-p\log p-(1-p)\log(1-p)\) has continuous endpoint value zero. Replace the support scalar by \(D^{\rm ind}/(D^{\rm ind}+1)\); retain \(m/n\), root effective support, n and every marginal message. Use the same \(n\) and \(H_{\max}\) normalization, without fitting a calibration. The independent entropy may exceed normalized value 1 because that family includes cyclic and root-incompatible graphs. Record the distribution/scaling difference; do not clip it or assert equal feature calibration. Invalid probabilities outside the logarithm domain fail; singleton/fixed endpoints use explicit continuous branches.

Keep underlying forest-marginal numerical checks mandatory. Independent readout features need their own declared health bounds: \(0\le V^{\rm ind}\le n/4\), \(0\le D^{\rm ind}\le n(n-1)\), and \(0\le H^{\rm ind}\le[n+n(n-1)/2]\log2\), with the same roundoff policy. Do not incorrectly apply the forest entropy upper bound to an independent-family input or loosen the primary candidate's health rules.

This control isolates selected explicit dependence summaries **conditional on an unchanged marginal pathway**, at identical learned capacity. It does not remove all compatibility information: the marginals themselves still come from a forest distribution. It also changes feature ranges and contraction work. Report those differences and gradient/activation scales. A win would support usefulness of the chosen dependent readout, not exploitation of every connectivity uncertainty or a proof about physical ancestry.

**Ordinary diffusion control.** Retain learned graph construction and \(Uv\) only. Encode \([v,Uv]\), width 64, through \(64\to64\to32\); use its unweighted mean, native context of width 32 and the same multiplicity scalar, width 65, through \(65\to128\to10\). Remove joint projection, root-weighted pooling, edge/root-evidence message and all probability/entropy/count features. Alpha and q still affect diffusion. Solve for the 32 value right-hand sides instead of constructing full K; this is legitimately cheaper, and that cost difference must be measured. Added/total parameters are 31,380 / 2,358,842. A capacity-matched variant or fresh control requires additional authorization. Do not label comparison with this smaller control as perfectly isolating statistical dependence.

A primary-versus-State-EV improvement without these controls establishes only a useful addition. Agreement with the independent control would weaken the dependence hypothesis even if both improve scores. A completed matched GH200 reference can be reused after the contract audit. If none exists, qualify historical comparisons; do not quietly launch another full control. Additional seeds are needed for reproducibility claims, not inferred from 50 correlated checks.

The principal scientific risks and diagnostic responses are:

| Risk | Evidence to retain and interpretation |
| --- | --- |
| Wrong structural prior | Acyclic observed-constituent association may be unrelated to useful jet organization. Root counts are not a count of physical prongs; compare the full rejection vector rather than choosing a favorable channel. |
| One-root or singleton collapse | Record m/n, variance, entropy, D support, root effective support and alpha distributions in bounded aggregate diagnostics. Strong-edge one-root limits can retain substantial tree entropy. Do not add a balancing/entropy auxiliary loss or tune alpha against validation after observing collapse. |
| Multiplicity or displacement shortcuts | Counts and processed impact contrasts may dominate while contextual configuration is unused. Preserve n explicitly so this behavior is visible; examine authorized validation aggregates only after freezing the analysis. No inferred physical calibration follows from a useful contrast. |
| Readout adds capacity but not useful dependence | Ordinary contextual pooling can explain gains. The dependence-off control is the central test; the diffusion control and any later capacity match qualify stronger claims. |
| Bounded potentials are too rigid | Root ratios are limited and all learned graphs are connected. Floors protect numerical conditioning but restrict structural separation. A changed floor, sparse support or graph bank is a new declared design, not an unreported runtime correction. |
| Exact inference is too expensive | Small parameter overhead can conceal dense FP64 health/factorization/backward costs. Failed measured admission is an engineering finding about this execution, not a negative classification result. |

Tiny duplicates remain separate evidence, and no energy gate automatically removes soft tracks. Conversely, neither unweighted participation nor a positive affinity floor guarantees that useful displacement evidence will survive learned pooling. This is a trainable hypothesis with an explicit native residual safeguard, not a guarantee supplied by the forest theorem.

## 9. Repository integration and implementation sequence

Inspected checkout: `aa346970fcdc2661eb47effbcc424e6be5d69285`, plus the current untracked research documents. No applicable `AGENTS.md` was found in the inspected repository/instruction scope. Existing source and campaigns must remain unchanged. The following are **proposed new files**, not files created by this task:

| Proposed location | Responsibility / reusable source |
| --- | --- |
| `part_ev_latent_forest/config.py`, `protocol.py` | Torch-free immutable science, exact recipe, counts, typed tolerances, owned paths, source/evidence hashes. Reuse audited fullscale recipe values, not its legacy multi-arm/three-seed task defaults. |
| `potentials.py`, `inference.py`, `readout.py` | Pure masked weight construction; weighted-root Cholesky identities and health; compact explicit summaries. Interfaces carry named shapes/dtypes and prohibit class/label inputs. |
| `head.py`, `model.py` | Head and single-native-forward wrapper. Follow [class-template model](../part_ev_class_template/model.py), adapting its wrapper to pass post-trim features along with H/z/mask. Preserve State-EV initialization and `finally` pair/state-cache cleanup. |
| `oracle.py`, `verification.py`, `precision.py`, `observations.py` | Independent enumeration, closed forms, active parameter checks, observed FP16/FP32/FP64 boundaries and bounded detached telemetry. No production import of oracle machinery. |
| `runtime.py`, `engine.py`, `restart.py`, `retention.py`, `metrics.py` | Candidate-only native Ranger steps, transactional checks, full-state continuation, bounded ownership and global metrics. Adapt the hardened class-template/covariance patterns to forest-specific schemas. |
| `benchmark.py`, `evidence.py`, `submission.py`, `status.py` | Actual GH200 probes, independently reconstructed admission, immutable source, durable submissions, full-completion gate and resumable evaluation. |
| `scripts/run_part_ev_latent_forest.py`, `scripts/submit_part_ev_latent_forest.py` | Phase entry points, read-only plan/review/status and exactly one candidate production task. |
| `sbatch/run_part_ev_latent_forest.sh`, `sbatch/submit_part_ev_latent_forest.sh` | Tigris wrappers, proper child exit/signal handling and frozen imports. |
| `tests/test_part_ev_latent_forest_*.py`, package `README.md` | Math, masking, model/precision, learning, restart/transactions, metrics, retention, evidence and fake-Slurm suites; later measured operational instructions. |

Use task `LATENT_FOREST_CONNECTIVITY_STATE_EV_LAYERWISE`, architecture `forest`, seed 101, and fresh outputs under `checkpoints/part_ev_latent_forest/<unique-run>/`. No old output is a donor or writable destination.

The public model keeps the four native input tensors and returns FP32 `[B,10]` logits. The head accepts `(H,z,processed_features,valid)` and returns `(correction, detached_health)`; the pure core never accepts labels. A diagnostic-only inference interface can return matrices for tiny probes, but the production head retains only current-forward tensors. Do not persist matrices or expose them as per-event output artifacts.

Reuse [fullscale optimizer](../part_ev_fullscale/optimizer.py), [loader](../part_ev_fullscale/data.py), [checkpoint primitives](../part_ev_fullscale/checkpoint.py), [precision context](../part_ev_screen/precision.py), [finite loader](../part_ev_screen/data.py) and [global metrics](../part_ev_fullscale/metrics.py) after verifying dependency closure. The class-template [engine](../part_ev_class_template/engine.py), [retention](../part_ev_class_template/retention.py), [evidence](../part_ev_class_template/evidence.py), [submission](../part_ev_class_template/submission.py) and their restart/launcher/metric tests provide patterns, not forest admission certificates. Grammar's immutable intermediate ownership and independent-oracle discipline are useful; its C++ scaffold, pinned staging, rake/compress and asynchronous worker are unnecessary here. Covariance's finite Newton–Schulz square root is not our solver.

Respect documented corrections: portable narrow attention-source recognition in [transport compatibility recovery](../part_ev_transport/COMPATIBILITY_RECOVERY.md); typed BN identity; intentional output dtypes; CPU phases without GPU warning signals; preserved allocation GPU visibility; transactional selection and owned temp cleanup. Do not transfer the [SPORC covariance continuation exception](../part_ev_readouts_sporc/COVARIANCE_CONTINUATION_POLICY.md) wholesale to Tigris. Its unresolved fresh-run optimizer-moment differences remain unresolved.

Implementation order is fixed by evidence dependencies: (1) freeze science/schema and enumeration; (2) pure FP64 potentials/inference/readout plus gradients; (3) mixed-precision head and native identity/active-learning integration, with actual remote cases explicitly pending; (4) complete restart and transactional/completion/evaluation rejection tests; (5) source/evidence/storage/submission system, including initially dependent dispatch. Applicable local verification through step 5 establishes S1 benchmark queue-ready software. Step (6), under later execution authorization, begins with S2 remote submission preflight and initial pipeline submission; queued preparation/GH200 benchmark then produce S3 production-admission evidence. Summary and the already-queued dispatcher independently reconstruct that evidence before automatically submitting one candidate production chain, without another manual command. S4 actual full training gates evaluation; S5 complete matching evaluation artifacts gate completed reporting. Same-math optimizations require renewed independent values, gradients, restart and cost evidence.

## 10. Locked training and reporting

Use official 100M train and 5M validation pools with unchanged YAML, authorized input information, retention, native preprocessing, wrapped padding and continuous streams. Fresh seed 101, one GH200, local/global batch 512, 1,000,000 **attempted** updates, 50 validation checks after every 20,000 attempts, each covering 1,280,000 events/2,500 full batches. Maintain separate uninterrupted train and validation iterators with two workers, fetch_step 0.01, epoch 0, unchanged shuffling/drop-last/prefetch and private-generator initialization, and disabled asynchronous Weaver reads. Strict file/count failures stop the stream. Use native single-GPU BatchNorm, with TF32 and cuDNN benchmarking disabled. No model calls or optimization occur during loader replay.

Ranger remains Weaver RAdam betas (0.95, 0.999), epsilon 1e-5, weight decay 0 plus Lookahead k=6 successful optimizer steps, alpha=0.5. LR starts at 1e-3, multiplies by `0.01**(1/15)` at reporting epochs 35 through 49, first zero-indexed attempted update 700,000, ending at 1e-5. AMP skips advance the attempted schedule and data cursor but not Lookahead. No clipping, warmup, parameter-group LR changes, early stopping, auxiliary losses, pretraining, augmentation or extra exposure. CE alone trains the final ten logits. Benchmark states are disposable; production reconstructs fresh seed 101.

Select highest streaming validation accuracy, first exact tie. All final metrics use that one checkpoint. Full balanced 5M evaluation is overlapping validation, not independent test. Report accuracy, CE, confusion and class-wise accuracy, macro OVO and OVR AUC with names, and the complete rejection vector using signal logit minus QCD logit. Main targets: R50 for Hbb/Hcc/Hgg/H4q/Zqq/Wqq/Tbqq, R99 for Hqql, R99.5 for Tbl. Predeclare native supplementary R30 for the first seven identically across comparisons. Use global population metrics, ceil-based signal thresholds and inclusive ties; retain accepted counts, achieved efficiencies and conditional binomial intervals. Zero accepted QCD has no precisely measured infinite rejection. State that threshold and training-seed uncertainty are not included by counting intervals.

The historical official-test use remains disclosed; do not claim globally pristine independence. Neither preparation, benchmark, production nor reporting may inventory/open independent-test payloads. Any eventual independent-test evaluation requires separate frozen authority after research choices are complete.

## 11. Full continuation, transactions and bounded storage

### Complete state and replay

Save model parameters and buffers, named module training flags, native AMP flag, trimmer counters, full Ranger state including ordered RAdam moments/steps and its ten-entry cache, Lookahead slow weights/counter, complete GradScaler growth state, Python/NumPy/CPU/CUDA RNG, private train/validation generators and worker/shard/file authority. Save attempted/successful/skipped counters, LR position, consumed stream cursors, validation phase, committed check history, selected-check references, health state and source/environment/data identities. Forest inference is stateless; no matrix cache is a continuation substitute.

Reconstruct each continuous loader from its original epoch-0 seed and original file ordering; replay consumed batches without forward/backward/optimizer calls, verify private-generator state and next-input fingerprints, then restore saved global RNG/modes. A fingerprint peek must retain that batch for the next attempted update rather than discard it or advance the committed cursor. Prefetch/worker behavior must match the real two-worker ROOT stream, not a synthetic iterator assumption. Repeated replay is I/O, never additional optimization or permission to reset the LR. Resume a complete restart, never selected inference weights.

At a check boundary, atomically publish a complete pre-validation `validation_pending` generation, including the pre-check validation cursor. Run the check, write authenticated metric and any improved selected weights, then publish a restart pointer committing the post-validation cursor, check history and selection together. Interrupted/uncommitted validation restarts from that pre-check state. Orphan files do not advance cursors or selection. Training cannot resume past a missing check. The last check at 1M attempts must commit before completion.

Serialization/immediate disk or memory restoration is exact for **all** fields, including observational health. Later recomputed trajectories have separate requirements: model, floating optimizer and slow tensors satisfy
\( |\Delta|\le\min(10^{-4},10^{-5}+10^{-4}|\mathrm{reference}|)\);
CE satisfies \( |\Delta|\le\min(2\times10^{-4},10^{-4}+10^{-5}|\mathrm{reference}|)\).
Types, shapes, parameter ordering, integer/cache steps, RNG/private generators, modes, scaler, skips, LR and stream cursors remain exact. Floating RAdam cache values receive the declared numerical bound; cache step keys remain exact. No global comparator relaxation is permitted.

Define a new forest-specific observational schema before implementation: exact `events`, `singletons`, `valid_nodes`, `valid_pairs`, method/precision and failure counts; independently validated recomputed ranges/extrema for alpha/q, probabilities, mean/variance/entropy/D, feature bounds, skew and solve/conservation residuals. Raw observations and every trajectory difference are retained, while both trajectories must independently satisfy every health bound. These explicitly listed recomputed extrema are not serialized state equality requirements; optimizer and trimmer counters never enter this exception. Unknown/missing fields fail. This declared Tigris forest policy is justified by recomputation of bounded floating arithmetic, not borrowed authority from SPORC. Any out-of-bound optimizer finding blocks admission.

Test populated seven-update continuation across a diagnostic validation boundary, repeat-from-identical-state and disk-resume trajectories, real CUDA overflow, real train/validation ROOT replay, and fault injection before/after payload, metric, selection, pointer and completion publication. Probe intervals may be shortened only under a separate diagnostic schema and cannot initialize production or change its 20k checks.

### Retention and evaluation

Keep two complete restart generations, one temporary generation, selected weights referenced by either retained generation, and one final byte-identical selected deployment copy. Publish payloads/checksums with fsync/atomic rename, then an authenticated pointer. Cleanup only known owned filenames under a canonical verified output and writer lock; symlinks, unknown files and foreign campaigns receive no deletion credit. Corrupt latest state requires explicit audited previous-generation recovery, not silent fallback. No ROOT duplication, event activations, matrices or forest archives.

With \(P=2,383,690\), conservative initial headroom is

\[
 4(8P+2\,\mathrm{MiB})+3(24P+16\,\mathrm{MiB})
 +5{,}000{,}000\times48+256\,\mathrm{MiB}+64\,\mathrm{MiB}
 +2\,\mathrm{GiB}+256\,\mathrm{MiB}+4\,\mathrm{GiB}
 \simeq7.072\,\mathrm{GiB}.
\]

Terms cover selected/deployment/temp allowances, restart generations, FP32 ten-logit plus int64-label predictions, bounded logs/reports, disposable probes, immutable source and reserve. Measure actual initialized and populated serialization sizes, temporary coexistence, filesystem quota and remaining obligations; increase the declared requirement if these exceed the formula. It is not a guarantee about unrelated storage.

Final evaluation writes one atomic prediction chunk per prepared 100k validation file, with selected-checkpoint/source/environment/file identity and checksum. Verify all 50 files, 5M events and 500k per class. Resume only authenticated completed chunks from the same checkpoint; corrupt/missing chunks are recomputed without training. Reduce global metrics in an isolated CPU child, process exit on failure, with a measured peak ≤8 GiB inside a proposed 16 GiB report allocation. Reports include failed/missing evidence and return nonzero rather than inventing successful results.

## 12. Measured feasibility and runtime accounting

At B=512/N=128, **one** dense FP64 matrix is 64 MiB. Several matrices, descriptor chunks, Cholesky/solve workspaces, backward intermediates, outputs and native activations coexist. A small matrix size alone says nothing about peak or throughput. All edge-pair dependence would require about 252 GiB even for one scalar FP64 value per edge pair across this batch; it is explicitly prohibited. Our root-pair J is only \(N^2\).

Affinity construction is \(O(BN^2\times16)\) plus processed geometry; Cholesky and identity solve are \(O(BN^3)\); marginal values cost \(O(BN^2\times32)\), joint contractions \(O(BN^2\times16+BN\times16^2)\). Rough leading forward factor/solve arithmetic is \((1/3+2)N^3\) operations per jet, about 2.5 billion operations for the batch before other work. The full detached \(TK-I\) health product adds roughly \(2BN^3\), another 2.1 billion. Checkpoint recomputation repeats the core, including health; backward adds triangular-solve/matrix-product work. These are rough algebraic counts, **not measured FLOPs, speed or complete forward/backward cost**.

Target the existing Linux aarch64 interpreter `/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python`, repository `/home/ryreu/atlas/Fresh_check`, one Tigris GH200, 12 CPUs/128 GiB host, four Torch threads and two loader workers. Verify actual versions, loaded libraries, Weaver 0.4.17/native source compatibility and live account/partition/QoS later. Do not install packages or create a SPORC port by default.

Disposable benchmark requirements, for fresh control and candidate separately, are:

- Same first real training-input hash; 20 settling plus 4,200 measured actual batch-512 attempts, windows 1000/1000/1000/1000/200. Record every attempt, skip, loss, LR, scale and successful Lookahead position. Measured skips must be <5%; settled correctness/learning probes require their specified successes.
- Full-length batch-512/N=128 active-head backward: 10 settling plus 40 attempts, ordinary, duplicate/saturated-geometry and legal extreme-root/alpha fixtures. No padding shortcut or shortened native path. Measure transient CUDA allocated **and reserved** peaks and process-tree/cgroup host peaks, including serialization/replay; both ≤90% of actual allocated capacity, zero OOM events. Four settled post-free live-allocation samples may grow ≤64 MiB; they supplement rather than replace transient peaks.
- Observed FP16/FP32/FP64 operations, checkpoint recomputation, synchronized core/factor/solve/joint/backward timings, native timing and end-to-end wall time. Include mandatory health work. Profiler stages can overlap and cannot be blindly summed or subtracted.
- 128k streaming validation, one complete finite 100k file, FP32 batch-256 inference with 10 warmup +20 active batches and batch-512 inference with 1+3, batch-one latency with 10+100, all including complete native/forest computation. Publish CPU-wall end-to-end throughput and separately labeled resident CUDA-event latency.
- Worst of three populated restart saves/loads and selected-weight writes, actual temporary/peak bytes, cold startup from process entry, real replay-only throughput over settled windows and both streams, and isolated synthetic 5M metric reduction with actual implementation/host peak. Synthetic prediction arrays are metric stress, not a JetClass result.

Use the slowest measured real timing window, not a favorable mean. Let \(\tau_a\) be the maximum of that seconds/attempt and full-length-128 seconds/attempt plus measured real loader fetch; \(\tau_v\) is measured 128k validation time. Let \(\tau_r,\tau_s\) be worst restart and selected-write times, and \(\tau_c\) cold startup. With \(m\) continuation boundaries, bound training cost by

\[
 T_{\rm train}=1.30\left[10^6\tau_a+500\tau_v
 +(1105+3m)\tau_r+51\tau_s+(m+1)\tau_c
 +\sum_{j=1}^{m}T_{{\rm replay},j}+T_{\rm audits}\right].
\]

The restart allowance covers 1000 periodic saves, pre/post commits for 50 validations and startup/final overhead; extra boundary saves are explicit. Project growing replay prefixes for **both** streams from measured replay I/O, including interrupted-validation replay allowances. Include inference, chunk writes, final metrics, authentication and report startup in a separately margined evaluation estimate. Record queue delays and unmeasured filesystem variability as uncertainties, not throughput.

Separate this full scientific cost from any allocation walltime. Prefer one allocation only if its complete margined request fits verified live limits and reviewed cost authority. Historical 480h training/24h evaluation ceilings are proposed review ceilings from nearby pipelines, not established Tigris limits or automatic authorization. Never clamp a larger estimate to them.

If live allocations are shorter, admit a **predeclared finite serial chain with at most eight continuations**, after the complete-state tests pass. Each allocation includes measured cold/replay, useful work, the worst save and at least 900s shutdown reserve. Prequeue successors with `afterany`; they proceed only after an authenticated controlled checkpoint-stop exit 75 in the predeclared allocation-deadline window, or verify completion and no-op. Require matching owned scheduler/accounting evidence; cancellation, OOM, node failure, any other exit, missing commit or unknown predecessor blocks for review. One chain shares one task/attempt clock; there is no second fresh training root, unbounded requeue or concurrent writer. Gate evaluation after the final allowed slot and independently require the full budget, never Slurm success alone. If the bounded chain cannot fit the projected full cost, report infeasibility; do not reduce batch, constituents, native blocks, precision, summaries or attempts to fit.

## 13. Automatic pipeline, authority and failure handling

### Milestones and gate timing

These are distinct milestones; completing an earlier one does not assert evidence from a later stage.

| Stage | Milestone and required evidence | Action blocked by missing or failed requirements |
| --- | --- | --- |
| S1 | **Benchmark queue-ready software:** candidate and pipeline implemented; applicable local mathematical, gradient, learning, checkpoint, transaction, source-closure and submission tests pass. Remote-only checks are implemented as substantive gates and explicitly pending. The completion/evaluation gate software must reject incomplete or forged fixtures. | Declaring the software ready to queue its benchmark; no GH200 benchmark run is required to reach S1. |
| S2 | **Remote submission preflight:** before submitting the initial pipeline, verify the actual environment/source compatibility, storage, account/partition/QoS and feasibility of its initial job requests. | Initial pipeline submission. This does not establish benchmark-derived full-training/evaluation feasibility. |
| S3 | **Production admission:** actual queued preparation and GH200 benchmark pass all required correctness, numerical-health, memory, restart and measured-runtime gates. Summary and the already-queued dispatcher independently authenticate and reconstruct the evidence and production requests. | Automatic submission of the one candidate production chain. Missing or failed benchmark admission still blocks production. |
| S4 | **Training completion and evaluation eligibility:** after production, authenticate all 1,000,000 attempted updates, 50 committed validation checks, complete continuation bookkeeping and the selected checkpoint. | Final evaluation; passing software tests of this gate at S1/S3 is not actual training completion. |
| S5 | **Evaluation completion and reporting:** authenticate the complete required evaluation population and prediction chunks bound to the matching selected checkpoint before publishing completed final results. | Completed final-result reporting. Failure/status reports may still describe incomplete work. |

Local tests establish S1 evidence only for the execution they exercise; actual ROOT/GH200 instances remain mandatory at S3. Source/environment/storage/request identities are rechecked at their existing later boundaries. S4/S5 gate implementations and failure tests are verified before production, but the actual full-training and final-evaluation artifacts cannot be required at S3.

After S1 software verification and S2 remote submission preflight, the later reviewed `pipeline` operation must initially queue

```text
CPU preparation -> GH200 benchmark -> CPU authenticated summary
                                      -> already-queued CPU dispatch
                                         -> one fresh candidate train chain
                                            -> CPU full-completion gate
                                               -> GH200 evaluation -> CPU report
```

Summary uses `afterany` on benchmark so failures can be reported, but returns nonzero on missing/failed S3 pre-production admission. Dispatch uses `afterok` on summary. All stages use a dependency-complete **committed immutable source archive**, with package/import/YAML/native helper hashes and actual environment/data/launch identity. Test it from an isolated directory with the live checkout unavailable; source hash lists alone do not prove closure. New source dependencies must enter the archive. No worker imports mutable checkout code.

At S3 production admission, summary reconstructs every applicable pre-production gate from schema-validated authenticated raw evidence tied to that source, environment, device, data, science and run. Dispatch independently repeats the reconstruction and raw hashes, verifies actual owned Slurm allocation/job identity, storage and live limits, then submits exactly one fresh seed-101 candidate chain automatically. A saved `passed:true`, benchmark `COMPLETED`, synthetic controller fixture or another campaign's numerical proof cannot authorize it. Benchmark-only mode has no automatic production authority.

Use canonical owned output paths, nonblocking campaign/dispatch locks and durable intent records **before** each `sbatch`. Parse its acknowledged job identity strictly. An ambiguous return/timeout becomes `unknown`, blocks retries and requires reviewed reconciliation against owned scheduler/accounting records, matching user/account/output/phase/dependency/source/request. Do not assume no acknowledgement means no job. Duplicate dispatch is idempotent. Known partial chains queue only missing tails after reconciliation, never another train root. No automatic cancellation or modification of existing campaigns.

After production, the S4 completion gate authenticates the complete restart, 1M attempts, 50 committed 20k checks, 1M train and 125k validation batches, success+skip accounting, scheduled LR, first-best selection, selected-byte identity and absence of pending validation. It must reject a timeout checkpoint, early clean exit or copied completion JSON. The gate can run after a failed/partial training slot for diagnostics but exits nonzero unless all substantive completion requirements pass. Pre-production software tests verify rejection behavior; they do not require a completed production run. At S5, authenticate the complete required evaluation population and all prediction chunks against the matching selected-checkpoint identity before publishing completed final results.

Submission environment removes inherited rank/world/master/NCCL/SBATCH/allocator/TF32 override variables and sets frozen PYTHONPATH. GPU workers preserve **Slurm's** CUDA_VISIBLE_DEVICES; CPU phases hide CUDA and receive no GPU warning signals. Shell wrappers wait through signal interruptions and return the actual child exit. GPU warning signals request a safe full-state checkpoint only. The dispatcher cannot add an implicit full control or inherit legacy paired/three-seed defaults.

Initial proposed phase ceilings are preparation 120min, benchmark 330min with an internal 300min deadline, summary 15min, dispatch 30min, completion gate 30min and report 60min, all checked against live limits. Benchmark timeout is failed admission, not partial evidence. Resources and phase/schema inventories must include the new CPU completion gate and any continuation slots explicitly rather than relying on an old launcher's phase list. Preparation uses 8 CPUs/64 GiB; summary and dispatch use 2 CPUs/4 GiB; completion uses 8 CPUs/64 GiB to authenticate complete CPU checkpoint state; report uses 8 CPUs/16 GiB. All CPU jobs hide CUDA. Measured needs can increase a declared request before admission, never silently exceed it.

## 14. Stage-specific admission matrix and benchmark queue readiness

Every requirement is mandatory at its listed stage (S1–S5 above), and blocks the action named in that row. Applicable local tests establish S1 software verification; actual ROOT/GH200 evidence remains pending until S3. Summary and dispatch reconstruct S3 production admission and required pre-production software proofs. Actual S4 training completion and S5 evaluation completeness are later gates, not requirements to begin production.

| Gate | Required substantive evidence | Checked at / action blocked | Blocking examples |
| --- | --- | --- | --- |
| Science/source/environment | Frozen single task, recipe, counts, dependency closure, native source/Weaver verification, actual aarch64 environment | S1 local specification/closure → benchmark queue readiness; S2 actual runtime/source → initial submission; S3 prepared authority → production | Dirty executable source, wrong inputs, unsupported native arithmetic, missing imports |
| Exact forest mathematics | Independent enumeration/closed forms and all marginals/joints/U/counts/entropy/readout identities | S1 applicable local oracles → benchmark queue readiness; S3 required preparation/benchmark evidence → production | Uniform-root-only test, wrong joint meaning, missing root choices |
| Gradients | Enumeration/autograd/directional agreement, positive support semantics, all new/native routes active | S1 local gradient tests → benchmark queue readiness; S3 actual GH200 active gradients → production | Detached solve, inactive intended tensor, zero-head-only proof |
| Mask/symmetry/limits | Holes, wrapped padding, permutation, duplicates, disconnected/zero-edge/extreme-scale fixtures | S1 local cases → benchmark queue readiness; S3 required preparation/benchmark cases → production | Dummy roots, invalid-row gradients, double entropy edge count |
| Precision/native identity | Actual dtype inventory, one native pass, FP32 and CUDA AMP values/gradients/state | S1 local native identity/precision → benchmark queue readiness; S3 actual GH200 AMP/identity → production | Head silently FP32 everywhere, altered native BN/trimming, untyped output mismatch |
| Numerical health | Per-forward full-batch residuals, probability/count/entropy bounds and rejected injected failures | S1 local identities/failure tests → benchmark queue readiness; S3 actual full-batch GH200 health → production | Clipping invalid variance, jitter rescue, native-only fallback |
| Learning | Actual Ranger/scaler successes, CE reduction and all intended updates | S1 local Ranger/scaler logic → benchmark queue readiness; S3 actual GH200 learning/scaler → production | Benchmark reused as production initialization, unaccounted skips |
| Restart/transactions | Exact immediate full state; bounded later tensors; exact RNG/cursors/scaler; real ROOT continuation and validation fault recovery | S1 local restore/transaction tests → benchmark queue readiness; S3 actual GPU/ROOT continuation → production | Inference-only resume, missing cache/slow weights, dropped check, waived moment difference |
| Memory/lifetimes | Batch 512/N=128 active backward and transient CUDA/host peaks, multiple graphs, freed-state stability | S1 applicable local lifetime tests → benchmark queue readiness; S3 actual GH200 transient peaks/lifetimes → production | Post-step-only sampling, native path shortened, OOM or retained matrices |
| Timing/I/O | Complete 4200 real attempts, max-length stress, validation, finite-file inference, checkpoint/replay/cold and 5M metrics | S3 complete measured timing/I/O and metric-processing stress evidence → production; actual final predictions are checked at S5 | Partial timing window, missing health/backward, parameter-count runtime estimate |
| Storage/retention | Populated bytes, quota/free headroom, two-generation/temp/selection/crash tests | S1 local retention/fault tests → benchmark queue readiness; S2 initial headroom → initial submission; S3 measured production storage → production | Unbounded histories, foreign deletion credit, insufficient temp space |
| Allocation/full cost | Unclamped margined full estimates and live test-only Slurm feasibility; verified bounded continuation if needed | S3 benchmark-derived full requests and continuation feasibility → production; S2 initial requests are checked separately below | Short allocation disguises incomplete science, endless requeue |
| Submission/authentication | Raw-evidence recomputation, initial dependent dispatch, fake-Slurm duplicates/unknowns/partial-tail tests | S1 fake-Slurm/raw-review tests → benchmark queue readiness; S3 actual allocation/evidence authentication → automatic production submission | Green summary trusted, ambiguous retry, extra train root |
| Completion/evaluation gate software | Tests reject incomplete or forged training records, mismatched selected checkpoints, partial/forged prediction chunks and invalid global metrics; completion/evaluation crash and recovery tests | S1 software verification → benchmark queue readiness; S3 authentication of required pre-production test evidence → production | A gate trusts a completion flag, accepts incomplete/forged fixtures or mixes checkpoint identities |
| Remote submission preflight | Actual environment/source compatibility, storage, account/partition/QoS and feasible initial pipeline job requests | S2, before initial submission → initial pipeline submission | Unsupported runtime, insufficient initial storage, invalid account/resources or infeasible initial requests; no benchmark-derived feasibility is inferred |
| Submission software | Local source-closure, initial dependency/dispatch, durable-intent, duplicate/unknown/partial-chain and failure tests | S1 software verification → benchmark queue readiness; S3 required submission-evidence authentication → production | Dispatch omitted from the initial pipeline, unsafe retry, duplicate train root or a green-summary bypass |
| Training completion / evaluation eligibility | Actual authoritative full 1,000,000 attempts, all 50 committed checks, complete optimizer/continuation/cursor bookkeeping and the single selected-checkpoint identity | S4, after production → final evaluation | Short/incomplete/forged run, missing check, incoherent continuation or selected provenance; Slurm success alone |
| Evaluation completion / reporting | Actual complete balanced 5M validation population, matching authenticated prediction chunks and selected checkpoint, global metrics/tie/rejection conventions | S5, after evaluation → publishing completed final results | Partial population, mismatched chunks/checkpoints, shard-average ROC or incomplete results presented as final; diagnostic failure reporting remains allowed |

**S1 benchmark queue-ready software** means the candidate and pipeline are implemented; applicable local math, gradient, learning, checkpoint, transaction, source-closure and submission/negative tests pass; shell syntax/read-only plan/status/review work without submissions; the frozen archive builds outside the checkout; and full-state, completion/evaluation rejection and fake-Slurm recovery tests pass. The initial-pipeline definition includes dependent dispatch, and every remote requirement is encoded as a substantive gate and explicitly pending. No GH200 benchmark has to have run, and live-request verification is a separate S2 milestone.

**S2 remote submission preflight** verifies actual environment/source compatibility, storage, account/partition/QoS and initial-request feasibility before later authorized submission. **S3 production admission** requires actual queued preparation/GH200 correctness, numerical-health, memory, restart and measured-runtime/full-request evidence, with the unchanged continuation/storage requirements, independently authenticated and reconstructed by summary and the already-queued dispatcher before automatic production submission. **S4** authenticates actual full training and selected checkpoint before evaluation; **S5** authenticates complete matching evaluation population/chunks before completed reporting. Testing S4/S5 gate rejection before production does not assert completed runs. Neither software readiness nor production admission establishes scientific success.

Remote-only checks remain: actual source/environment compatibility, GH200 FP64 batched Cholesky and backward behavior, observed AMP/recomputation, real two-worker ROOT cursor/model continuation, transient 512×128 memory, full end-to-end timing, filesystem quota/I/O and live account/partition/QoS. No such result is asserted by this plan.

The frozen primary experiment is one complete State-EV backbone plus one bounded weighted-root forest, exact differentiable Cholesky statistics, marginal contextual messages and an explicit dependence readout, with 56,228 added parameters and unchanged CE training. The open scientific questions are whether this artificial acyclicity prior matches useful jet evidence, whether learned roots avoid multiplicity shortcuts and collapse, whether the selected summaries add value beyond marginal mixing, and whether any gains survive a matched completed reference and separately authorized controls. Keep classification outcomes, numerical/engineering admission and uncertainty about untested mechanisms as separate findings.
