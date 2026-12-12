# Geometry, fields, graph matching and latent forests

Recorded 2026-12-11. Research recommendations, not finalized designs or implementation authorization. Read with the [handoff](ARCHITECTURE_RESEARCH_HANDOFF.md) and [locked contract](LOCKED_JETCLASS_COMPARISON_CONTRACT.md), which governs every comparison below.

The reference is full, noncompact, all-eight LW State-EV ParT: 2,327,462 parameters and contextual nonlinear messages, already capable of many-particle dependencies. Historical EV has positive completed evidence under another recipe. The favorable full-data State-EV validation comparison has execution confounds. Later prefixes are preliminary; missing final outcomes remain unknown. Admission failures establish engineering limitations, not failed scientific hypotheses. None establishes an accuracy ceiling or guarantees these proposals will improve rejection.

Treat these as four independent experiments, each targeting one Tigris GH200. Preserve official data/splits, all four native input tensors, preprocessing, masks, retention and continuous streams. Start fresh at seed 101; retain reference Ranger, its exact LR milestones, batch 512, 1,000,000 attempted updates and 50 checks of 1.28M events every 20,000 attempts. Keep CE-only training, native precision and contract selection/evaluation rules. No extra objectives, exposure, pretraining, augmentation, ensembles or test development. The official test release has historical use; new development access remains prohibited. Sensitive new reductions/solves may use declared FP32/FP64. Additional full controls, seeds and trained ablations require separate authorization. No proposed mechanism inherently requires a recipe exception.

## 1. Coupled scalar/four-vector replacement backbone

**Hypothesis and initial design.** Replace State-EV with an L-GATr-slim-style residual transformer, maintaining ordinary channels and learned four-vector banks throughout depth. Vector-channel mixing with coefficients shared across all four components, Minkowski contractions, scalar gates and joint attention let geometry evolve alongside particle descriptions. This addresses the inductive cost of encoding geometric relationships repeatedly into ordinary channels. Prefer the scalar/vector representation over full geometric algebra initially: higher tensor grades add cost without an established necessity here.

Preserve all processed detector features through ordinary channels with explicit coupling to the geometric route. Kinematic scalar inputs and displacement measurements are not automatically Lorentz invariants; impact parameters are not four-vectors. The complete detector-informed classifier has no blanket Lorentz-invariance guarantee. Unlike our [adaptive frames](../part_ev_reference_frames/README.md), this changes latent representations throughout the backbone.

These ingredients closely reproduce [L-GATr-slim](https://arxiv.org/html/2512.17011); this recommendation adds no established new operator beyond it. The contribution would initially be a controlled finding about geometric representations beyond a strong contextual pair-value reference. [Published comparisons](https://arxiv.org/html/2608.02735) motivate improved mass/prong discrimination, particularly Wqq, Zqq and Tbqq, but use different optimization. Benefits for displacement-dominated Hbb or leptonic channels are less certain.

**Risks and ablation.** Minkowski cancellation, near-null vectors and gating can destabilize FP16 training without warmup; detector shortcuts may make geometry redundant. Dense attention remains quadratic. Replace Minkowski contractions with Euclidean contractions at unchanged channel counts and connectivity to isolate the relativistic metric's contribution.

## 2. Particle–field neural operator

**Hypothesis and initial design.** Replace State-EV with repeated nonlinear exchange between retained constituent states and spatial field coefficients. Each stage lifts particle features into angular modes, applies factorized spectral filters, samples the field back at particle locations, then nonlinearly updates the individual residual states before lifting again. Preserve every constituent's feature route through classification. A single linear lift/filter/return is merely a spatial-kernel operator; repeated nonlinear exchange is the actual architectural hypothesis.

Recommend a nonuniform particle-to-mode computation without image binning or cropping, using periodic azimuthal modes and a nonperiodic pseudorapidity basis over the supplied input range. Keep phase information, separate energy-weighted and unweighted feature measures, and explicit multiplicity. This preserves useful soft tracks while controlling aggregation scale. Finite bandwidth can blur close constituents; basis boundaries and excessive cancellation remain architectural risks.

The proposed advantage is easier processing of extended spatial contrasts and multi-prong arrangements, potentially helping Hgg/H4q rejection while retaining PID/displacement evidence. Unlike our [multiscale hierarchy](MULTISCALE_LOCAL_GLOBAL_PLAN.md), there are no compulsory region assignments or pooled-region bottlenecks. The computation remains related to convolution; it does not acquire a new reasoning guarantee by using Fourier terminology.

[PCNO](https://arxiv.org/html/2501.14475) supplies direct point-cloud operator precedent. Jet images, [PHAT-JeT's spatial filtering](https://arxiv.org/html/2605.21789) and [wavelet jet morphology](https://arxiv.org/abs/2612.11950) limit novelty. The contribution would concern useful repeated exchange and constituent preservation beyond those alternatives. Cost scales with particles times retained modes, with backward/recomputation overhead; more modes can erase efficiency advantages. **Decisive ablation:** replace phase-preserving exchange with a phase-blind spectral-summary route of comparable capacity, retaining the particle route.

## 3. Relational graph-template matching

**Hypothesis and initial design.** Add one late classifier pathway alongside the complete State-EV reference. Use small learned class graphs, initially eight atoms plus bounded background slack per class. One shared soft correspondence must match both constituent features and relations between constituent pairs to template nodes and edges. If two particles match two atoms, their relationship must also agree. This tests configuration consistency beyond independently convincing clues, potentially helping H4q/Tbqq and heavy-flavour QCD look-alikes.

Retain contextual node features and source-mass floors from our [unary template implementation](../part_ev_class_template/head.py), but introduce bounded relation descriptors derived from available geometry and learned template relations. Prefer soft relational penalties over hard decay graphs to accommodate signal variation. All classes run on every jet. Differentiate a fixed finite entropic matching computation; its energy is internal computation, not an additional training loss.

[Fused Gromov–Wasserstein](https://arxiv.org/abs/1805.09114) already couples feature and structural matching, and [learned graph-template networks](https://arxiv.org/html/2205.15733) are direct classifier prior art. Neither matching nor learned relational templates is a new invention. The potential finding is whether shared node-and-relation correspondence improves our unary allocation mechanism.

**Risks and ablation.** Nonconvex optimization, symmetric/ambiguous correspondences, template collapse and excessive rigidity can defeat the hypothesis. Finite iterations do not certify a global optimum. Contracted squared-relation costs avoid a constituent-pair-by-template-pair tensor, but repeated solves and attached gradients may dominate runtime. Remove the relational matching term while preserving unary costs, masses, slack and readout; disclose inactive parameters and compute differences. This directly tests the added correspondence constraint.

## 4. Latent-forest connectivity pathway

**Hypothesis and initial design.** Add one late pathway alongside full State-EV, marginalizing rooted forests over all retained constituents using positive symmetric affinities and root weights. A determinant and linear solves yield exact distribution summaries. Unlike our [shower grammar](../part_ev_shower_grammar/README.md), connectivity itself varies rather than latent assignments on one fixed scaffold. This is constituent association, never true shower ancestry.

Strengthen the earlier discussion by specifying classifier inputs beyond marginal messages: normalized forest entropy, root-count variance, and feature-weighted joint root-inclusion summaries, alongside edge/root-weighted contextual evidence. Joint root inclusion measures whether two constituents can simultaneously represent distinct components under the distribution. These quantities expose selected dependencies and ambiguity that independent edge scores or an averaged diffusion message omit. They do not exploit every aspect of connectivity uncertainty, nor contain information beyond the learned weighted graph.

Individual forests are acyclic; their marginal graph can contain cycles. Averaging marginal messages alone neither retains acyclicity nor establishes an uncertainty benefit. Explicit joint summaries make that benefit testable, potentially distinguishing coherent multi-prong configurations from QCD look-alikes.

The [matrix-forest theorem](https://arxiv.org/abs/math/0602070), [determinantal root statistics](https://arxiv.org/abs/1310.1723), [structured attention](https://arxiv.org/abs/1705.09207) and [forest graph networks](https://arxiv.org/abs/2509.22100) are prior art. The contribution would be useful connectivity-dependence readout beyond diffusion and our fixed-scaffold reasoning.

**Risks and ablation.** Collapse toward singleton components or one tree, multiplicity shortcuts and an inappropriate acyclicity prior are serious risks. Positive root floors aid conditioning but restrict expressivity. Dense factorizations cost cubically in constituent count; joint root summaries avoid enumerating forests or all edge pairs. Replace joint inclusion by products of marginals, and count variance and entropy by their independent edge/root Bernoulli counterparts, retaining the identical marginal-message route. This isolates the proposed dependence information; capacity differences require disclosure.

## Recommended priorities

Material refinements are explicit L-GATr-slim attribution, repeated nonlinear field exchange, soft shared relational correspondence, and specified forest dependence summaries. All remain hypotheses. Candidate parameter totals, peak memory, throughput, inference latency and full-schedule hours are unmeasured; one-GH200 feasibility requires actual batch-512, length-128 evidence, including backward and recomputation. Published results establish no win under our recipe. Report the complete contract rejection vector from the same accuracy-selected checkpoint, with matched execution and uncertainty.

| Priority | Direction | Engineering confidence | Performance-improvement confidence |
| --- | --- | --- | --- |
| 1 | Scalar/four-vector replacement | Moderate–high | Moderate; strongest external support, limited architectural novelty |
| 2 | Particle–field replacement | Moderate–high | Low–moderate; broad representation change |
| 3 | Relational graph matching | Moderate | Low–moderate; direct consistency experiment |
| 4 | Latent forests | Moderate | Low; clearest remaining modelling risk |
