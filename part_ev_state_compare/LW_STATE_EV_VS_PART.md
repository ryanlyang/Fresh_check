# How layerwise State-EV improves on Particle Transformer

On the same **5 million JetClass validation jets**, our full layerwise State-EV model reached **86.27508% accuracy** against **86.08190%** for standard ParT. The gain of **0.19318 percentage points** amounts to **9,659 more correct classifications** and a **1.39% relative reduction in errors**. Background rejection improved for some signals and fell slightly for others.

The central idea is to let a pair of particles determine **what information they exchange** as well as **how strongly they attend to each other**. We compare the full, noncompact model against our own seed-101 ParT baseline. The validation sample includes jets used for checkpoint selection, so these scores measure development performance.

## What changes inside the model

Both models classify a jet into ten categories using up to 128 constituents. Each particle has 17 processed features covering kinematics, charge, particle identity and tracking information. The models also receive four-momenta and a mask identifying real constituents. Both use the [same preprocessing](../particle_transformer/data/JetClass/JetClass_full.yaml), eight 128-channel particle blocks with eight attention heads each, and two class-attention blocks that collect the particle information into a single jet representation.

### Standard ParT uses pair physics to set attention weights

For each particle pair, [ParT](https://proceedings.mlr.press/v162/qu22b/qu22b.pdf#page=5) computes four log-transformed quantities from the four-momenta. They describe angular separation, relative transverse momentum, momentum sharing and pair mass squared. A shared network encodes them into a 64-channel pair representation, then produces one bias per attention head. All eight blocks reuse these biases.

Suppose particle **i** receives information from particle **j**. Each particle's *state* is the vector the network has learned to describe it at this layer. ParT adds the pair bias to a score computed from both states, then normalizes the scores across senders. Within a head, **j** supplies the same value vector to every receiver. Each receiver can assign it a different weight.

That distinction matters when several particles have similar values. In the limiting case where all values are identical, any normalized weighted average returns that same vector. Even very different patterns of attention can then give the same output. A direct path for pair information gives the network another way to distinguish those patterns.

### LW State-EV makes three changes in every particle block

1. **EdgeValue (EV) transmits the relation.** Each head uses its attention weights to average the 64-channel pair representations for each receiver. A learned projection adds that information to the ordinary particle values. The receiver can now retain information about the separations and momentum sharing of the particles it attended to.
2. **State makes the message depend on both particles.** Each block projects the normalized receiver state, sender state and pair representation to 32 channels. It combines them before averaging, so a relation can mean different things depending on the particles involved. Separate receiver and sender projections allow different messages in opposite directions even for symmetric pair kinematics.
3. **Layerwise (LW) gives each block its own pair biases.** The eight blocks share the 64-channel pair encoder. Each has its own final mapping to eight attention biases. These mappings start as identical copies and can specialize during training. Early blocks could emphasize nearby tracks while later blocks connect groups of particles across the jet.

For one head, the three contributions combine before the usual attention output projection.

$$
\begin{aligned}
m_i &= \sum_j a_{ij}\big(\underbrace{v_j}_{\text{ParT}} +
\underbrace{U e_{ij}}_{\text{EV}} + \underbrace{W r_{ij}}_{\text{State}}\big),\\
r_{ij} &= \mathrm{GELU}\!\left(\mathrm{LayerNorm}
\left(g_{ij}+p_i+q_j+p_i\odot q_j\right)\right).
\end{aligned}
$$

Here $v_j$ is the ordinary ParT value and $e_{ij}$ is the shared pair representation. The 32-channel projections $g_{ij},p_i,q_j$ describe the pair, receiver and sender. The elementwise product lets one particle modulate the other's contribution. Each head learns projections $U$ and $W$ into its 16 value channels. All three terms share the same attention weights $a_{ij}$, including the same dropout during training. Only the State output projection $W$ starts at zero, so ordinary EV is active from the first update.

### Why this could help distinguish a decay from background

Consider two pairs with similar separation and momentum sharing. One contains tracks with large impact parameters that earlier layers have associated with other displaced tracks. The other contains tracks consistent with the primary vertex. State-EV can encode that distinction in the pair message itself. As particle states evolve, they carry information from other constituents into later messages. This offers a plausible way to identify a decay pattern and suppress ordinary quark or gluon jets (QCD background) that mimic its kinematics. The scores alone cannot establish which physical cues the network used.

## What the runs measured

Both models trained from scratch with seed 101 on the same 100M-jet pool, using ten-class cross-entropy, Ranger and a global batch of 512. The [full schedule](../part_ev_fullscale/protocol.py) used 1,000,000 attempted updates, with 15 learning-rate drops from $10^{-3}$ to $10^{-5}$ beginning at update index 700,000. Mixed precision skipped 418 optimizer steps for ParT and 421 for LW State-EV, leaving 999,582 and 999,579 successful updates respectively.

Every 20,000 attempts, each run measured accuracy on 1.28M validation jets. For each model, the earliest checkpoint with the highest accuracy across 50 checks supplied every full-validation metric.

| Accuracy measurement | ParT | LW State-EV | Difference in percentage points |
|---|---:|---:|---:|
| Best training-time check | 86.09430% (46) | 86.31508% (49) | +0.22078 |
| Last training-time check (50) | 86.05023% | 86.26430% | +0.21406 |
| **Selected checkpoints on all 5M validation jets** | **86.08190%** | **86.27508%** | **+0.19318** |

LW State-EV led at **all 50 corresponding checks**. Those checks trace two training runs and share validation data. They provide no estimate of variation across independent training seeds.

### QCD background rejection

For each signal, the [paired FP32 evaluation](../part_ev_rejection_eval/README.md) ranked jets by the signal logit minus the QCD logit. At 50% signal efficiency, both models kept exactly 250,000 of the 500,000 signal jets in each class. **Rejection** equals 500,000 divided by the number of QCD jets that also passed. Higher is better. Changes below are relative to ParT, calculated before rounding.

| Signal | ParT rejection at 50% | LW State-EV rejection at 50% | Change at 50% | QCD passing at 50%, ParT → LW | QCD passing at 30%, ParT → LW |
|---|---:|---:|---:|---:|---:|
| Hbb | 13,513.5 | 15,625.0 | +15.6% | 37 → 32 | 13 → 11 |
| Hcc | 4,386.0 | 4,587.2 | +4.6% | 114 → 109 | 26 → 24 |
| Hgg | 124.4 | 123.1 | −1.1% | 4,018 → 4,063 | 1,196 → 1,193 |
| H4q | 1,805.1 | 2,049.2 | +13.5% | 277 → 244 | 44 → 38 |
| Hqql | — | — | — | 0 → 0 | 0 → 0 |
| Zqq | 407.2 | 404.2 | −0.7% | 1,228 → 1,237 | 213 → 206 |
| Wqq | 553.7 | 553.1 | −0.1% | 903 → 904 | 188 → 174 |
| Tbqq | 25,000.0 | 35,714.3 | +42.9% | 20 → 14 | 5 → 4 |
| Tbl | — | — | — | 0 → 0 | 0 → 0 |

At 50% efficiency, **four-quark Higgs decays (H4q)** illustrate the practical gain. LW State-EV accepted 33 fewer background jets for the same signal yield. **Hadronic top decays (Tbqq)** had the largest relative increase, but just six jets account for it. At the supplementary 30% cut, both models retained 150,000 signal jets per class and all seven measurable rejection values improved.

These are point estimates without uncertainty intervals for either the background counts or the signal thresholds. Zero survivors leave rejection unresolved. For Hqql and Tbl the paired report lacks the [standard working points](LOCKED_JETCLASS_COMPARISON_CONTRACT.md) of 99% and 99.5% respectively.

## How much can we attribute to the architecture?

The full model has **2,327,462 parameters**, up **8.58%** from ParT's 2,143,486. Computing the nonlinear message for every valid pair in all eight layers also costs time. The implementation processes 64 receivers at a time and recomputes intermediate activations during backpropagation to limit memory.

The historical runs recorded 54.7 training hours on one A100 for [ParT](../part_ev_state_fullscale/README.md) and 135.1 hours on two A100s for [LW State-EV](../part_ev_layerwise_ddp/README.md). ParT used native BatchNorm. LW State-EV synchronized BatchNorm across GPUs with 256 jets each. Differences in normalization, data sharding and per-GPU trimming complicate attribution of both accuracy and cost.

A [separate single-GH200 comparison](../part_selected_production/README.md) helps assess whether parameter count alone explains the gain. With shared pair biases in both models, State-EV reached **86.23728%** against **86.08222%** for a widened ParT only 40 parameters larger. That **+0.15506 percentage-point** difference on full validation supports the value of the combined EV and State messages. The specific contribution of layerwise bias remains unresolved, as does the independent-test gain for this comparison.

## Evidence and implementation

- [Model assembly and parameter counts](model.py), [native ParT and EV](../part_ev_fullscale/model.py), [layerwise bias](../part_layerwise_screen/model.py) and [optimized State messages](../part_ev_state_speed/model.py).
- [Archived validation curves and control results](research_history_20261216/findings.json) and [archive provenance](RECENT_EXPERIMENT_RESULTS_20261216.md).
- The paired report is `checkpoints/part_ev_rejection_eval/rejection_launchfix_20261112T174214Z/report.json` in the `research_history_20261216_tigris_v2` metadata archive. Its `part` and `state` entries match the selected checkpoint hashes for `PART_RANGER` and `EV_STATE_LAYERWISE_RANGER` and carry identical validation file ranges and label hashes across all 50 files. These figures come from stored metrics. No new inference or independent test access was required.
