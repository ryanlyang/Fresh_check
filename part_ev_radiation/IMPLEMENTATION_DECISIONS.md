# Soft-radiation coherence: implementation and evidence boundaries

The concrete design in [the plan](../part_ev_state_compare/SOFT_RADIATION_COHERENCE_PLAN.md)
is implemented as one independent, noncompact all-eight LW State-EV classifier.
No other candidate is stacked into it and no full control training is implicit.
No RC environment, existing campaign or queue is modified during implementation.

## Scientific mechanism

Native px,py,pz,E vectors define branch-only causal proxies, rapidity and azimuth.
Native tracking inputs and every constituent remain unchanged. Four canonical
hard seeds use retained-jet-relative keys and duplicate-key mean anchors. Three
fully differentiated contextual refinements produce positive composite axes.
All six unordered pairs have pT/count radiation views at smoothing .02/.08.

The central filter compares `d_ab/((d_ai+epsilon)(d_bi+epsilon))` with the
additive reference `1/(d_ai+epsilon)+1/(d_bi+epsilon)`. Normalized shape cancels
the opening numerator, so a separately computed relative kernel mass remains
in every 70-channel view. Four views, symmetric endpoint context and twelve
support scalars form exactly 356 channels per pair. Shared encoding and gated
mean/logmeanexp pooling yield a 71-channel summary beside native class context.
The final adapter is zero-initialized; its whole output, including bias and
native-context path, vanishes when unsupported. There is no particle feedback.

This is an antenna-inspired inductive bias, not known partons/colour edges,
a shower likelihood, a calibrated probability or an IRC-safe classifier.
[Colour-ring work](https://arxiv.org/html/2006.10480v2) derives optimality only
within its stated soft-limit assumptions; we do not inherit that claim.
[Jet pull](https://arxiv.org/abs/1001.5027) already establishes colour-sensitive
observables. No classification gain or standalone novelty is established here.

## Numerical/engineering decisions

- Exactly three refinements, two-pair checkpointed tiles and one shared FP64
  context view. No constituent triplet or per-view expanded feature bank.
- Physical geometry, reductions, probabilities, amplitude and JS are FP64;
  all new linears, learned-embedding pooling and residual logits are FP32.
  Native AMP and attention arithmetic remain unchanged.
- `-expm1(sum(log1p(-g)))` computes the specified `1-product(1-g)` without
  cancellation of very weak supported gates. This is an algebraic stability
  correction, not a changed gate or extra learned parameter.
- Empty assignment-column overlap has no defined cosine. If FP64 assignment
  underflow makes either norm zero, that pair is explicitly unsupported and
  its entire packet/mass is zero, rather than calling it independent evidence.
  Ordinary fixtures agree with the independent finite program. No epsilon is
  added to the antenna opening numerator.
- Native causal deficits permit only the declared 1e-5 relative branch-only
  lift; composites use 1e-12. Larger/nonfinite failures are fatal before
  optimization, including when the final output head is zero.
- Exact hard ties use physical keys, with shared duplicate-anchor gradients.
  First/second score margins include tied maxima (margin zero). Ranking is
  detached; refinements and both kernel normalizers remain attached.
- The slow oracle uses direct rational kernels, scalar physical keys and
  explicit per-particle/refinement/pair loops, independently of production
  geometry, refinement and antenna helpers. It is a disposable reference only.
- Native initialization runs first; new layers use isolated SHA-derived RNG,
  Xavier hidden weights, zero hidden biases and only one zero final output.
  Added parameters: 93,514 in sixteen tensors; total: 2,420,976.

## Input, lifecycle and admission

Preparation checks frozen native YAML/Weaver transforms and actual four-vector
quality using two native 1% fetches from one train file per class (20k events,
including native prefetch). A temporary observer counts nonfinite vector/angular
values before native repair, preserves results, and is always restored. It
checks finite FP32 inputs, masks, causal deficits and support, never new input
branches. Tracking conventions remain opaque/native; no common-origin audit
or Delphes producer certificate is required. This is a sample, not a census.

Initial pipeline queues prepare -> benchmark -> summary -> dispatch. Summary
exits nonzero on any missing/failed raw gate. Dispatch independently reconstructs
admission, authenticates prepare/benchmark job IDs against the owned intent
journal and completed Slurm allocations (owner/name/account/partition and GPU
count/type), then submits only candidate
train -> evaluate -> report. A green saved summary or COMPLETED alone cannot
authorize production. Read-only review preserves failure details and exit code.
Slurm accounting unavailability blocks admission rather than guessing success.

The benchmark includes active gradients, independent physical oracles, settled
Ranger learning, exact restore, bounded repeats/resumes, actual ROOT/private
stream model continuation, validation crash transactions, 4,200 real attempts
per disposable timing arm, B=512/N=128 active and adversarial stress, validation,
finite-file I/O, CPU full-size metrics, observed precision/memory and live-graph
stability. Native and candidate timing are not extra production controls.

All full-state checkpoints include Ranger/RAdam cache/moments/Lookahead, scaler,
all RNG/modes/trimmer and private-loader cursors. Validation selection is
transactional. Two committed restart generations plus bounded references and
temporary writes fit the reviewed approximately 7.08 GiB total headroom budget,
including a 4 GiB reserve. There is no persistent dataset/axis archive.

Walltimes come from measured windows, validation and I/O plus 30% margin, subject
to 480h/24h reviewed ceilings and live scheduler/account/partition constraints.
Reservations are inspected and Slurm test-only scheduling checks feasibility;
requests are not clamped to fit. Unknown or partial submission intents never
trigger a blind duplicate training. Resume is explicit and requires terminal
old writers. All source/dependencies are frozen into fresh independent outputs.

## Verification status

CPU verification uses the existing local Python/PyTorch environment. These tests
do not establish real JetClass quality, GH200 AMP/FP64 speed, memory or runtime,
actual production admission, or accuracy/rejection improvements. Independent
test data remains sealed. Candidate: 202 passed, 1 CUDA-only skip. Neighboring
class-template/common-origin: 346 passed, 2 CUDA-only skips. Both shell wrappers
pass syntax checks. See README for the exact queue/review/status commands.

## Causal-proxy arithmetic correction (2026-12-08)

The causal lift and factored mass square now reuse one spatial norm. Previously
the mass calculation reduced the repacked proxy again, permitting layout-related
roundoff disagreement at a lightlike boundary. This is a coherent arithmetic
correction, not a mass clamp or a relaxation of either causality tolerance.
The shared source changes only future snapshots; frozen campaigns stay intact.

CPU preparation and native mathematical admission now require independent
proxy/layout/boundary evidence, including gradients and a full 256-by-128 local
batch. SPORC additionally runs this proof on both CUDA ranks before actual ROOT
continuation. See [radiation recovery](../part_ev_readouts_sporc/RADIATION_PROXY_RECOVERY.md)
for the evidence limitations, phase-memory port and fresh pipeline commands.
