# Latent-forest connectivity alongside full layerwise State-EV

This independent `latent_forest_dependence_v1` candidate implements
[the frozen plan](../part_ev_state_compare/LATENT_FOREST_CONNECTIVITY_PLAN.md)
under the [locked comparison contract](../part_ev_state_compare/LOCKED_JETCLASS_COMPARISON_CONTRACT.md).
It executes one full, noncompact, all-eight State-EV backbone and one
class-independent weighted-root graph. Added parameters: **56,228 in 23
tensors**; total: **2,383,690**. No existing campaigns or environments are
modified. The [two-A100 SPORC port](../part_ev_latent_forest_sporc/README.md)
has separate execution authority and outputs.

**Native pair-view audit correction (2026-12-15):** SPORC job `22231589`
exposed a shared provenance gap, locally reproduced with a full native model and
three 128-constituent jets. The native `pair_embed(...).view(-1,N,N)` occurs
outside the pair module's hooks; its eight attention heads were incorrectly
charged against the forest-only tensor bound. The audit now binds this exact
output object and verifies its exact aliasing reshape, retaining typed raw
witnesses for independent admission reconstruction. Clones, detached aliases,
head tensors and arbitrary shape matches receive no exemption. All size/dtype/
gradient/numerical limits, computation and training policy are unchanged.
Future snapshots on both platforms include this fix; existing Tigris jobs and
snapshots retain their old auditor. See the
[SPORC follow-up](../part_ev_latent_forest_sporc/README.md) and verification record.

**Host sampler follow-up (2026-12-15):** the user-supplied stderr for Tigris
benchmark `1430934` (`forest_gh200_s101_pairviewfix1`) shows `ProcessLookupError`
(`ESRCH`) while reading a PID's `/proc/.../status`. Both timing arms and all
15 correctness families had been recorded, but the incomplete benchmark and
summary did not admit production. The sampler now tolerates this specific
process-exit race for discovered children, retaining any status already read
and previous sampled peaks. The owner's ESRCH, cgroup failures and unrelated
I/O failures remain fatal. Existing HWM, cgroup peak/OOM and admission limits
are unchanged. The SPORC benchmark imports this same sampler; future snapshots
on both platforms receive the correction. Existing frozen sources do not.
See [verification and retry instructions](IMPLEMENTATION_DECISIONS.md#host-sampler-race-follow-up-2026-12-15).

The head uses the specified bounded symmetric affinities, multiplicity scaling,
nonuniform positive normalized roots and learned edge/root competition. A
batched FP64 Cholesky and identity solve provide root/edge marginals and root
assignment. Classification receives both marginal messages, rooted-forest
entropy, root-count expectation/variance, support and effective-root scalars,
and all 136 symmetric feature-weighted distinct-root entries. Its centered
support-gated residual preserves singleton predictions. The final residual output
projection starts at zero; root/alpha initialization and zero biases follow the
plan. The forest still executes and is checked.

Roots are observed retained constituents, not vertices, shower ancestry or
physical prongs. Root joints concern simultaneous root events; root assignment
is directed and differs from same-component probability. Marginal graphs can
contain cycles. The feature matrix is not covariance or generally PSD. The
entropy is conditional latent-graph entropy, not calibrated uncertainty.

The independent exhaustive oracle enumerates acyclic edge subsets and every
one-root-per-component choice. It calls no determinant, solve or production
inference helper. The implementation and interpretation agree with the
[nonuniform-root partition and determinantal results](https://arxiv.org/html/1310.1723v4)
(Theorem 3.1, Lemma 3.3, Theorem 3.4), using the opposite Laplacian sign.
No new theorem or classification improvement is claimed.

Native neural training stays FP16 with FP32 parameters/scaler. Forest arithmetic,
geometry, factor/solve, probabilities, dependence contractions and pooling are
FP64. Explicit scalar/LN/output exceptions are FP32. The single nonreentrant
pure-core checkpoint disables early stopping and independently rechecks health
during recomputation. There is no jitter, probability repair, clipping,
detachment, sampling or fallback. Every forward checks full-batch matrix
residuals and all declared bounds, including dummy-node exclusion. Tiny
permitted negative roundoff is recorded unchanged.

The recipe stays fresh seed 101, CE only, Ranger with the original attempted
LR clock, global 512, exactly 1M attempts and 50 checks of 1.28M events. Final
evaluation uses one accuracy-selected checkpoint, first exact tie, on all 5M
validation events. That population overlaps selection and is not independent
test. Independent test data remains sealed. No extra full controls are queued.

## Readiness and remote boundaries

**S1 benchmark queue-ready software is locally verified.** The
[verification record](IMPLEMENTATION_DECISIONS.md) gives the actual commands,
results, corrected failures, skips and remaining remote coverage.
S1 means implemented, locally verified benchmark queue-ready software. It is
separate from S2 actual remote source/environment/storage/scheduler preflight,
S3 actual preparation/GH200 numerical, restart, memory and measured runtime
admission, S4 complete training before evaluation and S5 complete matching
evaluation before completed reporting. No remote evidence is asserted here.

Initial submission must queue `prepare -> benchmark -> summary -> dispatch`.
Summary runs after any benchmark exit and fails on incomplete admission.
The already-queued dispatcher independently rechecks raw evidence and actual
owned accounting before submitting one fresh trajectory:
`train -> complete -> evaluate -> report`. No second manual dispatch is needed.
Only disposable native/candidate timing arms run before production.

Per the user's full-walltime preference, new pipelines require the complete
measured training recommendation in one allocation by default, with the
unchanged 30% margin and shutdown allowance. The live limit and reviewed
480-hour aggregate ceiling must both fit; estimates are never clamped. A
predeclared bounded chain is encoded only behind the explicit
`--allow-bounded-continuation` choice for later reviewed use. Checkpointing and
reviewed recovery stay available in single-allocation mode.

## Later Tigris use

Commit/push all new package, script, wrapper, test and documentation files,
then pull the exact revision remotely. Relevant dirty/uncommitted executable
source blocks freezing. No commit or push has been performed for this handoff.
Do not edit old frozen outputs or install packages.
Use the existing aarch64 interpreter and a fresh output. The commands below
are a handoff for later authorized execution; none was run remotely here.

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
PY=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python
OUT="$PWD/checkpoints/part_ev_latent_forest/forest_gh200_s101_v1"
"$PY" -B scripts/submit_part_ev_latent_forest.py --mode plan --output "$OUT"
"$PY" -B scripts/submit_part_ev_latent_forest.py --mode pipeline --platform tigris --reviewed --output "$OUT"
"$PY" -B scripts/submit_part_ev_latent_forest.py --mode review --output "$OUT"
"$PY" -B scripts/submit_part_ev_latent_forest.py --mode status --output "$OUT"
```

The default request uses the full measured walltime within live/reviewed
limits, not a shortened maintenance window. No production may begin without
all required raw S3 gates. Actual GH200 throughput, transient 512x128 peaks,
FP16 numerical behavior, ROOT continuation, filesystem quota/I/O and scheduler
account/partition/QoS are explicitly pending.

Storage preflight on the actual target requires filesystem free space and
verifiable quota headroom, using Ceph ancestor byte-quota attributes or an
unambiguous current-user `quota` row for the output filesystem. Missing or
unsupported quota evidence blocks submission; no other quota backend is presumed
supported. Headroom is checked again at later boundaries and is not a reservation
against unrelated writers. See the verification record for the supported evidence
and its limitations.

## Complete-state recovery and submission ambiguity

Save at startup, every 1,000 attempts, around validation commits and controlled
stops. Two complete generations, referenced selections and bounded temporary
storage retain model/buffers/modes, Ranger moments/cache/slow weights/counter,
scaler, global/private RNG, loader generators/cursors, attempted clock and
transactional validation/selection. Replay performs no model updates. Evaluation
resumes authenticated chunks from the identical selected checkpoint.

After all old chain jobs are terminal, reviewed recovery uses frozen source:

```bash
"$PY" -B scripts/submit_part_ev_latent_forest.py --mode resume --reviewed --output "$OUT"
# Only after an explicit audit of a corrupt latest generation:
"$PY" -B scripts/submit_part_ev_latent_forest.py --mode resume --reviewed --use-previous --output "$OUT"
```

An ambiguous sbatch acknowledgement leaves durable `unknown` intent and blocks
retry. Inspect exact owned accounting and reconcile the recorded phase/job:

```bash
"$PY" -B scripts/submit_part_ev_latent_forest.py --mode reconcile --reviewed --output "$OUT" --journal pipeline --phase benchmark --job OWNED_JOB_ID
"$PY" -B scripts/submit_part_ev_latent_forest.py --mode repair --reviewed --output "$OUT"
```

Reconciliation authenticates identity, paths, command, source and dependencies;
repair submits only a verified missing initial tail. Partial production chains
require reviewed reconciliation/dispatch and never create another train root.
Arbitrary failure, cancellation or corrupt state never implies automatic retry.
