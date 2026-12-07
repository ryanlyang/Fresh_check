# State-adaptive physical reference frames on full LW State-EV

Independent, candidate-only Tigris experiment implementing
[the implementation plan](../part_ev_state_compare/STATE_ADAPTIVE_REFERENCE_FRAMES_PLAN.md).
No existing campaign, environment, queue or dataset is changed by this implementation.
The independent test split stays sealed.

## Scientific configuration

- Full, noncompact all-eight LW State-EV: native 128-channel states, rank-32
  State-EV, query chunk 64, ordinary EV and all native classifier blocks.
- Two complementary, positive, state-conditioned composites after completed
  block 4; independent refreshed construction after completed block 6.
  Two shared-encoder physical views are averaged **after** nonlinear encoding.
- The first directed pair bank feeds blocks 5–6, the second blocks 7–8. Each
  late block has its own bounded attention-bias head and frame value projection.
- Exactly one native attention/dropout calculation per block. Its actual
  post-dropout weights serve native attention, EV, State-EV and frame messages.
  The new branch never recomputes attention or adds an output-projection bias.
- Native `pf_points`, 17 detector-frame features/tracking inputs and public
  `px,py,pz,E` vectors are unchanged. Learned hidden channels are not four-vectors.
- Candidate **2,397,640 parameters**, versus **2,327,462** in full LW State-EV:
  70,178 additional parameters across 28 new tensors. No auxiliary objective,
  selected relations, compact backbone, extra production control or test access.
- Seed 101; global batch 512; **1,000,000 attempted updates**, continuous native
  Ranger schedule, 50 checks every 20,000 attempts on 1.28M validation events.
  Checks are not full dataset epochs; AMP-skipped attempts still consume inputs.

This is an adaptive physical feature branch, not a fully Lorentz-equivariant
classifier. Native detector-frame features remain part of the model. No
classification improvement or runtime is asserted before remote evidence.

## Physics and implementation decisions

`geometry.py` is an O(BFN) FP64 physical core; it does not materialize FP64
particle-pair arrays. Only small derived views become FP32 directed pair
features. Pair encoding and bias projection use non-reentrant checkpointed
receiver chunks with explicit tensor arguments; no mutable bound cache is read
during backward. Two in-flight forward graphs and refreshed H6-to-H4 gradients
are covered by verification.

The new branch masks inputs before arithmetic and lifts only roundoff-sized
causal deficits: `max(|p|-E,0) <= 1e-5*max(E,|p|,1e-9)`. A grossly noncausal
particle disables the **whole new branch for its jet**, without dropping the
particle, changing the native inputs or repairing its energy. Negative/nonfinite
valid inputs and nonfinite derived quantities are fatal. Singletons and jets
with total proxy energy <=1e-9 have exactly zero new correction. Masking inside
the physical core does not authorize NaNs in the public native input pipeline.

Observers smoothly blend a composite rest velocity toward a stabilized jet
observer, then the laboratory observer, with rho transition thresholds
`1/1024^2` and `1/512^2`. The actual observer is recorded; a fallback is not
misreported as the exact composite rest frame. Boosts avoid division by beta².
Gamma/rho, negative boosted energy, mass fractions, normalized energies and
pair cosines have explicit roundoff checks; no hidden gamma clipping occurs.

Engineering resolutions, with the primary scientific design unchanged:

- Scorers, tanh and sigmoid execute in FP32; the resulting first coefficient
  is promoted to FP64 **before** taking its complement. This avoids separately
  rounded FP32 coefficients violating FP64 complementary-conservation checks.
  Both positive composites are then summed directly, never by subtraction.
- The four scorer linears and four frame-bias linears are FP32 exceptions to
  native FP16 AMP. Encoder linears use native AMP; normalization, stored banks
  and frame value contractions are FP32. Physical operations are FP64.
- Output bias/value heads start at zero, while scorers/encoders use isolated
  nonzero Xavier weights. Native parameter values/order and RNG are preserved.
  Zero heads do not bypass physical checks or the new branch's computation.
- Sampled detached entropy/support/separation, multiplicity/rho/energy strata,
  feature ranges and output magnitudes are monitoring, not efficacy gates or
  an undeclared diversity penalty. Production gradient norms are sampled.
- A predeclared allocator check permits at most 64 MiB growth from the first
  to last post-backward measured window. OOM, excessive allocation or missing
  evidence fails admission rather than changing the architecture.
- Independent FP64 derived-feature and gradient oracles cover ordinary and
  fallback-transition systems. For extremely boosted, nearly-rest particles,
  normalized raw directions amplify tiny boost cancellation but are not direct
  network inputs: all 18 softened network channels are additionally checked
  against matrix/Minkowski references at the frozen FP32 input-boundary bounds.
  The stricter primitive boost and high-boost mass-conservation bounds remain
  unchanged. No physical computation, direction floor or tolerance was retuned
  from GPU/validation results.

## What the queued pipeline does

```text
prepare → benchmark → summary → dispatch
          afterok      afterany  afterok
                                  └─ train → evaluate → report
                                             afterok    afterok
```

The reviewed pipeline queues the CPU **dispatch job immediately**, dependent
on the summary. If admission passes, it automatically submits exactly one
fresh candidate training chain. A zero benchmark exit alone is insufficient:
summary and dispatch independently reconstruct admission from authenticated raw
evidence. A failed/missing gate or infeasible runtime prevents production.

| Phase | Allocation / requested limit |
| --- | --- |
| Prepare | 8 CPUs, 64 GiB, CPU-only, 2h |
| Benchmark | **1 GH200**, 12 CPUs, 128 GiB, 5h30m; internal evidence deadline 5h |
| Summary | 2 CPUs, 4 GiB, CPU-only, 15m; nonzero on failed admission |
| Dispatch | 2 CPUs, 4 GiB, CPU-only, 30m |
| Training | 1 GH200, 12 CPUs, 128 GiB; measured recommendation, at most 480h |
| Evaluation | 1 GH200, 12 CPUs, 128 GiB; measured recommendation, at most 24h |
| Report | 2 CPUs, 8 GiB, CPU-only, 1h |

No training array, extra full control, split schedule or automatic requeue.
The disposable native model exists only inside the benchmark. Worker Python:
`/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python`.
It is inspected and recorded, not installed or modified.

The benchmark includes independent boost/Minkowski/fallback oracles and finite
differences; active native/new gradients; identity/RNG/BN; mask/permutation and
frame exchange; chunk/checkpoint tails; shared post-dropout attention; real
overflow behavior; populated seven-update Ranger continuation across a
validation commit; actual ROOT stream replay; crash/retention probes; active
forward/recompute/backward profiling; memory; and actual checkpoint I/O.

Both disposable models receive 20 warmup + 4,200 measured real-stream attempts
in windows 1000/1000/1000/1000/200. Separate full-128 stress and high-boost,
transition, collinear/low-energy and mixed fixtures exercise the frame path.
The mixed synthetic unsupported-input population is **not** mistaken for a
measured real-data prevalence estimate. The <=0.1% unsupported ceiling is
checked separately on sampled real training and validation populations.

FP32 evaluation measures 128k real streaming validation events and a complete
finite 100k-event file, including authenticated predictions and reload. A
separate CPU process measures the full 5M metric reducer on synthetic logits.
Fixed-input inference reports full-model resident-input wall/CUDA-event timing
**and** transfer-inclusive wall timing. Artificial fixed-input timing excludes
raw feature preprocessing; real ROOT/processing costs are in validation and
finite-file evidence. No frame bank is precomputed or omitted from inference.

Train projection uses the slowest real window, all 50 validation checks,
worst-of-three actual checkpoint writes, startup and 30% margin. Evaluation
uses compatible real validation/finite-file estimates plus I/O/global metrics.
Reviewed ceilings are limits, not predictions. Slurm's live partition/account/
resource acceptance is checked using `scontrol` and `sbatch --test-only`.
No estimate is clamped, exposure shortened or model silently simplified.
Queue time, future replay and unmeasured stalls are excluded and disclosed.

## Queue on Tigris

First commit/push the new source from the local checkout. Relevant dirty or
untracked executable source cannot be frozen. On the Tigris login node:

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only

FRAMES_ROOT="${PWD}/checkpoints/part_ev_reference_frames/frames_$(date -u +%Y%m%dT%H%M%SZ)"

bash sbatch/submit_part_ev_reference_frames.sh \
  --mode plan --platform tigris --output "${FRAMES_ROOT}"

bash sbatch/submit_part_ev_reference_frames.sh \
  --mode pipeline --platform tigris --output "${FRAMES_ROOT}" --reviewed

squeue --me -o '%.18i %.40j %.12T %.12l %R'
```

`plan` is read-only. `pipeline --reviewed` authorizes the automatic candidate
chain; no second manual dispatch is needed after a genuinely passing benchmark.
To run benchmarks without authorizing production, use `--mode benchmark`
instead of `--mode pipeline` with a **fresh** output.

Review raw-evidence admission or view committed validation/progress:

```bash
bash sbatch/submit_part_ev_reference_frames.sh \
  --mode review --output "${FRAMES_ROOT}"

bash sbatch/submit_part_ev_reference_frames.sh \
  --mode status --output "${FRAMES_ROOT}"
```

The status percentage is toward the next 20k-attempt boundary, not progress
inside validation. It uses committed metadata and the latest logged attempt,
not checkpoint or dataset payloads. No historical comparison is guessed.

## Continuation, retention and evaluation boundaries

Workers import immutable committed snapshots, including this README, the
scientific plan, transitive native source and preprocessing YAML. Hashes and
environment are verified. Pulling later changes does not modify queued workers.
Outputs live only below the new `checkpoints/part_ev_reference_frames` root.

Complete state includes whole model/buffers, ordered RAdam moments/caches,
Lookahead slow weights/counter, scaler growth, Python/NumPy/CPU/CUDA RNG, native
trimmer counters, named module/AMP modes, private loader generators, continuous
train/validation cursors, selection history and physical population counters.
Immediate disk restore is exact. Later floating trajectories have separately
frozen absolute **and** mixed bounds; RNG/cursors/update schedules remain exact.
Real stream replay is mandatory remote evidence, not inferred from serialization.

The restart pointer atomically commits validation. Interrupted validation
replays from the pre-validation state; it cannot publish partial selection.
At check boundaries cumulative train and validation unsupported-input fractions
are enforced separately. A failure retains the safe incomplete state and an
authenticated review marker, which blocks automatic or ordinary manual resume.

Two full restart generations, their referenced selections and a pending write
are bounded. Final deployment weights are a byte-preserving selected copy.
Only unreferenced canonical owned generations and recognized interrupted atomic
temporaries are reclaimed under exclusive ownership; unknown files survive.
No dataset copy, frame cache or per-check prediction dump is stored.
Initial owned headroom is approximately **7.07 GiB including a 4 GiB reserve**.
Foreign speculative reservations are advisory, not an aggregate blocking gate.
Other campaigns can still consume the shared filesystem: monitor free space.

TERM/USR1 and Slurm's 15-minute warning trigger safe continuation state and
nonzero incomplete exit, blocking dependent evaluation. A reviewed manual
resume is available only once **all old chain jobs are terminal**, with a
complete authenticated state and no unresolved submission intent:

```bash
bash sbatch/submit_part_ev_reference_frames.sh \
  --mode resume --output "${FRAMES_ROOT}" --reviewed
```

No implicit restart from best weights. `--use-previous` is an explicit audited
fallback only; it is never selected automatically. Ambiguous `sbatch` replies
retain durable intent and require `--mode reconcile --journal ... --phase ...
--job ... --reviewed` after uniquely matching Slurm user/command/output evidence.
Duplicate dispatch cannot submit a second writer.

Selection uses first maximum training-time validation accuracy, one checkpoint
for all metrics. Evaluation requires the full 1M-attempt/50-check marker and
authenticated whole-model state, then processes exactly 50 x 100k validation
events with workers=0. Chunk sidecars bind input, weight and campaign/source
identities. Global metrics use all events, native rejection thresholds/tie
conventions, passing counts and counting intervals. Zero survivors are not
reported as an unqualified infinite rejection.

Reports contain learning history, capacity, runtime/allocation costs and
provenance. Full-5M validation overlaps selection: it is **not independent
test performance**. Additional control trainings, test evaluation, scientific
ablations or combinations with other directions require separate authorization.

## Verification scope

Local tests execute FP64 physical/gradient oracles, scorer finite differences,
active full-model gradients, chunked versus dense references, masking/frame and
particle permutation, one-MHA/dropout behavior, actual CPU Ranger continuation,
checkpoint transactions, health/retention, source-closure isolation, launch
dependency order and adversarial admission cases. Synthetic evidence fixtures
test rejection logic only; they never authorize an actual campaign.

Remaining remote-only evidence: actual GH200 CUDA/FP16 arithmetic and overflow,
driver/runtime identity, full-batch memory, ROOT stream/cursor replay, target
filesystem I/O and measured runtime/feasibility. These are mandatory benchmark
gates, not claimed local successes. No jobs have been submitted by implementing
or locally verifying this package.
