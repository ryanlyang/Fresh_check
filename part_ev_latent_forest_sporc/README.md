# Latent-forest connectivity on SPORC: two A100s

**Allocation-audit correction, 2026-12-15 (job `22231589`):** the first audited
real-data update in `actual_model_continuation` was rejected before Ranger
stepped. Both ranks raised `Forbidden forest tensor allocation`; no timing arms
were recorded. Full-model CPU reproduction with three 128-constituent jets shows
the missing provenance: the native pair output's `aten.view.default` reshape to
`[24,128,128]` occurs after its module hooks close. The audit wrongly charged its
393,216 elements against the forest-only bound of 262,144 in that fixture.
Smaller previous fixtures hid this gap. This is an engineering audit failure,
not a scientific training result.

The shared forest audit now records only the exact native pair-output view:
it binds the actual output object, eight-head source/result layouts, exact
operator, same dtype and verified shared storage. Clones, detached aliases,
head/recompute operations and arbitrary shape matches do not qualify. Typed
view witnesses are mandatory in independently reconstructed admission evidence;
all original size, dtype, gradient and numerical limits remain unchanged.
Future allocation errors also retain the phase, operator, shape, dtype, bound
and rejection reason. No mathematical operation or training recipe changes.
This affects future snapshots on both platforms; existing frozen campaigns,
including queued Tigris jobs, keep their original sources.

The stderr's earlier `terminate called without an active exception` messages
remain a separate loader-health concern; this correction neither identifies
their cause nor suppresses them. Full A100/NCCL benchmark admission remains
pending. After committing/pushing/pulling, use fresh output
`forest_2a100_s101_pairviewfix1`; never edit or reuse the failed v1 campaign.
Full measured production walltime in one allocation remains the default.
See [verification details](IMPLEMENTATION_DECISIONS.md).

Independent execution port of the [latent-forest candidate](../part_ev_latent_forest/README.md)
and its [scientific plan](../part_ev_state_compare/LATENT_FOREST_CONNECTIVITY_PLAN.md).
Existing queued Tigris snapshots, frozen campaigns and environments are unchanged.
The exact forest model, oracle, equations, 23 new tensors/56,228 new parameters,
2,383,690 total parameters, initialization, FP16/FP32/FP64 scopes and numerical
tolerances are shared with Tigris. This package does not replace forest dependence
with diffusion or independent edge weights.

The authorized platform adaptation uses two same-node A100s, DDP local batch 256
per rank (global 512), native SyncBatchNorm in both disposable timing arms, one
training-loader worker per disjoint rank file stream, independent native rank
trimming, and root-only continuous validation at global batch 512 with two workers.
Training is fresh seed 101, then the established SPORC `101+rank` runtime streams.
Model parameters initialize identically; private RNG, trimmer, loader and scaler
states are retained separately. Training-time SyncBatchNorm and rank populations
differ from one GH200; results are explicitly platform-labelled. No cross-platform
checkpoint transfer or claim of matched Tigris accuracy is allowed.

CE, Ranger/RAdam/Lookahead, LR milestones and attempted clock, 1,000,000 attempts,
50 checks of 1.28M validation events, first-highest-accuracy checkpoint selection
and full-5M validation metrics remain locked. Independent test data stays sealed.
No additional full control is queued; benchmark arms are disposable.

## Queue and stage boundaries

**S1 benchmark queue-ready software is locally verified.** The complete local
suite passed 118 tests with two A100-only skips. A further optional CPU Gloo
integration check is skipped because this installed build cannot create a Gloo
transport device; it did not exercise a distributed model. Actual A100/NCCL
admission has not passed for this correction; the failed first benchmark is
described above. S1 is software verification; S2 checks the actual existing SPORC
environment, source, quota/free storage and live scheduler initial requests before
submission. S3 requires complete preparation/benchmark correctness, rank agreement,
precision, learning/restart, numerical health, transient capacity and measured
full-cost evidence, independently reconstructed by summary and queued dispatch.
S4 authenticates completed 1M/50-check training before evaluation; S5 authenticates
all matching prediction chunks and the 5M population before completed reporting.
Testing rejection software at S1 does not satisfy actual S4/S5 artifacts.

Initial pipeline: `prepare -> benchmark -> summary -> dispatch`. Summary runs
after any benchmark exit and rejects missing or failed evidence. The initially
queued dispatcher independently authenticates actual owned accounting and raw
evidence, then automatically queues exactly one fresh trajectory:
`train -> complete -> evaluate -> report`. No second manual command is needed.

Production defaults to the **full measured recommended walltime in one allocation**,
including 30% margin and shutdown allowance. `--allocation-hours`, if supplied,
is a ceiling, not the requested duration. Default ceiling is the smaller live
partition limit and reviewed 480-hour aggregate ceiling. No truncation or silent
segmented fallback is allowed. The explicit `--allow-bounded-continuation` choice
is reserved for later reviewed finite continuation; ordinary recovery retains
the frozen initial policy. Checkpoints remain enabled in single-allocation mode.

Benchmark/training request `--gres=gpu:a100:2`, 8 CPUs, 128 GiB, one task/node;
the worker uses `torch.distributed.run --nproc_per_node=2 --max_restarts=0`.
Evaluation requests one A100 and uses the same selected whole-model checkpoint.
CPU phases hide CUDA. Existing environment:
`/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python`; no installation.
Requests use `tier3`, account `reu-aisocial`, and live scheduler test-only checks.

Commit/push all new files, then pull the exact revision on sporcsubmit. Dirty
relevant source blocks freezing. Use fresh output; never edit frozen launch JSON.

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only

python3 scripts/submit_part_ev_latent_forest_sporc.py \
  --mode plan --platform sporc \
  --output checkpoints/part_ev_latent_forest_sporc/forest_2a100_s101_pairviewfix1

python3 scripts/submit_part_ev_latent_forest_sporc.py \
  --mode pipeline --platform sporc --reviewed \
  --output checkpoints/part_ev_latent_forest_sporc/forest_2a100_s101_pairviewfix1
```

The initial CPU launcher can use system Python; frozen workers use the recorded
existing interpreter. Read-only monitoring:

```bash
python3 scripts/submit_part_ev_latent_forest_sporc.py --mode review \
  --output checkpoints/part_ev_latent_forest_sporc/forest_2a100_s101_pairviewfix1
python3 scripts/submit_part_ev_latent_forest_sporc.py --mode status \
  --output checkpoints/part_ev_latent_forest_sporc/forest_2a100_s101_pairviewfix1
squeue --me -o '%.18i %.40j %.12T %.12l %R'
```

Quota verification uses shared read-only Ceph ancestor byte quotas or an
unambiguous current-user quota row plus filesystem free space. Unsupported/missing
evidence blocks S2. The two-rank disposable-probe allowance is 4 GiB, plus the
unchanged model/prediction/source/reserve formula and a declared 16 MiB rank-state
allowance. Actual initialized/populated sizes and remaining obligations are gated;
no matrices, data copies or per-event forests are retained. Headroom is not a
reservation against other writers. See [implementation evidence](IMPLEMENTATION_DECISIONS.md).

## Recovery

Complete state is saved at startup, every 1,000 attempts, validation commits and
controlled stops. It includes model/fixed buffers, populated Ranger moments/cache/
slow weights/counter, both ranks' RNG/modes/trimmer/scaler/health, loader generators
and cursors, attempted/LR clocks and transactional validation/selection state.
Replay performs no optimization. Retention has two generations and bounded temps.
Rank-local fatal forest errors coordinate stopping before backward; joint AMP
overflow skips preserve both optimizers. Invalid mathematics is never repaired.

Only after all old chain jobs are terminal:

```bash
python3 scripts/submit_part_ev_latent_forest_sporc.py --mode resume --reviewed \
  --output checkpoints/part_ev_latent_forest_sporc/forest_2a100_s101_v1
```

`--use-previous` is only for explicitly reviewed fallback from corrupt latest
state. It restores complete state, never selected inference weights. Evaluation
resumes authenticated chunks with the identical selected checkpoint.

Ambiguous sbatch acknowledgements retain durable unknown intent; do not retry
blindly. Inspect the exact owned job, then reconcile the affected journal/phase:

```bash
python3 scripts/submit_part_ev_latent_forest_sporc.py --mode reconcile --reviewed \
  --output checkpoints/part_ev_latent_forest_sporc/forest_2a100_s101_v1 \
  --journal pipeline --phase benchmark --job OWNED_JOB_ID
python3 scripts/submit_part_ev_latent_forest_sporc.py --mode repair --reviewed \
  --output checkpoints/part_ev_latent_forest_sporc/forest_2a100_s101_v1
```

Repair only finishes a verified missing initial tail. Partial production uses
`--journal production` reconciliation followed by reviewed `--mode dispatch` to
finish the missing tail; it cannot submit another training root. No automatic
retry follows arbitrary failures, cancellation or corrupt checkpoints.
