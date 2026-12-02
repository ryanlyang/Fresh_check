# Selective native-delta depth routing on SPORC

Independent implementation of
[the full routing plan](../part_ev_state_compare/SELECTIVE_DEPTH_ROUTING_PLAN.md).
Target: `sporcsubmit`, `tier3`, two same-node A100s for benchmark/training,
one A100 for final evaluation. No Tigris launcher, three-day segments, array
concurrency cap, environment installation or modification of existing campaigns.

Local CPU/model/coordinator/fake-Slurm tests are available. Actual A100/FP16/
SyncBatchNorm/ROOT admission has **not** been run locally: the benchmark performs
it. Successful engineering or admission is not evidence of classification gains.

The [scoped native-identity correction](../part_ev_state_compare/NATIVE_IDENTITY_CORRECTION.md)
uses existing FP32 bounds only for registered BatchNorm running means/variances
after forward/backward. Initial/copied state, parameters, other buffers, counters
and RNG stay exact. Fresh benchmark snapshots are required; old jobs are unchanged.

The subsequent mask fix accepts Weaver's finite numeric 0/1 masks as well as
bool, keeping shape/empty/finite checks and the inputs themselves unchanged.
Only GPU phases receive checkpoint-warning signals; CPU summaries do not.
See the [follow-up diagnostic and fixes](../part_ev_modes_identity/README.md).

## What is trained

The native full noncompact all-eight layerwise State-EV has **2,327,462**
parameters. The routing candidate has **2,501,270**, adding **173,808**.
It preserves every native particle block, class block, pair stem and classifier.

Three completed two-block groups store `block_output - actual_routed_input`,
summed in FP32. Six four-head consumers before blocks 3–8 retrieve from the
causally available groups, plus an always-available zero null source. One
shared key/value encoder is reused. Only the six output matrices start zero;
the entire addition executes from the first forward. History is local to one
forward and graph-connected; native caches are cleared on success and errors.

Source/query norms, scores, softmax, mixtures, output projections and addition
are FP32. Q/K/V linears use native training FP16; each routed input is cast back
to the incoming native hidden dtype. Three pure source and six pure consumer
checkpoints retain gradients without rerunning native BN, trimming or dropout.

Both arms use fresh seed 101, global batch **512 = 256 per GPU**, DDP/SyncBN,
one loader worker per rank with disjoint file shards, the original Ranger/LR,
**1,000,000 attempted updates and 50 checks**, 1.28M validation events per check.
Checks are not full dataset epochs. The first maximum accuracy selects the
checkpoint; AUC/rejection use that same checkpoint. The independent 20M test
population remains unopened. No schedule is shortened to fit a walltime.

## Queue the reviewed automatic pipeline

First commit/push this implementation locally, then pull it on **sporcsubmit**.
Scientific source must be committed before the launcher freezes a Git archive.
Subsequent pushes/pulls cannot change workers using that archive.

This example explicitly chooses **fresh control**: after admission it queues
**two full trainings**, native LW State-EV and routing, each with its own
full-5M evaluation, then one comparison report. They can train independently;
neither training waits for the other. Review this cost before using `pipeline`.

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only

DEPTH_ROOT="${PWD}/checkpoints/part_ev_depth_routing/depth_$(date -u +%Y%m%dT%H%M%SZ)"
printf 'Campaign: %s\n' "${DEPTH_ROOT}"

bash sbatch/submit_part_ev_depth_routing.sh \
  --mode plan --platform sporc --control-mode fresh \
  --output "${DEPTH_ROOT}"

bash sbatch/submit_part_ev_depth_routing.sh \
  --mode pipeline --platform sporc --control-mode fresh \
  --output "${DEPTH_ROOT}" --reviewed

squeue --me -o '%.18i %.42j %.12T %.12l %R'
```

The pipeline is `prepare -> benchmark -> summary -> dispatch`. The summary
runs after any benchmark outcome, but exits nonzero unless full raw-evidence
admission passes. Dispatch depends on summary success. A failed or incomplete
benchmark never silently starts production, changes tolerances or shrinks
batch/model/length. Slurm `COMPLETED` alone does not admit anything.

Preparation is CPU-only, 2h / 8 CPUs / 64 GiB. The paired benchmark requests
**5h30m / two A100s / 8 CPUs / 128 GiB host RAM**, with a 5h internal deadline.
Summary is 15m CPU, dispatch 30m CPU, report 1h CPU. Each production arm's long
train and one-A100 evaluation requests are measured independently, with 30%
margin, at most 480h train / 24h evaluate or stricter live limits. Requests
exceeding ceilings fail; they are never clamped. No GH200 timing is reused.

The existing interpreter is
`/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python`.
The dataset is `/home/ryreu/atlas/datasets/JetClass`; no copies are made.

## Benchmark only, review, or dispatch later

To request **no automatic production**, use `--mode benchmark` instead of
`pipeline` with a fresh output and the same explicit control policy.
Once that campaign passes, these commands review it or authorize dispatch:

```bash
bash sbatch/submit_part_ev_depth_routing.sh \
  --mode review --output "${DEPTH_ROOT}"

# Only if production is wanted and not already submitted:
bash sbatch/submit_part_ev_depth_routing.sh \
  --mode dispatch --output "${DEPTH_ROOT}" --reviewed
```

`review` is read-only and rechecks raw evidence and hashed probe artifacts.
Dispatch also checks unchanged source/environment/data, live Slurm limits,
owned storage and duplicate ownership. Requests are tested with Slurm before
submission; intents are journaled before `sbatch`. Ambiguous/partial replies
block blind retries. Calling dispatch again on an intact submitted chain is
idempotent, not another training launch.

## Authenticated control reuse

Use `--control-mode reuse --control-run /absolute/completed/control/seed_101`
instead of `--control-mode fresh` in a new plan/benchmark/pipeline. Preparation
audits the completed control, selected weights, fifty checks, full-5M prediction
hashes, original source/init/data/recipe, two-A100/DDP/SyncBN policy, rank streams,
restart provenance and terminal scheduler history. The paired disposable native
benchmark still runs, but production queues **only the candidate**.

Historical 86.3151% or matching parameter counts are insufficient. Legacy runs
without the scoped `native_control_identity.json` are deliberately rejected:
they require a separately reviewed provenance bridge or an explicitly reviewed
fresh control. A GH200/native-BN control is not interchangeable. There is no
automatic fresh-control fallback. Compatible later SPORC methods can reuse the
same completed, authenticated native control without retraining it per idea.

## Benchmark evidence and numerical policy

- Independent FP64 source/consumer oracles and all parameter/input gradients;
  actual active native-input/output traces exclude direct routing echoes.
- Native zero-output logits, CE, original gradients, BN/RNG identity; all native
  calls once; active independent integration and checkpoint equivalence.
- Masks, singleton/unequal-length ranks, permutations, no eval cross-jet coupling,
  two forwards before backward, exception cleanup and the 64-receiver boundary.
- Actual two-rank global-batch CE/gradient comparison, coordinated invalid input/
  health/stop and a **one-rank overflow** that skips both Ranger/Lookahead copies.
- Sixteen successful actual Ranger updates, all new groups learning; exact
  immediate full-state restoration and bounded seven-update repeat/disk/resume
  trajectories across Lookahead and a validation boundary. Native RNG/trimmer
  state is per rank; real ROOT train replay is checked on both ranks, val on root.
- Twenty warmup + 4,200 real attempts per architecture; fixed N=128 local-256
  stress; allocated peaks below 90% of **each actual reported A100 capacity**.
  A 40-GB card is not rejected for reporting less than 40 GiB. Memories are not pooled.
  Host records include rank/loader-process RSS and the Slurm-job cgroup peak
  when visible; node-wide cgroup peaks are never presented as this job's usage.
- Real 128k FP32 validation, one-A100-style batch-256 throughput/batch-one latency,
  strict full candidate reload, complete checkpoint transfer/write/load,
  100k finite-file prediction I/O, actual 5M merge/metric code, bounded profiles
  and scalar route/null/source diagnostics.

Native/AMP/restart tolerances are frozen in `config.py`, not relaxed by the
launcher. All six FP32 output exceptions must be observed by name; a blanket
precision waiver is not allowed. Throughput is global events divided by the
slowest rank's elapsed time. GPU-hour accounting uses entire allocations,
including root validation/peer waiting and retries: two GPUs times train walltime,
one GPU times separate evaluation walltime. Profile-visible FLOPs are not full
model/corpus-training FLOPs. A benchmark timing is not an accuracy forecast.

## Progress, artifacts and explicit recovery

```bash
bash sbatch/submit_part_ev_depth_routing.sh \
  --mode status --output "${DEPTH_ROOT}"

cat "${DEPTH_ROOT}/production/reports/routing_report.md"
```

Status shows checks, same-check and common-cutoff comparisons, the last logged
attempt, percentage to the next 20k boundary, stale-log age and scheduler state.
Boundary reached does not mean validation finished. Status reads metadata/logs,
not checkpoint/ROOT/prediction payloads; marker presence is not a hash audit.

Checkpoints atomically save shared model/SyncBN and complete Ranger state once
after replica agreement, plus both ranks' RNG/trimmer/scaler and stream state.
Latest writes occur every 1k attempts and around validation. Signals/deadlines
coordinate an orderly stop with 900s margin. Incomplete training returns nonzero
(75), blocking its evaluator. Resume replays each consumed raw shard before
restoring that rank's model RNG; replay consumes allocation time and can be long.

Once old train/evaluate/report jobs are terminal or explicitly reconciled:

```bash
bash sbatch/submit_part_ev_depth_routing.sh \
  --mode resume --output "${DEPTH_ROOT}" --arm routing --reviewed
```

Recovery keeps two ranks, sharding, SyncBN, precision, source and schedule fixed;
it never cancels old jobs itself, resets a run, starts an overlapping writer or
trains from selected weights alone. Unknown accounting blocks recovery.

Full validation uses all 5M events at the accuracy-selected checkpoint, hashed
resumable file outputs, all established rejection points/counts/thresholds,
counting and separate signal-threshold uncertainty intervals. Reports retain
unfavorable channels and the single-seed/selection-overlap caveats. These are
not independent-test results, and paired event metrics are correlated.

Only this campaign's remaining output allowance + shared 4-GiB reserve is a
hard storage gate. Initial full-pipeline floors are approximately **10.93 GiB
fresh pair / 8.51 GiB reused control**. Other campaigns' speculative reservations
are advisory. There are no dataset/feature caches or automatic cleanup operations.

## Local checks (not GPU admission)

```powershell
$depthRoutingTests = @(Get-ChildItem tests/test_part_ev_depth_routing_*.py | ForEach-Object FullName)
.\.venv\Scripts\python.exe -B -m pytest @depthRoutingTests -q
```

Local tests include the real two-process CPU/Gloo
overflow/heartbeat/error coordinator; it cannot establish actual A100/FP16/
NCCL/SyncBN behavior. Those must pass in the queued benchmark before dispatch.
