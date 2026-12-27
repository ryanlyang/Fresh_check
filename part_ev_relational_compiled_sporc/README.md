# Compiled relational matching on two SPORC A100s

Benchmark 22266074 reached candidate replay timing and then failed on a loader
worker SIGABRT. The [cooperative loader repair](LOADER_RETIREMENT.md) preserves
the native streams and adds required clean-shutdown evidence. It requires a
fresh full benchmark in a new output; the failed campaign remains unchanged.

The fresh guarded execution profile and the requested **7.5-day first job,
20-day later ceiling and 40-day total budget** are documented in
[maintenance continuation](MAINTENANCE_CONTINUATION.md). That profile queues only
the first training allocation after admission, then waits for reviewed resume.
Older frozen source/output remains unchanged.

This is a fresh, isolated candidate workflow. It uses the existing relational
matching model and compiled solver, with the same-node two-A100 stream and
SyncBatchNorm adaptation. It does not alter the queued four-A100 diagnostic
22239265, other campaigns, environments or source snapshots. Actual A100
correctness, memory and runtime admission remain pending until its own benchmark
passes. Earlier GH200 measurements are not A100 admission evidence.

For the early timeout of job 22261944, see the separate
[non-admitting prefix diagnostic](PREFIX_DIAGNOSTIC.md). It observes the original
archived pre-compiler checks without modifying or admitting the failed campaign.
After prefix job 22262957 passed on both ranks, the next probe is the
[compiler qualification diagnostic](COMPILER_DIAGNOSTIC.md).
After compiler job 22265790 stalled in the partitioner and crashed, the separate
[duplicate-heap diagnostic](PARTITIONER_DIAGNOSTIC.md) tests the narrowly scoped
upstream guard without changing installed environments or admitting production.

## Frozen experiment and cost authority

The full State-EV addition remains 2,358,233 parameters / 309 parameter tensors,
eight outer updates and 32 attached solver sweeps, compiled as four blocks of
eight. The exact eager implementation runs during explicit precision audits;
ordinary candidate calls must execute the compiled backend. Compilation failure,
unexpected fallback or compilation inside a timed window fails admission.

Seed 101, the original inputs/preprocessing, continuous streams, CE-only Ranger
training, LR schedule, FP16 training / FP32 inference, global batch 512
(256 per rank), 1,000,000 attempted updates and 50 committed checks are fixed.
Selection retains the first checkpoint at the highest training-time accuracy.
Final routine evaluation is the full 5M validation population. Independent test
events are excluded. No additional full control training is authorized. Comparisons
to historical State-LW-EV remain qualified until its source, recipe, exposure,
population and execution compatibility are audited; these platform adaptations
do not establish an isolated architectural improvement.

The user approved **960 training allocation-hours total**, equivalent to at most
1,920 A100 GPU-hours, with **480 hours maximum per training allocation**. Queue
waiting consumes none of this allowance. Preparation, the disposable benchmark,
completion audit and evaluation/reporting have separate bounded requests; the
960-hour limit is not a claim about their combined cost. Admission requires the
sum of conservatively projected training requests to fit this total. A slower
measured schedule is rejected rather than shortened scientifically.

The measured planner chooses up to nine serial training segments, each no longer
than the submitted allocation ceiling. Requests may be shorter than 20 days.
Each new recovery additionally authenticates all owned training allocations in
Slurm accounting and requires **actual elapsed training allocation time plus
new requested training walltime** to fit the same 960-hour ceiling. Missing,
changed, unknown or active accounting blocks recovery. The allowance cannot be
increased by a resume command. At most eight explicit recoveries are allowed;
these limits do not guarantee completion after arbitrary interruptions or stalls.
Completed reporting also authenticates the terminal training allocation cost and
stores it in `training_allocation_cost.json` and the result metadata.

## Submit the fresh pipeline

After committing/pushing this source and pulling it on **sporcsubmit**, run:

```bash
cd /home/ryreu/atlas/Fresh_check
/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B \
  scripts/submit_part_ev_relational_compiled_sporc.py \
  --mode pipeline --platform sporc --reviewed \
  --max-train-hours 960 --allocation-hours 480 \
  --output checkpoints/part_ev_relational_compiled_sporc/compiled_2a100_s101_40d_v1
```

The output must be new. `--mode plan` displays a read-only proposal. For a
shorter ceiling known before submission, replace `--allocation-hours 480` with,
for example, `120`; the benchmark must establish feasibility with the resulting
extra startup/replay costs. An unmeasured reservation window is not guaranteed.

Initial remote preflight verifies the actual interpreter/compiler, source,
storage reserve, partition/account and initial requests before any submission.
Production feasibility is established later by the actual benchmark. The frozen
pipeline is:

```text
prepare -> benchmark -> summary/admission -> dependent dispatch
  -> training segment(s) -> full-completion gate -> evaluation -> report
```

Dispatch is queued initially and automatically submits one candidate chain after
it independently reconstructs and authenticates benchmark admission. There is no
skip-benchmark route in this family. Preparation requests 60 minutes; benchmark
requests **330 minutes (5.5 hours)**, including shutdown headroom around the
existing five-hour internal bound; summary requests 15 minutes and dispatch
30 minutes. Training/benchmark use one node, one Slurm task, two A100s, eight CPUs
and 128 GiB host memory. Actual scheduler limits and requests are checked again
before production. Final evaluation uses one A100 and its measured request.

## Continue after interruption

Full-state rolling checkpoints are committed every 1,000 attempted updates and
at validation/stop boundaries, retaining latest and previous committed
generations. A graceful deadline/signal attempts an additional checkpoint.
A hard kill can lose the uncommitted tail; recovery uses the last authenticated
complete generation and records continuation, rather than claiming zero loss.

Restoration includes model/BN buffers, RAdam moments, Lookahead slow weights and
counter, GradScaler, successful/skipped/attempted clocks, rank-private CPU/CUDA
RNG, both visible CUDA generators per rank, trimmer state, loader generators,
stream cursors, validation/selection transactions and continuation history.
Stream replay performs no optimizer updates. Compiler caches are rebuildable,
bounded execution artifacts and are not scientific checkpoint state.

Planned segment transitions are automatic. Each successor authenticates its
predecessor's controlled checkpointed exit 75; `afterany` alone never authorizes
continuation. Unexpected failures stop that path for review. The full-completion
gate still requires all 1,000,000 attempts and all 50 committed checks before
evaluation, and reporting requires the complete matching evaluation population.

After all jobs of an interrupted chain are terminal, use the same output:

```bash
/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B \
  scripts/submit_part_ev_relational_compiled_sporc.py \
  --mode resume --reviewed \
  --output checkpoints/part_ev_relational_compiled_sporc/compiled_2a100_s101_40d_v1
```

For a smaller reservation window, add `--resume-allocation-hours 120`, or another
explicit ceiling no larger than the original. The controller rejects a ceiling
too short for measured restoration/replay and a pending validation commit. It
saves an immutable recovery receipt with the restored counters, cost accounting
and recomputed requests; every submission intent binds that receipt. A shorter
request can make partial progress and never certifies full training. Original
attempt boundaries remain authoritative, so already-passed phases may be short
authenticated no-op allocations before the next unfinished phase.

Use `--mode status --output ...` for committed metadata. A corrupt latest
generation requires explicit reviewed `--use-previous`; history and payload
audits must pass before its pointer is selected. Ambiguous submission responses
leave durable unknown intents and block blind retries; use the existing reviewed
`reconcile` / `repair` tools after inspecting the owned Slurm identity. The
controller does not automatically cancel jobs or resume a scientific/numerical
health failure. Old snapshots and cross-platform checkpoints are not imported.

## Verification boundaries

Local CPU tests cover compiled/eager derivatives, genuine learning and populated
restart reconstruction, skip/scaler/BN/private-state semantics, transaction and
completion/evaluation rejection, submission idempotence, source closure,
allocation projection and recovery cost enforcement. They do not establish A100
speed, memory, CUDA/NCCL behavior or production admission. Remote benchmark gates
retain the original numerical tolerances, joint host-memory checks, full-capacity
GPU memory, numerical-health checks, actual loaders/I/O and measured full-schedule
projection. No existing queued job is submitted, cancelled or changed by the
local implementation work.

Recorded local verification (2026-12-25): **124 distinct tests passed** across
the source/restart and updated controller/wrapper runs, using the existing
Python 3.14.3 / PyTorch 2.12.1+cpu / Weaver-core 0.4.17 environment. This includes
CPU FP16 emulation and AOT execution, not CUDA hardware admission. Reproduce with
the five `tests/test_part_ev_relational_compiled_sporc*.py` test files.
