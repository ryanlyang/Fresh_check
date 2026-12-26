# Compiler qualification after the passing prefix

The supplied summaries for prefix diagnostic **22262957** show all seven
independent checks passing on both ranks. The prefix took 96.535 and 96.517
seconds respectively; archived environment loading took approximately 33.19
seconds per rank. The mathematical check took approximately 35.37 seconds and
the execution check 21.11 seconds. These stages are nested; do not sum the
reported largest durations as independent costs.

This run did not reproduce the 5.5-hour timeout of benchmark **22261944**.
It does not prove where that original run stopped: transient node, filesystem,
driver or contention conditions could differ. Compiler qualification and the
subsequent full-capacity compiled profile are the next unobserved stages to
inspect. No numerical failure, architectural performance gain or completed
production admission has been established by the passing prefix.

## Scope and invariants

`--stage compiler` uses the same diagnostic infrastructure with a separate
schema, request, job name and fresh output. It repeats the original startup and
seven independent checks before following the original next two benchmark
calls, preserving their order and prior initialization/execution conditions:

1. The archived `verification.compiler_checks`: original FP64 length-3 and
   FP32 lengths 1, 2, 3, 7, 17, 65, 97 and 128 sweep comparisons; complete
   FP32/AMP model comparisons; and complete two-rank gradient comparisons.
2. The archived `compiled_profile`: global batch 512, local 256, length 128,
   ten disposable warmup attempts and one profiled attempt, with the original
   backend-execution, numerical-health and no-recompilation requirements.

There is no alternative solver, new precision policy, gradient detachment,
smaller fixture, tolerance revision, backend fallback, compiler option or
optimizer change. The same pinned x86 compiler, one compilation thread per
rank, four-by-eight sweep program, native checkpoints and full attached
gradients are used. Existing source and campaigns are read-only.

Observers record per-case entries, backend-build entries/exits and each
full-capacity attempt. They preserve arguments, return values, ordinary result
containers and the original numerical comparisons. Per-rank stage files and
60-second native Python stack dumps survive a later timeout. Completed prefix,
compiler-qualification and profile proofs are each saved immediately, without
waiting for a peer to publish its copy. Progress/failure records distinguish
completed earlier stages from an interrupted later stage.

The original host sampler remains active through these stages. Instrumentation
adds diagnostic I/O, so stage/profile durations are not clean throughput
measurements and must not be substituted into production feasibility estimates.
Stack locations do not alone prove a compiler deadlock or identify a slow GPU
kernel. A failure or incomplete case remains a failure/incomplete case; no green
summary substitutes for missing proof.

The request remains **30 minutes, one node, one Slurm task, two A100s, eight CPUs,
128 GiB host memory**. Its single-minute warning is diagnostic-specific. The
total disposable directory bound is **1 GiB**, to accommodate the unchanged
shared **512-MiB compiler-cache limit**, proof records and logs. This bound is
checked at progress publication, and preflight requires the bound plus the
existing 4-GiB free-space reserve. A blocked call can postpone a storage check;
the allocation still has the fixed 30-minute walltime. There are no automatic
retries or file deletions.

This consumes at most one A100 GPU-hour per requested allocation, separately
from the reviewed production-training allowance. No dataset event payloads,
independent test data, production checkpoint or old compiler cache is used.
All optimizer attempts here use disposable synthetic fixtures. They neither
initialize production nor alter its 1,000,000-attempt/50-check budget.

## Queue on sporcsubmit

After publishing/pulling the updated three helpers, run once with a fresh output:

```bash
cd /home/ryreu/atlas/Fresh_check &&
git pull --ff-only &&
/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B \
  scripts/submit_part_ev_relational_prefix.py --mode submit --stage compiler \
  --campaign checkpoints/part_ev_relational_compiled_sporc/compiled_2a100_s101_40d_v1 \
  --output diagnostics/relational_compiler_22261944_v1
```

The one job is **`evrel_compile_diag`**. `--mode plan` is read-only. Prefix mode
remains the default and its already-frozen diagnostic/result files are unchanged.
The four-A100 diagnostic **22239265** and other running jobs remain untouched.

## Inspect after completion or timeout

Start with `rank_0_progress.json`, `rank_1_progress.json`, and the last 100 lines
of each `rank_N_stacks.log` in the new output. Progress identifies the active
case, compiler backend or full-capacity attempt. Intermediate files are:

- `rank_N_prefix_result.json`: completed independent prefix proof.
- `rank_N_compiler_checks.json`: completed compiler qualification proof.
- `rank_N_compiled_profile.json`: completed full-capacity profile proof.
- `rank_N_result.json`: full diagnostic completed and source rechecked.
- `rank_N_failure.json`: handled exception, with earlier-stage completion flags.

Every record remains `authorizes_training=false` and
`production_submission=false`. The diagnostic creates no `benchmark.json` and
submits no dispatcher, production, continuation, evaluation or reporting job.
Passing every diagnostic stage still leaves the full real-data benchmark and
independent summary/dispatcher admission required. The original benchmark's
five-hour internal deadline and 5.5-hour allocation have not been changed.

Local verification includes genuine CPU/AOT value and gradient comparisons for
all nine original sweep fixtures, plus labelled controller scaffolding for
CUDA-only full-model/DDP/profile routing, stage-bound requests, immutable
bundles, original-record/result preservation, failure restoration and partial
proof publication. CPU scaffolding is never A100 qualification evidence. The
remote compiler/profile outcome remains pending.

Recorded local verification on 2026-12-26: **123 tests passed** across the
prefix/compiler diagnostic suites and related controller/continuation/wrapper
regressions. The real CPU/AOT sweep test preserves all nine archived fixtures
and their original value and four-input-gradient bounds. No remote checks or
job submissions were performed by local verification.
