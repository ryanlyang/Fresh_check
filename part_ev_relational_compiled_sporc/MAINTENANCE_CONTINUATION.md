# Guarded relational matching: first 7.5 days, then reviewed continuation

**Update after benchmark 22266074:** the initial campaign below failed during
loader retirement. Use the new output and current submission command in
[cooperative loader retirement](LOADER_RETIREMENT.md). The allocation policy in
this document is unchanged; its original command remains historical context.

Job **22265951** passed the independent prefix, compiler value/gradient
qualification and full-capacity synthetic profile on both A100 ranks with the
process-local duplicate-heap guard. Its supplied summaries also confirm
restoration of the original function and unchanged installed source. This
supports integrating that same guard; it is not full benchmark admission,
production-runtime evidence or a scientific performance result. The earlier
unknown-opcode crash was not reproduced in that successful diagnostic; its
precise cause has not been established.

The fresh execution policy is
`relational_same_node_A100_compiled_partitioner_guard_v2`. It retains the exact
model, equations, dimensions, initialization, precision, gradient/tolerance
policies and four compiled eight-sweep blocks. The installed Python 3.10.21,
Torch 2.5.1+cu118, Triton 3.1.0 and partitioner-file hash remain pinned. Each
actual worker installs the guard only in memory for its execution session and
restores it on scope exit. Preparation and source/environment admission
authenticate the loaded code against the installed source. Compiler and final
benchmark records must show the active guard and matching prepared AST/source
identity; missing, CPU-only, inactive or changed guard evidence blocks admission.
No compiler errors are suppressed and no eager fallback is introduced.
Repeated environment audits inside an active execution session authenticate
both the saved original code and the active guarded code without disabling it.

The guard helper and this operating policy are included in the frozen source
closure. Compiler objects and caches remain outside scientific checkpoints.
Old frozen campaigns, diagnostic copies, environments and jobs are unchanged.
This is a fresh source/policy identity, not a retrofit into an earlier output.

## Requested allocation policy

- **First production allocation: exactly 180 hours (7 days 12 hours).**
- **Later training allocations: at most 480 hours (20 days) each.**
- **All training allocations combined: at most 960 hours (40 days).**
- Same node, **two A100s**, local 256 per rank / global batch 512.
- The scientific trajectory is still seed 101, CE/Ranger with the fixed LR,
  **1,000,000 attempted updates and 50 committed validation checks**.

`--first-allocation-hours 180` is separate from `--allocation-hours 480`.
Setting only the latter to 180 would permanently limit later allocations too.
The first-job option explicitly selects a manual pause: initial dispatch
submits **only the first training job**, even when its completed-check target is
reached early. Later training, full-completion, evaluation and reporting jobs are
deferred until a reviewed resume after maintenance. Repeating dispatch cannot
submit that tail or create a second initial training job.
A deliberate checkpointed pause uses exit code **75**, which Slurm may display
as `FAILED|75:0`. Its authenticated stop/checkpoint records distinguish that
expected pause from an unexpected failure; scheduler state alone is insufficient.

The full benchmark still measures correctness, numerical health, memory,
complete-state restart, actual loading/I/O and runtime. It must establish
feasibility for the complete trajectory within the same 40-day allowance. The
planner chooses the largest complete 20,000-attempt prefix that fits the first
allocation with the existing margin, then bounded later segments covering all
remaining attempts/checks. It includes startup/requalification, checkpoint I/O,
both streams' increasing replay, interrupted-check allowance, and additional
manual-resume overhead. Its first reservation is 180 hours, even if the measured
prefix is expected to finish sooner. It rejects infeasibility rather than
clamping required work, cutting the science budget or extending the total cost.

The initial pipeline remains:

```text
prepare -> full benchmark -> summary/admission -> initially queued dispatch
  -> first training allocation -> deliberate checkpointed pause
  -> reviewed resume after maintenance -> remaining training allocation(s)
  -> full-completion gate -> full-5M validation evaluation -> reporting
```

Benchmark: **330 minutes (5.5 hours)**, retaining the five-hour internal bound.
Preparation: 60 minutes. Summary: 15 minutes. Dispatch: 30 minutes. Admission
is independently reconstructed by summary and dispatcher; the passing
diagnostic is never substituted for the new benchmark. Missing or failed
benchmark evidence still blocks all automatic production.

## Initial submission on sporcsubmit

After publication, run once with this **new output**:

```bash
cd /home/ryreu/atlas/Fresh_check &&
git pull --ff-only &&
/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B \
  scripts/submit_part_ev_relational_compiled_sporc.py \
  --mode pipeline --platform sporc --reviewed \
  --max-train-hours 960 --allocation-hours 480 --first-allocation-hours 180 \
  --output checkpoints/part_ev_relational_compiled_sporc/partitioner_2a100_s101_first180h_40d_v1
```

`--mode plan` is read-only. The existing environment/source/storage and live
partition/account/request preflight runs before actual submission. Do not reuse
an existing output or retry an unknown submission acknowledgement. A walltime
cap is a duration from allocation start, not an absolute maintenance deadline;
the scheduler still determines placement around reservations.

## Resume the same trajectory after maintenance

Wait until all previously submitted jobs for this campaign are terminal, then
run on sporcsubmit:

```bash
cd /home/ryreu/atlas/Fresh_check &&
REL_OUT=checkpoints/part_ev_relational_compiled_sporc/partitioner_2a100_s101_first180h_40d_v1 &&
/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B \
  "$REL_OUT/source/scripts/submit_part_ev_relational_compiled_sporc.py" \
  --mode resume --reviewed \
  --output "$REL_OUT"
```

The frozen ceiling is 480 hours for recovery; measured requests may be shorter.
This is a continuation of the same run, not a fresh seed or additional full
training. The controller authenticates the complete latest checkpoint/history
and owned Slurm elapsed time, then checks **actual time already used plus all
new reserved training requests** against 960 hours. It freezes each recovery
receipt and its exact requests before submitting. Missing accounting, active or
ambiguous jobs, corrupt state and recorded health failures block recovery.

Original attempt boundaries remain fixed. A completed earlier phase may use a
short authenticated no-op allocation before unfinished phases; the measured
requalification/replay and reserved cost are included. Planned later transitions
retain the existing authenticated exit-75 predecessor checks. An unexpected
failure requires review. Another reviewed resume can be used if a later chain
is interrupted, within the unchanged eight-recovery and 40-day limits.

Rolling full-state checkpoints remain every 1,000 attempts and at validation/
stop boundaries, retaining latest and previous committed generations. Restore
includes the model/buffers, RAdam and Lookahead state, scaler, attempted/success/
skip clocks, private RNG and both visible CUDA generators per rank, trimmer,
loader generators/cursors and validation/selection transactions. Raw replay
performs no optimizer updates. A hard kill can lose the uncommitted tail; it
does not reset the LR or scientific counters. Storage budgets are unchanged.

Partial progress cannot authorize evaluation. The existing full-completion gate
authenticates all 1,000,000 attempts, all 50 checks, continuation bookkeeping and
the selected checkpoint. Completed reporting still requires matching prediction
chunks for the complete routine 5M validation population. No independent test
data is opened.

## Local verification

On 2026-12-26, the **220-test** combined workflow, mathematical/gradient,
learning, populated restart, controller, continuation and diagnostic suite
passed. After the last preflight edge cases were added, the **117-test**
maintenance/guard/recovery/continuation/wrapper run also passed. These are
overlapping suites, not 337 distinct tests. The local runtime is Python 3.14 /
CPU Torch 2.12.1; it does not establish A100 production admission. Remote-only
environment, numerical, restart, capacity and measured-runtime gates remain
mandatory for the fresh campaign.
