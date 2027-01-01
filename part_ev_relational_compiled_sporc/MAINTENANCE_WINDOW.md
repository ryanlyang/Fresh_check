# Submission-time cap twelve hours before maintenance

For the **next production continuation from the saved 300,000 attempts**, the
current checkout CLI supports `--maintenance-buffer-hours 12`. It reads the
live `tier3` node/GRES inventory, identifies nodes with at least two A100s, and
finds the earliest upcoming `MAINT` reservation intersecting those resources.
It does not assume the reservation dates pasted earlier are still current.

The calculation is:

```text
cutoff = maintenance start - 12 hours
allocation ceiling = min(existing frozen ceiling,
                         any smaller explicit recovery ceiling,
                         floor((cutoff - current submission time) / 1 hour))
```

Rounding down preserves compatibility with the existing whole-hour frozen
resume API. The report prints the reservation identity, matching nodes, its
start/end, the absolute cutoff, calculation time, selected hours/minutes and
latest end **if an allocation starts at that calculation time**. Naive Slurm
timestamps use the submit host's local timezone, as does `scontrol`; arithmetic
uses aware UTC times. Expired and unrelated reservations are excluded. Active
maintenance, unknown scope/time, missing A100 resources, no established upcoming
reservation or less than one whole hour before the cutoff prevent invocation
of recovery. The reservation is read afresh for every invocation.

This is an allocation-duration ceiling, as requested for the "if it starts
right now" case. Slurm walltime runs from the actual allocation start. Queue
delay, controller/preflight time and preceding chain stages therefore reduce
the buffer. This option does not add `--deadline`, alter pending jobs, or claim
an absolute stop time regardless of start. Recompute for each later recovery;
do not reuse a printed number hours later. See the primary
[Slurm walltime and scheduling documentation](https://slurm.schedmd.com/sbatch.html#OPT_time).

If the previously reported reservation still starts **2027-01-05 at 08:00
cluster local time**, the target cutoff is **2027-01-04 at 20:00**. The live
preview establishes the actual dates and duration instead of hardcoding them.

## Preview now without submitting

On sporcsubmit, using the **current checkout entry point**:

```bash
cd /home/ryreu/atlas/Fresh_check &&
git pull --ff-only &&
/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B \
  scripts/submit_part_ev_relational_compiled_sporc.py \
  --mode maintenance-plan --maintenance-buffer-hours 12 \
  --output checkpoints/part_ev_relational_compiled_sporc/cooperative_2a100_s101_first180h_40d_v1
```

The preview reads source/launch metadata and live scheduler information. It
creates no output, changes no checkpoint/marker, and submits no job.

## Apply to recovery only after loader-failure review

When that separate review permits recovery, use the same current checkout
entry point with:

```bash
/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B \
  scripts/submit_part_ev_relational_compiled_sporc.py \
  --mode resume --reviewed --maintenance-buffer-hours 12 \
  --output checkpoints/part_ev_relational_compiled_sporc/cooperative_2a100_s101_first180h_40d_v1
```

The current CLI computes the shorter ceiling, then delegates to the campaign's
**unchanged frozen worker/controller**, forwarding only the already-supported
`--resume-allocation-hours` argument. Existing archived parsers do not need the
new maintenance option. Original launch/production metadata, source snapshots
and checkpoint authority remain unchanged. Ordinary resume without this option
keeps its prior behavior. The option is rejected for benchmarks, initial
pipelines, dispatch and other stages.

The frozen controller still authenticates the checkpoint/history, terminal
owned jobs and elapsed cost; checks measured minimum restore/replay and
validation-commit feasibility; and enforces the 20-day per-allocation / 40-day
total limits. It can request less than the computed ceiling for a short phase.
The existing phase order and attempted-update boundaries do not change. This
cap applies to each training allocation, not to the total elapsed span of a
multi-job chain. The remaining 700,000 attempts and 35 checks, Ranger/LR/scaler,
RNG/loader/trimmer state and completion/evaluation gates are unchanged.

**The recorded `loader_failure.json` remains a recovery blocker.** Calculating
the maintenance cap neither clears that marker nor supplies loader-failure
review or production admission. The separate loader-exit diagnostic retains
its 45-minute walltime and zero optimizer updates.

## Verification

On 2027-01-01, **116 distinct local cases passed**: 30 maintenance-window
cases, 85 existing maintenance/recovery cases and the existing explicit
loader-failure resume-rejection case. Overlapping reruns are counted once.

Deterministic clock and fake-Slurm tests cover the twelve-hour calculation,
whole-hour rounding, live recomputation, GPU/node scope, expired/active/missing
reservations, malformed inputs, smaller explicit ceilings, frozen-controller
argument compatibility and read-only preview. Existing maintenance/recovery
and loader-failure rejection tests remain applicable. No remote checks or
submissions are performed by local verification.
