# Reciprocal FP32: five-day retry ending at actual maintenance

The user authorized **five days (`5-00:00:00`, 7,200 minutes)**
and explicitly set the finish deadline to **actual maintenance start:
January 5, 2027 at 08:00 America/New_York**. There is no January 4 or midnight
buffer. A full five-day job must start by **December 31 at 08:00**. At December 30
18:19, approximately 133 hours 41 minutes remained to maintenance, including
13 hours 41 minutes for queueing before the latest start. Slurm admission still
depends on available resources; submitting does not guarantee a start time.
The worker keeps the existing at-least-900-second checkpoint/shutdown reserve
within its allocation and the actual maintenance boundary.
The user confirmed that the preceding 104-hour retry command was not run;
this five-day revision supersedes that unsubmitted request.

## Exact never-started predecessor

The original 114-hour train **22276766** was removed by Slurm as `DEADLINE`,
with `Start=None`, elapsed zero, at December 30 18:00:06. Completion **22276767**
failed on the absent training-complete marker; evaluate **22276768** and report
**22276769** were cancelled. The full benchmark remains admitted: prepare
22273043 / benchmark 22273044 / summary 22273045 under
`reciprocal_v2_fp32_s101_v4`. This retry reuses that exact candidate, original
initialization, recipe and complete 13,240-minute measured recommendation.

The separate controller freezes under `manual_allocation_retry5d`, including
byte-identical historical controller dependencies. The original source,
`manual_allocation_114h`, production authority, journals and failed jobs remain
unchanged. Before submission, live accounting must bind all four exact old jobs
to their recorded owner/account/QoS, commands/dependencies and log paths. The
train must have no start, zero elapsed time, no allocated TRES and a terminal
DEADLINE state; all old jobs must be terminal. Missing or ambiguous evidence
blocks a retry. Any production progress, even a zero-step checkpoint or training
stdout, requires recovery/review rather than fresh initialization. Nothing is
deleted, reset or silently overwritten.

The new `resume_001` operational journal records a reviewed **never-started
first retry**, with a null checkpoint origin. Only this audited origin permits
the original seed-101 first-start path; it is not presented as a checkpoint
resume. The engine's first actual continuation record starts at attempt zero.
Both A100s, FP32 macro/AMP identity, batch 512, Ranger/Lookahead/LR, 1M attempted
updates, 50 validations and all raw numerical/storage/resource gates remain.
The original worker independently reconstructs admission before engine entry.

## Checkpointing and subsequent recovery

The chain is train -> full-completion check -> evaluate -> report. An incomplete
checkpointed stop returns 75, blocks evaluation and submits no additional
training automatically. Complete native checkpoints include model/buffers,
Ranger and Lookahead state, both rank scalers/RNG, private loader generators,
trimmer and stream/cursor state. The engine keeps its two-generation retention.
After maintenance ends **January 5 at 20:00**, reviewed `resume` audits a real
complete checkpoint and requests measured remaining work, replay, I/O, startup
and the original margin/reserve. The next journal is `resume_002`; the first-start
retry uses one of the existing eight recovery journal slots. Hard kills may lose
an uncommitted tail; no exact progress is invented beyond the saved state.

## Commands

Commit/push locally, then pull on SPORC. Use this retry wrapper for start, status,
review and subsequent resume; the historical 114-hour wrapper remains historical.

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
RECIP_FP32="$PWD/checkpoints/part_ev_reciprocal_v2_fp32_sporc/reciprocal_v2_fp32_s101_v4"
bash sbatch/submit_part_ev_reciprocal_v2_fp32_sporc_retry5d.sh \
  --mode plan --output "$RECIP_FP32"
bash sbatch/submit_part_ev_reciprocal_v2_fp32_sporc_retry5d.sh \
  --mode start --reviewed --output "$RECIP_FP32"
bash sbatch/submit_part_ev_reciprocal_v2_fp32_sporc_retry5d.sh \
  --mode status --output "$RECIP_FP32"

# After maintenance and all old jobs terminal, if a real checkpoint is incomplete:
bash sbatch/submit_part_ev_reciprocal_v2_fp32_sporc_retry5d.sh \
  --mode resume --reviewed --output "$RECIP_FP32"
```

Unknown acknowledgements block duplicates and require reviewed `reconcile`
with `--journal resume_001 --phase PHASE --job ID`. A known partial chain uses
`repair --reviewed --journal resume_001` to submit only its missing tail.
The original complete-training audit still governs evaluation/reporting.

Local tests use synthetic metadata, fake scheduler commands, real Git/archive
snapshots and CPU model execution. They submit no jobs and read no JetClass
events. Live accounting, resource/storage admission, A100 shutdown, long ROOT
replay and eventual production completion remain remote checks.

## Local verification

The authorized five-day revision passed all **37 retry/source tests in 20.26
seconds**, including exact five-day scheduler requests, latest-start arithmetic,
original-history preservation, zero-progress guards, checkpoint-bound recovery,
complete committed source freezing, cold planning and Bash syntax/LF checks.
The engine/model and the historical 114-hour controller were not changed.

The previous 104-hour retry/historical/source/engine suite passed **71 tests in 77.93
seconds** on Python 3.14.3 / Torch 2.12.1+cpu. After explicitly scoping the
archived `sacct` timestamps to Eastern time, all **37 retry/source checks passed
again in 22.20 seconds**. No installed environment was modified.

Current checks cover exact five-day requests and the actual-maintenance deadline,
the December 31 08:00 latest start and December 30 queue-time arithmetic,
rejection of the old January 4 worker cutoff, shutdown reserve and bad-clock
handling, all four exact predecessor jobs, substantive scheduler identity,
nonterminal/missing/foreign accounting rejection, any zero-step or later
production progress rejection, full raw admission and historical source
binding, duplicate/unknown-acknowledgement and missing-tail guards, first actual
attempt-zero bookkeeping and subsequent checkpoint-bound `resume_002`.

Real Git/archive/cold-subprocess tests retain both independent snapshots,
reject corruption and dirty/missing dependencies, and exercise read-only
planning and Bash LF/syntax checks. Nine new Python files pass Python 3.10
grammar checks. The 20-file combined controller source is under 100 KiB,
within the original 1-MiB allowance, with no dataset/checkpoint copy.

Historical engine regression includes the actual two-process Gloo reciprocal
FP32 model, a deadline pause after five attempts, restoration through 14 and
comparison with uninterrupted execution under the original bounds. Both rank
RNG/scaler/private-loader state matches exactly; one coordinated AMP overflow
leaves 13 successful updates and one skip. New entry gates and archival
authority are tested with synthetic scheduler metadata; actual CUDA/ROOT
operation of this retry remains a remote check.
