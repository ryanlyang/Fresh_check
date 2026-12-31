# Replace the pending five-day reciprocal job with four days eight hours

The user explicitly authorized cancelling the unstarted five-day chain and
queueing **four days eight hours (`4-08:00:00`, 6,240 minutes)** instead.
The deadline remains **actual maintenance start: January 5, 2027 at 08:00
America/New_York**. The latest possible start is **January 1 at midnight**.
Normal checkpoint/shutdown reserve remains inside the allocation.

The exact replaced jobs are train **22277046**, completion **22277047**,
evaluate **22277048**, report **22277049**, recorded in `resume_001`.
The earlier 114-hour `production` chain, including never-started train
22276766, and all its metadata are retained. The passed v4 benchmark
22273044, original candidate/initialization, full 13,240-minute recommendation,
precision/recipe, million attempted updates, 50 validations and resource/storage
and numerical gates remain. No benchmark or extra control training is run.

## Replacement transaction

The separately frozen controller lives under `manual_allocation_retry4d8`.
Its source includes byte-identical dependencies for the five-day and 114-hour
controllers; all three source manifests are checked by the worker. Its authority
binds both historical authorities and immutable journals. Every operation
reconstructs raw admission and exact job request identity.

Before altering the queue, the controller validates storage, live maintenance,
resource ceilings and prospective requests. It requires the exact old four-job
chain to be owned, PENDING, runtime zero and restart count zero, with exact
account/QoS, commands, dependencies and log paths and no production progress.
It records a durable intent, holds the entire chain, rechecks held/pending
state, then uses [pending-only cancellation](https://slurm.schedmd.com/scancel.html#OPT_state)
on those exact four IDs. It confirms every cancellation and authenticates
terminal accounting with no training start, zero elapsed time and no allocated
resources before creating another training job. A changed/running job stops the
operation. Uncertain or partial actions do not release holds or create another
training job automatically.

The action journal `replacement.json` records intents/results; all old source,
submission and checkpoint files remain. No payload is deleted or reset. If the
old chain is already terminal, only authenticated cancelled/expired never-started
training permits the replacement. Any checkpoint, continuation, health failure,
selected weights, validation transaction or previous training stdout blocks
fresh initialization. The replacement's `resume_002` origin explicitly records
an unstarted replacement with a null checkpoint; it does not invent a resume.

Duplicate complete submissions return the existing IDs. Unknown new-job
acknowledgements block blind retries. Missing tails require reviewed repair and
cannot submit another training root. On a controlled incomplete stop, the
unchanged engine saves full Ranger/Lookahead/model/buffer/both-rank scaler/RNG,
private generator, trimmer and stream/cursor state and returns 75. Completion
still requires all training before evaluation/reporting. After maintenance ends
January 5 at 20:00 and all old jobs are terminal, manual resume uses the actual
checkpoint and measured remaining work/replay; its next journal is `resume_003`.

## Commands on SPORC

Push the committed files locally first, then:

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
RECIP_FP32="$PWD/checkpoints/part_ev_reciprocal_v2_fp32_sporc/reciprocal_v2_fp32_s101_v4"
bash sbatch/submit_part_ev_reciprocal_v2_fp32_sporc_retry4d8.sh \
  --mode plan --output "$RECIP_FP32"
bash sbatch/submit_part_ev_reciprocal_v2_fp32_sporc_retry4d8.sh \
  --mode replace --reviewed --output "$RECIP_FP32"
bash sbatch/submit_part_ev_reciprocal_v2_fp32_sporc_retry4d8.sh \
  --mode status --output "$RECIP_FP32"
```

For a known partial new chain: `--mode repair --reviewed --journal resume_002`.
For an unknown acknowledgement: inspected, reviewed `reconcile` with
`--journal resume_002 --phase PHASE --job ID`. After maintenance, the same
wrapper's `--mode resume --reviewed` restores saved progress. A partial old
cancellation requires inspection of the exact old IDs; after all are confirmed
terminal and never started, explicitly repeating `replace --reviewed` can safely
continue without issuing cancellation again.

Local verification uses fake scheduler calls and synthetic metadata. It cancels
or submits no real jobs and opens no JetClass events. Live Slurm state, admission,
A100 checkpoint shutdown, long ROOT replay and final completion remain remote
checks. Replacing a pending job discards its old queue position; a shorter
request does not guarantee an immediate start.

## Local verification

**111 tests passed in 93.90 seconds** on Python 3.14.3 / Torch 2.12.1+cpu.
Forty replacement/source cases cover exact job identity and requests, preflight
before cancellation, hold/recheck races, pending-only cancellation, terminal
zero-execution proof, preservation of both earlier journals/authorities,
nonterminal/foreign/changed jobs, invalid locks and any production-progress
rejection, durable interruption records, cancellation acknowledgement lag,
idempotence even while a training lock is active, unknown new acknowledgements,
missing-tail repair without another train, native attempt-zero bookkeeping,
archival proof validity after new progress and real-checkpoint-bound
`resume_003` allocation projection.

The 71 earlier retry/controller/source/engine checks also pass. The real
two-process Gloo reciprocal FP32 engine test checkpoints after five attempts,
resumes to 14 and compares with uninterrupted training under the original
bounds, with exact serialized rank RNG/scaler/private-loader state and one
coordinated overflow. This is CPU evidence; cancellation/new scheduler entry
are tested against synthetic scheduler records, not live Slurm.

Real Git/archive and cold subprocess checks authenticate the complete source,
reject dirty/missing/corrupt dependencies and exercise read-only planning and
Linux Bash syntax/LF. Ten new Python files pass Python 3.10 grammar checks.
The 31-file frozen source is below 150 KiB, within the original 1-MiB allowance.
The POSIX training lock must remain empty; the Windows-only local guard checks
the existing helper's repeated zero-character markers without reading its
mandatory-locked first byte. Both older controllers and all shared model/engine
files remain unchanged.
