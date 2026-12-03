# Routing-only production from the passed SPORC benchmark

This independent dispatcher admits **only selective depth routing** from the
already-passed two-A100 benchmark. It does not rerun preparation or the GPU
benchmark, train a control, alter the original launchers, or manage other jobs.
It is not a recovery mechanism for the separate multiple-learned-modes failure.

The reviewed benchmark is:

```text
/home/ryreu/atlas/Fresh_check/checkpoints/part_ev_depth_routing/depth_maskfix_20261202T184720Z
```

Its benchmark job was `22196927`; summary job `22196928` passed. Its original
`control_mode=fresh` and `auto_production=false` remain unchanged. Do **not** use
the old paired `--mode dispatch` command to submit this candidate-only run.

## What gets queued

Exactly three jobs, without an array or a new control training:

| Job | Allocation | Walltime from passed evidence | Dependency |
|---|---|---:|---|
| `evdrc_train` | tier3, two same-node A100s, 8 CPUs, 128 GiB host RAM | 273 h (11 days 9 h) | None |
| `evdrc_evaluate` | tier3, one A100, 8 CPUs, 128 GiB host RAM | 4 h | `afterok` training |
| `evdrc_report` | tier3, 2 CPUs, 8 GiB host RAM; no GPU | 1 h | `afterok` evaluation |

These are allocation limits, not guaranteed runtimes or queue-start estimates.
The launcher recomputes admission from the immutable raw benchmark evidence and
uses its recommendation, not hard-coded training/evaluation limits. It rejects
recommendations exceeding live partition limits instead of shortening training.

The unchanged scientific setup is seed 101, 2,501,270 parameters, global batch
512 (256 per rank), two-rank SyncBatchNorm, native AMP training/FP32 validation,
Ranger and the original full schedule: 1,000,000 attempted updates, 50 checks
of 1,280,000 validation jets at 20,000-update intervals. Checks are **not** full
dataset epochs. Final evaluation uses the accuracy-selected whole-model
checkpoint on the 5M validation population; it is not an independent test.

## Queue on sporcsubmit

First commit and push these new files locally. On SPORC, pull them, then run:

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only

  ROUTING_BENCH="$(realpath -e checkpoints/part_ev_depth_routing/depth_maskfix_20261202T184720Z)"
  ROUTING_ONLY="$(pwd -P)/checkpoints/part_ev_routing_candidate/routing_only_$(date -u +%Y%m%dT%H%M%SZ)"
  printf 'Routing-only output: %s\n' "${ROUTING_ONLY}"

  bash sbatch/submit_part_ev_routing_candidate.sh \
    --mode plan --benchmark "${ROUTING_BENCH}" --output "${ROUTING_ONLY}"

  bash sbatch/submit_part_ev_routing_candidate.sh \
    --mode submit --benchmark "${ROUTING_BENCH}" --output "${ROUTING_ONLY}" \
    --reviewed

  squeue --me -o '%.18i %.40j %.12T %.12l %R'
)
```

`plan` is read-only. `submit --reviewed` freezes the committed controller source
into the new output, revalidates the original benchmark, checks disk headroom
and Slurm requests, and submits the three production jobs immediately. It does
not queue another benchmark. Use a fresh canonical output path as above.

If initial submission fails before any job is queued (for example, a Slurm
limit or disk-space check), inspect its journal first. The already-frozen new
output can be explicitly dispatched again without freezing different code:

```bash
bash sbatch/submit_part_ev_routing_candidate.sh \
  --mode dispatch --output "${ROUTING_ONLY}" --reviewed
```

A completely recorded chain returns its existing job IDs; a partial or ambiguous
journal blocks rather than submitting duplicates. Do not edit frozen files to
make a retry pass.

The existing SPORC interpreter is reused without installing or changing anything:

```text
/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python
```

Both the pinned environment and vetted scientific-source closure must still
match the passed evidence. Source or environment drift fails closed; it is not
silently approved or benchmarked again. The controller also checks the original
benchmark/probe hashes, prepared data inventory/preprocessing metadata and GPU
identity. No test dataset is opened. The disk gate reserves only this candidate's
remaining outputs plus the shared 4-GiB reserve, not all speculative foreign
campaign reservations. Monitor free space during concurrent runs.

The donor may record `bin/python3.10` while the platform configuration says
`bin/python`. These are accepted only when their resolved executable paths are
equal; the original recorded path is retained. Environment validation is still
performed by the unchanged donor protocol. A different interpreter is not
approved merely because its filename or directory looks similar.

If an older controller failed at `load_launch` with the literal-path mismatch,
no Slurm jobs or production owner were created. After committing/pushing/pulling
this correction, rerun the initial `plan`/`submit` block with a **new timestamped
output**. Do not retry `dispatch` on that old frozen output: its source still
contains the old check. Preserve it and the passed benchmark unchanged; no GPU
benchmark rerun is needed.

## Isolation and duplicate prevention

The passed benchmark's source, launch, campaign, raw timing records, probes and
summary are read-only. Training starts freshly at seed 101, never from benchmark
probe weights. Original scientific model/runtime/optimizer/data/restart functions
are imported from that frozen source. The adapter binds the **same trainer code
objects** to a private namespace: only artifact/admission protocol calls and the
allowed arm list differ. It does not modify the original module globals or
reimplement tensor operations. The separate controller SHA and original scientific
source SHA are both bound into the production provenance.

All new checkpoints, logs, evaluation outputs and reports live under
`ROUTING_ONLY`, not the donor. Later pulls do not replace queued workers: both
the new controller and original scientific snapshot are hash-checked on use.

Submission takes the same registry locks as the original dispatcher. It writes
one comparison-owner record in the original benchmark's **parent registry**
(`sporc_<science hash>.production-owner.json`), pointing to the new routing-only
output. The unchanged original paired dispatcher then refuses to launch a
duplicate control/routing chain. This does not overwrite a pre-existing owner
and does not create a native-control ownership record. An existing original
production, another owner, or uncertain/partial submission journal blocks new
submission for manual reconciliation. No `scancel`, requeue, or modification of
any existing job is performed. Tigris and unrelated campaigns remain untouched.

## Review, progress and explicit recovery

Use the printed new output path, not the original benchmark path:

```bash
bash sbatch/submit_part_ev_routing_candidate.sh --mode review --output "${ROUTING_ONLY}"
bash sbatch/submit_part_ev_routing_candidate.sh --mode status --output "${ROUTING_ONLY}"
```

`review` reauthenticates admission; `status` reads JSON sidecars/logs and the
scheduler, showing completed validation accuracies and last logged progress to
the next validation boundary. Status is not a checkpoint audit; validation itself
has no live percentage.

The unchanged trainer saves a complete latest state every 1,000 attempted
updates and around validation: model/buffers, Ranger moments/slow weights,
Lookahead progress, scaler, both ranks' RNG/trimmer states, stream cursors, best
selection and elapsed counters. Pre-walltime signals request a safe save/exit;
interrupted validation is rerun transactionally. Recovery replays the same
streams to the saved cursors and counts replay against allocation time. It does
not resume from best weights or add updates/checks.

After a genuine interruption, inspect the logs and old jobs first. Only after
all prior chain jobs are terminal, explicitly request recovery:

```bash
bash sbatch/submit_part_ev_routing_candidate.sh \
  --mode resume --output "${ROUTING_ONLY}" --reviewed
```

Recovery authenticates the latest complete checkpoint and ownership, records a
separate retry ledger, and queues only unfinished routing training (if needed),
evaluation and report. It never cancels dependent jobs automatically. Incomplete
accounting or ambiguous submission intent requires reconciliation, not a blind
retry with a new output path.

Final audited outputs are:

```text
production/reports/routing_candidate_report.json
production/reports/routing_candidate_report.md
```

They contain the candidate's full validation curve, selected accuracy/AUC and QCD
rejection (including raw counts/intervals in JSON). No fresh matched-control,
independent-test or multi-seed claim is made.

## Local verification

```text
.venv/Scripts/python.exe -m pytest tests/test_part_ev_routing_candidate_launcher.py tests/test_part_ev_routing_candidate_protocol.py tests/test_part_ev_routing_candidate_engine.py tests/test_part_ev_routing_candidate_worker.py -q
```

Tests cover immutable donor/controller isolation, raw-evidence reauthentication,
exactly three mocked Slurm submissions, the real old-dispatcher ownership
interlock, ambiguous intents, terminal-only recovery, unchanged trainer code
objects, full-state roundtrips, interrupted-validation replay, full 50-check
completion auditing, report/status scope and runtime handoff. CPU tests and
mocked Slurm checks are not a new A100 measurement: the passed frozen two-A100
benchmark remains the GPU admission evidence.
