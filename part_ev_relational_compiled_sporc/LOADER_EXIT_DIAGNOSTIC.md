# Loader-exit observation for the saved 300k run

Job **22267877** reached its declared 300,000-attempt first-segment boundary,
committed validation check 15 and saved complete state before raising the
intended exit code 75. The `finally` cleanup then rejected the training loader
on both ranks with `Worker shutdown did not produce clean zero exits and a
stopped pin thread`. This replaced the intended exit with an exception and
prevented `stops/22267877.json` from being written. The subsequent missing-stop
error is secondary. The generic cleanup exception does not distinguish a live
worker, an abnormal exit, an exit code not yet available, or a live pin thread.
It is not evidence by itself of another SIGABRT, OOM or a model numerical failure.

The user ran the frozen read-only full-payload audit on 2026-12-31. It passed
source inventory, checkpoint bytes/state and the 15 committed validation checks
at **300,000 attempted updates**; `loader_failure.json` remains present. The
reported counters are 299,868 successful updates and 132 AMP skips. The recorded
best training-time validation accuracy is 85.57109375% at check 14; this is a
preliminary selection-stream result, not a final or independent-test score.
No fresh training or reset is needed to preserve this saved trajectory.

## Purpose and boundaries

The new diagnostic runs **one same-node two-A100 job**, requesting **45 minutes,
eight CPUs and 128 GiB**. It reads disposable native train/validation streams
with the frozen YAML, seeds, sharding, batch sizes, workers, spawn context,
pinning and prefetch settings. It does not restore or train the model, run an
optimizer, calculate classification metrics, tune a scientific parameter, open
independent test events, alter the RC environment, or submit production.
Startup retains archived source/environment/preparation checks.

Two fresh cycles each consume 276 training batches per rank and a full
1.28M-event validation-stream read on root (2,500 batches of 512). The prefetched
training streams remain idle during that read and a further fixed 30-second
idle interval. This approximates the idle/queued-loader condition at a validation
boundary without replaying three days of training. It cannot reproduce the
age, all worker-local allocations or exact file position of the original job.

At cleanup, a temporary in-memory observer delegates to the **exact frozen
`shutdown_loaders` and `shutdown_loader` functions**. It records their return
values or the failure frame's own `rows`, `pin_alive` and `retirement` locals.
It does not insert polling or disk logging before the original check classifies
that loader. The observer is restored even if cleanup fails; no installed or
archived source file is edited. Observer overhead between loader closes may
affect timing, so a non-reproduction does not identify the original cause.

Only after the original close has returned or failed does a separate bounded
15-second observation poll process/thread status. It issues no termination
signal or second cleanup, and never changes a failed check into a pass. The
frozen native release retains its original behavior. Thus an original failed
check followed by a late zero exit remains a failed exact cleanup with useful
new evidence, not a recovery authorization. Private generators, logical input
cursors and parent Torch RNG must remain unchanged by cleanup. Fresh-cycle
prefix hashes must agree.

The submitter authenticates the frozen source, saved production identity,
benchmark identity, both checkpoint generations, selected payload, validation
records, failure marker and submission journals. Checkpoint bytes are hashed,
not deserialized by this diagnostic. It requires all recorded campaign jobs to
be terminal before submission, binds those saved artifacts into its request,
and rechecks the same identities after observation. It neither edits nor clears
the failure marker or invents the missing stop receipt. Outputs are confined to
a fresh sibling `diagnostics` directory, bounded at 256 MiB with 4 GiB free
reserve. Unknown submission acknowledgements are preserved and never retried.

## Queue on sporcsubmit

After pulling the published helpers, run once:

```bash
cd /home/ryreu/atlas/Fresh_check &&
git pull --ff-only &&
/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B \
  scripts/submit_part_ev_relational_loader_diagnostic.py \
  --mode submit \
  --campaign checkpoints/part_ev_relational_compiled_sporc/cooperative_2a100_s101_first180h_40d_v1 \
  --output diagnostics/relational_loader_exit_22267877_v1
```

Use `--mode plan` for a read-only preview. No production chain is submitted.
The existing four-A100 diagnostic and other campaigns are untouched.

## Read the result before any recovery

Read `report.json`, `rank_N_result.json`, or (for an interrupted diagnostic)
`rank_N_failure.json` and the progress/stack files. Each rank's cycle contains
`cleanup.exact_local_rows`, including raw failure locals when available, and
`cleanup.post_check_observation`. A diagnostic with a reproduced cleanup failure
can finish writing its report and still exit 1. `diagnostic_complete` means the
observation finished; `diagnostic_passed` and `exact_cleanup_passed` describe
separate checks. `authorizes_training` and `production_submission` are always
false. A successful short diagnostic cannot establish why the original
long-lived workers failed and does not by itself admit continuation.

Recovery remains blocked by the retained loader-failure marker. Review this
evidence before designing a narrowly scoped, authenticated continuation from
the verified checkpoint. Preserve the 300,000-attempt position, all 15 checks,
Ranger/LR/scaler/RNG/loader/trimmer state, the remaining 700,000 attempts and
35 checks, the existing per-allocation and total cost limits, and all final
completion/evaluation gates. No scientific policy or frozen campaign is changed
by preparing or running this diagnostic.

## Local verification

On 2026-12-31, **105 tests passed**: 20 new diagnostic cases plus 85 existing
maintenance and recovery regression cases. They ran on local CPU/fake Slurm;
the actual A100 observation is still pending.

Local CPU and fake-Slurm tests cover source/checkpoint mutation rejection,
read-only preview, preserved old artifacts, bounded diagnostic requests,
frozen helper/wrapper closure, durable ambiguous intents, exact failure-frame
capture, late clean exits remaining failures, abnormal exit/pin-thread cases,
two generated-ROOT cycles through the real archived-family lifecycle, CLI help
and Bash syntax. Local replay counts are deliberately reduced for the spawned
worker fixture. The 1.28M-event idle-loader workload, Linux SIGCHLD behavior,
actual A100 pinning and the original production failure remain remote-only.
