# Modes: isolate the head from activation checkpointing

This is a separate **diagnostic only** for failed SPORC modes benchmark 22207373,
not a benchmark admission, training launcher or tolerance change. It never edits
the failed campaign, submits production, opens ROOT data, or saves model/optimizer
checkpoints. The three/four other production setups and Tigris remain unchanged.

Activation checkpointing here means backward recomputation to save GPU memory,
not persistent restart files. Native dropout and BatchNorm/SyncBatchNorm stay in
training mode; only the StateMessage checkpoint selector is toggled.

## What it collects

| Variant | Classifier head | State-message activation checkpointing |
|---|---|---|
| A | Production vectorized head | On |
| B | Production vectorized head | Off |
| C | Frozen donor scalar reference adapter | On |
| D | Frozen donor scalar reference adapter | Off |

Every version starts with exactly identical weights and activated nonzero state
branches. Each has one fixed warmup and two measurements, with full model/buffer,
rank RNG and trimmer restoration and cleared gradients before every trial. No
optimizer step occurs. Input values, parameters, optimizer and scaler are checked
unchanged. Local failures in validation and head-only work are exchanged between
ranks before either proceeds to the next model collective.

The backward probe uses unscaled ten-class CE, matching the failed active-parity
check. It does not emulate production GradScaler updates or an optimizer step;
the scaler state is only authenticated unchanged.

- A/B and C/D isolate checkpointing at fixed heads.
- A/C and B/D isolate the head implementation at fixed checkpoint settings.
- A/D reproduces the original combined comparison; every variant also has its
  own repeat comparison. Comparisons use the donor's original FP32/AMP bounds.
- **Head only:** identical detached copies of A's classifier-input vector go
  through both heads. Compare logits, CE loss, prototype/bias/scale gradients and
  the gradient with respect to the input vector. Preserve the actual incoming
  dtype first; supplemental FP32 and FP64 probes distinguish the input cast from
  head arithmetic. FP64 uses the independent scalar function directly because
  the actual OracleHead adapter intentionally casts to FP32. Its existing math
  bounds are retained. Head-only work also has fixed warmups and repeats.
- **Common-gradient backbone:** inject A's first measured `dCE/dz`, with the same
  values, shape and dtype, into both backbone paths. Compare all non-head
  parameter gradients. Head gradients are excluded in this replay by design.
  Each injected gradient and the retained `z.grad` are checked exactly.
- Shared parameters and non-BN buffers remain exact. Only registered BN running
  mean/variance use the existing narrow FP32 forward bounds after a forward.

Two-A100 SyncBN execution uses local batch two for the original global-four,
three-particle fixture, plus a 65-particle fixture crossing the 64-query chunk
boundary. Both run FP32 and actual AMP. First collect low-instrumentation phases
(classifier input, logits, loss and all named gradients); then collect an explicit
stage-traced pass on the primary fixture. Trace records embedding, pair bias,
H1--H8 and class-block outputs to identify the first differing feature. It retains
activations and can affect allocator/kernel scheduling; prioritize low-mode
results when the two instrumentation levels disagree.

Numerical mismatches are reported, not waived or treated as execution errors.
An integrity, disconnected graph, I/O, environment or deadline failure aborts
collection. **`complete: true` means all prescribed evidence was collected, not
that parity passed.** All result reports retain `authorizes_training: false`,
`authorizes_benchmark_retry: false` and `changes_tolerances: false`.

## Queue on sporcsubmit

One independent **debug** job: two same-node A100s, 8 CPUs, 128 GiB host RAM,
one-hour walltime and a five-minute stop margin. There is no partition fallback,
dependency chain, automatic retry or subsequent full training. The diagnostic
caps its output at 256 MiB and requires 512 MiB free for output/safety; other
campaign reservations do not block it. Actual reports should be much smaller.

Commit/push all new diagnostic files locally first. Then on **sporcsubmit**:

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only

  MODES_DONOR="$(realpath -e checkpoints/part_ev_modes/modes_activefix_20261204T151044Z)"
  MODES_ISOLATION="$(pwd -P)/checkpoints/part_ev_modes_isolation/isolate_$(date -u +%Y%m%dT%H%M%SZ)"

  bash sbatch/submit_part_ev_modes_isolation.sh \
    --mode plan --campaign "${MODES_DONOR}" --output "${MODES_ISOLATION}"

  bash sbatch/submit_part_ev_modes_isolation.sh \
    --mode submit --campaign "${MODES_DONOR}" --output "${MODES_ISOLATION}" \
    --reviewed

  squeue --me -o '%.18i %.44j %.12T %.12l %R'
)
```

The planner is standard-library-only. Submission authenticates the donor's full
frozen source, preparation identity, failed benchmark and both failed AMP probe
files. Only the new controller and hashing helpers are copied into a small
independent capsule, directly from committed bytes. The worker imports scientific
code solely from the authenticated donor, checks the pinned Python environment,
Torch source and numerical policy, and rechecks donor hashes after collection.
No scientific source is copied over or patched. An uncertain submission leaves
an intent file and blocks automatic resubmission.

Submission prints a ready-to-run `--mode review` command with the literal output
path. Use that command after completion; variables inside the queue block above
do not persist in the parent shell.

`report.json` contains concise per-rank comparisons. Full named tensor error
summaries are in `phase_<index>_rank_<rank>.json`; arrays/checkpoints are not saved.
Error messages go to `error_rank_<rank>.json`. A recorded numerical disagreement
does not itself make Slurm fail; inspect bounds and repeat results, not just exit
status. If no complete report exists, do not infer parity or submission approval.

## Interpretation

If head-only gradients already differ, the mismatch starts before the backbone.
If common-gradient replay differs, checkpoint-path sensitivity exists independently
of head implementation. If the isolated comparisons pass but A/D does not, inspect
interactions and numerical accumulation rather than selecting whichever trial
passes. FP64 agreement supports mathematical equivalence on that fixture, not an
automatic waiver of the AMP gate. This diagnostic does not recreate the failed
benchmark's full allocator, ROOT-loader or warmup history.

CPU tests and real CPU/Gloo coordination validate diagnostic logic and negative
controls, not actual CUDA AMP/SyncBN parity. Only the cluster job supplies that
evidence. Nothing here establishes classification accuracy or authorizes training.
