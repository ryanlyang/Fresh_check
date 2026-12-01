# Depth-routing initial-identity diagnostic

One isolated **SPORC debug job: two same-node A100s, 8 CPUs, 128 GiB, one hour**.
This diagnoses the strict post-forward SyncBatchNorm running-statistics failure
in benchmark `22190079`. It does not repair/relax/admit that benchmark or start
production. No ROOT payloads, training checkpoints, environment changes,
optimizer updates, automatic reruns, cancellations or other cluster jobs.

The worker authenticates and imports the original campaign's frozen model,
initialization, RNG, precision and runtime utilities. Diagnostic source is a
separate committed snapshot. No scientific package from the live checkout may
silently replace the donor. The old source/metadata are reverified after the job.

## What is measured

For FP32 and AMP, first without per-BatchNorm hooks and then with tracing:

1. Construct native and routing in the failed probe's original order; verify
   exact shared native initialization. Activate native State-EV outputs and
   copy all native weights/buffers to the zero-output routing model.
2. Restore exact common initial weights, BN buffers, trimmer counters and rank-
   specific RNG for every native/routing repeat. Use the original global-8,
   N=11 synthetic fixture and native rank split, seeds and CE backward.
3. Record native A -> routing A -> native B -> routing B. Only afterward
   construct a separate native instance and repeat it twice, to distinguish
   allocation/model-construction effects from the routing extension.
4. Compare logits, CE, every common native gradient, all native parameters,
   BN running means/variances/integer counters and complete RNG. Verify that
   restoration is exact and no parameter or Ranger state was updated.
5. For traced runs, record each BN's actual input/output, input shapes/strides,
   pre/post running statistics and call count. Report the earliest differing
   BN input/output in forward order. Compare replica BN buffers across ranks.

Reports scan every component and retain bounded first/worst differences, actual
error magnitudes and exact-state gate outcomes. Existing forward/gradient bounds
are shown descriptively; they do not replace a gate. Numerical discrepancies
are evidence, not exceptions that stop collection. Invalid setup, changed
provenance, device failures or deadline interruption still fail the diagnostic.

Instrumentation adds tensor clones and may change scheduling. Prioritize the
low-instrumentation comparisons. This fresh fixture cannot reconstruct the old
allocator/kernel/ROOT warm-up history; a pass does not exonerate the original
benchmark. Synthetic results are not real-stream restart or classification proof.

## Queue on sporcsubmit

Commit/push the new diagnostic files first, then run:

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only

  DEPTH_CAMPAIGN="${PWD}/checkpoints/part_ev_depth_routing/depth_20261130T212551Z"
  DEPTH_DIAG="${PWD}/checkpoints/part_ev_depth_identity/identity_$(date -u +%Y%m%dT%H%M%SZ)"
  printf 'Diagnostic: %s\n' "${DEPTH_DIAG}"

  bash sbatch/submit_part_ev_depth_identity.sh \
    --mode plan --campaign "${DEPTH_CAMPAIGN}" --output "${DEPTH_DIAG}"

  bash sbatch/submit_part_ev_depth_identity.sh \
    --mode submit --campaign "${DEPTH_CAMPAIGN}" --output "${DEPTH_DIAG}" \
    --reviewed

  squeue --me -o '%.18i %.40j %.12T %.12l %R'
)
```

Uses the donor's existing SPORC interpreter. A live `debug` partition/resource
check and `sbatch --test-only` run before the one real submission. No automatic
fallback to `tier3` or another GPU. The requested walltime is a ceiling, not a
runtime estimate. Keep 2 GiB free for diagnostic scratch/safety; other speculative
campaign reservations do not block this diagnostic. Source/plan hashes are
verified before launching two ranks; Slurm's GPU visibility is preserved.

Durable submission intent is written before `sbatch`. An ambiguous reply leaves
that intent and blocks blind reuse of the output. No dependencies or production
dispatches exist in this launcher. Old benchmark failure artifacts remain intact.

After it completes, use the printed existing output path:

```bash
bash sbatch/submit_part_ev_depth_identity.sh \
  --mode review --output "${DEPTH_DIAG}"
```

`report.json` summarizes both ranks and four precision/instrumentation phases.
`phase_*_rank_*.json` retains full BN/component evidence; `rank_*.json` records
runtime/determinism and the unchanged original bounds. `complete: true` means
evidence collected, **not parity approval**. All reports explicitly deny training,
benchmark-retry authorization and tolerance changes. Missing reports/errors
require inspecting the new diagnostic logs; never patch the donor to force a pass.

## Local validation

```powershell
.venv/Scripts/python.exe -m pytest tests/test_part_ev_depth_identity_engine.py tests/test_part_ev_depth_identity_launcher.py -q
```

Tests cover all-leaf comparisons, tiny versus material BN-only changes, integer/
RNG exactness, nonfinite rejection, actual native CPU repeats/routing/traces,
hook cleanup, immutable donor/source, explicit submission authority, fake-Slurm
resource checks, storage, durable ambiguous intents and read-only planning.
CPU equivalence does not replace the actual two-A100/SyncBN run.
