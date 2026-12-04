# Support: evaluation-only continuation on Tigris

The support training `1258591` completed. Evaluation `1258592` logged 45/50
committed files, then exited with code 75 at its two-hour allocation's 15-minute
shutdown margin. This recovery queues **only evaluation and report**, using
the original selected checkpoint, cached predictions and frozen worker code.
It neither trains nor benchmarks anything, and makes no model/precision changes.

## Queue after committing/pushing and pulling the new files

Run on **Tigris**, not SPORC:

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only

  SUPPORT_ORIGINAL="$(realpath -e checkpoints/part_ev_rts_tigris/support_parityfix_20261121T052407Z)"
  SUPPORT_RETRY="$(pwd -P)/checkpoints/part_ev_rts_eval_recovery/support_eval_$(date -u +%Y%m%dT%H%M%SZ)"
  printf 'Recovery: %s\n' "${SUPPORT_RETRY}"

  bash sbatch/submit_part_ev_rts_eval_recovery.sh \
    --mode plan --campaign "${SUPPORT_ORIGINAL}" --output "${SUPPORT_RETRY}" \
    --evaluate-hours 4

  bash sbatch/submit_part_ev_rts_eval_recovery.sh \
    --mode submit --campaign "${SUPPORT_ORIGINAL}" --output "${SUPPORT_RETRY}" \
    --evaluate-hours 4 --reviewed

  squeue --me -o '%.18i %.44j %.12T %.12l %R'
)
```

`plan` audits without submitting or writing files. It checks the original source,
environment/admission, full training, selected weights, original production
ownership, file sidecars/hashes and cached prediction shapes. It opens validation
prediction/checkpoint artifacts, not ROOT data or a test dataset. It reports the
verified current committed-file count, rather than assuming it is still 45.

`submit --reviewed` freezes a separate controller capsule and revalidates under
cooperating registry locks. It checks that the original train/evaluate/report jobs
are all terminal and training completed; missing accounting is not approval.
It never cancels or requeues another job. If an obsolete original report remains
pending, inspect it and resolve that dependency explicitly before submitting.

The normal retry is:

- `evrts_support_retry_evaluate`: one GH200, 8 CPUs, 128 GiB, **4 hours**.
- `evrts_support_retry_report`: CPU only, 4 CPUs, 16 GiB, **1 hour**, `afterok` evaluation.

These are allocation limits, not elapsed-time promises. The original 15-minute
GPU shutdown margin remains; CPU report receives no checkpoint warning signal.
If evaluation is already complete but unreported at admission, only report is
queued. A pre-existing report blocks duplicate work.

## What remains unchanged

The original `launch.json`, `production.json`, benchmark, training/selection
metadata, source snapshots and existing job ledgers are read-only. In particular,
the measured two-hour recommendation is **not edited**: the separately reviewed
retry capsule records the larger allocation. No best weights are reselected.

Before each retry worker starts, a cold pinned-ARM subprocess imports the
**original** protocol/engine, revalidates all gates and previously committed
chunks, then the retry worker executes the original frozen shell/worker phase.
No live scientific modules, protocol-global rebinding or replacement inference
implementation enter that process. Hashes, shape, label and finite-logit checks
remain the original evaluator's responsibility too.

The evaluator verifies and reuses committed files, computes uncommitted/missing
files, merges all 5M predictions and computes final metrics. The original report
then independently audits the complete evaluation. New numerical outputs and
normal session/error records go into the **original production run**, so its
cached progress is retained; retry Slurm logs and submission records go into the
**new capsule**. Nothing is copied or deleted to manufacture a fresh evaluation.

Separate ownership and a durable pre-submit journal prevent duplicate recovery
chains. Unknown or partial `sbatch` responses require reconciliation. Do not
repeat `submit` with a new timestamp after an ambiguous response. For a clean
preflight failure before any job was submitted, inspect the journal, fix the
external issue and retry the same frozen capsule explicitly:

```bash
bash sbatch/submit_part_ev_rts_eval_recovery.sh \
  --mode dispatch --output "${SUPPORT_RETRY}" --reviewed
```

Successful repeated dispatch returns existing job IDs. `--mode review --output
"${SUPPORT_RETRY}"` reaudits the original artifacts. Never edit frozen files.
There is no automatic repeated-retry loop or training authority in this launcher.

The new gate budgets only remaining predictions and controller/report overhead
plus a 4-GiB reserve. The original frozen worker's own storage checks remain
intact and are also exercised by the inspection step; no legacy checks are
silently bypassed. Python environments and datasets remain unchanged.
