# Direct 20-day Tigris training

Use `--skip-benchmark` only for a fresh measurement-axial, sparse-code, mixed-orthogonal or reciprocal-refinement campaign. This is an explicit exception to benchmark admission and measured walltime. A direct run has **no benchmark qualification**, even if a separate benchmark succeeds. The default pipeline still requires its own full benchmark and summary.

Existing campaigns retain their frozen workers, jobs and dispatch authority. An older dispatcher can launch an additional training run for the same architecture. Each output has separate logs, checkpoints and accounting. Check available storage and queue allowance for all concurrent runs.

## Queue from Tigris

Use the committed, synchronized checkout including `part_ev_tigris_direct`. The snapshot builder rejects uncommitted relevant changes and existing output directories. Pick a new tag for a new experiment. Never change the tag to retry an uncertain submission.

```bash
cd /home/ryreu/atlas/Fresh_check
PY=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python
TAG=direct_s101_20d_v1
setups=(measurement_axial sparse_code mixed_orthogonal reciprocal_refinement)
for setup in "${setups[@]}"; do
  "$PY" -B "scripts/submit_part_ev_${setup}.py" --mode plan --platform tigris \
    --output "$PWD/checkpoints/part_ev_${setup}/$TAG" --skip-benchmark
done
```

The plan is read-only. To queue all four independent pipelines in the same shell, run

```bash
for setup in "${setups[@]}"; do
  "$PY" -B "scripts/submit_part_ev_${setup}.py" --mode pipeline --platform tigris \
    --output "$PWD/checkpoints/part_ev_${setup}/$TAG" --skip-benchmark --reviewed
done
```

Each pipeline queues CPU preparation and a CPU dispatcher dependent on successful preparation. The GPU request enters Slurm **only when dispatch runs**. No reservation or start time is guaranteed. The dispatcher authenticates the queued jobs, preparation, data, CPU checks, frozen source and resource limits. It submits one candidate training job, a completion audit, full validation evaluation and reporting. Job names end in `_direct`. The launch fixes the route. A failed or missing benchmark in a standard run never activates it.

- Training requests one GH200 for exactly 28,800 minutes (20 days), including a 900-second shutdown reserve. Live partition, account and QoS constraints and Slurm preflight apply. A shorter limit blocks submission. There is no automatic splitting, extension or reduction in exposure.
- With no measured evaluation time, the separate GH200 evaluation request is 1,440 minutes (24 hours). This uses the axial evaluation allowance as a common scheduling choice. Neither allocation is a runtime prediction.
- The unchanged candidate trains from seed 101 with batch 512. The completion audit runs even if training fails. Evaluation needs all 1,000,000 attempts, 50 committed validations, verified continuation history and selected checkpoint. Reporting still requires complete validation predictions. Independent test data stays sealed.
- The first authenticated training worker records its observed GPU and runtime in the production authority before training. `direct_request.json` preserves the original dispatch request. Resume must match the runtime and a valid checkpoint. No benchmark has tested memory, numerical behavior, restart equivalence or throughput for this campaign. Training can fail before any usable checkpoint.

## Inspect or recover one output

```bash
setup=sparse_code
RUN="$PWD/checkpoints/part_ev_${setup}/$TAG"
SUBMIT="scripts/submit_part_ev_${setup}.py"
"$PY" -B "$SUBMIT" --mode status --output "$RUN"
"$PY" -B "$SUBMIT" --mode review --output "$RUN"
```

Status reads progress metadata. Review reconstructs preparation and checks any saved request. A successful direct review reports `preparation_verified: true` and `passed: false` because benchmark admission remains absent. Use the original output without the skip switch for every follow-up. If Slurm acknowledgement is unclear, reconcile the original intent before any retry. Follow the setup's reviewed repair or dispatch procedure for a known missing tail.

After interruption, check that all old jobs for this output are terminal and that a valid committed checkpoint exists. Reviewed recovery uses the setup's usual restoration and audit rules. If training remains, it requests another 20 days with no measured replay projection. Any explicit aggregate ceiling and the bounded retry policy still apply. Only after reviewing that new allocation, run

```bash
"$PY" -B "$SUBMIT" --mode resume --output "$RUN" --reviewed
```
