# Mixed orthogonal interaction attention: independent SPORC port

Blocks 0-3, late six conventional plus two mean-preserving low-rank Cayley heads, native FFNs and both class blocks are unchanged. There are 293 parameter tensors and thirteen native padded BN populations. No removed pair-value heads are silently restored.

Read the [shared execution and admission contract](../part_ev_transformer_sporc/README.md)
and [original scientific plan](../part_ev_state_compare/MIXED_ORTHOGONAL_INTERACTION_ATTENTION_PLAN.md).
This port has 2,298,006 candidate parameters. It requests
two same-node A100s, eight CPUs and 128 GiB host memory in SPORC `tier3`.
The benchmark walltime is 240 minutes (4 hours), with 13,500 seconds of internal
work and the unchanged 900-second shutdown reserve. The user approved this
SPORC-only correction after job 22239902 exhausted the old work budget during
control timing. Both complete timing arms and every gate remain. Production uses the
complete benchmark-derived request with the 1.30 margin and shutdown reserve,
without an arbitrary cap or automatic splitting.

A read-only replay of job 22239902's saved packets also confirms the same
N=128/seed4291 physical-geometry CPU reconstruction failure as sparse (ratio
2.008375482 of the original bound). The four-hour request fixes its time budget
only. The [audit findings](../part_ev_transformer_sporc/AUDIT_FAILURES_20261221.md)
record this remaining numerical blocker; do not requeue a full benchmark until
that verification-policy question is resolved. No geometry bound was changed.

The [2026-12-21 diagnostic findings](../part_ev_transformer_sporc/DIAGNOSTIC_FINDINGS_20261221.md)
introduce the prospective SPORC-only qualification policy
`mixed_cayley_A100_scaled_probe_v2`: fixed backward scale256, exact FP32 unscaling
and retained raw scaled gradients, under the same numerical bounds and fixtures.
This changes the synthetic gradient qualification, not production forward
precision, GradScaler, optimizer or exposure. Native/Tigris qualification still
defaults to scale1. The old failed benchmark remains failed; a fresh complete
two-A100 benchmark must independently admit the new pinned policy.

The software is implemented for benchmark queueing. Actual A100 admission and
classification improvement remain unproved. Fresh seed 101, Ranger/LR,
global 512 = 256 x 2, CE only, 1M attempted updates and 50 validation checks
remain fixed. Native SyncBatchNorm, rank-local trimming and disjoint native
file shards are an explicitly versioned execution change. Cross-platform
checkpoints and score selection are not allowed. No existing campaign is changed.

Run on `sporcsubmit` from the synchronized checkout after committing/pushing/pulling
the relevant reviewed changes. Freezing deliberately rejects relevant dirty or
uncommitted source; it does not sweep unrelated edits into a commit. The existing
SPORC environment is checked, never installed or modified. Live account/QoS is
resolved; supply `--qos NAME` on the initial command only if the live default is
ambiguous. No independent test files are used.

```bash
cd /home/ryreu/atlas/Fresh_check
SPORC_RUN="$PWD/checkpoints/part_ev_mixed_orthogonal_sporc/mixed_s101_v3"

# Read-only plan; no submission.
bash sbatch/submit_part_ev_mixed_orthogonal_sporc.sh --mode plan --output "$SPORC_RUN"

# Initial pipeline includes dispatch. After successful raw-evidence admission,
# dispatch automatically submits exactly one candidate train/complete/evaluate/report chain.
bash sbatch/submit_part_ev_mixed_orthogonal_sporc.sh --mode pipeline --reviewed --output "$SPORC_RUN"

# Independent admission reconstruction and read-only status.
bash sbatch/submit_part_ev_mixed_orthogonal_sporc.sh --mode review --output "$SPORC_RUN"
bash sbatch/submit_part_ev_mixed_orthogonal_sporc.sh --mode status --output "$SPORC_RUN"
```

For **benchmark-only queueing**, replace the pipeline command above with this
alternative, using a fresh output. This queues prepare -> benchmark -> summary
and never dispatches production automatically. Do not run both initial commands
against the same output.

```bash
bash sbatch/submit_part_ev_mixed_orthogonal_sporc.sh --mode benchmark --reviewed --output "$SPORC_RUN"
```

An unexpected interruption retains two complete restart generations. After all
old owned chain jobs are terminal, explicitly reviewed recovery validates the
entire state, bookkeeping and remaining-work/replay feasibility before queueing:

```bash
bash sbatch/submit_part_ev_mixed_orthogonal_sporc.sh --mode resume --reviewed --output "$SPORC_RUN"
```

Unknown submissions and partial chains block blind retries. Use the recorded
frozen-source reconciliation/repair operations only after inspecting actual
scheduler ownership and intent. A failed benchmark cannot be bypassed with
resume or a green summary. Final evaluation requires authenticated full training;
reporting additionally requires every complete matching prediction chunk.
