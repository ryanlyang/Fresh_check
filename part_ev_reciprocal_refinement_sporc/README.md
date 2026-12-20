# Reciprocal energy refinement: independent SPORC port

The two early State-EV blocks, three independent twice-applied anchored reciprocal macros, exact finite schedule and native class readout are unchanged. There are 147 parameter tensors and ten native padded BN populations. No equilibrium solve, detached force, additional loss or extra evaluation iteration is introduced.

Read the [shared execution and admission contract](../part_ev_transformer_sporc/README.md)
and [original scientific plan](../part_ev_state_compare/RECIPROCAL_ENERGY_REFINEMENT_PLAN.md).
This port has 1,238,324 candidate parameters. It requests
two same-node A100s, eight CPUs and 128 GiB host memory in SPORC `tier3`.
The benchmark walltime is 135 minutes; production uses the
complete benchmark-derived request with the 1.30 margin and shutdown reserve,
without an arbitrary cap or automatic splitting.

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
SPORC_RUN="$PWD/checkpoints/part_ev_reciprocal_refinement_sporc/reciprocal_s101_v1"

# Read-only plan; no submission.
bash sbatch/submit_part_ev_reciprocal_refinement_sporc.sh --mode plan --output "$SPORC_RUN"

# Initial pipeline includes dispatch. After successful raw-evidence admission,
# dispatch automatically submits exactly one candidate train/complete/evaluate/report chain.
bash sbatch/submit_part_ev_reciprocal_refinement_sporc.sh --mode pipeline --reviewed --output "$SPORC_RUN"

# Independent admission reconstruction and read-only status.
bash sbatch/submit_part_ev_reciprocal_refinement_sporc.sh --mode review --output "$SPORC_RUN"
bash sbatch/submit_part_ev_reciprocal_refinement_sporc.sh --mode status --output "$SPORC_RUN"
```

For **benchmark-only queueing**, replace the pipeline command above with this
alternative, using a fresh output. This queues prepare -> benchmark -> summary
and never dispatches production automatically. Do not run both initial commands
against the same output.

```bash
bash sbatch/submit_part_ev_reciprocal_refinement_sporc.sh --mode benchmark --reviewed --output "$SPORC_RUN"
```

An unexpected interruption retains two complete restart generations. After all
old owned chain jobs are terminal, explicitly reviewed recovery validates the
entire state, bookkeeping and remaining-work/replay feasibility before queueing:

```bash
bash sbatch/submit_part_ev_reciprocal_refinement_sporc.sh --mode resume --reviewed --output "$SPORC_RUN"
```

Unknown submissions and partial chains block blind retries. Use the recorded
frozen-source reconciliation/repair operations only after inspecting actual
scheduler ownership and intent. A failed benchmark cannot be bypassed with
resume or a green summary. Final evaluation requires authenticated full training;
reporting additionally requires every complete matching prediction chunk.
