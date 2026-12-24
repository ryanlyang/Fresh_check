# Particle–measurement axial transformer: independent SPORC port

2026-12-23: supplied benchmark 22252922 in `axial_s101_mass_v1` completed; summary
22252923 rejected its 52,069-minute full-run request against a 28,800-minute live
limit. The separate [checkpoint/health execution diagnostic](../part_ev_axial_speed/README.md)
investigates implementation speed while preserving this source and every gate.
It cannot authorize production; existing snapshots and this port's defaults are
unchanged. Actual speedups remain unmeasured.

**2026-12-22 correction:** benchmark22244525 failed the direct structural mass
comparison on both ranks. The saved investigation matched every packed pair to
the independently rounded finite programme. The user approved the separate
[mass rule](../part_ev_native_mass/README.md), replacing only that mass reference
for fresh source-bound proofs. Exact valid-only packing, the first three feature
checks, the additional mass envelope and every other gate remain required.
Use the new output below; old failures remain failed and actual A100 admission is pending.

The eight-stage, four-family width-64 axial computation and final-only family fusion are unchanged. This imports the current bias-free factored pair projection (v2, factor 8), including its source precision correction. Twelve valid-pair BN modules become synchronized; 595 parameter tensors remain.

Read the [shared execution and admission contract](../part_ev_transformer_sporc/README.md)
and [original scientific plan](../part_ev_state_compare/PARTICLE_MEASUREMENT_AXIAL_TRANSFORMER_PLAN.md).
This port has 2,539,618 candidate parameters. It requests
two same-node A100s, eight CPUs and 128 GiB host memory in SPORC `tier3`.
The next independent benchmark walltime is 360 minutes, increased after the first
three-hour allocation exhausted its evidence budget. All proof and timing work
remains required; six hours is not a measured guarantee of completion. Production uses the
complete benchmark-derived request with the 1.30 margin and shutdown reserve,
without an arbitrary cap or automatic splitting.

Retry 22239869 completed both timing arms but failed the final precision-pool
audit because its fresh OrderedDict model state was compared directly with the
existing plain-dict numerical packet. The [audit correction](../part_ev_transformer_sporc/AUDIT_FAILURES_20261221.md)
canonicalizes that mapping boundary while retaining exact keys/tensor bytes.
Use a fresh snapshot; the old failed run remains unchanged.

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
SPORC_RUN="$PWD/checkpoints/part_ev_measurement_axial_sporc/axial_s101_mass_v1"

# Read-only plan; no submission.
bash sbatch/submit_part_ev_measurement_axial_sporc.sh --mode plan --output "$SPORC_RUN"

# Initial pipeline includes dispatch. After successful raw-evidence admission,
# dispatch automatically submits exactly one candidate train/complete/evaluate/report chain.
bash sbatch/submit_part_ev_measurement_axial_sporc.sh --mode pipeline --reviewed --output "$SPORC_RUN"

# Independent admission reconstruction and read-only status.
bash sbatch/submit_part_ev_measurement_axial_sporc.sh --mode review --output "$SPORC_RUN"
bash sbatch/submit_part_ev_measurement_axial_sporc.sh --mode status --output "$SPORC_RUN"
```

For **benchmark-only queueing**, replace the pipeline command above with this
alternative, using a fresh output. This queues prepare -> benchmark -> summary
and never dispatches production automatically. Do not run both initial commands
against the same output.

```bash
bash sbatch/submit_part_ev_measurement_axial_sporc.sh --mode benchmark --reviewed --output "$SPORC_RUN"
```

An unexpected interruption retains two complete restart generations. After all
old owned chain jobs are terminal, explicitly reviewed recovery validates the
entire state, bookkeeping and remaining-work/replay feasibility before queueing:

```bash
bash sbatch/submit_part_ev_measurement_axial_sporc.sh --mode resume --reviewed --output "$SPORC_RUN"
```

Unknown submissions and partial chains block blind retries. Use the recorded
frozen-source reconciliation/repair operations only after inspecting actual
scheduler ownership and intent. A failed benchmark cannot be bypassed with
resume or a green summary. Final evaluation requires authenticated full training;
reporting additionally requires every complete matching prediction chunk.
