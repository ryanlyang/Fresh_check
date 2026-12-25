# Mixed orthogonal interaction attention: independent SPORC port

**2026-12-25 admission and allocation update:** the supplied independent review
of benchmark **22261858** (prepare 22261857, summary 22261859) in
`mixed_s101_geometry_mass_v2` passed and authorizes training. Its full measured
request is 26,206 minutes. The user approved a **nine-day first allocation** and
manual recovery after January 5 maintenance. Use the separately frozen
[allocation controller](../part_ev_mixed_orthogonal_sporc_allocation/README.md)
for that admitted output. It retains the full recommendation and all admission
requirements, adds a January 4 deadline to preserve a day before maintenance,
and does not rerun its successful benchmark. The historical commands and
pending-admission language below describe earlier retry stages.

**2026-12-22 correction:** benchmark22245614 failed the source backward-precision
observer. The observer now detects actual autograd work despite a fresh Python
context and still requires backward/recomputation observations. After the saved
mass investigation, the user approved the separate
[finite-program mass rule](../part_ev_native_mass/README.md). Fresh source-bound
proofs retain the additional cancellation envelope and every other gate.
Old failed runs stay failed. Use the new output below; actual A100 admission is pending.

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

Historical job22239902 also had the same saved native-geometry comparison failure
as sparse; its old failed snapshot remains unchanged. The subsequently
authorized [scoped verifier correction](../part_ev_native_geometry/README.md)
independently qualifies rounded coordinates and replays features at the existing
tolerances, preserving the mass checks. Its actual saved-A100 review passed all
27 cases,65 primary comparisons and567 history comparisons for this source.
Fresh benchmarks now require the complete27-case raw bank on each rank, with
source/job/rank-bound independent reconstruction. The
[audit findings](../part_ev_transformer_sporc/AUDIT_FAILURES_20261221.md) and
[subsequent qualification](../part_ev_transformer_sporc/DIAGNOSTIC_FINDINGS_20261221.md)
keep this history separate. The matching-policy review supports a fresh retry;
full distributed benchmark admission is still required.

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
SPORC_RUN="$PWD/checkpoints/part_ev_mixed_orthogonal_sporc/mixed_s101_geometry_mass_v1"

# Read-only plan; no submission.
bash sbatch/submit_part_ev_mixed_orthogonal_sporc.sh --mode plan --output "$SPORC_RUN"

# Fresh benchmark-only retry: prepare -> benchmark -> summary.
# Two same-node A100s, 240 minutes. No production dispatch or full training.
bash sbatch/submit_part_ev_mixed_orthogonal_sporc.sh --mode benchmark --reviewed --output "$SPORC_RUN"

# Independent admission reconstruction and read-only status.
bash sbatch/submit_part_ev_mixed_orthogonal_sporc.sh --mode review --output "$SPORC_RUN"
bash sbatch/submit_part_ev_mixed_orthogonal_sporc.sh --mode status --output "$SPORC_RUN"
```

This is a fresh independent output, not a resume or repair of `mixed_s101_v2`.
The submitter refuses to overwrite an existing output and freezes all required
verifier/bank dependencies from committed source. Actual remote environment,
storage, account/QoS and request feasibility are checked at submission. Both
complete timing arms, global512/local256, every gradient/AMP, full-capacity
memory, restart and measured-runtime gate remain. Summary independently
reconstructs the new bank; its success does not queue production in this mode.

This fresh setup was locally checked with the actual read-only plan and request
builders:240minutes, two A100s, global512/local256, matching geometry-policy SHA,
zero full candidate/control trainings requested. A fake-scheduler execution
submitted exactly prepare/benchmark/summary with the correct dependencies and
created no extra requests on an internal repeat. No real jobs or campaign
outputs were created by that verification; actual remote preflight is pending.

The **automatic-production pipeline** remains available for a separately chosen
fresh output. It initially queues dispatch, which independently reconstructs
admission before submitting exactly one candidate train/complete/evaluate/report
chain. It is not part of the benchmark-only retry above. Do not run both initial
modes against the same output:

```bash
SPORC_PRODUCTION_RUN="$PWD/checkpoints/part_ev_mixed_orthogonal_sporc/mixed_s101_geometry_mass_pipeline_v1"
bash sbatch/submit_part_ev_mixed_orthogonal_sporc.sh --mode pipeline --reviewed --output "$SPORC_PRODUCTION_RUN"
```

For an admitted production chain, an unexpected interruption retains two
complete restart generations. After all
old owned chain jobs are terminal, explicitly reviewed recovery validates the
entire state, bookkeeping and remaining-work/replay feasibility before queueing:

```bash
bash sbatch/submit_part_ev_mixed_orthogonal_sporc.sh --mode resume --reviewed --output "$SPORC_PRODUCTION_RUN"
```

Unknown submissions and partial chains block blind retries. Use the recorded
frozen-source reconciliation/repair operations only after inspecting actual
scheduler ownership and intent. A failed benchmark cannot be bypassed with
resume or a green summary. Final evaluation requires authenticated full training;
reporting additionally requires every complete matching prediction chunk.
