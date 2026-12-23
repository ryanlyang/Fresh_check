# Competitive sparse-code updates: independent SPORC port

**2026-12-23 admission and allocation update:** the user supplied a successful
independent review of benchmark **22252931** (prepare 22252930, summary 22252932)
in `sparse_s101_geometry_mass_v1`: complete, passed and authorizes training, with
no failures. The complete measured request was 25,635 minutes. The user then
approved an **11.5-day first allocation and manual reviewed continuation after
maintenance**. Use the [separately frozen allocation controller](../part_ev_sparse_code_sporc_allocation/README.md)
for that existing admitted run. It retains the original raw evidence, candidate,
complete recommendation and scientific plan; it does not rerun the benchmark
or change other campaigns. Its actual remote launcher lifecycle remains to be
verified. Do not rerun the historical benchmark commands below on that output.

The following sections retain the earlier retry history and the original
uncapped single-allocation interface for other explicitly chosen fresh outputs.

**2026-12-22 correction:** benchmark22245605 failed the source backward-precision
observer. The observer now detects actual autograd work despite a fresh Python
context and still requires backward/recomputation observations. After the saved
mass investigation, the user approved the separate
[finite-program mass rule](../part_ev_native_mass/README.md). Fresh source-bound
proofs retain the additional cancellation envelope and every other gate.
Old failed runs stay failed. At that correction's introduction, actual A100
admission was pending; the successful later admission is recorded above.

The current v2 two-update width-512 competitive code module, shared analysis/reconstruction dictionary, separate synthesis and cubic positive part of width 0.01 remain in all eight particle FFNs. The fixed AMP diagnostic backward scale remains 256. All-eight full State-EV communication, 293 parameter tensors and thirteen native padded BN populations remain. Historical sparse-code numerical failures do not waive the new A100 gradient/forward gates.

Read the [shared execution and admission contract](../part_ev_transformer_sporc/README.md)
and [original scientific plan](../part_ev_state_compare/COMPETITIVE_SPARSE_CODE_UPDATES_PLAN.md).
This port has 2,327,478 candidate parameters. It requests
two same-node A100s, eight CPUs and 128 GiB host memory in SPORC `tier3`.
The benchmark walltime is 180 minutes; production uses the
complete benchmark-derived request with the 1.30 margin and shutdown reserve,
without an arbitrary cap or automatic splitting.

Historical retry22239878 completed both timing arms and failed its original
native-geometry comparison. That failed campaign remains unchanged. The
subsequently authorized [scoped verifier correction](../part_ev_native_geometry/README.md)
independently qualifies rounded coordinates, retains the feature tolerances and
mass checks, and requires a complete27-case raw geometry bank on each rank.
The actual saved-A100 review passed all27 cases and65 primary comparisons for
this source, plus567 history comparisons, under the matching current policy hash.
This supports a fresh benchmark; it does not admit production or establish
classification gains. The [audit history](../part_ev_transformer_sporc/AUDIT_FAILURES_20261221.md)
and [later findings](../part_ev_transformer_sporc/DIAGNOSTIC_FINDINGS_20261221.md)
retain the original failure and subsequent qualification separately.

The software is implemented for benchmark queueing. A100 admission for the
specified later run is recorded above; classification improvement remains
unproved. Fresh seed 101, Ranger/LR,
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
SPORC_RUN="$PWD/checkpoints/part_ev_sparse_code_sporc/sparse_s101_geometry_mass_v1"

# Read-only plan; no submission.
bash sbatch/submit_part_ev_sparse_code_sporc.sh --mode plan --output "$SPORC_RUN"

# Fresh benchmark-only retry: prepare -> benchmark -> summary.
# Two same-node A100s, 180 minutes. No production dispatch or full training.
bash sbatch/submit_part_ev_sparse_code_sporc.sh --mode benchmark --reviewed --output "$SPORC_RUN"

# Independent admission reconstruction and read-only status.
bash sbatch/submit_part_ev_sparse_code_sporc.sh --mode review --output "$SPORC_RUN"
bash sbatch/submit_part_ev_sparse_code_sporc.sh --mode status --output "$SPORC_RUN"
```

This is a fresh independent output, not a resume or repair of `sparse_s101_v2`.
The submitter refuses to overwrite an existing output and freezes all required
verifier/bank dependencies from committed source. Actual remote environment,
storage, account/QoS and request feasibility are checked at submission. Both
complete timing arms, global512/local256, every gradient/AMP, full-capacity
memory, restart and measured-runtime gate remain. Summary independently
reconstructs the new bank; its success does not queue production in this mode.

This fresh setup was locally checked with the actual read-only plan and request
builders:180minutes, two A100s, global512/local256, matching geometry-policy SHA,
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
SPORC_PRODUCTION_RUN="$PWD/checkpoints/part_ev_sparse_code_sporc/sparse_s101_geometry_mass_pipeline_v1"
bash sbatch/submit_part_ev_sparse_code_sporc.sh --mode pipeline --reviewed --output "$SPORC_PRODUCTION_RUN"
```

For an admitted production chain, an unexpected interruption retains two
complete restart generations. After all
old owned chain jobs are terminal, explicitly reviewed recovery validates the
entire state, bookkeeping and remaining-work/replay feasibility before queueing:

```bash
bash sbatch/submit_part_ev_sparse_code_sporc.sh --mode resume --reviewed --output "$SPORC_PRODUCTION_RUN"
```

Unknown submissions and partial chains block blind retries. Use the recorded
frozen-source reconciliation/repair operations only after inspecting actual
scheduler ownership and intent. A failed benchmark cannot be bypassed with
resume or a green summary. Final evaluation requires authenticated full training;
reporting additionally requires every complete matching prediction chunk.
