# Competitive sparse-code State-EV

For the scientific-v2 CUDA gradient failure in benchmark1433771, see the separate [matched precision diagnostic](PRECISION_DIAGNOSTIC.md). It compares synthetic candidate/reference gradients and traces the first physical pair head; it cannot admit or dispatch production.

**Optional direct training.** See the [20-day Tigris commands and caveats](../part_ev_tigris_direct/README.md) for the explicit `--skip-benchmark` exception on a fresh output. The benchmark requirements and measured scheduling below describe the default route. Existing dispatchers remain independent and may also launch training.

Independent seed-101 implementation of [the scientific plan](../part_ev_state_compare/COMPETITIVE_SPARSE_CODE_UPDATES_PLAN.md). Candidate, benchmark and automatic controller are implemented. See [implementation decisions and verification](IMPLEMENTATION_DECISIONS.md) for the evidence and remaining qualification requirements. **Software queue-readiness does not mean GH200 production admission or demonstrated classification improvement.**

All eight particle FFNs perform two width-512 nonnegative code updates. One differentiably normalized dictionary supplies analysis, reconstruction and reconstruction feedback; native biased synthesis remains separate. Native normalization, dropout, in-place residual dtype, full noncompact all-eight LW State-EV and both class-attention blocks remain. The candidate has **2,327,478 parameters, 293 parameter tensors and 13 mutable BNs**. Diagonal-feedback, one-update, native-reference and wider-FFN controls are definitions only; the automatic campaign runs only the candidate. CE-only Ranger, seed 101, batch 512, 1,000,000 attempted updates and 50 checks are unchanged.

The latest user instruction overrides planned automatic allocation segmentation: production requests the complete benchmark-derived walltime in **one** allocation, including the documented 1.30 safety factor and at least 900 seconds or the measured restart-write cost as shutdown reserve. There is no arbitrary five-day, 480-hour, 960-hour or other default cap. Actual account/partition/QoS limits and `sbatch --test-only` remain binding; infeasibility blocks admission without clamping, splitting or shortening training. Optional explicit resource ceilings default to absent. Unexpected interruption preserves complete-state checkpoints for explicit reviewed recovery, including measured replay feasibility. It never silently adds an allocation.

The initial submission queues **prepare -> benchmark -> summary/admission -> dependent dispatch**. Summary and the prequeued dispatcher independently reconstruct raw numerical/state evidence and authenticate the actual allocations. A green saved summary or Slurm COMPLETED alone cannot authorize production. Dispatch submits exactly one fresh candidate **train -> full-completion gate -> evaluate -> report** chain. Durable intents and locks prevent duplicate training after partial/unknown submissions; unknown acknowledgements require reviewed reconciliation. Evaluation requires the authenticated full training budget and selected checkpoint; reporting requires all matching prediction chunks. Routine evaluation covers the complete **5M validation population**, which overlaps checkpoint selection. Independent 20M test data stays sealed.

New sparse-code benchmarks request **2 hours 15 minutes (`--time=135`)**. The worker reserves 900 seconds for shutdown, so the benchmark can run for up to 7,200 seconds, less any time consumed by allocation startup. All required workloads and admission gates remain mandatory. Incomplete evidence blocks production. Existing frozen campaigns retain their original requests. Production walltime remains benchmark-derived.

**The revised candidate needs fresh GH200 admission.** Benchmark 1433742 in `sparse_s101_v2` failed the original hard-ReLU gradient check. The new scientific version uses a smooth cubic between zero and .01 in both updates. Only the synthetic FP16 gradient probe uses a fixed loss scale of 256, with exact unscaling before comparison. All comparison thresholds and training GradScaler settings remain unchanged. See the [failure analysis](IMPLEMENTATION_DECISIONS.md#mixed-precision-gradient-failure) and [revision](IMPLEMENTATION_DECISIONS.md#revised-candidate-and-probe). The directory suffix counts submissions, so the example uses `v3` for scientific version 2.

Synchronize the committed changes and use a fresh output directory when retrying after a failed preparation or benchmark. These phases create no production checkpoint to resume. The CPU audit reads the first official file of each class per split and checks all 4,096 sampled jets per split. The inventory, headers and hashes still cover all 1,050 train and validation files. Preparation logs include phase and Linux peak RSS. The benchmark and training use the complete native streams.

```bash
cd /home/ryreu/atlas/Fresh_check
SPARSE_PY=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python
SPARSE_RUN="$PWD/checkpoints/part_ev_sparse_code/sparse_s101_v3"
"$SPARSE_PY" -B scripts/submit_part_ev_sparse_code.py --mode plan --platform tigris --output "$SPARSE_RUN"
"$SPARSE_PY" -B scripts/submit_part_ev_sparse_code.py --mode pipeline --platform tigris --output "$SPARSE_RUN" --reviewed
"$SPARSE_PY" -B scripts/submit_part_ev_sparse_code.py --mode review --output "$SPARSE_RUN"
"$SPARSE_PY" -B scripts/submit_part_ev_sparse_code.py --mode status --output "$SPARSE_RUN"
```

`plan` is read-only; on Tigris it inspects the existing interpreter and account/QoS. `pipeline` performs initial-request preflight, freezes a dependency-complete snapshot and submits all four initial jobs, including dispatch. No second manual dispatch command is needed after admission. `review` reconstructs admission evidence; `status` reports committed metadata and scheduler observations without asserting fresh admission.

Complete-state checkpoints preserve Ranger/RAdam/Lookahead/scaler, native buffers/modes/trimmer, RNG, private loader states and consumed/next-batch witnesses. Validation/selection commits are transactional. Two restart generations and bounded selected weights coexist with retained raw proofs under the documented storage budget. After an unexpected stop, explicit reviewed recovery is available:

```bash
"$SPARSE_PY" -B scripts/submit_part_ev_sparse_code.py --mode resume --output "$SPARSE_RUN" --reviewed
```

Local verification: **99 tests passed, zero failures/errors/skips, 176.28 seconds**, plus **two additional partial-write disk/quota fault tests passed**, on the existing CPU environment. The 73 suite warnings concern preserved native Torch/Weaver API and mask-type deprecations. Compilation, Bash syntax and the read-only local plan command also passed. Command and evidence details are in implementation decisions. Actual aarch64/environment/storage/Slurm preflight, real ROOT/two-worker replay, CUDA AMP/overflow, GH200 full-capacity peaks and measured end-to-end feasibility remain **pending substantive gates**. CPU-half diagnostics do not certify CUDA AMP. No remote checks, environment/campaign changes, independent-test reads or extra full control trainings were performed.
