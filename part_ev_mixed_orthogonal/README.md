# Mixed orthogonal/interaction attention

**Optional direct training.** See the [20-day Tigris commands and caveats](../part_ev_tigris_direct/README.md) for the explicit `--skip-benchmark` exception on a fresh output. The benchmark requirements and measured scheduling below describe the default route. Existing dispatchers remain independent and may also launch training.

Independent seed-101 implementation of [the scientific plan](../part_ev_state_compare/MIXED_ORTHOGONAL_INTERACTION_ATTENTION_PLAN.md). Implemented and locally verified as **benchmark queue-ready software**; actual GH200 admission and classification improvement are separate, unproven milestones. See [decisions and verification](IMPLEMENTATION_DECISIONS.md) for the mathematical and operational evidence.

Particle blocks 0–3 remain the full eight-head LW State-EV reference. In blocks 4–7, six conventional physics/ordinary-EV/State-EV heads remain; heads 6–7 become mean-preserving rank-eight-factor Cayley value transports. Their old physical bias and pair-value output channels are actually removed. Native width 128, all FFNs, head scaling/output projections, residual casts, both class-attention blocks and the complete input/preprocessing interface remain. The candidate has **2,298,006 parameters, 293 parameter tensors and 13 mutable BNs**. No auxiliary objective or additional optimizer step is used.

The rotating core masks before projections/reductions, centers bounded factors over valid constituents, normalizes with the specified smooth Schatten-8 bound and differentiates through direct 16×16 solves. It uses no basis construction, inverse/pseudoinverse, ridge, detached solve or adaptive fallback. It preserves the mean and value Gram in exact arithmetic conditional on the operator. This does not make the input-dependent network Jacobian orthogonal or guarantee useful classification information. Symmetric physical bias would vanish under antisymmetrization; rotating heads receive geometry indirectly through contextual states.

Damped (fixed gamma .2), signed-Euler and identity-allocation controls are available for verification and separately authorized later studies. No full control is automatically trained. Initial rotating V weights/biases are half their fresh native values; Q/K use the declared native row subsets and initial alpha .5. No benchmark/fixture weights initialize production.

The initial pipeline queues **prepare -> benchmark -> summary/admission -> dependent dispatch**. Summary and the prequeued dispatcher independently reconstruct raw numerical/restart/transaction evidence and authenticate the actual allocations; a saved green summary or Slurm COMPLETED is insufficient. Dispatch automatically submits exactly one fresh candidate **train -> full-completion gate -> evaluate -> report** chain. Durable intents, locks and reviewed reconciliation handle duplicate/partial/unknown submissions. Incomplete training cannot unlock evaluation, and incomplete/mismatched chunks cannot unlock completed reporting.

New benchmark submissions request **2½ hours (`--time=150`)**, with an 8,100-second internal limit (2h15m) and at least 900 seconds for shutdown, further bounded by the actual allocation end time after startup. All specified workloads/gates remain required; unfinished evidence fails admission. Production requests the **complete benchmark-derived runtime**, including the 1.30 margin and measured shutdown reserve, in one allocation. There is no arbitrary production cap or automatic splitting. Actual live account/partition/QoS limits and scheduler test-only feasibility remain binding. Optional explicit resource ceilings default to absent. Existing frozen campaigns/jobs are unchanged.

The locked recipe remains fresh seed 101, batch 512, 1,000,000 attempted updates, 50 scheduled validation checks and native Ranger/LR/scaler/CE-only training. Complete-state checkpoints retain optimizer/cache/Lookahead/scaler, buffers/modes/trimmer, global/private RNG and exact consumed/next-batch stream witnesses. Validation/selection is transactional; two restart generations and bounded selections coexist with retained raw proofs. Unexpected interruptions require reviewed complete-state recovery, including actual replay feasibility, without resetting scientific progress.

Routine final evaluation covers the complete balanced **5M validation population**, which overlaps checkpoint selection. Independent 20M test data stays sealed. No final gain or matched GH200-control result is claimed.

CPU preparation requests 16 GiB. It verifies all 1,050 train and validation files, then checks 4,096 jets per split using one fixed input file per class. The disposable audit alone uses this bounded sample. Benchmark and production loaders still receive the full inventory. Preparation logs record the phase and Linux process peak RSS in KiB.

After a preparation failure, keep the old frozen directory intact. Commit and synchronize the fix, then submit a new pipeline using an unused output name. The example below uses `mixed_s101_v2`. Recovery with `resume` applies only to interrupted production training.

```bash
cd /home/ryreu/atlas/Fresh_check
MIXED_PY=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python
MIXED_RUN="$PWD/checkpoints/part_ev_mixed_orthogonal/mixed_s101_v2"

# Read-only environment/resource/source preview
"$MIXED_PY" -B scripts/submit_part_ev_mixed_orthogonal.py --mode plan --platform tigris --output "$MIXED_RUN"

# Queue all four initial stages, including dependent automatic dispatch
"$MIXED_PY" -B scripts/submit_part_ev_mixed_orthogonal.py --mode pipeline --platform tigris --output "$MIXED_RUN" --reviewed

# Independently reconstruct admission evidence
"$MIXED_PY" -B scripts/submit_part_ev_mixed_orthogonal.py --mode review --output "$MIXED_RUN"

# Read committed progress and scheduler observations
"$MIXED_PY" -B scripts/submit_part_ev_mixed_orthogonal.py --mode status --output "$MIXED_RUN"
```

No second manual dispatch command is needed after successful admission. Later unexpected-stop recovery, after old allocations are authenticated terminal:

```bash
"$MIXED_PY" -B scripts/submit_part_ev_mixed_orthogonal.py --mode resume --output "$MIXED_RUN" --reviewed
```

Actual aarch64/source/data/storage/account/QoS preflight, authentic ROOT/two-worker replay, CUDA FP16/overflow, GH200 full-capacity memory, measured end-to-end runtime/I/O and completed-allocation admission remain pending. CPU-half diagnostics do not certify CUDA. No jobs, RC environment changes, independent-test reads or additional full trainings were performed here; unrelated work and campaigns are preserved.

Local verification: **110 tests passed**, with zero failures/errors/skips; after the diagnostic/profile addition, model/evidence and source/controller reruns passed **47** and **34** tests respectively. Python compilation, Bash syntax, read-only local plan, public core/padded-identity checks and CPU profile scopes also passed. Development failures and their corrections are documented; no numerical gate was waived and no local failure remains outstanding.
