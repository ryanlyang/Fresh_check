# Reciprocal energy refinement

**Optional direct training.** See the [20-day Tigris commands and caveats](../part_ev_tigris_direct/README.md) for the explicit `--skip-benchmark` exception on a fresh output. The benchmark requirements and measured scheduling below describe the default route. Existing dispatchers remain independent and may also launch training.

Independent implementation of [the scientific plan](../part_ev_state_compare/RECIPROCAL_ENERGY_REFINEMENT_PLAN.md). Software verification, remote submission preflight, actual benchmark admission, training completion and final reporting are distinct milestones. No classification gain is established.

The candidate retains native embedding, two full early State-EV blocks and native class/readout. Three independent width128 macroblocks each execute two differentiable analytic potential-gradient steps. The observation anchor is a separate, graph-connected embedding copy. Five physical bias heads share the native prefix. Parameter training is CE-only with the locked fresh101 Ranger recipe.

Initial submission queues prepare → benchmark → summary → dispatch. The already-queued dispatcher independently authenticates raw evidence and submits exactly one candidate train → complete → evaluate → report chain after admission. Failure or missing evidence blocks production; incomplete training blocks evaluation. A green saved summary is insufficient.

Benchmark allocation: **135 minutes (02:15:00)**, internal work deadline7200s with900s shutdown reserve and the actual allocation-end deadline. Production requests the entire measured projection with1.30 safety margin plus measured shutdown reserve, without an arbitrary allocation cap. Live account/partition/QoS limits must admit this single request; no clamping or automatic splitting.

From the Tigris checkout, using the existing environment:

```bash
cd /home/ryreu/atlas/Fresh_check
REFINE_PY=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python
REFINE_RUN="$PWD/checkpoints/part_ev_reciprocal_refinement/reciprocal_s101_v1"
"$REFINE_PY" -B scripts/submit_part_ev_reciprocal_refinement.py --mode plan --platform tigris --output "$REFINE_RUN"
# Initial submission; requires committed reviewed sources and a new output.
"$REFINE_PY" -B scripts/submit_part_ev_reciprocal_refinement.py --mode pipeline --platform tigris --output "$REFINE_RUN" --reviewed
"$REFINE_PY" -B scripts/submit_part_ev_reciprocal_refinement.py --mode review --output "$REFINE_RUN"
"$REFINE_PY" -B scripts/submit_part_ev_reciprocal_refinement.py --mode status --output "$REFINE_RUN"
```

Plan/status are read-only. Pipeline performs actual remote preflight and submits jobs; it was **not run during implementation**. Reviewed terminal-job recovery uses `--mode resume --output "$REFINE_RUN" --reviewed`; it restores complete state and never fine-tunes selected weights. Unknown submission acknowledgements require explicit reconciliation; never blindly reissue sbatch. Relevant dirty executable sources intentionally prevent freezing.

See [decisions and verification](IMPLEMENTATION_DECISIONS.md) for actual local evidence and remaining risks. Automatic evaluation/reporting covers the required full5M validation population after authenticated full training. Independent20M test data remains sealed. Controls are disposable verification definitions; no additional full training is dispatched.
