# Competitive sparse-code State-EV

Independent seed-101 implementation of [the scientific plan](../part_ev_state_compare/COMPETITIVE_SPARSE_CODE_UPDATES_PLAN.md). Local verification is in progress; no jobs, remote checks, environment changes or independent-test access are authorized or performed here.

All eight native particle FFNs use two nonnegative code updates with512 atoms, a differentiably normalized shared analysis/reconstruction dictionary, learned positive thresholds and two bounded steps. Native synthesis, norms/dropout/in-place residual behavior, all-eight full LW EV/State communication and both native class blocks remain. Construction asserts2,327,478 parameters/293 tensors/13 mutable BNs. Controls are definitions only, never extra automatic full trainings. CE/Ranger/seed101/batch512/1M attempted updates/50 checks are unchanged.

The latest user instruction overrides planned automatic allocation segmentation: production requests the complete benchmark-derived walltime in **one** allocation, including the documented1.30 margin and shutdown reserve. There is no arbitrary five-day/480-hour/960-hour default. Live scheduler limits remain binding; infeasibility fails admission rather than clamping, splitting or shortening training. Unexpected interruption preserves complete-state checkpoints for explicit reviewed recovery. It never silently adds an allocation.

The initial pipeline queues prepare -> benchmark -> summary/admission -> dispatch. Summary and the already-queued dispatcher separately reconstruct numerical/state evidence and actual allocation identity. Dispatch submits one admitted fresh candidate train -> full-completion gate -> complete5M-validation evaluation -> report. Incomplete training cannot authorize evaluation; incomplete predictions cannot authorize completed results. Independent20M test data stays sealed.

Commit/synchronize relevant source before freezing a new run. Example Tigris commands (no job submitted by this document):

```bash
cd /home/ryreu/atlas/Fresh_check
SPARSE_PY=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python
SPARSE_RUN="$PWD/checkpoints/part_ev_sparse_code/sparse_s101_v1"
"$SPARSE_PY" -B scripts/submit_part_ev_sparse_code.py --mode plan --platform tigris --output "$SPARSE_RUN"
"$SPARSE_PY" -B scripts/submit_part_ev_sparse_code.py --mode pipeline --platform tigris --output "$SPARSE_RUN" --reviewed
"$SPARSE_PY" -B scripts/submit_part_ev_sparse_code.py --mode review --output "$SPARSE_RUN"
"$SPARSE_PY" -B scripts/submit_part_ev_sparse_code.py --mode status --output "$SPARSE_RUN"
```

Local mathematical/gradient/learning/serialization/source/submission checks will be recorded after completion. Actual aarch64/Slurm/storage, ROOT/two-worker replay, CUDA AMP/overflow, GH200 memory/runtime and production admission remain pending remote gates. No classification gain is claimed.
