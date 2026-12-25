# Reciprocal v2: saved core replay investigation

Mixed's benchmark-only retry was acknowledged as preparation 22261857,
benchmark 22261858 and summary 22261859. This investigation submits no further
jobs and changes no queued campaign, candidate or admission policy.

## Established evidence

Reciprocal-v2 benchmark 22252949 failed independent reconstruction in
`reciprocal_v2_s101_geometry_mass_v1`. The user subsequently supplied a read-only
CPU replay of saved case `[65, 2409, 0.0]` from both ranks. The scalar AMP anchor
gradient disagreed with the regenerated CPU scalar reference:

- L2 error 3.88152448, allowed L2 error 3.01131569;
- reference L2 norm 301.03156947, tolerance ratio 1.28897960;
- largest absolute element error 0.19523168.

Both ranks gave the same reported comparison. First force, final output and
the six other leaf gradients passed for that case. This is a failure of a
required check, not evidence of classification gains or proof of its cause.
The original failed campaign and its evidence remain unchanged and retained.
The verifier stops on its first failing reconstruction; this does not establish
that the remaining cases pass.

On the existing local Torch 2.12.1+cpu environment, the same CPU scalar case
was recomputed with oneDNN enabled/disabled and 1, 2 or 4 threads. Force, output
and all seven gradient arrays were identical to the two-thread CPU baseline
in these six executions. The failure was not reproduced by those local changes.
This is not an A100 reproduction and does not rule out other arithmetic paths
or installed-version differences. An existing oneDNN/Intel-GPU TF32 warning was
observed during that disposable local test; no remote setting was changed.

PyTorch documents that CPU and GPU arithmetic can differ for identical inputs;
it also describes backend-dependent FP16 accumulation behavior. These are
investigation leads, not a justification to raise an existing error bound.
[PyTorch numerical accuracy](https://docs.pytorch.org/docs/2.12/notes/numerical_accuracy.html)
discusses those limits. Its [AMP documentation](https://docs.pytorch.org/docs/2.12/amp.html)
also explains FP16 backward range and scaling. Neither source establishes the
cause of this specific failure. The approved backward scopes and fixed
`2^-20` probe scale remain unchanged.

## Next evidence collection

`scripts/review_part_ev_reciprocal_v2_core_replay.py` is a separate CPU-only
sidecar, not a replacement verifier. It imports the failed run's frozen source,
requires the original interpreter and prepared Torch version, authenticates
source/launch/preparation/benchmark and both ordered rank bindings, and verifies
each raw packet through the frozen packet loader. It enforces all 80 ordered
case identities and the full adopted qualification metadata.

For each case it regenerates the unchanged CPU scalar AMP program once and
compares both saved ranks' full force/output/seven-gradient arrays using the
original bounds. It also reconstructs all original same-device role/unscale
checks from arrays. Numerical failures are collected rather than stopping at
the first one; malformed or changed evidence aborts the review. Largest-error
indices are extra diagnostics and never substitute for full-array checks.

Only one fresh JSON sidecar is written outside the campaign. Its summary lists
all failed cases and worst ratios. `complete=true` means the analysis finished,
not that qualification passed. Every report retains `authorizes_training=false`
and `changes_admission=false`. No classifier or optimizer is constructed, no
JetClass events are opened, and no new CUDA work or scheduler operation occurs.

After synchronizing the reviewed script, run on SPORC:

```bash
cd /home/ryreu/atlas/Fresh_check
CUDA_VISIBLE_DEVICES="" /home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B \
  scripts/review_part_ev_reciprocal_v2_core_replay.py \
  --run "$PWD/checkpoints/part_ev_reciprocal_refinement_v2_sporc/reciprocal_v2_s101_geometry_mass_v1" \
  --output "$PWD/diagnostics/reciprocal_v2_core_replay_20261225_v1.json"
```

The command uses two CPU threads. Paste its summary; the full sidecar retains
per-case comparisons and error locations. It does not requeue reciprocal or
make its old failed benchmark eligible for production. Any eventual change to
the qualification program still needs a specific, justified proposal before
adoption; no altered precision, objective, fixture or tolerance is installed here.

## Local checks and limits

Fourteen tests passed. They exercise real CPU scalar values/gradients, rejection
of consistently forged agreeing arrays, complete ordered 80-case identity,
both-rank coverage through the last case despite earlier failures, wrong-case
rejection, reporting failure locations and refusal to overwrite a report. The
160-record loop test uses lightweight synthetic arrays; it does not claim an
actual full A100-bank result. Existing Torch JIT deprecation warnings appeared
under local Python 3.14. No environment was modified. Actual saved-packet replay
on the original SPORC environment remains pending.
