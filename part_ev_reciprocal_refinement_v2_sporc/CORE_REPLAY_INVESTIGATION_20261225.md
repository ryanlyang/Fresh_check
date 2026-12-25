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
under local Python 3.14. No environment was modified. At that handoff, actual
saved-packet replay on the original SPORC environment remained pending.

## Completed SPORC replay and next investigation

The user supplied the subsequent complete sidecar for job 22252949, frozen source
`c662fcedd69c57e8c4cfbfbc3621ad57c2a189afc9f8462e6ede4dde456d2816`, using
Torch **2.5.1+cu118**. Both ranks passed all 80 same-device comparisons. Each rank
failed CPU reconstruction on these same five cases; every failure starts with
exactly zero state:

| N | Seed | Failing leaves | Anchor tolerance ratio |
| ---: | ---: | --- | ---: |
| 65 | 2409 | anchor | 1.28898 |
| 128 | 2409 | anchor | 1.53747 |
| 65 | 4291 | anchor, t_raw | 1.22598 |
| 97 | 4291 | anchor | 1.08249 |
| 128 | 4291 | anchor | 1.08009 |

For N=65, seed4291, the t_raw error is 0.07484436, reference magnitude 0.24951172
and allowed error 0.00349512: tolerance ratio **21.41398**. It must not be called a
marginal miss. All force/output reconstructions pass. Same-device agreement and
the rank symmetry do not establish that either backward program has sufficient
cross-device numerical accuracy, or isolate the cause of the mismatch.

The first interrupted attempt stopped during a cold SymPy/mpmath import; its
KeyboardInterrupt is separate from the subsequently completed replay. New
sidecars print an initial import/authentication message to stderr, preserving
the final JSON on stdout.

A disposable local CPU study evaluated all 80 cases at the seven preset scales
2^-20 through 2^-14. No policy field was mutated. The analytic/scalar *outer leaf
gradient* comparisons gave the following results on Torch2.12.1+cpu:

| Scale power | Nonfinite cases | Comparison-failing cases |
| ---: | ---: | ---: |
| -20 | 0 | 0 |
| -19 | 0 | 0 |
| -18 | 0 | 0 |
| -17 | 0 | 1 (T, N65/seed4291/state scale1) |
| -16 | 0 | 1 (t_raw, N65/seed4291/zero state) |
| -15 | 0 | 0 |
| -14 | 9 | 9 |

For N65/seed4291/zero state, the CPU scalar t_raw derivative after unscaling
changes substantially across scales despite unchanged forward values. A separate
outer-backward trace at the adopted scale observed nonzero wide-accumulation
matrix-product entries rounding to FP16 zero and many subnormal inputs. These
are actual local observations of limited dynamic range, not proof of the exact
A100 cause. The passing N7 zero-state control also has such rounded-to-zero
entries; counts alone do not explain why the larger cases disagree. No
successful scale is selected or substituted into qualification.
Increasing a scale can introduce overflow or new disagreements. A CPU/A100
comparison at a different scale is still unknown, even when two CPU programs
agree. The original A100 and CPU programs remain required at their approved scale.

`scripts/investigate_part_ev_reciprocal_v2_core_scaling.py` repeats this bounded
study on the **original recorded interpreter/Torch version**, using the failed
run's authenticated frozen source. It evaluates the full 80-case bank at all
seven fixed scales, checks bitwise identical forwards across those controls,
and reports original-bound comparisons and nonfinite leaves. A six-case outer
FP16 matrix trace (five failures plus one passing zero-state control) compares
each captured product with FP64 accumulation of its already-rounded operands,
then FP16 rounding. This is an arithmetic observation, not a new admissibility
bound. The trace must observe actual half matrix operations and leave all final
values and gradients exactly unchanged. Saved A100 scalar t_raw values and
default-scale CPU replays are included for the trace cases.

The sidecar writes only a new, at-most-eight-MiB JSON file. No alternative-scale
tensor bank is retained or accepted as admission evidence. It always reports
`authorizes_training=false`, `changes_admission=false`, `adopts_alternative=false`.
No optimizer, classifier, JetClass data, new GPU job or environment change is
involved. The original probe scale, raw benchmark and production precision stay
unchanged. After synchronizing the script:

```bash
cd /home/ryreu/atlas/Fresh_check
CUDA_VISIBLE_DEVICES="" /home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B \
  scripts/investigate_part_ev_reciprocal_v2_core_scaling.py \
  --run "$PWD/checkpoints/part_ev_reciprocal_refinement_v2_sporc/reciprocal_v2_s101_geometry_mass_v1" \
  --output "$PWD/diagnostics/reciprocal_v2_core_scaling_20261225_v1.json"
```

It uses two CPU threads and prints progress every ten cases. The 22 sidecar tests
passed locally, including eight new scaling/trace checks and the fourteen replay
checks. They verify exact agreement with the frozen role at the adopted scale,
actual FP16 underflow observations without substitution, trace value/gradient
parity, unchanged forwards/policy, explicit nonfinite failures and output guards.
The actual local study function also completed all 80x7 controls and all six
trace parity checks in about 113 seconds; its per-case JSON was about 1.67 MB.
At that handoff, original Torch2.5.1 execution and any A100 scale/accumulation
investigation remained pending. No changed gate or production admission was claimed.

## Original-environment scaling result and A100 follow-up

The subsequently supplied CPU sidecar completed in 136.66 seconds under the
original **Torch 2.5.1+cu118**, against the same frozen job 22252949. It found:

| Scale power | Nonfinite cases | Comparison-failing cases |
| ---: | ---: | ---: |
| -20 | 0 | 0 |
| -19 | 0 | 0 |
| -18 | 0 | 0 |
| -17 | 0 | 3: t_raw at N7/seed4291/zero; T at N65 and N97/seed4291/state scale1 |
| -16 | 0 | 1: state and P at N7/seed2409/state scale1 |
| -15 | 0 | 1: t_raw at N65/seed4291/zero |
| -14 | 9 | 9 |

These are CPU analytic/scalar comparisons, not successful cross-device replay.
The counts differ from local Torch 2.12; the original installed environment
therefore remains essential. Forward values remained unchanged across scales.
All six traces preserved complete values/gradients and observed 16 outer FP16
matrix products. The passing N7 control had 64,064 nonzero-wide-to-zero entries;
the five failing larger cases had 28,968–34,344. Those counts do not isolate the
cause. For the problematic N65/seed4291 case, CPU scalar t_raw was 0.24951171875
versus 0.3243560791015625 on both saved GPU ranks. No new scale is adopted.

[The standalone A100 diagnostic](../part_ev_reciprocal_core_precision/README.md)
now defines the next bounded investigation: all 80 original cases at powers
-20, -19 and -18 with native reduced-precision accumulation enabled/disabled,
plus complete matrix traces for one passing and one failing case. It retains
full raw forces, outputs and seven scaled gradients, reconstructs comparisons
independently, and compares the native baseline to both original rank banks.

The original runtime and precision checks explicitly require
`allow_fp16_reduced_precision_reduction=True`. Disabled accumulation is therefore
an **explicit diagnostic exception**, not an allowed production setting or an
automatic verifier correction. Neither a passing alternative scale nor a passing
disabled-accumulation arm qualifies the unchanged candidate. The original
source, training recipe, numerical bounds and failed benchmark remain intact.
No job was submitted; live environment/allocation checks and actual A100 results
are still pending. The README records the fixed resources and operator commands.
