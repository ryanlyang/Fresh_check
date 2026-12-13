# Focused particle–field precision diagnostic

The retry benchmark **22224707** failed before learning/restart/timing qualification.
Both ranks reported AMP logit `0.63427734375` versus FP32
`0.6302269697189331`: error `0.0040503740`, above the unchanged
`0.002 + 0.002 * abs(reference)` bound (`0.0032604539`). The failed summary
22224708 consequently did not authorize production. This is separate from the
earlier missing-log / missing-benchmark failure and provides no classification
performance result.

## Scope and evidence

`scripts/diagnose_part_ev_particle_field_precision.py` imports the **failed
campaign's original source** in a fresh process, authenticating its complete
`source_manifest.json` before imports and again after collection. It records
source/tool identities, runtime/GPU metadata, seed-101 parameter identity and the
original parity/precision declarations. Frozen source is read-only; bytecode
writes are disabled. No checkpoint, ROOT file, training stream or optimizer is
opened or constructed. No production controller, dispatch or submission is used.

It uses the two existing fixed synthetic fixtures: `(n=3, seed=618)` and
`(n=7, seed=1770)`, with the full 12-block / 2,458,763-parameter / 227-tensor model.
Trimming and checkpointing are disabled and dropout is off, matching the active
independent-reference probe. **One A100** suffices to localize this per-rank
failure; the tool does not qualify DDP, production memory, throughput or restart.

Each fixture collects actual FP32 execution and the independent explicit FP64
oracle, then current FP16 autocast and eight temporary FP32 counterfactual scopes:
each input embedding separately, both embeddings, classifier head, measure
scorers, particle-value maps, field fusion maps and FFN linears. All scopes use the
same unchanged parameter bytes and inputs. They are diagnostic interventions,
**not approved training profiles**. FP32 linear outputs can also promote the
following exact GELU; observed module dtypes capture that effect. Existing field
reductions and geometry keep their original declared precision.

For every profile the report retains all 20 logits, both AMP-to-FP32 and
AMP-to-independent-FP64 forward comparisons, CE loss, and **all 227 parameter
gradients for both objectives**: the existing fixed logit cotangent and CE with
synthetic labels `[0,9]`. Comparisons keep the original elementwise tolerances;
failed tensors, nonfinite/missing gradients and worst-coordinate witnesses are
retained rather than stopping at the first discrepancy. L2 norms are descriptive
only. Optional `--scales` changes diagnostic backward loss scaling, with no
GradScaler or optimizer updates; the default is the existing scale-one probe.

Layer outputs are compared against original FP32 execution to localize where
differences appear. Those layer comparisons are **not additional admission
gates**, and first observed divergence does not prove a unique causal source.
Forward hooks only observe detached copies; they never replace outputs or detach
the actual computation. Scoped methods are restored even after exceptions, and
parameter/buffer identity is checked after every intervention.

`diagnostic_complete=true` and exit zero mean collection finished, even when
comparisons failed. `baseline_comparisons_passed` refers only to the original
profile and original comparisons. **Every report has `authorizes_training=false`.**
A counterfactual passing these tiny probes does not authorize a precision change
or satisfy any benchmark gate. Any proposed repair needs a separately reviewed,
versioned policy where applicable and full fresh qualification.

After the gradient-only admission v2 revision, this diagnostic deliberately
continues reporting the **original elementwise** comparisons for localization.
It records the source's admission-gradient profile separately (absent for older
sources) and labels its comparison measure. Its gradient failure counts and
`baseline_comparisons_passed` are not v2 admission verdicts. The separate v2
collector/controllers reconstruct the normwise criterion from full raw arrays.

## Queue on sporcsubmit

From the updated repository on **sporcsubmit**, preview first:

```bash
PF_PY=/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python
PF_CAMPAIGN=checkpoints/part_ev_particle_field_sporc/particle_field_2a100_s101_retry1
PF_DIAG=diagnostics/particle_field_precision_22224707_v1

"$PF_PY" -B scripts/submit_part_ev_particle_field_precision_diagnostic.py \
  --campaign "$PF_CAMPAIGN" --output "$PF_DIAG"
```

Then submit the single diagnostic by adding `--submit`:

```bash
"$PF_PY" -B scripts/submit_part_ev_particle_field_precision_diagnostic.py \
  --campaign "$PF_CAMPAIGN" --output "$PF_DIAG" --submit
```

The launcher uses the existing campaign's interpreter/account and requests
**one A100, four CPUs, 32 GiB and 30 minutes on tier3**. It freezes the diagnostic
and worker under the new output directory, authenticates those copies on the
worker, and checks the actual request with `sbatch --test-only` before the one
submission. Preview creates nothing and contacts no scheduler. Submission clears
inherited Slurm submission options, creates no dependency or production chain,
and never cancels jobs. An existing output directory is refused; ambiguous
scheduler replies retain their intent and response without automatic resubmission.

The launcher prints the job ID and exact log paths. After completion, inspect
`$PF_DIAG/diagnostic_JOBID.out`, `.err` and `$PF_DIAG/report.json`. The full JSON
contains all comparisons; stdout contains progress and a compact summary. No
benchmark/campaign files are overwritten. CPU emulation is explicitly labelled
and is not A100 evidence.

## Local verification

Tests cover the actual reported failure arithmetic, unchanged forward/gradient
behavior under observation hooks, exception cleanup of temporary precision
scopes, both full-model fixtures and all gradient inventories, frozen-source and
output guards, read-only preview, and labelled fake-Slurm submission/preflight
failure/ambiguous acknowledgement. Hardware qualification remains pending.

Local result: **23 passed in 22.42 seconds**, with two upstream TorchScript
deprecation warnings. This includes a fresh-process standalone run against an
authenticated copied source snapshot and generated-worker Bash syntax. A separate
CPU-emulation CLI run completed both fixtures and all nine profiles; comparisons
that failed remained recorded. No remote checks or jobs were run.

```powershell
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q tests/test_part_ev_particle_field_precision_diagnostic.py --basetemp=.tmp/pf-precision-diagnostic-tests-final
```
