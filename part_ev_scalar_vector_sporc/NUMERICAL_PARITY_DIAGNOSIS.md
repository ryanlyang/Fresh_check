# Scalar/vector SPORC numerical admission failure

The user supplied the frozen benchmark stderr for job **22222490**, campaign
`scalar_vector_2a100_s101_v1`. Preparation 22222489 completed. The benchmark
failed inside `verification.independent`, before DDP-gradient/learning probes
and production dispatch. Both ranks reported the same numerical comparison:

| Quantity | Observed |
| --- | ---: |
| Actual element | 0.08073985576629639 |
| Reference element | 0.06961750984191895 |
| Maximum absolute error over the tensor | 0.039144039154052734 |
| Maximum elementwise tolerance ratio | 6.557309993964247 |
| rtol / atol | 0.01 / 0.001 |
| Tensor elements | 128 |

These are the frozen AMP-gradient comparison tolerances. The torchrun
`ChildFailedError` is the launcher reporting that earlier numerical exception.
The provided trace does not report OOM, walltime exhaustion or an allocation
request error. It also does not name the failed tensor or independent subprobe;
the exact A100 path must not be invented from the scalar witness alone.

## Subsequent actual A100 diagnostic: job 22224052

The user subsequently supplied the diagnostic stdout and read-only summaries
from its existing 425-KiB JSON report. Both forward comparisons passed their
original elementwise bounds. All 277 gradient records were complete in each
case. This was a completed diagnostic with reported numerical failures; the
script's intentional exit 1 explains its Slurm `FAILED` label.

| A100 fixture | Elementwise gradient failures | Worst tensor | Worst component ratio | Relative L2 error of that tensor |
| --- | ---: | --- | ---: | ---: |
| n=3, seed=618 | 20 / 277 | jet_token | 6.55731 | 0.203057% |
| n=7, seed=1770 | 32 / 277 | embed2.bias | 28.58466 | 0.180542% |

The n=3 forward maximum tolerance ratio was 0.498409; n=7 was 0.868547.
The latter worst gradient coordinate was index 17: AMP -0.04736328125,
FP32 -0.01460409164428711. Its tensor-wide error norm was 0.1766815830
against reference norm 97.86180957. Thus a large componentwise failure ratio
coexists with a small overall vector error. This does not make the original
componentwise criterion pass or prove acceptable optimization behavior.

A read-only assessment of **all** 277 tensors using
`error_l2 / (0.001 + 0.01*reference_l2)` had maxima 0.224039 at n=3
(`blocks.4.u_s.weight`) and 0.264420 at n=7 (`blocks.11.u_s.weight`).
That is evidence for reviewing the error measure, not production admission.
These A100 results were supplied by the user; the agent did not access the
remote machine or independently authenticate the full report.

Local CPU FP16 emulation of the same full model, two frozen fixtures, original
linear cotangent and actual FP32 comparison reproduces substantial mismatches.
On Torch 2.10.0+cpu, one-thread execution:

| Fixture | Failed gradient tensors / 277 | Worst ratio | Worst tensor |
| --- | ---: | ---: | --- |
| n=3, seed=618 | 24 | 15.42617 | jet_token |
| n=7, seed=1770 | 33 | 18.49050 | embed2.bias |

These are CPU/backend-specific observations, not reconstructed A100 measurements.
The n=3 FP32 jet-token reference at the worst local element was 0.0696383417,
close to the supplied remote value. This points toward initial token/stem
sensitivity but does not prove a single responsible operation on A100.
Diagnostic loss scales 4, 16, 64, 256 and 1024 did not clear either fixture.
Temporary, no-training CPU probes of FP32 jet statistics, embeddings, the first
block, scalar QKV maps or the classifier also did not supply a verified small
repair. None of those precision variants was applied to the implementation.

## Read-only reproducer

`scripts/diagnose_part_ev_scalar_vector_precision.py` evaluates both unchanged
fixtures and all 277 gradients before reporting failure. It records tensor names,
shapes/dtypes, worst indices/elements, error norms, original thresholds, source
hashes, initialized model hash, Torch version and actual device identity. It uses
no dataset, optimizer update, training checkpoint or scheduler command. It can
read the failed immutable source snapshot without editing it. Reports always
have `authorizes_training=false`; a comparison failure exits with status 1.
When a frozen snapshot is selected, its complete original source manifest is
authenticated before importing model code; changed or missing source is rejected.

Local emulation (the loss-scale option is diagnostic only):

```powershell
& .tmp/regression-py310/Scripts/python.exe -B scripts/diagnose_part_ev_scalar_vector_precision.py --device cpu --threads 1 --scales 1 16 256 1024 --output .tmp/scalar_vector_cpu_fp16_diagnostic.json
```

After committing/pushing the new script and pulling it on SPORC, **inside a
separately authorized allocated GPU job**, the corresponding read-only command
is:

```bash
/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B \
  scripts/diagnose_part_ev_scalar_vector_precision.py --device cuda \
  --source checkpoints/part_ev_scalar_vector_sporc/scalar_vector_2a100_s101_v1/source \
  --output diagnostics/scalar_vector_22222490_fp16.json
```

The command itself submits no job. Existing outputs and campaign/source paths
cannot be overwritten by the report writer. No remote checks or jobs were run
to prepare this diagnosis. CPU diagnostic/test results cannot admit production.

## Status

**The original campaign remains failed under its original numerical rule.**
Diagnostics do not repair or admit that campaign. Model equations,
initialization, fixtures, cotangent, executed precision, recipe and all other
dispatch gates remain unchanged.
The failed campaign stays intact. There is no production-training progress from
this benchmark to resume, and an unchanged resubmission is not a verified fix.

The A100 diagnostic identifies the failures and their small whole-tensor norm
errors. On December 12, the user approved implementing and testing the separately
versioned [cross-precision gradient criterion](AMP_GRADIENT_ADMISSION_REVIEW.md).
Fresh version-2 software now uses that criterion with retained raw arrays and
legacy coordinate failures. This is an explicit change in numerical acceptance,
not a retroactive pass or a change to model precision. Renewed actual benchmark
qualification is still required, including packed Q/K/V slices not recoverable
from the historical scalar summaries.
No classification-performance conclusion follows from this admission failure.

## Local verification of diagnostic tooling

Using the existing `.tmp/regression-py310/Scripts/python.exe -B` environment:

- `pytest -q tests/test_part_ev_scalar_vector_precision_diagnostic.py tests/test_part_ev_scalar_vector_model.py tests/test_part_ev_scalar_vector_sporc_launcher.py --basetemp=.tmp/scalar-vector-parity-diagnosis`:
  **39 passed, one GH200-only skip**, 35.65 seconds.
- After adding frozen-manifest authentication and CLI edge-case coverage:
  `pytest -q tests/test_part_ev_scalar_vector_precision_diagnostic.py --basetemp=.tmp/scalar-vector-parity-diagnostic-final`:
  **10 passed**, 6.00 seconds. Two upstream Torch/Weaver deprecation warnings.
- The actual standalone CLI wrote
  `.tmp/scalar_vector_22222490_cpu_fp16_diagnostic_v1.json`, completed both
  fixtures/all 277 tensors and returned **exit 1**, as required for the observed
  numerical failures. That failure is retained, not turned into a passing result.
  The report records zero optimizer updates and cannot authorize training.

These passing software tests do not mean the underlying numerical gate passes.
No production mathematics, fixtures, precision or tolerances were edited.
