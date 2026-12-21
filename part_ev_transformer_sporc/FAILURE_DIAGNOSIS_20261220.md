# First four SPORC benchmark failures

This diagnosis uses the supplied job accounting and logs. It is not a live queue
query, a completed GPU admission or a scientific performance result. Existing
campaigns and frozen snapshots remain untouched. No jobs were submitted or
cancelled, no RC environment changed, and no JetClass data opened locally.

| Candidate | Observed cause | Correction / remaining work |
| --- | --- | --- |
| Measurement axial, benchmark 22237138 | `TimeoutError: Incomplete benchmark after deadline/stop`. The old 180-minute request reserved 15 minutes for shutdown. Candidate completed all 4,200 real-loader attempts and capacity probes; control reached only its first 1,000-step window. | Prospectively request **360 minutes**, with 345 minutes available before the same shutdown reserve. Preserve both full timing arms, every window and all gates. Rebenchmark in a fresh output; the old partial result cannot admit. Six hours provides headroom, not a measured guarantee. |
| Sparse code, benchmark 22237147 | Slurm **`NODE_FAIL`**, elapsed 00:08:28. No Python exception; progress files reached distributed gradients, BN, learning and the uninterrupted restart trajectory. No `benchmark.json` survived. | Scheduler-reported node loss is established; its underlying cause is unknown. No architecture or tolerance failure is shown and no numerical change is justified. A fresh complete benchmark is required. Do not retry into the immutable old proof paths or treat partial packets as admission. |
| Mixed orthogonal, benchmark 22237156 | Native AMP verifier rejected a numerical comparison: ratio **1.0450644** of the allowed error. Both ranks reported the same violation. | Still **blocked**. The old error omitted the fixture/tensor name and raised before publishing that fixture. Add labelled, bounded failed-fixture retention and an isolated frozen-source diagnostic before selecting any mathematical/precision correction. |
| Reciprocal refinement, benchmark 22237165 | Native AMP verifier rejected a numerical comparison: ratio **1.0334141**. Both ranks agreed. | Still **blocked** for the same diagnostic gap; do not infer that the force equations are wrong or that a small violation is acceptable. |

The summary failures are consequences: axial/mixed/reciprocal had incomplete
benchmarks; sparse had no benchmark artifact. Their refusal to authorize training
was correct. The unrelated relational-scaling `No NCCL transport overrides`
traceback belongs to another setup and is not a diagnosis of these four ports.
The autocast and mask deprecation warnings are not the reported fatal errors.

## Implemented corrections

Axial's SPORC allocation and internal deadline change together. Its scientific
architecture, initialization, numerical limits, precision, batches, optimizer/LR,
training/validation counts, source-native Tigris allocation and production runtime
policy stay unchanged. Production still requests the complete measured run with
the original safety margin, subject to live scheduler limits.

Mixed/reciprocal gradient errors now name the fixed N/seed, comparison and exact
tensor/head/QKV unit, with L2 error, allowed error, reference norm and maximum
absolute error. A rejected case publishes the existing bounded raw gradient slot
and operator witness, then raises; it never returns a passing proof. Admission
explicitly rejects a packet carrying `failure`, in addition to independently
recomputing all existing mathematical and numerical requirements. These are
diagnostic changes, including in the native verifier; no model forward/backward
or tolerance changed.

Every new benchmark publishes a small durable `benchmark_progress.json` before
each major stage. Timing logs identify candidate/control and phase. Progress
always has `authorizes_training=false`; summaries and dispatch still require
the complete authenticated benchmark and reconstruct every substantive gate.
A hard node loss cannot guarantee a final error record, but the last stage can
survive it. Automatic retries/requeues have not been introduced.

## Isolated numerical diagnostic

[diagnose_part_ev_transformer_sporc_precision.py](../scripts/diagnose_part_ev_transformer_sporc_precision.py)
authenticates an original prepared mixed/reciprocal SPORC campaign and its complete
source manifest, imports dependencies solely from that snapshot, and requires the
original installed environment on **one visible A100**. This reproduces the
rank-local native qualification, not DDP admission or two-GPU capacity/runtime.
It never modifies the old campaign, loads ROOT/test data, constructs an optimizer,
updates parameters or submits jobs. Outputs must be new and separate, are bounded
at 2 GiB, and include the executed script, provenance, raw tensors and all failures.

For candidate and native control, it runs all original gradient cases N=3/7/128
at their original seeds in FP64, FP32 and FP16. It compares both the original
unscaled backward and a fixed scale-256 backward, unscaled to the same master
gradient units. The latter is **diagnosis only**: it changes neither the admitted
probe policy nor production GradScaler. All named/head/QKV/scalar units retain
their original bounds. Observation-only hooks expose embedding, first pair
projection, block and macro outputs/cotangents. Tests check that hooks preserve
values/gradients, scaled backward preserves forward values, and model/BN/RNG
state is unchanged. The CUDA diagnostic additionally records every comparison
in the exact native candidate forward bank, including reciprocal forces. Numerical
failures are collected rather than hidden; non-numerical exceptions remain fatal.
Every report explicitly denies training authorization.

A CPU emulation mode checks this tool's integration and synthetic backward; it
is labelled separately and skips the CUDA-native forward bank. The first local
N=3 half emulation did not reproduce the A100 violations. That does **not** justify
altering tolerances, blaming underflow, choosing a new precision island or calling
the GPU problem fixed. The GPU diagnostic must establish the failed unit/case,
candidate-versus-control behavior, forward versus backward discrepancy, and
whether scaling contributes before any further correction is selected.

After synchronizing these reviewed files, the following manual commands queue
only two disposable diagnostic jobs. They do not queue preparation, benchmarks,
dispatch or training. The diagnostic script is copied before submission; the
original campaign snapshots remain the source authority. Use a fresh diagnostic
directory name; do not overwrite an earlier attempt. Live Slurm/account/QoS may
reject a request; do not alter the existing environment to force it through.

```bash
cd /home/ryreu/atlas/Fresh_check
D="$PWD/diagnostics/transformer_sporc_precision_20261220_v1"
mkdir "$D" || exit 1
cp scripts/diagnose_part_ev_transformer_sporc_precision.py "$D/diagnose.py"
PY=/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python
for entry in mixed_orthogonal:mixed reciprocal_refinement:reciprocal; do
  method=${entry%:*}; tag=${entry#*:}
  campaign="$PWD/checkpoints/part_ev_${method}_sporc/${tag}_s101_v1"
  sbatch --parsable --job-name="${tag}_amp_diagnostic" \
    --partition=tier3 --account=reu-aisocial --nodes=1 --ntasks=1 \
    --cpus-per-task=4 --mem=16G --gres=gpu:a100:1 --time=00:45:00 \
    --no-requeue --output="$D/${tag}_%j.out" --error="$D/${tag}_%j.err" \
    --wrap="PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 '$PY' -B '$D/diagnose.py' --campaign '$campaign' --output '$D/$tag'"
done
```

The two `report.json` files and their per-case JSON reports identify all failures;
raw packets retain tensor evidence for subsequent reconstruction. A diagnostic
completing successfully means collection finished, **not** numerical qualification.
Do not substitute it for benchmark admission. The final source/environment check
and manifest authentication must also succeed.

Axial and sparse can be rebenchmarked only from synchronized, committed source
into **fresh** outputs (for example `axial_s101_v2` / `sparse_s101_v2`) with their
existing `--mode benchmark --reviewed` commands. Those queue preparation,
benchmark and summary only. Use `--mode pipeline --reviewed` only when automatic
post-admission production is intended. Mixed/reciprocal full rebenchmarks should
wait for their diagnostic interpretation. No extra full control trainings are
authorized by any of these operations.

## Actual local verification

Final invocations on the local CPU environment:

```text
pytest -q tests/test_part_ev_transformer_sporc_failures.py
14 passed (95.16 s)

pytest -q tests/test_part_ev_transformer_sporc.py -k 'not learning_and_rolling'
46 passed, 1 deselected (251.22 s)

pytest -q tests/test_part_ev_transformer_sporc.py -k frozen_dependency_closure
4 passed, 43 deselected (32.91 s; repeated after the snapshot manifest update)
```

These are **60 distinct passing checks**, including explicit finite-program
values/derivatives, two-rank CPU/Gloo integration, raw failure-packet rejection,
unchanged threshold failures, hook fidelity, fixed forward values under scaling,
progress survival and two complete isolated CPU diagnostic executions. The
long seven-trajectory rolling-continuation test was not rerun for this patch;
its earlier result remains historical evidence, not a new run. New development
tests caught a stage-log keyword collision and incomplete mock-runtime setup;
both were corrected before these final passes.

All four read-only plan commands returned the intended prospective requests:
axial360 / sparse180 / mixed150 / reciprocal135 minutes. Changed Python parsed,
the documented Bash command block passed `bash -n`, and `git diff --check`
passed. No A100/CUDA diagnostic, memory/runtime qualification or independent-test
evaluation was run locally. Mixed/reciprocal AMP failure causes and any justified
precision/math correction therefore remain unresolved pending the GPU evidence.
