# Reciprocal v2: disposable FP32-core A100 diagnostic

This is an experimental precision exception, not an adopted candidate or a
production entry point. The user authorized preparing and testing it after the
saved two-step investigation showed large, scale-sensitive AMP step gradients,
including a passing CPU/GPU agreement control. No old snapshot or active
campaign is edited.

Only the three fresh reciprocal-v2 macros change execution precision. Their
original `pure` method runs with autocast disabled during both forward and
checkpoint recomputation. Native state/anchor and master parameters are FP32;
FP64 execution copies remain FP64 for references. Both refinement steps, all
four learned contractions, RMS/softmax, tied returns and updates retain the
original equations, masks and graph connections. Parameters, initializer,
dimensions, step sizes, checkpoints, outside-core AMP, Ranger, LR and GradScaler
are retained. No module factory or original global is monkeypatched. A private
function-globals copy reuses the frozen disposable runtime body with only the
precision observer replaced.

## CPU prerequisite

Preparation runs a cold, CPU-only subprocess in the recorded existing SPORC
interpreter. It authenticates the original diagnostic source, independently
reviews all six old 80-case arms/four traces and rebuilds the two-case derivative
investigation. The saved derivative sidecar's source/request/report identities,
operands, objective coefficients and reference fingerprints must match. A host
that changes those fingerprints requires a fresh derivative investigation;
there is no silent substitution of reference bytes.

The freshly rebuilt FP32-versus-FP64 force, output and all seven gradients use
the existing original-unit L2 envelope, `0.001 + 0.01 * reference_norm`. All
seven directional checks use fixed steps: 2^-34 for the sensitive zero-state
direction and 2^-12 for other leaves. Their declared *diagnostic readiness*
allowance is `1e-6 + 1e-4 * abs(directional_derivative)`, not a new production
bound. These checks include the remaining saved results the short stdout
summary did not display. Preparation records their results. Submission blocks
unless the independently rebuilt prerequisite passes. Every authority flag
remains false even when the diagnostic/readiness checks pass.

## One separate allocation

One A100 40-GB GPU, four CPUs, 16 GiB host memory, two Torch threads, **90-minute
maximum**. The existing account/QoS/interpreter/environment are reused; no
environment is installed or changed. TF32 stays off, native FP16 reduced
precision reduction stays True outside the core. This is one-rank diagnostic
work, not a two-A100 benchmark or an estimate of production walltime.

The fixed stages are:

1. All original 80 core cases, at both objective powers **0 and -20**. Run the
   analytic and independent scalar-potential programs inside the FP32 exception
   under an outer FP16 context. Save first force, output, all seven scaled FP32
   gradients and actual forward/outer-backward matrix dtype counts. Objective
   coefficients are the original CPU FP32 coefficients, copied unchanged to
   each execution device. CPU FP32/FP64 references upcast the original FP32
   operands. Check scale invariance and use the original force/outer-gradient
   bounds. No alternative scale or reduction search is performed.
2. The three original full-model gradient fixtures in FP16-with-FP32-core,
   whole-model FP32 and FP64. Retain all 147 gradients and the existing named
   gradient-unit comparisons and fixed-256 proof. The CPU reviewer regenerates
   the FP64 full-model reference independently. Saved native geometry is
   qualified by the existing scoped coordinate/mass verifier.
3. Eager/checkpointed equality with observed outside-core activations and all
   six FP32 forward/recomputed contractions in each learned macro scope.
4. Sixteen successful disposable CE/Ranger updates, at most 64 attempts, with
   the original adaptive GradScaler, recipe, LR and 147 active tensors. Use the
   original synthetic learning fixture; compare initial/final CE with the same
   final BN buffers. Preserve first raw health/precision, initial/final state,
   optimizer/scaler and attempted-update history. This is not campaign exposure.
5. Original AMP versus FP32-core timing at batch 256 and lengths 64/128, with
   all particles valid, each in fresh model/optimizer state. Twenty warmups and
   twenty measured attempts, actual skip counts, first precision audit and
   allocated/reserved GPU memory. Keep the 90% memory envelope and 5% measured
   skip ceiling. OOM is a recorded infeasible mode, not an unexplained success
   or a reason to change batch size automatically. Allocator retry/OOM counts
   are deltas from each mode's recorded starting counters; a previous mode's
   OOM cannot contaminate a later measurement.

Gradient fixtures retain the original nonzero State-EV clone rule; both timing
controls use that same existing clone operation with seed 618 to exercise the
active branches. Disposable learning starts from the untouched seed-101
initializer. No clone or learned probe state is available to production.

The independent CPU review authenticates the completed owned allocation and
full submit/log paths, verifies every frozen source and packet, reconstructs
the numerical comparisons, validates precision/health/counters and reevaluates
learning logits with frozen final BN and qualified saved geometry. Producer
green summaries cannot authorize the result. Changed report/packet bytes or
incomplete inventories block review. Even a passing review cannot dispatch
training; adoption and a fresh complete benchmark remain separate steps.

## Storage and source isolation

The new snapshot is additive to the original saved diagnostic's complete source.
No original tensor banks, dataset, checkpoints or active outputs are copied or
modified. Source is capped at 256 MiB and new raw results at **768 MiB**, with
96-MiB packets, 16-MiB result metadata and a 1-GiB free-space reserve. All raw
publications are exclusive, flushed, hashed and read back. Original source,
metadata and the CPU prerequisite are authenticated before submission. A
durable unknown submission intent blocks duplicate submission and supports
explicit owned-job reconciliation. Reruns require fresh output directories.

## Commands on SPORC after committing/pushing/pulling this change

Preparation submits nothing and may take several minutes for CPU replay:

```bash
cd /home/ryreu/atlas/Fresh_check
DIAG="$PWD/diagnostics/reciprocal_fp32_core_a100_20261227_v1"
CUDA_VISIBLE_DEVICES="" python3 -B scripts/manage_part_ev_reciprocal_fp32_core.py \
  --mode prepare --output "$DIAG" \
  --base-diagnostic "$PWD/diagnostics/reciprocal_core_precision_a100_20261225_v1" \
  --derivative-report "$PWD/diagnostics/reciprocal_two_step_derivative_review_22263279_v1.json"
```

When `prerequisite_passed` is true, explicit submission queues only this
standalone diagnostic:

```bash
python3 -B scripts/manage_part_ev_reciprocal_fp32_core.py --mode submit --output "$DIAG"
```

Read status or independently review the completed result:

```bash
python3 -B scripts/manage_part_ev_reciprocal_fp32_core.py --mode status --output "$DIAG"
CUDA_VISIBLE_DEVICES="" python3 -B scripts/manage_part_ev_reciprocal_fp32_core.py --mode review --output "$DIAG"
```

No production or control-training chain is created by these commands. A
passing diagnostic is evidence for a later scoped adoption proposal only.

## Local validation

Python 3.14.3 / Torch 2.12.1+cpu, two threads; no local CUDA execution or Slurm
submission. The full 80-case bank passed at both powers (160 packets), all three
full-model gradient fixtures passed, checkpoint/eager gradients and state
matched, and disposable learning passed the original 16-success/147-active/
loss-decrease checks. This is CPU preflight; the recorded SPORC environment and
actual A100 memory/speed remain to be measured.

**177 distinct tests passed** across the final runs: the combined new/original
core, derivative and trace suites passed 165 tests in 231.30 seconds; ten
targeted follow-up checks passed in 6.47 seconds, including seven new checks for
the worker's RUNNING identity matching the same completed allocation; seven
allocator/source checks passed in 9.65 seconds, including five new tests for
independent per-mode counters after a prior OOM and rejection of hidden OOMs.
Existing native Torch warnings remain. Every overlay Python file passed Python
3.10 grammar checks, and the shell wrapper passed `bash -n`.

```text
.venv\Scripts\python.exe -B -m pytest tests/test_reciprocal_fp32_core_diagnostic.py tests/test_reciprocal_core_precision.py tests/test_reciprocal_two_step_derivative_investigation.py tests/test_reciprocal_trace_operand_analysis.py -q --disable-warnings
.venv\Scripts\python.exe -B -m pytest tests/test_reciprocal_fp32_core_diagnostic.py -k "review_binds or cold_prerequisite or additive_snapshot or source_files" -q --disable-warnings
.venv\Scripts\python.exe -B -m pytest tests/test_reciprocal_fp32_core_diagnostic.py -k "allocator or prior_mode or source_files or additive_snapshot or timing_review" -q --disable-warnings
```

Coverage includes fixed scales/reference math, preserved original factories and
RNG, FP64 graphs, complete gradient names/shapes, missing/forged matching roles,
checkpoint precision, populated Ranger moments/slow weights and wrapped
Lookahead counters, fixed finite-difference readiness, cold propagation of the
original reviewer, additive committed source closure, packet/metadata tampering,
bounded storage, source/owner/resource/submit-line authentication, prerequisite
failure before Slurm, and durable unknown acknowledgements. Scheduler/authority
fixtures are mocked; they do not represent actual A100 qualification.
