# Forward-only rounded-operand diagnostic

This separate diagnostic investigates the remaining forward discrepancy from
benchmark **22224707**, using the failed campaign's original frozen source. The
gradient-only admission v2 revision does not resolve that forward failure. No
production precision, architecture, comparison bound, recipe or existing
campaign is changed here, and this tool cannot authorize or launch production.

## Fixed population and execution

Use the full seed-101, 12-block / 2,458,763-parameter / 227-tensor model with all
77 scalar linear maps. Constituent lengths are **1, 2, 3, 7, 17, 65, 97, 128**;
each uses both existing synthetic-input seeds **618 and 1770**. These sixteen
cases are fixed in code before new A100 results; they are not a training-seed or
hyperparameter search. The original `(3,618)` and `(7,1770)` cases are included.
No model/data checkpoint or JetClass event payload is opened.

The original active-check mode is retained: evaluation mode, trimming and
checkpointing disabled, grad-enabled forward graphs, **zero backward calls and
zero optimizer updates**. Graphs are discarded after each forward; parameter
gradients must remain absent. FP32 master parameters/buffers are hashed and
verified unchanged after every case. This matches the numerical probe, not
production dropout/trimming or batch-512 execution.

## Computation and evidence

1. **Original FP32 and native AMP forward.** Observe detached layer outputs and
   block-entry states without replacing forward results. An unobserved native
   AMP repeat records whether observation/repetition changed any bits.
2. **Actual rounded operands at every native linear GEMM.** ATen observation
   captures the FP16 matrices, bias and native result. Their values must equal
   the declared FP16 rounding of that same module input/master weights/bias.
   Missing/duplicate GEMMs, unexpected precision, alpha/beta, shapes or unsupported
   separate-bias arrangements are explicit collection errors, never assumed to
   match. The current contiguous full-model route uses one `addmm` per linear.
3. **Local reference.** Compute FP64 dot products from those **same observed
   FP16 operands**, including the rounded bias, then round the result to FP16.
   Record native error before/after final rounding, ULP distances, differing
   element counts and operand hashes. At worst absolute-error and worst-ULP
   coordinates, retain the complete input row/weight column/bias and a separate
   CPU `math.fsum` dot-product witness. Signed zeros and FP16 subnormals are
   handled explicitly in ULP accounting.
4. **Whole-network rounded-linear replay.** Temporarily evaluate all linears
   with FP16-rounded inputs/weights/biases, FP64 accumulation and FP16 outputs;
   preserve the other original operators. Compare its logits with native AMP
   and FP32. This is a **diagnostic precision counterfactual**, not an approved
   production profile or a completely independent full-network oracle.
   Overrides are restored even on exceptions.
5. **Same-input block probes.** Re-evaluate each original block in FP32 and AMP
   using its identical captured FP32 entry state and geometry. Compare local
   differences with the accumulated full-network differences, and record the
   observed relative-error amplification through the first RMS normalization.
   Repeated FP32 output is checked descriptively against the full-path FP32
   output using the existing stricter bound; nonexact repeats remain visible.
6. **Independent tiny forward oracle.** On the two original tiny fixtures only,
   retain the existing explicit FP64 full-model forward comparison. Do not use
   that expensive dense oracle at length 128 or change its mathematics.

Per-layer ratios use the original logit-scale heuristic for localization; they
are not new layer admission gates. Local errors cannot simply be added through
the nonlinear network. A small ULP count does not by itself establish acceptable
whole-model behavior, and a larger near-zero ULP count is not automatically a
coding defect. CPU emulation and A100 results remain explicitly separated.

If the rounded-linear replay reproduces the full-network discrepancy while
individual kernels agree closely with matching-operand references, that supports
rounding/conditioning as an explanation. A localized operator discrepancy calls
for further investigation of that operation/backend. Neither outcome changes a
forward threshold, adopts FP32 FFNs, or admits training automatically.

## Source, outputs and queueing

The standalone driver freezes its existing precision-support helper alongside
itself and the worker; all three are authenticated on the worker. Original frozen
source is fully authenticated before imports and after collection. The original
manifest hash is pinned at submission. Source/model/helper identities, actual
Python/Torch/CUDA/Weaver/NumPy/GPU metadata and backend flags are recorded. TF32
and cuDNN benchmarking follow the existing disabled settings; FP16 reduction and
accumulation settings are recorded without changing them.

From the updated `Fresh_check` checkout on **sporcsubmit**:

```bash
/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B \
  scripts/submit_part_ev_particle_field_forward_diagnostic.py \
  --campaign checkpoints/part_ev_particle_field_sporc/particle_field_2a100_s101_retry1 \
  --output diagnostics/particle_field_forward_22224707_v1 \
  --submit
```

Omit `--submit` for a read-only preview that creates nothing and contacts no
scheduler. Submission first checks the actual request with `sbatch --test-only`,
then submits **one A100, four CPUs, 32 GiB, 30 minutes, tier3** using the existing
campaign's interpreter/account. It creates no dependencies, production chain,
requeue or cancellations. Existing output directories are refused. Ambiguous
scheduler responses are retained with their intent and never automatically
retried. The launcher prints the job ID and exact log paths.

Results are `report.json` and exclusively published per-case files under
`cases/nN_sSEED.json` in the new diagnostic directory. Completed case evidence
survives an interrupted later case. Interrupted runs are not resumed/overwritten
in place. The report repeats the case data for convenient analysis; the measured
local full-population output was about 42 MiB including both copies.

**Exit zero and `diagnostic_complete=true` mean collection completed**, even if
original forward comparisons failed. Every report has `authorizes_training=false`.
Original forward, reference, restart and numerical-health admission requirements
remain blocking. This two-jet diagnostic does not qualify production capacity,
runtime, DDP, continuation, full-training completion or evaluation eligibility.

## Local verification

Verification covers actual same-operand GEMMs, cancellation/bias and ULP cases,
observer/replay cleanup, full-model original/capacity fixtures, forbidden backward
calls, fixed sixteen-case fresh-process execution against an authenticated copied
source with both standalone tools present, exclusive evidence publication,
read-only preview, fake scheduler/preflight/ambiguous-response safety and generated
worker Bash syntax. Hardware results remain pending. No remote checks/jobs,
environment changes, existing-campaign changes or test-data access are performed
while setting this up.

Local results in the existing Python 3.10 / Torch 2.10 CPU / Weaver 0.4.17 runtime:
**19 new tests passed** in 37.16 seconds, and **29 existing diagnostic/analyzer
tests passed** in 28.71 seconds. Each run emitted two upstream TorchScript
deprecation warnings. After the compact summary was extended, its CLI and
standalone frozen-source checks were rerun: **2 passed**, 22.63 seconds (these
overlap the 19, rather than adding new coverage counts). The separate full
sixteen-case CPU run also completed and retained its failing numerical comparisons.

```powershell
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q tests/test_part_ev_particle_field_forward_diagnostic.py --basetemp=.tmp/pf-forward-diagnostic-tests-v1
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q tests/test_part_ev_particle_field_precision_diagnostic.py tests/test_part_ev_particle_field_forward_analysis.py --basetemp=.tmp/pf-forward-existing-diagnostic-regression
```

Changes are confined to the standalone driver/launcher, their tests and related
documentation. Existing production/admission implementations and the earlier
diagnostic/support tools were not changed. No commit/push or remote execution was
performed; sync the new files to SPORC before queueing.
