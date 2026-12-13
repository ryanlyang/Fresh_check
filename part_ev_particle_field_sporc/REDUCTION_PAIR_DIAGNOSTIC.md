# Paired A100 FP16-reduction diagnostic

The user authorized one paired check following forward diagnostic **22226176**.
This is a standalone forward-only diagnostic using the failed particle-field
campaign's original frozen source. It does not modify any existing campaign,
production setting, admission rule, model architecture, recipe or environment.
Both settings run inside **one allocation**; no production chain is submitted.

## Question and scope

The actual A100/Torch **2.5.1+cu118** report had FP16 reduced-precision reductions
enabled. Native AMP exceeded the original forward bound in 5/16 cases and the
rounded-operand FP64-accumulation replay in 6/16. Thus changing native accumulation
alone is not known to solve the full-network comparison. The worst local ULP
witness crossed zero: native `-0.0001220703125`, rounded reference
`0.00022220611572265625`, absolute difference `0.00034427642822265625`.
The FP64 dot product exactly matched the separately recomputed CPU sum. These
observations motivate isolating the backend setting; they do not establish a
confirmed PyTorch defect or permission to relax the whole-model bound.

PyTorch 2.5.1 documents that FP16 GEMMs may use some reduced-precision intermediate
reductions, controlled by
`torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction`.
See the [version-pinned numerical-accuracy guidance](https://github.com/pytorch/pytorch/blob/v2.5.1/docs/source/notes/numerical_accuracy.rst)
and [CUDA semantics](https://github.com/pytorch/pytorch/blob/v2.5.1/docs/source/notes/cuda.rst).
The probe deliberately compares **True and False**, records the actual getter
at each relevant call, and restores the prior setting on success or exception.
Other FP16 accumulation/determinism options are recorded without alteration.
TF32 and cuDNN benchmarking retain their established disabled probe settings.

Turning this setting off in the diagnostic does **not** promote scalar linear
inputs, weights or outputs to FP32. The actual GEMM operands/output remain FP16;
the master parameters stay FP32. No production adoption is made here. Any later
backend-policy change requires explicit review/versioning and fresh numerical,
gradient, learning, restart, memory and runtime qualification under the contract.

## Paired computation

- Full original seed-101, 12-block / 2,458,763-parameter / 227-tensor model;
  all **77** eligible scalar linear maps are required. No checkpoint is loaded.
- Same fixed sixteen synthetic cases as the forward diagnostic: lengths
  **1,2,3,7,17,65,97,128**, input seeds **618 and 1770**. Both whole-model arms use
  identical inputs, parameters and buffers. Whole-arm order alternates by case
  index: enabled-first on even indices, disabled-first on odd indices.
- **Matching-operand kernel pairs:** for each actual native linear GEMM, capture
  the actual FP16 matrices and bias. Authenticate them against the supplied
  module input and FP16-rounded master weights/bias. Replay the identical ATen
  operation/operands with the opposite setting and again with the native setting.
  Native outputs are returned unchanged to the model. Record the observed flags,
  operand hashes and same-setting repeat agreement.
- Calibrate both outputs against the same rounded-operand FP64 reference. Retain
  ULP/absolute-error statistics and shared worst-ULP/worst-absolute dot-product
  witnesses, with both outputs, complete input row/weight column/bias, CPU
  `math.fsum`, FP64 discrepancy and absolute-product sum. A large near-zero ULP
  count is not automatically a defect; no ULP cutoff is introduced.
- **Whole-model pairs:** compare enabled/disabled native logits with original
  FP32 execution and the existing rounded-linear replay, including unobserved
  native repeats. Keep the independent explicit FP64 oracle on the two original
  tiny cases only. Record per-layer differences for each arm. Whole-arm hidden
  states can diverge; isolated kernel effects must be read from the matching-
  operand pairs **within each trajectory**, not by comparing different-trajectory
  layer outputs as if their inputs matched.
- The previously considered per-jet logit norm measure is included as an explicitly
  **non-admitting candidate diagnostic** with the same constants. No criterion is
  selected simply because it makes one arm pass. Original elementwise witnesses
  remain present and no forward threshold changes.

Mode is eval, trim/checkpointing disabled, grad-enabled forward graphs matching
the original numerical probe, **zero backward calls and zero optimizer updates**.
Parameters/buffers and absent parameter gradients are checked after each arm and
case. The original reduction setting is checked after each case and restored in
the outer exception guard. All source/configuration files remain untouched.

## Queue on sporcsubmit

After syncing the new scripts into the `Fresh_check` checkout:

```bash
cd /home/ryreu/atlas/Fresh_check

/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B \
  scripts/submit_part_ev_particle_field_reduction_pair.py \
  --campaign checkpoints/part_ev_particle_field_sporc/particle_field_2a100_s101_retry1 \
  --output diagnostics/particle_field_reduction_pair_22224707_v1 \
  --submit
```

Omit `--submit` for a read-only preview. The launcher uses the original campaign's
interpreter/account, authenticates its complete source manifest and pins that
manifest at submission. It freezes the paired driver, both existing helper
scripts and worker, then checks their hashes on the worker. It checks the actual
request with `sbatch --test-only` before the single real submission:
**one A100, four CPUs, 32 GiB, 30 minutes, tier3**, job name `evpf_reduce_pair`.
There are no dependencies, arrays, production actions, cancellations or automatic
retries. Existing output directories and ambiguous scheduler replies cannot
silently create duplicate jobs. No diagnostic is written inside the old campaign.

The launcher prints the job ID and log paths. `report.json` contains both arms,
matching-operand pairs, whole-model comparisons and metadata. Exclusive atomic
files in `cases/nN_sSEED.json` preserve completed case evidence if a later case
is interrupted. Never resume or overwrite this directory in place.

**Completed/exit zero means collection finished**, including failed numerical
comparisons. Every report has `authorizes_training=false`. Repeat instability,
missing kernels, bad source/state identity or collection errors remain visible.
This two-jet probe does not qualify production capacity, throughput, DDP,
continuation, full training or evaluation eligibility. A100 numerical evidence
is pending until this job runs; CPU execution is labelled logic/emulation only.

## Local verification

Tests cover actual paired flags, nested/exception restoration, an explicitly
labelled fake kernel with a flag-dependent effect, actual full-model CPU cases
including length 128, unchanged native outputs, no backward calls, preserved
original forward failures, counterbalanced arms, non-admitting norm statistics,
exclusive evidence, authenticated fresh-process execution of all sixteen cases,
worker syntax and fake scheduler preview/preflight/ambiguous-response behavior.
No environments, existing campaigns or independent-test data are modified or
opened, and no actual jobs are submitted while setting this up.

Local verification in the existing Python 3.10 / Torch 2.10 CPU / Weaver 0.4.17
environment: **60 passed**, 82.56 seconds, with two upstream TorchScript
deprecation warnings. This combines 18 paired-diagnostic tests with 42 existing
forward/precision-diagnostic tests in the same process, exercising global flag
restoration between tools. The fresh-process paired test executed the complete
sixteen-case population, both settings and all three frozen Python files. A100
behavior on the actual Torch 2.5.1+cu118 installation remains unmeasured by this
local run; no environment upgrade or migration is performed.

```powershell
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q tests/test_part_ev_particle_field_reduction_pair.py tests/test_part_ev_particle_field_forward_diagnostic.py tests/test_part_ev_particle_field_precision_diagnostic.py --basetemp=.tmp/pf-pair-full-diagnostic-regression
```

The earlier helper/launcher tools and production/admission implementations were
not changed. Unrelated scalar/vector and relational-template work was preserved.
Sync the new standalone files to SPORC before using the submission command.

## Reported A100 outcome: 22226702

The user-provided summary reports actual A100-PCIE-40GB / Torch 2.5.1+cu118
execution, all sixteen cases complete without collection errors, entry setting
True restored, and `authorizes_training=false`. The enabled/disabled **reported
summaries match in every case**: both exceed the original forward bound in 5/16
cases, maximum ratio 1.6809080. Both have maximum candidate per-jet norm ratio
0.8343895. Native same-setting whole-model and kernel repeats are exact.
Matching-operand maximum ULP and absolute-error statistics also match between
settings. The pasted summary does not establish cross-setting equality of every
tensor element; no such stronger claim is needed for the conclusion.

There is no demonstrated numerical improvement from disabling this setting on
the tested workload. Keep the production setting unchanged. The switch is not a
supported remedy for the observed forward failure, and the original gate remains
blocking. See the separate [unapproved forward-policy proposal](../part_ev_particle_field/AMP_FORWARD_POLICY_REVIEW.md)
for the next review decision. These reported summaries are development evidence,
not an independently authenticated production-admission audit or performance result.
