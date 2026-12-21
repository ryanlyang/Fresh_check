# A100 qualification findings and next steps

Evidence: user-supplied summaries from completed `mixed_amp_diagnostic` and
`reciprocal_amp_diagnostic` jobs on 2026-12-21, using
`diagnostics/transformer_sporc_precision_20261220_v1`. Both reports identified
`actual_rank_local_A100`. These were synthetic diagnostics on one GPU, not full
two-GPU benchmark admissions, production trainings or classification results.

## What the supplied results establish

| Observation | Mixed | Reciprocal |
| --- | --- | --- |
| Candidate FP32 versus FP64 gradients, all three fixed cases | All pass | All pass |
| Candidate unscaled FP16 versus both references | N=128/seed4291:17 failed units, worst ratio4.770675 of allowed error; N=3/7 pass | All pass |
| Candidate fixed scale256, unscaled gradients | All pass | All pass |
| Native control, unscaled FP16 | N=128:14 failed units; N=3/7 pass | N=128:21 failed units; N=3/7 pass |
| Native control, fixed scale256 | All pass | All pass |
| Logits in the printed gradient fixtures | All pass | All pass |
| Original candidate forward bank | Zero failed comparisons | 28 failed comparisons; supplied worst cases are refinement forces, reaching ratio1.846361 |

The two controls use their respective source-defined nonzero State diagnostic
clones, with different private initialization procedures. Their failure counts
are not a comparison of architectural stability. These probes do not use trained
checkpoints and say nothing about classification gains or a failed scientific idea.

Mixed's failure is sensitive to backward scaling and occurs in the native control
too. That supports correcting the qualification probe's dynamic range rather
than changing the Cayley heads or widening numerical tolerances. It does not
prove a unique low-level cause from the summaries alone. Reciprocal's gradient
comparisons already pass; backward scaling cannot fix its forward-force errors.
The printed gradient-fixture logits passing does not establish that every logit
or CE comparison in reciprocal's separate forward bank passed. The next diagnostic
records explicit force/logit/CE labels to resolve that distinction.

## Implemented mixed qualification correction

Only mixed's **SPORC** `AMP_GRADIENT_POLICY` changes prospectively to
`mixed_cayley_A100_scaled_probe_v2`, with fixed `fp16_probe_loss_scale=256`.
The same objective, inputs, cases, nonzero clones, FP32/FP64 references, named/head/
QKV/scalar units and limits remain. Multiply the disposable scalar objective
before backward and divide every FP32 master gradient by256 afterward. There is
no adaptive probe scaler, optimizer, retry or candidate selection among scales.
Every scaled gradient and the exact integer scale are retained in the original
48-MiB packet slot. Admission demands complete finite FP32 inventories, the
configured scale and exact equality of saved unscaled gradients to scaled/256;
it then independently reconstructs all original mathematical/numerical checks.

This is an explicit **qualification-policy correction**, not a claim the original
unscaled case passed. The port's science hash, prepared fixture policy and frozen
source bind the revised policy. Old campaigns stay immutable and failed. Native
verification/evidence accept an explicit scale argument, defaulting to1; original
Tigris policy/configuration and its behavior remain. Neither mixed's production
forward precision nor training GradScaler, Ranger/LR, initialization, architecture,
batch512, 1M attempts, 50 checks, evaluation or storage bounds change. Only a fresh
complete two-A100 benchmark can authorize production.

After committing/synchronizing the reviewed files, rebenchmark mixed with:

```bash
cd /home/ryreu/atlas/Fresh_check
bash sbatch/submit_part_ev_mixed_orthogonal_sporc.sh \
  --mode benchmark --reviewed \
  --output "$PWD/checkpoints/part_ev_mixed_orthogonal_sporc/mixed_s101_v2"
```

This requests the unchanged 150-minute benchmark and queues prepare/benchmark/
summary only. It does not dispatch production. Select a new output if this name
has already been used. Do not patch the old v1 snapshot or adopt its partial proofs.

## Shared evidence-pool binding correction

The independent verifier already computed FP32, FP64 and FP16 in one immutable
pool. Its `active_fp32` metadata was a copy of `active_amp` with `amp=false`.
Sending that copy to the native two-role validator was inconsistent: the raw
operator samples still contain three roles, so their strict inventory check
would reject the otherwise complete pool. The first failed benchmarks never
reached this admission path.

The controller now requires `active_amp.amp is True` and exact equality of the
FP32 metadata to that specific AMP pool with only `amp` changed. It then runs
the full native three-role validator once. That validator independently rebuilds
the scalar/finite-program FP64 gradients, compares FP32 against FP64, compares
FP16 against both, checks every active unit and raw operator sample, reconstructs
reported errors and validates the complete FP32/FP64/FP16 forward bank. No
comparison or gate is removed; an invalid duplicate invocation is replaced by
exact pool binding. Summary and dispatch each still perform their own complete
audit. Mutated cases/forward refs/units/flags in either projection reject admission.

## Reciprocal remains blocked

The worst supplied errors occur at N=3, in later macroblocks and steps. CPU half
emulation of the same source reproduces the phenomenon: for seed2409 the worst
force ratio was1.815200; for seed4291 it was1.483757. These CPU numbers are not
A100 qualification results. No architecture, scalar, normalization epsilon,
precision, tolerance or schedule was changed in production.

Local investigation split the observed force error exactly:

```text
AMP force - full-trajectory FP64 force
  = (AMP force - FP64 force at the AMP operands)
  + (FP64 force at the AMP operands - full-trajectory FP64 force).
```

The first term measures local arithmetic disagreement at the same operands;
the second includes state/anchor/bias differences already entering that step.
They can cancel; their norms are not independent causal percentages. In the
local N=3 examples, the second term dominated later-step errors. Disposable CPU
counterfactuals promoting only the four new learned contractions to FP32 still
failed the original full-trajectory gate. None of those counterfactuals were
installed as model code or promoted to a candidate policy.

The [force decomposition diagnostic](../scripts/diagnose_part_ev_reciprocal_force_precision.py)
authenticates the original reciprocal campaign and installed environment, imports
its unchanged frozen model, and records all sixteen original forward fixtures.
It retains original force/logit/CE comparisons, complete macro operands/parameters,
same-input FP32/FP64 force oracles, native AMP/FP64 replays, raw force components,
RMS minima and additive residual/inner products. Output is separate and bounded
at2GiB. It performs no optimizer steps, data loading, pipeline dispatch or gate
override. Same-input accuracy cannot substitute for the failed full-trajectory gate.

Queue one diagnostic after synchronizing the scripts. The helper is copied too,
so execution does not depend on a subsequently edited checkout. Use a fresh
directory; originals and the earlier diagnostic are preserved.

```bash
cd /home/ryreu/atlas/Fresh_check
D="$PWD/diagnostics/reciprocal_force_precision_20261221_v1"
if mkdir "$D"; then
  cp scripts/diagnose_part_ev_reciprocal_force_precision.py "$D/diagnose.py"
  cp scripts/diagnose_part_ev_transformer_sporc_precision.py "$D/diagnose_part_ev_transformer_sporc_precision.py"
  PY=/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python
  sbatch --parsable --job-name=reciprocal_force_diagnostic \
    --partition=tier3 --account=reu-aisocial --nodes=1 --ntasks=1 \
    --cpus-per-task=4 --mem=16G --gres=gpu:a100:1 --time=00:45:00 \
    --no-requeue --output="$D/%x_%j.out" --error="$D/%x_%j.err" \
    --wrap="PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 '$PY' -B '$D/diagnose.py' --campaign '$PWD/checkpoints/part_ev_reciprocal_refinement_sporc/reciprocal_s101_v1' --output '$D/result'"
fi
```

The resulting `report.json` and stdout show total/local/propagated errors and
original failures by kind. Collection completion never authorizes training.
If the unchanged numerical contract ultimately requires a different precision
scope, force schedule or normalization, that is a material departure to flag
and review explicitly before implementation. The scientific design is not
silently altered to turn this gate green.

## Actual verification and limits

**80 distinct local checks passed** across the final invocations: 46 existing
SPORC regression checks, 14 failure/diagnostic checks, 15 scaled-probe/pool checks
and 5 force-decomposition checks. The full real three-role mixed controller test
constructs FP16/FP32/FP64 gradient packets, all sixteen forward fixtures and exact
scale256 proof data on CPU half emulation, then runs the actual native mathematical
reconstruction through the shared-pool controller. This is stronger than a mocked
green summary; it still is not actual CUDA admission.

```text
pytest -q tests/test_part_ev_transformer_sporc.py -k 'not learning_and_rolling'
46 passed, 1 deselected (222.26 s)

pytest -q tests/test_part_ev_mixed_sporc_probe_scale.py tests/test_part_ev_reciprocal_force_precision.py
20 passed (42.77 s)

Four frozen-dependency closure tests repeated after the source manifest update:
4 passed (30.01 s)
```

The 14 prior failure checks also passed in the combined 28-check invocation
(70.91 s), before the additional full three-role controller test was added.
The long seven-trajectory continuation test was not rerun; no engine, optimizer,
streaming, checkpoint or continuation behavior changed. All four read-only plan
commands ran and retained 360/180/150/135-minute benchmark requests. Changed Python
parsed, the documented Bash blocks passed syntax checks, and `git diff --check`
passed.

No job was submitted/cancelled, no RC environment changed, and no independent test
data opened. Full two-A100 mixed admission, actual A100 reciprocal decomposition,
runtime/memory qualification and classification improvement remain unproved.
Existing campaigns and unrelated cleanup work were preserved.
