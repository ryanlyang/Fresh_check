# Particle-field: Tigris stem-and-classifier FP32 variant

Implements the [approved exception](PRECISION_EXCEPTION.md) in an independent
namespace. Exactly embed1/embed2/classifier1/classifier2 and their two intervening
exact GELUs use FP32. The other 73 learned scalar maps retain FP16. Final
training logits are raw FP32; original sensitive reductions and FP32 evaluation
are preserved. Architecture and seed-101 parameter bytes remain unchanged:
2,458,763 parameters / 227 tensors. Original Tigris/SPORC and stem-only profiles
and frozen campaigns remain intact.

The [prospective population](PROSPECTIVE_NUMERICAL_POPULATION.md) fixes new input
seeds 12409/19081 before computation. All numerical bounds, gradient/learning,
restart, transaction, source-closure and measured admission gates remain.
Local software verification passed: the main new-family suite has **275 passing
tests / one GH200-only skip**, with a final **77-test** identity/profile/source
pass. These overlap and are not added. The original/stem/SPORC regression has
**94 passing tests / one GH200-only skip**. Results and limits are recorded in
[implementation decisions](IMPLEMENTATION_DECISIONS.md).

The fresh CPU FP16-emulation population passes all 32 jets, including required
independent FP64/CE comparisons; worst AMP/FP32 error/limit is **0.67393658**.
Both complete original cotangent/CE derivative cases pass all 227 parameter
banks. These are CPU results only. The software is benchmark queue-ready;
actual GH200 qualification, numerical-health, memory/restart and measured-runtime
admission are pending. The passing development replay is not admission.

**Reported 2026-12-16:** benchmark **1431347** recorded the forward/gradient and
other correctness probes, then failed with `Exactly one actual GEMM per scalar
map required`; summary **1431348** rejected the incomplete benchmark. A
[reproduced inference-audit scope defect](INFERENCE_AUDIT_CORRECTION.md) is now
corrected: every measured inference forward has its own strict audit and
admission requires the complete ordered collection. The numerical rule remains
one GEMM per scalar map **per forward**. No precision, seed or tolerance was
changed. Actual corrected GH200 admission is still pending.
The related local regression passed **144 tests**, including complete inference
trial rejection and frozen-source/launcher/checkpoint checks. See the linked
correction record for scope and evidence; no jobs were submitted by this repair.

After local software verification, commit/push and pull the complete source.
Queue only when explicitly requested, on Tigris with its existing environment:

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
TIGRIS_PY=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python
"$TIGRIS_PY" -B scripts/submit_part_ev_particle_field_stem_classifier.py \
  --mode pipeline --platform tigris --reviewed \
  --output checkpoints/part_ev_particle_field_stem_classifier/stem_classifier_fp32_s101_inferenceaudit1
```

This initially queues prepare, benchmark, summary and dependent dispatch.
Use a fresh output: `stem_classifier_fp32_s101_v1` contains the failed frozen
campaign and must remain intact. Its partial timing/proof is not reused.
Summary/dispatch independently authenticate and reconstruct actual admission;
only then may exactly one fresh-seed candidate production chain be submitted.
No second manual dispatch command is required. Training starts fresh seed 101,
not from benchmark weights. Failed/missing admission blocks production.

Default production uses the **full measured recommended training walltime in
one allocation**, including the unchanged margin and checkpoint/validation work,
within live/reviewed limits. The 480-hour ceiling is not a shortened request or a
clamp. Infeasibility rejects admission; there is no automatic segmented fallback.
Complete-state checkpointing, warning/stop handling and reviewed recovery retain
attempted position, Ranger/Lookahead, scaler, buffers, global/private RNG,
trimmer and stream bookkeeping. No additional optimization exposure is granted.

After training, the completion gate authenticates 1M attempted updates, all 50
committed checks, continuation bookkeeping and the selected checkpoint before
evaluation. Final reporting requires complete prediction/evaluation population
and checkpoint identity. Routine final evaluation is the full 5M validation
population, overlaps selection, and is not independent test evaluation.

Status/recovery commands route to their own frozen source. No existing campaign
is migrated or modified. This precision variant must be disclosed; no matched
architectural gain, classification improvement or runtime estimate is asserted
before the required evidence exists. No extra full control or independent-test
access is authorized.
