# Particle-field: Tigris stem-FP32 precision variant

Implements the [approved exception](STEM_PRECISION_EXCEPTION.md) in an independent
namespace. `embed1`, `embed2` and their intervening GELU use FP32. The other 75
linear maps, including the classifier, retain FP16; declared sensitive reductions
and FP32 evaluation are unchanged. The architecture and seed-101 parameter bytes
are unchanged: **2,458,763 parameters / 227 tensors**. Original Tigris/SPORC
profiles and existing campaigns are retained.

Local software verification is separate from actual GH200 admission. The first
actual benchmark rejected this variant's prospective forward qualification;
production remains blocked. Diagnostic success does not qualify gradients,
restart, full capacity or measured cost.
All original numerical constants and comparison rules remain unchanged. New
prospective numerical input seeds are 5039/8713; the original gradient cases
remain required. Detailed verification is recorded in
[implementation decisions](IMPLEMENTATION_DECISIONS.md).

**Current local numerical result:** prospective CPU FP16 emulation fails the
first n=3/input-seed-8713 jet at error/limit **1.02922893** against both FP32 and
FP64. Strict FP32-reference checks and all required gradient banks pass. This
failure is retained; no seed, scope or bound was retuned.

**Reported GH200 result (2026-12-15):** preparation 1431070 completed; benchmark
1431071 rejected n=3/input-seed-8713 against both FP32 and independent FP64;
summary 1431072 failed with `authorizes_training=false`. Only the math check
was committed before the forward-qualification exception. Later GPU gradient,
learning, restart, memory/runtime and production gates were not reached. The
reported AMP/FP32 per-jet error is **0.00774290** against limit **0.00764580**
(ratio **1.01269967**); AMP/FP64 also fails. CE comparisons pass. The failing
seed/length match CPU emulation, but recorded input hashes differ, so these are
not identical-input measurements. These facts are from user-pasted metadata.
The passing development diagnostic did not establish prospective admission.

Keep the fixed profile and failed campaign as evidence. Repeating the unchanged
benchmark or changing seeds/bounds to obtain admission is not a scientific fix.

The [saved-input GH200 replay](GH200_SAVED_INPUT_REPLAY.md) subsequently completed
as diagnostic **1431329**. The reported summary reproduces the archived stem
outputs exactly. Stem plus classifier FP32 has no recorded forward failures
(32 jets vs FP32, 16 vs independent FP64; worst FP32 ratio **0.87749545**),
while stem-only retains its one failure and classifier-only retains two.
All CE comparisons pass. These are user-pasted development results, not fresh
qualification or production admission. The proposed
[combined precision exception](STEM_CLASSIFIER_PRECISION_EXCEPTION_PROPOSAL.md)
adds both classifier maps and their intervening exact GELU to FP32. The user
approved its implementation/testing on 2026-12-15; it lives in a
[separate family](../part_ev_particle_field_stem_classifier/README.md), with
fresh prospective qualification and all admission gates required. The existing
stem-only profile remains blocked and is not migrated.

The original submission command is retained below as workflow documentation;
its output now contains the failed campaign and must not be overwritten or
blindly resubmitted:

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
TIGRIS_PY=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python
"$TIGRIS_PY" -B scripts/submit_part_ev_particle_field_stem.py \
  --mode pipeline --platform tigris --reviewed \
  --output checkpoints/part_ev_particle_field_stem/stem_fp32_s101_v1
```

This queues preparation, benchmark, summary and dependent dispatch together.
Only after independent admission succeeds may dispatch submit exactly one fresh
candidate production chain: train -> completion gate -> evaluation -> reporting.
No second manual dispatch is needed. Missing/failed admission blocks production.
Seed 101, Ranger/LR, batch 512, 1M attempted updates, 50 checks, CE-only and all
data/checkpoint/evaluation boundaries remain fixed. Independent test is sealed.

Read-only status uses the new family and output:

```bash
"$TIGRIS_PY" -B scripts/submit_part_ev_particle_field_stem.py \
  --mode status --output checkpoints/part_ev_particle_field_stem/stem_fp32_s101_v1
```

The default production request is the **full measured training walltime in one
allocation**, including the existing margin, within live/reviewed limits. The
reviewed 480-hour ceiling is a bound, not a shortened request or a clamp.
Infeasible full work blocks admission. Existing complete-state checkpointing
and reviewed recovery remain available; nothing is reset to obtain more
optimization exposure. No extra control training, environment change or old
campaign mutation is part of this exception.
