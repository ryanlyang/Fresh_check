# Particle-field: Tigris stem-FP32 precision variant

Implements the [approved exception](STEM_PRECISION_EXCEPTION.md) in an independent
namespace. `embed1`, `embed2` and their intervening GELU use FP32. The other 75
linear maps, including the classifier, retain FP16; declared sensitive reductions
and FP32 evaluation are unchanged. The architecture and seed-101 parameter bytes
are unchanged: **2,458,763 parameters / 227 tensors**. Original Tigris/SPORC
profiles and existing campaigns are retained.

Local software verification is separate from actual GH200 admission. This
variant needs fresh preparation and its own complete benchmark; diagnostic
success does not qualify gradients, restart, full capacity or measured cost.
All original numerical constants and comparison rules remain unchanged. New
prospective numerical input seeds are 5039/8713; the original gradient cases
remain required. Detailed verification is recorded in
[implementation decisions](IMPLEMENTATION_DECISIONS.md).

**Current local numerical result:** prospective CPU FP16 emulation fails the
first n=3/input-seed-8713 jet at error/limit **1.02922893** against both FP32 and
FP64. Strict FP32-reference checks and all required gradient banks pass. This
failure is retained; no seed, scope or bound was retuned. Actual GH200
qualification is unknown and remains mandatory. A matching GH200 failure must
stop the pipeline before production.

After committing/pushing the complete source and pulling it on Tigris:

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
