# Inference audit scope correction

Recorded 2026-12-16. User-pasted metadata reports benchmark **1431347** failed
with `ValueError: Exactly one actual GEMM per scalar map required`; summary
**1431348** rejected its incomplete benchmark with `authorizes_training=false`.
The reported check inventory includes forward qualification, both active-gradient
probes, learning, overflow, restart, stream replay and the software probes. Only
the control timing arm was published. These partial records do not establish
authenticated complete admission. No production is authorized by this attempt.

## Reproduction and cause

The inference collector opened one precision audit around **20**, **100** or
**3** measured model forwards, respectively. The precision validator correctly
requires exactly one named GEMM per scalar map in a single-forward record.
The caller therefore accumulated multiple valid uses of every map into a record
that could not meet that requirement. The native control has no candidate named
GEMM-count check; the candidate does, explaining why this code path can complete
the control arm and then reject the candidate.

Two actual CPU synthetic forwards through the full 77-map candidate reproduce
the exact exception: every map has count two. This is a deterministic caller
defect matching the reported failure. The remote traceback/raw benchmark was
not independently reopened; the failed campaign remains unchanged.

## Correction and preserved checks

Each measured inference forward now has its own complete precision audit.
Every individual record retains the strict **one actual GEMM per scalar map**
rule, all named operands/output dtypes, exact GELUs, sensitive operations and
shape/memory checks. No duplicate count is accepted and no later forward is
left unaudited. The model math and FP32 inference policy are unchanged.

The result retains its first precision record and adds an ordered
`precision_trials` collection, under
`particle_field_inference_precision_per_forward_v1`. Independent admission
requires the exact collection length (20/100/3), contiguous integer step indices,
every complete passing precision record, and equality of the representative
record with the first trial. Old aggregate-only records, missing or extra
trials, wrong indices, a corrupt later trial or a forged green representative
are rejected. Both timing arms use the same corrected collector.

Batch/particle requests (256/128, 1/128, 512/128), warmups (10/10/1), measured
repetitions (20/100/3), synchronization, finite-output checking and the timing
interval remain fixed. Audit setup/teardown for every measured forward remains
inside that interval, so timing must be measured afresh; old failed-campaign
timing is not reused. Existing storage/memory ceilings still apply to the full
proof collection.

Model dimensions, four-map FP32 scope, remaining 73 FP16 maps, numerical bounds,
fixed qualification seeds, initializer, data/preprocessing, Ranger/LR, global
batch 512, 1M attempted updates, 50 checks, CE-only objective, recovery,
full-walltime planning and evaluation rules are unchanged. No scientific
precision exception or extra full control is introduced by this observer fix.

## Local verification and limits

Actual full candidate and control computations run on deliberately reduced CPU
synthetic inputs while retaining all original warmup/measured call counts.
The tests check all 144 forward calls per arm, unchanged parameter/buffer bytes
and RNG, no parameter gradients, complete per-forward records and strict
rejection of malformed collections and individual duplicate GEMMs. Such reduced
CPU timings are not full-capacity/GH200 or production evidence. The template
guard permits only the explicit collector/evidence-call transformation; all
other selected inherited functions still require equality.

The initial focused reproduction/collector/guard suite passed **44 tests** in
**54.91 seconds**, with six upstream Torch/Weaver warnings. Further related
regression passed **144 tests** in **242.93 seconds**, also with six upstream
warnings. It covers this inference proof and rejection logic, fixed precision/
value/gradient/raw-packet checks, checkpoint/engine behavior, launcher tests and
template guards. Counts overlap and are not added. Detailed verification is
recorded in IMPLEMENTATION_DECISIONS.md. Actual corrected
GH200 collection, full benchmark reconstruction and cost admission remain
pending. No remote check, job submission/cancellation, environment change,
existing campaign mutation or independent-test access was performed here.

## Fresh pipeline after committing and pushing

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
TIGRIS_PY=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python
"$TIGRIS_PY" -B scripts/submit_part_ev_particle_field_stem_classifier.py \
  --mode pipeline --platform tigris --reviewed \
  --output checkpoints/part_ev_particle_field_stem_classifier/stem_classifier_fp32_s101_inferenceaudit1
```

Use this fresh output rather than overwriting or repairing the failed snapshot.
The initial pipeline still queues prepare -> benchmark -> summary -> dependent
dispatch. Only complete authenticated admission may submit exactly one fresh
candidate production chain, with full measured single-allocation walltime
within existing limits, complete-state recovery, then the completion gate,
evaluation and reporting. Missing/failed admission remains blocking.
