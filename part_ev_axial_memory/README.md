# Axial GPU-memory versus recomputation diagnostic

## Scoped v2 OOM correction, December 26

Job **22263275**, frozen as `axial_recompute_memory_a100_20261225_v1`,
completed the first `tile_all` and `half` timing passes. `last_two` was correctly
excluded at 38.42 GiB reserved (97.2% of the actual 39.52-GiB device), above the
unchanged 90% gate. `eager` genuinely ran out of memory on both A100s during
forward warmup. The shared distributed `all_call` converted its typed CUDA OOM
into `RuntimeError` text before the diagnostic's OOM handler could see it.
Without typed raw evidence/allocator counters the verifier stopped correctly.
Reverse-order repetitions and the selected numerical/restart proofs never ran.
That v1 run remains failed; its partial timings do not qualify a winner.

Version 2 adds a **diagnostic-local action guard** around the isolated runtime's
original `all_call`. On a typed `torch.cuda.OutOfMemoryError`, it records local
rank/device, unchanged source/job/phase identity, allocator peaks, retries and a
positive allocator OOM counter, then exits that rank with code 42 before error
conversion or another collective. `torchrun` retires its peers and the parent
waits before launching another schedule. Direct OOMs outside `all_call` use the
same recorder. The shared distributed/training source is not patched.

CPU review requires this versioned typed provenance and valid raw counters;
generic OOM text, host `MemoryError`, invalid/missing counters, failed writes,
unrelated peer errors and timeouts without actual OOM evidence remain failures.
An OOM during selected math/qualification/continuation is fatal; it does not
select a fallback. Successful calls retain the original action and single
gather, with no extra collective, RNG draw, optimizer step or objective.

Use a **fresh v2 directory** in the commands below. All four schedules, shapes,
order/repetitions, health/numerical/restart rules, memory threshold, source/raw
storage caps and 120-minute two-A100 request remain unchanged. The extra small
OOM JSON records remain inside the same metadata/raw budget. This change neither
adopts an execution for production nor authorizes production or extra controls.

Authorized on December 25, 2026 after review of diagnostic **22258542**. That
review passed all checks: tile-only execution took about 1.873 s/attempt with
original health checks, using 10.583 GiB allocated / 13.342 GiB reserved at full
capacity. The original nested rate was 2.244 s/attempt. These are supplied prior
measurements, not results of this new diagnostic. Full capacity still governed
an illustrative budget near 30 days after the first optimization.

This is the first recommended follow-up: spend **volatile GPU activation RAM**
to avoid recomputation. No normalization/layout fusion is implemented yet.
The model remains eight four-family width-64 stages, query tiles of 32, all
ordinary/contextual EV routes, original FP32 reductions and FP16 learned GEMMs,
595 parameter tensors / 2,539,618 parameters and both native class blocks.
Every health check stays at its original implementation and cadence. Seed 101,
CE, Ranger/LR and the production million attempts / 50 validations are unchanged.
All fixture updates here are disposable and never enter production.

## Fixed execution comparison

All outer whole-stage checkpoints are off. Compare these fixed tile schedules:

| Mode | Stages with tile checkpointing |
| --- | --- |
| `tile_all` | 0–7; the prior leading execution with original health checks |
| `half` | 0, 2, 4, 6 |
| `last_two` | 6, 7 |
| `eager` | None |

The unchanged nested program is the numerical reference. Initial parameters,
objects/names/order and RNG are preserved. Only checkpoint placement changes;
dropout sizes/order, gradients, masks, BN populations and all math remain.
No full normalized dense pair-stem cache, detach, constituent cut, new precision
or weakened tolerance is introduced. This is an explicit **diagnostic exception**
to the frozen checkpoint schedule, not production adoption.

Each timing phase gets fresh isolated two-rank CUDA processes in the same
allocation. A full forward/backward/Ranger warmup exercises transient memory
before timing. Ten settling attempts then forty timed complete attempts use
windows [20,20], at N=128 and N=64, global512/local256. All four schedules run in
forward then reverse order. Transfers, original safety checks and optimizer
work are included; memory-gate collectives are outside the measured windows.
There is no ROOT loading in these synthetic timings.

Allocated/reserved peaks must remain below the original 90% capacity gate,
with no OOMs or excessive skips. An actual CUDA OOM or over-capacity execution
excludes that schedule from further work; its raw error/peak evidence remains.
The subprocess exits and torchrun/parent terminates its peers before any other
schedule uses the GPUs. An unexplained failure, timeout without OOM evidence,
changed source, incomplete timing or numerical failure is not relabelled OOM.
There is no smaller batch, shorter sequence or silent retry. Child lifetimes
are bounded and stop only their own process group, never unrelated Slurm jobs.

## Small persistent footprint

More activation RAM does **not** create more production checkpoints. Existing
campaigns, checkpoints and datasets are neither copied nor deleted. Preparation
copies only dependency-complete source and four original metadata files from
`axial_s101_mass_v1` (benchmark 22252922). New raw evidence is capped at **1 GiB**,
including an 8-MiB metadata reserve; source and original metadata each have a
32-MiB ceiling, child logs 16 MiB, and free-space reserve 2 GiB. Thus the bounded
new diagnostic footprint is about 1.1 GiB at most, not another multi-GiB trace
bank. Live checks refuse insufficient space and delete nothing to make room.

No new Chrome traces are saved. Only the leading memory/health-eligible
execution receives the large proof bank. It is selected by the smallest
worst N128 unprofiled timing window across ranks/repetitions; fixed mode order
breaks exact ties. This selects a **diagnostic qualification target**, not a
production winner or architecture hyperparameter. If its numerical/restart
checks fail, no alternate is automatically substituted.

The selected bank retains all four original N/seed cases in FP32 and actual
CUDA FP16 on both ranks, including raw logits/CE, every named and packed-unit
gradient, input gradients, BN buffers and RNG, compared to the nested reference.
Independent FP64 equations/595 derivatives and all eight states are retained.
The original backward/dtype checks remain; recomputation must be observed for
checkpointed schedules and absent in eager, while actual backward work and
all parameter gradients are still mandatory in both cases. Absence of eager
recomputation is not treated as missing backward evidence.

One selected-execution continuation proof retains six complete native payloads:
populated split/reference states, two immediate disk restores and two restored
tails. These are **new disposable proof states**, not copies of existing
production checkpoints. Both ranks' Ranger/RAdam/Lookahead/scaler/RNG/private
generators/modes/consumed-next stream witnesses are checked; immediate restore
is exact, later numerical trajectories use the unchanged bounds. A coordinated
scaled-gradient overflow verifies a genuine skipped update. The stream is
synthetic and does not replace full ROOT replay/transactional-validation gates.

The report distinguishes expected memory exclusions, all measured schedules
and the one fully checked target. Every result has `authorizes_training=false`.
Independent CPU review reconstructs raw comparisons, coverage, timing-based
selection, errors and native restart payloads rather than trusting green flags.
No job, dispatch, production training or final evaluation is created by review.
Any eventual adoption requires a new execution descriptor and fresh complete
admission benchmark with unchanged numerical, restart and runtime requirements.

## Commands on sporcsubmit

After synchronizing committed files:

```bash
cd /home/ryreu/atlas/Fresh_check
AXIAL_BASE="$PWD/checkpoints/part_ev_measurement_axial_sporc/axial_s101_mass_v1"
AXIAL_MEM="$PWD/diagnostics/axial_recompute_memory_a100_20261226_v2"

bash sbatch/submit_part_ev_axial_memory.sh --mode plan --base-run "$AXIAL_BASE" --output "$AXIAL_MEM"
bash sbatch/submit_part_ev_axial_memory.sh --mode prepare --reviewed --base-run "$AXIAL_BASE" --output "$AXIAL_MEM"
bash sbatch/submit_part_ev_axial_memory.sh --mode submit --reviewed --output "$AXIAL_MEM"

bash sbatch/submit_part_ev_axial_memory.sh --mode status --output "$AXIAL_MEM"
CUDA_VISIBLE_DEVICES="" bash sbatch/submit_part_ev_axial_memory.sh --mode review --output "$AXIAL_MEM"
```

The request is one **120-minute, same-node two-A100** diagnostic, with eight CPUs,
128 GiB host RAM, two Torch threads and the original 900-second shutdown reserve.
Preparation queues nothing. Repeated acknowledged submission returns the same
job. An ambiguous acknowledgement requires exact owned-job reconciliation:
`--mode reconcile --reviewed --output "$AXIAL_MEM" --job ACTUAL_JOB_ID`.
Duplicate/partial workers cannot overwrite the phase directories or raw files.
The source snapshot is additive; no old frozen code is edited.

No job was submitted during implementation. Actual A100 eager/partial-checkpoint
memory, throughput, OOM isolation and launch behavior remain remote-only checks.
No expected numerical speedup or classification gain is invented.

## Original v1 verification and storage evidence

**47 distinct local tests passed** under Python 3.14.3 / Torch 2.12.1+cpu.
The full initial suite passed 41 tests in 168.47 seconds. After adding workflow,
metadata-cap and peer-abort checks, the affected source/evidence suite passed
33 tests in 43.29 seconds; the 14 numerical/continuation tests had already passed.
Repeated subsets are not counted as additional tests. Python 3.10 syntax and
both Bash wrappers' LF/syntax checks passed. Actual Python 3.10/CUDA execution
was not available locally; no environment was installed or modified.

Coverage includes exact parameters/initializer/RNG and fixed stage masks for all
four schedules; actual dropout and all 595 gradients against nested checkpointing;
all eight independent FP64 states/605 comparisons; native Ranger/scaler/private
stream disk restoration; wrong-mask/request rejection; genuine two-process Gloo
eager continuation and gradient parity; bounded log capture and timeout retirement;
exact timing/phase/rank/shape/batch coverage; reproducible selection and expected
memory exclusions; incomplete/forged/unknown submissions; once-only phase starts;
committed additive source closure and cold worker/coordinator imports; and refusal
to exceed raw/metadata/free-space budgets or delete existing files.

The old precision observer initially rejected eager because it equated backward
with QK recomputation. The separate new observer retains the same forward dtype
inventory and actual backward requirement, then checks that recomputation is
present exactly for schedules that use it. It does not patch or relax the old
candidate's observer. A coordinator test initially hit the intended frozen-source
guard; its synthetic path was corrected. Neither issue justified a numerical
tolerance change. Existing Torch JIT deprecation warnings appeared on Python 3.14.

A separate CPU storage exercise serialized eight real FP32 parity packets
(four cases, two rank-specific RNG seeds) in memory. Their total was
**166,801,488 bytes**, largest packet **20,893,130 bytes**. A same-shaped AMP bank
plus allowances of 300 MiB for the six restart witnesses and 64 MiB for math gives
a planning estimate of **715,284,640 bytes (about 682 MiB)**. This is not a measured
A100 footprint: actual serialization is checked against the hard 1-GiB cap.
The CPU continuation tests independently retained six native states per tested
schedule below the 300-MiB allowance, with exact immediate restores and bounded
later trajectories. No new Chrome trace or production-checkpoint copy is saved.

Raw replay needs the retained evidence, so the setup does not automatically
delete successful proof states after reporting. Actual A100 memory headroom,
AMP comparisons, NCCL peer retirement after OOM, native long-loader recovery,
live account/QoS/storage and full-run feasibility remain unmeasured here. The
original candidate's data, recipe, numerical limits and campaigns are unchanged.

## Actual v2 verification

**79 distinct tests passed** locally on Python 3.14.3 / Torch 2.12.1+cpu. The
complete five-file suite passed 78 tests in 190.38 seconds, with two warnings;
one added actual axial/Ranger success-path comparison passed in 11.96 seconds.
It compared the guarded and original step exactly, including loss/step results,
all gradients/model buffers, optimizer/scaler and rank RNG state.

```text
.venv\Scripts\python.exe -B -m pytest tests/test_part_ev_axial_memory_oom.py tests/test_part_ev_axial_memory_evidence.py tests/test_part_ev_axial_memory_protocol.py tests/test_part_ev_axial_memory_model.py tests/test_part_ev_axial_memory_continuation.py -q --disable-warnings
```

The added regression coverage reproduces native exception-type erasure; proves
the handler intercepts before conversion and persists counters before exit;
rejects text-only OOM claims, host/ordinary failures, missing/invalid counters,
device mismatches, failed writes and returning handlers; exercises one-rank and
two-rank typed failure/peer retirement with actual CPU Gloo processes; and checks
that another fresh child runs afterward. Counter/exception fixtures in those
failure tests are synthetic, not measurements of GPU memory.

Coordinator tests reproduce the observed two exclusions (`last_two` over the
memory gate and `eager` with typed OOM), then require both surviving reverse-order
passes and selected-only proofs. OOMs in selected math, numerical qualification
or continuation remain fatal with no fallback. Existing numerical/gradient,
complete Ranger/RNG/private-stream restore, cold additive archive/source closure,
submission safety, bounded storage and Linux wrapper checks also pass. All 15
allowlisted Python source files parse under the Python 3.10 grammar.

An initial local standalone `torchrun` failure test could not rendezvous because
this Windows CPU PyTorch build lacks its requested libuv TCP store. The actual
two-rank tests use supported FileStore/Gloo instead; no installed environment or
RC launcher was changed. Actual A100 allocator counter capture, standalone
`torchrun`/NCCL peer retirement, timing/memory eligibility, AMP and selected proof
results still require the fresh remote v2 run. No jobs were submitted locally,
no previous snapshot/campaign/test events were changed or opened, and no
production admission or speedup is claimed.
