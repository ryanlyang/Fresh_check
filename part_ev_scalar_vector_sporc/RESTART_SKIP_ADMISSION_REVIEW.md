# Approved SPORC scalar/vector native-skip restart verification

**Implementation and local testing explicitly approved by the user.** Fresh
SPORC version-3 campaigns use `scalar_vector_sporc_native_skip_restart_v1`.
This separate approval replaces the restart probe's zero-skip requirement;
the cross-precision gradient profile retains its approved version and bounds.
Existing failed campaigns remain failed. No jobs or remote checks were run here.

## Evidence and limits

Actual A100 benchmark **22224410**, in `scalar_vector_2a100_s101_ampv2`, reached
the restart probe and raised `ValueError: Settled DDP restart skipped` on both
ranks. The user-supplied `benchmark.json` extract records independent,
distributed-gradient, coordinated-failure and learning families. Both learning
records show exactly 16 attempts and 16 successful updates, no skips, and scaler
65,536 throughout. This establishes progress beyond the old AMP comparison
failure; it is not completed or independently reconstructed S3 admission.

The learning fixture is a fixed, learnable 20-jet population. The restart probe
switches to different 10-jet synthetic batches with lengths cycling through
7, 8 and 9. Successful learning on the first population does not establish that
the scaler is settled for the second. The original exception omits the trial,
attempt and scale at the failure, so the exact A100 failing position is unknown.

On the unchanged full model, a **single-process CPU FP16 emulation** reproduced
16 learning successes at 65,536 followed by a skip on the first uninterrupted
restart attempt, global attempt 17. Its finite CE was approximately 2.44079;
`jet_stats.weight` had nonfinite gradients. Native GradScaler backed off to
32,768 and reset its growth tracker. Weights and the complete Ranger state were
exactly unchanged. With the same weights, inputs and dropout RNG, both FP32
backward and FP16 backward at the resulting native scale had finite gradients
for all 277 parameters, without further optimizer updates in those checks.

This supports batch-dependent scaled-gradient overflow as an explanation.
The CPU experiment uses whole diagnostic batches in one process, whereas A100
execution splits them between two ranks. It does not establish the exact remote
failure, correct NCCL behavior, general training health or classification quality.
The original zero-skip gate still rejected this CPU trial as designed.

## Approved revision

Scope the revision to **fresh SPORC scalar/vector campaigns**, with versioned
source/science/evidence authority. Keep Tigris admission and particle-field
admission unchanged.

- Each of the four existing trials must complete **12 successful updates within
  at most 64 attempted updates**, retaining every attempted batch and skip. The
  bound reuses the existing disposable learning-probe ceiling; it is not a
  change to production exposure or a threshold fitted to classification results.
- All trials start from the same complete state after the 16-success learning
  probe. The first uninterrupted trial defines the reference attempt sequence;
  repeat, disk-restored and split-resumed trials must match its length and each
  attempt. No failed prefix is discarded and no favorable trial is selected.
- Save the split boundary after **three successful updates**, and retain the
  diagnostic validation after four successful updates. This preserves Lookahead
  synchronizations at successful positions 18 and 24, before and after the split.
- Verify identical rank-coordinated skip decisions, input hashes, RNG/private
  state, attempted/successful/skipped counters, LR clock, scaler state and
  Lookahead progression. On each skip, verify exact preservation of model
  weights and complete Ranger state, plus native scaler backoff. Retain typed
  finite/nonfinite gradient health and complete before/after comparison evidence.
- Keep exact immediate restoration and all existing recomputed model/moment/CE
  bounds. Both paths must independently satisfy health checks. Missing evidence,
  differing skip histories, changed optimizer state on a skip, inadequate success
  coverage or exceeding the attempt bound fails admission.
- Summary and initial queued dispatch must independently validate the versioned
  proof inventories and bookkeeping. Existing source, environment, ownership,
  memory, runtime, storage, transaction and full-completion gates remain blocking.

The initial scaler remains the native default; do not manually lower it, disable
AMP, change fixtures, clip gradients, change optimizer/LR or add production
updates. The production 1M-attempt/50-check recipe and the real-data skip-fraction
limit remain unchanged. All extra attempts here are bounded disposable
verification work, included in existing benchmark time and storage ceilings.

This explicitly replaces a property: "no skip during the diagnostic window"
becomes "native skips and successful updates are faithfully continued and fully
verified." It is not an equivalent test or a retroactive pass. No job submission
or extra full candidate/control training is authorized by this implementation.

## Local evaluation of the proposal

A separate disposable CPU experiment used the original post-learning CPU state,
native backoff and fixed attempt-indexed fixture sequence. Every attempt had
typed health, complete snapshots and counter validation. It compared all four
paths using existing state and CE bounds, verified exact weight/Ranger
preservation on skips, and restored a disk checkpoint after three successes.

| CPU trial | Attempts | Successful updates | Skips | Largest state tolerance ratio |
| --- | ---: | ---: | ---: | ---: |
| Uninterrupted reference | 13 | 12 | 1 | Reference |
| Repeat | 13 | 12 | 1 | 0 |
| Disk restored | 13 | 12 | 1 | 0 |
| Split resumed | 13 | 12 | 1 | 0 |

Every path skipped its first attempt, then completed 12 successful updates at
scale 32,768. Discrete histories matched exactly. This is a CPU experimental
comparison preceding implementation, **not admitted GPU evidence**.

Local artifacts are under `.tmp/sv_restart_transition_cpu_20261212/report.json`
and `.tmp/sv_skip_aware_restart_cpu_20261212/report.json`; the disposable scripts
are `.tmp/diagnose_sv_restart_transition_cpu.py` and
`.tmp/evaluate_sv_skip_aware_restart_cpu.py`. They were run with the existing
`.tmp/regression-py310/Scripts/python.exe -B` on source revision `b94458d`, using
Torch 2.10.0+cpu and two CPU compute threads. Those pre-approval experiments wrote
only ignored local artifacts and this review document. Production code and gates
were unchanged during that phase. The subsequent approved implementation is
described below; environments, frozen campaigns, datasets and queues remain
unmodified.

## Implementation and independent proof reconstruction

`restart_probe.py` retains every attempted update and audits health on every
attempt. The first uninterrupted path defines the entire reference; the other
paths cannot choose a different attempt sequence. Failure transcripts identify
the trial, attempted position and scaler values. Initial and split checkpoint
files remain authenticated alongside independently compared immediate restore
snapshots.

Complete model and Ranger banks are encoded in pickle-free uncompressed NPZ
packets, addressed by their typed content hash. Skips reuse the prior bank;
exact repeats can share packets across trials. At most `1 + 4*12 = 49` distinct
banks are needed, capped at 64 MiB each and 2 GiB in total, inside the unchanged
4-GiB benchmark ceiling. Per-rank transcripts retain complete private RNG,
scaler, module/trimmer modes, health and bookkeeping, capped at 64 MiB per rank.
Existing initial/middle checkpoint bounds and all other storage limits remain.

Summary and dispatch reopen those packets and reconstruct every model/Ranger
comparison, native scaler transition, skip-preservation check and attempted/
successful count. The unchanged native state/CE bounds apply to differing
banks. The same authenticated bank is an exact-equality witness, allowing the
checker to skip redundant floating error reductions while still comparing all
private/discrete state and validating health. Missing/corrupt/resealed wrong
evidence cannot be replaced by a green summary.

The version and full profile are included in launch science identity, prepared
authority and production authority. The live CLI routes version-1, version-2
and version-3 SPORC outputs to their own authenticated frozen workers. It does
not migrate or admit an old run. Tigris runtime/admission, particle-field code,
model arithmetic, defaults, training exposure and production continuation remain
unchanged. Fresh actual two-A100 qualification is still required; job 22224410
has no restart verdict beyond its original rejection.

## Local implementation verification, December 13, 2026

Using the existing Python 3.10 / Torch 2.10.0+cpu / Weaver 0.4.17 environment:

- The combined scalar/vector Tigris and SPORC regression collection passed
  **326 tests, with 2 skips**, in 1,063.58 seconds. The skips require an allocated
  GH200 and a working Gloo transport. The installed Windows CPU wheel advertises
  Gloo but cannot create its transport; actual A100/NCCL gates remain mandatory.
- A subsequent final packet-validation run passed **11 tests, with 1 Gloo skip**,
  in 238.99 seconds. It exercised actual full-model CPU FP16/native backoff and
  independent reconstruction, joint one-rank overflow semantics, resealed bad
  archives, metadata/cache identity, duplicate JSON keys, the distinct-bank cap,
  and a huge NPY shape rejected before array allocation.
- The final stop/deadline test passed **1 test** in 144.22 seconds. Its fixture
  first executed all four current restart paths, then a stopped trial rejected
  before another update, retaining the original scaler and Ranger counter.
  The huge-shape and stop tests were added after the combined collection began.
- Earlier focused continuation/source-closure and independent-reconstruction
  checks passed; the initial 29-test restart rejection suite also passed. The
  expanded new restart test module now contains 40 cases. Rejections include
  tiny parameter/moment changes on a skip, wrong scaler/growth/LR/input/RNG,
  incorrect successful-update counts or split positions, missing/changed raw
  state or checkpoint files, changed summaries, CPU-as-GPU claims and all-skips
  exhaustion at exactly 64 attempts with a retained failure context.
- In the full-model CPU FP16 example, every path recorded 13 attempts, one
  native skip and 12 successes, with zero state tolerance ratios. The complete
  numerical banks occupied approximately 495 MiB in 13 packets, plus about
  6.5 MiB of transcript metadata and the original checkpoint files, inside the
  unchanged benchmark ceiling. These are CPU observations, not A100 cost or
  numerical-trajectory measurements.
- A pre-edit baseline confirms unchanged architecture, complete ordered
  inventory, initializer, numerical constants, both recipes and resource,
  storage and production-continuation policies. Initial parameter SHA256 stays
  `adeb4a1f97e90cad7b46a7d01fe290fca8b14bb639005169d91a3f90412bf680`.
  Tigris scientific authority and all baseline model/runtime/restart source
  hashes match. Both read-only CLI previews pass, retain 120-hour allocation
  ceilings and create no output; only SPORC exposes the new restart profile.

The genuine two-process CPU test now injects an overflow on rank zero after the
saved boundary and checks that its healthy peer skips jointly, then independently
reconstructs both rank proofs. It is explicitly skipped on this wheel, not
reported as passed distributed evidence. Expected warnings concern pinned JIT
deprecations and CPU-only pin-memory notices. No failed local check remains.

Reproduce the full collection with:

```powershell
$restartRevisionTests = @(rg --files tests -g 'test_part_ev_scalar_vector*.py')
& .tmp/regression-py310/Scripts/python.exe -B -m pytest @restartRevisionTests -q -ra
```

Commit/push/pull the reviewed version-3 source before a later authorized queue
command, using a fresh output such as `scalar_vector_2a100_s101_restartv3`.
The initial pipeline still includes dependent dispatch and can submit exactly
one production chain only after the entire actual benchmark passes. No remote
preflight, benchmark, production, independent-test access or job change occurred
during this implementation.
