# Implementation decisions and verification boundaries

This implements `coupled_scalar_vector_observer_v1` from the scalar/four-vector plan as an independent replacement, with 2,472,074 parameters in 277 tensors. Existing models and campaign packages remain unchanged.

Engineering adaptations preserve the specified mathematics and recipe:

- Scalar/vector component maps use actual FP32 contractions; eligible ordinary linear maps use FP16 on CUDA. Module/functional GEMMs, backward and checkpoint recomputation are observed separately. Conditioning alone uses FP64. Mathematical reference mode preserves FP64.
- The native SequenceTrimmer is called once on the aligned 19 ordinary inputs, vectors and mask. Its counter, enabled flag and module modes are included in complete continuation; there is no candidate `.mod.use_amp` assumption.
- Native-logit identity is replaced by independent dense component references and actual active gradients for every replacement tensor. The untouched State-EV reference is only a disposable timing arm.
- Initial dependent dispatch is implemented separately from S3 admission. Full-completion software tests precede production; actual 1M-attempt/50-check completion is required before evaluation, and complete matching prediction chunks before completed reporting.
- Runtime projections retain all scheduled validation, full-state publication, cold process startup, increasing loader replay and 30% margin. Allocation requests and full scientific cost are separate. At most eight predeclared training continuations share one trajectory; unknown or unexpected predecessor exits cannot advance it.
- Existing hardened ownership, journal, transactional validation, two-generation retention and global metric algorithms are adapted into this new namespace. Their old model-specific gates are not treated as evidence for this architecture.
- Nonreentrant checkpoint early stopping is disabled so recomputation executes the complete block and its sensitive-operation audit. The equations, RNG preservation and gradients are unchanged; full recomputation is included in measured cost.
- A frozen two-fixture union establishes tensor-level active-gradient coverage; an individual fixture may have a zero tensor gradient. Independent FP64 parameter/input derivatives and both intermediate banks remain mandatory. Fresh version-2 campaigns apply the [explicitly approved cross-precision gradient policy](../part_ev_scalar_vector_sporc/AMP_GRADIENT_ADMISSION_REVIEW.md) to AMP versus actual FP32 and independent FP64. Every tensor and packed Q/K/V slice has its own L2 bound; raw arrays support independent controller reconstruction. Original elementwise failures remain visible. Forward, independent FP32/FP64, same-precision checkpoint, DDP and restart bounds stay unchanged; executed arithmetic is unchanged.
- GradScaler growth-position records are checked attempt by attempt, including its 2,000-success growth interval, resets and overflow skips. Stored LR position and all ten RAdam cache entries are validated separately from later numerical-trajectory tolerances.
- Health has a closed schema, complete per-parameter gradients and bounded normalization, observer norm, contraction, attention, gate-saturation, residual-update and readout observations. Exact serialization remains exact. Only recomputed feature-dependent observations receive independent health validation; differences are retained, while tensor/RNG/cursor bounds stay unchanged.
- Startup projections include both preparation rechecks and raw/source/accounting audit work. Planned continuation reserves interrupted-validation replay, uses at least the larger of 900 seconds and measured worst commit time, and avoids starting a validation without its measured remaining-time allowance. No estimate is clamped to fit a request.
- Final metric reduction and reporting recomputation use fresh CPU processes. Their own process-tree high-water mark is checked against 8 GiB; a shared benchmark cgroup's earlier parent peak is recorded separately and remains part of the overall 128-GiB allocation gate.
- Reviewed initial-pipeline repair submits only a known missing tail after immutable-authority and accounting checks. It cannot retry an unresolved intent or duplicate prepare/train roots. Earlier committed train segments stop without unnecessary loader replay during reviewed recovery.
- Continuation records distinguish replay targets from completed input reads and retain the observed lost-tail lower bound. An exact unlogged hard-kill tail cannot be inferred and is explicitly unknown; no extra canonical attempted updates are granted.
- Populated restart probes retain the real learning-attempt/skip history, rather than inferring attempts from successful RAdam steps. Actual health summaries are serialized, retained in raw trial evidence and independently compared. The CPU injected-overflow test covers 17 attempts / 16 successes before the twelve-update continuation; S3 requires the corresponding actual GH200 records.
- An earlier user request set a five-day (120-hour) per-allocation default. The later full-walltime preference superseded that default for new Tigris launches: request the complete measured training walltime in one allocation, within the reviewed/live limits. Existing frozen launches keep their own caps. Checkpoint/recovery and explicitly reviewed bounded continuation remain supported; no scientific budget or cost ceiling is enlarged to make a request fit. See the README and full-walltime policy for current submission behavior.

Local CPU verification cannot establish Tigris source compatibility, CUDA precision, GH200 memory, real dataset continuation, scheduler feasibility or performance. Those are substantive pending S2/S3 gates. No remote job or independent-test access is authorized by this file.

## Populated overflow proof follow-up, 2026-12-15

The read-only saved-check diagnostic reached the overflow validator after the
missing health-comparison import and command-scoped library-path correction.
The user-supplied record for benchmark 1430905 has attempt 2, initial scale
32,768, final scale 16,384, `skipped=1`, `optimizer_exact=true`, and Lookahead 0.
The original fresh scaler starts at 65,536; the first ordinary attempt had
already skipped. The forced overflow preserved an unpopulated optimizer, so this
record does not establish the intended preservation of populated Ranger state.
The previous hardcoded attempt-2/Lookahead-1 check correctly prevented admission
but its producer had failed to establish that precondition.

The disposable probe now requires exactly one successful ordinary update within
64 attempted settling updates before forcing overflow. It retains every native
skip and attempted index, uses the original ten-jet/three-particle learning
fixture, dropout, CE, LR and GradScaler defaults, and never manually lowers scale.
Exhaustion, stopping or nonfinite forward remains fatal. The forced attempt is
at position `settling_attempts + 1`; Lookahead remains exactly 1, and its scale
must halve with growth tracker reset. This is bounded disposable verification,
not optimizer warmup or additional production exposure.

`scalar_vector_tigris_populated_overflow_v1` has its own source/science/job/GPU/
environment/initialization-bound identity and `probes/overflow` directory. It
reuses the existing bounded pickle-free numeric codec, with a separate binding
and transcript, to retain full model/Ranger states and typed scaler, RNG, modes,
trimmer and attempted/successful/data counters. Every prefix skip and the forced
skip require exact model, moment, cache, slow-weight and counter preservation.
All 277 RAdam parameter states must be populated with successful-step count 1
before injection, and the successful update must change master parameters.
The reader reconstructs native scaler history and raw state correspondence;
editable green flags or changed/resealed summaries cannot replace it.

Only two numerical banks are needed: fresh/unpopulated and after one successful
update. Skips reuse their exact content-addressed bank. The existing 64-MiB
per-bank codec bound applies, with at most two banks and an 8-MiB transcript;
the unchanged overall 2-GiB disposable-probe ceiling still covers all probes
together. No storage allowance is added. The collector reconstructs the proof
immediately, before long timing arms; summary and dispatch independently repeat
that reconstruction. Missing, corrupt, exhausted, CPU-labelled or legacy
unpopulated evidence blocks actual production admission.

The same narrow child-process ESRCH handling established for forest is applied
to scalar/vector's own host sampler. Owner/cgroup errors, unrelated I/O failures,
original error causes, peaks/HWM and OOM rejection remain intact. Other families'
implementations and existing frozen sources/campaigns are not changed.

The existing `config.science_hash()` value is unchanged. The added proof policy
is bound by the changed immutable source hash and its mandatory versioned raw
profile; the source closure requires the overflow module. Architecture,
initialization, production runtime, precision,
gradients/tolerances, Ranger/LR, batch, 1M attempts, 50 checks, selection,
completion/evaluation, continuation, storage ceilings and full-walltime policies
are unchanged. There is no new numerical-precision or scientific exception.

Local verification reused the existing Python 3.10.22 / PyTorch 2.10 CPU /
Weaver 0.4.17 environment. The combined overflow/model/admission/health/saved-
diagnostic/launcher/benchmark/native-restart regression passed **129 tests,
with one actual-GH200 test skipped**, in 777.44 seconds. Five upstream JIT and
CPU pin-memory warnings were reported. That skipped allocated-GH200 case now
also exercises the new bound overflow proof; it remains an unpassed remote
requirement. The separate scalar/vector and forest sampler regression passed
**23 tests** in 4.39 seconds. The earlier focused 21-probe result overlaps the
129-test run and is not added to it.

```powershell
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q `
  tests/test_part_ev_scalar_vector_overflow_probe.py `
  tests/test_part_ev_scalar_vector_model.py `
  tests/test_part_ev_scalar_vector_admission.py `
  tests/test_part_ev_scalar_vector_health.py `
  tests/test_part_ev_scalar_vector_saved_health_admission.py `
  tests/test_part_ev_scalar_vector_saved_checks_diagnostic.py `
  tests/test_part_ev_scalar_vector_launcher.py `
  tests/test_part_ev_scalar_vector_benchmark.py `
  tests/test_part_ev_scalar_vector_tigris_restart_probe.py --tb=short

& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q `
  tests/test_part_ev_scalar_vector_host_sampler.py `
  tests/test_part_ev_latent_forest_host_sampler.py --tb=short
```

Coverage includes real initial scaler skips, the no-initial-skip case, CPU FP16
emulation, exhaustion at 64 attempts, exact rejection of tiny changed parameters/
moments/slow weights, absent moments/banks, changed scalers/counters/LR/inputs/
profile/source, and the actual controller path into raw overflow reconstruction.
Generated toy ROOT streams, synthetic full-size metrics, complete frozen imports,
controller safety and existing populated restart rejection remain covered. CPU
fixtures cannot establish actual GH200 numerical or resource feasibility.
An initial sampler test expected an unwrapped I/O exception; it was corrected to
require the existing fatal RuntimeError and original chained cause, without
altering sampler failure behavior.

All nine edited/new Python files parse. Twenty model/runtime/authority files
and every other verification function match HEAD; 49 other tracked native/SPORC
Python files are unchanged. The unchanged composite hash was checked directly.
Git whitespace checks pass. These are local S1 results, not S3 admission or
scientific performance evidence.

After committing/pushing, use a fresh output on Tigris:

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
TIGRIS_ENV=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale
env PATH="$TIGRIS_ENV/bin:$PATH" \
  LD_LIBRARY_PATH="$TIGRIS_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  PYTHONNOUSERSITE=1 \
  "$TIGRIS_ENV/bin/python" -B scripts/submit_part_ev_scalar_vector.py \
  --mode pipeline --platform tigris --reviewed \
  --output checkpoints/part_ev_scalar_vector/scalar_vector_s101_overflowproof1
```

This queues prepare, benchmark, summary and dependent dispatch together. Only
authenticated full admission permits one fresh production chain with full
measured walltime within existing caps. Old failed records are preserved and
cannot be retroactively completed; rerunning their CPU diagnostic cannot create
the missing populated-state evidence. No remote check/job, environment install,
campaign mutation or independent-test access was performed for this correction.
