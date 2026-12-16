# Implementation decisions and verification

The architecture, dimensions, finite inference, initialization, tolerances and scientific budget follow the plan. This document records implementation findings; it does not amend the locked comparison contract.

- The constructor verifies 30,771 added parameters, 24 new tensors and 2,358,233 total parameters. All native relative registration and seed initialization are preserved by native-first construction and an isolated CPU head RNG scope.
- The public factory explicitly seeds native CPU construction, including preparation/review calls outside `runtime.fresh()`. Appending the head then restores the native post-construction RNG stream. This fixes constructor determinism without changing the seed-101 native weights or their registration.
- Contractions use actual finite row/column masses and sanitize invalid rows before arithmetic. The explicit reference exposed a derivative leak through invalid free coupling coordinates; sanitizing the coupling before contraction removes that leak without changing valid computations.
- The hardened particle-field controller/transaction/continuation infrastructure was ported into an independent namespace. Architecture-specific field mathematics, precision, evidence, buffers, source lists and parameter counts are replaced. The existing packages and campaigns remain unchanged. Native typed identity checks come from the unary addition and shared registered-BatchNorm identity policy.
- Replacement-backbone learning code demanded every parameter move. That is too strong for retained native attention bias gauges: the local probe produced finite nonzero gradients but no representable change in eight native pair-head biases. The relational gate requires active gradients across all 309 tensors, movement of all 24 new tensors and all 32 native State-EV tensors, and decreasing CE over 16 successful real Ranger updates. The complete unchanged-name inventory is reported. No optimizer, tolerance or forward mechanism is changed.
- AMP skip checks compare parameter and optimizer state exactly. Native BatchNorm running statistics still update during the consumed forward, as in the reference; they are not falsely required to remain unchanged on an overflow.
- Non-reentrant checkpointing may stop recomputation before unused diagnostic outputs. Dtype witnesses are placed on the actual solver kernel and output-projection operands used during backward, preserving substantive recomputation checks without requiring unused work.
- FP64 objectives and conditional entropy recompute logs from the actual rounded positive plans. Reusing FP32 log states made otherwise valid singleton/symmetric fixtures spuriously violate the unchanged `1e-10` KL slack. All finite solver states and their derivatives remain attached.
- References include independent node/budget arithmetic, explicit quadratic and summary VJPs, primal finite scaling, converged convex solves and a constrained primal optimizer, gradcheck/directional checks, and continuous 2-by-2 interval bounds. The nonconvex symmetric fixture demonstrates that the finite scheme can remain stationary above a certified global optimum; it is not a global solver. The path/star derivative fixture projects symmetry and fixed zero diagonals before both programs, as the actual descriptor factory does.
- Production prediction publication uses a durable checksum/checkpoint-bound intent before rename. Matching interrupted payloads are authenticated and committed without model replay or a duplicate file-sized chunk. Unowned or mismatched orphans block recovery. NPZ headers/intents/sidecars count as format metadata within the existing 64-MiB allowance; the prediction data allowance remains `5M*48` bytes. Benchmark I/O measures this same transaction.
- Timing uses the slowest declared adversarial/full-shape stress case, complete validation-plus-commit headroom and a checked fixed report allocation. No measured request is truncated to fit a limit.
- The default allocation cap is resolved from actual live partition and reviewed aggregate limits during later preflight. This follows the plan's preference for one feasible allocation; an explicit smaller cap is supported. No historical maximum is treated as a live fact.

S1 benchmark queue-ready software is verified locally. S2 remote preflight and S3 actual preparation/GH200 admission remain pending. S4/S5 rejection software is tested; actual training and final evaluation have not occurred. No classification outcome or production feasibility has been measured.

## Verification record

The final relational suite passed **212 tests**, with **one GH200-only test skipped**, in 342.23 seconds. Environment: existing local Python 3.10.22, PyTorch 2.10.0+cpu, Weaver-core 0.4.17 and NumPy 1.26.4. No environment was installed or modified.

```powershell
$relationalTests = @(rg --files tests | Where-Object { $_ -match 'test_part_ev_relational_template_.*\.py$' })
& ./.tmp/regression-py310/Scripts/python.exe -m pytest -q @relationalTests --disable-warnings --maxfail=3 --junitxml=.tmp/relational_template_local.xml
```

Native/model, typed identity and existing unary-template regressions passed **80 tests**, with **two CUDA-only tests skipped**, in 28.23 seconds:

```powershell
./.tmp/regression-py310/Scripts/python.exe -m pytest -q tests/test_part_ev_state_compare_model.py tests/test_part_ev_identity_state.py tests/test_part_ev_class_template_model.py --disable-warnings --maxfail=2 --junitxml=.tmp/relational_template_regression.xml
```

All 43 Python files parse, and the scoped Git whitespace check passes. The warnings arise from the retained native APIs/profiler; they do not substitute for numerical assertions.

Coverage includes independent views/masses and all normalization/marginal derivatives; explicit quadratic/self/background and polynomial comparisons; finite-program intermediate plans, summaries and VJPs in FP32/FP64; actual-rounded-operand cancellation; convex/KKT and nonconvex continuous references; symmetry, permutations, mask holes, multiplicities 1/2/7/8/17/65/97/128, zero/duplicate/near-coincident/extreme views and tiny foreground support; full-model native identity/all-eight routes; active complete-model gradients; actual Ranger learning/overflow and four twelve-attempt continuation trials; transactional validation/selection, retention and prediction crash recovery; completion/evaluation forgery rejection; immutable source closure without the live checkout; wrapper signals/exits; and fake-Slurm duplicate/unknown/partial/concurrent/accounting failures.

Interim failures were corrected as described above. One earlier broad run was interrupted when a CPU ROOT integration test attempted the full global-512 wrapped-length-128 model. That local protocol test now uses an explicitly labelled bounded protocol fixture, while separate local tests exercise the complete model on bounded batches. Actual S3 ROOT/model continuation still calls the unmodified full candidate factory at batch 512, and actual maximum-length backward remains mandatory on GH200. This is a distinction in local verification coverage, not a production model/batch reduction. Synthetic controller records and synthetic 5M metric populations are explicitly labelled and cannot establish hardware or classification evidence.

Actual aarch64 compatibility, allocated-GH200 AMP/FP64/backward/recomputation and full-shape peaks, real JetClass ROOT/private-generator replay, complete measured schedule/I/O/replay/metric costs, storage durability/quota and owned Slurm accounting/live request feasibility remain unmeasured. They are substantive mandatory gates in the queued pipeline. Missing or failed admission blocks automatic production. Full additional scientific controls remain separately authorized.

The final code must be committed, pushed and pulled as the same dependency-complete revision before queueing; an interim workspace commit is insufficient while relevant source remains dirty. No jobs, remote checks, independent-test access, environment changes or existing-campaign mutations were performed by this task. Concurrent unrelated workspace edits were preserved.

## Log-path follow-up, 2026-12-15

The user supplied the incomplete benchmark/summary for jobs 1430922/1430923,
then `sacct` records for preparation 1430921 and the benchmark. Both retain
the canonical submitted `logs/%x_%j.out` and `.err` patterns. The controller
compared these with expanded names only. This failed during the final
allocation audit after both disposable timing arms and all 15 correctness
families had been recorded. Those records do not replace complete admission.

The proven exact-pattern-or-expansion rule from SPORC and native forest is
ported to relational Tigris and its identical scalar/vector controller. It
authenticates the unique submitted output/error flags and accepts only those
literal owned patterns or the exact owned job-name/job-ID expansions. It does
not glob, resolve aliases or accept other Slurm tokens, directories, jobs,
names or extensions. Missing/duplicate flags still fail. Both completed
allocation accounting and unknown-intent reconciliation use the same check;
observed raw paths remain in the allocation record. Reconciliation also uses
the existing colon/slash-aware, duplicate-rejecting scontrol parser. Owner,
account, partition, name, command/dependency, state, exit, CPU, node, host
memory and exact single-GH200 resource requirements are unchanged.

Relational's collector also had the same child-exit ESRCH race already
established for forest. The same narrow handling is ported: retain completed
child reads, but keep owner/cgroup and unrelated I/O errors fatal, including
their original causes. HWM/peak/OOM evidence and all memory bounds remain.
No model, equation, initialization, gradient, precision, tolerance, input,
optimizer/LR, exposure, validation, selection, checkpoint, continuation,
storage/resource ceiling or full-walltime policy is changed. Both candidates'
scientific hashes remain unchanged; immutable source hashes change normally.

The exact old literal-path failure was reproduced by a controller regression.
After correction, **175 tests passed** in 63.97 seconds, with two upstream JIT
warnings, using the existing Python 3.10.22 / PyTorch 2.10 CPU / Weaver 0.4.17
environment. The 64 focused path cases are included in that total. The run
covers prepare, running/completed benchmark and queued-dispatch identity;
both path representations and strict negative cases; unknown-intent
reconciliation; collector failures/OOM; both source closures/launchers;
continuation/accounting guards; and full-walltime replacement policy:

```powershell
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q `
  tests/test_part_ev_tigris_log_paths.py `
  tests/test_part_ev_relational_template_host_sampler.py `
  tests/test_part_ev_relational_template_launcher.py `
  tests/test_part_ev_relational_template_continuation.py `
  tests/test_part_ev_scalar_vector_launcher.py `
  tests/test_part_ev_scalar_vector_continuation.py `
  tests/test_part_ev_tigris_full_walltime.py --tb=short
```

All five edited/new Python files parse and Git whitespace checks pass.
The other 100 tracked native/SPORC Python files match HEAD, including both
scientific configurations and all model/solver/runtime/training code.

These are local software/controller fixtures, not new hardware admission or
performance evidence. The old failed benchmark lacks a completed audit and
authenticated successful Slurm exit; it cannot be relabelled complete or
salvaged into production authority. After commit/push/pull, use a new output:

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
TIGRIS_ENV=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale
env PATH="$TIGRIS_ENV/bin:$PATH" \
  LD_LIBRARY_PATH="$TIGRIS_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  PYTHONNOUSERSITE=1 \
  "$TIGRIS_ENV/bin/python" -B scripts/submit_part_ev_relational_template.py \
  --mode pipeline --platform tigris --reviewed \
  --output checkpoints/part_ev_relational_template/relational_template_s101_logpathfix1
```

This queues preparation, benchmark, summary and dependent dispatch together.
Full authenticated admission remains mandatory before one fresh production
chain is submitted with its full measured walltime within unchanged caps.
No old source/campaign, remote job, environment or test population was changed
by this local correction. See the shared Tigris follow-up for the separately
reported scalar/vector pending retry, which was already frozen with the old
verifier and cannot acquire this fix through a Git pull.
