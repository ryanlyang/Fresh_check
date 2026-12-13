# Particle–field implementation decisions

The scientific authority is `PARTICLE_FIELD_NEURAL_OPERATOR_PLAN.md` and the
locked JetClass comparison contract. This package implements the primary
replacement, without modifying the scalar/vector, State-EV or other campaigns.

The parameter inventory is exactly 2,458,763 parameters and 227 tensors:
200,352 parameters in each of twelve blocks, 19,584 in the embedding, 257 in
final RMS/scoring, and 34,698 in the classifier. No parameter-count correction
or scientific departure was needed.

Engineering decisions, with the equations preserved:

- Floating reciprocal/count operations explicitly use the computation dtype.
  Python scalars divided by integer Torch counts otherwise silently start in
  default FP32, invalidating a genuine FP64 mathematical test mode.
- The local kernel evaluates squared eta distance only inside its compact
  eta support. Outside `abs(delta_eta)<0.2`, its exact value and derivative
  are zero. This avoids an unnecessary overflowing square for extreme finite
  coordinates; it introduces no crop or modification of particle inputs.
  Reducing each phi before taking differences also keeps the periodic sine
  argument bounded without changing the chordal kernel.
- Independent references use polynomial Chebyshev formulas, literal particle
  sums, dense channel matrices and a separate dense spatial kernel. The
  production contraction helpers are not imported into those references.
- Dense kernels and small-width/depth variants are diagnostic execution only.
  Production preparation authenticates the exact full topology, constants,
  nonzero initialization and seed-101 parameter bytes.
- Detached diagnostic calculations run inside `no_grad`, on original forwards
  only. Detaching their eventual outputs alone added autograd save operations
  that were absent on checkpoint recomputation (100 versus 92 saved tensors).
  Fixing the observation execution removed that mismatch; checkpoint checking
  was retained. No module holds another forward's geometry or graph.
- The independent dense whole-model reference explicitly masks returned-field
  query rows at padding, matching intermediate-state conventions as well as
  classification outputs. Padded inputs still contribute neither evidence nor
  gradients.
- Precision witnesses observe actual functional linear/GELU/GEMM operations,
  forward/backward/recomputation, critical shapes and largest tensor results.
  Casting an operand is insufficient evidence of the operation's executed dtype.
- Trajectory health is a closed versioned schema. Exact populations, fingerprints,
  computation counts and parameter inventories are distinguished from validated
  floating observations. Paired threshold counts require actual rounded FP32
  crossing examples when they differ; raw comparison scratch stays in bounded
  probes. Exact restoration and model/moment/RNG/cursor bounds are unchanged.
- Checkpoint I/O durations use a high-resolution elapsed timer. Deadline and
  safe-stop calculations continue to use the monotonic clock. Worst-of-three
  populated I/O sizes/times, full startup audits and increasing loader replay
  enter the measured cost projection; no runtime number is inferred locally.
- Each committed validation record binds source/science and the exact scored
  model-state digest. S4 checks that the selected whole-model state is the one
  that produced the selected check. Prediction reuse authenticates both sidecar
  metadata and actual arrays, including count, shape, dtype and content hash.
  Known interrupted prediction temporaries are reclaimed without touching
  unknown filenames, future indices or committed payloads.
- The initial submission includes dispatch. S2 checks actual initial requests;
  S3 independently reconstructs actual preparation/benchmark evidence before
  production. S4/S5 gate software is tested locally; actual full completion and
  evaluation populations are required only after their respective runs.
  Five days is the per-allocation cap, not an assertion about runtime. The
  existing reviewed bounded serial-continuation policy remains one trajectory.

## Verification record and numerical limits

Verification uses the already-existing local
`.tmp/regression-py310/Scripts/python.exe`: Python 3.10.22, Torch 2.10.0+cpu,
Weaver 0.4.17. No packages/environments were created or changed. Commands run
from the repository root; all ROOT fixtures and logits below are generated
synthetically, not opened from independent JetClass data.

The complete suite command is:

```powershell
$particleFieldTests = rg --files tests -g 'test_part_ev_particle_field_*.py' -g '!test_part_ev_particle_field_sporc_*.py'
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q $particleFieldTests --basetemp=.tmp/particle-field-verification
```

Before adding the extra mandatory CE-gradient evidence, this complete suite
passed **191 tests, with one GH200-only skip**, in 318.83 seconds. It includes:

- All 54 length/domain mathematical cases with independently reconstructed
  values, intermediate coefficients and derivatives; four dense-kernel cases;
  full tiny-model differentiation, gradcheck/directional checks, cancellation
  envelopes, phase signs, set properties and refreshed-field route cuts.
- Actual full-depth FP32 comparisons for all 227 parameter gradients; actual
  full Ranger learning with 16 successful updates and a separate fresh repeat;
  populated twelve-update continuation trials and exact restoration; actual
  enabled CPU GradScaler overflow and all fifteen LR-drop boundaries.
- Observed CPU forward/backward/recomputation precision and shapes, two live
  graphs, checkpoint/eager RNG and gradients, native trimmer sequencing,
  exception cleanup and diagnostic purity.
- Generated ROOT files with the actual two-worker native loader and private
  generators. The local across-stream model continuation uses an explicitly
  reduced diagnostic model. S3 requires the full candidate on actual ROOT/GH200.
- Validation/selection/restart publication failures, orphan reconciliation,
  bounded retention, corrupt-latest review, incomplete S4/S5 rejection,
  authenticated prediction reuse/write failures, and a fresh-process synthetic
  five-million-event metric reduction.
- Dependency-complete frozen imports outside the live checkout; missing/tampered
  evidence rejection; fake-Slurm duplicate/concurrent/partial/unknown handling;
  shell syntax, real local shell failure-exit propagation and safe-stop signal
  handling with explicitly fake workers/platform commands.

Additional unchanged-code regression command:

```powershell
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q tests/test_part_fullscale_adamw_optimizer.py tests/test_part_ev_state_compare_protocol.py tests/test_part_ev_screen_precision.py tests/test_part_ev_scalar_vector_launcher.py tests/test_part_ev_scalar_vector_engine.py --basetemp=.tmp/particle-field-shared-regression
```

Result: **90 passed, five CUDA-only skips**, 48.44 seconds. This includes the
historical Ranger arithmetic/order check and existing campaign/controller
behavior. The candidate suite emitted five upstream Torch/Weaver deprecation
or CPU pin-memory warnings; shared regressions emitted twelve upstream warnings.
AST parsing covered all 42 new Python files; both shell wrappers have LF endings.

An exploratory full-model gradient comparison using an **unnormalized sum of
squared logits** exceeded the frozen FP32 gradient bound at `embed1.bias`
(maximum tolerance ratio approximately **1.77**). This trial is a failed
comparison, not a passed result or evidence of a failed architecture. Absolute
gradient error depends on the upstream objective scale. The fixed well-scaled
linear cotangent `(1,...,10)/10` passes both full-model fixtures without changing
the tolerances. The actual mean CE objective was then checked independently on
those same fixtures: worst ratios approximately **0.22143** at length 3 and
**0.13417** at length 7, with all 227 tensors passing. CE loss/gradient evidence
and its AMP-to-actual-FP32 counterpart are now mandatory parts of S3's two active
fixtures, alongside the original linear-cotangent comparisons. These results do
not assert that every possible cotangent/input obeys a universal FP32 bound.

Intermediate verification failures were corrected rather than waived: the
integer-division FP64 leak, diagnostic checkpoint-save mismatch, masked-query
oracle convention, and a missing import in the added CE witness. The new LR
test initially assumed a flat optimizer state; it now inspects Ranger's actual
`inner.param_groups`. Shell fixtures initially inherited Windows CRLF/PATH
behavior; their controlled fixture setup now uses LF and explicit Bash PATH.
No model equation, initialization, tolerance or training setting was changed
to suppress those failures.

The final post-CE complete suite, with the exact same twelve test files above
and `--basetemp=.tmp/particle-field-release-verification`, passed **191 tests,
with one GH200-only skip and five upstream warnings**, in **301.09 seconds**.
This run includes the added mandatory CE-gradient evidence and its missing/
tampered numerical-witness tests. There are no unresolved local test failures.

## Remaining remote and scientific uncertainties

**S1 benchmark queue-ready software is complete.** S2/S3 actual Tigris
environment, ROOT, GH200 numerical/capacity/runtime and scheduler evidence
remain pending. No remote checks, jobs, environment changes, full control
training or independent-test access were performed. Source is not committed or
pushed by this task; submission requires committing/pushing these new files and
pulling the same commit on Tigris before immutable freezing can succeed.
Actual aarch64 imports/native source compatibility, observed CUDA AMP behavior,
batch-512/length-128 capacity and transient host/device peaks, complete cost
projections, production-filesystem durability/quota, Slurm ownership/accounting
and live account/partition/QoS limits must pass their encoded gates. The local
10,240-event synthetic training audit verifies audit execution; it does not
certify that all 100M real training events have nonnegative energy. Runtime
checks reject a negative valid energy on every real train/validation batch.

No performance gain, production feasibility or independent-test result follows
from S1. Bandwidth/eta-tail limitations, cancellation/filter growth, soft-track
use, and whether fields add value beyond local processing remain scientific
questions. Phase-blind/static-source/local-only/capacity controls are optional
separately authorized full trainings; the pipeline queues none of them.

The approved [AMP gradient v2 revision](AMP_GRADIENT_ADMISSION_REVIEW.md)
changed the cross-precision parameter-gradient acceptance measure and required
complete raw-array reconstruction. It left the original forward failure blocking
under v2. The subsequently approved [forward v3 revision](AMP_FORWARD_POLICY_REVIEW.md)
changes only AMP/reference raw-logit comparisons to a per-jet ten-vector L2 bound
(.002 absolute + .002 relative), retaining the original elementwise witnesses.
It preserves gradient v2, strict FP32-reference bounds, CE-loss checks, model
arithmetic and training precision. These choices were frozen before obtaining
fresh numerical outputs; there is no metric/backend selection on fresh results.

Fresh Tigris/SPORC v3 preparation binds both policy profiles and all fresh input
hashes. Each allocated GPU/rank must qualify seeds 2409/4291 at lengths
1,2,3,7,17,65,97,128 against actual FP32, with independent FP64 forward checks on
lengths 1,2,3,7. Complete uncompressed raw arrays, CE losses, precision observations
and native backend setting are independently reconstructed in summary/dispatch.
Each fresh packet is capped at 128 KiB and the complete per-rank fresh proof at
4 MiB, inside the unchanged overall disposable-proof allowance. No optimizer or
backward pass is used for these additional forward fixtures. A failure is retained
and blocks production; no retuning constants/backend to admit it is allowed.

The original FP16 reduced-precision reduction setting True is observed and
required, never assigned by the worker. Existing v1/v2 frozen campaigns and their
failed results remain untouched. Local verification does not establish allocated
A100/GH200 production admission or scientific performance improvement.
