# Approved scalar/vector AMP numerical-admission revision

**Implementation and local testing explicitly approved on December 12, 2026.**
Fresh campaigns use `scalar_vector_amp_gradient_l2_v2` under version-2 campaign
schemas on Tigris and SPORC. Actual remote admission remains pending. The failed
version-1 campaign keeps its original elementwise rule and failed status. This
is a different numerical property, not a claim that its original test passed.

Subsequent, separate user approval adds the
[native-skip restart revision](RESTART_SKIP_ADMISSION_REVIEW.md) for fresh
**SPORC version-3** campaigns. That amendment replaces only the SPORC probe's
zero-skip assumption and preserves its state/CE bounds. Tigris retains its
existing restart gate. The original cross-precision approval did not implicitly
authorize that later change.

## Finding

Actual A100 job 22224052 completed both frozen cases and all 277 gradient
comparisons. Forward checks passed. There were 20 and 32 elementwise gradient
failures, with worst ratios 6.557 and 28.585. The corresponding whole-tensor
relative L2 errors were only 0.2031% and 0.1805%. Assessing all tensors with the
candidate L2 measure below gave maximum ratios 0.2240 and 0.2644, with no missing
records. Full details/provenance are in [the diagnosis](NUMERICAL_PARITY_DIAGNOSIS.md).

This is consistent with small mixed-precision perturbations producing large
relative errors in coordinates with small reference values. It does not prove
that every affected coordinate is harmless for Ranger, that the implementation
is universally correct, or that classification will improve. The original
failure is real under its declared criterion.

## Approved change and its limits

For **cross-precision AMP parameter gradients only**, use a separately
versioned per-tensor test:

`||g_AMP - g_reference||_2 <= 0.001 + 0.01 * ||g_reference||_2`.

Use this for both AMP-versus-actual-FP32 and AMP-versus-independent-FP64
gradient comparisons. These reuse the already declared numerical constants;
their interpretation changes. Assess every tensor separately, with separate
Q/K/V slices for packed projection tensors so a larger value-gradient block
cannot conceal a bad query/key block. Do not pool all parameters into one norm.

Retain all original elementwise comparisons, failed paths and worst-coordinate
witnesses in the report. They cease being the blocking cross-precision
criterion under this new profile. **That is an explicit exception to the old
gate, not an equivalent check.** It is weaker for small coordinates within a
large tensor. It can be stricter for a nearly zero whole tensor: its absolute
floor applies to the entire error norm rather than independently to every
coordinate. It does not guarantee 1% relative accuracy in every component.

Keep unchanged and blocking:

- All independent FP64 and FP32 mathematical/gradient elementwise tolerances.
- The existing AMP forward elementwise tolerances.
- Same-precision checkpoint/eager, DDP-gradient and restart comparisons.
- All active-route, finite-value, inventory, observed-dtype, learning,
  overflow, transaction, source, memory, measured-cost and Slurm authority gates.
- Complete S4/S5 training/checkpoint/evaluation eligibility rules.

No model equation, initializer, executed precision scope, input, Ranger/LR, batch,
attempt/check budget, checkpoint selection or metric changes are authorized.
Do not rescale the cotangent, replace difficult fixtures or turn off AMP to
manufacture a passing result. Extra full control trainings remain unauthorized.

## Required evidence before any new production admission

The implementation binds this profile to versioned science/evidence
authority and independently reconstructs norms from bounded raw gradient packets,
with exact shape/name/dtype/scale/source/checkpoint identities. Existing scalar
summary records alone are insufficient to authenticate a new S3 verdict. Keep
the old comparison results visible and the failed frozen campaign intact.

Negative tests must reject nonfinite/missing/disconnected gradients, wrong
layouts, corrupted packets, altered tolerances, wrong references, materially
perturbed gradients and incomplete case/family coverage. Qualify logical packed
slices as well as full tensors. Retain the actual AMP Ranger learning and
same-precision continuation gates; small initial gradient-norm errors are not
evidence of matching long training trajectories.

The required admission fixtures remain exactly `(n=3, seed=618)` and
`(n=7, seed=1770)`, with their original cotangent and loss scale 1. Prepared input
hashes, complete ordered inventories, campaign/source/science/environment,
initial-parameter hash, benchmark job, platform/rank/world and GPU identity bind
each packet. Every packet retains actual AMP, actual FP32 and independent FP64
arrays. FP32-versus-FP64 remains an elementwise blocker. Summary and dispatch
independently reopen uncompressed NPZ arrays with pickle disabled and reconstruct
every unit norm, legacy coordinate witness, forward check and activity union;
resealing a scalar summary cannot replace those arrays.

Packets are capped at 64 MiB each and 1 GiB per rank; the two actual full-model
cases occupy roughly 80 MB per rank within the unchanged 2-GiB Tigris / 4-GiB
SPORC disposable-proof budgets. They remain required while campaign admission
is reauthenticated, including recovery. Old scalar-only records cannot become
version-2 proofs. Existing-output CLI operations authenticate the snapshot and
route to its own frozen worker; they do not upgrade old authorities.

Freeze any expanded synthetic qualification grid before its A100 execution.
Use no model selection, real validation/test outcomes or optimizer updates to
choose its acceptance threshold. New production still requires a fresh full
benchmark, all original remaining admission families and independent summary/
dispatcher reconstruction under the declared profile. No old run is retroactively
admitted, and no job has been submitted by the agent.

## Additional local evidence and unresolved concern

A CPU-only grid assessed eight lengths (1,2,3,7,17,65,97,128), each with fixture
seeds 618 and 1770, on the unchanged full model and original cotangent. All
4,432 whole-tensor L2 assessments were within the proposed bound; the largest
ratio was 0.321732. These are CPU emulation results, not A100 qualification.

**Six of those sixteen expanded CPU cases failed the unchanged forward
elementwise bound**, with a maximum ratio 1.858279. They were retained. This
prevents claiming that a gradient-rule revision alone establishes robust
numerical acceptance over that expanded grid. The two original actual-A100
forward cases pass; actual expanded-A100 forward behavior is unknown. A new
forward-bound exception is not proposed here.

A CPU-only localization probe anchored all 89 scalar-map and 14 GELU forward
outputs to their AMP values, then used FP32 backward arithmetic through the
same model. Forward anchoring was exact. Much of the gradient discrepancy
remained, supporting forward-rounding sensitivity rather than simple gradient
underflow. This intervention uses production helpers and straight-through
anchors: it is a localization experiment, not an independent correctness oracle
or a proposed training computation. It was not deployed or trained.

PyTorch's [versioned numerical-accuracy documentation](https://docs.pytorch.org/docs/2.10/notes/numerical_accuracy.html)
describes backend-dependent rounding and FP16 GEMM accumulation/reduction
behavior. That supports distinguishing numerical programs; it neither endorses
this threshold nor establishes acceptable optimization behavior for this model.

## Decision and remaining gate

The user approved implementing and testing this explicitly changed numerical
property. The implementation changes the admission measurement, not training
arithmetic. A fresh full benchmark must establish the new profile, including
packed slices on each actual GPU, and every unchanged S3 family. The historical
remote scalar summaries did not measure those packed-slice norms and cannot
supply that admission. The original failed campaign remains unadmitted. The
parallel particle-field experiment is unaffected. No remote work is authorized
or performed by this local revision.

## Implementation verification, December 12, 2026

Using the existing Python 3.10.22 / Torch 2.10.0+cpu / Weaver 0.4.17 environment:

- Full scalar/vector Tigris and SPORC regression collection: **284 passed,
  2 skipped**, 451.31 seconds. The skips are allocated GH200 execution and the
  Windows wheel's unavailable Gloo transport; actual A100/NCCL and GH200 gates
  remain mandatory. Six warnings concern pinned dependency JIT deprecations
  and CPU-only pin-memory notices.
- Final targeted verification: **81 passed**, 72.75 seconds, including all
  **49 new numerical-policy tests**, both complete frozen-source imports/builds,
  existing mathematical/admission checks and CPU-evidence rejection. This
  includes two controller-handoff tests added after the full collection began.
  Review and production reconstruction each reopen the packet; a missing
  packet blocks both despite a saved green summary.
- Actual full-model CPU FP16 emulation passes both original cases against
  actual FP32 and independent FP64 under the new rule, covering 277 tensors
  and 72 packed slices. Full-suite legacy AMP coordinate failures remain
  **24 and 33 tensors** in each reference comparison. This is local emulation,
  not an A100 result or a universal forward-fidelity claim.
- Source/science/environment/initialization/rank/job/fixture mismatches,
  malformed or compressed archives, missing arrays, nonfinite values, wrong
  dtype/layout/reference, changed summaries, materially perturbed gradients,
  inactive tensors/slices and incomplete cases are rejected. Separate forward
  and independent-FP32 faults remain fatal. A large value block cannot hide a
  bad query block. Same-precision elementwise rejection remains intact.
- A pre-edit snapshot matches architecture settings, all declared numerical
  constants, policy, both recipes and the complete ordered inventory exactly.
  Initial parameter SHA256 remains
  `adeb4a1f97e90cad7b46a7d01fe290fca8b14bb639005169d91a3f90412bf680`.
  Both read-only CLI plans expose v2 and retain the five-day allocation ceiling
  without creating an output. All 19 affected/new Python files parse; source
  closure and v1/v2 frozen-worker routing pass on both platforms.

The first focused run had a test-only recipe-key error (`batch_size` instead of
the actual `global_batch_size`); the assertion was corrected. No architecture,
arithmetic or threshold was changed to fix it. No failed local check remains.

Reproduce the full collection locally with:

```powershell
$ampRevisionTests = @(rg --files tests -g 'test_part_ev_scalar_vector*.py')
& .tmp/regression-py310/Scripts/python.exe -B -m pytest @ampRevisionTests -q -ra
```

Commit/push/pull the revised source and use a **fresh output** before any later
authorized remote pipeline. Existing frozen jobs and the failed v1 namespace
were not modified. Production remains gated by new actual preparation and the
complete benchmark, independently authenticated by summary and initial queued
dispatch. No job, environment, dataset or existing campaign was changed here.
