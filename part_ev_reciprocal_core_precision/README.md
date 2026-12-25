# Reciprocal-v2 A100 core-arithmetic diagnostic

This is a separate numerical investigation, with **no production or training
path**. It prepares and submits one 45-minute, one-A100 job in `tier3`, with four
CPUs, 16 GiB host memory and two Torch CPU threads, using the original recorded
SPORC interpreter/account/QoS. No job was submitted during implementation.

## Why another diagnostic

The source-bound CPU replay of benchmark 22252949 passed all 80 same-device checks
on each rank but failed cross-device replay on five zero-state cases. All forces
and outputs passed. Anchor gradients failed at N65/128 seed2409 and N65/97/128
seed4291; N65/seed4291 also failed t_raw by tolerance ratio 21.414. The original
Torch 2.5.1+cu118 CPU scaling study found no comparison failures at powers -20, -19,
-18, but larger controls introduced failures and power -14 produced nine nonfinite
cases. Passing CPU controls do not establish A100 agreement or a valid fix.

Small FP16 backward signals and different GEMM accumulation paths are leads.
Underflow counts alone are insufficient: the passing N7 control also has many
rounded-to-zero entries. The original policy still requires scale 2^-20 and
`allow_fp16_reduced_precision_reduction=True` throughout qualification/production.

## Fixed experiment and explicit diagnostic exceptions

All 80 original cases, operands, masks, two finite steps, scalar potentials,
analytic forces and original comparison bounds remain. Six predeclared arms
cross scales 2^-20, 2^-19, 2^-18 with reduction True/False. The reduction flag is
observed and restored around every arm. TF32 and cuDNN benchmarking remain off.

**Reduction=False and the two alternative scales are diagnostic exceptions.**
They are not accepted by the existing candidate's qualification and do not revise
its training precision. A green control cannot authorize running production with
different settings, nor qualify the original True-policy program by testing only
False. No alternative is automatically chosen or adopted. The architecture,
initialization, CE-only Ranger recipe, training exposure and existing campaigns
are unchanged. The primitives use the same frozen scalar/analytic source; no
classifier, optimizer, JetClass event or checkpoint training is involved.

Each arm retains raw analytic/scalar GPU results, CPU scalar references and a
FP32 first force for all 80 cases. All seven scaled FP32 leaf gradients are stored;
original-unit gradients are independently reconstructed by exact power-of-two
division. Nonfinite gradients and every full-array comparison are reported.
The native True/2^-20 arm also compares both AMP programs against both original
saved A100 rank banks, checking whether the new GPU baseline reproduces them.

At the original scale, N7/seed4291/zero state and N65/seed4291/zero state are traced
under each reduction setting. The trace captures complete matrix operands and
outputs in forward/internal-force differentiation and outer backward, including
FP32 and FP16 products. CPU/GPU traces are compared only when their operation and
shape sequences align. FP64 accumulation of captured rounded operands is an
additional arithmetic reference, not an exact-rounding theorem or a new error
bound. Tracing must leave full final values and gradients bitwise unchanged;
missing traces or changed parity fail the diagnostic's completion.

## Snapshot, storage and submission

Preparation copies the dependency-complete original frozen source plus a
committed additive diagnostic overlay, and copies both 80-case original raw banks.
The original run is not edited. Copied source is capped at 256 MiB, copied synthetic
inputs at 1 GiB and new raw results at 2 GiB, with a 1 GiB free reserve. Individual raw
packets are capped at 32 MiB. All hashes, metadata, ordered case/arm inventories and
source closure are authenticated. No file is deleted to make space.

Submission uses the original live preflight and a durable unknown/recorded intent.
Repeated acknowledged submission returns the same job; ambiguous acknowledgement
blocks blind retries. A fast-start worker independently authenticates its exact
owned running allocation even if acknowledgement recording is still pending.
Actual owner, account/QoS, request command/logs, CPU/memory/GPU allocation and
environment must match. Duplicate workers cannot overwrite `results`. TERM or
the deadline fails an incomplete investigation; it never reduces the case bank.

Review authenticates the actual completed allocation and rechecks every raw
packet, original-bank reproduction, CPU reference, trace operand/output and
complete inventory. It regenerates CPU scalar references independently under
the original environment. It does not trust producer green summaries. Every
report says `authorizes_training=false`, `changes_admission=false`, and
`adopts_alternative=false`. Slurm COMPLETED means collection finished, not that
the candidate passed admission. Raw old failed campaigns remain failed.

After synchronizing committed files, run on sporcsubmit:

```bash
cd /home/ryreu/atlas/Fresh_check
BASE="$PWD/checkpoints/part_ev_reciprocal_refinement_v2_sporc/reciprocal_v2_s101_geometry_mass_v1"
DIAG="$PWD/diagnostics/reciprocal_core_precision_a100_20261225_v1"

python3 -B scripts/manage_part_ev_reciprocal_core_precision.py \
  --mode plan --base-run "$BASE" --output "$DIAG"
python3 -B scripts/manage_part_ev_reciprocal_core_precision.py \
  --mode prepare --reviewed --base-run "$BASE" --output "$DIAG"
python3 -B scripts/manage_part_ev_reciprocal_core_precision.py \
  --mode submit --reviewed --output "$DIAG"

# Later: metadata status, then source/allocation/raw-evidence review.
python3 -B scripts/manage_part_ev_reciprocal_core_precision.py --mode status --output "$DIAG"
CUDA_VISIBLE_DEVICES="" python3 -B scripts/manage_part_ev_reciprocal_core_precision.py --mode review --output "$DIAG"
```

An unknown acknowledgement requires explicit owned-job reconciliation, not a new
output or another submission:

```bash
python3 -B scripts/manage_part_ev_reciprocal_core_precision.py \
  --mode reconcile --reviewed --job ACTUAL_JOB_ID --output "$DIAG"
```

This is an operator diagnostic, not a full-capacity memory/runtime benchmark or
proof of classification improvement. Actual A100 data remains unmeasured until
the requested job executes. Any eventual qualification/precision change needs a
specific justified proposal, explicit adoption, independent numerical evidence
and fresh complete benchmark admission before production.

## Implemented verification and remaining limits

Local Python 3.14.3 / Torch 2.12.1+cpu verification passed **69 tests**: the initial
68-case suite and one subsequently added independent-review test. Coverage
includes exact default-program values and all seven scaled/unscaled gradients,
real matrix trace parity, flag restoration on exceptions, nonfinite reporting,
complete inventories, immutable packet round trips, additive source closure,
changed metadata/source/input rejection, cold frozen status execution, storage
limits, mocked scheduler ownership/resources, duplicate acknowledgement and
unknown-submission safety. The reviewer catches forged mutually agreeing roles
by regenerating the independent CPU scalar program. Mocked scheduler tests are
software checks; they do not authenticate a real allocation. Bash syntax passed.
Two existing Torch JIT deprecation warnings appeared under Python 3.14.

A separate full collector exercise executed all 80 cases in each of the six
arms and all four traces using CPU execution for both device roles. It completed
in 130.93 seconds with no comparison failures, serializing 484 packets in memory:
1,159,489,356 bytes total (1.08 GiB), maximum packet 31,609,579 bytes (30.15 MiB).
Those measurements check the local storage design, not CUDA performance or a
GPU effect of the accumulation flag. The live worker refuses CPU execution.

Actual Torch 2.5.1/A100 execution, original-bank reproduction, GPU trace parity,
packet sizes, runtime, storage headroom and live Slurm preflight remain pending.
The flag is a declared backend control; observing its requested value does not
itself establish which arithmetic difference caused the original failure.
