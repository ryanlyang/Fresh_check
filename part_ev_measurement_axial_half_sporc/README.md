# Fresh two-A100 axial benchmark with half checkpointing

Authorized by the user on December 27, 2026 following independent review of
memory diagnostic **22265945**. Its selected `half` execution passed numerical,
all-route gradient and synthetic continuation checks. Its full-capacity worst
rate was 1.6231823854 seconds/attempt, using 27.242 GiB allocated / 30.762 GiB
reserved; `tile_all` took 1.7830357821 seconds/attempt. Eager and last-two
schedules were excluded for OOM/memory. Retained raw diagnostic evidence was
628,333,252 bytes. These are diagnostic measurements, not new full-run timings
or production admission.

The separate source/package/task/science identity freezes outer stage
checkpointing off and query-32 tile checkpoints on stages 0, 2, 4 and 6. Both
timed candidate construction and source-level numerical/execution proofs use
that execution. Original models, module globals, old snapshots and active
campaigns are untouched. Original architecture, initialization, 595 tensors,
SyncBN populations, recipe/AMP/Ranger/LR, global512/local256 and data/shard/trim
policies remain. The native full State-EV control keeps its original execution.

The complete existing benchmark is retained: both 4,200-attempt real-stream
arms and all windows; full N128 stress/pathological shapes; original independent
math/AMP/gradient/geometry-mass/precision checks; distributed normalization,
learning, eager/checkpoint and complete-state restart/overflow proofs; actual
ROOT replay/validation-boundary checks; validation/inference/latency, I/O,
profiling, finite-file metrics, storage, source/owner/allocation authentication
and independent CPU reconstruction. Synthetic diagnostic results replace none
of these gates. The existing recompute profile is labelled around actual tile
recomputation, and the eager reference explicitly disables every tile checkpoint.
Restart records the exact checkpoint schedule as well as all original state.

The request remains **two same-node A100s, eight CPUs, 128 GiB host memory,
two Torch threads and six hours**, with the original 900-second shutdown
reserve, 90% memory limit and 1.30 budgeting margin. Existing per-phase CPU
prepare/summary requests and prospective 16-GiB benchmark storage ceiling remain.
No dataset or old checkpoint/probe bank is copied or deleted. Preparation uses
the existing installed SPORC environment; it opens authorized training/validation
data for the normal benchmark and never independent test events.

Only **prepare -> benchmark -> summary** is public here. Pipeline/dispatch,
production training, evaluation and resume modes are rejected before delegation.
No production jobs are automatically queued after a successful benchmark.
Existing single-allocation feasibility remains unchanged: if the complete new
measured production budget still exceeds the live limit, summary must reject
production. Raw completed benchmark evidence is retained. No clamping, automatic
splitting, new walltime choice or relaxed runtime gate is introduced here;
restartable production planning is separate work after reviewing these results.

## Queue on SPORC

Commit/push locally and pull on SPORC first. Use this fresh route and output;
do not reuse the old axial campaign or the memory-diagnostic directory:

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
AXIAL_HALF="$PWD/checkpoints/part_ev_measurement_axial_half_sporc/axial_half_s101_v1"

# Read-only plan; queues nothing.
bash sbatch/submit_part_ev_measurement_axial_half_sporc.sh \
  --mode plan --output "$AXIAL_HALF"

# Queue only prepare, benchmark and summary.
bash sbatch/submit_part_ev_measurement_axial_half_sporc.sh \
  --mode benchmark --reviewed --output "$AXIAL_HALF"
```

Read status and independently reconstruct completed results:

```bash
bash sbatch/submit_part_ev_measurement_axial_half_sporc.sh \
  --mode status --output "$AXIAL_HALF"
CUDA_VISIBLE_DEVICES="" bash sbatch/submit_part_ev_measurement_axial_half_sporc.sh \
  --mode review --output "$AXIAL_HALF"
```

Acknowledged submission is idempotent. Unknown acknowledgements and partial
chains retain their exact journal intent and block blind retries; use the
existing owned-job reconciliation/repair operations after inspection. All source
dependencies must be committed before freezing. Unrelated working-tree edits
are neither included nor committed by this controller.

## Local validation

The new route has 23 focused checks, including independent FP64 equations,
all 595 gradients against nested execution, genuine half/eager execution,
all 11 profile scopes, populated exact disk restore, actual two-process Gloo
normalization/gradients/resume/joint overflow, three-job scheduler transactions,
unknown acknowledgements and an isolated committed-source import/tampering test.
The original axial model, precision, source-freeze and checkpoint-adapter
regressions add 43 checks. Python 3.10 grammar and Bash syntax are checked.
These run on local CPU PyTorch; actual CUDA/FP16, ROOT timings and full resource
admission must come from the fresh SPORC benchmark.
