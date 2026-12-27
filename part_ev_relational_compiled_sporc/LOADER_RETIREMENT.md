# Cooperative retirement after benchmark 22266074

Full benchmark **22266074** failed after 3h30m16s with a DataLoader worker
SIGABRT, while the candidate's validation replay-timing loader was being shut
down through `root_call`. The raw report contains compiler, gradient, learning,
restart and stream-replay records and the completed control arm. The candidate
arm was not committed because `replay_timing` failed before its enclosing return.
Summary 22266075 correctly rejected the incomplete benchmark. This was not the
earlier compiler stall or a scheduler timeout. The low-level abort cause remains
unknown; the traceback alone does not establish OOM or a numerical defect.

PyTorch 2.5.1's [worker signal handler](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/utils/data/_utils/signal_handling.py)
checks all registered worker PIDs from the main thread, so its exception can
surface while that thread polls a background action. Its
[DataLoader shutdown code](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/utils/data/dataloader.py)
separates worker exhaustion, pin-memory thread shutdown and final worker release.
The location where the exception surfaced does not identify which internal
operation triggered the abort.

## Repair and supporting evidence

This isolated workflow ports the cooperative lifecycle from
`part_ev_particle_field_sporc/loaders.py` and its CPU-only evidence validator.
The particle-field history records diagnostic **22229821** completing two clean
cycles on each A100 rank and matching the preserved training prefixes from
22227261. Merely moving cleanup to the main thread had still failed in 22227261.
That history supports porting the complete retirement mechanism. It does not
establish the root cause of this relational failure or admit this new workflow.
The particle-field implementation and existing frozen campaigns are unchanged.

The new relational lifecycle policy is
`relational_compiled_sporc_cooperative_retirement_v1`; the combined operating
identity is `same_node_two_A100_compiled_solver_DDP_cooperative_loaders_v3`.
The partitioner guard and compiled solver policy remain unchanged.

All continuous benchmark, replay, actual-model restart and production loaders
delegate to the same native dataset. Public settings, the generator object,
seed/shard rules, batching, pinning, persistent workers, spawn context and
prefetch factor are preserved: train 256 / one worker per rank; validation 512 /
two workers on rank zero. Only terminal cleanup sets a shared stop event. The
raw iterator drains at most the outstanding prefetch bound, acknowledges every
worker's exhaustion and retains the exact private generator state before native
release. These discarded prefetched batches enter no model, metric or logical
cursor. Neither active loading nor checkpoint replay sets the retirement event.

Each rank closes its own loaders on its main thread through `all_call`, including
root-only validation loaders. Ordinary root-only computation retains its
existing heartbeat/context handling. Every local loader close is attempted
before coordinated error propagation. Every worker must exit with code zero
and the pin-memory thread must stop. Exceptions, signals, changed generators,
unacknowledged exhaustion and excess draining remain failures.

Raw benchmark evidence must contain both fresh stream-replay lifetimes, both
populated-model restart lifetimes, both arms' primary loader groups and the
candidate's replay-timing groups. Summary and the originally queued dispatcher
independently reconstruct these checks, including rank ownership and actual
worker/pin-thread records. Primary cleanup must fit the existing shutdown
allowance. No runtime margin, timing window, resource request or storage budget
is reduced. New loader modules and this document join the frozen source closure.

Production still checkpoints before a coordinated stop. An observed cleanup
failure writes `loader_failure.json`, blocking training re-entry, reviewed resume
and completion/evaluation even if a full-budget completion marker already
exists. Do not remove that failure marker to bypass review. Hard-kill recovery
still uses the existing complete-state checkpoint and reviewed recovery policy;
the repair does not demand an orderly-exit receipt from a process killed before
it could produce one.

Local verification uses generated ROOT files and real spawned CPU workers. It
checks native/cooperative stream hashes, private/global RNG, populated full-model
Ranger snapshots and replay, main-thread cleanup and negative evidence cases.
The model-compute fixture uses its three real constituents; it is not a CUDA
capacity or throughput measurement. Linux SIGCHLD, actual A100 pin-memory threads,
NCCL, memory and end-to-end runtime still require the fresh full benchmark.

Local verification on 2026-12-27 passed **37 lifecycle cases** (35 initial
non-model cases, the full-model snapshot/replay case, then four updated cases
covering both disjoint training shards, validation and retained primary loaders)
and **114 existing regression cases**. The latter cover same-model/recipe
identity, CPU compiler/learning/restart, rejection gates, source closure,
submission wrappers and the 180/480/960-hour continuation policy. Overlapping
reruns are counted once: 151 distinct cases. The local Python 3.14.3 / Torch
2.12.1+cpu / Weaver 0.4.17 environment differs from the pinned SPORC runtime;
these passing checks establish software readiness, not actual A100 admission.

## Fresh submission

Keep the failed output and any unrelated queued diagnostic intact. After this
repair is published, submit once to a **new** output:

```bash
cd /home/ryreu/atlas/Fresh_check &&
git pull --ff-only &&
/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B \
  scripts/submit_part_ev_relational_compiled_sporc.py \
  --mode pipeline --platform sporc --reviewed \
  --max-train-hours 960 --allocation-hours 480 --first-allocation-hours 180 \
  --output checkpoints/part_ev_relational_compiled_sporc/cooperative_2a100_s101_first180h_40d_v1
```

The workflow remains prepare -> full benchmark -> summary/admission -> dependent
dispatch -> first production allocation. The benchmark requests 330 minutes,
with its existing five-hour internal deadline. Missing or failed admission
blocks production. Successful admission queues only the first **180-hour**
training allocation, followed by the intended manual pause. Later reviewed
allocations remain at most **480 hours** each and **960 hours total** across the
same trajectory; see [maintenance continuation](MAINTENANCE_CONTINUATION.md).
The architecture, initialization, numerical bounds, precision, Ranger/LR, CE,
global 512 batch, million attempts, fifty checks, selected checkpoint and full-5M
evaluation rules are unchanged. Independent test data remain excluded. Neither
this repair nor a successful benchmark establishes an accuracy improvement.
