# Latent shower grammar on full layerwise State-EV

Independent implementation of
`part_ev_state_compare/LATENT_SHOWER_GRAMMAR_PLAN.md`. Existing campaigns,
launchers, environments and queued jobs are not edited or reused as training
initialization. There is one production candidate, not a hidden paired control.

## Implemented experiment

- Full noncompact all-eight layerwise State-EV: native rank 32, query chunk 64,
  shared native pair stem, all original particle/class blocks and normalization.
- A late head with eight physical-node states and eight internal split modes.
  Exact conditional marginalization over **latent assignments on one fixed
  scaffold**, not over tree topologies. The scaffold is not truth ancestry and
  the conditional partition function is not a generative jet likelihood.
- Detached FP64 exclusive angular/E-scheme geometry. All active near-tie edges
  are collected before connected components merge simultaneously. Duplicate
  constituents remain distinct leaves. Child order is not a learned role.
- Contextual unweighted/energy-weighted subtree pools, all 16 node and eight
  directed edge descriptors, compact shared MLPs and bounded centered potentials.
- Physical-state collapse, batched rake/compress over at most 16 rounds, scalar
  centering with differentiable partition offsets, immutable version tables,
  reverse log-domain reconstruction and physical-node/edge marginals. No
  depth-serial neural execution or `autograd.grad(logZ)` readout shortcut.
- Width-778 readout: native context, root posterior, pooled local joints,
  state-/mode-conditioned physical summaries and weighted **local** mutual
  information. No raw log partition input. Singleton correction is exactly zero.
- Isolated CPU-fork initialization preserves native weights and RNG. The final
  bias-free ten-class projection starts at zero; all earlier new weights use
  Xavier initialization. Native AMP is retained; inference, pools, new norms,
  MI, output projection and logit addition are FP32.

The zero-head identity probe checks the intentional output dtype difference:
native CUDA AMP logits are FP16 and grammar logits remain FP32. It checks those
types first, then compares FP32 copies (the CE input precision) with the original
FP32/AMP tolerances. Admission requires the observed output dtype record. Other
tensor comparisons, native gradients, state/RNG checks and active-head gates
remain strict; no model arithmetic or numerical bounds are changed. After an
older dtype-mismatch failure, queue a fresh output with the pipeline below; do
not modify the failed campaign's frozen source or evidence.

The candidate has **2,481,678 parameters**: native LW State-EV 2,327,462 plus
154,216 in 19 new tensors. No auxiliary objective, label-conditioned inference,
cross-jet adaptation, selected relations or compact State-EV is introduced.

## Backend and engineering decisions

`csrc/shower_tree_v1.cpp/.h` define a standalone C++17 C ABI, loaded with ctypes.
There is no PyTorch extension, OpenMP, FastJet, pybind or selected-relations
backend dependency. Four native threads process disjoint jets in one call.
The active-pair heap lazily drops stale pairs; canonical original-member sums
and operation counters are retained. Production does not scan all distances
after every merge.

The ABI uses a fixed-width, caller-owned 53,000-byte record per jet, explicit
version/size, batch/length/capacity and error status. Capacities correspond to
N<=128. Used slots, CSR, membership partitions, orientations, immutable version
references and contraction completeness are checked before device gathers.
The production path reads caller-owned native records as structured arrays and
constructs packed metadata with vectorized NumPy operations. It does not rebuild
a Python object, dictionary or adjacency set for each node/event. Membership
expansion is chunked in groups of at most 32 jets to bound temporary host memory.
Stable grouping, sentinel indices, power-of-two padding and phase ordering are
**identical** to the old decoder/packer, including empty reductions. No
floating-point aggregation or neural arithmetic is changed.

`shower_tree_validate_batch_v1` checks physical CSR/parent/member partitions,
mode-edge binding, rake/compress selection, immutable versions, orientations,
aliasing and contraction completeness **on every batch before packing**. These
checks have moved to compiled code; they have not been disabled or sampled.
`abi.decode` + `packing.pack` remain independent diagnostic oracles. Lazy scaffold
views materialize Python trees only for explicit diagnostics/fingerprinting or
manual-comb fixtures; normal per-batch telemetry reads vectorized native stats.

Preparation and benchmark geometry gates both execute exact all-field parity
against that legacy path at lengths 1/2/3/17/63/64/65/97/128, plus B=512/N=128,
three-bank transfer and live-buffer ownership checks. The compiled smoke probe
also rejects 12 corrupt-record cases. Existing active FP32/AMP whole-model and
gradient oracles, restart, memory and runtime gates remain mandatory. Independent
admission rejects missing/failed packing proofs; a green saved summary is still
not sufficient for dispatch.

Preparation compiles the **frozen** C++ source once into
`backend/libshower_tree_v1.so`, outside `source/`, with the plan's conservative
FP flags. Source/header/binary, resolved compiler and banner are recorded.
Workers do not rebuild or compare an unused current compiler banner. They
verify the admitted binary, actual dependency closure/hashes, loaded objects,
machine, ABI and smoke outputs. Library/binary drift fails closed.

The packing execution version is recorded in the backend manifest and raw
geometry evidence. This correction requires a **fresh prepare -> benchmark ->
summary -> dispatch pipeline**, new output and newly frozen binary/source; do
not patch or re-admit the previous campaign using its old runtime evidence.
Existing frozen Tigris/SPORC campaigns and jobs are unchanged. Keep the same
queue commands below, selecting a new tag such as `grammar_packfix_<UTC>`.

After native trimming, a dedicated CUDA stream copies retained geometry into
one of two pinned host slots. A single background future waits on the event
and invokes the four-thread backend while native GPU work runs. Packed metadata
is coalesced into **three bulk transfers** (FP32, int64, bool), then viewed on
device without mutation. Every forward gets distinct device storage, including
two forwards before backward. Handles join/drain on normal completion and
exceptions; checkpoints never serialize futures, trees, tapes or staging buffers.

Normal production avoids per-step scaffold hashing. The populated restart and
same-binary overlap probes explicitly enable exact raw-input/scaffold/schedule
fingerprints. This removes diagnostic serialization from the critical path
without weakening the restart gate. Geometry and posterior summaries are small,
detached records; no dataset-wide geometry cache is created.

The manual long-comb fixture is **diagnostic only**: stress/profile paths first
execute real compiled geometry, then explicitly substitute a valid height-127
comb to test the worst contraction/backward schedule. Mixed stress replaces
only one of 512 trees. Ordinary training, real validation and evaluation always
use the actual compiled scaffold. This is not a silent scientific simplification.

## Queue on Tigris

First commit/push these files locally. On Tigris, use the existing
`part_ev_fullscale` environment; do not install into or replace it. Snapshot
creation intentionally refuses dirty relevant executable source.

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only

GRAMMAR_ROOT="${PWD}/checkpoints/part_ev_shower_grammar/grammar_$(date -u +%Y%m%dT%H%M%SZ)"
printf 'Campaign: %s\n' "${GRAMMAR_ROOT}"

bash sbatch/submit_part_ev_shower_grammar.sh \
  --mode plan --platform tigris --output "${GRAMMAR_ROOT}"

bash sbatch/submit_part_ev_shower_grammar.sh \
  --mode pipeline --platform tigris --output "${GRAMMAR_ROOT}" --reviewed

squeue --me -o '%.18i %.40j %.12T %.12l %R'
```

`pipeline` immediately queues preparation -> benchmark -> summary -> dispatch.
The dispatch allocation is already in the queue, dependent on successful
summary. It automatically submits candidate training -> evaluation -> report
only after recomputing substantive admission from authenticated raw evidence.
Slurm completion by itself never authorizes training. A failed/missing gate or
over-budget recommendation leaves production unsubmitted.

For benchmark-only operation, replace `--mode pipeline ... --reviewed` with
`--mode benchmark ...`. That deliberately omits automatic production authority.
Later production then requires a reviewed `--mode dispatch` on that output.

Review/status commands, using the same recorded output:

```bash
bash sbatch/submit_part_ev_shower_grammar.sh --mode review --output "${GRAMMAR_ROOT}"
bash sbatch/submit_part_ev_shower_grammar.sh --mode status --output "${GRAMMAR_ROOT}"
```

## Allocations and admission

Preparation: 2h CPU, 8 CPUs / 64 GiB. Benchmark: 5h30m, one GH200,
12 CPUs / 128 GiB. Summary: 15m CPU. Dispatch: 30m CPU. Report: 1h CPU.
Training/evaluation walltimes come from measured evidence, not guessed constants:
training <=480h and evaluation <=24h, also checked against live partition and
account/QoS feasibility with `sbatch --test-only`. Recommendations are never
clamped to make an infeasible experiment appear feasible.

The benchmark requires:

- FP64 brute-force and independent physical-tree inside/outside value/gradient
  comparisons, partition-derivative identities, alternate contraction order,
  deep comb, multiway, zero-energy and singleton cases; independent explicit
  node/edge pooling and marginal-readout gradients.
- Actual compiled geometry parity, permutation, child exchange, duplicate and
  transitive near-tie tests, masks/holes, capacity rejection and output lifetimes.
- Same compiled backend under synchronous diagnostic vs primary asynchronous
  execution, active two-forward/backward comparisons, and exact scaffold IDs.
- Fresh zero-head native weight/RNG/BN/gradient identity; active full-model
  native/new gradients against independent geometry and inside/outside; actual
  AMP/FP32 observed linears and sensitive operations, failure rejection and
  settled learning of every new tensor.
- Real CUDA scaler-overflow continuation, exact immediate serialization,
  separately bounded later seven-update trajectories across a validation
  boundary, and real ROOT train/validation stream cursor/generator replay.
  The isolated restart probe uses a declared four-attempt diagnostic interval
  to publish pre/post-validation complete states, selected weights and an atomic
  validation commit; it restores through that committed pointer. That diagnostic
  authority cannot alter the production 20k-attempt interval or initialize it.
- Each disposable native/candidate timing: 20 warmup + 4,200 measured attempts
  in windows 1000/1000/1000/1000/200 at global batch 512. Candidate full-128
  ordinary, 128-way tie, manual-comb and mixed stress: 10 warmup + 40 attempts.
  FP32 ordinary/pathological validation stress, end-to-end inference with
  separately labeled resident-scaffold CUDA-event timings, batch-one latency,
  128k streaming validation, a complete
  100k finite validation file and isolated synthetic-5M metric reduction.
- Actual forward/backward, copy, exposed-wait, builder/scheduler and contraction
  profiles; allocated/reserved GPU memory <=90%, process-tree host memory
  <=80% of 128 GiB, finite attempts and <=5% measured scaler skips. Thread
  counts, CPU time/utilization, RSS and cgroup OOM counters are recorded.

`checks.geometry.packing.full_batch_timing` separately reports compiled call,
compiled validation, vectorized packing and legacy decode/packing CPU times on
the same synthetic batch. This is not end-to-end training evidence. Real timing
windows retain compact `geometry_samples` at the existing 1000-attempt diagnostic
cadence; validation's first-batch geometry includes `native_call_seconds`,
`native_validation_seconds` and `packing_seconds`. The geometry worker's total
wall time and exposed join wait remain separately recorded. Summed native
worker times, overlapping CPU/GPU work and resident-scaffold evaluation must not
be subtracted as if they were exclusive training-stage timings.

Runtime projection uses the slowest measured training window, all 50 full
validation checks, worst-of-three restart/selected-weight writes and 30% margin. It does
not call partial profiler FLOPs a complete compute count. Queue delays,
future restart replay and unmeasured stalls are explicitly excluded.

## Production, storage and evaluation boundaries

Fresh seed 101; Ranger; batch 512; **1,000,000 attempted updates**; 50 checks
every 20k attempts on the existing continuous train/validation streams.
Extra control full trainings are optional future experiments, never queued here.

Complete continuation includes all model/BN parameters and buffers, ordered
RAdam state/cache, Lookahead slow weights/counter, GradScaler growth state,
Python/NumPy/CPU/CUDA RNG, native trimming counter/modes, private loader
generators and consumed train/validation cursors. Raw-stream replay consumes
allocation time; do not reset RNG or optimizer when resuming.

Restart publication uses two complete generations plus a temporary generation
and an atomic authoritative pointer. Selection/validation records are committed
transactionally; interrupted validation is replayed from its pre-check state.
Only the first maximum validation accuracy is selected. Final selected weights
are an exact byte copy. Owned cleanup retains references needed by both restart
generations and never touches another campaign, dataset or environment.

Initial owned headroom is about **7.20 GiB**, including a 4-GiB reserve, bounded
2-GiB disposable probes, 256-MiB source and 128-MiB backend allowances. Remaining
authenticated obligations are checked thereafter; speculative foreign future
reservations are advisory. Unknown files do not earn storage credit. No
automatic deletion outside the canonical owned output occurs.

Training is one long allocation, not automatic split/requeue. A graceful deadline
saves the latest complete state and exits nonzero, blocking successors. After
**all** old chain jobs are terminal, explicit reviewed continuation is available:

```bash
bash sbatch/submit_part_ev_shower_grammar.sh --mode resume --output "${GRAMMAR_ROOT}" --reviewed
```

The launcher refuses ambiguous submission intents or duplicate jobs; use its
reviewed `reconcile` mode only after matching the owned request to Slurm. A
corrupt latest generation requires explicit audited previous-generation choice,
not an automatic fallback. Resume allocations are bounded.

Evaluation uses the accuracy-selected complete checkpoint on all 50 prepared
validation files (5M jets, checked class coverage), chunked resumable predictions,
accuracy/AUC and class-wise background rejection. The independent 20M test split
is not inventoried, opened or submitted. Validation results are not test claims.

## Verification and remaining remote checks

Local verification uses the existing Windows CPU PyTorch environment and
existing WSL GCC/Python; no environment packages were changed. Tests cover exact
enumeration/inside-outside, full native identity, active gradients, independent
readout, near ties/duplicates/comb/masks, immutable lifetimes, populated Ranger
restart, fault-injected retention, frozen dependency closure, fail-closed
admission and fake-Slurm dependency/idempotence/reconciliation behavior.

The real C++ backend also passes its independent stdlib oracle suite, actual
NumPy/PyTorch decoder/packer integration via WSL, and ASan/UBSan ABI harness.
That is **x86_64 CPU evidence**, not ARM/GH200 evidence.

Verification recorded during implementation: the combined grammar, existing
many-body and existing regression suites passed 408 tests with three CUDA-only
skips, including the opt-in compiled-backend integration. The final strengthened
validation-transaction probe was additionally rechecked with its focused
restart/admission suite. Shell syntax and read-only plan checks passed.
The final grammar-only run passed 120 tests with four skips: three opt-in WSL
integration cases (separately executed successfully) and one CUDA-only case.

Still remote-only: aarch64 compilation and loaded-library identity, actual
GH200 FP16/autocast behavior, CUDA copy/stream overlap and lifetimes, GPU/scaler
restart trajectories, real ROOT replay, full-batch forward/backward peaks,
end-to-end throughput and final feasible walltimes. The pipeline executes and
requires these checks before production. No speedup or accuracy gain is claimed.
