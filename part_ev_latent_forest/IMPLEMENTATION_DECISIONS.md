# Latent-forest implementation decisions and evidence

The plan, overview, research handoff and locked contract were read completely.
No applicable repository AGENTS.md was found. Work is local only; no independent
test payloads, remote checks, jobs, campaigns or environments were accessed or
modified. Existing implementations are preserved.

The forest equations, dimensions, initialization, primary positive support,
precision, roundoff tolerances and fixed optimization are unchanged. Exact
enumeration is diagnostic only. The independent core uses no native fallback,
generic diffusion replacement, graph bank or sampled forests.

Engineering choices carried from audited repository patterns into a new
namespace include immutable source closure, typed native BN identity, complete
Ranger restarts, transactions and prediction intents. Those source patterns do
not transfer another campaign's admission evidence. Native allocation provenance
and actual-autograd-node phase observation incorporate the fixes established
during earlier SPORC diagnostics, without adding a SPORC execution path.

The user's later full-walltime preference supersedes default short allocations:
the new launcher requires one full measured training allocation unless a bounded
chain is explicitly selected for later reviewed use. Cost formulas and margins
remain unchanged. If full measured work exceeds authority/live limits, fail
admission rather than shorten the science or request.

The forest health schema is independent and closed. Exact fields include
events, valid nodes, ordered valid pairs, singletons, method/precision/failure
inventory, gradient elements/finite flags and overflow/skip bookkeeping.
Only the explicitly named independently healthy recomputed extrema may differ
on later trajectories; immediate serialization/restoration stays exact.
Per-parameter gradient norms are not part of serialized observational health;
the complete attempted history still records the aggregate gradient norm.
Floating RAdam cache values receive only the plan's trajectory bounds, while
cache integer steps and every discrete counter stay exact.

Mandatory health also independently recomputes the entropy identity and checks
the distinct-root joint formula/support sum. This adds diagnostic work without
changing the forward readout or repairing values. Actual benchmark timing must
include that work. Observations accumulate once per original forward; pure
checkpoint recomputation independently validates but does not mutate telemetry.

The primary nonuniform-root identities were checked against
[Avena and Gaudillière](https://arxiv.org/html/1310.1723v4), Theorem 3.1,
Lemma 3.3 and Theorem 3.4. Their generator sign differs from the PSD Laplacian
used here. Symmetric K is similar to their directed root kernel; U remains
the directed assignment kernel. Summing every allowed root choice is mandatory.
Published results are not performance evidence under this recipe.

The exact fixed identity, diagonal mask, symmetric feature indices and
FP64 square-root-of-two weights are registered immutable buffers. Forward,
complete-restart and selected-weight loading reject corruption or dtype changes.
Only trainable parameters enter Ranger. The final audit found that a Python
scalar branch in an early symmetric-vectorization helper would first round
sqrt(2) to default FP32; the final implementation constructs that constant
directly in FP64, and a strict Frobenius-isometry test verifies it. Entropy sums
only the upper edge triangle. These are corrections to realize the plan, not
revisions to its equations or tolerances.

Valid nonfinite projected states and root logits fail before tanh/sigmoid can
hide infinity behind a bounded value. Sixteen executable fault cases cover
negative/NaN edges, invalid roots, asymmetry, actual non-SPD factorization,
factor-status failure, fixed buffers, root joints, duplicate entropy counting,
dummy roots, masks/empty jets, processed tracking, nonfinite inputs, dimensions
and forbidden labels. Unexpected TypeError is fatal outside the deliberately
forbidden-label call; an interface error cannot count as a mathematical rejection.

Full-shape stress fixtures preserve valid native four-vectors. They cover
duplicate/saturated processed geometry, the exact mixed multiplicities and legal
root/alpha extremes, with 10 settling and 40 measured backward attempts each.
They restore and immediately compare the complete populated model/Ranger/scaler/
RNG/mode state exactly. Admission reconstructs exact valid-node/pair populations
so padded length 128 cannot substitute for the full-valid ordinary capacity case.
Observed CPU-wall throughput and resident CUDA-event timing are reported
separately; profiler stage totals are not subtracted or summed into a claimed
complete FLOP count. All mandatory health and fixed-buffer checks are timed.

Accounting accepts only the exact submitted `%x_%j` paths or their exact owned
expansions. The scontrol parser recognizes colon/slash keys and rejects duplicate
fields. This carries earlier verified infrastructure corrections into the new
namespace without changing any existing pipeline or weakening identity checks.

The exhaustive complete-model comparison uses N=3 with three valid constituents
and N=7 with five valid constituents plus two poisoned masked rows, so the
independent CPU enumerator remains genuinely exhaustive. This is explicitly
separate from mandatory actual GH200 batch-512/N=128 all-valid capacity probes;
the padded oracle fixture does not claim seven-valid-node enumeration or full
capacity. Preparation reconstructs its raw small-graph results by enumeration;
the full core has separate larger-length and extreme-preference checks.

Actual target storage preflight now requires quota evidence, not only `df` free
space. Read-only Ceph ancestor `ceph.quota.max_bytes`/`ceph.dir.rbytes` observations
use the tightest reported residual. Otherwise `df -P` identifies the filesystem
and an unambiguous current-user `quota -w -v -p` row supplies KiB usage/limits;
the smaller positive soft/hard limit is used. Explicit zero limits differ from
an absent row. These interpretations follow
[Ceph quota documentation](https://docs.ceph.com/en/squid/cephfs/quota/),
[recursive statistics](https://docs.ceph.com/en/latest/cephfs/recursive-stats/)
and the [quota manual](https://man7.org/linux/man-pages/man1/quota.1.html).
Admission reconstructs byte arithmetic from saved records; summary/dispatch also
check current remaining headroom. Missing evidence or an unsupported backend
fails closed. This does not establish support for arbitrary project/group quotas,
reserve capacity against unrelated writers, or prove the actual Tigris backend
is accessible. Ceph statistics may lag; the declared reserve remains mandatory.
Local tests use explicit synthetic records and never claim target quota evidence.

## Local verification, 2026-12-14

Used the existing `.tmp/regression-py310/Scripts/python.exe` (Python 3.10.22,
PyTorch 2.10 CPU, Weaver 0.4.17), without installing or changing packages. All
commands were run from the repository root. The complete forest suite was run
with a PowerShell-expanded file list:

```powershell
$forestTests = (Get-ChildItem -Path tests/test_part_ev_latent_forest_*.py -File).FullName
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q @forestTests
```

**200 passed, 2 skipped, 19 warnings in 222.56 seconds.** This complete run includes
the finalized immutable buffers, FP64 symmetric vectorization and upper-triangle
entropy checks. After adding the target quota gate and strengthening frozen
read-only status/review and observer-constructor preflight, the affected suites
were run again:

```powershell
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q tests/test_part_ev_latent_forest_storage.py tests/test_part_ev_latent_forest_admission.py tests/test_part_ev_latent_forest_preflight.py tests/test_part_ev_latent_forest_launcher.py
```

**68 passed, 1 skipped, 6 warnings in 38.81 seconds.** These results overlap the
complete suite; they are not 268 distinct passing tests. Warnings come from
upstream Torch/Weaver deprecated JIT/AMP and mask APIs, CPU pinning and profiler
reporting. No failing test remains in the exercised local coverage.

Coverage includes independent enumeration/closed forms and readout gradients;
all parameter inventories/routes and native identity; actual CPU Ranger learning
and scaler overflow; eager/checkpointed multiple-graph behavior; populated actual
model complete restarts, transactions and injected failures; generated ROOT
two-worker cursor replay; bounded retention; completion and evaluation rejection;
an actual synthetic five-million-event metric reduction; immutable archive
imports/builds/status/review outside the checkout; shell syntax/signal handling;
and fake-Slurm duplicate/concurrent/unknown/partial-chain and raw-evidence
tampering/reconstruction tests. The generated ROOT model/stream integration uses
a reduced diagnostic model on CPU; actual full-forest ROOT/GPU continuation is a
separate implemented remote gate. Synthetic controller metadata cannot authorize
production.

During development an initial infrastructure run had 77 passes, 13 failures and
one skip. Those failures exposed inherited fixture assumptions (12 versus the
required seven restart updates, the forest's actual 308 trainable tensors,
explicit full-allocation metadata and absent documentation); the fixtures were
corrected to the locked forest specifications. A further missing full-walltime
choice in a frozen-source fixture was corrected. The FP64 sqrt(2) implementation
issue described above was fixed without changing its strict isometry tolerance.
An initial literal PowerShell test glob did not expand and ran no tests; the
explicit file-list command above corrected invocation. No tolerance, architecture
or gate was weakened to obtain a pass.

The two skips are the allocated-GH200 AMP identity/active-learning/overflow/
precision case and the allocated-GH200 full-state numerical case. This CPU host
cannot execute them. Actual aarch64 environment/source compatibility, observer
support, ROOT/full-model continuation, GH200 precision/FP64 factorization and
backward/recomputation, full-batch transient GPU/host peaks, loader/I/O behavior,
full measured training/validation/replay/evaluation costs, quota and scheduler
account/partition/QoS remain unverified remotely. Their executable gates are
mandatory: failure or missing evidence blocks S2 submission or S3 production as
applicable. In particular, strict AMP comparisons or an over-limit full-walltime
recommendation may still reject this candidate; local feasibility does not
predict the outcome.

A local read-only CLI preview also succeeded:

```powershell
& .tmp/regression-py310/Scripts/python.exe -B scripts/submit_part_ev_latent_forest.py --mode plan --output checkpoints/part_ev_latent_forest/forest_gh200_s101_v1
```

It reported 2,383,690 parameters, one full training allocation by default,
approximately 7.072 GiB prospective storage including reserve, and explicitly
unverified remote environment plus relevant uncommitted source. It created no
campaign or job. Relevant source must be committed/pushed/pulled before freezing;
these local new files have not been committed or pushed in this task.

The implemented system therefore reaches **S1 benchmark queue-ready software**,
subject to those explicit later execution boundaries. S2/S3 evidence is pending;
S4 actual training and S5 evaluation have not occurred. The locked seed, inputs,
preprocessing, CE, Ranger/LR, global batch, attempted-update clock, validation,
selection and evaluation recipe remain unchanged. No extra full control training,
independent-test access, production admission or classification gain is claimed.

## Host sampler race follow-up, 2026-12-15

The user supplied benchmark `1430934` and summary `1430935` metadata for
`forest_gh200_s101_pairviewfix1`, followed by its chained stderr traceback.
Both disposable timing arms and all 15 correctness check families were recorded.
The background host-memory collector raised `ProcessLookupError: [Errno 3]
No such process` in a PID status-file read. `HostSampler.stop()` surfaced the
stored error and the benchmark remained incomplete; summary and production
admission stayed blocked. Recorded check entries are not a substitute for
completed independent admission. The traceback does not identify the PID, so
it cannot by itself establish which child exited or when.

The local correction handles ESRCH only while traversing a discovered child
under `/proc`. This is the process-exit race already handled for a disappeared
path, not a blanket OSError suppression. If the owner process itself raises
ESRCH, the sampler still fails. Cgroup reads retain their existing error behavior.
Unrelated I/O/parse failures still propagate with their original cause. A status
read completed before a failed children-file read stays in the snapshot. The
sampler's previous peak, kernel HWM sums, cgroup peak/current/max and OOM counters
remain in their original units and schemas; memory/admission bounds are unchanged.
The shared SPORC benchmark imports this helper, so later source closures on both
platforms incorporate the correction. No other family's sampler is changed.

A deterministic kernel-text fixture first reproduced the same failing status
read. The new tests cover child exit during both status and children-file reads,
continued background sampling and retention of a peak observed before exit,
fatal owner/cgroup ESRCH, unrelated child I/O and malformed input, original error
chaining, and retained over-limit/OOM evidence. These are local monitoring tests,
not measurements of Tigris memory or proof of GH200 admission.

The existing Python 3.10.22 / PyTorch 2.10 CPU / Weaver 0.4.17 environment was
reused. The first regression failed at the status read with the reported ESRCH;
after correction all 15 sampler tests passed. The combined regression below
then passed **117 tests**, including those 15, with seven upstream warnings in
143.89 seconds. Coverage includes native admission rejection, generated toy-ROOT
loader/model continuation, synthetic five-million-event metrics, frozen native
and SPORC launchers, and unchanged full-allocation/SPORC policy checks:

```powershell
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q `
  tests/test_part_ev_latent_forest_host_sampler.py `
  tests/test_part_ev_latent_forest_admission.py `
  tests/test_part_ev_latent_forest_benchmark.py `
  tests/test_part_ev_latent_forest_launcher.py `
  tests/test_part_ev_latent_forest_sporc_launcher.py `
  tests/test_part_ev_latent_forest_sporc_policy.py --tb=short
```

All 47 other tracked Python files in the native/SPORC forest packages match
HEAD; the edited/new Python parses and Git whitespace checks pass. These local
checks do not establish actual GPU memory, target runtime or production admission.

The failed global sampler cannot be repaired retroactively. Preserve the old
campaign and use a new full pipeline after committing/pushing the correction:

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
TIGRIS_PY=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python
"$TIGRIS_PY" -B scripts/submit_part_ev_latent_forest.py \
  --mode pipeline --platform tigris --reviewed \
  --output checkpoints/part_ev_latent_forest/forest_gh200_s101_hostsamplerfix1
```

This queues preparation, benchmark, summary and dependent dispatch together.
Only full authenticated admission permits one fresh candidate production chain.
The default remains full measured training walltime in one allocation, including
the existing margin, subject to the same reviewed/live caps. Complete-state
checkpoint/recovery, model mathematics, initialization, gradients, precision,
tolerances, data/recipe and all 1M-attempt/50-check/evaluation gates are unchanged.
No old campaign/source, job, environment or test population was changed here.
