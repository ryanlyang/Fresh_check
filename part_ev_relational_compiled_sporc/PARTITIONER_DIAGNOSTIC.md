# Diagnostic for the duplicate-heap partitioner bottleneck

The supplied records from compiler diagnostic **22265790** show the unchanged
eager prefix passing on both ranks, then both entering the first compiler
qualification case: **FP64, length 3**. Both backend graphs had **123 nodes** and
code hash `e56a519b5f946b9d4a9617366dae65305a3eeed8a7a8b32e0981d21a5a7cf411`.
Repeated native stack snapshots show the main threads in AOTAutograd's min-cut
partitioner, specifically `solve_min_cut.find_first_unfusible`. Rank 1 later
reported `SystemError: unknown opcode` and exited with SIGSEGV; torchrun stopped
its peer. No compiled comparison or full-capacity profile completed.

The `Timeout (0:01:00)!` stack headers are the diagnostic's repeating
faulthandler snapshots, not one-minute Slurm allocation failures. These records
identify a compilation bottleneck; they do not establish the cause of the
interpreter exception/segmentation fault, or the exact stop point of the earlier
5.5-hour benchmark **22261944**. They do not show a failed numerical tolerance
comparison or a scientific failure of graph-template matching.

## Specific intervention and scope

PyTorch [issue #145081](https://github.com/pytorch/pytorch/issues/145081) and
[PR #145082](https://github.com/pytorch/pytorch/pull/145082) describe repeated
insertion of shared successor nodes into the partitioner's heap, multiplying
graph traversal work. The supplied installed helper lacks the upstream guard.
This is a strong lead for the observed stall, not proof that the same change
will repair the separate crash or make production feasible.

The new **`--stage partitioner`** diagnostic applies only the successor-insertion
guard from that fix, in memory within each worker. It forms the original tuple
`(forward_order, node, is_fusible)` and inserts it only when that exact tuple is
absent from the pending heap. Both fusibility states remain distinct: replacing
this with a node-only visited set could lose an unfusible incoming path. The
search range, forward-node filter, heap ordering, first-unfusible return rule,
all other min-cut code and all compiler flags remain unchanged.

The helper rejects any installed runtime other than **Python 3.10.21,
Torch 2.5.1+cu118, Triton 3.1.0** and the supplied partitioner-file SHA256
`f95aefc0d4a229508fca0c70b9c27217112ed952f36b43a19c73cf877086da52`.
It structurally authenticates the exact nested helper and verifies loaded
function bytecode against its source before changing anything. Only that
nested insertion changes in the reconstructed `solve_min_cut`; annotations
and defaults are retained without reevaluating their definitions. The original
function is restored on normal exit or a handled exception, with restoration
and unchanged installed-file hashes recorded. A hard process kill ends the
in-memory overlay; no installed file is ever written.

Both submission preflight and workers authenticate the runtime/source. The
four diagnostic helpers, declaration, patch identity and request are frozen
and hashed together. The first backend graph must also match the original
123-node/code-hash witness above. A different source, loaded function, runtime
or graph fails closed. Prefix and unmodified compiler modes retain their own
identities; older frozen diagnostics are untouched.

## What it runs and what it cannot authorize

This is the existing [compiler diagnostic](COMPILER_DIAGNOSTIC.md) with one
explicit compiler implementation intervention. It repeats the exact eager
prefix, then runs all original FP64/FP32 sweep cases, complete FP32/AMP model
comparisons and two-rank gradient checks, followed by the original full-capacity
profile: global 512, local 256, length 128, ten disposable warmup attempts and
one profiled attempt. Every original numerical bound, attached gradient,
no-fallback and no-timed-recompilation requirement remains enforced. Solver
equations, eight outer steps, 32 sweeps, four compiled eight-sweep blocks,
precision, checkpoint boundaries, Ranger, LR and scientific exposure are unchanged.

The request is still **one node, two A100s, eight CPUs, 128 GiB host memory,
30 minutes**: at most one allocated GPU-hour. The diagnostic directory is
bounded at **1 GiB**, including the original shared **512-MiB compiler cache**,
with the original **4-GiB** free-space reserve. Disposable synthetic fixtures
are used; no event payloads, selected checkpoint or independent test are opened.
There is no automatic retry, production submission or cleanup. Four-A100
diagnostic **22239265**, existing campaigns and other jobs remain untouched.

No success flag can admit production. Even a complete pass establishes only
this diagnostic's correctness/profile evidence. Production would require an
explicitly declared fresh implementation identity and the full real-data
benchmark, restart and measured-runtime admission. The current production
workflow, 20-day allocation cap, 40-day aggregate training cap and full-completion
and evaluation gates have not been revised. This does not retrofit a fix or
green admission into the old campaign.

## Queue after publication

Run once on **sporcsubmit**, after the new diagnostic has been committed/pushed:

```bash
cd /home/ryreu/atlas/Fresh_check &&
git pull --ff-only &&
/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B \
  scripts/submit_part_ev_relational_prefix.py --mode submit --stage partitioner \
  --campaign checkpoints/part_ev_relational_compiled_sporc/compiled_2a100_s101_40d_v1 \
  --output diagnostics/relational_partitioner_22265790_v1
```

Job name: **`evrel_partition_diag`**. `--mode plan` is read-only; do not reuse an
existing output directory or retry an uncertain submission acknowledgement.
No dispatcher is queued by this command.

Inspect `rank_N_progress.json`, `rank_N_stacks.log` and `prefix_JOBID.err` first.
Completed stages retain the existing `rank_N_prefix_result.json`,
`rank_N_compiler_checks.json` and `rank_N_compiled_profile.json` files.
`rank_N_partitioner_overlay.json` records patch/restoration evidence after scope
exit, including a handled compiler failure. A hard crash may prevent that file;
missing restoration/completion evidence remains incomplete. The final
`rank_N_result.json` or `rank_N_failure.json` binds the patch record to this
request. Every record remains non-admitting. Keep both ranks' evidence.

Local verification exercises **43,740** small-DAG decisions against the original
helper across every edge-fusibility configuration, nonempty start subset and
range, plus larger random DAGs, mixed incoming fusibility, a reconvergent stress
case, changed-source/code rejection, overlay restoration and controller failures.
The stress test counts heap insertions rather than claiming a GPU speedup.
These checks and CPU/AOT solver regressions cannot establish correctness or
performance on the frozen A100 runtime. Remote outcomes remain pending.

Recorded local verification on 2026-12-26: **79 tests passed** across the
partitioner, prefix, compiler-diagnostic and compiled-wrapper suites. Related
existing model/learning, admission, recovery and continuation cases also passed.
The local interpreter/Torch are Python 3.14 / CPU Torch 2.12.1, not the frozen
Python 3.10 / CUDA Torch 2.5.1 target. Submission therefore performs the separate
source/runtime/code attestation above before requesting an A100 allocation.
