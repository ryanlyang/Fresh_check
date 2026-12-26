# Locate the early benchmark timeout

**2026-12-26 update:** reported results from job **22262957** show all seven
checks passing on both ranks, with the independent prefix taking approximately
96.5 seconds. This does not localize the original timeout, but directs the next
probe toward compiler qualification and full-capacity compilation. See the
[separate compiler-stage diagnostic](COMPILER_DIAGNOSTIC.md); the completed
prefix archive remains unchanged.

Job **22261944** reached its 330-minute allocation limit on 2026-12-25. The
subsequent summary correctly refused admission because `benchmark.json` was
missing. The supplied log shows deprecation warnings and a Slurm termination;
it does not show a numerical failure. Neither `probes/` nor `compiler_cache/`
existed in the inspected campaign. Accounting records 11:05:16 total CPU time
and 61,815,888 KiB peak RSS for the batch step (approximately 59 GiB). This is
host accounting, not a GPU-memory measurement or proof of an out-of-memory event.

These observations point toward startup or pre-compiler verification, but do
not identify a specific failed function, prove deadlock, or establish that more
benchmark time would solve the problem. Early verification stores most evidence
in memory, and a forced kill can prevent the final/exception evidence write.
Missing cache files also do not prove that no compilation-related CPU work began.

## What the focused diagnostic does

One fresh **30-minute, two-A100** SPORC allocation repeats startup and the exact
archived `verification.independent` entry point, with its original seven checks:
math, FP32/AMP native identity, FP32/AMP active gradients, execution boundaries
and failure handling. All fixtures, sizes, gradients, precision, tolerances and
cross-rank coordination stay as specified in the frozen source. The original
host sampler also runs during the checks. No numerical or deadline gate is
removed from the production benchmark.

The wrapper records per-rank stage begin/end/failure events, finer mathematical
subcases, and Python stacks every 60 seconds. A progress record is published
before entering a check. Progress, stack files and exception reports are
rank-local and do not require a peer collective to be healthy. Failed-rank
evidence therefore does not wait for a failed peer. Stack dumps contain source
locations, not tensor values or local-variable payloads.

This is a localization diagnostic, not a short production benchmark. It stops
before compiler qualification, ordinary training timing, dataset event loading,
restart qualification and production. A 30-minute timeout can still be useful:
the last active stage and repeated stacks survive. Completion of the prefix
does not establish complete benchmark correctness, memory or runtime admission.
No prefix result can be substituted for `benchmark.json`, and no production,
dispatch, continuation or evaluation job is submitted by this tool.

The failed archive remains byte-identical and is read-only. The new directory
contains only the diagnostic's own three frozen helpers, worker, request,
submission intent and diagnostic evidence. Full archived source inventory,
launch/preparation/input-quality identities and the actual source/environment
are checked. Dataset files are only examined by the original prepared-metadata
checks; no train/validation/test event payloads are opened. New diagnostic source
is independently hashed and frozen. Diagnostic storage has a 256-MiB bound
checked at phase transitions/publication, with a 4-GiB free-space reserve checked
before submission; stack output during a blocked call is bounded in duration by
the fixed 30-minute allocation. It does not consume the separate 960-hour
production-training allowance, but it does consume up to one A100 GPU-hour.

## Queue on sporcsubmit

Commit/push the three helpers, pull them on SPORC, and leave all existing jobs
alone. Use a fresh output; an existing or uncertain submission is never retried
automatically. The existing interpreter and pinned compiler are reused without
installation or module/environment changes. Preflight verifies frozen source and
prepared environment, storage and actual partition/account/QoS request feasibility.

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only

/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B \
  scripts/submit_part_ev_relational_prefix.py --mode submit \
  --campaign checkpoints/part_ev_relational_compiled_sporc/compiled_2a100_s101_40d_v1 \
  --output diagnostics/relational_compiled_prefix_22261944_v1
```

Replace `--mode submit` with `--mode plan` for a read-only request preview.
The single queued job is named **`evrel_prefix_diag`**. It requests one node,
one Slurm task, two A100s, eight CPUs and 128 GiB host memory. Its one-minute
termination warning is diagnostic-specific; the original full benchmark's
five-hour internal deadline, 5.5-hour allocation and admission remain unchanged.
Diagnostic **22239265** and other campaigns are not touched.

## Inspect evidence

Even after timeout, read these small per-rank summaries:

```bash
python3 - <<'PY'
import json
from pathlib import Path
p=Path('diagnostics/relational_compiled_prefix_22261944_v1')
for rank in (0,1):
    f=p/f'rank_{rank}_progress.json'
    if not f.exists():
        print({'rank':rank,'progress':'missing; inspect prefix stdout/stderr'})
        continue
    r=json.loads(f.read_text())
    print(json.dumps({'rank':rank,'active':r['active'],'last_events':r['events'][-8:]},indent=2))
PY

tail -n 100 diagnostics/relational_compiled_prefix_22261944_v1/rank_0_stacks.log
tail -n 100 diagnostics/relational_compiled_prefix_22261944_v1/rank_1_stacks.log
```

Interpret the stage and stack together. A rank inside a mathematical oracle is
different evidence from a rank waiting in a collective. A rank waiting for a
peer does not by itself identify which peer operation caused the wait. Repeated
stack locations show where Python was waiting; they are not a GPU execution
profile and cannot alone prove zero computational progress. If both prefix
results complete, the original stalled/slow stage remains unresolved beyond the
prefix and needs further targeted observation before another long rerun.

Local tests exercise immutable archive/bundle identities, exact wrapper results,
RNG preservation, stage/exception persistence, a real subprocess stack dump,
source restoration, Slurm resource requests, unknown-intent rejection and shell
syntax. They do not execute the remote A100 checks or establish the timeout's
root cause. Scientific architecture, full training and admission requirements
are unchanged.

Verified locally on 2026-12-25: 31 focused diagnostic tests plus 74 existing
controller/continuation/wrapper regressions passed (105 distinct cases). The
worker-controller cases use explicitly labelled CPU scaffolding, and the native
stack-watchdog test uses a separate Python process. No remote job was submitted
by these tests.
