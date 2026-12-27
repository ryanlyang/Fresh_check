# Retiring the superseded axial speed diagnostic's raw tensors

The user requested more cleanup after the new axial-half benchmark wrote about
4.4 GiB. On December 27, they removed 12 verified completed-run `last.pt` files
(0.387 GiB), preserving selected models and results. This cleanup is complete;
those files are not further reclaim candidates.

Their fresh SPORC read-only audit of
`diagnostics/axial_checkpoint_health_a100_20261223_v1` reported no live jobs,
external runtime/request references or inspection errors. Its sealed report is
complete, `diagnostic_passed=true`, `authorizes_training=false`, job 22258542.
The directory occupies roughly 3.6 GiB; that includes retained JSON traces and
metadata, so it is not the exact proposed reclaim amount.

`scripts/retire_part_ev_axial_speed_raw.py` allows only `.pt` files underneath
that exact diagnostic's `results` directory which are listed in its completed
report. It requires the declared and actual tensor sets to match, rejects
conflicting/path-escaping/unreported references and enforces 512-file / 4-GiB
ceilings. It hashes the exact raw bytes under the existing per-packet bound,
checks canonical ownership/device/type/link/size/time identities, and never
deserializes tensors or imports Torch. JSON reports and profiler traces, frozen
source/base metadata, logs and directories remain.

The original standard-library readers independently verify both this diagnostic
and the retained `axial_recompute_memory_a100_20261226_v2` copied source/base
metadata. Reader byte identities must match the frozen manifests. Both complete,
passing diagnostic reports must match their recorded jobs and submission intent;
the newer one must retain selected `half` execution and the same base benchmark.
The helper verifies every newer tensor's bytes through its phase metadata graph.
This preserves evidence, without rerunning numerical qualification or changing
admission. All newer memory readbacks and half-benchmark proofs remain intact.

After hashing, each preview/application freshly queries both cluster queues,
follows the existing runtime dependencies and examines completed diagnostic
requests. It explicitly includes the prospective half benchmark and retained
memory diagnostic even when unqueued. Live jobs, references, inspection errors,
production markers, missing/changed/new/hardlinked tensors, changed metadata or
incomplete retained evidence block deletion.

A sealed preview binds exact file identities, hashes and both evidence graphs.
Application compares a fresh preview and checks every target before the first
unlink and each identity again before its own unlink. It shares the existing
retirement process lock and durably journals unlink intent/results. Existing or
partial journals block blind retries. No recursive removal or Slurm mutation
occurs, and no candidate campaign, environment, cache or dataset is a target.

After pushing the local commit and pulling on SPORC:

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
PREVIEW="$PWD/diagnostics/axial_speed_raw_retirement_20261227_v1.json"
python3 -B scripts/retire_part_ev_axial_speed_raw.py --preview "$PREVIEW" &&
python3 -B scripts/retire_part_ev_axial_speed_raw.py \
  --apply-preview "$PREVIEW" --reviewed
df -h "$HOME"
```

The preview prints the actual eligible count and allocated GiB. Hashing several
GiB may take a little time. Stop on blockers; no bypass or automatic partial
recovery is provided. Filesystem free-space accounting may lag behind removal.

The consequence is permanent retirement of tensor replay/independent raw review
for diagnostic 22258542. Its saved measurements, qualification findings, reports
and JSON profiler traces are retained. The newer diagnostic remains fully
replayable. No other diagnostic's retention policy or scientific gate changes.

Local tests use actual original protocol readers against inert byte fixtures,
with fake queues. They cover exact scope/preservation, matching source/base and
raw graphs, jobs queued after hashing, references from active/prospective work,
wrong metadata or selectors, unavailable controllers, hardlinks, corrupt or
unreported tensors, locks, wrong/duplicate previews and interrupted unlinks.
Actual remote removal and reclaimed space require the user-run application.

All 37 distinct cleanup tests passed locally, including real original readers
and the final queue-after-hashing application path. Python 3.10 grammar and the
standard-library-only version/import entry points passed.
