# Retiring failed reciprocal FP32 v1/v2 probe payloads

The user's December 29 SPORC audit found these two failed, benchmark-only runs:

| Run under `checkpoints/part_ev_reciprocal_v2_fp32_sporc` | Payload files | Allocated GiB |
| --- | ---: | ---: |
| `reciprocal_v2_fp32_s101_v1` | 479 | 2.987362862 |
| `reciprocal_v2_fp32_s101_v2` | 514 | 3.123052597 |

The total is 993 files and approximately 6.1104 GiB. Both runs had no live jobs,
production markers, external references or inspection errors. Failed benchmark
metadata verified. The audit included both cluster queues, diagnostic requests
and prospective v3/v4 snapshots. Free space was 17.09 GiB at that inspection;
concurrent writes and delayed filesystem accounting can change it. Conda's
package cache dry-runs reported zero remaining reclaimable space.

`scripts/retire_part_ev_fp32_failed_probes.py` permits only payload files under
these exact two runs' `probes` directories. Source, metadata, logs and directories
remain. All v3/v4 files, diagnostics, production/restart/selected weights,
environments and datasets remain outside its removal scope. This permanently
retires exact raw replay of the failed v1/v2 benchmarks.

The helper requires the audited per-run file counts and an eight-GiB logical
ceiling. It authenticates sealed launch/campaign/benchmark bindings, failed
summary and recorded benchmark-only submission journals. It checks canonical
paths, ownership, filesystem, regular-file type, link count, size and file
identities. It does not deserialize tensors, import Torch or read payload
contents. Changes between preview and application block removal.

The retained v3 benchmark is job 22270092, which failed at the quota guard after
its candidate training timing. It is preserved investigation evidence, not a
successful or admitted benchmark. Its metadata bindings and frozen source
manifest must verify, and its retained probe identities must remain unchanged.
No timing results are combined and no admission policy or storage budget changes.

Every preview and application freshly checks both cluster queues, runtime
dependencies and diagnostic requests. The v3/v4 snapshots and current reciprocal
source are inspected even when unqueued. Live jobs, production markers, external
references, missing controllers or inspection errors block removal. The generic
inactive-family cleanup also gains whole-family protection for reciprocal FP32,
axial-half and relational-compiled, including prospective unqueued runs.

Application compares a fresh inventory with the sealed preview, validates all
targets before the first unlink, and rechecks each immediately before removal.
It shares the superseded-probe retirement lock and durably journals unlink
intent and result. Existing or partial journals block blind retries. It never
recursively removes directories or changes jobs.

Push the local commit, then run on SPORC:

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
PREVIEW="$PWD/diagnostics/fp32_failed_probe_retirement_20261229_v1.json"
python3 -B scripts/retire_part_ev_fp32_failed_probes.py --preview "$PREVIEW" &&
python3 -B scripts/retire_part_ev_fp32_failed_probes.py \
  --apply-preview "$PREVIEW" --reviewed
df -h "$HOME"
```

The second command runs only after a ready preview. Any blocker requires
inspection; there is no bypass. Remote removal has not been performed locally.

Local validation: 91 tests passed and one existing Windows symlink test skipped.
Tests use inert byte fixtures and fake queues, including a full 993-file removal
and byte-for-byte preservation of every other file. They cover live/prospective
references, unavailable controllers, changed metadata/source/files, hardlinks,
scope escapes, duplicate previews, locks, interrupted unlinks and retry guards.
