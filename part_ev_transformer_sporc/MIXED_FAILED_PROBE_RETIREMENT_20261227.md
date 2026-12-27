# Failed mixed mass-v1 probe retirement

The user's December 27 SPORC inventory identifies 181 regular, singly linked
probe payloads in `part_ev_mixed_orthogonal_sporc/mixed_s101_geometry_mass_v1`,
occupying 3.875207424 GiB of allocated blocks. Both-cluster queue/runtime and
completed diagnostic-request inspection reported no live job, production
marker, external reference or inspection error. Failed benchmark-only launch,
summary and recorded submission metadata passed the existing reader.

The successful `mixed_s101_geometry_mass_v2` benchmark backs active mixed
production. Its raw admission evidence, production state, generations, selected
weights and eventual evaluation outputs must remain. Sparse/axial/reciprocal
evidence, diagnostics, datasets, caches, environments and other runs also remain.
The older whole-family cleanup protection and five-run retirement scope are
unchanged.

`scripts/retire_part_ev_failed_mixed_probes.py` implements a separate, fixed
scope: only tensor/array payloads underneath the exact failed v1 `probes`
directory. It requires the 181 audited files and a five-GiB logical ceiling.
No directories are removed. Logs, metadata, source and nested source payloads
stay. Removal permanently ends exact replay of this failed benchmark.

Preview and application repeat both cluster queries, runtime dependency
inspection and completed diagnostic-request references. Any live job, production
marker, reference, inspection error or multiply linked target blocks removal.
The failed-run metadata must still pass the original reader. Retained v2 launch,
campaign, complete benchmark and passing admission summary must form a consistent
source/science/hash chain. This metadata check does not rerun or alter numerical
admission and never opens v2 tensors. Ongoing v2 production writes are allowed
and cannot become cleanup targets.

A sealed preview records exact paths, ownership/type/device/link/size/timestamp
identities, allocated blocks and metadata hashes. Application demands unchanged
files and metadata, verifies every target before the first unlink and checks
each again immediately before unlinking. Paths outside this one failed probe
directory, symlinks, special files, source files and hardlinks are rejected.
The existing shared retirement lock prevents concurrent retirement helpers.
Each unlink has a durable intent/result journal; an existing or partial journal
blocks blind retries. No Slurm submission/cancellation or tensor/ROOT read occurs.

After pushing the local commit and pulling on SPORC:

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
PREVIEW="$PWD/diagnostics/mixed_failed_probe_retirement_20261227_v1.json"

python3 -B scripts/retire_part_ev_failed_mixed_probes.py --preview "$PREVIEW" &&
python3 -B scripts/retire_part_ev_failed_mixed_probes.py \
  --apply-preview "$PREVIEW" --reviewed

df -h "$HOME"
```

The second command executes only if the fresh preview is ready. Review any
blocking errors instead of bypassing them. Repeated/partial applications require
journal inspection; existing preview or journal files are never overwritten.
Distributed filesystem free-space accounting may lag, and concurrent production
writes can consume headroom. The fresh axial submission still checks its full
20.250-GiB requirement independently; no reserve or budget is reduced here.

Local tests use inert byte fixtures and fake queue rows. They verify the exact
scope, active-v2/source/metadata/dataset preservation without opening payloads,
fresh job/runtime/diagnostic references, incomplete accounting, changed files,
hardlinks, successful successor bindings, unknown submissions, wrong previews,
partial unlink journals and concurrent helper rejection. Actual SPORC deletion
and reclaimed free space are established only by the user-run application.

All 27 new cleanup checks and 23 original retirement regressions passed locally.
Python 3.10 grammar and the standard-library-only version entry point passed.
