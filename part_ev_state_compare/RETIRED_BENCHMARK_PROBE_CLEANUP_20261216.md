# First storage cleanup: retired benchmark tensor fixtures

The supplied directory inventory identifies roughly **10 GiB of candidate probe
storage** in 13 superseded benchmark campaigns. This is a rounded upper estimate
from `du`, not a promise of recovered bytes. The actual preview counts only
eligible files and reports both logical and allocated sizes. Only three files
exceeded 100 MiB individually; most of the space is spread across smaller files.

The [research findings](RECENT_EXPERIMENT_RESULTS_20261216.md), full metadata
bundle and both controller snapshots are already preserved locally. The Conda
download-archive preview found no removable archives. This batch targets obsolete
debug fixtures, not completed scientific evaluation artifacts or ongoing runs.

| Retired probe group | Candidate storage from rounded `du` output |
| --- | ---: |
| Scalar/vector: old Tigris `restartproof1`, SPORC `restartv3`, `logpathfix1`, `timingfix1`, `observerfix1` | About 4.1 GiB |
| Original SPORC frontier `frames`, `grammar`, `manybody`, `template` with suffix `20261207T205623Z` | About 4.0 GiB |
| Original particle-field SPORC `gradfix1` and `logpathfix1` | About 1.0 GiB |
| Original origin-tracking SPORC `origin_20261208T041126Z` | About 0.66 GiB |
| Old workspace SPORC `sporc_20261124T025121Z` | About 0.57 GiB |

The [helper](../scripts/cleanup_retired_part_ev_probes.py) has a fixed allowlist of
these 13 campaign names. It considers only regular, singly linked `.pt`, `.pth`,
`.npz` and `.npy` files under their `probes` subdirectories. It never removes a
directory. All JSON, reports, source snapshots, production/resume/selected
checkpoint files outside those retired probes, datasets and environments remain.
No active proof bank is a cleanup candidate. The same names with repaired or
current suffixes are separate campaigns and remain protected.

The [receipt](../scripts/cleanup_retired_part_ev_probes_receipt.json) binds 88
retained metadata-file hashes to the locally verified v2 history. A preview
verifies those current metadata files, checks both current user queues, and scans
the relevant frozen source files for references to the retired campaign names.
Referenced or changed campaigns are kept. Queue/source review errors block
removal. The preview records the exact candidate file set and filesystem
identities; actual removal recomputes the checks and rejects a changed preview.
Every eligible file is checked before any is removed, then checked again just
before unlinking. An exclusive journal is created before removal begins.

The Slurm client queries one named cluster at a time, with one bounded request
per cluster. Cross-cluster lookup requires working Slurm accounting/controller
connectivity; an unavailable query is an explicit blocking error, not permission
to rely on stale snapshots. See [SchedMD's `squeue` documentation](https://slurm.schedmd.com/squeue.html).

## Run the preview

From local Windows PowerShell in `Fresh_check`, transfer both new files:

```powershell
scp .\scripts\cleanup_retired_part_ev_probes.py .\scripts\cleanup_retired_part_ev_probes_receipt.json "ryreu@tigris.rc.rit.edu:/home/ryreu/atlas/Fresh_check/scripts/"
```

Then on Tigris:

```bash
cd /home/ryreu/atlas/Fresh_check
/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python -B \
  scripts/cleanup_retired_part_ev_probes.py \
  --preview diagnostics/retired_probe_cleanup_preview_20261216_v1.json
```

This writes a new preview and deletes nothing. Existing reports are not
overwritten. Review its eligible campaigns, `kept` reasons, any source references,
blocking errors and measured byte totals. A zero-file or blocked preview cannot
authorize removal. If scope or file identities change, create a new preview.

## Apply only the reviewed preview

After reviewing that exact successful preview, the corresponding command is:

```bash
cd /home/ryreu/atlas/Fresh_check
/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python -B \
  scripts/cleanup_retired_part_ev_probes.py \
  --apply-preview diagnostics/retired_probe_cleanup_preview_20261216_v1.json
df -h /home/ryreu
```

No removal has been executed by the agent. The apply command permanently removes
only unchanged reviewed fixture files and writes
`retired_probe_cleanup_preview_20261216_v1.applied.jsonl`. It does not submit,
cancel, modify or resume any job, or change any admission rule. There is no bypass
flag for queue, dependency, metadata, path or identity checks.

**Consequence:** exact replay of those old debug benchmarks is retired when their
tensor fixtures are removed. Their retained JSON may still reference deleted
fixture arrays. Such old evidence must not subsequently be presented as a fully
reconstructable admission proof; the unchanged controllers should reject it.
The current pipelines' complete raw proof banks, source and continuation state
remain protected, as do the original reference, unresolved support/triangle
evaluations and running SPORC grammar campaign. Selected scientific checkpoints
and validation predictions are outside this batch.

After successful removal, download the preview and applied journal alongside the
local research backup so the exact removed-file list remains documented.

## Remote preview reviewed, 2026-12-17

The user supplied the successful summary for
`diagnostics/retired_probe_cleanup_preview_20261216_v1.json`: all 13 listed
campaigns are eligible, with **540 tensor/array fixture files**, **10,875,049,784
logical bytes** and **10,875,206,144 allocated bytes** (about **10.13 GiB**).
`kept`, `source_references` and `blocking_errors` were empty, and
`ready_for_removal` was true. No deletion had occurred in that preview.

The corresponding `--apply-preview` command above is the next authorized action.
It reconstructs the gates and exact file identities before removal; this review
does not authorize adding files or bypassing a failed recheck. Actual removal
and reclaimed filesystem space remain unobserved until the apply output and
journal are received. A local directory has been prepared at
`C:\Users\22rya\ComputerScience\CERN\research_metadata\cleanup_20261217` for the
preview and applied journal.
