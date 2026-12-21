# Shared-home cleanup for current JetClass work

The user authorized deleting material unnecessary for current jobs or the four
new SPORC candidates. This supersedes earlier retention preferences for retired
experiment payloads. It does not authorize damaging active/pending jobs or their
inputs. No deletion has yet been executed or observed in this chat.

The supplied live inventories show both controllers using the same 256-GiB Ceph
home, approximately 239G used / 18G available. `Fresh_check/checkpoints` occupies
61G; diagnostics occupy 752M. Directory figures overlap and are not reclaim
estimates. The SPORC sparse submission stopped before submission because it
required 20.250 GiB free and found 17.223 GiB.

SPORC currently runs scalar/vector `singlealloc1`, particle-field
`cooperativefix1`, and forest `pairviewfix1`, with their completion/evaluation/
report chains pending. Relational A100 diagnostic v3 is pending. Tigris also
queues the original three directions, all four new native directions, and two
relational GH200 chains. Pending work must remain protected as well as running
work. Future SPORC axial/sparse/mixed/reciprocal siblings and their original failed
snapshots remain necessary for diagnosis/rebenchmarking.

## First large deletion pass

The standalone [cleanup helper](../scripts/cleanup_sporc_inactive_payloads.py)
targets only historical checkpoint/array payloads under unneeded
`Fresh_check/checkpoints/part_*` families. It never deletes a directory. These
payloads include `.pt`, `.pth`, `.npz`, `.npy`, `.ckpt`, `.safetensors`, `.onnx`,
`.pkl` and `.pickle`, including obsolete selected weights, resume states,
predictions and debug fixtures. Removing them retires exact replay, reevaluation
and resume of those old experiments. Their source, configuration, JSON metrics,
reports and other metadata remain. A central preview and deletion journal record
which stored identities no longer have payloads available.

The whole scalar/vector, forest, particle-field/stem, relational, measurement
axial, sparse-code, mixed-orthogonal and reciprocal families remain protected on
both platforms, including sibling variants. The full layerwise reference family
`part_ev_layerwise_ddp` and its `part_ev_rejection_eval` comparison artifacts also
remain protected. The helper additionally:

- Requeries both live controllers and protects every queued job's family.
- Reads the actual pending diagnostic scripts and their metadata.
- Separates whole-family retention from runtime scan scope: only actual queued
  campaign roots, the four planned SPORC v1/v2 roots, and reference metadata are
  initial scan roots. Historical siblings are not automatically scanned.
- Follows concrete checkpoint paths in JSON, shell/configuration and Python
  path expressions. Python imports, bare package names, docstrings, default
  output-parent checks and frozen source inventories are not old-weight inputs.
  Real reader calls and absolute/relative/joined input paths remain protected.
- Follows upstream artifact metadata at its referenced campaign, not every
  historical source snapshot in that family. Source-tree paths stored in
  metadata protect the upstream family without activating its archived code.
  Explicit source-tree dependencies in actual queued/planned code still receive
  a code audit. Reference sources and old tests remain intact.
- Stops on unavailable controllers, unresolved job scripts, unreadable or
  unstable dependency text, ownership/filesystem/path errors or exceeded bounds.
- Opens no tensor, prediction or dataset payload. It never imports campaign code.
- Counts only singly linked regular payload files. Multiply linked files get no
  reclaim credit. Symlinks are never followed or removed.
- Saves an exact file list with inode, size, ownership and timestamps; apply
  repeats the current queue/dependency scan and rejects changed file sets.
- Validates the whole batch before deletion and every file immediately before
  unlinking, with an exclusive durable journal. An interrupted journal is not
  a successful completion and must not be blindly replayed.

No live source package, Git directory, dataset, environment, home cache,
diagnostic directory or non-checkpoint location is in this deletion scope.
No jobs are submitted, cancelled, resumed or modified. Admission limits and
recipes remain unchanged. The retired-payload batch has an explicit 80-GiB
upper bound; actual eligible and allocated sizes are reported by the preview.

## Execute the authorized pass

Direct agent SSH authentication is unavailable: the server requires the user's
key/keyboard-interactive/Duo authentication. This is an access limitation, not
a request for another cleanup authorization. Copy the new helper using the
user's authenticated local terminal, or synchronize the reviewed source file:

```powershell
scp .\scripts\cleanup_sporc_inactive_payloads.py "ryreu@sporcsubmit.rc.rit.edu:/home/ryreu/atlas/Fresh_check/scripts/"
```

On SPORC, first print and save a fresh **v3 preview**, so the corrected candidate
list and scan size can be inspected. The user's cleanup authorization already
stands; this is verification of actual targets, not another permission request.
Existing plans/journals are never overwritten.

```bash
cd /home/ryreu/atlas/Fresh_check
PY=/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python
"$PY" -B scripts/cleanup_sporc_inactive_payloads.py --version
PLAN="$PWD/diagnostics/inactive_payload_cleanup_20261221_v3.json"
"$PY" -B scripts/cleanup_sporc_inactive_payloads.py --preview "$PLAN"
```

Paste that summary for target review. After its actual candidate list is checked,
apply only the same exact preview; apply independently repeats both queue and
dependency checks and rejects a blocked, empty or changed file set:

```bash
"$PY" -B scripts/cleanup_sporc_inactive_payloads.py --apply-preview "$PLAN"
df -h "$HOME"
```

Record the apply result and free-space figure for verification. If blocked,
retain its reasons; do not bypass them or use a broad `rm -rf`.
Queues and storage can change while a plan is prepared. Avoid launching new
work against retired campaigns during this cleanup; a new live reference is
grounds to regenerate the preview, not disregard it.

This first pass handles the main removable payload area. A subsequent pass can
review unnecessary home caches, unused environments and leftovers using their
actual contents and live dependencies. Neither Conda's extracted package cache
nor a regenerable compiler cache is automatically unused by current work.

## Actual local checks

The new helper's synthetic tests cover protected planned/reference families,
both clusters and pending jobs, diagnostic and transitive references, payload
non-reading, metadata/source preservation, hard links, changed/forged plans,
wrong hosts and duplicate journals. The initial version passed **60 checks** but
missed the real source-name false-positive failure described below.

The **v2** suite additionally reproduced import/manifest false matches,
unrelated historical source scans, true reference inputs, Python path joins and
f-strings, root/relative-file metadata, genuine tensor hash maps, relative reader
inputs, scoped transitive roots, immediate bounded-scan abort and v1 rejection.
With Python 3.10 and both existing cleanup-tool suites: **77 passed, 3 skipped**
(9.54 seconds). The skips are local Windows symlink-privilege limitations. No
remote unlink, measured reclaimed space or successful Linux v3 execution is
claimed until the supplied commands return.

## First remote attempt: nothing deleted

The supplied `inactive_payload_cleanup_20261220_v1.json` summary reports
`ready_for_removal=false`, no eligible files and a two-GiB **text-scan** limit
error. The apply branch never ran, and `df` remained at 239G used / 18G available.
The scan limit was not two GiB of newly allocated disk storage.

The v1 implementation incorrectly treated any family name mentioned in a
checkpoint-using file as a data dependency. Source package declarations and
source-manifest entries therefore protected many unrelated historical families;
scanning all their old source snapshots amplified the mistake. Tests did not
cover that distinction. This was a cleanup-tool defect, not evidence that all
those historical payloads are needed by current jobs.

Version v2 corrects path matching and root selection rather than raising the
budget or bypassing the stop. It aborts once at the limit instead of emitting
repeated errors while continuing other scans. Its schema is
`sporc_inactive_payload_cleanup_v2`; it refuses to apply a v1 preview. Preserve
the old blocked preview as an audit record and use the new filename above.

## Second remote attempt and v3 correction, 2026-12-21

The saved v2 preview was created at `2026-12-21T03:18:08Z`, had zero eligible
bytes, and exhausted the same two-GiB read budget. Its 49 queued jobs were all
the current SPORC/Tigris pipelines or the relational diagnostic; the archived
Transport, workspace and triangles programs were not queued. The supplied tail
reports 146,350 scanned files. **No deletion occurred.**

The remaining defect was that a recorded upstream `.../source` path upgraded
that archive into an executing-program scan, even when it appeared only as
historical metadata. Archived whole-repository snapshots then exposed unrelated
tests and launchers, causing another unnecessary dependency expansion. V3 keeps
the entire upstream family and follows its declared input metadata, but does
not infer execution from that provenance. Actual code referencing an upstream
source implementation still receives the runtime code audit. Regression tests
cover both cases and an end-to-end reproduction using the real Transport
registry code. The read budget, queue checks and deletion safeguards are unchanged.

The repeated preview also raised `FileExistsError`: v2 did not overwrite the
already saved report. V3 detects an existing preview or deletion journal before
any queue query or expensive scan. `--version` identifies the deployed helper
without remote state access. V1/v2 previews cannot authorize a v3 deletion; keep
them as audit records and use the fresh v3 filename.

The first corrected v3 execution must be **preview only** for actual candidate
inspection. User authorization to delete unnecessary files remains in force;
no new approval is requested. Local v3 results and remaining remote uncertainty
are recorded below; remote reclaimed space remains unobserved.

Final local v3 verification with Python 3.10: **86 passed, 3 skipped**
(13.54 seconds). This includes the real Transport registry reproduction,
archived-source metadata without test/launcher activation, genuine upstream
weights, explicit live-code source dependencies and metadata-to-runtime
upgrades, immediate existing-preview/journal rejection, and a read-only version
check. Skips remain Windows symlink-privilege limitations. No Linux v3 preview
or deletion has yet been observed.
