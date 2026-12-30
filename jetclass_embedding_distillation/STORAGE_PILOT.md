# JetClass distillation storage pilot

This is a storage experiment for the [13-fit campaign](../part_ev_state_compare/JETCLASS_EMBEDDING_DISTILLATION_CAMPAIGN_PLAN.md). It uses synthetic 128-dimensional FP32 targets. It reads no JetClass data, creates no training checkpoints and runs no model. See the [campaign runbook](README.md) for the implementation and live checks.

**Decision for implementation, 29 December 2026.** Use shared scratch with packed teacher banks and two host buffers per active teacher and rank. Keep job-local staging as a fallback if contention causes measurable stalls. Keep RAM residency as a benchmark control. Avoid an up-front copy of the entire bank on each allocation by default. The real two-A100 comparison will determine whether this meets the runtime target.

## What we know on SPORC

The user checked `sporcsubmit` on 29 December 2026. These are snapshots.

| Location | Observation | Consequence |
|---|---|---|
| Home | Ceph, 256 GiB total, 24 GiB available | Budget at most 8 GiB across all concurrent fits, including temporary checkpoint writes. Recheck free space before use. |
| `/scratch` | Symlink to `/.autofs/scratch`, separate Ceph mount, 21–22 TiB available on the shared filesystem | A 4 KiB write, flush, fsync and readback passed. There was no personal subdirectory yet. Shared free space gives no guaranteed personal allowance. |
| `/tmp` | XFS, 1,489.65 GiB available on compute node `skl-a-20`, distinct device | Check backing and space inside each allocation before staging. |
| Tier 3 | 34 A100 nodes in the inventory, 36 CPUs each. One reported 340000 MiB, 33 reported 380000 MiB. | These are node totals. Use the actual Slurm allocation for memory limits. |

The [RIT storage guide](https://research-computing.git-pages.rit.edu/docs/storage_tutorial.html) describes shared temporary scratch with periodic cleanup and job-local temporary space removed at job end. Confirm any applicable user limits and cross-job retention rules before a bulk export. Treat every scratch file as replaceable. Avoid a second copy of the dataset or environment.

## CPU measurements

The user ran job **22273082** on `skl-a-01` and supplied its output. Slurm reported COMPLETED in 2m 59s with batch MaxRSS 9.71 GiB. The process reported peak RSS 4.87 GiB. These are different measurements of the whole pilot, including the five-window RAM control. Checksums passed and shuffled samples agreed.

| Strategy | First verified window | Slowest subsequent verified window | Required time per preceding update to hide subsequent I/O | Gather per update |
|---|---:|---:|---:|---:|
| Per file, first pass | 32.713 s | 1.376 s | 0.7054 ms | 0.0774 ms |
| Per file, repeat | 1.432 s | 1.451 s | 0.7431 ms | 0.0884 ms |
| Packed scratch, first pass | 1.554 s | 1.760 s | 0.9022 ms | 0.0789 ms |
| Packed scratch, repeat | 1.398 s | 1.393 s | 0.7130 ms | 0.0863 ms |
| RAM control | 6.660 s to preload all five windows | — | — | 0.0859 ms |

Packing reduced the observed first-window delay by about 21×. Later windows did not consistently favor packing. The per-file test reads adjacent slices and may benefit from filesystem read-ahead. The first packed read took 393 ms before SHA-256 verification and 1.554 s including verification. Keep the integrity check on the background reader. The first job reported XFS twice for `/tmp` and skipped staging. The updated parser accepts repeated identical types and still declines ambiguous mixed mounts.

The user ran the follow-up **22273164** on `skl-a-20`. Slurm reported COMPLETED in 1m 23s with batch MaxRSS 11.61 GiB. Process peak RSS was 4.87 GiB. This job confirmed sufficient distinct XFS storage, staged the same 5,120,000,000-byte sample in 4.4171 s, verified every payload hash and reproduced the sampled shuffled identities.

| Strategy | First verified window | Slowest subsequent verified window | Required time per preceding update to hide subsequent I/O | Gather per update |
|---|---:|---:|---:|---:|
| Packed scratch, first pass | 1.622 s | 1.821 s | 0.9325 ms | 0.1257 ms |
| Packed scratch, repeat | 1.444 s | 1.457 s | 0.7465 ms | 0.1259 ms |
| RAM control | 6.951 s to preload all five windows | — | — | 0.1120 ms |
| Packed job-local XFS, first pass after staging | 1.614 s | 1.683 s | 0.8619 ms | 0.1190 ms |
| Packed job-local XFS, repeat | 1.370 s | 1.386 s | 0.7103 ms | 0.1275 ms |

The slowest subsequent packed scratch load across both jobs was 1.821 s. At an illustrative 20 ms per global update, a typical window gives the background reader 39.06 s. The observed 0.138 s improvement to the slowest subsequent read with XFS has little value when both loads fit within that window. Scaling the sample by 20 gives approximately 88 s to stage two full banks or 139 s to preload and verify them in RAM on the second node. Those are rough projections from a small sample with possible cache effects. The production bank size and sustained concurrent access were not tested.

## Selected design

Use one reusable, immutable bank per teacher on shared scratch if the account permits it. Read the current and next window into host memory. Carry the same canonical file and entry keys through the actual Weaver permutation for all strategies. One bank is 47.68 GiB, two are 95.37 GiB and three are 143.05 GiB before labels and metadata. An individual student reads at most two.

The alternate packing in this pilot groups one teacher's data by **rank and actual entry range**, then by canonical file and entry. The existing file-per-shard format remains the reference. For a two-teacher window across both ranks, this reduces 2,000 small file reads to four contiguous reads. Both formats have the same payload size. Only retain the chosen format for production. A packed bank would need a manifest binding the file set, rank partition, offsets, integer bounds, labels and checksums. Preserve the per-source provenance from the campaign plan. Repack only with an independently verified key mapping.

The native [loader](../part_ev_fullscale/data.py) has one train worker per rank and uses synchronous Weaver reads. Keep its RNG and sample stream intact. Prefetch only target bytes on a separate reader and use the actual loader keys to gather them. The pilot reproduces successive floating-point increments by 0.01 and truncation on files of 100,000 entries. Windows 10 and 14 (zero-based) contain 999 and 1,001 rows per file. A fixed 1,000-row offset formula would misalign data.

| Quantity for two banks | Approximate requirement |
|---|---:|
| Per 512-jet global update | 0.5 MiB |
| One typical window across both ranks | 0.954 GiB |
| Current plus next window, payload only | 1.91 GiB |
| Full preload, partitioned once across both ranks | 95.37 GiB |
| At 10 / 20 / 50 ms per step | 50 / 25 / 10 MiB/s sustained, per job |

Graph preparation is separate. At 63 splits per jet across 105M training and validation jets, raw FP64 trees need about 272 GiB and normalized FP32 trees about 149 GiB. Measure the split distribution on TRAIN, budget the actual simultaneous phase peak including bank export, and convert validated shards incrementally. Students consume G embeddings only. Keep selected weights, frozen moments, code identity, manifests and replay evidence in durable storage. A missing cache requires verified regeneration or a pause before resume.

## Run the pilot

Local checks from the Fresh_check root use the existing environment.

```powershell
.\.venv\Scripts\python.exe -B jetclass_embedding_distillation\storage_probe.py --local
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests\test_jetclass_storage_probe.py
```

The cluster pilot requests one CPU-only tier3 job with four CPUs, 24 GiB and a 20-minute ceiling. It uses the existing SPORC interpreter. Pick one submission route.

1. From local PowerShell in Fresh_check, copy the standalone job with the following command. Paste the result into an existing SPORC shell in a writable directory. Executing the pasted command submits the job.

   ```powershell
   .\.venv\Scripts\python.exe -B jetclass_embedding_distillation\storage_probe.py --print-job | Set-Clipboard
   ```

2. If the source is already on SPORC, submit directly from the remote Fresh_check root.

   ```bash
   sbatch jetclass_embedding_distillation/storage_probe.py --sporc
   ```

Read `jc-storage-<jobid>.out` in the submission directory. The job uses five adjacent full-width fetches, 500 files per simulated rank and two banks. Each layout uses 4.77 GiB of synthetic scratch data. The layouts run sequentially. Staging uses up to another 4.77 GiB on disk-backed job-local storage when available. Temporary directories are private and removed on normal exit or a handled exception. A hard kill can leave a directory behind. Check its exact logged path and ownership before any cleanup.

Append `--packed-only` to the Python arguments for a shorter comparison of packed scratch, RAM and job-local staging. It skips the per-file layout.

## Interpret the results

- Require the final `complete` record. Each read checks SHA-256 against generated data. Sampled shuffled identity tags must agree across strategies. This does not qualify the real Weaver adapter.
- Compare first and repeat reads. The probe requests file-specific eviction where supported. Filesystem and server caches may remain warm. No global cache is flushed.
- `max_prefetch_needed_ms_per_step` is the slowest verified next-window load divided by the preceding window's update count. For example, a two-second load over 1,953 updates needs about 1.02 ms per update to hide it. Compare against actual student step times under concurrent load. Initial fetch, contention, gather time and any restart still matter.
- `unpaced_wait_after_first_s` is a stress test with no simulated GPU delay. `sample_ram` preloads five windows. Its timing excludes real 95 GiB residency, DDP, ROOT, PCIe and GPU execution. Check Slurm peak memory separately.
- Prefer scratch prefetch if it keeps up. If tail stalls matter, compare staging and full preload including their up-front cost on every segment. The final target is under 2% extra end-to-end time against identical RAM-resident distillation on matched A100 runs. Include startup, restarts, validation, concurrency and measured memory. Avoid choosing from a single warm read.
