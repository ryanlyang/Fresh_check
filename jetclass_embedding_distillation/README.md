# JetClass embedding distillation on SPORC

This package implements the [13-fit campaign](../part_ev_state_compare/JETCLASS_EMBEDDING_DISTILLATION_CAMPAIGN_PLAN.md). The primary estimate is **P1 minus P0 in accuracy percentage points on all 5M validation jets**. Report every student and every QCD operating point, including regressions. This is a one-seed development study. Keep the independent test set closed.

**Start here.** `plan` is local. `ship` copies the frozen source and calls `check` on SPORC. Both paths stop before real submission. `qualify --reviewed` is the first command that submits work. It stops after the five qualification tasks. A separate `release --reviewed` enables the remaining 57 tasks, subject to their own benchmark decisions.

## Continue after replay 22274546 · 31 December 2026

**Qualification completed.** SPORC reported successful [replay and review](#qualification-results--31-december-2026) for `798f4b9c8eb0e4f6`. The recovery steps below are the record of that launch. Do not submit qualification again for this release.

Use this section for the three completed jobs in `005c3d11c368f934`. [The diagnostic results](#a100-parity-results--31-december-2026) explain the isolated warm-up in release `798f4b9c8eb0e4f6`. The new release keeps all original exact comparisons. A regular retry of the original release would run its cold comparison again.

**Check only.** From local PowerShell copy the command below and paste the resulting clipboard into the authenticated SPORC shell. The helper checks the new transfer and inspects the previous run. It submits no jobs.

```powershell
Set-Location C:\Users\22rya\ComputerScience\CERN\Fresh_check
.\.venv\Scripts\python.exe -B .\scripts\jetclass_sporc_preflight.py --reuse-from 005c3d11c368f934 | Set-Clipboard
```

Expect release `798f4b9c8eb0e4f6`, `Confirmed failed replay 22274546` via Slurm `Comment` or `SubmitLine`, `Verified jobs` with 62 replay inputs, and `SPORC preflight passed. No jobs submitted.` The 62 files comprise two evidence records, 13 sets of selected weights with their two receipts each, one validation tree manifest and 20 validation tree files. The count is independent of the number of scheduled tasks.

If the check stops, leave both releases in place and capture the output starting at `Verified ... bytes`. Omit the encoded archive. For an accounting error, inspect the job with this read-only command.

`sacct -X -n -P -j 22274546 --format=JobIDRaw,User,JobName%128,Account,Partition,State,ExitCode,Comment%128,SubmitLine%8192`

**Submit qualification only after a successful check.** Use this block once at the SPORC prompt. It repeats the checks, takes a private scratch snapshot, checks its contents, then requests the one-A100 replay. Successful replay allows the CPU review to run. Use `jc_campaign status` for updates. If a new launch exists, inspect it before taking further action.

```bash
JC=/home/ryreu/atlas/Fresh_check/checkpoints/jetclass_embedding_distillation/jc-798f4b9c8eb0e4f6
jc_campaign() (
  set -eu
  umask 077
  cd "$JC/source"
  unset PYTHONHOME PYTHONPATH
  export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
  envdir=/home/ryreu/miniconda3/envs/part_ev_screen_sporc
  export PATH="$envdir/bin:$PATH" LD_LIBRARY_PATH="$envdir/lib:${LD_LIBRARY_PATH:-}"
  "$envdir/bin/python" -B -m jetclass_embedding_distillation "$@" --output "$JC"
)
jc_campaign qualify --reviewed --expected 798f4b9c8eb0e4f6 --reuse-from 005c3d11c368f934 && jc_campaign status
```

The [continuation code](continuation.py) accepts only the audited source pair, the exact original Slurm jobs and the same scientific settings, data root and software environment. It checks the old launch and receipt chain, live ROOT membership, sizes and timestamps, worker selections, validation tree hashes and GPU shape evidence. It reuses the previously recorded whole-file ROOT hashes. The original directory remains intact. New receipts identify their origins. The miniature retains its old ID on scratch, and production has a new independent ID. No previous evaluation, optimizer state or production permission carries over. An incompatible or missing parent stops recovery before submission.

## Transfer and check without submitting

The general procedure below starts a fresh campaign. For the December 31 recovery, use the continuation instructions above.

### Using an existing authenticated SPORC shell

If you already have the `ryreu@sporcsubmit` Bash prompt open, the [clipboard helper](../scripts/jetclass_sporc_preflight.py) lets you check the release from that session. Choose one transfer method. An existing verified copy can simply run `check` again.

```powershell
Set-Location C:\Users\22rya\ComputerScience\CERN\Fresh_check
.\.venv\Scripts\python.exe -B .\scripts\jetclass_sporc_preflight.py | Set-Clipboard
```

Paste once at the remote Bash prompt and press Enter. The clipboard includes approximately 380 KiB of base64 text containing the source archive. Allow time for the whole paste. If the last line beginning `JC_PREFLIGHT_` is missing and the shell is waiting for more input, press Ctrl+C and use the streaming transfer below. The receiver checks the host, user, byte count and SHA-256 before starting the same staging command as `ship`. It uses the standard library of the login node's Python 3 and performs the actual check with the existing campaign interpreter. The helper runs in a subprocess and leaves the original shell's directory and environment unchanged.

### Streaming over a new SSH login

Run in Windows PowerShell. The absolute working directory also works when starting inside the local lgatr checkout.

```powershell
Set-Location C:\Users\22rya\ComputerScience\CERN\Fresh_check
.\.venv\Scripts\python.exe -B -m jetclass_embedding_distillation plan
.\.venv\Scripts\python.exe -B -m jetclass_embedding_distillation ship
```

Use the terminal for RIT login and Duo. The transfer uses the verified host key for `ryreu@sporcsubmit.rc.rit.edu`. It streams a small gzip archive to a new private release under `/home/ryreu/atlas/Fresh_check/checkpoints/jetclass_embedding_distillation/jc-<release>`. A repeat transfer verifies the existing copy. It leaves previous runs, environments and the working tree alone. For a local archive use `bundle --output <new-file.tar.gz>` instead of `ship`.

The 16-character release ID comes from the ordered paths and file hashes, including the native code, JetClass YAML, scheduler script and pinned wheels. The source archive excludes caches, documentation, credentials, existing checkpoints, datasets and unrelated experiments. Preserve the exact transfer bytes. Use `-B` to avoid extra files in the verified source tree.

### Checking the staged release

In the existing SPORC shell, set `JC` to the exact **output** printed by the local plan. The example below uses the verified local build. Use the actual release ID each time the code changes.

```bash
JC=/home/ryreu/atlas/Fresh_check/checkpoints/jetclass_embedding_distillation/jc-798f4b9c8eb0e4f6
jc_campaign() (
  set -eu
  umask 077
  cd "$JC/source"
  unset PYTHONHOME PYTHONPATH
  export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
  envdir=/home/ryreu/miniconda3/envs/part_ev_screen_sporc
  export PATH="$envdir/bin:$PATH" LD_LIBRARY_PATH="$envdir/lib:${LD_LIBRARY_PATH:-}"
  "$envdir/bin/python" -B -m jetclass_embedding_distillation "$@" --output "$JC"
)
jc_campaign check --expected 798f4b9c8eb0e4f6
```

Expect `SPORC preflight passed. No jobs submitted.` Inspect the reported output, scratch, package versions, account, QoS, wall limit and eligible nodes. Preflight verifies the SPORC interpreter, CUDA build and NCCL support, Weaver source, model construction, file membership and storage. It runs `sbatch --test-only` once per distinct allocation shape. The offline `plan --json` prints every task with test-only requests. Production duration in this display is illustrative. Dispatch uses fresh measurements and Slurm limits.

If an association has multiple defaults, use the eligible `--qos NAME` for both `check` and `qualify`. The defaults are account `reu-aisocial`, partition `tier3` and data root `/home/ryreu/atlas/datasets/JetClass`. Supply a changed `--account` or `--data` on both commands. Use a fresh output directory if the same code already has a launch. Never edit a frozen release or move a running chain.

### If the terminal cannot prompt for Duo while streaming

Use this alternative only for a fresh destination. If a transfer already created `source`, use the existing directory and rerun the check above. The commands below are for the named release only. In local PowerShell check `plan` first, then send the archive through ordinary interactive SCP.

```powershell
$archive = "jetclass-798f4b9c8eb0e4f6.tar.gz"
.\.venv\Scripts\python.exe -B -m jetclass_embedding_distillation bundle --output $archive
scp $archive ryreu@sporcsubmit.rc.rit.edu:~/
```

In the existing SPORC shell, set `JC` as above. Extract to a new private directory and verify the expected release. The guard prevents extracting over an existing source tree.

```bash
umask 077
mkdir -p "$JC" && mkdir "$JC/source" &&
  tar -xzf "$HOME/jetclass-798f4b9c8eb0e4f6.tar.gz" -C "$JC/source" &&
  cd "$JC/source" &&
  PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  /home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python -B \
  -m jetclass_embedding_distillation check --output "$JC" --expected 798f4b9c8eb0e4f6
```

## Fit registry

| Fit | Backbone | TRAIN targets at peak | Seed |
|---|---|---|---:|
| G | T02 with JetClass C/A trees | CE only | 404 |
| P | Native ParT | CE only | 404 |
| S | Full layerwise LW State-EV | CE only | 404 |
| P0 | Native ParT | CE only | 101 |
| P1 | Native ParT | 10 G | 101 |
| P2 | Native ParT | 10 P | 101 |
| P3 | Native ParT | 10 S | 101 |
| L0 | L-GATr-slim | CE only | 101 |
| L1 | L-GATr-slim | 10 P | 101 |
| L2 | L-GATr-slim | 10 G | 101 |
| L3 | L-GATr-slim | 5 G + 5 P | 101 |
| L4 | L-GATr-slim | 10 S | 101 |
| L5 | L-GATr-slim | 5 G + 5 S | 101 |

All fits start from scratch. [The specification](campaign_spec.json) and [independent checks](spec.py) bind classes, target sets, coefficients, seeds and clock. Each student predicts a standardized 128-vector per teacher via an independent linear → GELU → linear head. A deterministic seed derived from family, student seed and teacher initializes each head without changing the native RNG stream. ParT uses its 128-dimensional classifier input. Slim uses the 96 global scalars before the final projection. Teacher labels, targets and heads are absent from deployed students.

- Loss is ten-class CE plus each head's mean FP32 Smooth L1 with beta 1, weighted by its peak times `min(1, attempt / 200000)`. The first attempt is 1. Baselines and teachers use only CE.
- Each fit has 1,000,000 attempted global updates of 512 jets, two local batches of 256, the native Ranger schedule and 50 checks every 20,000 attempts. A synchronized AMP skip advances the schedule. Lookahead advances only on a successful update. The trimmer and RNG advance with actual forwards.
- One persistent training worker per rank and two persistent rank-zero validation workers consume the pinned Weaver stream. Validation uses the unwrapped model with frozen statistics and 2,500 batches of 512 per check. The earliest maximum correct count wins. Each selected model is reloaded without training heads and evaluated on the complete finite validation split.
- G uses FP32 and globally weighted BN on compact edge and node populations. The other fits use FP16 autocast with FP32 CE and regression. Validation and export are FP32. TF32 is disabled. Native BN uses SyncBatchNorm on both ranks.
- The wheel overlay in [slim.py](slim.py) checks exact hashes for lgatr 1.4.4, einops 0.8.1 and opt_einsum 3.4.0. These are unmodified pure-Python wheels with their distribution metadata and licenses. The process imports them directly. No environment installation or second environment is needed for the default adapter.
- The default Slim backend uses the pinned packed core with PyTorch SDPA on independent, masked per-jet attention segments. This avoids requiring a matching xFormers binary. The final two vector-only MLP weights and zero-width final vector projection remain in the native state and are excluded from optimization. Eager SDPA and the chosen backend are compared with the unmodified per-jet core. If qualifying xFormers or compilation, set `--backend xformers` and/or `--compile` consistently on `check` and `qualify` before launching. All six L rows share that choice. No automatic backend fallback is allowed.

## Qualification and production

The following commands **submit real jobs**. Use them only when the corresponding stage has been authorized. Do not run the batch script by hand.

```bash
jc_campaign qualify --reviewed --expected 798f4b9c8eb0e4f6 && jc_campaign status
```

For known maintenance add one or more `--maintenance 'START/END'` options to `check` and `qualify` using offset-aware ISO timestamps. Include `--compare-stage` on both if the storage comparison should also time job-local XFS. The default measures packed scratch and RAM for each distilled row.

| Qualification task | Allocation | Completion evidence |
|---|---|---|
| prepare | 8 CPUs, 96 GiB | Check headers, worker parity, independent row rereads, cursor replay and clean worker exits. Compare the compiled C/A kernel with the Python donor and sample 1,024 TRAIN jets per class. Hash all 1,000 TRAIN and 50 validation files, build disposable trees and estimate scratch by phase. |
| mini | 2 A100s, 128 GiB | Real first 200 entries of two files per class per split. Compare serial and two-rank gradients, BN and updates. Train G, P0 and P1 first, then all other fits. Test one-rank overflow, P1 and L3 interrupted versus continuous controls, block corruption and byte-identical recovery. |
| shapes | 2 A100s, 128 GiB | Exercise local 256 × 128 forward/backward and rank-zero 512 × 128 FP32 inference for the representative teacher, baseline, one- and two-head paths. Record AMP, timing, memory and process observations. |
| replay | 1 A100, 96 GiB | Independent Slim reference, six-update zero-weight parity, active head gradients, all native deployments, finite validation and 25 miniature bootstrap replicates. |
| review | 4 CPUs, 16 GiB | Verify all 13 results, initialization hashes, selected checkpoints, interruption proofs, memory margins and contrast evidence. Stop here. |

The miniature runs 14 attempts with global batch 8 and two checks of three batches. Its training roots and weights are isolated on scratch. Its metrics have no scientific interpretation. The shortened runs preserve the production ramp formula. Full-budget arithmetic is tested separately.

Review `$JC/state/review.json`, `$JC/campaign.json`, the logs and the account's temporary storage allowance and retention policy. The scratch estimate in the review is in GiB. Allow for unrelated users and jobs. Confirm the space is available throughout the campaign. After a separate production decision, set `JC_SCRATCH_GIB` to the confirmed integer capacity and run the release once.

```bash
jc_campaign release --reviewed --scratch-gib "${JC_SCRATCH_GIB:?set confirmed scratch GiB first}"
jc_campaign status
```

The first production wave is tree preparation plus independent P0, P, S and L0 benchmarks. G follows the tree manifests. Each distilled row follows only the banks it needs. Each teacher trains once, with evaluation and export on separate branches. Eligible work proceeds independently within live scheduler and storage limits.

1. **Benchmark** each row on two A100s with its real loader and actual bank set. Each storage mode gets a fresh optimizer, eight warmups, 2,100 timed updates including a 1% fetch transition, 128 validation batches, checkpoint write, readback, worker restart and next-row replay. Timing arms share the same source order.
2. **Dispatch** reopens the raw evidence and both model and optimizer proofs on CPU. It checks worker shutdown, rank agreement, Ranger steps and cache, timing coverage, actual device capacity and 10% host and GPU headroom. GPU evidence contains allocator peaks and a process sample plus an estimate for overhead outside the allocator. Keep packed scratch when projected training is within 2% of RAM. Otherwise use the fastest measured mode. This is a projected comparison and can vary with contention.
3. **Train** under one journal per fit. Benchmarks never supply starting weights. Budget the full clock, startup, validation, checkpoint and restart costs with a 30% planning margin and a shutdown reserve of at least 15 minutes. Use additional segments when necessary. No scientific result controls admission.
4. **Evaluate** each selected checkpoint on one A100. An independent native model must reproduce the recorded selection batch and logits. **Report** follows all 13 verified evaluations. A missing row cannot be interpreted as a negative result.

## Storage and maintenance

Read the [SPORC pilot](STORAGE_PILOT.md) for measured CPU-only I/O. The filesystem snapshots are historical. Production uses a private campaign-specific `/scratch/jc-…` path in `launch.json`. The account's home and scratch must be different devices. The scratch symlink to `/.autofs/scratch` is expected.

| Location | Contents and budget |
|---|---|
| Home | 8 GiB campaign ceiling for durable outputs. Check for 9 GiB free before launch. Bulk writes serialize under one lock and reserve 256 MiB for records and logs. Two restart generations plus winning native weights per fit, about 2.42 GiB total for FP32 validation logits, and compact manifests. Check actual free space if other campaigns are writing. |
| Shared scratch | Miniature, benchmark proofs, temporary raw exports, normalized trees and three banks. One bank is 51.3 GB including labels. One raw export is 51.2 GB. No ROOT copy. Allow concurrent exports. Tree counts determine the dominant additional storage. |
| Host RAM | Active and prefetched windows for each local teacher. About 1.91 GiB of target payload across two ranks for two teachers. Full RAM comparison loads the rank's own half only. Training requests 128, 192 or 256 GiB per node for zero, one or two banks. |
| Compute-node /tmp | Temporary compilation and library caches. Staged mode also verifies a distinct XFS mount and copies the active rank's files here. The normal path skips staging. |

TRAIN trees are built in strict masked constituent order using FP64 exclusive Cambridge/Aachen. Raw split records consume 44 bytes each and normalized records consume 24, plus offsets. The 16-CPU tree job reduces TRAIN moments in canonical file order and incrementally supersedes raw shards. Validation reuses those moments. Each teacher exports the chosen FP32 embedding once per original TRAIN jet and standardizes using that teacher's TRAIN population with a 0.001 scale floor. VAL has no targets.

Each bank has 100 packed windows per rank. Windows follow the actual floating-point Weaver boundaries, including 999 and 1,001-entry cases. Key = canonical file offset + original entry. The same permutation travels with features and keys. The writer reverses the transpose and hashes every logical file before publication. Each read verifies bytes and labels, and each gather checks the owning rank. No first-order assumption about order within a class is needed.

### Planned downtime

Supply real timestamps with UTC offsets, including the appropriate daylight saving offset. This example uses shell variables to avoid scheduling against an invented maintenance date. The command **replaces** the full window list. Supply each window separately. Omitting all `--maintenance` options clears it.

```bash
jc_campaign windows --reviewed --maintenance "${JC_START:?ISO start}/${JC_END:?ISO end}"
jc_campaign status
```

The planner leaves a five-minute gap around downtime and checks again when a queued allocation starts. Running allocations keep their previous deadlines. Set windows early. If a newly announced window affects a running job, inspect it with the operator before taking action. A batch USR1 warning is also wired to the supervisor's stop marker for segmented jobs. Do not cancel a job merely to create a segment.

### Restart and recovery

- Training commits every 5,000 attempts, before validation, after selection and on a coordinated stop. The checkpoint covers model and heads, BN buffers, trimmer, RAdam state and cache, Lookahead, AMP, attempted and successful counts, RNG states, stream cursors, worker generators, training summaries, parents and next-batch witnesses including targets. A stop during scoring replays the uncommitted check. An orderly continuation uses the same fit and submits the next segment. The previous verified generation is available if the newest restart payload is damaged.
- Trees, exports and finite evaluation resume at verified files. A partially written packed transpose can replay from the retained raw export. Analysis resumes in 25-draw blocks. Interrupted or failed output cannot mark a task complete.
- The dispatcher journals an intent before calling Slurm, records the ID, and prevents duplicate active tasks. `status` reads the ledger. Check Slurm separately for pending and terminal states. Use `resume` if ready work was left behind, for instance when a submission quota filled. It can submit new jobs within the existing authorization.
- For an ambiguous acknowledgement, find the job by name, user and time. `reconcile` verifies one allocation by ID, user, job name, account and partition. It requires the full `jc-<token>` comment. If the accounting comment is empty, every submitted argument must match the journal, including the full token, script, paths and any dependencies. A conflicting comment or a short job-name prefix alone cannot establish identity. A verified ID is bound without resubmitting. If no matching job can be confirmed, stop for scheduler review. Do not delete the intent or guess an ID. For a terminal failed job, fix the issue and use `retry` with the recorded task and ID. It checks accounting and then resumes eligible work. It cannot retire a running job. Changes to the pinned source or environment require a fresh release.

```bash
jc_campaign status
squeue --me -o '%i %j %T %M %R %k'
sacct -X -j "$JOB" --format=JobIDRaw,User,JobName%128,Account,Partition,State,ExitCode,Comment%128,SubmitLine%8192 -P
```

Choose only the action matching the observed state.

```bash
jc_campaign reconcile --reviewed --task "$TASK" --job "$JOB"
jc_campaign retry --reviewed --task "$TASK" --job "$JOB"
jc_campaign resume --reviewed
```

For a missing **published** scratch shard use `jc_campaign repair --reviewed --task trees` in a fresh tier3 CPU allocation or `jc_campaign repair --reviewed --task bank-G` on one A100. The other bank names are `bank-P` and `bank-S`. Use the same working directory and environment inside that allocation. Restore trees first if G needs them. Repair requires the surviving private scratch namespace and home receipts. It regenerates missing payloads under the original moments and checkpoint, publishes only byte-identical files and verifies existing ones. It refuses incompatible or corrupt content. Investigate corruption, complete scratch loss or changed source data before any retry. Never substitute zeros or another teacher.

## Where to inspect results

All paths below are relative to `$JC` unless marked as scratch.

| Path | Use |
|---|---|
| `launch.json`, `campaign.json` | Source and environment identities, paths, TRAIN and validation manifests, class order, initialization, graph probe, estimated CPU hours and scratch by phase |
| `state/ledger.json`, `state/<task>.json`, `logs/` | Authorized stage, requests, IDs, windows, completed parents, continuations, evidence and Slurm logs |
| `production/bench/<id>/` | Per-rank raw traces and CPU decision with choice of storage, host and GPU measurements, cost projections and restart reserve |
| `production/trees/<split>/`, `production/banks/<teacher>/` | Provenance, statistics, coverage, hashes and replay. Large payloads live on scratch. |
| `production/fits/<id>/` | Fit binding, two-generation index, native selection payload and full check history. Only `complete.json` with its matching committed index establishes completion. |
| `production/evaluation/<id>/` | One ten-column FP32 logit array per validation file. File offset, row count, key digest, class, source hash and selected hash bind the implicit ordered keys and truth without repeating arrays. |
| `production/reports/study.md`, `study.json` | All 13 selected results, streaming versus finite scores, class-wise rejection, thresholds, accepted counts, CE, OVO and OVR AUC, confusion counts, paired changes, 18 direct contrasts and three cross-contrasts |
| `production/reports/resources.json` | Recorded successful segment wall times, shared-teacher cold and amortized estimates, GPU-hours and critical-path estimate. Check Slurm accounting separately for queue waits and failed allocations. |

For the primary decision use the unrounded P1 minus P0 value, fixes and regressions on identical rows. Report positive changes with a 95% interval crossing zero as unresolved. A positive lower bound supports a candidate for seed confirmation. The 2,000 paired stratified PCG64 resamples recompute every threshold with ties, reuse each QCD sample across signals and suppress unstable or undefined ratio intervals. The intervals condition on selected checkpoints. Validation overlaps selection. Additional student seeds, new teacher seeds, shuffled controls and test access are outside this release.

## Verification and release history

### Production storage review · 1 January 2027

The receipt for review 22281087 in `798f4b9c8eb0e4f6` matched the supplied digest `1afa946b470729a84e58b621d7048c7ecd96f15c229a736cd18d89117ce0a01b`. Preparation projected 377.4 GiB in the largest overlapping phase. The [estimator](qualification.py) adds 8 GiB on scratch and then 15% for a total of 443.21 GiB. The separate 8 GiB home budget would leave approximately 12 GiB of the reported 20 GiB free if other workloads remain unchanged.

The observed 19 TiB free on shared scratch is a snapshot. The release accepts a confirmed integer capacity of at least 444 GiB. A 512 GiB planning allowance leaves 68.8 GiB above the estimate. The argument records the allowance without reserving disk space. [RIT documents periodic cleanup](https://research-computing.git-pages.rit.edu/docs/storage_tutorial.html) so check for any retention limits affecting the trees and banks across jobs.

[RIT lists January 5 as a maintenance day](https://research-computing.git-pages.rit.edu/docs/news.html). Use the [cluster schedule](https://research-computing.git-pages.rit.edu/docs/maintenance.html) for the actual times before setting [planned downtime](#planned-downtime). The qualified release used `tier3` successfully on December 31. [RIT now documents the partition as `sporc`](https://research-computing.git-pages.rit.edu/docs/slurm_quick_start_tutorial.html). Verify that the qualified name remains available. These commands make no changes.

```bash
time-until-maintenance
sinfo -h -o '%P %a %l' | grep -E '^(tier3|sporc)\*? '
if command -v motd >/dev/null; then motd | grep -i -C 2 -E 'maintenance|scratch|purge|tier3'; fi
```

### Qualification results · 31 December 2026

The three verified jobs carried over from `005c3d11c368f934` were followed by two successful jobs in `798f4b9c8eb0e4f6`. Slurm reported both as `COMPLETED` with exit code `0:0`.

| Job | Elapsed | Checks required by the release |
|---|---|---|
| Replay 22280934 | 4 min 24 s | Exact six-update comparisons for P0/P1 and L0/L3 with zero auxiliary weight, evaluation of all 13 selected miniature models and report generation |
| Review 22281087 | 38 s | Shape, loader, restart and recovery evidence, all 13 evaluation records and 18 contrasts |

This completes all five qualification stages. The miniature validates the pipeline. Full training and evaluation are still needed to measure the effect of distillation. Qualification stops before production. Inspect the review receipt and storage availability before deciding on production capacity. These commands are read-only and work in a new SPORC shell.

```bash
JC=/home/ryreu/atlas/Fresh_check/checkpoints/jetclass_embedding_distillation/jc-798f4b9c8eb0e4f6
cat "$JC/state/review.json"
df -h "$HOME" /scratch
```

### Recovery preflight · 31 December 2026

SPORC verified the transfer of `42d5818cab0f17a3` and accepted 16 test-only requests. Its check stopped while matching replay 22274546 to a Slurm accounting record, before verifying the scratch files. The original error did not identify the mismatched field. No job was submitted. Keep `005c3d11c368f934` as the source of the three completed jobs.

Release `798f4b9c8eb0e4f6` changes only `queue.py` and `continuation.py` relative to that preflight. It accounts for [optional Slurm job comment storage](https://slurm.schedmd.com/slurm.conf.html#OPT_AccountingStoreFlags), checks for the recorded `FAILED` state with exit code `1:0` and records which field verified the job. The replay warm-up, exact comparisons, models and training protocol are unchanged.

All 119 local regression tests passed for `798f4b9c8eb0e4f6`. A local check of the archived launcher produced a 26-argument replay command. Simulated accounting rows with and without its comment matched the journal. The transfer test verified all 48 files, all 13 model constructors and a plan containing only test requests.

**SPORC preflight passed for `798f4b9c8eb0e4f6`.** Slurm accepted all 16 test-only requests. The replay comment was empty, and the full `SubmitLine` matched failed job 22274546 to the recorded command. The check verified preparation 22274319, miniature 22274365, shapes 22274544 and all 62 replay inputs (102.4 MiB on scratch). It submitted no jobs. The subsequent qualification command submitted replay 22280934.

### A100 parity results · 31 December 2026

The shapes branch 22274544 completed. Probe 22276724 on an A100 PCIe 40 GB with PyTorch 2.5.1+cu118 reproduced two failures out of 16 comparisons, so the aggregate job returned exit code 1. Both failures occurred at the first update. Both reported 34 of 40 logits unequal, maximum absolute error 5.364418029785156e−7, with zero changed class predictions.

| Probe | First comparison | Repeat |
|---|---|---|
| ParT P0 vs zero-weight P1 | Failed | Exact |
| Two independent P0 baselines | Failed | Exact |
| P0 vs P1 with TorchScript optimization off | Exact | Exact |
| P0 vs P1 with the additional deterministic settings | Exact | Exact |
| L-GATr, all four modes | Exact | Exact |

The two repeated default ParT checks also produced identical final native digests (`1efdfa3d7894…`). Disabling graph optimization produced a different end state (`5b07a339e9cc…`). This supports a first-use effect independent of the auxiliary head. The probe did not isolate an individual operator. Release `42d5818cab0f17a3` keeps the default execution path and performs two forward calls on a disposable P0 using synthetic inputs. No gradients or optimizer updates are taken for the warm-up. Its state is discarded and RNG streams restored. Each measured pair starts fresh and must pass all six updates with zero tolerance, including outputs, native gradients and model state. A failed comparison stops the run. The diagnostic alone cannot qualify the campaign.

**Local verification of `42d5818cab0f17a3`.** All 101 regression tests passed. A separate two-process CPU/Gloo rehearsal passed in 14 min 09 s using the compiled C kernel, synthetic ROOT files and a test double for the A100 shape results. Replaying from the 62 copied files (104,113,136 bytes for this fixture) reproduced all 13 selected logit batches exactly. The study contained 18 direct comparisons and three cross-contrasts. Archive verification covered 48 files and the source changes relative to the original release. The A100 diagnostic ran on the original revision. Only successful replay and review on the cluster can confirm the new revision.

### Replay investigation · 30 December 2026

For release `005c3d11c368f934`, SPORC completed preparation 22274319 and the two-A100 miniature 22274365. Job 22274546 stopped inside the synthetic zero-weight comparison at `quality.py:217`. Both Slim reference calls had returned. The maximum absolute logit error was 5.364418029785156e-7 across 40 values, with 34 unequal. The first log identifies neither the failing pair nor its update. No selected checkpoint had been evaluated by this job. The shapes branch runs independently. Leave production locked.

The [diagnostic](../scripts/jetclass_sporc_replay_probe.py) runs outside the frozen source. It submits one tier3 job with one A100, four CPUs, 24 GiB RAM and a 30-minute limit. In local PowerShell copy the generated Bash command, then paste it once into the authenticated SPORC session.

```powershell
Set-Location C:\Users\22rya\ComputerScience\CERN\Fresh_check
.\.venv\Scripts\python.exe -B .\scripts\jetclass_sporc_replay_probe.py --print-job | Set-Clipboard
```

Use the returned numeric ID as `JOB` in the following commands. A reproduced assertion produces a nonzero exit even if another mode succeeds. Inspect the per-mode records and any traceback.

```bash
cat "$HOME/jc-parity-${JOB:?set the diagnostic job number}.out"
sacct -X -j "$JOB,22274544" -P --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
```

Each mode starts a new interpreter, validates the installed release and launch, repeats both Slim reference calls, and tests each family twice. The diagnostic uses synthetic inputs only and writes no campaign receipts.

| Mode | Comparison |
|---|---|
| `original` | Run the frozen P0/P1 and L0/L3 checks with all auxiliary weights set to zero, then the original active-gradient checks. |
| `native` | Independently initialize two copies of P0 or L0, draw the same target tensors to align dropout randomness and compare six baseline updates without heads. |
| `jit_off` | Run the original tests with TorchScript graph optimization disabled. |
| `controlled` | Also request [deterministic algorithms and a cuBLAS workspace](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/__init__.py#L1099-L1200), deterministic cuDNN and [math SDPA](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/attention/__init__.py#L61-L111). Unsupported operations must surface as errors. |

Compare results within a mode first. A repeatable native failure would show the mismatch can occur without an auxiliary head. A student-only failure merits checking RNG consumption, trimming and the loss and gradient paths. A first-call-only mismatch warrants isolating initialization and kernel warmup. A controlled pass alone cannot validate the original execution settings. Only the regular replay and review jobs can complete qualification.

### Release 005c3d11c368f934 · 29 December 2026

**Recovery from job 22274068**. The previous release `7180c25a55a0f1a1` stopped while PyTorch joined the validation workers. Slurm reported `FAILED`, a worker received SIGABRT and the peak memory reading was 67,109,880 KiB against a 64 GiB request. The log does not identify the native cause or establish an out-of-memory kill. No campaign receipt, graph cache, model or target bank was committed. Leave the old journal and logs in place. Use the transfer and check above, rebind `JC` and `jc_campaign` to the new release, then run the qualification command once. Running `retry` on the failed job would reuse the old code.

The preparation task now requests 96 GiB of host RAM. It runs native, keyed and resumed loader checks sequentially, with the same ranks, worker counts and seeds. At shutdown each persistent loader stops assigning new work, receives the outstanding batches and checks every worker's exit code. These discarded batches do not advance the recorded cursor. The implementation uses the private iterator state of the [PyTorch loader used on SPORC](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/utils/data/dataloader.py#L1350-L1479). Recheck compatibility on any PyTorch upgrade.

Watch for three `parity passed` log entries. For each of the native, keyed and resumed loaders expect two drained batches per training rank and four for validation. The C/A reference checks now precede bulk hashing. File identity, the shutdown evidence, all initializations and miniature tree checks are still required. To inspect the new job, set `JOB` to the numeric ID from `jc_campaign status` and run the following commands.

```bash
tail -n 120 "$JC"/logs/jc-prepare-*-"${JOB:?set the new prepare job ID}".log
sacct -j "$JOB" -P --format=JobID,State,ExitCode,Elapsed,MaxRSS,ReqMem,NodeList
```

**Local evidence**. The 82-test regression run and two additional checks passed. A synthetic preparation run used the compiled Windows kernel, real spawned workers, 40 small ROOT files and the miniature inventory in place of the full dataset. All 12 processes exited with code zero, resume agreed, all ten graph probes ran, and the receipt verified all 13 initializations. Separate tests checked membership and hashes on 1,050 small payloads and rejected missing shutdown evidence. The isolated archive verified 47 files, five distinct native initializations, 62 test-only requests and 16 resource shapes. The existing-session transfer passed fresh and repeated local staging. These CPU checks used PyTorch 2.12.1. The SPORC environment uses PyTorch 2.5.1 with CUDA. Live qualification is required for this revision.

### Release 7180c25a55a0f1a1 · 29 December 2026

| Check | Observed locally |
|---|---|
| Isolated archive | 47 files verified after extraction. All 13 constructors ran from the extracted source with five distinct native initializations. The three teachers differ from the two matched student families. |
| Dry run | 62 logical tasks and 16 distinct request shapes. All planning commands contain `--test-only`. The 57 production tasks cover 13 benchmarks, 13 dispatch reviews, 13 training chains, 13 finite evaluations, three exports, tree preparation and reporting. Actual job counts depend on segmentation. |
| Regression suite | 70 passed with Python 3.14.3, PyTorch 2.12.1 CPU and Weaver 0.4.17. Warnings included deprecated upstream PyTorch interfaces and disabled pinning on a CPU-only host. Ruff checks passed. |
| Existing-shell transfer | Five additional tests covered exact payload transfer and rejection of the wrong host, wrong user, a short paste and a changed byte. Fresh extraction and repeated staging both verified the 47 files in an isolated Bash simulation. |
| Two-rank integration | The separate Gloo test passed in 11 min 26 s on this revision with 4,000 synthetic events per split. All 13 fits and both uninterrupted controls completed. P1 and L3 passed mid-ramp and validation recovery. Each of G, P and S reproduced a lost block byte for byte. The maximum selected-logit replay difference across all 13 models was zero. The report contained 18 direct comparisons and three cross-contrasts. |
| Kernel and packaging | The Windows C kernel matched the Python fixtures. The same C source cross-compiled for x86-64 Linux. All 40 Python source files in the archive parsed with the Python 3.10 grammar. Bash syntax passed for the batch and transfer scripts. |
| SPORC | Preflight passed. Preparation job 22274068 exited with code 1 after 12m 24s on skl-a-53 during validation worker shutdown. The qualification chain stopped there. |

### Reproduce the checks

From Windows PowerShell in `Fresh_check`, the first command runs regression tests with scheduler doubles. The optional second test spawns two CPU/Gloo ranks and creates synthetic ROOT files in a temporary directory. With `JC_SNAPSHOT=1` it moves on to evaluation using an independent copy of the replay inputs. It uses simulated GPU shape evidence. Omit that flag to evaluate in the original fixture directory. Set `JC_CLUSTER_LIBRARY` only to a locally compiled version of [cluster.c](cluster.c) to exercise that kernel. Otherwise the fixture uses the Python reference.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -W default tests/test_jetclass_continuation.py tests/test_jetclass_distillation.py tests/test_jetclass_dispatch.py tests/test_jetclass_storage_probe.py tests/test_jetclass_preflight.py tests/test_jetclass_loader_shutdown.py tests/test_jetclass_replay_probe.py
$env:JC_GLOO = "1"
$env:JC_SNAPSHOT = "1"
.\.venv\Scripts\python.exe -B -m pytest -q -W default tests/test_jetclass_end_to_end.py
Remove-Item Env:JC_SNAPSHOT
Remove-Item Env:JC_GLOO
```

The local fixture tests the real worker topology separately against the original Weaver loader. The CPU training loop uses in-process streams, Gloo and FP32. Cluster qualification repeats the ladder with the actual persistent workers, real ROOT ranges, CUDA, NCCL and AMP. A passing local run cannot establish production accuracy, throughput, A100 memory margins, scratch retention or availability of a live Slurm allocation.
