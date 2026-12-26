# Eight-day first-start retry of mixed orthogonal SPORC

The user authorized this on December 26 after job 22262951 expired as
`DEADLINE`, Start=None, Elapsed=0. Its nine-day frozen controller and all four
submission records remain unchanged. This is the same admitted candidate in
`mixed_s101_geometry_mass_v2`, not a new benchmark, experiment or checkpoint
resume. The original full measured recommendation remains 26,206 minutes.

The new controller freezes separately in `manual_allocation_retry8`. It binds
its source, the byte-identical historical controller dependency, original raw
admission, original authority and original production journal. It queries actual
accounting for all four old jobs. The exact train must be DEADLINE with unknown
start, zero elapsed seconds and no allocated TRES. Owner, account, QoS, complete
command, dependencies and log paths must agree. Every old chain job must be
terminal. Missing accounting or any production progress, including a zero-step
checkpoint, blocks fresh initialization. Nothing is deleted or reset.

The new `resume_001` operational journal declares a **never-started first retry**
with a null checkpoint origin; it does not invent a restart. Only this explicit
origin permits the original engine's fresh seed-101 path. Its first actual
continuation entry is attempt zero. It retains the same model, CE, Ranger/LR,
batch 512, two A100s, million attempted updates and 50 validation transactions.

Training requests **11,520 minutes / 8-00:00:00**, with
`--deadline=2027-01-04T08:00:00` in America/New_York and no time-min. The live
January 5 08:00–20:00 reservation is rechecked. Latest start is **December 27,
08:00 New York**. An eight-day slot is not guaranteed; Slurm may expire it
again. The unchanged worker reserve is at least 900 seconds and the worker also
stops before the fixed cutoff. This leaves one day before maintenance.

The chain is train -> full-completion gate (after any exit) -> evaluate -> report.
A checkpointed incomplete stop returns 75, blocks evaluation and queues no new
training automatically. After January 5 at 20:00, the new controller's reviewed
`resume` uses a real complete checkpoint, both ranks' optimizer/scaler/RNG and
private stream state, native replay and original measured remaining-work policy.
Recovery is uncapped and live limits may reject it. The retry consumes one of
the original eight bounded recovery journal numbers. Exact serialization and
bounded later numerical trajectories remain distinct. Unknown acknowledgements
require reconciliation; partial submissions require missing-tail repair. Neither
case can create another training root.

After syncing these committed files to SPORC:

```bash
cd /home/ryreu/atlas/Fresh_check
MIXED_RUN="$PWD/checkpoints/part_ev_mixed_orthogonal_sporc/mixed_s101_geometry_mass_v2"
bash sbatch/submit_part_ev_mixed_orthogonal_sporc_retry8.sh --mode plan --output "$MIXED_RUN"
bash sbatch/submit_part_ev_mixed_orthogonal_sporc_retry8.sh --mode start --reviewed --output "$MIXED_RUN"
bash sbatch/submit_part_ev_mixed_orthogonal_sporc_retry8.sh --mode status --output "$MIXED_RUN"
```

`--mode review` reconstructs admission and historical request authority. After
maintenance, use the **retry8** wrapper with `--mode resume --reviewed`; do not
use the old nine-day wrapper. For missing tails use `--mode repair --reviewed
--journal resume_001`. For an unknown acknowledgment use `--mode reconcile
--reviewed --journal resume_001 --phase PHASE --job ID` only after inspecting its
actual scheduler identity. No job is submitted by plan/status/review.

Implementation is local only: live scheduler accounting, reservation/storage,
test-only submission and actual two-A100 worker operation remain remote gates.
No scientific performance improvement is claimed.

## Actual local verification

**64 tests passed in 74.71 seconds** with Python 3.14.3 and Torch 2.12.1+cpu:

```text
.venv\Scripts\python.exe -B -m pytest tests/test_part_ev_mixed_retry8.py tests/test_part_ev_mixed_retry8_source.py tests/test_part_ev_mixed_manual_allocation.py tests/test_part_ev_mixed_allocation_source.py tests/test_part_ev_mixed_allocation_engine.py -q --disable-warnings
```

The 32 new cases cover exact eight-day/deadline/resources requests; historical
nine-day request preservation; authenticated zero-start accounting; nonterminal,
missing and foreign accounting; any checkpoint/progress rejection; source and
raw-admission failures; latest-start/live-limit rejection; preflight rejection;
unknown acknowledgement and partial-tail safety; fresh entry authorization;
native zero-entry continuation bookkeeping; subsequent checkpoint-bound
`resume_002`; and the unchanged incomplete-training evaluation barrier. Real
Git/archive and cold subprocess tests exercise complete committed dependencies,
corruption/dirty/missing-file rejection, read-only planning and Bash syntax/LF.

The 32 historical regression cases include the actual two-process Gloo mixed
model/engine checkpoint-and-resume trajectory, matching uninterrupted execution
under the existing bounds, with exact serialized scaler/RNG/private-loader state
and one coordinated overflow. This remains CPU evidence, not measured A100
operation of the new controller. The native run-directory and Windows lock
inspection details were corrected during local verification; final tests pass.

The independently frozen retry source includes the unchanged historical
dependency: 20 allowlisted files, approximately 84 KiB at verification, bounded
by the existing 1-MiB controller-source allowance. No dataset/checkpoint copy or
changed retention budget is introduced. Historical source and shared engine
files were not edited; no existing campaign was changed and no job was submitted.
