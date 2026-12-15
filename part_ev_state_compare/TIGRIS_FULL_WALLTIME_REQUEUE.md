# Full training walltime for the four Tigris candidates

Updated 2026-12-14 at the user's request. A full request means one allocation
covering the benchmark-estimated entire million-attempt trajectory, scheduled
validation and I/O, startup/authority work, unchanged 30% margin and shutdown
allowance. It does not mean automatically requesting the scheduler maximum.
The benchmark itself retains its 330-minute allocation and internal deadline.

New scalar/vector, particle-field and relational-template launches now explicitly
freeze `single_training_allocation=true`, matching the existing forest default.
Their per-allocation default is resolved from the smaller live partition limit
and reviewed aggregate training ceiling (normally 480 hours). The existing
24-hour evaluation ceiling remains. If the full recommendation exceeds either
applicable limit, admission fails; it is never shortened, clamped or silently
split. Architecture, equations, initialization, data/inputs, precision, numerical
policies/tolerances, CE/Ranger/LR, global 512, 1M attempts, 50 checks, selection,
storage budgets, admission, completion and evaluation gates are unchanged.

An explicitly reviewed `--allow-bounded-continuation` choice at initial submission
still permits the existing finite chain. Otherwise dispatch must request one
training job with boundaries `[0,1000000]`. Full-state checkpointing and reviewed
terminal-job recovery remain enabled in both modes. Recovery cannot replace a
frozen policy by adding a new allocation flag. Missing/failed benchmark admission
still blocks automatic production; the initially queued dispatcher still submits
exactly one fresh candidate trajectory without a second manual command.

Absent allocation-policy fields in older scalar/vector, particle-field and
relational launches retain their original behavior. Their source/manifests,
launch JSON and existing chains are not migrated in place. The two SPORC configs
that formerly imported the Tigris default now pin their existing 120-hour value
locally; this prevents an accidental SPORC behavior change. Their explicit full
allocation options and all existing frozen SPORC campaigns are unchanged.

## Replace only the pending pipelines that need it

The guarded helper accepts explicit model/benchmark IDs and derives the complete
initial chain from authenticated source, launch and submission metadata. For the
last supplied queue, the targets are:

| Model | Benchmark | Summary | Dispatch | Expected action |
|---|---:|---:|---:|---|
| Scalar/vector | 1408255 | 1408256 | 1408257 | Replace if still unstarted |
| Particle-field | 1409969 | 1409971 | 1409972 | Replace if still unstarted |
| Relational-template | 1411753 | 1411754 | 1411755 | Replace if still unstarted |
| Latent forest | 1425133 | 1425134 | 1425135 | Keep if its frozen full-allocation policy is already correct |

The IDs are historical supplied metadata, not a current scheduler audit. The
helper rechecks actual ownership, partition/account, exact names, commands,
dependencies, source/output/log identities, zero runtime/restarts and pending
state. Preparation must have completed. Benchmark/result/progress, production
authority, recovery journals or an existing replacement output block replacement.
An already-full pipeline is authenticated and kept; no work is restarted merely
to change its name. No older modes/regression jobs or SPORC jobs are selected.

Every required replacement is preflighted against its actual existing environment,
storage and live initial requests, with original data/account/cost ceilings.
Relevant source must be committed and clean. Fresh source is frozen before any
old job is held or cancelled. The helper then holds only the verified pending
benchmark/summary/dispatcher jobs, rechecks them at priority zero, cancels these
exact IDs and confirms terminal cancellation before submitting any fresh chain.
It uses the documented [Slurm hold semantics](https://slurm.schedmd.com/scontrol.html)
and [explicit-ID cancellation](https://slurm.schedmd.com/scancel.html).

If a benchmark starts before the hold recheck, the helper refuses to cancel it.
Failure after holding can leave partial holds/cancellation; nothing is silently
released or retried. Fresh submissions use the existing durable intent and
unknown-acknowledgement rules. No old files or checkpoints are deleted or rewritten.
Only normal concurrency lock files may be opened in old campaign directories.

Commit/push the implementation, tests and documentation locally. On **Tigris**,
pull that exact revision, use the existing interpreter, and preview:

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
PY=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python

"$PY" -B scripts/replace_part_ev_tigris_unstarted_pipelines.py \
  --target scalar_vector:1408255 \
  --target particle_field:1409969 \
  --target relational_template:1411753 \
  --target latent_forest:1425133 \
  --tag fullwalltime1
```

Run the authorized replacement with the same targets and tag:

```bash
"$PY" -B scripts/replace_part_ev_tigris_unstarted_pipelines.py \
  --target scalar_vector:1408255 \
  --target particle_field:1409969 \
  --target relational_template:1411753 \
  --target latent_forest:1425133 \
  --tag fullwalltime1 --replace --reviewed

squeue --me -o '%.18i %.46j %.12T %.12l %R'
```

Default fresh outputs are `checkpoints/part_ev_MODEL/MODEL_s101_fullwalltime1`
for each replaced model. The helper reports exact paths and new IDs. If that tag
already exists, inspect its source/journals rather than rerunning with another
name. A partial/unknown submission needs the existing model-specific reviewed
reconcile/repair workflow, using that fresh output. Verified cancellation without
new job acknowledgements is not proof that no replacement allocation exists.
The already-correct forest output and its queued jobs remain in place.

## Verification and remote boundary

Verification used the existing local Python 3.10.22 / PyTorch 2.10 CPU environment,
without package installation. The integrated command was:

```powershell
$walltimeRegressionTests=@()
foreach($walltimeModel in @('scalar_vector','particle_field','relational_template','latent_forest')) {
  foreach($walltimeSuite in @('launcher','continuation','admission')) {
    $walltimeRegressionTests+=('tests/test_part_ev_'+$walltimeModel+'_'+$walltimeSuite+'.py')
  }
}
$walltimeRegressionTests+=@(
  'tests/test_part_ev_tigris_full_walltime.py',
  'tests/test_part_ev_tigris_pending_replacement.py',
  'tests/test_part_ev_scalar_vector_sporc_launcher.py',
  'tests/test_part_ev_particle_field_sporc_launcher.py'
)
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q @walltimeRegressionTests --maxfail=3
```

**372 passed in 312.41 seconds**, with six upstream JIT/AMP/mask API warnings.
No test was skipped in this selected controller/continuation/admission run; it
does not purport to run allocated-GH200 probes. A subsequent **9 source-closure,
archive/dirty-source and read-only-plan checks passed in 29.83 seconds** after
adding this document to the three source allowlists. Those checks overlap the
372-test selection. New policy/replacement coverage contributes 65 cases.

Verification covers complete requested minutes and one-million-update boundaries,
the unchanged margin/cost arithmetic, separate live/aggregate limits, refusal to
split, explicit continuation opt-in, old absent-field compatibility, typed frozen
choices, initial dependent dispatch and exactly one production root, independent
raw-evidence reconstruction and failed-admission rejection, source freezing outside
the checkout, unknown acknowledgements, idempotence and partial-tail behavior.
Fake-Slurm replacement tests cover exact identity/ownership/paths/dependencies,
wrong/started/restarted jobs, source and journal tampering, benchmark/production
progress, existing outputs, failed preflight, the post-hold scheduling race,
unconfirmed cancellation, ambiguous fresh submission and preserving already-full
forest jobs. No failed operation is silently retried.

Two initial test findings were corrected: an assertion expected a different
wording of the forest's existing infeasibility error, and the helper initially
assumed older Tigris submission modules exported a log-path helper. It now imports
the existing audited pure checker directly from the forest submission module.
No numerical/admission tolerance or job-identity check was relaxed.

All four scientific configuration hashes and complete training recipes were
captured before editing and compared afterwards; they are identical. The forest
implementation itself was not changed. The new replacement helper imports without
Torch. Local read-only launcher previews create no output or job. Existing SPORC
default values and explicit full-allocation options remain unchanged.

Controller tests use fake Slurm records and do not establish current ownership,
queue state, environment, feasibility or production admission. No remote
cancellation, submission, environment change or independent-test access occurred.
SSH from this workspace most recently required interactive Duo authentication;
the actual replacement therefore needs execution in the user's authenticated
Tigris terminal. Actual S2 preflight and S3 benchmark admission remain mandatory.
