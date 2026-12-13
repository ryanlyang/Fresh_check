# Relational graph-template matching on SPORC: two A100s

**Shared Slurm log-path correction:** scalar/vector benchmark 22226680
demonstrated that this installation's `sacct` retains the submitted
`logs/%x_%j.out` / `logs/%x_%j.err` patterns. This port shared the checker that
incorrectly required expanded filenames. Allocation identity and unknown-intent
reconciliation now accept only the exact canonical submitted patterns or their
exact job-name/job-ID expansions. Both unique submitted flags and every other
owner/command/dependency/state/exit/resource check remain mandatory; paths are
not wildcard-matched or normalized. Raw accounting paths are retained.
No architecture, numerical, resource or training policy changes. Existing
snapshots, campaigns and diagnostics remain unchanged. This correction does
not resolve or admit the earlier shape-audit failure described below. A later
full pipeline must freeze fresh source and pass every actual benchmark,
summary and independent queued-dispatch gate.

**Allocation-metadata follow-up (job 22226692):** the first audited learning
attempt stopped with `Malformed relational allocation witness`. The traceback
did not retain the rejected record, so its precise GPU dtype/operator/shape is
still unknown. The allocation-metadata predicate incorrectly assumed a
non-scalar shape, a short dtype list and an `aten` operator. Metadata validation
now accepts scalar shapes and verifies canonical dtypes and operator overloads
against the installed Torch registry. Neural FP16, sensitive FP32/FP64,
gradient, geometry, allocation-size and actual memory gates are unchanged.
Future rejection messages include phase, reason and the complete small witness.

Use the diagnostic below to capture the exact old-snapshot failure and check
that same trace with the updated validator before another full pipeline. It
queues one 15-minute, same-node two-A100 job using the original frozen model,
first synthetic learnable batch and AMP/DDP step. It preserves the original
failed audit and only wraps it to retain metadata. The updated precision and
shape validators are separately frozen beside the diagnostic and run on the
captured trace. No ROOT data or checkpoint payloads are opened; no weights,
prediction payloads or production chain are saved/submitted. Each rank's
actual disposable optimizer-update count is reported.

The first diagnostic launcher attempt failed during file creation because the
submit host's default Python did not support `Path.write_text(newline=...)`.
That occurred before preflight or `sbatch`; no job was submitted. File creation
now uses an exclusive `Path.open` with explicit LF and fsync. Keep that partial
`diagnostics/relational_shape_22226692_v1` directory intact and use the fresh
`v2` output below. The recorded Conda interpreter can also run the launcher.

```bash
python3 scripts/submit_part_ev_relational_shape_diagnostic.py \
  --campaign checkpoints/part_ev_relational_template_sporc/relational_2a100_s101_nativeauditfix1 \
  --output diagnostics/relational_shape_22226692_v2 --submit
# After the diagnostic job finishes:
cat diagnostics/relational_shape_22226692_v2/report.json
```

Omitting `--submit` prints a read-only proposal. An existing diagnostic output
is never overwritten, and an unknown submission acknowledgement is not retried.
`diagnostic_complete` / Slurm COMPLETED means collection finished. Both ranks'
`updated_precision_audit_passed` results concern this one audit only; they do
not admit production. The complete fresh benchmark and authenticated dispatch
remain mandatory, and the old failed campaign remains unchanged.

**Native allocation accounting correction (job 22226191):** the original
global size proxy wrongly classified the retained native `[B,128,N,N]` pair
map as forbidden replication in the relational head. The 128 channels already
contain eight 8-channel bias heads and the shared 64-channel EV stem. A local
full-length forward/backward reproduces this false rejection.

Audit-only observers now identify native forward operations by registered
module scopes and native backward operations by actual ancestors of the native
logits, captured before the relational head runs. Native allocations have their
own existing-layout bound and remain in `native_largest` and
`whole_model_largest`. `largest` retains the original strict bound for the new
head and every unproven operation, including all relational recomputation.
Whole-model maxima must reconcile with native/head/DDP-bucket records. These
observers return no replacement tensors or gradients and release their temporary
graph references and hooks after each audit. Deliberately oversized head
allocations still fail during forward, backward and recomputation; gradients,
buffers and RNG match an unobserved local run exactly.

The same duplicate-`attempt` timing collector bug as scalar/vector is also fixed
here. Architectures, numerical bounds, precision, training recipes and actual
90% memory admission remain unchanged. The old frozen failure is not reclassified
as a pass. A fresh source snapshot and complete A100 benchmark remain necessary;
the resulting `nativeauditfix1` retry is addressed by the metadata follow-up above.

This is a separate, fresh seed-101 execution of the relational graph-template
candidate alongside the full all-eight State-EV ParT backbone. Its equations,
dimensions, initialization and parameter registration are reused directly from
`part_ev_relational_template`: **2,358,233 parameters, 309 tensors**, including
30,771 parameters in 24 added tensors. The Tigris implementation is unchanged.

Training uses two same-node A100s on `tier3`, account `reu-aisocial`, with local
batch 256 and global batch 512. The GPU requests use eight CPUs and 128 GiB host
memory. The existing interpreter is
`/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python`; nothing installs or
changes that environment. Each rank has one native training loader worker and
a disjoint file stream, independent native trimming and dropout. Rank zero
owns the continuous global-batch-512 selection validation stream, with two
workers; final finite-file evaluation uses one A100.

All retained native BatchNorm modules in **both** timing arms become
SyncBatchNorm, preserving parameter/buffer names, values and registration.
The relational head keeps its original LayerNorm. This declared distributed
adaptation changes normalization populations and stream/trimming execution.
SPORC results are not a matched-hardware causal comparison with Tigris. No
cross-platform checkpoint transfer or score-based platform selection is allowed.

## Queue from sporcsubmit

First inspect the short metadata diagnostic described above. A complete new
benchmark is still required after its updated audit passes.

Commit and push these files locally, then pull that commit into the SPORC
checkout. The launcher refuses dirty relevant source. Use a new output name;
do not reuse another campaign's output.

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only

python3 scripts/submit_part_ev_relational_template_sporc.py \
  --mode plan --platform sporc \
  --output checkpoints/part_ev_relational_template_sporc/relational_2a100_s101_metadatafix2

python3 scripts/submit_part_ev_relational_template_sporc.py \
  --mode pipeline --platform sporc --reviewed \
  --allocation-hours 120 \
  --output checkpoints/part_ev_relational_template_sporc/relational_2a100_s101_metadatafix2
```

`plan` is read-only. Initial submission checks the actual existing environment,
frozen source, owned storage, partition/account and scheduler `--test-only`
feasibility. Live scheduler constraints can reject a request. These checks do
not constitute measured production admission.

The initial pipeline includes all four jobs:

```text
prepare -> benchmark -> summary/admission -> dependent dispatch
        -> one candidate training chain -> full-completion gate
        -> full-validation evaluation -> reporting
```

Summary runs after any benchmark termination so failed/missing evidence produces
a useful rejection. Dispatch runs only after successful summary, independently
reconstructs/authenticates admission, and automatically submits exactly one
candidate production chain. No second manual dispatch command is needed.
The reference arm receives disposable timing/correctness probes, not another
full control training. `--mode benchmark` deliberately omits automatic dispatch.

## Walltime and progress recovery

The default per-allocation ceiling is **120 hours (five days)**. A request may
be shorter. Measured worst-case training, validation, checkpoints, source audits,
increasing raw-stream replay and all four adversarial stresses determine the
actual requests. If necessary, admission chooses a serial continuation chain
with at most nine allocations (eight continuations), subject also to the
reviewed aggregate 480-hour training ceiling and live partition limit. It
rejects infeasibility instead of truncating the scientific budget or runtime
estimate. A five-day ceiling does not guarantee avoidance of maintenance.

Training saves at initialization, every 1,000 attempted updates, around each
validation transaction, and at a controlled stop. It retains two complete
restart generations and referenced selected weights. A 15-minute signal/deadline
margin supports checkpointed exit 75. Prequeued continuations accept only an
authenticated predecessor stop; arbitrary failures do not silently restart.
Both rank RNG states, native trimming/modes, loader generators, joint scaler
state, full Ranger moments/slow weights and all attempted/validation cursors are
restored. Raw loaders replay committed cursors without model updates, then
restore private RNG state exactly. A hard kill can lose the uncommitted tail.

After an unexpected interruption and once the old chain is terminal, reviewed
recovery uses the existing frozen execution:

```bash
python3 scripts/submit_part_ev_relational_template_sporc.py \
  --mode status \
  --output checkpoints/part_ev_relational_template_sporc/relational_2a100_s101_metadatafix2

python3 scripts/submit_part_ev_relational_template_sporc.py \
  --mode resume --reviewed \
  --output checkpoints/part_ev_relational_template_sporc/relational_2a100_s101_metadatafix2
```

Resume authenticates the complete state, old scheduler records and original
admission. Unknown submission acknowledgements require reviewed reconciliation;
they never trigger blind duplicate submission. Numerical-health failures remain
blocking and require investigation.

## Verification and stage boundaries

Local software verification covers full-model CE/Ranger learning, original
numerical bounds, full-state restart, transactions, failed completion/evaluation
rejection, frozen dependency closure, controller idempotence and shell wrappers.
It does not supply A100/NCCL evidence. On the actual allocation, required gates
include full relational CUDA mathematics, native identity, independent active
FP32/AMP derivatives, all-eight native routes, actual SyncBatchNorm identity and
unequal-population arithmetic, DDP gradient agreement, joint overflow/fatal
failure handling, genuine ROOT replay, populated restart/I/O, phase memory
traces and measured runtime. No scalar/vector or particle-field numerical-policy
exception is inherited. All ten classes and nine destinations execute together.

Testing that incomplete/forged completion and prediction records are rejected
belongs to software verification. Actually completing **1,000,000 attempted
updates and all 50 committed validation checks** is required after training and
before evaluation. Completed reporting requires all fifty authenticated 100k
prediction chunks, the same selected checkpoint, and the full 5M validation
population. Durable per-chunk intents recover interrupted publication without
replaying a published file or producing a 51st chunk.

The locked data, four inputs, preprocessing, CE-only objective, Ranger, LR and
attempted schedule remain unchanged. The first maximum validation accuracy
selects one checkpoint. The full-validation result overlaps selection and is
not an independent-test result. Independent test data remain sealed. Existing
campaigns, environments, outputs and queues are not changed by this port.
