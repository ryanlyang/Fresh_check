# Targeted hypothesis, decay and multiple-modes SPORC benchmark retries

These corrections apply only to new frozen SPORC campaigns. Do not edit, reuse,
or overwrite the failed campaign snapshots. No jobs are cancelled or submitted
by installing these changes. Tigris launchers, the routing candidate, the transport
scientific contract, and all training/model arithmetic stay unchanged. The earlier
hypothesis contract is unchanged by the separate decay follow-up below.

## Hypothesis: an intentional output dtype, not a numerical waiver

Job 22197260 stopped in `initial_amp_identity`: the hypothesis head deliberately
adds its correction in FP32, whereas the native classifier returns FP16 logits
under CUDA AMP. Strict same-dtype comparison rejected that documented difference
before comparing their values.

The initial-identity probe now explicitly requires FP32 candidate logits and the
native dtype for that precision (FP16 under CUDA AMP, otherwise FP32). It checks
shape, device and finiteness before comparing logit values in FP32, with the
original FP32/AMP forward bounds. This applies to all four prescribed repeat and
cross-model comparisons, not to arbitrary tensors. Losses, parameter gradients,
initial/restored state, counters and RNG retain their existing strict contracts.
No `check_dtype=False` blanket exception or model output cast is introduced.

The contract is bound into the hypothesis-only scientific identity and recorded
per comparison. Raw admission checks the expected producer dtypes on both ranks;
missing or changed evidence cannot authorize production. Transport does not
receive this exception. Decay has its own explicit follow-up contract below.

## Decay: the same intentional FP32 output, with a distinct contract

Job 22197280 failed in `initial_amp_identity` on both ranks with an FP32/FP16
dtype mismatch. The original decay implementation deliberately returns
`native.to(torch.float32) + correction`; its native classifier still returns
FP16 under CUDA AMP. This failure occurred before numerical-value admission.

The SPORC adapter now binds `decay_fp32_logit_identity_v1` into **decay's**
scientific identity. It checks the candidate's FP32 output and the reference's
precision-specific dtype before comparing values in FP32 with unchanged bounds.
All four repeat/cross-model comparisons, both precisions and both ranks require
that exact method-specific contract. Missing evidence or the hypothesis contract
substituted for decay evidence is rejected. No blanket dtype waiver is added.
Loss, gradient, state, RNG, physics and restart checks are unchanged. Hypothesis's
scientific hash, transport, modes and all original Tigris contracts are unchanged.

After committing/pushing the fix, queue only a **fresh decay benchmark** on
sporcsubmit. The failed snapshot must remain untouched:

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only

  DECAY_RETRY="$(pwd -P)/checkpoints/part_ev_ideas_sporc/decay_dtypefix_$(date -u +%Y%m%dT%H%M%SZ)"
  printf 'Decay retry: %s\n' "${DECAY_RETRY}"

  bash sbatch/submit_part_ev_ideas_sporc.sh \
    --mode benchmark --model decay --output "${DECAY_RETRY}"

  squeue --me -o '%.18i %.44j %.12T %.12l %R'
)
```

This queues preparation, a two-A100 benchmark (5h30m) and summary, not production.
No other jobs are cancelled, requeued or modified. Actual CUDA AMP/SyncBN parity
and all subsequent numerical checks must still pass; this fix does not establish
their outcome or promise accuracy gains.

## Modes v1 history: restored active references, with named errors on both ranks

**Superseded for the candidate active AMP gate only:** isolation job 22212836
motivated the explicit `sporc_modes_active_orthogonal_v2` policy. See the
[current modes verification and benchmark retry](../part_ev_modes/README.md#sporc-amp-verification-v2-separate-factors-then-close-the-backward-bridge).
The v1 failure is retained, not relabelled as a pass. Control FP32/AMP and candidate
full-model FP32 remain strict. Candidate AMP now requires independent head checks,
same-head checkpoint checks and a dual-signal backward **residual closure**, while
keeping the old full cross-head gradients as finite, complete diagnostics. No
numeric tolerance is widened and no Tigris policy changes. A fresh SPORC benchmark
is required; the following section describes the original v1 protocol.

Job 22196999 stopped on active AMP gradient parity. The small number of failing
elements does not prove the errors harmless. The benchmark now uses the fixed
restored-reference protocol already used by the independent Tigris adapter,
adapted to the original SPORC fixture and actual two-rank SyncBatchNorm execution.

For each disposable control/candidate arm and precision:

1. Construct the unchanged native/extended model, activate the existing probe
   weights, and copy it exactly. The reference uses the independent head oracle
   and uncheckpointed StateMessage; the optimized model uses its normal path.
2. Use the original four-event, three-particle fixture split across ranks and
   the same ten-class cross-entropy loss. Compare local gradients without the
   DDP reducer; the separate mandatory distributed gate still tests reduction.
3. Run exactly one reference and one optimized warmup. Before every warmup and
   measured trial, restore full weights/buffers, rank RNG and trimmer state and
   clear gradients. Prove no parameters, optimizer, scaler or inputs changed.
4. Measure `reference_a`, `fast_a`, `reference_b`, `fast_b`. Require reference
   repeat, optimized repeat, and both reference-versus-optimized comparisons to
   pass the original bounds. There is no adaptive retry or best-trial selection.
5. Record logits, loss, classifier input `z`, and **every named gradient** with
   shape/dtype, maximum absolute error, maximum tolerance ratio, mismatch count,
   worst index, values and exact configured tolerances. RNG must remain exact;
   only registered post-forward FP32 BN statistics have the existing narrow
   bounds. All other state remains exact.

Rank-local pre/post-trial checks are coordinated before the next SyncBatchNorm
collective. A detected validation error on either rank blocks both ranks from
starting another trial. A CUDA/collective failure itself still fails the job.

The benchmark saves success or failure evidence at:

```text
active_probes/<control|modes>/<fp32|amp>/probe_rank_<0|1>.json
```

Failures also print the worst named errors in the job log. The complete evidence
is embedded in the raw benchmark and independently validated on each rank before
admission. Missing comparisons, gradients, rank coverage, restores or out-of-bound
results block production. The active policy is frozen into the modes scientific
hash and prepared campaign. No standalone diagnostic job is needed.

## Queue fresh benchmarks only

Commit/push locally first. On **sporcsubmit**, pull and use distinct new outputs:

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only

  retry_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
  HYPOTHESIS_RETRY="$(pwd -P)/checkpoints/part_ev_ideas_sporc/hypothesis_dtypefix_${retry_stamp}"
  MODES_RETRY="$(pwd -P)/checkpoints/part_ev_modes/modes_componentfix_${retry_stamp}"

  bash sbatch/submit_part_ev_ideas_sporc.sh \
    --mode benchmark --model hypothesis --output "${HYPOTHESIS_RETRY}"

  bash sbatch/submit_part_ev_modes.sh \
    --mode benchmark --platform sporc --control-mode fresh \
    --output "${MODES_RETRY}"

  squeue --me -o '%.18i %.44j %.12T %.12l %R'
)
```

This queues preparation, two-A100 benchmarks (5h30m each) and summaries, not full
training. The modes `fresh` control here is a **disposable benchmark arm**, not
authorization for another full control training. The existing modes launcher
still requires an explicit authenticated reuse policy or a fresh-control choice
for later production; these fixes do not change that authority. Review results
before choosing production dispatch. Existing queued/running jobs remain intact.

CPU tests establish restored-reference logic, dtype contracts, error reporting,
evidence rejection and real two-process Gloo coordination, not CUDA AMP/SyncBN
parity. The new SPORC benchmarks must establish that on the actual two A100s.
Passing is not guaranteed and no accuracy claim follows from benchmark parity.
