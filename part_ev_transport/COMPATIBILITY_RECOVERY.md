# Preparation fingerprint and short-summary recovery

Implemented 2026-11-30. This fixes orchestration/compatibility checks, not model
arithmetic, precision, solver iterations, training exposure or numerical bounds.
No existing job, frozen source, environment or dataset is modified.

## What changed

The original arithmetic pin hashed `ast.dump()` output generated with Python
3.14. Python 3.10 prints empty AST fields that newer Python versions omit by
default. Consequently identical supported arithmetic could receive different
hashes. The pin now uses a versioned explicit structural JSON representation:
`native_mha_ast_json_v1`. Empty lists are represented consistently and optional
None fields/locations do not affect it. The audited expression tree is still
required; no extra arithmetic variant or blanket compatibility override was
added by the AST-serialization fix. Full deployed Torch helper/source hashes
and actual-GPU parity checks remain mandatory.

### Additional audited Tigris 2.13 layout spelling

The subsequent Tigris read-only diagnostic identified Python 3.10.20 and
Torch 2.13.0+cu126. Its branch uses
`attn_output.transpose(0, 1).reshape(tgt_len * bsz, embed_dim)` instead of
`attn_output.transpose(0, 1).contiguous().view(tgt_len * bsz, embed_dim)`.
Changing only that expression in the local audited source reproduces the
reported rejected digest
`1e05ed2cafcf648a11a7f1b2120f5b460fbc96b629b1e38319a0930bfe78bcba`.
The dense batched-matmul result is folded into the same C-order elements
before the same linear projection; no caller relies on view/copy aliasing.
[PyTorch's reshape/view documentation](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.view.html)
describes copying when strides do not permit a view.

The recognizer now canonicalizes only that exact assignment, not arbitrary
reshape/view calls. The existing audited canonical digest remains unchanged.
The full reported branch is retained as an independent regression fixture.
CPU tests require bitwise-equal forwards and gradients for attention weights,
values, projection weights and bias, including singleton axes, length 128,
and FP64/FP32/FP16. Nearby changes to axes, shape, target, scaling, softmax,
dropout or projection bias still fail the source check. Deployed helper hashes
remain pinned and the real-GH200 native/AMP/gradient/restart gates remain
mandatory. The primitive, tolerances and training recipe are unchanged.

The compatibility check now runs during submit-time CPU `inspect`, before any
jobs are submitted, and again before preparation scans/hashes the dataset.
An unsupported implementation reports expected/actual structural digests and
fails early rather than consuming a dataset scan first.

All three related live launchers (transport, class-hypothesis and decay) also
stop passing `--signal=B:USR1@900` to prepare/summary/dispatch/report CPU jobs.
A 900-second warning on a 900-second summary allocation could arrive near
startup, before the shell trap was installed. Benchmark/train/evaluate retain
their checkpoint warning, with sufficient allocation headroom enforced.
Walltimes, resources, afterok/afterany dependencies, journals and admission
checks are unchanged.

## Retry the failed transport preparation

Commit/push these changes, then on **Tigris**:

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only

  EVTR_FIXED_ROOT="${PWD}/checkpoints/part_ev_transport/transport_compatfix_$(date -u +%Y%m%dT%H%M%SZ)"
  printf 'New campaign: %s\n' "${EVTR_FIXED_ROOT}"

  bash sbatch/submit_part_ev_transport.sh \
    --mode plan --platform tigris --control-mode fresh \
    --output "${EVTR_FIXED_ROOT}"

  bash sbatch/submit_part_ev_transport.sh \
    --mode pipeline --platform tigris --control-mode fresh \
    --output "${EVTR_FIXED_ROOT}" --reviewed

  squeue --me -o '%.18i %.44j %.12T %.12l %R'
)
```

This explicitly authorizes two full trainings after new admission: native
LW State-EV and transport. The failed prepare never reached GPU benchmarking;
there is no completed benchmark to reuse from that failed campaign. Keep the
old directory/logs unchanged. The new source check is CPU-only and needs no GPU.

Do not edit old frozen source, replace old manifests or bypass a fingerprint
to make an old preparation pass. `git pull` cannot repair a queued snapshot.

## Already queued class-hypothesis and decay campaigns

These have no transport arithmetic guard to repair. Their already frozen
summaries still retain the old warning flag; the live-launcher change does not
alter those submissions. Do **not** cancel working GPU benchmarks or rerun
expensive benchmarks simply because their short CPU summary fails.

After the benchmark completes, its frozen launcher can authenticate raw
evidence on the login node without a Slurm summary allocation. For the original
class-hypothesis campaign, set `CH_ROOT` to its **actual existing campaign path**:

```bash
bash sbatch/submit_part_ev_class_hypothesis.sh \
  --mode review --output "${CH_ROOT}"
```

Only after that review reports complete admission, separately authorize:

```bash
bash sbatch/submit_part_ev_class_hypothesis.sh \
  --mode dispatch --output "${CH_ROOT}" --reviewed
```

For the original decay campaign use its actual `DECAY_ROOT` and
`sbatch/submit_part_ev_decay_hypotheses.sh` with the same review/dispatch modes.
These commands retain the original frozen science/source/runtime checks and
do not rewrite it with current checkout code. Dispatch rechecks the raw
benchmark gates even if review was run previously. Failed or incomplete GPU
evidence still blocks production; a missing summary is not a numerical waiver.

Successful existing dispatches are idempotent. Unknown/partial submission
journals require explicit reconciliation, not blind retries. No command above
cancels an old job. Inspect the current queue and preserve all running work.

## Validation coverage

Regression tests compare the audited old/new Torch guard/name/cleanup forms,
simulate Python 3.10 grammar and differing AST print defaults, and reject
arithmetic changes (including changes hidden inside a formerly ignored guard).
They also cover the independently captured Tigris 2.13 output fold and its
strictly scoped equivalence/negative tests described above.
Preparation/inspection tests prove early failure before data I/O. Parameterized
tests cover every phase in all three launchers and preserve warnings on compute
jobs while excluding every CPU phase. GPU numerical admission remains pending
until the new campaign's real benchmark passes.
