# Covariance continuation health clarification — SPORC, new snapshots only

Reviewed correction: `covariance_recomputed_health_v1`. This is an explicit
verification-policy change, not a change to covariance features, neural
arithmetic, precision, loss, optimizer, schedule or training exposure. It is
scoped to the actual ROOT-stream **restored continuation** comparison for new
SPORC covariance campaigns. Origin, radiation, Tigris and old frozen campaigns
retain their previous behavior. No old summary is reinterpreted as passing.

## Evidence and scope

Continuation diagnostic 22220045 and non-traced A/B diagnostic 22220295 found
exact immediate restoration and matching replayed inputs. Restored continuation
trials kept model/optimizer tensors inside their original bounds, but three
observational health comparisons differed. The separate fresh-from-seed trial
also exceeded four optimizer moment bounds, across eight elements per rank.
That remains an unresolved fresh-run numerical-repeatability finding; it is not
renamed a pass, suppressed from existing evidence or proof of checkpoint
corruption. The fresh-from-seed trial was an extra diagnostic, not the original
benchmark's real-stream checkpoint-replay test.

The original recursive comparator applied numerical bounds to floating tensors
but exact equality to Python float extrema and threshold-derived integer
diagnostics. A local executed fixture demonstrates why that is inconsistent
with bounded neural arithmetic: one FP32 ULP (`5.960464477539063e-8`) around the
projection saturation threshold changes its count from 1 to 0 while both full
matrix-health validations pass. A separate one-ULP Python float perturbation
also failed the old rolling comparison despite exact model/optimizer tensors.
These fixtures establish a checker issue, not a CPU reproduction or resolution
of the GPU optimizer finding.

## Versioned contract

| Check | New SPORC covariance requirement |
|---|---|
| Serialized payload / immediate disk or memory restoration | Original exact comparison of **every** field, including all health fields |
| Post-update model, optimizer moments and Lookahead tensors | Original bounds unchanged: `abs(error) <= min(1e-4, 1e-5 + 1e-4*abs(reference))` |
| RNG, private generators, modes, scaler, step/cursor/update/skip/Lookahead bookkeeping | Original exact rules unchanged |
| Population `jets`, `method` | Exact; admission independently requires the actual full global-512 population |
| Health `events`, `low_support`, `singletons` | Exact: these count input/mask-defined populations, not activation thresholds |
| Feature-dependent health counters and extrema | Complete independently validated records from **both** trajectories; raw values and every difference retained, not exact cross-trajectory equality |
| Numerical-health failure, missing field, malformed type, NaN, out-of-range count/root residual | Hard failure under the original physical/numerical bounds |

The observational set is explicit: `zero_covariance`, `floor_dominated`,
`active`, `offdiagonal`, `diagonal_repairs`, `projection_saturated`,
`score_saturated`, and the source's enumerated maxima/minima. There is no
generic exception for a name containing `health` or `counter`. In particular,
optimizer/trimmer counters and similarly named model fields remain protected.
There is no arbitrary increased epsilon for a discontinuous integer statistic.

`compare_trajectory` is a separate, covariance-only restart API. It validates
the two named population ledgers, proves their exact data counters match,
projects only observational fields out of cross-trajectory equality, then uses
the **original** comparator on all remaining state. It does not round, repair,
overwrite or reload a differing tensor or mutate either checkpoint. `compare`,
`restore`, payload validation and `exact_loaded` are unchanged. Top-level and
shared-state ledgers must agree internally before any projection.

The returned `trajectory_health` evidence contains the exact policy, world size,
attempt/validation counters, both complete raw population records and every
observed difference. Summary/admission reconstructs it independently; a green
boolean cannot substitute. Admission requires two ranks, six total attempted
updates (three before and three after the checkpoint), `6*512` train events and
the unchanged validation population. Native/distributed copies of the actual
continuation proof must agree. Missing, forged, old-policy or inconsistent
evidence fails closed, as do out-of-bound model/optimizer errors.

This deliberately clarifies the plan's use of “exact counters”: exact training
and data-population counters are retained; recomputed threshold statistics are
observations. Independently validating health is **not** the same promise as
cross-trajectory equality of those observations. The revised policy participates
in the SPORC covariance science hash, policy and frozen source. It is not a silent
amendment to the old exact-scalar check.

## Verification and recovery

Local tests execute the actual head's one-ULP boundary and the full candidate's
CPU real-continuation route with a synthetic replayable stream. Controlled
observational drift is accepted and recorded; injected model/optimizer drift,
RNG changes, wrong populations and numerical-health failures remain rejected.
Corrupted restored health is rejected **before** resumed model work. Additional
controller tests authenticate policy/raw-evidence binding, including native
copies and mandatory world/population counts. CPU evidence is not A100/AMP/
SyncBatchNorm/ROOT admission.

Do **not** queue another standalone diagnostic for this correction or dispatch
from an old failed campaign. After commit/push/pull, queue the usual new
prepare → benchmark → summary → dependent dispatch pipeline. A fresh complete
two-A100 benchmark must pass every original mathematical, gradient, learning,
restart, numerical-health, stress, memory and measured-runtime gate, using the
new explicit continuation policy. Later gates were not cleared merely because
the earlier failed benchmark reached the real-stream check. No performance gain
or successful remote admission is inferred from this correction.

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only

  COV_FIXED="${PWD}/checkpoints/part_ev_readouts_sporc/covariance_healthfix_$(date -u +%Y%m%dT%H%M%SZ)"

  bash sbatch/submit_part_ev_readouts_sporc.sh \
    --mode plan --model covariance --output "${COV_FIXED}"

  bash sbatch/submit_part_ev_readouts_sporc.sh \
    --mode pipeline --model covariance --output "${COV_FIXED}" --reviewed

  printf 'Review: bash sbatch/submit_part_ev_readouts_sporc.sh --mode review --output %q\n' "${COV_FIXED}"
  squeue --me -o '%.18i %.44j %.12T %.12l %R'
)
```

The existing allocation policy is **unchanged**: covariance production is capped
at 192 hours (8 days), with the same one-hour shutdown margin and reviewed full-
state continuation on incomplete exit. The measured full-schedule estimate is
not clamped to that cap. Changing its allocation is a separate user choice.
There is still exactly one candidate production chain, no implicit full control
training and no automatic approval from Slurm COMPLETED alone.
