# Common-origin implementation decisions and scientific boundary

The implementation follows `LATENT_COMMON_ORIGIN_TRACKING_PLAN.md`. It is an
independent candidate, **not currently an admitted JetClass geometry model**.
There is no supported producer profile. Operational preparation, evidence
admission, dispatch, resume and production loading fail closed. No JSON
`passed: true` or `--reviewed` flag can override the scientific prerequisite.

## Source-backed audit result

Follow-up: [PUBLIC_SOURCE_AUDIT.md](PUBLIC_SOURCE_AUDIT.md) now resolves several
original source questions and records a real pre09/pre12 definition difference
and a particle-flow momentum caveat. Its pinned sources and independent
source-derived fixtures supersede the original uncertainty below where noted.
No private archive is inherently required. Dataset geometry admission remains
blocked; no observation strategy was silently changed.

Inspected the official JetClass-I generation sources on 2026-12-07:

- [run.sh](https://raw.githubusercontent.com/jet-universe/jetclass_generation/main/run.sh)
  selects a local `MG5_aMC_v3_1_1/Delphes` installation, not an immutable
  Delphes source/build identity tied to the stored release.
- [makeNtuples.C](https://raw.githubusercontent.com/jet-universe/jetclass_generation/main/makeNtuples.C)
  copies candidate D0/DZ/error fields. This does not establish the upstream
  reference-point, direction or sign equations.
- [detector card](https://raw.githubusercontent.com/jet-universe/jetclass_generation/main/delphes_card.tcl)
  specifies 3.8 T and TrackSmearing. Zero-valued formula strings alone do not
  prove absent angular smearing without the historical module implementation.
- The [JetClass/ParT paper](https://arxiv.org/abs/2202.03772) and the existing
  plan describe the public measurements; they do not resolve producer identity.

The public native YAML fixes the existing 17-channel order and processed
tracking channels. The implementation reads only those tensors and the native
four-vectors/mask. It never inverts saturated tanh, recovers unclipped errors,
reads truth vertices, adds raw inputs or learns a sign adapter.

Still required: historical producer source/build or an authoritative
equivalence attestation tied to this dataset release; signed D0/DZ/reference
equations; stored-direction and smearing semantics; independent producer-chain
fixtures; and a bounded train-only upstream-repair/measurement-quality audit.
Local scalar-helix fixtures verify the **conditional equations**, not that the
dataset was produced with those equations. `audit.report()` names each blocker.
No producer certification or upstream ROOT-repair audit was fabricated.

Resolving this requires a reviewed source change and independently reproduced
fixtures, not just supplying an audit JSON. The accepted certificate, sources,
fixture outputs and train-only quality evidence must then be frozen and rechecked
at every operational boundary before enabling a dataset profile. That final
profile integration remains blocked; current snapshots cannot enable production.

## Concrete engineering choices

- Route order is four origins, prompt, unassigned; priors .05/.05/.05/.05/.5/.3.
  Prompt costs use the same bounded robust cost; unassigned has fixed cost 2.
- The specified pseudo-Huber value uses the rationalized expression
  `r² / (sqrt(1+r²/4)+1)`. This is algebraically identical and avoids cancellation.
- All geometry, scales, censoring, tangent accumulation, Cholesky solves,
  support gates and deleted innovations are FP64. Neural heads stay FP32 with
  FP32 master parameters; native training retains the existing AMP policy.
- Nine finite fit steps are differentiated in full, including routing,
  Jacobians, robust coefficients, normalization and damping. No detached solve,
  implicit optimum gradient, dense inverse or convergence claim is used.
- The entire finite fit and each 32-track deleted reconstruction can use
  non-reentrant checkpointing. The independent reference uses row-by-row
  autograd Jacobians and dense linear solves, not the optimized contractions.
- Both coordinates of a track are deleted from the **final local quadratic**;
  the final all-track normalization and damping are retained. Nonlinear
  deleted-data fits are separate diagnostic references, not equality targets.
- Missing/endpoint errors cannot supply precision; neutrals and excluded tracks
  route to unassigned. Padding never supplies evidence. Invalid live public
  inputs or non-SPD/nonfinite solves fail before backward; no silent repair.
- Fewer than three eligible tracks gates the entire correction, including
  learned biases. Effective support is not a count of independent physical
  tracks. Duplicate and parallel-input sensitivity is tested, not de-duplicated
  using an invented detector identity.
- Native trimmer runs once; the same aligned features/vectors/mask reach H6.
  Every native block and class-attention block still runs exactly once. Both new
  output heads start at zero. Count: 38,410 added, **2,365,872 total**.

## Systems boundaries

The independent package contains its own frozen controller/engine, adapted from
the existing class-template lifecycle without changing that experiment. Only
one candidate production chain is authorized. The disposable native timing
probe is not a full control training. Test data is neither inspected nor loaded.

When a future producer profile is admitted, the initial pipeline is designed to
queue prepare -> benchmark (afterok) -> summary (afterany) -> dispatch (afterok).
Dispatch reconstructs admission from raw evidence and submits train -> evaluate
-> report. Durable unknown intents block retries; acknowledged partial chains
require reviewed accounting reconciliation; an existing train is never silently
resubmitted. Model/optimizer/scaler/RNG/trimmer/private-loader cursors are saved,
validation selection commits transactionally, and only two restart generations
plus referenced selected weights are retained. Resume requires all old writers
terminal. No automatic endless timeout chain is added.

The schedule remains seed 101, global batch 512, 1,000,000 attempted updates and
50 training-time validation checks. One GH200; long-allocation walltimes must
come from measured full forward/backward/validation/checkpoint timing with a
30% margin and live partition/account checks, never from parameter count.

The proposed remaining-output budget includes a 4-GiB reserve and bounded
2-GiB disposable probes. Other campaigns' hypothetical reservations are advisory;
arbitrary existing files do not pay down this candidate's obligations. No user
checkpoints, environments or campaigns are deleted or rewritten.

## What has not been established

No historical producer profile, dataset measurement audit, actual ROOT replay,
GH200 FP64/AMP behavior, GPU peak/graph-retention memory, measured walltime,
production admission or classification gain has been demonstrated by CPU tests.
Those remain distinct gates. In particular **do not queue production now**.
