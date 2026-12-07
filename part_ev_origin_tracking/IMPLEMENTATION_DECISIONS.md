# Common-origin implementation decisions and scientific boundary

The implementation follows the **revised 2026-12-07 contract** in
`LATENT_COMMON_ORIGIN_TRACKING_PLAN.md`: an independent full-schedule classifier
using `declared_perigee_compatibility_v1`. It does not certify JetClass geometry.
Historical tag, private archive, source attestation and compiled historical
producer execution are **not prerequisites**. Required input/math, GPU, restart,
memory and timing gates remain fail-closed; no JSON pass flag can bypass them.

## Source-backed audit result

Follow-up: [PUBLIC_SOURCE_AUDIT.md](PUBLIC_SOURCE_AUDIT.md) now resolves several
original source questions and records a real pre09/pre12 definition difference
and a particle-flow momentum caveat. Its pinned sources and independent
source-derived fixtures supersede the original uncertainty below where noted.
No private archive is required. The source uncertainty is recorded rather than
guessed. The observation equations, memberships, fitting, gates, head capacity,
initialization policy and full training schedule are unchanged by the revision.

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

The earlier implementation required proving historical producer correspondence;
that admission policy is superseded, not retroactively recorded as passed.
Source-derived and scalar-helix fixtures verify the **declared equations** only.
The fixed map uses stored direction/pT as tangent/curvature proxies, mm units,
Bz=+3.8 T and zero model reference. Latent points are compatibility coordinates,
not certified vertices. No inferred ancestry, calibrated chi-square, measured
vertex precision or generative likelihood is claimed.

`audit.report()` inspects the source-backed contract without loading Torch or
data, showing preparation/GPU evidence as pending. `require_contract()` checks
the frozen model identity and pinned sources, not an external assertion file.
Preparation now runs `quality.py` through the unchanged native loader and
independent CPU mathematical/gradient oracles. It publishes both raw bounded
input counters and a hashed measurement audit, binds them into `campaign.json`,
and never marks unknown physical provenance certified. Loading rechecks raw
counter consistency, oracle coverage/bounds, exact declarations and payloads.
Benchmark evidence carries the audit identity; summary and dispatch reconstruct
the required gates independently before candidate-only production authority.

The input audit selects one train file per native class and observes two 1%
fetches (including native prefetch): 20,000 training events. The temporary
single-process observer counts retained, real constituents before NaN repair,
then checks native FP32 inputs, masks, processed ranges, charged PID consistency,
support and clipping/saturation. It neither changes inputs nor adds a repair
flag; wrapped padding does not multiply support. Its hook is restored in
`finally`, including read failures. A bounded sample is not a whole-population
health guarantee. No source inputs or truth branches are stored as event dumps.

Science version `declared_common_origin_v2` and the frozen measurement-contract
digest reject stale/mixed authority. Use a fresh output after commit/push/pull;
old frozen campaigns retain their original behavior. No force flag, per-campaign
provenance waiver or extra full control training was added.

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

The initial reviewed pipeline queues
prepare -> benchmark (afterok) -> summary (afterany) -> dispatch (afterok).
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

No actual JetClass input-quality result, GH200 FP64/AMP behavior, actual-data
ROOT model continuation, GPU peak/graph-retention memory, measured walltime,
production admission or classification gain has been demonstrated by CPU tests.
Those remain distinct remote gates. Temporary synthetic ROOT/loader tests and
controller fixtures do not establish them. The benchmark-gated pipeline may be
queued; production is submitted automatically only after its evidence passes.
