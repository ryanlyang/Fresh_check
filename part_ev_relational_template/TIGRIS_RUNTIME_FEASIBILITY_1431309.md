# Tigris runtime feasibility: benchmark 1431309

Recorded 2026-12-16 from user-pasted benchmark/summary metadata. Campaign:
`checkpoints/part_ev_relational_template/relational_template_s101_logpathfix1`.
Benchmark **1431309** completed with exit 0; summary **1431310** rejected the
complete benchmark's projected schedule. It reports `passed=false`,
`authorizes_training=false`, `recommendation=null` and
`Full schedule infeasible in one reviewed allocation; no segmented fallback or shortened training`.
This is a resource-admission finding, not a completed classification result.
The remote raw benchmark, frozen source and live scheduler were not independently
reopened here; the numeric breakdown below was pasted by the user.

## Reported cost

Both the frozen allocation cap and aggregate ceiling are **480 hours / 20 days**.
The required allocation is **745.6666666666666 hours / 31.069444444444443 days**;
the projected aggregate is **745.4112628572408 hours**. Both limits fail.

| Base component, before unchanged 1.30 margin | Hours |
| --- | ---: |
| Training, including the admitted per-attempt loading/stress bound | 557.929577753435 |
| All 50 validation checks | 14.675284165277844 |
| Restart writes | 0.7543716160336367 |
| Selected weights | 0.002107878860818649 |
| Startup and admission audit | 0.031937707347222184 |

The slowest recorded real-data training window is **1.556520440163993 seconds
per attempt**. The worst stress case is **mixed_multiplicity**, at
**2.001585297474958 seconds per attempt**. Including the estimator's per-batch
training loading allowance gives a bound of **2.008546479912366 seconds per
attempt**. These are attempt-clock quantities, not successful-update counts.

## Implication under the existing policy

Training contributes about **97.3%** of the base projected cost. Keeping the
other measured costs, 1.30 margin and 900-second shutdown allowance fixed, the
single-allocation cap requires a per-attempt bound of at most approximately
**1.272869136615391 seconds**: about **36.6% lower step time / 1.58x throughput**
relative to the present bound. This is a conditional engineering target, not a
predicted optimization gain. It must also hold for the required stress cases.

Even substituting the measured real-data window for the stress/loading bound,
while retaining the other costs and margin, would project about **582.43 hours**.
That descriptive calculation is not an alternate admission policy and still
exceeds the existing cap. Removing a stress case, reducing the margin, choosing
only faster timing windows or requeuing identical work is not a remedy.

The current implementation is therefore infeasible within the declared
single-allocation/aggregate budget. Splitting it does not solve the aggregate
ceiling and is not the user's chosen default. No cap increase, shortened
exposure, solver simplification, altered precision, batch/optimizer change,
extra GPUs or campaign/admission modification is authorized by this finding.

## Next evidence

Inspect the existing stored profiler scopes and per-case timings before choosing
an optimization. The stored profile covers only two jets / 17 particles, so its
inclusive, overlapping scope times cannot be summed or treated as a production
512x128 bottleneck measurement. The finite solver's eight outer updates, each
with 32 attached log sweeps, plus relation contractions and checkpoint
recomputation are source-level profiling candidates, not measured attribution.

Any speed intervention must preserve the full finite computation and gradients,
four relations/eight atoms/all class graphs, precision and tolerances, data and
native State-EV backbone, Ranger/LR, batch 512, 1M attempted updates, 50 checks,
CE-only objective and all restart/admission rules. Prospective full-shape GH200
profiling/correctness and a fresh complete benchmark are necessary before a
claimed runtime fix can admit production. There is no promised speedup or
JetClass accuracy/rejection result here.

This read-only diagnosis changed documentation only. No code, environment,
existing campaign, job or independent-test payload was modified/opened.

## Supplied small-input profile and conditional two-GH200 fallback

The user subsequently supplied the stored **2-jet / 17-particle** profile:
backward 1,033.719 ms; outer updates 836.381 ms over 16 calls; sweeps 481.380 ms
over 16 calls; polynomial relations 111.515 ms; readout 77.656 ms; dense relations
6.178 ms. These are the export's inclusive `device_us` values, converted to ms.
They overlap and cannot be added or used as independent shares of step time.
The source's eight outer forwards plus recomputations account for the sixteen
outer/sweep calls; nine recompute scopes are consistent with eight outer regions
and the readout. Recomputations are the declared checkpoint policy, not evidence
of unintended duplicate training. Many exported CPU range times are zero; this
summary cannot establish host/launch versus GPU-kernel attribution.

The profile makes sweeps/outer computation and attached checkpoint work sensible
targets for full-batch profiling. It does not prove that a particular fusion,
compiler intervention or second GPU can reach the required speedup.

The user suggested **two GH200s as a fallback if sufficient single-GPU speedup
is unavailable**. This is a conditional resource/execution option, not admission
or an instruction to submit another production chain now. The current Tigris
runtime explicitly requires one GPU/world-size one. The existing two-A100 SPORC
DDP implementation is relevant engineering precedent, not a drop-in GH200 path.
Actual Tigris GPUs per node, partition/account/QoS constraints and inter-node
communication capability must be established before choosing the launcher.

The subsequent user-supplied inventory establishes **one GH200 per node** (128
GPU nodes; 36 CPU nodes), with partition `MaxTime=20-00:00:00`. Thus the relevant
fallback is two nodes, one GPU each. Account/QoS request feasibility and actual
cross-node NCCL remain pending checks. The separately declared
[scaling diagnostic](GH200_SCALING_DIAGNOSTIC.md) compares one-/two-node fixed
full-capacity computation; it supplies no production admission or revised
full-schedule estimate. No archived benchmark or running pipeline is changed.

A DDP fallback would keep global batch 512 (256 per rank), original Ranger/LR,
1M attempted updates, 50 checks, CE-only and the complete architecture/solver.
SyncBatchNorm, rank streams, trimming/RNG and distributed continuation require
explicit provenance and tests; it is a separately labelled execution variant
rather than an interchangeable single-GH200 comparison. No extra full reference
training, checkpoint migration or production submission follows automatically.

Purely hypothetically, exactly doubling only training throughput with all other
reported costs fixed yields about **383.01 allocation hours / 15.96 days**.
That calculation is not a measured two-GPU projection. The necessary training
speedup under those assumptions is about **1.58x**, and communication, loading,
normalization and launch overhead may prevent it. Two GPUs also change GPU-hour
cost; a walltime reduction is not an equal-compute claim. A scaling diagnostic
and complete variant-specific admission are required before production.
