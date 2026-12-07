# Public-source measurement audit — 2026-12-07

**Policy update:** the source facts and limitations below are preserved. Their
original production-blocking interpretation is superseded by the revised
[plan](../part_ev_state_compare/LATENT_COMMON_ORIGIN_TRACKING_PLAN.md) and
[implementation decisions](IMPLEMENTATION_DECISIONS.md). The classifier now
tests a declared geometric inductive bias without historical-producer
certification. Unknown provenance remains nonblocking and is never rewritten
as certified. Input quality, independent program checks and GPU admission are
still required. The following blocked-status passages describe the earlier
contract, not current queue instructions; see [README.md](README.md).

The public sources resolve several original questions, but **JetClass-I geometry
admission remains blocked**. No model parameter, observation strategy or training
schedule was changed. A private archive is not inherently required; the remaining
provenance question is which public definition applies to the released dataset.

## Pinned evidence, available offline

`public_source_contract.py` identifies 13 files by publisher, immutable commit
and original UTF-8/LF SHA-256. Copies in `public_sources/` enter frozen snapshots;
the science hash includes the contract digest. No runtime network is required.

- [Official generation source ae722ea](https://github.com/jet-universe/jetclass_generation/tree/ae722ea560efa01c6ed814c72d15b7cdafdf3449):
  runner, detector card, ntupler, merging/renaming and MIT license.
- [Delphes pre09, 601a13b](https://github.com/delphes/delphes/tree/601a13b27b9ce32368d543adb03eaa107208d61f):
  historical particle propagator.
- [Delphes pre12, 7dac4ea](https://github.com/delphes/delphes/tree/7dac4ea78283e43962da51483c5be837b8d8cd3b):
  propagator, track smearing, Tcl reader, particle-flow calorimeter, tree writer
  and GPLv3 COPYING. Original licenses/notices are preserved. These are evidence
  files, not linked production dependencies.

The [original ParT paper](https://arxiv.org/pdf/2202.03772) documents impact
parameters/errors in millimetres. The later
[OmniLearned paper](https://arxiv.org/pdf/2510.24066) names Delphes 3.4.3, but not
its prerelease/patch. This is corroboration, not an original-producer attestation.

An additional interface check found that pre09, pre10 and pre11 already support
the ParticleFlowCandidate writer interface used by the public ntupler. That
interface alone therefore cannot rule out the earlier observation definition.

The public TTBarLep generation archive was also inspected in memory, without
extraction or installation: MGVersion.txt says 3.1.1, while its Delphes path has
no source revision. It does not supply an identified Delphes source build.

## Resolved source facts

- Both pinned propagators have a zero beam-spot fallback; the public card does
  not execute a beam-spot module. Both construct perigee momentum directions.
- Their D0/DZ definitions differ: pre09 uses original production coordinates
  with the perigee tangent; pre12 uses closest-approach coordinates. They cannot
  be treated as interchangeable just because both belong to “3.4.3”.
- TrackSmearing passes the D0/DZ errors to Gaussian sigma arguments and copies
  them into ErrorD0/ErrorDZ. They are not variance fields. This still supplies
  no covariance matrix or calibrated chi-square interpretation.
- The public card uses `{ 0.0 }`. Tcl preserves those spaces; the reader returns
  the string untrimmed, and the module compares against the exact `"0.0"`
  histogram sentinel. That spelling selects a zero-valued formula. The optional
  existing-Tcl-core probe independently returned `" 0.0 "`. No Delphes formula
  compiler was executed. The earlier blanket uncertainty is therefore narrowed.
- The writer/ntupler copy IP/error fields; public merging/renaming retains them.
  Native tanh/error clipping is unchanged and never inverted.
- Particle flow can rescale track pT while preserving direction. Using stored
  pT for curvature therefore requires a quantified approximation, even after
  the propagator version is identified.

These facts describe pinned public code, not proof of the dataset build.

## Independent source-derived fixtures

`public_oracle.py` follows each pinned scalar propagation program independently
of the candidate. It preserves pre12's atan/modulo-pi arithmetic. It is **not a
compiled historical Delphes/ROOT execution**. Tests separately compare the actual
Torch observation map to these source-derived reference values.

Each hypothesis has 480 fixtures: unit charges of both signs, pT values
0.2/0.5/5/50 GeV, five azimuths including the branch cut, three longitudinal
slopes/hemispheres and four prompt/displaced vertices inside the 20-mm domain.

| Comparison with current conditional map | Maximum D0 difference, mm | Maximum DZ difference, mm |
| --- | ---: | ---: |
| pre12 reference | 6.90e-12 | 6.62e-11 |
| pre09 reference | 0.4381 | 0.0310 |

The pre09 maximum tanh(D0) discrepancy is about 0.01155. These are synthetic
compatibility differences, not measured JetClass errors or classification gains.
They establish why the dataset convention cannot be guessed.

A hypothetical direction-preserving pT rescale of 0.5/1/2 gives maximum D0
differences of approximately 0.1688/7e-12/0.2193 mm. This is sensitivity evidence,
not the actual particle-flow rescale distribution. No tolerance was loosened.

## Remaining admission requirements

1. Identify which public observation definition generated JetClass-I, through
   a narrow authoritative tag/commit confirmation or equivalent evidence.
2. Quantify the stored-momentum curvature approximation with source-backed
   producer-chain fixtures and a defensible physical error budget.
3. Execute relevant producer-chain fixtures. The Python references must not be
   relabelled as historical executable output.
4. Complete the bounded native training-only upstream-repair/quality audit.

Do not select conventions using validation accuracy, learn a sign adapter or
silently substitute another observation model. `public_source_checks_passed`
is not `geometry_admitted`. Preparation/admission/dispatch remain fail-closed.
No ROOT data, independent test files or RC environments were touched; no jobs
were submitted.

A precise question for the maintainers, if no further release evidence is
available: “Which Delphes tag/commit (including modifications, if any) generated
JetClass-I v1.0.0? Do the stored D0/DZ use closest-approach coordinates as in
3.4.3pre12, or original-coordinate expressions as in pre09–pre11?” No message
was sent on the user's behalf.

## Read-only reproduction on Tigris

```bash
cd /home/ryreu/atlas/Fresh_check
/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python -B \
  -m part_ev_origin_tracking.public_audit --tcl-probe
```

This authenticates offline sources and runs synthetic comparisons, with no
output writes, GPU allocation or submission. The Tcl probe uses only an existing
core library. If unavailable it reports that fact; it installs nothing and does
not pretend the runtime probe passed. Ordinary `--mode audit` also reports the
resolved facts and remaining blockers.

Local verification: 161 candidate tests passed, with one allocated-GPU test
skipped. The new frozen-snapshot source-evidence check passed in the 23-test
launcher suite; 28 neighboring class-template launcher/protocol tests passed.
The existing Tcl core probe executed successfully. Compiled historical Delphes,
real ROOT/repair audit and GH200 behavior remain unverified.
